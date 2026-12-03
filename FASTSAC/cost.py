"""DCF-SAC: cost of a hypothesis on the distance-color fields (§3.3.3).

For a hypothesis T, every query point is moved into the object frame and the two fields are read
once at that position:

    J(T) = mean_m min(e_m^2, theta_d^2)/theta_d^2 + alpha * mean_m min(r_m^2, theta_c^2)/theta_c^2

with e_m the distance read from Ω_d and r_m the color difference between Ω_c and the query point.
No nearest-neighbor search and no inlier counting; the cost of N hypotheses over n points is
N * n lattice reads.
"""
import numpy as np
import torch
from field_construction import objective
from field_construction.surface_field import build_surface_field, build_gradient_field
from field_construction.color_field import color_transform
from field_construction.lookup import (sample_lattice, gradient_lookup, tricubic_lookup,
                                       build_color_gradient_grid, color_gradient_lookup)

_ADF_RES = 128           # fine resolution of the adaptive distance field (ablation)
_ADF_CACHE = {}


def _adf(mesh, cfg):
    from field_construction.adf import build_adf
    key = id(mesh)
    if key not in _ADF_CACHE:
        _ADF_CACHE[key] = build_adf(mesh, res_fine=_ADF_RES, pad=cfg.pad)
    return _ADF_CACHE[key]


def evaluate_cost(mesh, poses, pts, rgb, diameter, cfg, chunk=1024):
    """Cost J of every hypothesis.

    mesh      centered reference mesh
    poses     (N, 4, 4) hypotheses, object frame -> query camera
    pts, rgb  (n, 3) query points in the camera frame and their colors in [0, 1]
    cfg       FASTSAC.config.DCFSACConfig
    Returns (N,) float64; a hypothesis whose cost is not finite gets inf.
    The color term is dropped when the mesh has no color.
    """
    dev = 'cuda'
    grid, lo, hi, has_col = build_surface_field(mesh, cfg.res, cfg.pad, dev, cfg.color_bake)
    use_col = bool(has_col) and rgb is not None and len(pts) >= 50
    # alternative read-outs (ablations). The projected color read-out needs the direction of the
    # distance, so it reads the distance from the gradient lattice as well.
    grad = (build_gradient_field(mesh, cfg.res, cfg.pad, dev, cfg.color_bake)
            if (cfg.sdf_kind == 'gradaug' or cfg.color_read == 'projected') else None)
    adf = _adf(mesh, cfg) if cfg.sdf_kind == 'adf' else None
    cgrad = build_color_gradient_grid(grid, lo, hi) if (cfg.color_grad and use_col) else None

    T = torch.from_numpy(np.asarray(poses, np.float64)).to(dev, torch.float32)
    obs = torch.from_numpy(np.asarray(pts, np.float32)).to(dev)
    obs_c = (color_transform(torch.from_numpy(np.asarray(rgb, np.float32)).to(dev), cfg.color_space)
             if use_col else None)
    N, n = T.shape[0], obs.shape[0]
    Jd = np.zeros(N); Jc = np.zeros(N) if use_col else None
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        Rm, t = T[a:b, :3, :3], T[a:b, :3, 3]
        x = torch.einsum('nji,nmj->nmi', Rm, obs.unsqueeze(0) - t.unsqueeze(1))   # R^T (p - t)
        v = sample_lattice(grid, x, lo, hi)                                        # (N', n, 4)
        nrm = None
        if grad is not None:
            e, nrm = gradient_lookup(grad, x, lo, hi)
        elif cfg.sdf_kind == 'tricubic':
            e = tricubic_lookup(grid[..., 0], x, lo, hi)
        elif adf is not None:
            e = adf.query(x)
        else:
            e = v[..., 0]
        Jd[a:b] = objective.rho_d(e, cfg.theta_d).mean(-1).cpu().numpy()
        if not use_col:
            continue
        c = v[..., 1:4]
        if cfg.color_read == 'projected' and nrm is not None:
            # read the color at the closest surface point x - e*n instead of at x
            c = sample_lattice(grid, x - e.unsqueeze(-1) * nrm, lo, hi)[..., 1:4]
        if cgrad is not None:
            c = color_gradient_lookup(cgrad, c, x, lo, hi)
        r = torch.linalg.norm(color_transform(c, cfg.color_space) - obs_c.unsqueeze(0), dim=-1)
        rc = objective.rho_c(torch.nan_to_num(r, nan=1.0, posinf=1.0, neginf=1.0), cfg.theta_c)
        if cfg.color_nfade > 0.0:
            # normal-fade: weight the color term by exp(-e^2 / 2 sigma^2); a hypothesis with too
            # little support near the surface is rejected
            w = torch.exp(-0.5 * (e.abs() / (cfg.color_nfade * diameter + 1e-9)) ** 2)
            sw = w.sum(-1)
            wm = (w * rc).sum(-1) / sw.clamp(min=1e-6)
            jc = torch.where(sw >= max(3.0, 0.02 * n), wm, torch.full_like(wm, float('inf')))
        else:
            jc = rc.mean(-1)
        Jc[a:b] = jc.cpu().numpy()
    J = Jd if Jc is None else Jd + cfg.alpha * Jc
    return np.where(np.isfinite(J), J, np.inf)
