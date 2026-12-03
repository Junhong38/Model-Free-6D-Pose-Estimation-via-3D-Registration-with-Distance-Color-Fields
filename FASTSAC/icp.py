"""DCF-SAC: DCF-based ICP (§3.3.3, supp. A.3).

Gauss-Newton on the cost that evaluates the hypotheses. The distance field supplies the residual
e = Ω_d(x) and its direction n = ∇Ω_d(x) by one read of the gradient lattice, so no nearest
neighbor is searched; the color field supplies the color residual and, by central differences,
its Jacobian. Each iteration solves

    [ sum_m W_d A A^T + alpha * sum_m W_c Jc^T Jc ] delta = -[ sum_m W_d e A + alpha * sum_m W_c Jc^T r ]

with A = [x × n, n], Jc = (dc/dx) [-[x]×, I], and the weights W = 2 / theta^2 inside the
truncation and 0 outside (field_construction.objective).
"""
import numpy as np
import torch
from field_construction import objective
from field_construction.surface_field import build_surface_field, build_gradient_field
from field_construction.lookup import sample_lattice, gradient_lookup


def _so3_exp(w):
    """Rodrigues formula: axis-angle (N, 3) -> rotation matrices (N, 3, 3)."""
    th = w.norm(dim=-1, keepdim=True)
    k = w / (th + 1e-12)
    N = w.shape[0]
    K = torch.zeros(N, 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1] = -k[:, 2]; K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2];  K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]; K[:, 2, 1] = k[:, 0]
    th = th.unsqueeze(-1)
    I = torch.eye(3, device=w.device, dtype=w.dtype).unsqueeze(0)
    return I + torch.sin(th) * K + (1.0 - torch.cos(th)) * (K @ K)


def dcf_icp(mesh, poses, pts, rgb, diameter, cfg, chunk=64):
    """Refine hypotheses and return every iterate.

    poses (P, 4, 4), object frame -> query camera. Returns (P, cfg.iters, 4, 4) float64: the pose
    after each iteration, so that the caller can apply the stopping rules step by step.
    The ICP always reads the RGB color field at the query point (the color-space and read-out
    ablations act on the cost evaluation only).
    """
    dev = 'cuda'
    poses = np.asarray(poses, np.float64)
    if len(poses) == 0:
        return np.zeros((0, cfg.iters, 4, 4))
    grid, lo, hi, has_col = build_surface_field(mesh, cfg.res, cfg.pad, dev, cfg.color_bake)
    aug = build_gradient_field(mesh, cfg.res, cfg.pad, dev, cfg.color_bake)
    use_col = bool(has_col) and rgb is not None and cfg.alpha > 0 and len(pts) >= 50
    T = torch.from_numpy(poses).to(dev, torch.float32).clone()
    O = torch.from_numpy(np.asarray(pts, np.float32)).to(dev)
    N, M = T.shape[0], O.shape[0]
    eye6 = torch.eye(6, device=dev)
    if use_col:
        cgrid = grid[..., 1:4].float().contiguous()
        Oc = torch.from_numpy(np.asarray(rgb, np.float32)).to(dev)
        h = 0.5 * float((hi - lo).clamp(min=1e-9).mean()) / (grid.shape[0] - 1)    # half a cell
        I3 = torch.eye(3, device=dev)

        def _rgb(p):
            return sample_lattice(cgrid, p, lo, hi)

    traj = []
    for _ in range(cfg.iters):
        for a in range(0, N, chunk):
            b = min(a + chunk, N); Nc = b - a
            Rm, t = T[a:b, :3, :3], T[a:b, :3, 3]
            x = (torch.einsum('mj,njk->nmk', O, Rm)
                 - torch.einsum('nj,njk->nk', t, Rm).unsqueeze(1))                 # R^T (p - t)
            e, nrm = gradient_lookup(aug, x, lo, hi)
            _, Wd = objective.rho_d(e, cfg.theta_d, weights=True)
            # fewer than 6 points inside the truncation: fall back to all points, weight 1 / diameter
            Wd = torch.where((Wd > 0).sum(1, keepdim=True) >= 6, Wd,
                             torch.full_like(Wd, 1.0 / float(diameter)))
            A = torch.cat([torch.cross(x, nrm, dim=-1), nrm], dim=-1)              # (Nc, M, 6)
            Aw = A * Wd.unsqueeze(-1)
            AtA = torch.einsum('nmi,nmj->nij', Aw, A)
            Atb = -torch.einsum('nmi,nm->ni', Aw, e)
            if use_col:
                rvec = _rgb(x) - Oc.unsqueeze(0)                                   # (Nc, M, 3)
                _, Wc = objective.rho_c(rvec.norm(dim=-1), cfg.theta_c, weights=True)
                dCdx = torch.empty(Nc, M, 3, 3, device=dev)                        # d color / d x
                for k in range(3):
                    off = torch.zeros(3, device=dev); off[k] = h
                    dCdx[..., k] = (_rgb(x + off) - _rgb(x - off)) / (2.0 * h)
                zx = torch.zeros(Nc, M, device=dev)
                skew = torch.stack([torch.stack([zx, -x[..., 2], x[..., 1]], -1),
                                    torch.stack([x[..., 2], zx, -x[..., 0]], -1),
                                    torch.stack([-x[..., 1], x[..., 0], zx], -1)], -2)
                Jdx = torch.cat([-skew, I3.expand(Nc, M, 3, 3)], dim=-1)           # (Nc, M, 3, 6)
                Jc = torch.einsum('nmac,nmcd->nmad', dCdx, Jdx)
                Jw = Jc * (cfg.alpha * Wc)[..., None, None]
                AtA = AtA + torch.einsum('nmci,nmcj->nij', Jw, Jc)
                Atb = Atb - torch.einsum('nmci,nmc->ni', Jw, rvec)
            reg = (cfg.damp * AtA.diagonal(dim1=1, dim2=2).mean(-1)).clamp(min=1e-9)[:, None, None]
            delta = torch.linalg.lstsq(AtA + reg * eye6, Atb.unsqueeze(-1)).solution[..., 0]
            # the step is solved in the object frame: T <- T * exp(delta)^-1
            Rd = _so3_exp(delta[:, :3]).transpose(1, 2)
            td = -torch.einsum('nij,nj->ni', Rd, delta[:, 3:])
            R_new = torch.einsum('nij,njk->nik', Rm, Rd)
            t_new = t + torch.einsum('nij,nj->ni', Rm, td)
            T[a:b, :3, :3] = R_new
            T[a:b, :3, 3] = t_new
        traj.append(T.detach().clone())
    return torch.stack(traj, 1).cpu().numpy().astype(np.float64)
