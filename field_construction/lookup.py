"""Read-out of the lattices (§3.3.2): trilinear interpolation, and the alternative read-outs of the
field-representation and color ablations of the paper."""
import torch
import torch.nn.functional as F

_COLGRAD_CACHE = {}


def _grid_coords(x, lo, hi):
    """Object-frame points (..., 3) -> grid_sample coordinates (1, P, 1, 1, 3) of a lattice stored
    as (X, Y, Z, C) over the box [lo, hi]."""
    n = 2.0 * (x - lo) / (hi - lo).clamp(min=1e-9) - 1.0
    return torch.stack([n[..., 2], n[..., 1], n[..., 0]], -1).reshape(1, -1, 1, 1, 3)


def sample_lattice(grid, x, lo, hi):
    """Trilinear read Γ of a lattice (X, Y, Z, C) at the points x (..., 3) -> (..., C)."""
    C = grid.shape[-1]
    inp = grid.permute(3, 0, 1, 2)[None]
    v = F.grid_sample(inp, _grid_coords(x, lo, hi).to(inp.dtype), mode='bilinear',
                      align_corners=True, padding_mode='border')
    return v.reshape(C, -1).T.reshape(*x.shape[:-1], C).float()


def gradient_lookup(aug, x, lo, hi):
    """Distance and its direction from the gradient lattice (surface_field.build_gradient_field).

    The first-order value d(x) = sum_k w_k (d_k + g_k . (x - x_k)) equals
    trilinear(d) + trilinear(g) . x - trilinear(g . x_k), so one read of the five channels gives
    both d(x) and the direction n(x) = normalize(trilinear(g)). Returns (d (...), n (..., 3)).
    """
    v = sample_lattice(aug, x, lo, hi)
    G = v[..., 1:4]
    dist = v[..., 0] + (G * x).sum(-1) - v[..., 4]
    return dist, G / (G.norm(dim=-1, keepdim=True) + 1e-9)


def tricubic_lookup(dgrid, x, lo, hi):
    """Catmull-Rom tricubic interpolation of the distance lattice (R, R, R): C1-continuous, uses
    the node values only. Field-representation ablation. Returns d (...)."""
    R = dgrid.shape[0]
    cell = (hi - lo).clamp(min=1e-9) / (R - 1)
    idx = (x - lo) / cell
    i1 = torch.floor(idx).long(); t = idx - i1.float()

    def crw(u):                                                    # weights of the offsets -1, 0, 1, 2
        u2 = u * u; u3 = u2 * u
        return torch.stack([-0.5 * u3 + u2 - 0.5 * u,
                            1.5 * u3 - 2.5 * u2 + 1.0,
                            -1.5 * u3 + 2.0 * u2 + 0.5 * u,
                            0.5 * u3 - 0.5 * u2], -1)
    wx, wy, wz = crw(t[..., 0]), crw(t[..., 1]), crw(t[..., 2])
    offs = (-1, 0, 1, 2)
    acc = torch.zeros(x.shape[:-1], device=x.device)
    for a, ox in enumerate(offs):
        ix = (i1[..., 0] + ox).clamp(0, R - 1)
        for b, oy in enumerate(offs):
            iy = (i1[..., 1] + oy).clamp(0, R - 1); wxy = wx[..., a] * wy[..., b]
            for c, oz in enumerate(offs):
                iz = (i1[..., 2] + oz).clamp(0, R - 1)
                acc = acc + wxy * wz[..., c] * dgrid[ix, iy, iz]
    return acc


def build_color_gradient_grid(grid4, lo, hi):
    """Color lattice with gradients (color ablation "face color + gradient"): per node the Jacobian
    J_k of the color (3 x 3, central differences of the color channels) and h_k = J_k x_k.
    Returns (R, R, R, 12) = [J (row-major), h]; read it with `color_gradient_lookup`. Cached."""
    key = (id(grid4), tuple(grid4.shape))
    hit = _COLGRAD_CACHE.get(key)
    if hit is not None and hit[0] is grid4:
        return hit[1]
    R = grid4.shape[0]
    col = grid4[..., 1:4].float()
    cell = (hi - lo).clamp(min=1e-9) / (R - 1)
    J = torch.stack([torch.gradient(col, spacing=float(cell[a]), dim=a)[0] for a in range(3)], -1)
    ax = [lo[a] + cell[a] * torch.arange(R, device=grid4.device, dtype=torch.float32) for a in range(3)]
    xk = torch.stack(torch.meshgrid(ax[0], ax[1], ax[2], indexing='ij'), -1)
    h = (J * xk.unsqueeze(-2)).sum(-1)
    aug = torch.cat([J.reshape(R, R, R, 9), h], -1).contiguous()
    if len(_COLGRAD_CACHE) >= 64:
        _COLGRAD_CACHE.clear()
    _COLGRAD_CACHE[key] = (grid4, aug)
    return aug


def color_gradient_lookup(cgrad, rgb, x, lo, hi):
    """First-order color c(x) = trilinear(c) + trilinear(J) x - trilinear(J x_k), clamped to [0, 1].
    rgb is the trilinear color already read at x."""
    cg = sample_lattice(cgrad, x, lo, hi)
    Jx = (cg[..., :9].reshape(*x.shape[:-1], 3, 3) * x.unsqueeze(-2)).sum(-1)
    return (rgb + Jx - cg[..., 9:]).clamp(0.0, 1.0)
