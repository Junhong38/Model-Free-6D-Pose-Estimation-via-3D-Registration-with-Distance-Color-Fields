"""Adaptive distance field. Ablation option (field-representation table of the paper).

The default field is a dense trilinear grid at R = 64. An ADF (Frisken et al. 2000) instead
spends resolution only where it is needed -- next to the surface -- so it can hold a FINE
sampling of the surface band at a fraction of a dense fine grid's memory.

This is the brick form of that idea, chosen because it stays inside the one-`grid_sample`
style the rest of the lookup uses (an octree walk would serialise the query):

  build   bake the dense fine grid D_f at R_f (the existing Warp-BVH builder), cut it into
          bricks of B cells, and keep a brick only if the surface passes within `band` cells
          of it. Kept bricks are packed, WITH A ONE-CELL HALO so trilinear interpolation is
          continuous inside a brick, into a 3-D atlas texture. Everything else is represented
          by the coarse grid D_f downsampled by B.
  query   one grid_sample on the atlas for points whose brick is active, one on the coarse
          grid for the rest, combined by torch.where. No gather of per-point neighbourhoods,
          so the cost is two texture fetches regardless of how many bricks are active.

Memory is (coarse (R_f/B+1)^3 + n_active*(B+1)^3) floats against R_f^3 for the dense field;
for a typical object the surface band is O(R_f^2) bricks, i.e. a ~5x saving at R_f = 128.
"""
import numpy as np
import torch
import torch.nn.functional as F


class AdaptiveDistanceField:
    """Brick-sparse distance field. `query(xo)`: object-frame points in, distances out."""

    def __init__(self, coarse, atlas, index, lo, hi, brick, atlas_shape, res):
        self.coarse = coarse            # (Rc,Rc,Rc) float32, Rc = R_f//B + 1
        self.atlas = atlas              # (1,1,Az,Ay,Ax) float32, packed (B+1)^3 blocks
        self.index = index              # (Nb,Nb,Nb) int32, brick id or -1
        self.lo, self.hi = lo, hi
        self.brick = int(brick)
        self.nb = int(index.shape[0])
        self.atlas_shape = atlas_shape  # (ax, ay, az) bricks per atlas axis
        self.res = int(res)             # fine resolution R_f

    # ---- memory accounting for the table -------------------------------------------------
    def nbytes(self):
        return int(self.coarse.numel() * 4 + self.atlas.numel() * 4 + self.index.numel() * 4)

    def active(self):
        return int((self.index >= 0).sum().item())

    def query(self, xo):
        """xo (...,3) object-frame points -> (...) unsigned distance."""
        B = self.brick
        span = (self.hi - self.lo).clamp(min=1e-9)
        u = ((xo - self.lo) / span).clamp(0.0, 1.0)              # (...,3) in [0,1]
        flat = u.reshape(-1, 3)
        # Position in FINE SAMPLE units. The baked grid is align_corners=True over R samples, so
        # sample i sits at u = i/(R-1) -- using u*R here (u*nb in brick units) offsets every query
        # by up to one fine cell (~1.6 mm at R = 128).
        spos = flat * (self.res - 1)                               # (P,3) in [0,R-1]
        bi = (spos / B).floor().clamp(0, self.nb - 1).to(torch.long)
        frac = ((spos - bi * B) / B).clamp(0.0, 1.0)                # (P,3) in [0,1]
        bid = self.index[bi[:, 0], bi[:, 1], bi[:, 2]].long()      # (P,) or -1
        act = bid >= 0

        # --- coarse branch: plain trilinear on the downsampled grid ------------------------
        g = torch.stack([flat[..., 2], flat[..., 1], flat[..., 0]], -1) * 2.0 - 1.0
        dc = F.grid_sample(self.coarse[None, None], g.reshape(1, -1, 1, 1, 3),
                           mode='bilinear', align_corners=True,
                           padding_mode='border').reshape(-1)

        out = dc
        if act.any():
            ax, ay, az = self.atlas_shape
            k = bid[act]
            # where this brick sits in the atlas, in blocks of (B+1)
            kx = k % ax; ky = (k // ax) % ay; kz = k // (ax * ay)
            S = B + 1                                              # samples per brick axis
            # sample coordinate inside the atlas, in CELL units: block origin + frac*B + 0.5
            fx = kx * S + frac[act, 0] * B + 0.5
            fy = ky * S + frac[act, 1] * B + 0.5
            fz = kz * S + frac[act, 2] * B + 0.5
            Ax, Ay, Az = ax * S, ay * S, az * S
            nx = fx / Ax * 2.0 - 1.0
            ny = fy / Ay * 2.0 - 1.0
            nz = fz / Az * 2.0 - 1.0
            # grid_sample's last axis maps to W. The COARSE grid is stored (X,Y,Z) so its W
            # is Z and the usual [z,y,x] order applies; the ATLAS is stored
            # (z-block, y-block, x-block) so its W is X and the order is [x,y,z].
            ga = torch.stack([nx, ny, nz], -1).reshape(1, -1, 1, 1, 3)
            da = F.grid_sample(self.atlas, ga.to(self.atlas.dtype), mode='bilinear',
                               align_corners=False, padding_mode='border').reshape(-1)
            out = out.clone()
            out[act] = da.to(out.dtype)
        return out.reshape(xo.shape[:-1])


def build_adf(mesh, res_fine=128, brick=4, band=1.5, pad=0.25, device='cuda'):
    """Bake the ADF. `band` is in fine cells: a brick is kept when the surface comes within
    band*cell of it, measured by min |d| over the brick's samples."""
    from field_construction.surface_field import build_surface_field
    # channel 0 of the fused grid is the unsigned distance (the colour channels are unused here)
    g4, lo, hi, _ = build_surface_field(mesh, res_fine, pad, device=device)
    grid = g4[..., 0].to(torch.float32).contiguous()
    R = int(grid.shape[0]); B = int(brick)
    nb = R // B
    assert nb * B == R, f'res_fine {R} must be divisible by brick {B}'
    cell = float((hi - lo).max().item()) / max(R - 1, 1)

    # brick-wise min distance decides what is kept
    blocks = grid[:nb * B, :nb * B, :nb * B].reshape(nb, B, nb, B, nb, B)
    bmin = blocks.amin(dim=(1, 3, 5))                                        # (nb,nb,nb)
    keep = bmin < (band * B * cell)
    n_act = int(keep.sum().item())

    index = torch.full((nb, nb, nb), -1, dtype=torch.int32, device=grid.device)
    if n_act:
        index[keep] = torch.arange(n_act, dtype=torch.int32, device=grid.device)

    # coarse level: sample the fine grid every B cells (nb+1 samples per axis, +1 so the far
    # side of the last brick is representable)
    idx = torch.clamp(torch.arange(nb + 1, device=grid.device) * B, max=R - 1)
    coarse = grid[idx][:, idx][:, :, idx].contiguous()

    # atlas: pack each kept brick as an (B+1)^3 sample block (halo = the next cell, clamped)
    S = B + 1
    ax = int(np.ceil(np.cbrt(max(n_act, 1))))
    ay = int(np.ceil(np.sqrt(max(n_act, 1) / max(ax, 1))))
    az = int(np.ceil(max(n_act, 1) / max(ax * ay, 1)))
    atlas = torch.zeros((az * S, ay * S, ax * S), dtype=torch.float32, device=grid.device)
    if n_act:
        bxyz = keep.nonzero(as_tuple=False)                                  # (n_act,3)
        off = torch.arange(S, device=grid.device)
        for k in range(n_act):                       # bake-time loop; once per mesh, not per pose
            i, j, l = (int(v) for v in bxyz[k])
            gi = torch.clamp(i * B + off, max=R - 1)
            gj = torch.clamp(j * B + off, max=R - 1)
            gl = torch.clamp(l * B + off, max=R - 1)
            blk = grid[gi][:, gj][:, :, gl].permute(2, 1, 0)   # -> [z,y,x] to match the atlas axes
            kx = k % ax; ky = (k // ax) % ay; kz = k // (ax * ay)
            atlas[kz * S:(kz + 1) * S, ky * S:(ky + 1) * S, kx * S:(kx + 1) * S] = blk
    # grid_sample wants (N,C,D,H,W) with the LAST axis matching the first coord of the grid
    return AdaptiveDistanceField(coarse, atlas[None, None].contiguous(), index,
                                 lo, hi, B, (ax, ay, az), R)
