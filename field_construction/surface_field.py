"""The distance field Ω_d and the color field Ω_c on one lattice, and the gradient lattice (§3.3.2).

The distance is unsigned: the reconstructed meshes are not watertight, the cost reads only the
magnitude, and the ICP is invariant to the sign."""
import numpy as np
from field_construction.warp_backend import warp_setup
from field_construction.constructor import mesh_face_color, mesh_vertex_color

_FIELD_CACHE = {}
_GRAD_CACHE = {}
_CACHE_MAX = 4          # fields of the most recent objects (queries are ordered by object)


def _mesh_key(mesh, verts):
    """Identify a mesh by its size and its vertex sum: two meshes of equal size must not share
    a field."""
    return (len(verts), len(mesh.faces), round(float(verts.sum()), 6))


def _cache_put(cache, key, val):
    cache[key] = val
    while len(cache) > _CACHE_MAX:
        cache.pop(next(iter(cache)))
    return val


def _warp_mesh(mesh, wp):
    vp = wp.array(np.asarray(mesh.vertices, np.float32), dtype=wp.vec3, device='cuda')
    ip = wp.array(np.asarray(mesh.faces, np.int32).reshape(-1), dtype=wp.int32, device='cuda')
    return wp.Mesh(points=vp, indices=ip)


def build_surface_field(mesh, R, pad_frac, device='cuda', color_bake='face'):
    """Bake the lattice (R, R, R, 4) = (distance, r, g, b) over the bounding box of the mesh padded
    by pad_frac * diameter: one closest-point query per node gives the distance and the color.

    color_bake: 'face' (the paper: color of the closest face) or 'bary' (barycentric interpolation
    of its vertex colors; ablation). Returns (lattice, lo, hi, has_color); cached per mesh.
    """
    import torch
    verts = np.asarray(mesh.vertices, np.float64)
    key = (_mesh_key(mesh, verts), int(R), round(float(pad_frac), 4), color_bake)
    hit = _FIELD_CACHE.get(key)
    if hit is not None:
        return hit
    diam = float(np.linalg.norm(mesh.extents)); pad = pad_frac * diam
    lo = torch.tensor(verts.min(0) - pad, device=device, dtype=torch.float32)
    hi = torch.tensor(verts.max(0) + pad, device=device, dtype=torch.float32)
    bary = (color_bake == 'bary')
    col = mesh_vertex_color(mesh) if bary else mesh_face_color(mesh)
    has_col = col is not None
    W = warp_setup(); wp = W['wp']
    wpmesh = _warp_mesh(mesh, wp)
    axes = [np.linspace(float(lo[i]), float(hi[i]), R) for i in range(3)]
    gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing='ij')
    gpts = np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float32)
    gw = wp.array(gpts, dtype=wp.vec3, device='cuda')
    n_col = len(mesh.vertices) if bary else len(mesh.faces)
    col = np.asarray(col, np.float32) if has_col else np.zeros((n_col, 3), np.float32)
    cw = wp.array(col, dtype=wp.vec3, device='cuda')
    out = wp.zeros(len(gpts), dtype=wp.vec4, device='cuda')
    wp.launch(W['k_col_bary' if bary else 'k_col'], dim=len(gpts),
              inputs=[wpmesh.id, gw, cw, out, float(10.0 * max(diam, 1e-3))])
    wp.synchronize()
    grid = wp.to_torch(out).to(device).reshape(R, R, R, 4).contiguous()
    return _cache_put(_FIELD_CACHE, key, (grid, lo, hi, has_col))


def build_gradient_field(mesh, R, pad_frac, device='cuda', color_bake='face'):
    """Bake the gradient lattice (R, R, R, 5) = (distance, g_x, g_y, g_z, g . x_node), g being the
    unit gradient of the distance at the node. With the last channel, the first-order value
    sum_k w_k (d_k + g_k . (x - x_k)) and the direction need a single trilinear read
    (lookup.gradient_lookup). Same bounding box as build_surface_field; cached per mesh."""
    import torch
    verts = np.asarray(mesh.vertices, np.float64)
    key = (_mesh_key(mesh, verts), int(R), round(float(pad_frac), 4))
    hit = _GRAD_CACHE.get(key)
    if hit is not None:
        return hit
    grid4, lo, hi, _ = build_surface_field(mesh, R, pad_frac, device, color_bake)   # distance = channel 0
    dist = grid4[..., 0].float()
    diam = float(np.linalg.norm(mesh.extents))
    W = warp_setup(); wp = W['wp']
    wpmesh = _warp_mesh(mesh, wp)
    axes = [torch.linspace(float(lo[i]), float(hi[i]), R, device=device) for i in range(3)]
    GX, GY, GZ = torch.meshgrid(axes[0], axes[1], axes[2], indexing='ij')
    xk = torch.stack([GX, GY, GZ], -1)                               # (R,R,R,3) node positions
    gpts = xk.reshape(-1, 3).detach().cpu().numpy().astype(np.float32)
    gw = wp.array(gpts, dtype=wp.vec3, device='cuda')
    og = wp.zeros(len(gpts), dtype=wp.vec3, device='cuda')
    wp.launch(W['k_grad'], dim=len(gpts), inputs=[wpmesh.id, gw, og, float(10.0 * max(diam, 1e-3))])
    wp.synchronize()
    grad = wp.to_torch(og).to(device).reshape(R, R, R, 3).contiguous()
    h = (grad * xk).sum(-1)
    aug = torch.cat([dist[..., None], grad, h[..., None]], -1).contiguous()   # (R,R,R,5)
    return _cache_put(_GRAD_CACHE, key, aug)
