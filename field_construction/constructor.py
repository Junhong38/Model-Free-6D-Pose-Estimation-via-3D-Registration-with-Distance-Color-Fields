"""Color sources of the reference mesh for the field builder (§3.3.2)."""
import numpy as np

_FACE_CACHE = {}
_VERTEX_CACHE = {}


def _vertex_rgb(mesh):
    """Per-vertex RGB in [0, 1], or None when the mesh carries no usable color."""
    try:
        vis = mesh.visual
        vc = np.asarray(vis.to_color().vertex_colors) if hasattr(vis, 'uv') \
            else np.asarray(vis.vertex_colors)
        vc = vc[:, :3].astype(np.float64) / 255.0
        if vc.shape[0] == len(mesh.vertices) and vc.std() > 1e-3:
            return vc
    except Exception:
        pass
    return None


def mesh_face_color(mesh):
    """Per-face RGB (F, 3) in [0, 1]: the mean of the three vertex colors (the paper setting).
    None when the mesh has no color. Cached per mesh."""
    key = (id(mesh), len(mesh.vertices), len(mesh.faces))
    if key not in _FACE_CACHE:
        vc = _vertex_rgb(mesh)
        _FACE_CACHE[key] = None if vc is None else vc[mesh.faces].mean(1)
    return _FACE_CACHE[key]


def mesh_vertex_color(mesh):
    """Per-vertex RGB (V, 3) in [0, 1], for the barycentric color field (ablation). Cached per mesh."""
    key = (id(mesh), len(mesh.vertices), len(mesh.faces))
    if key not in _VERTEX_CACHE:
        vc = _vertex_rgb(mesh)
        _VERTEX_CACHE[key] = None if vc is None else np.ascontiguousarray(vc)
    return _VERTEX_CACHE[key]
