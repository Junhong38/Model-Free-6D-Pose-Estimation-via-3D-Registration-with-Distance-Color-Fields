"""Reference-view lifting (Sec. 3.2 of the paper): load the reconstructed mesh and prepare it.

The generative reconstruction (Affostruction) is NOT run here; we accept a reconstructed
mesh path. The mesh is centered at its bounding-box center (defining the object
frame), its diameter is measured, and surface points P_r are sampled.
"""
import numpy as np
import trimesh


def compute_mesh_diameter(model_pts, n_sample=10000):
    """Max pairwise distance over up to n_sample surface points."""
    import torch
    if n_sample is not None and len(model_pts) > n_sample:
        ids = np.random.choice(len(model_pts), size=n_sample, replace=False)
        model_pts = model_pts[ids]
    x = torch.from_numpy(np.asarray(model_pts)).cuda().float()
    return float(torch.cdist(x, x).max().item())


def load_reference_mesh(mesh_path):
    """Load a reconstructed mesh, center it at its bbox center (the object frame),
    and return (centered_mesh, tf_to_center, diameter).

    tf_to_center maps ORIGINAL-mesh coords -> centered-mesh coords (translation
    by -center); the winner pose is right-multiplied by it to rebase.
    Same convention as FoundationPose (reset_object / get_tf_to_centered_mesh).
    """
    mesh = trimesh.load(mesh_path, force='mesh')
    if hasattr(mesh, 'visual') and hasattr(mesh.visual, 'material') \
            and not hasattr(getattr(mesh.visual, 'material', None), 'image'):
        try:
            mesh.visual = mesh.visual.to_color()      # texture -> vertex colors
        except Exception:
            mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
    min_xyz, max_xyz = mesh.vertices.min(0), mesh.vertices.max(0)
    center = (min_xyz + max_xyz) / 2.0
    mesh.vertices = mesh.vertices - center.reshape(1, 3)
    diameter = compute_mesh_diameter(np.asarray(mesh.vertices, np.float64), n_sample=10000)
    tf_to_center = np.eye(4)
    tf_to_center[:3, 3] = -center
    return mesh, tf_to_center, diameter


def sample_surface_points(mesh, n_pts, seed=0):
    """Sample (pts, face-normals, rgb) from the mesh surface -> reference set P_r.
    rgb in [0,1] (zeros if the mesh has no colour)."""
    np.random.seed(seed)
    pts, fidx = trimesh.sample.sample_surface(mesh, n_pts)
    normals = np.asarray(mesh.face_normals, np.float64)[fidx]
    rgb = np.zeros((len(pts), 3), np.float64)
    try:
        fc = np.asarray(mesh.visual.face_colors, np.float64)
        if fc.ndim == 2 and len(fc) == len(mesh.faces):
            rgb = fc[fidx, :3] / 255.0
    except Exception:
        pass
    return pts.astype(np.float64), normals, rgb
