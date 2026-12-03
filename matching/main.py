"""Entry point (Sec. 3.3.1): compute dGeDi correspondences between two point sets.

    python -m matching.main --mesh path/to/mesh.glb

Samples a reference set from the mesh and a jittered query set, then imports the
sibling correspondence functions to build S and the correspondence set C.
"""
import argparse
import numpy as np
import torch
import trimesh
from matching.correspondence import dgedi_similarity, build_correspondences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--n_pts', type=int, default=2048)
    args = ap.parse_args()
    mesh = trimesh.load(args.mesh, force='mesh')
    ref = trimesh.sample.sample_surface(mesh, args.n_pts)[0].astype(np.float32)
    rng = np.random.default_rng(0)
    query = (ref + 0.002 * rng.standard_normal(ref.shape)).astype(np.float32)  # jittered
    cfg = dict(dgedi_mode='multi_scale', dgedi_n_pts=args.n_pts,
               dgedi_mesh_n_pts=args.n_pts, dgedi_cam_n_pts=args.n_pts,
               device='cuda', k=1)
    S, ref_used, query_used = dgedi_similarity(
        torch.from_numpy(ref).cuda(), torch.from_numpy(query).cuda(), cfg)
    matches = build_correspondences(S, cfg)
    print(f'[Φ] descriptors on {len(ref_used)} ref × {len(query_used)} query points')
    print(f'[S] similarity matrix {tuple(S.shape)}')
    print(f'[C] {len(matches)} correspondences (row-argmax ∪ col-argmax)')


if __name__ == '__main__':
    main()
