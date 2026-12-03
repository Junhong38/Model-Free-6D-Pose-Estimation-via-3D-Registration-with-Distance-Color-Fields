"""Entry point (Sec. 3.2): lift a reference mesh and (optionally) a query frame.

    python -m reconstruction.main --mesh path/to/mesh.glb
    python -m reconstruction.main --mesh mesh.glb --query_npz frame.npz  # rgb,depth,mask,K

Imports the sibling reference/query functions.
"""
import argparse
import numpy as np
from reconstruction.reference import load_reference_mesh, sample_surface_points
from reconstruction.query import lift_query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True, help='reconstructed reference mesh path')
    ap.add_argument('--n_pts', type=int, default=2048)
    ap.add_argument('--query_npz', default=None, help='npz with rgb,depth,mask,K to lift')
    args = ap.parse_args()

    mesh, tf_to_center, diameter = load_reference_mesh(args.mesh)
    P_r, normals, rgb_r = sample_surface_points(mesh, args.n_pts)
    print(f'[reference] {args.mesh}')
    print(f'  centered mesh {len(mesh.vertices)} verts, diameter={diameter:.4f} m')
    print(f'  tf_to_center t={tf_to_center[:3, 3].round(4)}')
    print(f'  P_r sampled {P_r.shape} (normals {normals.shape}, rgb {rgb_r.shape})')

    if args.query_npz:
        d = np.load(args.query_npz)
        pts, obs_rgb = lift_query(d['rgb'], d['depth'], d['mask'], d['K'])
        print(f'[query] P_q {pts.shape}, colors {obs_rgb.shape}')


if __name__ == '__main__':
    main()
