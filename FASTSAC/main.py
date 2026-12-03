"""Entry point: DCF-SAC on one (reference mesh, query frame) pair, with the settings of the paper.

    python -m FASTSAC.main --mesh mesh.glb --query_npz frame.npz     # npz with rgb, depth, mask, K

Prints the number of hypotheses and the estimated pose of the mesh in the query camera.
"""
import argparse
import numpy as np
from reconstruction.reference import load_reference_mesh, sample_surface_points
from reconstruction.query import lift_query
from FASTSAC.config import DCFSACConfig
from FASTSAC.hypotheses import generate_hypotheses
from FASTSAC.dcf_sac import dcf_sac, rebase_to_original

# generation settings of the paper (the same as run.py)
_PROC = dict(sim='dgedi', solve='kabsch', device='cuda', k=1, n_triples=20000, n_hyp=20000, tol=0.15,
             dgedi_mode='multi_scale', dgedi_n_pts=2048, dgedi_mesh_n_pts=2048, dgedi_cam_n_pts=2048)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True, help='reconstructed reference mesh')
    ap.add_argument('--query_npz', required=True, help='npz with rgb, depth, mask, K of the query')
    args = ap.parse_args()

    mesh, tf_to_center, diameter = load_reference_mesh(args.mesh)
    ref_pts, _, _ = sample_surface_points(mesh, _PROC['dgedi_mesh_n_pts'])
    d = np.load(args.query_npz)
    pts, rgb = lift_query(d['rgb'], d['depth'], d['mask'], d['K'])

    poses = generate_hypotheses(ref_pts, pts, _PROC, diameter)
    print(f'[generate] {len(poses)} hypotheses')
    pose = rebase_to_original(dcf_sac(mesh, poses, pts, rgb, diameter, DCFSACConfig()), tf_to_center)
    print('[DCF-SAC] estimated pose (mesh -> query camera):')
    print(np.round(pose, 4))


if __name__ == '__main__':
    main()
