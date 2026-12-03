"""Compare freshly reconstructed reference meshes with the meshes of the paper.

    python reconstruction/make_anchors.py --ckpt_dir <ckpts> --limit 2 --out /tmp/recon_verify
    python reconstruction/verify_anchors.py --out /tmp/recon_verify

The meshes of the paper are read from --refs (default: reconstruction/reconstructed_meshes, where
archive 1 of DATA.md is unpacked). Both meshes are placed in the reference camera with their
<obj>_initial_pose.txt, so the distance covers the geometry, the metric scale and the pose. Per
mesh, the symmetric Chamfer distance between sampled surface points, as a percentage of the
bounding-box diagonal of the paper's mesh:

    <= 0.5 %  match     what a re-run with the same seed gives on the same GPU model
    <= 5 %    ok        a different random draw: complete, metric and placed correctly
    >  5 %    FAIL      wrong scale, wrong pose or a broken reconstruction

Exits with 1 if any mesh fails.
"""
import argparse
import glob
import os
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from make_anchors import _THIS, BACKEND

N_POINTS = 200000
MATCH_PCT, OK_PCT = 0.5, 5.0


def surface_points(glb, seed):
    """Surface points of the mesh in the camera frame, in metres."""
    folder, name = os.path.split(glb)
    obj = name[len('final_mesh_'):-len('.glb')]
    pose = np.loadtxt(os.path.join(folder, f'{obj}_initial_pose.txt')).reshape(4, 4)
    pts, _ = trimesh.sample.sample_surface(trimesh.load(glb, force='mesh'), N_POINTS, seed=seed)
    return pts @ pose[:3, :3].T + pose[:3, 3]


def chamfer_pct(built, ref):
    """(Chamfer distance in mm, as % of the reference's bounding-box diagonal)."""
    p, q = surface_points(built, 0), surface_points(ref, 1)
    d = 0.5 * (cKDTree(q).query(p)[0].mean() + cKDTree(p).query(q)[0].mean())
    return d * 1e3, 100 * d / np.linalg.norm(q.max(0) - q.min(0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, help='the --out folder given to make_anchors.py')
    p.add_argument('--refs', default=os.path.join(_THIS, 'reconstructed_meshes'),
                   help='the meshes of the paper (archive 1 of DATA.md)')
    a = p.parse_args()

    built_all = sorted(glob.glob(os.path.join(a.out, '*', BACKEND, '**', 'final_mesh_*.glb'), recursive=True))
    if not built_all:
        sys.exit(f'no meshes under {a.out}')

    print(f'{"mesh":<50}{"chamfer mm":>11}{"% of size":>11}  result')
    counts = {'match': 0, 'ok': 0, 'FAIL': 0}
    for built in built_all:
        rel = os.path.relpath(built, a.out)
        ref = os.path.join(a.refs, rel)
        if not os.path.isfile(ref):
            mm, pct, result = float('nan'), float('nan'), 'FAIL (no mesh of the paper)'
        else:
            mm, pct = chamfer_pct(built, ref)
            result = 'match' if pct <= MATCH_PCT else 'ok' if pct <= OK_PCT else 'FAIL'
        counts[result.split()[0]] += 1
        print(f'{rel.replace(BACKEND + os.sep, ""):<50}{mm:>11.2f}{pct:>11.2f}  {result}', flush=True)

    print(f'\n{counts["match"]} match, {counts["ok"]} ok, {counts["FAIL"]} failed of {len(built_all)}')
    sys.exit(1 if counts['FAIL'] else 0)


if __name__ == '__main__':
    main()
