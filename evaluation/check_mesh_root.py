"""Does a mesh root actually cover the objects the datasets ask for?

A missing mesh makes run.py print `[skip] missing mesh ...` to stderr and silently drop those
frames, so a partially populated root yields an AR computed on a DIFFERENT frame set than the one
it is compared against. Run this first.

    python evaluation/check_mesh_root.py --mesh_root <mesh_root>
"""
import argparse
import os
import sys

_BENCH = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BENCH)
for _p in (_BENCH, os.path.join(_ROOT, 'data')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ALL_DATASETS = ['ycbv', 'lm', 'nocs', 'toyl', 'ho3d', 'ycbineoat']
_MESH_EXT = {'affordancergbd': 'glb', 'instantmesh': 'obj', 'default': 'obj'}


def mesh_path(mesh_root, dataset, backend, subdir, obj_id):
    legacy = os.path.join(mesh_root, dataset, backend)
    ap = os.path.join(legacy if os.path.isdir(legacy) else os.path.join(mesh_root, dataset), subdir)
    ext = _MESH_EXT.get(backend, 'obj')
    return (os.path.join(ap, f'final_mesh_{obj_id}.{ext}'),
            os.path.join(ap, f'{obj_id}_initial_pose.txt'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mesh_root', required=True)
    p.add_argument('--backend', default='affordancergbd', choices=list(_MESH_EXT))
    p.add_argument('--dataset', nargs='+', default=['all'])
    p.add_argument('--stride', type=int, default=1, help='query stride to check (1 = the full split)')
    p.add_argument('--list_missing', type=int, default=8, help='how many missing objects to print')
    args = p.parse_args()

    from datasets.base_pose import PosePairDataset
    from helpers import is_anchor_query
    datasets = ALL_DATASETS if args.dataset == ['all'] else args.dataset

    print(f'mesh_root = {args.mesh_root}   backend = {args.backend}   stride = {args.stride}')
    print(f'{"dataset":<12}{"frames":>8}{"objects":>9}{"present":>9}{"missing":>9}{"frames lost":>13}')
    print('-' * 62)
    tot = [0, 0, 0, 0]
    for ds in datasets:
        pd_ = PosePairDataset(ds)
        raw = pd_.dataset
        is_aq = is_anchor_query(raw)
        need, miss_frames, nframes = {}, 0, 0
        for idx in range(0, len(pd_), args.stride):
            pair = pd_[idx]
            if pair is None:
                continue
            nframes += 1
            obj_id = pair['obj_id']
            subdir = str(obj_id) if is_aq else raw.anchor_subdir(idx)
            key = (subdir, str(obj_id))
            if key not in need:
                mf, pf = mesh_path(args.mesh_root, ds, args.backend, subdir, obj_id)
                need[key] = os.path.isfile(mf) and os.path.isfile(pf)
            if not need[key]:
                miss_frames += 1
        present = sum(need.values()); missing = len(need) - present
        tot[0] += nframes; tot[1] += len(need); tot[2] += present; tot[3] += miss_frames
        flag = '' if missing == 0 else '   <-- incomplete'
        print(f'{ds:<12}{nframes:>8}{len(need):>9}{present:>9}{missing:>9}{miss_frames:>13}{flag}')
        if missing and args.list_missing:
            for (sub, oid), ok in list(need.items()):
                if not ok and args.list_missing > 0:
                    mf, _ = mesh_path(args.mesh_root, ds, args.backend, sub, oid)
                    print(f'      missing: {os.path.relpath(mf, args.mesh_root)}')
                    args.list_missing -= 1
    print('-' * 62)
    print(f'{"TOTAL":<12}{tot[0]:>8}{tot[1]:>9}{tot[2]:>9}{tot[1]-tot[2]:>9}{tot[3]:>13}')
    if tot[1] != tot[2]:
        print(f'\n{tot[1]-tot[2]} object(s) missing -> {tot[3]} of {tot[0]} frames would be dropped. '
              'Populate the root before comparing: an AR over a different frame set is not comparable.')
        return 1
    print('\nComplete: every object the datasets ask for is present.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
