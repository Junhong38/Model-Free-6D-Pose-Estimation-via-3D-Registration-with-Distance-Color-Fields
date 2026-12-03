"""Model-free 6D pose estimation from one RGB-D reference view (DCF-SAC): the top-level runner.

The four stage packages are composed into the pipeline of the paper, and the BOP AR and the time
per query are reported:

    reconstruction      loads the reference mesh (read from --mesh_root) and lifts the query
    matching            dGeDi descriptors and correspondences
    field_construction  distance-color fields
    FASTSAC             DCF-SAC: congruent-triple hypotheses, field cost, early stopping,
                        DCF-based ICP, selection   (the package keeps its working name)

THE DEFAULTS ARE THE CONFIGURATION OF THE PAPER (Tab. 26 of the paper):

    2048 reference and 2048 query descriptor points, dGeDi, union top-k matching
    N = 20 000 congruent triples (tolerance 0.15 d), Procrustes on each triple
    lattice R = 64, padding 0.25 d, trilinear read-out, face colors, RGB
    cost  J = mean min(e^2, theta_d^2)/theta_d^2 + alpha * mean min(r^2, theta_c^2)/theta_c^2
          theta_d = 10 mm (--trunc_b), theta_c = 0.4 (--trunc_c), alpha = 0.25 (--seq_alpha)
    early stopping with margin tau = 0.05 (--seq_tau), ICP of at most L = 8 steps (--refine_iters)
    full split (--stride 1), revised symmetry annotation (SYM_MODE=hausdorff, the evaluator default)

With the meshes of the paper this gives a mean BOP AR of 76.85 over the six benchmarks
(three seeds). The other options are the ablations of the paper.

Meshes are not reconstructed here. They are read from
<mesh_root>/<dataset>/<backend>/<reference>/final_mesh_<obj>.glb with <obj>_initial_pose.txt, the
pose of the mesh in the reference camera (<reference>: <scene>/<obj> for lm and ycbv, the YCB name
for ho3d and ycbineoat, the pair index for nocs and toyl). The default root is reconstruction/reconstructed_meshes
(MESH_ROOT or --mesh_root override it).

    python run.py --dataset all                      # the six benchmarks, paper configuration
    python run.py --dataset lm --stride 100          # 30 LINEMOD queries, a quick check
"""
import argparse
import csv
import os
import sys
import time
import logging
import warnings
import zlib
import numpy as np

# keep the log to the results: the libraries repeat these notices for every query
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*pkg_resources is deprecated.*')
warnings.filterwarnings('ignore', message='.*Deterministic behavior was enabled.*')
for _name in ('lightning_fabric.utilities.seed', 'lightning.fabric.utilities.seed',
              'pytorch_lightning.utilities.seed'):
    logging.getLogger(_name).setLevel(logging.WARNING)

_ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (_ROOT, os.path.join(_ROOT, 'evaluation'), os.path.join(_ROOT, 'data')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reconstruction.reference import load_reference_mesh, sample_surface_points
from reconstruction.query import lift_query
from FASTSAC.config import DCFSACConfig
from FASTSAC.hypotheses import generate_hypotheses
from FASTSAC.dcf_sac import dcf_sac, rebase_to_original, report_stats

DATASETS = ['ycbv', 'lm', 'nocs', 'toyl', 'ho3d', 'ycbineoat']
METHOD = 'sdf_colorfield'          # name of the output folder: <save_dir>/<dataset>/sdf_colorfield/
_MESH_EXT = {'affordancergbd': 'glb', 'instantmesh': 'obj'}

MESH_ROOT = os.environ.get('MESH_ROOT', os.path.join(_ROOT, 'reconstruction', 'reconstructed_meshes'))

# Hypothesis generation of the paper. --proc key=value overrides an entry.
_PROC = dict(sim='dgedi', solve='kabsch', device='cuda',
             k=1,                                   # matches kept per point in each direction (union top-k)
             n_triples=20000, n_hyp=20000,          # N
             tol=0.15,                              # congruence tolerance, in diameters
             dgedi_mode='multi_scale', dgedi_n_pts=2048,
             dgedi_mesh_n_pts=2048, dgedi_cam_n_pts=2048,     # m and n_Phi
             # descriptor ablation: read only by sim='minispinnet' / sim='geotransformer'
             minispinnet_n_pts=2048, des_r=0.3, align='local',
             geo_n_pts=2048, geo_level='fine', geo_variant='3dmatch')


class _Timer:
    """Accumulates GPU-synchronized wall time per key."""

    def __init__(self):
        self.t = {}

    def __call__(self, key):
        import torch
        this = self

        class _C:
            def __enter__(s):
                torch.cuda.synchronize(); s.t0 = time.perf_counter()

            def __exit__(s, *a):
                torch.cuda.synchronize()
                this.t[key] = this.t.get(key, 0.0) + time.perf_counter() - s.t0
        return _C()


def estimate_pose(mesh, tf_to_center, diameter, ref_pts, frame, cfg, timer=None):
    """Pose of the stored reference mesh in the query camera, for one query frame.

    mesh, tf_to_center, diameter   from reconstruction.reference.load_reference_mesh
    ref_pts                        points sampled on the centered mesh (descriptor input)
    frame                          dict with rgb, depth, mask, K of the query
    cfg                            FASTSAC.config.DCFSACConfig
    Returns (pose (4, 4), {'gen': s, 'refine': s}): the time of the hypothesis generation
    (descriptors, matching, triples) and of DCF-SAC after it (cost, early stopping, ICP, selection).
    """
    tm = timer or _Timer()
    pts, rgb = lift_query(frame['rgb'], frame['depth'], frame['mask'], frame['K'])
    if len(pts) < 4:
        return np.eye(4), tm.t
    with tm('gen'):
        poses = generate_hypotheses(ref_pts, pts, _PROC, diameter)
    with tm('refine'):
        pose = dcf_sac(mesh, poses, pts, rgb, diameter, cfg)
    return rebase_to_original(pose, tf_to_center), tm.t


def _mesh_path(mesh_root, dataset, backend, subdir, obj_id):
    """Paths of the mesh and of its pose in the reference camera."""
    d = os.path.join(mesh_root, dataset, backend)
    d = os.path.join(d if os.path.isdir(d) else os.path.join(mesh_root, dataset), subdir)
    return (os.path.join(d, f'final_mesh_{obj_id}.{_MESH_EXT[backend]}'),
            os.path.join(d, f'{obj_id}_initial_pose.txt'))


def run(args, cfg):
    """Evaluate one benchmark (args.dataset). Returns its BOP AR in percent."""
    import torch
    import nvdiffrast.torch as dr          # the VSD renderer of the evaluator needs a CUDA context
    from tqdm import tqdm
    from pytorch_lightning import seed_everything
    from datasets.base_pose import PosePairDataset, DATASET_CONFIGS
    from helpers import is_anchor_query, eval_cls_id
    from evaluator import EvaluatorOryon

    if args.dataset not in DATASET_CONFIGS:
        raise SystemExit(f'Unknown dataset {args.dataset!r}')
    seed_everything(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    pair_dataset = PosePairDataset(args.dataset)
    dr.RasterizeCudaContext()
    raw = pair_dataset.dataset
    is_aq = is_anchor_query(raw)          # one reference per object (else: one per query pair)
    evaluator = EvaluatorOryon(None if is_aq else raw.eval_root, compute_vsd=True, dataset=args.dataset)
    if is_aq:
        evaluator.add_object_info(*raw.get_object_info())

    mesh_cache = {}                       # reference -> (mesh, tf_to_center, diameter, ref_pts, pose_ref)
    gen_t, refine_t = [], []
    end = args.e if args.e is not None else len(pair_dataset)
    first = True
    # [walltime]: wall time of the frame loop per query -- loading the frame and computing the
    # metrics included, model loading and the first (warm-up) query excluded.
    t_start = None; n_seen = 0
    for idx in tqdm(range(args.s, end, args.stride), desc=f'pose-{args.dataset}'):
        n_seen += 1
        if n_seen == 2:
            t_start = time.perf_counter()
        seed_everything(idx + args.seed_offset)
        pair = pair_dataset[idx]
        if pair is None:
            continue
        anchor, query = pair['anchor'], pair['query']
        obj_id, instance_id = pair['obj_id'], pair['instance_id']
        subdir = str(obj_id) if is_aq else raw.anchor_subdir(idx)

        if subdir not in mesh_cache:
            mesh_file, pose_file = _mesh_path(args.mesh_root, args.dataset, args.backend, subdir, obj_id)
            if not (os.path.isfile(mesh_file) and os.path.isfile(pose_file)):
                print(f'[skip] missing mesh at {mesh_file}', file=sys.stderr)
                continue
            mesh, tf_to_center, diameter = load_reference_mesh(mesh_file)
            ref_pts, _, _ = sample_surface_points(mesh, args.n_mesh_pts, seed=zlib.crc32(subdir.encode()) & 0xffff)
            mesh_cache[subdir] = (mesh, tf_to_center, diameter, ref_pts, np.loadtxt(pose_file))
        mesh, tf_to_center, diameter, ref_pts, pose_ref = mesh_cache[subdir]

        frame = {'K': query['K'], 'rgb': query['rgb'], 'depth': query['depth'],
                 'mask': query['mask'].astype(bool)}
        pose_q, timings = estimate_pose(mesh, tf_to_center, diameter, ref_pts, frame, cfg, _Timer())
        if 'gen' in timings:
            if first:
                first = False             # the first query compiles the kernels; not timed
            else:
                gen_t.append(timings['gen']); refine_t.append(timings.get('refine', 0.0))

        # relative pose reference -> query, then onto the ground-truth pose of the reference
        gt_pose_q = query['gt_pose'].astype(np.float32)
        pose_rel = pose_q @ np.linalg.inv(pose_ref)
        pred_q = pose_rel @ anchor['gt_pose'].astype(np.float32)
        evaluator.register_test({
            'pred_pose': torch.from_numpy(pred_q.astype(np.float32)).unsqueeze(0),
            'gt_pose': torch.from_numpy(gt_pose_q).unsqueeze(0),
            'pred_pose_rel': torch.from_numpy(pose_rel.astype(np.float32)).unsqueeze(0),
            'gt_pose_rel': [pair['rel_pose']],
            'pred_pose_anchor': [pose_ref],
            'cls_id': [eval_cls_id(obj_id, raw)], 'camera': [query['K']],
            'depth': [query['depth']], 'instance_id': [instance_id],
        })

    report_stats()
    wall = ((time.perf_counter() - t_start) / max(n_seen - 1, 1) * 1e3
            if t_start is not None else float('nan'))
    print(f'[walltime] mean {wall:.1f} ms/sample over {max(n_seen - 1, 0)} '
          f'(excl model load + 1st warm-up sample)', flush=True)
    return _summarize(args, evaluator, gen_t, refine_t)


def _summarize(args, evaluator, gen_t, refine_t):
    """Write summary.csv / poses.npz of the benchmark and timing_ar.csv; print one result line."""
    save_root = args.save_dir or os.path.join('results', args.dataset)
    out_dir = os.path.join(save_root, METHOD)
    os.makedirs(out_dir, exist_ok=True)
    evaluator.test_summary(save_path=out_dir); evaluator.save_detailed(out_dir)
    ar_list = evaluator.metrics.get('AR') or []
    ar = float(np.mean(ar_list) * 100.0) if ar_list else float('nan')
    gen = float(np.mean(gen_t)) * 1e3 if gen_t else float('nan')
    ref = float(np.mean(refine_t)) * 1e3 if refine_t else 0.0
    print('\n' + '=' * 74)
    print(f'dataset={args.dataset}  n={len(gen_t)}  gen/refine = {gen:.1f} / {ref:.1f} ms')
    print(f'{"method":<16}{"AR (%)":>9}{"n":>7}{"time ms":>10}')
    print('-' * 74)
    print(f'{METHOD:<16}{ar:>9.2f}{len(ar_list):>7}{gen + ref:>10.1f}')
    print('=' * 74)
    row = dict(dataset=args.dataset, selector=METHOD, AR=round(ar, 2), n=len(ar_list),
               avg_gen_ms=round(gen, 2), avg_refine_ms=round(ref, 2), wall_ms=round(gen + ref, 2))
    with open(os.path.join(save_root, 'timing_ar.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader(); w.writerow(row)
    print(f'[saved] {save_root}/timing_ar.csv')
    return ar


def main():
    p = argparse.ArgumentParser(description='Model-free 6D pose estimation from one reference view (DCF-SAC).')
    p.add_argument('--dataset', nargs='+', required=True,
                   help='one or more of: ycbv lm nocs toyl ho3d ycbineoat  (or "all"). '
                        'nocs = REAL275, toyl = Toyota-Light.')
    p.add_argument('--mesh_root', default=MESH_ROOT,
                   help='root of the reconstructed reference meshes. '
                        'Default: reconstruction/reconstructed_meshes (env MESH_ROOT overrides).')
    p.add_argument('--backend', default='affordancergbd', choices=list(_MESH_EXT),
                   help='sub-folder and file type of the meshes: affordancergbd (.glb, default) or instantmesh (.obj).')
    p.add_argument('--stride', type=int, default=1,
                   help='evaluate every N-th query; 1 (default) = the full split, as in the paper.')
    p.add_argument('--s', type=int, default=0, help='first query index')
    p.add_argument('--e', type=int, default=None, help='end query index (exclusive)')
    p.add_argument('--save_dir', default='results', help='output root; one sub-folder per dataset')
    p.add_argument('--seed_offset', type=int, default=0,
                   help='added to the seed of every query; 0, 1, 2 are the three seeds of the paper.')
    # ---- hyperparameters (Tab. 26 of the paper) -------------------------------------------
    p.add_argument('--n_mesh_pts', type=int, default=2048,
                   help='points sampled on the reference mesh (m). For the ablation, also pass '
                        '--proc dgedi_mesh_n_pts=<m>.')
    p.add_argument('--sdf_res', type=int, default=64, help='lattice resolution R of the fields.')
    p.add_argument('--trunc_b', type=float, default=0.010,
                   help='distance truncation theta_d in metres (default 0.010 = 10 mm).')
    p.add_argument('--trunc_c', type=float, default=0.40,
                   help='color truncation theta_c, RGB in [0, 1] (default 0.40).')
    p.add_argument('--seq_alpha', type=float, default=0.25,
                   help='color weight alpha of the cost J = J_d + alpha * J_c (default 0.25).')
    p.add_argument('--seq_tau', type=float, default=0.05,
                   help='admission and termination margin tau of the early stopping (default 0.05). '
                        'A very large value refines every hypothesis.')
    p.add_argument('--refine_iters', type=int, default=8,
                   help='maximum number of ICP iterations L (default 8).')
    p.add_argument('--proc', nargs='*', default=[],
                   help='override entries of the generation settings as key=value, e.g. '
                        'n_hyp=40000 n_triples=40000 tol=0.1 dgedi_cam_n_pts=1024 '
                        'sim=geotransformer (the last one needs GeoTransformer, see '
                        'matching/README.md).')
    # ---- ablations of the paper (the default is the paper setting) -----------------------
    p.add_argument('--sdf_kind', default='trilinear', choices=['trilinear', 'gradaug', 'tricubic', 'adf'],
                   help='read-out of the distance field in the cost: trilinear (default), gradaug '
                        '(gradient-augmented), tricubic, adf (adaptive distance field).')
    p.add_argument('--color_bake', default='face', choices=['face', 'bary'],
                   help='color stored in the field: face (default, color of the closest face) or '
                        'bary (barycentric interpolation of its vertex colors).')
    p.add_argument('--color_grad', action='store_true',
                   help='face color + gradient: first-order color read-out in the cost.')
    p.add_argument('--color_space', default='rgb', choices=['rgb', 'chroma', 'logchroma'],
                   help='color space of the color term of the cost (default rgb).')
    p.add_argument('--color_read', default='plain', choices=['plain', 'projected'],
                   help='where the color is read: plain (default, at the query point) or projected '
                        '(at its closest surface point).')
    p.add_argument('--color_nfade', type=float, default=0.0,
                   help='> 0: normal-fade read-out, color term weighted by exp(-e^2 / 2 sigma^2) with '
                        'sigma = color_nfade * diameter (0 = off, default).')
    args = p.parse_args()

    for kv in args.proc:
        k, v = kv.split('=', 1)
        if k not in _PROC:
            raise SystemExit(f'--proc: unknown key {k!r}; known keys: {", ".join(_PROC)}')
        old = _PROC[k]
        _PROC[k] = type(old)(v)
        print(f'[proc] {k}: {old} -> {_PROC[k]}')
    cfg = DCFSACConfig(alpha=args.seq_alpha, theta_d=args.trunc_b, theta_c=args.trunc_c,
                       tau=args.seq_tau, iters=args.refine_iters, res=args.sdf_res,
                       sdf_kind=args.sdf_kind, color_bake=args.color_bake, color_space=args.color_space,
                       color_read=args.color_read, color_grad=args.color_grad,
                       color_nfade=args.color_nfade)

    datasets = DATASETS if args.dataset == ['all'] else args.dataset
    base_save = args.save_dir
    ar = {}
    for ds in datasets:
        args.dataset = ds
        args.save_dir = os.path.join(base_save, ds) if base_save else None
        ar[ds] = run(args, cfg)
    if len(datasets) > 1:
        print('\n' + '=' * 30)
        for ds in datasets:
            print(f'{ds:<12}{ar[ds]:>10.2f}')
        print('-' * 30)
        print(f'{"mean":<12}{sum(ar.values()) / len(ar):>10.2f}')
        print('=' * 30)


if __name__ == '__main__':
    main()
