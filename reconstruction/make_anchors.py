"""Reconstruct the reference meshes of the paper on the six benchmarks.

A thin wrapper around run_anchor.py: it picks the reference views that have no mesh yet, shards
them over the GPUs, retries failures once (a view can run out of GPU memory), and prints the
seconds per mesh.

    python reconstruction/make_anchors.py --ckpt_dir <ckpts> --gpus 0,1
    python reconstruction/make_anchors.py --ckpt_dir <ckpts> --datasets lm --limit 10      # speed check

REAL275 (nocs) and Toyota-Light (toyl) pair each of their 2000 queries with a reference view, and
many pairs share one. Each unique view is reconstructed once and the other pairs are symlinked to it.

Run it in the reconstruction environment (reconstruction/env/install.sh); see reconstruction/README.md.
"""
import argparse
import os
import subprocess
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)

# The generator of the paper: Affostruction with the sparse-structure flow transformer trained
# with 3D rotation augmentation (1M steps) and its matching sparse-structure decoder.
SS_FLOW = 'ss_dit_scratch_resampled_camfix/step1000000.pt'
VAE = 'ss_vae_rotaug_resampled/decoder_ema0.9999_step0050000.pt'
DATASETS = ['ho3d', 'ycbineoat', 'ycbv', 'lm', 'nocs', 'toyl']
PAIR_DATASETS = ('nocs', 'toyl')
BACKEND = 'affordancergbd'


def pair_views(ds):
    """(scene, image, object) of each reference view -> the pair indices that use it."""
    from datasets.base_pose import PosePairDataset
    groups = {}
    for i, inst in enumerate(PosePairDataset(ds).dataset.instances):
        groups.setdefault((inst.scene_a, inst.img_a, str(inst.obj_id)), []).append(i)
    return groups


def mesh_file(base, subdir, obj):
    return os.path.join(base, subdir, f'final_mesh_{obj}.glb')


def plan(ds, root):
    """Indices to pass to run_anchor.py that have no mesh yet."""
    base = os.path.join(root, ds, BACKEND)
    if ds in PAIR_DATASETS:
        return [group[0] for (_, _, obj), group in pair_views(ds).items()
                if not any(os.path.isfile(mesh_file(base, str(i), obj)) for i in group)]
    from datasets.base_pose import PoseAnchorDataset
    from run_anchor import _rebuild_bop_anchors, resolve_save_path
    anchors = PoseAnchorDataset(ds)
    _rebuild_bop_anchors(anchors)
    args = argparse.Namespace(anchor_root=root, dataset=ds, backend=BACKEND)
    todo = []
    for i in range(len(anchors)):
        obj = str(anchors[i]['obj_id'])
        if not os.path.isfile(os.path.join(resolve_save_path(args, anchors, i, obj), f'final_mesh_{obj}.glb')):
            todo.append(i)
    return todo


def link_pairs(ds, base):
    """Symlink every pair of a view to the pair folder holding that view's mesh."""
    made = 0
    for (_, _, obj), group in pair_views(ds).items():
        have = [i for i in group if os.path.isfile(mesh_file(base, str(i), obj))]
        if have:
            for i in group:
                d = os.path.join(base, str(i))
                if not os.path.lexists(d):
                    os.symlink(str(have[0]), d)
                    made += 1
    return made


def reconstruct(ds, indices, a, root):
    """Run one run_anchor.py per GPU and wait for them."""
    os.makedirs(os.path.join(a.out, 'logs'), exist_ok=True)
    env = dict(os.environ, SPCONV_ALGO='native', HF_HUB_OFFLINE='1',
               HF_HOME=os.path.join(a.ckpt_dir, 'hf'), TORCH_HOME=os.path.join(a.ckpt_dir, 'torch'),
               PATH=os.path.dirname(sys.executable) + ':' + os.environ.get('PATH', ''))  # ninja, for nvdiffrast
    gpus = a.gpus.split(',')
    procs = []
    for k, gpu in enumerate(gpus):
        sub = indices[k::len(gpus)]
        if not sub:
            continue
        cmd = [sys.executable, os.path.join(_THIS, 'run_anchor.py'), '--dataset', ds,
               '--anchor_root', root, '--indices', ','.join(map(str, sub)),
               '--model_path', os.path.join(a.ckpt_dir, 'affostruction', 'pretrained'),
               '--ss_ckpt', os.path.join(a.ckpt_dir, SS_FLOW),
               '--ss_vae_decoder', os.path.join(a.ckpt_dir, VAE),
               '--sam_mask_dir', os.path.join(a.ckpt_dir, 'sam_masks')]
        log = open(os.path.join(a.out, 'logs', f'{ds}_g{gpu}.log'), 'w')
        procs.append(subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt_dir', required=True, help='folder holding the checkpoints and sam_masks/ (see README)')
    p.add_argument('--out', default=os.path.join(_THIS, 'anchor_results'),
                   help='output root, laid out like reconstruction/reconstructed_meshes')
    p.add_argument('--datasets', default=','.join(DATASETS))
    p.add_argument('--gpus', default='0', help='comma-separated GPU ids, one process per GPU')
    p.add_argument('--limit', type=int, default=0, help='only the first N missing anchors per dataset (speed check)')
    a = p.parse_args()
    a.ckpt_dir = os.path.abspath(a.ckpt_dir)
    a.out = os.path.abspath(a.out)

    import run_anchor  # noqa: F401  (puts data/ and evaluation/ on sys.path)
    root = a.out
    ngpu = len(a.gpus.split(','))
    for ds in a.datasets.split(','):
        todo = plan(ds, root)[:a.limit or None]
        n, t0 = len(todo), time.time()
        print(f'[{ds}] {n} reference views to reconstruct', flush=True)
        for _ in range(2):  # the second pass retries the failures
            if todo:
                reconstruct(ds, todo, a, root)
                todo = [i for i in plan(ds, root) if i in todo]
        if n > len(todo):
            print(f'[{ds}] {n - len(todo)} meshes in {time.time() - t0:.0f} s on {ngpu} GPU(s): '
                  f'{(time.time() - t0) * ngpu / (n - len(todo)):.1f} GPU-s per mesh, model loading included', flush=True)
        if todo:
            print(f'[{ds}] FAILED references {todo}, see {a.out}/logs/; re-run to retry', flush=True)
        if ds in PAIR_DATASETS and not a.limit:
            print(f'[{ds}] {link_pairs(ds, os.path.join(root, ds, BACKEND))} duplicate pairs linked', flush=True)


if __name__ == '__main__':
    main()
