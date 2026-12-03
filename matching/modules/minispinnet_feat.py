"""MiniSpinNet (BUFFER, Ao et al. 2023) per-point descriptors for the `sim` stage (descriptor ablation).

`minispinnet_similarity(mesh, cam, cfg) -> (S, mesh_used, cam_used)`: both clouds are subsampled to
cfg['minispinnet_n_pts'] (the per-point 512-pt patch embedding OOMs a 24 GB GPU on dense clouds),
each point gets a 32-d L2-normalised descriptor over a patch of radius cfg['des_r'] (metres; run
resolves it as 0.3 * diameter), and S is their cosine similarity. cfg['align'] == 'local' aligns
each patch to its own reference axis, which makes the descriptor rotation invariant -- required
because reference and query live in different frames. Weights: RAP's mini_spinnet_t.pth (the
descriptor half of the BUFFER checkpoint).
"""
import os
import sys
import numpy as np
import torch

_RAP = os.environ.get('RAP_ROOT', os.path.expanduser('~/RAP'))
_MODEL = {}        # device -> model


def _desc(pts, cfg):
    dev = pts.device
    if dev not in _MODEL:
        sp = os.path.join(_RAP, 'dataset_process', 'utils')
        for p in (sp, os.path.join(sp, 'spinnet')):
            if p not in sys.path:
                sys.path.insert(0, p)
        from spinnet.patch_embedder import MiniSpinNet
        model = MiniSpinNet(num_points_per_patch=512, rad_n=3, azi_n=20,
                            ele_n=7, delta=0.8, voxel_sample=10).to(dev).eval()
        sd = torch.load(os.path.join(_RAP, 'weights', 'mini_spinnet_t.pth'),
                        map_location=dev, weights_only=False)
        model.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('Desc.')}, strict=False)
        _MODEL[dev] = model
    model = _MODEL[dev]
    glob_z = cfg.get('align', 'local') == 'global'
    pb = pts.unsqueeze(0)
    out = []
    with torch.no_grad():
        for a in range(0, len(pts), 1024):               # chunk keypoints
            kp = pts[a:a + 1024].unsqueeze(0)
            out.append(model(pts=pb, kpts=kp, des_r=cfg['des_r'],
                             is_aligned_to_global_z=glob_z)['desc'])
    return torch.cat(out, 0)


def minispinnet_similarity(mesh, cam, cfg):
    n = int(cfg.get('minispinnet_n_pts', 2048))
    rng = np.random.default_rng(0)

    def _sub(x):
        if len(x) <= n:
            return x
        idx = rng.choice(len(x), n, replace=False)
        return x[torch.as_tensor(idx, device=x.device)]

    mesh_u, cam_u = _sub(mesh), _sub(cam)
    S = _desc(mesh_u, cfg) @ _desc(cam_u, cfg).T
    return S, mesh_u, cam_u
