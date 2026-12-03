"""dGeDi per-point descriptors Φ (§3.3.1).

dGeDi (Hamza et al., IROS 2025) distills GeDi into a Point Transformer V3 student. Both point sets
are subsampled, centered and divided by the diameter of the reference points before the network;
`dgedi_similarity(ref, query, cfg)` returns the cosine-similarity matrix S (m, n) and the
subsampled points (in metres) that S indexes.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_MATCHING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # matching/ (parent of modules/)
_DGEDI = os.path.join(_MATCHING, 'feature_extractor', 'dGeDi')
_CFG = os.path.join(_DGEDI, 'config_dgedi.yaml')
_CACHE = {}        # mode -> dgedi model


def _load(cfg):
    mode = cfg.get('dgedi_mode', 'multi_scale')
    if mode not in _CACHE:
        if _DGEDI not in sys.path:
            sys.path.insert(0, _DGEDI)
        import yaml
        from core.dgedi_distilled import dgedi      # avoid dGeDi's `utils` (name clash)
        with open(_CFG) as f:
            y = yaml.safe_load(f)
        mc = dict(y[mode]['model_config'])
        mc['weights_path'] = os.path.join(_DGEDI, y[mode]['weights_path'])
        mc['enable_flash'] = bool(cfg.get('dgedi_flash', False))   # no flash-attn dep
        _CACHE[mode] = dgedi({'query': mc, 'device': cfg.get('device', 'cuda')})
    return _CACHE[mode]


def _feats(model, pts_np, device):
    pts = torch.from_numpy(np.ascontiguousarray(pts_np, np.float32)).to(device)
    offsets = torch.tensor([0, pts.shape[0]], dtype=torch.long, device=device)
    with torch.no_grad():
        return model.compute_feats_in_batch_variable_length(pts, offsets)   # (N,dim)


def dgedi_similarity(mesh_np, cam_np, cfg):
    device = torch.device(cfg.get('device', 'cuda'))
    model = _load(cfg)
    rng = np.random.default_rng(0)
    n = int(cfg.get('dgedi_n_pts', 2048))
    n_m = int(cfg.get('dgedi_mesh_n_pts', 0) or n)   # separate mesh cap (0 -> shared n)
    n_c = int(cfg.get('dgedi_cam_n_pts', 0) or n)    # separate cam/query cap (0 -> shared n)
    mesh_np = np.asarray(mesh_np, np.float32)
    cam_np = np.asarray(cam_np, np.float32)

    def _idx(N, k):
        if N <= k:
            return np.arange(N)
        return rng.choice(N, k, replace=False)
    mi, ci = _idx(len(mesh_np), n_m), _idx(len(cam_np), n_c)
    mesh, cam = mesh_np[mi], cam_np[ci]

    # shared scale = mesh diameter (dGeDi normalizes both clouds by the query
    # diameter, centering each independently). diameter = max pairwise distance.
    mt0 = torch.from_numpy(mesh).to(device)
    diam = float(torch.cdist(mt0, mt0).max()) + 1e-9
    mn = (mesh - mesh.mean(0)) / diam
    cn = (cam - cam.mean(0)) / diam

    fm = _feats(model, mn, device).float()
    fc = _feats(model, cn, device).float()
    S = F.normalize(fm, dim=1) @ F.normalize(fc, dim=1).T            # (M,N) cos in [-1,1]

    mt = torch.as_tensor(mesh, device=device, dtype=torch.float32)
    ct = torch.as_tensor(cam, device=device, dtype=torch.float32)
    return S, mt, ct
