"""GeoTransformer per-point descriptors for the descriptor ablation (`--proc sim=geotransformer`).

Exposes `geo_similarity(mesh_np, cam_np, cfg) -> (S, mesh_used, cam_used)`:
  S          (M',N') torch  cosine similarity, mesh rows × cam cols
  mesh_used  (M',3)   torch  ORIGINAL metric coords aligned to S rows
  cam_used   (N',3)   torch  ORIGINAL metric coords aligned to S cols

Only the KPFCNN backbone runs (no superpoint matching / sinkhorn / LGR).
Features are computed in a normalized frame (the model's training scale) but the
returned points are mapped back to the input metric frame, so the downstream
Kabsch solve stays in the centered-mesh→camera frame.

cfg keys:
  geo_variant 'modelnet' | '3dmatch'   which pretrained backbone
  geo_level   'fine' | 'coarse'        stage-0 backbone feats vs geometric-
                                       transformer superpoint feats
  geo_n_pts   int                      points per cloud fed to the backbone
                                       (~training density; too many is OOD)
  geo_full    bool                     decouple feature density from sampling
                                       density: compute feats on geo_n_pts, then
                                       propagate to the FULL input clouds by NN
                                       so the downstream sampler gets all points
  geo_weights str | None               override checkpoint path

NOTE: only ONE variant may be loaded per process — the GeoTransformer experiment
dirs use bare `from backbone import` / `from config import`, so two variants
would collide. Compare variants in separate processes.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

# repo holding the built extension, the experiment dirs and the weights
_FE = os.environ.get('GEOTRANSFORMER_ROOT', os.path.expanduser('~/GeoTransformer'))
_VARIANTS = {
    'modelnet': ('geotransformer.modelnet.rpmnet.stage4.gse.k3.max.oacl.stage2.sinkhorn',
                 'geotransformer-modelnet.pth.tar'),
    '3dmatch': ('geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn',
                'geotransformer-3dmatch.pth.tar'),
}

_CACHE = {}        # variant -> (model, gcfg)
_LOADED = None     # the single variant loaded in this process


def _load(device, variant, weights):
    global _LOADED
    if variant in _CACHE:
        return _CACHE[variant]
    if _LOADED is not None and _LOADED != variant:
        raise RuntimeError(f"GeoTransformer variant '{_LOADED}' already loaded; "
                           f"cannot also load '{variant}' in one process.")
    exp_name, default_w = _VARIANTS[variant]
    if _FE not in sys.path:
        sys.path.insert(0, _FE)                        # the geotransformer package (compiled ext)
    exp = os.path.join(_FE, 'experiments', exp_name)
    if exp not in sys.path:
        sys.path.insert(0, exp)
    from config import make_cfg
    from model import create_model
    gcfg = make_cfg()
    model = create_model(gcfg).to(device).eval()
    w = weights or os.path.join(_FE, 'weights', default_w)
    model.load_state_dict(torch.load(w, map_location='cpu')['model'])
    _CACHE[variant] = (model, gcfg)
    _LOADED = variant
    return _CACHE[variant]


def _subsample(x, n, rng):
    return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]


def geo_similarity(mesh_np, cam_np, cfg):
    device = torch.device(cfg.get('device', 'cuda'))
    variant = cfg.get('geo_variant', 'modelnet')
    model, gcfg = _load(device, variant, cfg.get('geo_weights'))
    from geotransformer.utils.data import (registration_collate_fn_stack_mode,
                                           calibrate_neighbors_stack_mode)
    from geotransformer.utils.torch import to_cuda

    mesh_full = np.asarray(mesh_np, np.float32)
    cam_full = np.asarray(cam_np, np.float32)
    rng = np.random.default_rng(0)
    n = int(cfg.get('geo_n_pts', 1024))
    mesh_s = _subsample(mesh_full, n, rng)
    cam_s = _subsample(cam_full, n, rng)

    # normalize each cloud so the object spans the backbone's training scale:
    # target radius = 20 * init_voxel_size  (modelnet 0.05→1.0 unit sphere;
    # 3dmatch 0.025→0.5). shared scale = mesh radius. local descriptor → centering
    # per-cloud is fine (the clouds live in different frames anyway).
    target_r = 20.0 * gcfg.backbone.init_voxel_size
    mc = mesh_full.mean(0)
    scale = (float(np.linalg.norm(mesh_full - mc, axis=1).max()) + 1e-9) / target_r
    cc = cam_full.mean(0)
    ref = ((mesh_s - mc) / scale).astype(np.float32)
    src = ((cam_s - cc) / scale).astype(np.float32)

    data = {'ref_points': ref, 'src_points': src,
            'ref_feats': np.ones((len(ref), 1), np.float32),
            'src_feats': np.ones((len(src), 1), np.float32),
            'transform': np.eye(4, dtype=np.float32)}
    nl = calibrate_neighbors_stack_mode(
        [data], registration_collate_fn_stack_mode,
        gcfg.backbone.num_stages, gcfg.backbone.init_voxel_size, gcfg.backbone.init_radius)
    dd = registration_collate_fn_stack_mode(
        [data], gcfg.backbone.num_stages, gcfg.backbone.init_voxel_size,
        gcfg.backbone.init_radius, nl)
    dd = to_cuda(dd)

    level = cfg.get('geo_level', 'fine')
    with torch.no_grad():
        feats_list = model.backbone(dd['features'], dd)
        # The KPConvFPN decoder may not reach stage 0: feats_list[0] lives at
        # stage (num_stages - len(feats_list))  (0 for modelnet/3 stages,
        # 1 for 3dmatch/4 stages). feats_list[-1] is always the coarsest stage.
        ns = gcfg.backbone.num_stages
        if level == 'coarse':
            st, feats = ns - 1, feats_list[-1]
        else:
            st, feats = ns - len(feats_list), feats_list[0]
        rlen = dd['lengths'][st][0].item()
        pts = dd['points'][st]
        rf, sf = feats[:rlen], feats[rlen:]
        rp, sp = pts[:rlen], pts[rlen:]
        if level == 'coarse':
            rf, sf = model.transformer(rp[None], sp[None], rf[None], sf[None])
            rf, sf = rf[0], sf[0]

        if cfg.get('geo_full', False):
            # propagate stage features to the FULL input clouds by nearest
            # neighbour (normalized frame) → downstream sampler gets all points
            mn = torch.as_tensor((mesh_full - mc) / scale, device=device, dtype=torch.float32)
            cn = torch.as_tensor((cam_full - cc) / scale, device=device, dtype=torch.float32)
            rf = rf[torch.cdist(mn, rp).argmin(1)]
            sf = sf[torch.cdist(cn, sp).argmin(1)]
            mesh_used = torch.as_tensor(mesh_full, device=device, dtype=torch.float32)
            cam_used = torch.as_tensor(cam_full, device=device, dtype=torch.float32)
        else:
            mc_t = torch.as_tensor(mc, device=device, dtype=torch.float32)
            cc_t = torch.as_tensor(cc, device=device, dtype=torch.float32)
            mesh_used = (rp * scale + mc_t).float()
            cam_used = (sp * scale + cc_t).float()

        S = F.normalize(rf, dim=1) @ F.normalize(sf, dim=1).T   # (M',N') mesh × cam
    return S, mesh_used, cam_used


def _build_data_dict(mesh_np, cam_np, gcfg, cfg):
    """Shared input prep: subsample, unit-sphere-normalize each cloud to the
    backbone training scale, build the stacked-mode collate dict. Returns
    (dd, mc, cc, scale) so callers can map model outputs back to metric frame."""
    from geotransformer.utils.data import (registration_collate_fn_stack_mode,
                                           calibrate_neighbors_stack_mode)
    from geotransformer.utils.torch import to_cuda
    mesh_full = np.asarray(mesh_np, np.float32)
    cam_full = np.asarray(cam_np, np.float32)
    rng = np.random.default_rng(0)
    n = int(cfg.get('geo_n_pts', 1024))
    mesh_s = _subsample(mesh_full, n, rng)
    cam_s = _subsample(cam_full, n, rng)
    target_r = 20.0 * gcfg.backbone.init_voxel_size
    mc = mesh_full.mean(0)
    scale = (float(np.linalg.norm(mesh_full - mc, axis=1).max()) + 1e-9) / target_r
    cc = cam_full.mean(0)
    ref = ((mesh_s - mc) / scale).astype(np.float32)
    src = ((cam_s - cc) / scale).astype(np.float32)
    data = {'ref_points': ref, 'src_points': src,
            'ref_feats': np.ones((len(ref), 1), np.float32),
            'src_feats': np.ones((len(src), 1), np.float32),
            'transform': np.eye(4, dtype=np.float32)}
    nl = calibrate_neighbors_stack_mode(
        [data], registration_collate_fn_stack_mode,
        gcfg.backbone.num_stages, gcfg.backbone.init_voxel_size, gcfg.backbone.init_radius)
    dd = registration_collate_fn_stack_mode(
        [data], gcfg.backbone.num_stages, gcfg.backbone.init_voxel_size,
        gcfg.backbone.init_radius, nl)
    dd = to_cuda(dd)
    return dd, mc, cc, scale


def geo_correspondences(mesh_np, cam_np, cfg):
    """Full GeoTransformer matcher → the model's predicted dense point
    correspondences (NOT raw backbone cosine).

    Runs the complete pipeline — Geometric Transformer (geom self/cross attn) →
    superpoint matching (dual-normalized top-k) → optimal transport (Sinkhorn,
    per-patch) → mutual-topk point matching → LGR. This is the trained *matcher*:
    the dense correspondences have a far higher inlier ratio than cosine top-k.

    Returns (ref_corr, src_corr, scores), all torch on cuda, in the INPUT METRIC
    frame (mapped back from the model's normalized frame):
      ref_corr (C,3)  matched MESH points
      src_corr (C,3)  matched CAM  points   (ref_corr[i] ↔ src_corr[i])
      scores   (C,)   per-correspondence confidence (from the LGR/OT layer)
    """
    device = torch.device(cfg.get('device', 'cuda'))
    variant = cfg.get('geo_variant', 'modelnet')
    model, gcfg = _load(device, variant, cfg.get('geo_weights'))
    dd, mc, cc, scale = _build_data_dict(mesh_np, cam_np, gcfg, cfg)
    with torch.no_grad():
        out = model(dd)                                  # full forward (eval: no GT used)
    ref_corr = out['ref_corr_points']                    # (C,3) normalized, mesh side
    src_corr = out['src_corr_points']                    # (C,3) normalized, cam  side
    scores = out['corr_scores']                          # (C,)
    mc_t = torch.as_tensor(mc, device=ref_corr.device, dtype=torch.float32)
    cc_t = torch.as_tensor(cc, device=src_corr.device, dtype=torch.float32)
    ref_m = (ref_corr * scale + mc_t).float()
    src_m = (src_corr * scale + cc_t).float()
    return ref_m, src_m, scores.float()
