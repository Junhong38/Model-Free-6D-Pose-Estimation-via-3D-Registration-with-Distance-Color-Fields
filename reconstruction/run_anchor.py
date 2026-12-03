"""Reconstruct reference meshes with the generator of the paper and save their reference poses.

For each reference view of a dataset: clean the masked depth, crop the object, run Affostruction
(sparse-structure flow transformer trained with 3D rotation augmentation and its matching decoder,
then the stock structured-latent stage), and write the textured mesh in metric units together with
its pose in the reference camera. The object is generated in the frame of the reference camera, so
no alignment step is needed afterwards.

    python reconstruction/run_anchor.py --dataset lm --anchor_root <out> \\
        --model_path <ckpts>/affostruction/pretrained \\
        --ss_ckpt <ckpts>/ss_dit_scratch_resampled_camfix/step1000000.pt \\
        --ss_vae_decoder <ckpts>/ss_vae_rotaug_resampled/decoder_ema0.9999_step0050000.pt \\
        --sam_mask_dir <ckpts>/sam_masks

make_anchors.py runs this over the six benchmarks and several GPUs; see reconstruction/README.md.

Outputs, in <anchor_root>/<dataset>/affordancergbd/<reference>/:
    final_mesh_<obj>.glb        textured mesh, metric
    <obj>_initial_pose.txt      4x4 pose of the mesh in the reference camera
    crop_*.png / .npy, original_*  the cropped inputs given to the generator
"""
import argparse
import json
import os
import random
import sys
import traceback

# must be set before torch creates its CUDA context (torch.use_deterministic_algorithms below)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
from tqdm import tqdm

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
for _p in [os.path.join(_THIS_DIR, 'third_party'), os.path.join(_PROJECT_DIR, 'evaluation'),
           os.path.join(_PROJECT_DIR, 'data'), _THIS_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datasets.base_pose import PoseAnchorDataset, DATASET_CONFIGS
from helpers import is_anchor_query

BACKEND = 'affordancergbd'            # name of the sub-folder the meshes are written to

# Settings of the paper.
CROP_PADDING = 1.22                   # square crop around the mask, relative to its bounding box
SPHERE_RATIO = 1.2                    # depth cleaning: keep points within 1.2 * (estimated diameter / 2)
DEPTH_ANCHOR = 'half'                 # placement of the visible surface along the depth axis of the cube
MIN_VALID_PX = 200                    # a reference needs this many valid depth pixels ...
MAX_Z_RATIO = 2.0                     # ... and a depth extent of at most 2x its in-plane extent
DEPTH_CHAIN = ['sphere', 'gradient_prop', 'median_window', 'erode_fill']   # depth cleaning modes, tried in order
# parameters of the fallback modes of the depth cleaning (_preprocess_depth)
_DEPTH_ARGS = argparse.Namespace(depth_mode='sphere', median_window=0.1, barrier_dilate=5,
                                 grad_cc_thresh=0.05, grad_cc_band_radius=10)


def _rebuild_bop_anchors(anchor_dataset):
    """LINEMOD and YCB-V have one reference per (scene, object). Rebuild the reference list of the
    dataset wrapper with that key, so that each <scene>/<object> folder gets its own mesh."""
    from datasets.bop import BOPRefDataset
    raw = anchor_dataset.dataset
    if not isinstance(raw, BOPRefDataset):
        return
    anchors, seen = [], set()
    for idx in range(len(raw.data_list)):
        subdir = raw.anchor_subdir(idx)
        if subdir in seen:
            continue
        seen.add(subdir)
        obj_id = raw.get_ref_key(idx)[1]
        anchors.append(('ref', obj_id, idx))
    anchor_dataset._anchors = anchors
    anchor_dataset._cache = None

def _corrected_intrinsics(dataset, obj_id):
    """Corrected intrinsics of the reference camera, if reference_intrinsics/ has an entry.

    The HO3D and YCBInEOAT reference views come with intrinsics that do not match their images;
    reference_intrinsics/<dataset>/<object>.txt holds the corrected 3x3 matrices the paper uses."""
    path = os.path.join(_THIS_DIR, 'reference_intrinsics', dataset, f'{obj_id}.txt')
    return np.loadtxt(path).reshape(3, 3).astype(np.float32) if os.path.isfile(path) else None

def _seed_all(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Pin CUDA non-determinism. warn_only so ops without a deterministic
        # CUDA kernel fall back instead of erroring.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

def _seed_anchor(seed, i):
    """Per-anchor reseed so each anchor's model state is independent of the
    cumulative RNG state left by previous anchors in the same process."""
    s = seed + i
    random.seed(s)
    np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except ImportError:
        pass

def resolve_save_path(args, anchor_dataset, i, obj_id):
    """<anchor_root>/<dataset>/<backend>/<anchor_subdir>"""
    raw = anchor_dataset.dataset
    base = os.path.join(args.anchor_root, args.dataset, args.backend)
    if is_anchor_query(raw):
        return os.path.join(base, obj_id)
    # entry layouts: ('pair', idx) or ('ref'|'synth', obj_id, idx).
    entry = anchor_dataset._anchors[i]
    sub_idx = entry[1] if entry[0] == 'pair' else entry[2]
    return os.path.join(base, raw.anchor_subdir(sub_idx))

# ── Normalization of the generator ───────────────────────────────────────────

_AFFO_VOXEL_RES = 16  # matches Affostruction pretrained config

def _derive_crop_intrinsics_inline(orig_intr, orig_mask, crop_mask):
    """Find the square crop window by maximizing the mask IoU, then map the pinhole intrinsics of
    the image into the crop. Same routine as the loader of the generator."""
    from PIL import Image
    orig_H, orig_W = orig_mask.shape
    crop_H, crop_W = crop_mask.shape
    ys_o, xs_o = np.where(orig_mask > 0)
    ys_c, xs_c = np.where(crop_mask > 0)
    if xs_o.size == 0 or xs_c.size == 0:
        raise ValueError('Empty mask')
    orig_obj_cx = (xs_o.min() + xs_o.max() + 1) / 2.0
    orig_obj_cy = (ys_o.min() + ys_o.max() + 1) / 2.0
    scale_guess = (xs_c.max() - xs_c.min() + 1) / (xs_o.max() - xs_o.min() + 1)
    s_guess = int(round(crop_W / scale_guess))
    best_iou, best_rect = -1.0, None
    for S in range(max(1, s_guess - 30), s_guess + 31):
        left = int(round(orig_obj_cx - S / 2.0))
        top = int(round(orig_obj_cy - S / 2.0))
        if left < 0 or top < 0 or left + S > orig_W or top + S > orig_H:
            continue
        region = orig_mask[top:top+S, left:left+S]
        resized = np.array(Image.fromarray(region).resize((crop_W, crop_H), Image.NEAREST))
        inter = ((resized > 0) & (crop_mask > 0)).sum()
        union = ((resized > 0) | (crop_mask > 0)).sum()
        iou = float(inter) / float(union) if union > 0 else 0.0
        if iou > best_iou:
            best_iou, best_rect = iou, (left, top, S)
    if best_rect is None:
        raise ValueError('Could not find a valid crop region')
    left, top, S = best_rect
    scale = crop_W / S
    return {
        'fx': float(orig_intr['fx']) * scale,
        'fy': float(orig_intr['fy']) * scale,
        'cx': (float(orig_intr['cx']) - left) * scale,
        'cy': (float(orig_intr['cy']) - top) * scale,
    }

def _compute_affo_norm_from_anchor_dir(affo_dir, voxel_res=_AFFO_VOXEL_RES,
                                        anchor='front'):
    """Normalization the generator applied to the reference cloud: (centroid, scale, extent).

    Recomputed from the saved crop_depth.npy, crop_mask.png and original_intrinsics.json exactly as
    `_patch_depth_anchor` does inside the generator, so that the generated mesh can be brought back
    to metric units and placed in the reference camera. ``anchor`` must be the placement mode the
    generator ran with (the paper: 'half', see `_patch_depth_anchor`).

    Falls back to crop_geometry.json when the crop window cannot be recovered from the masks (the
    crop extends beyond the image). Also returns the extent of the observed cloud in the frame of
    the generator (X = X_cam, Y = Z_cam, Z = -Y_cam)."""
    import cv2
    import json
    with open(os.path.join(affo_dir, 'original_intrinsics.json')) as f:
        orig_intr = json.load(f)
    crop_depth = np.load(os.path.join(affo_dir, 'crop_depth.npy')).astype(np.float32)
    crop_mask = cv2.imread(os.path.join(affo_dir, 'crop_mask.png'), cv2.IMREAD_UNCHANGED)
    if crop_mask.ndim == 3:
        crop_mask = crop_mask[..., 0]
    orig_mask = cv2.imread(os.path.join(affo_dir, 'original_mask.png'), cv2.IMREAD_UNCHANGED)
    if orig_mask.ndim == 3:
        orig_mask = orig_mask[..., 0]
    try:
        intr = _derive_crop_intrinsics_inline(orig_intr, orig_mask, crop_mask)
    except ValueError:
        geom_path = os.path.join(affo_dir, 'crop_geometry.json')
        if not os.path.isfile(geom_path):
            raise
        with open(geom_path) as f:
            geom = json.load(f)
        x0c, y0c, crop_sz = geom['x0c'], geom['y0c'], geom['crop_sz']
        target_sz = crop_mask.shape[0]
        scale = target_sz / crop_sz
        intr = {
            'fx': float(orig_intr['fx']) * scale,
            'fy': float(orig_intr['fy']) * scale,
            'cx': (float(orig_intr['cx']) - x0c) * scale,
            'cy': (float(orig_intr['cy']) - y0c) * scale,
        }
    fx, fy = intr['fx'], intr['fy']
    cx_i, cy_i = intr['cx'], intr['cy']
    H, W = crop_depth.shape
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    valid = (crop_depth > 0) & (crop_mask > 0)
    if not valid.any():
        raise ValueError('Empty foreground')
    X = (xx - cx_i) * crop_depth / fx
    Y = (yy - cy_i) * crop_depth / fy
    xyz = np.stack([X, Y, crop_depth], axis=-1)[valid]
    pc_min, pc_max = xyz.min(0), xyz.max(0)
    in_plane = float(max(pc_max[0] - pc_min[0], pc_max[1] - pc_min[1]))
    if in_plane <= 0:
        raise ValueError('Degenerate in-plane extent')
    margin = 1.0 / voxel_res
    scale = (1.0 - 2.0 * margin) / in_plane
    front_anchor = -0.5 + margin
    cz_front = pc_min[2] - front_anchor / scale
    cz_center = (pc_min[2] + pc_max[2]) * 0.5
    if anchor == 'center':
        centroid_z = cz_center
    elif anchor == 'half':
        centroid_z = 0.5 * (cz_front + cz_center)
    else:
        centroid_z = cz_front
    centroid = np.array([
        (pc_min[0] + pc_max[0]) * 0.5,
        (pc_min[1] + pc_max[1]) * 0.5,
        centroid_z,
    ], dtype=np.float64)
    # AABB extent of the back-projected pts in the affo-world frame.
    # R_corrected = canonical c2w with cols 1,2 negated; rotates cam → world.
    R_corrected = np.array([[1, 0,  0],
                            [0, 0,  1],
                            [0, -1, 0]], dtype=np.float64)
    pts_world = (xyz - centroid) @ R_corrected.T  # metric units, world frame
    observed_extent_world = pts_world.max(0) - pts_world.min(0)
    return centroid, float(scale), observed_extent_world

_R_AFFO_TO_CAM = np.array([[1.0, 0.0,  0.0],
                           [0.0, 0.0, -1.0],
                           [0.0, 1.0,  0.0]], dtype=np.float64)

def _patch_depth_anchor(reconstruction_pipeline, anchor):
    """Set where the visible surface is placed along the depth axis of the generator's unit cube.

    The generator normalizes the reference cloud into [-0.5, 0.5]^3. Along the depth axis,
    'front' packs the visible surface at the front of the cube (the original behavior), 'center'
    centers the visible slab, and 'half' (the paper) places it midway between the two, which leaves
    room behind the surface for the unseen part without squeezing shallow objects. The method
    `_depth_to_voxel_coords_metric` of the pipeline is replaced by a copy that differs only in this
    depth centroid. `_compute_affo_norm_from_anchor_dir` must be called with the same mode.
    """
    import types
    assert anchor in ('front', 'center', 'half', 'route'), \
        f'unsupported anchor mode: {anchor}'

    def _override(self, depth_metric, alpha_mask, intrinsics,
                  transform_matrix, height, width):
        fx = float(intrinsics['fx']); fy = float(intrinsics['fy'])
        cx = float(intrinsics['cx']); cy = float(intrinsics['cy'])
        valid_mask = (depth_metric > 0) & (alpha_mask > 0)
        empty = (
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0, 2), dtype=np.float32),
            {'centroid': np.zeros(3, dtype=np.float32), 'scale': 1.0},
        )
        if not valid_mask.any():
            return empty

        y_coords, x_coords = np.meshgrid(
            np.arange(height), np.arange(width), indexing='ij')
        x_cam = (x_coords - cx) * depth_metric / fx
        y_cam = (y_coords - cy) * depth_metric / fy
        xyz_cam = np.stack([x_cam, y_cam, depth_metric], axis=-1)
        xyz_cam_valid = xyz_cam[valid_mask]

        pc_min = xyz_cam_valid.min(axis=0)
        pc_max = xyz_cam_valid.max(axis=0)
        in_plane_extent = float(max(pc_max[0] - pc_min[0], pc_max[1] - pc_min[1]))
        if in_plane_extent <= 0:
            return empty
        margin = 1.0 / self.voxel_resolution
        anchor_eff = (getattr(self, '_route_anchor_mode', 'half')
                      if anchor == 'route' else anchor)
        # the only difference from the original method: the centroid along the depth axis
        scale = (1.0 - 2.0 * margin) / in_plane_extent
        front_anchor_val = -0.5 + margin
        cz_front = pc_min[2] - front_anchor_val / scale
        cz_center = (pc_min[2] + pc_max[2]) * 0.5
        if anchor_eff == 'front':
            centroid_z = cz_front
        elif anchor_eff == 'center':
            centroid_z = cz_center
        else:  # 'half'
            centroid_z = 0.5 * (cz_front + cz_center)
        centroid = np.array(
            [
                (pc_min[0] + pc_max[0]) * 0.5,
                (pc_min[1] + pc_max[1]) * 0.5,
                centroid_z,
            ],
            dtype=xyz_cam_valid.dtype,
        )
        xyz_cam_valid = (xyz_cam_valid - centroid) * scale

        c2w = np.array(transform_matrix, dtype=np.float64)
        c2w_corrected = c2w.copy()
        c2w_corrected[:3, 1:3] *= -1
        xyz_cam_homo = np.concatenate(
            [xyz_cam_valid, np.ones((xyz_cam_valid.shape[0], 1))], axis=1)
        xyz_world = (xyz_cam_homo @ c2w_corrected.T)[:, :3]

        bounds_mask = (xyz_world >= -0.5) & (xyz_world <= 0.5)
        bounds_mask = bounds_mask.all(axis=1)
        xyz_world = xyz_world[bounds_mask]
        if xyz_world.shape[0] == 0:
            return empty

        voxel_coords = ((xyz_world + 0.5) * self.voxel_resolution).astype(np.int64)
        voxel_coords = np.clip(voxel_coords, 0, self.voxel_resolution - 1)

        valid_indices = np.argwhere(valid_mask)
        uv_coords = valid_indices[:, [1, 0]].astype(np.float32)
        uv_coords = uv_coords[bounds_mask]
        uv_coords[:, 0] = uv_coords[:, 0] / width * 2 - 1
        uv_coords[:, 1] = uv_coords[:, 1] / height * 2 - 1

        R = self.voxel_resolution
        voxel_codes = (voxel_coords[:, 0] * R * R
                       + voxel_coords[:, 1] * R + voxel_coords[:, 2])
        unique_codes, inverse_indices = np.unique(voxel_codes, return_inverse=True)
        num_unique = unique_codes.shape[0]
        unique_uv_coords = np.zeros((num_unique, 2), dtype=np.float32)
        for i in range(num_unique):
            m = inverse_indices == i
            unique_uv_coords[i] = uv_coords[m].mean(axis=0)
        unique_voxel_coords = np.zeros((num_unique, 3), dtype=np.int64)
        unique_voxel_coords[:, 0] = unique_codes // (R * R)
        unique_voxel_coords[:, 1] = (unique_codes % (R * R)) // R
        unique_voxel_coords[:, 2] = unique_codes % R

        norm_info = {
            'centroid': centroid.astype(np.float32),
            'scale': float(scale),
        }
        return unique_voxel_coords, unique_uv_coords, norm_info

    reconstruction_pipeline._depth_to_voxel_coords_metric = types.MethodType(
        _override, reconstruction_pipeline)

# to_glb rotates Z-up to Y-up (glTF); this undoes it.
_M_GLB_YUP_TO_AFFO_ZUP = np.array([[1.0, 0.0,  0.0],
                                   [0.0, 0.0,  1.0],
                                   [0.0, -1.0, 0.0]], dtype=np.float64)

# ── Depth cleaning ───────────────────────────────────────────────────────────

def _gate_zxy_ratio(depth, mask, K):
    """The gate's z/xy statistic on a preprocessed cloud (min/max extents,
    original-K backprojection — must stay identical to the inline gate)."""
    v = mask & (depth > 0)
    if not v.any():
        return float('inf'), 0
    ys, xs = np.where(v)
    zs = depth[ys, xs].astype(np.float64)
    x3 = (xs - K[0, 2]) * zs / K[0, 0]
    y3 = (ys - K[1, 2]) * zs / K[1, 1]
    xy = max(float(x3.max() - x3.min()), float(y3.max() - y3.min()))
    ratio = (float(zs.max() - zs.min()) / xy) if xy > 1e-6 else float('inf')
    return ratio, int(v.sum())

def _gate_rescue_zxy(frame, mask, args, max_ratio=2.0, min_valid=200):
    """Second chance for a reference whose cleaned cloud is too elongated along the depth axis:

      (1) drop the pixels outside the [1st, 99th] percentile of the depth and test again (thin
          outlier tails dominate the min/max extent);
      (2) clean the depth with the 'gradient_prop' mode, which cuts depth bleeding at edges.

    Returns (depth, mask, ratio, tag) on success, else None.
    """
    K = np.asarray(frame['K'], dtype=np.float64)
    kw = dict(median_window=args.median_window,
              barrier_dilate=args.barrier_dilate,
              grad_cc_thresh=args.grad_cc_thresh,
              grad_cc_band_radius=args.grad_cc_band_radius)

    depth, m = _preprocess_depth(frame['depth'], mask, mode=args.depth_mode,
                                 K=K, sphere_ratio=SPHERE_RATIO, **kw)
    v = m & (depth > 0)
    if v.any():
        lo, hi = np.percentile(depth[v], [1.0, 99.0])
        m_trim = m & (~v | ((depth >= lo) & (depth <= hi)))
        d_trim = np.where(m_trim, depth, 0.0).astype(np.float32)
        ratio, n_valid = _gate_zxy_ratio(d_trim, m_trim, K)
        if ratio <= max_ratio and n_valid >= min_valid:
            return d_trim, m_trim, ratio, 'z-trim[p1,p99]'

    depth, m = _preprocess_depth(frame['depth'], mask,
                                 mode='gradient_prop', **kw)
    ratio, n_valid = _gate_zxy_ratio(depth, m, K)
    if ratio <= max_ratio and n_valid >= min_valid:
        return depth, m, ratio, 'gradient_prop'
    return None

def _preprocess_depth(depth, mask, erode_boundary: int = 2,
                      mode: str = 'erode_fill',
                      median_window: float = 0.3, barrier_dilate: int = 5,
                      grad_cc_thresh: float = 0.05,
                      grad_cc_band_radius: int = 10,
                      K=None, sphere_ratio: float = 1.0):
    """Clean up a raw depth map inside a foreground mask for reconstruction.

    Modes:
      ``erode_fill``: erode boundary + EDT nearest-neighbor fill of all
          invalid pixels inside the mask. Most permissive — keeps
          everything inside the mask, even sensor-failure regions filled
          from sparse neighbors.
      ``sphere`` (the paper; the outlier rule of CoordAR): estimate the object diameter as bbox_diag_px ×
          median_depth / fx (no CAD), backproject the masked pixels with
          ``K``, and zero every pixel farther than ``sphere_ratio ×
          diameter / 2`` from the 3D mean of the masked cloud. Object-size
          adaptive and 3D-radial (also clips lateral extremes), unlike the
          fixed ±median_window depth slab. Then falls through to erode+fill
          exactly like ``median_window`` (mask shape unchanged).
      ``median_window``: zero pixels whose depth is outside ``median ±
          median_window`` (meters), then fall through to erode+fill. The
          NN-inpaint reconstructs those zeros from the in-window neighbors,
          so the final mask shape is identical to ``erode_fill``; only
          the depth *values* reflect the outlier rejection.
      ``gradient_prop``: NN-fill zeros, then reject pixels reachable from
          the deep interior only through high-gradient barriers (Sobel
          |∇d| ≥ GRAD_THRESH, dilated by ``barrier_dilate``). NN-fills
          rejected pixels from the kept region; mask shape unchanged.
      ``gradient_cc``: Like gradient_prop, but **excludes** rejected
          pixels from BOTH the mask and the depth (no NN-fill). Sobel
          |∇d| ≥ ``grad_cc_thresh`` defines barriers (also dilated by
          ``barrier_dilate``); only the connected component touching the
          deep interior survives. Use when leaked-background pixels in
          the mask should be trimmed rather than smoothed over.

    Returns ``(depth_f, mask_out)``: float32 depth (same shape) + bool
    mask. All modes except ``gradient_cc`` leave the mask unchanged.
    """
    import cv2
    from scipy.ndimage import distance_transform_edt

    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    depth_f = depth.astype(np.float32).copy()

    if mode == 'sphere':
        if K is None:
            raise ValueError("_preprocess_depth(mode='sphere') needs K")
        K = np.asarray(K, dtype=np.float64)
        valid_in_mask = (mask_u8 > 0) & (depth_f > 0)
        if valid_in_mask.any():
            ys, xs = np.where(valid_in_mask)
            z = depth_f[ys, xs].astype(np.float64)
            x3 = (xs - K[0, 2]) * z / K[0, 0]
            y3 = (ys - K[1, 2]) * z / K[1, 1]
            pts = np.stack([x3, y3, z], 1)
            my, mx = np.where(mask_u8 > 0)
            diag_px = float(np.hypot(mx.max() - mx.min() + 1, my.max() - my.min() + 1))
            diam = diag_px * float(np.median(z)) / K[0, 0]
            dist = np.linalg.norm(pts - pts.mean(0, keepdims=True), axis=1)
            rej = dist > sphere_ratio * diam / 2.0
            depth_f[ys[rej], xs[rej]] = 0.0
        mode = 'erode_fill'  # fall through — erode+fill NN-inpaints the zeros

    if mode == 'median_window':
        valid_in_mask = (mask_u8 > 0) & (depth_f > 0)
        if valid_in_mask.any():
            med = float(np.median(depth_f[valid_in_mask]))
            out_of_window = valid_in_mask & (
                (depth_f < med - median_window) | (depth_f > med + median_window)
            )
            depth_f[out_of_window] = 0.0
        mode = 'erode_fill'  # fall through — erode+fill NN-inpaints the zeros

    if mode == 'gradient_cc':
        # Detect the depth cliff inside the mask, drop the mask + depth on
        # the far side of the cliff. Three stages:
        #
        #   (1) NN-fill zero-depth pixels in the mask so |∇d| is defined.
        #   (2) Largest CC of (mask & ¬cliff) — connectivity-based split.
        #       cliff = mask & |∇d| ≥ grad_cc_thresh (Sobel; optional
        #       binary_dilation by ``barrier_dilate``).
        #   (3) Local depth-cut within ``grad_cc_band_radius`` pixels of
        #       the cliff: drop depth > median(cliff_depths). This catches
        #       leak pixels that survived stage 2 because the cliff was
        #       porous (8-conn diagonal leak, gradual-ramp cliff under a
        #       single threshold). Pixels far from the cliff are kept
        #       regardless of depth, so legit object pixels whose depth
        #       happens to overlap the cliff transition aren't trimmed.
        #   (4) Largest CC again to drop disconnected fragments left
        #       behind by stage 3.
        from scipy.ndimage import sobel, label, binary_dilation
        GRAD_THRESH    = float(grad_cc_thresh)
        BARRIER_DILATE = int(barrier_dilate)
        BAND_RADIUS    = int(grad_cc_band_radius)

        mask_b = mask_u8.astype(bool)
        valid_in_mask = mask_b & (depth_f > 0)
        if not valid_in_mask.any():
            return depth_f, mask_b

        # (1) NN-fill zero-depth pixels in mask so the gradient is defined.
        need_fill = mask_b & ~valid_in_mask
        if need_fill.any() and valid_in_mask.any():
            _, (iy, ix) = distance_transform_edt(~valid_in_mask,
                                                  return_indices=True)
            depth_f[need_fill] = depth_f[iy[need_fill], ix[need_fill]]

        # |∇d| via Sobel on the (now fully-defined) depth field.
        gx = sobel(depth_f, axis=1, mode='nearest') / 4.0
        gy = sobel(depth_f, axis=0, mode='nearest') / 4.0
        G = np.sqrt(gx * gx + gy * gy)

        # In-mask cliff (used both for CC labeling and for the depth-cut
        # statistics below). Optionally dilated by ``barrier_dilate``;
        # default 0 — DA3 produces continuous depth so a 1-px cliff with
        # 8-conn CC is usually enough. Sensor-depth callers can pass a
        # small dilation to seal noise-induced cliff gaps.
        cliff_in_mask = mask_b & (G >= GRAD_THRESH) & (depth_f > 0)
        cliff = cliff_in_mask
        if BARRIER_DILATE > 0:
            cliff = binary_dilation(cliff_in_mask,
                                    iterations=BARRIER_DILATE) & mask_b

        # (2) Largest CC of (mask & ¬cliff).
        passable = mask_b & ~cliff
        labeled, n = label(passable, structure=np.ones((3, 3)))
        if n == 0:
            return depth_f, mask_b
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        kept = labeled == int(np.argmax(sizes))

        # (3) Local depth-cut within BAND_RADIUS px of the cliff.
        if cliff_in_mask.any() and BAND_RADIUS > 0:
            d_cut = float(np.median(depth_f[cliff_in_mask]))
            dist = distance_transform_edt(~cliff_in_mask)
            near_band = dist <= BAND_RADIUS
            fail = kept & near_band & (depth_f > d_cut)
            kept = kept & ~fail
            # (4) Re-take largest CC after the depth filter to drop
            # disconnected fragments.
            lbl2, n2 = label(kept, structure=np.ones((3, 3)))
            if n2 > 0:
                sizes2 = np.bincount(lbl2.ravel())
                sizes2[0] = 0
                kept = lbl2 == int(np.argmax(sizes2))

        new_mask = kept
        new_depth = np.where(kept, depth_f, 0.0).astype(np.float32)
        return new_depth, new_mask

    if mode == 'gradient_prop':
        # Two-stage: (1) NN-fill any zero pixels inside the mask so the
        # gradient field is defined everywhere; (2) Sobel |∇d| ≥
        # GRAD_THRESH defines barriers, dilated by BARRIER_DILATE px to
        # seal narrow corridors; CC-label the passable region and keep
        # only components touching the deep interior (eroded by
        # GRAD_K_BAND px); everything else in the mask is rejected and
        # NN-filled from the kept region.
        from scipy.ndimage import sobel, label, binary_dilation, binary_erosion
        GRAD_THRESH    = 0.05
        GRAD_K_BAND    = 20
        BARRIER_DILATE = int(barrier_dilate)

        mask_b = mask_u8.astype(bool)
        valid_in_mask = mask_b & (depth_f > 0)
        need_fill = mask_b & ~valid_in_mask
        if need_fill.any() and valid_in_mask.any():
            _, (iy, ix) = distance_transform_edt(~valid_in_mask,
                                                  return_indices=True)
            depth_f[need_fill] = depth_f[iy[need_fill], ix[need_fill]]

        interior = binary_erosion(mask_b, iterations=GRAD_K_BAND) & (depth_f > 0)
        if not interior.any():
            return depth_f, mask_b
        gx = sobel(depth_f, axis=1, mode='nearest') / 4.0
        gy = sobel(depth_f, axis=0, mode='nearest') / 4.0
        G = np.sqrt(gx * gx + gy * gy)
        barrier = (G >= GRAD_THRESH) | ~mask_b | (depth_f <= 0)
        if BARRIER_DILATE > 0:
            barrier = binary_dilation(barrier, iterations=BARRIER_DILATE)
        passable = mask_b & ~barrier
        labeled, _ = label(passable, structure=np.ones((3, 3)))
        interior_labels = np.unique(labeled[interior])
        interior_labels = interior_labels[interior_labels > 0]
        kept = np.isin(labeled, interior_labels) & passable
        rejected = mask_b & ~kept
        if rejected.any() and kept.any():
            _, (iy, ix) = distance_transform_edt(~kept, return_indices=True)
            depth_f[rejected] = depth_f[iy[rejected], ix[rejected]]
        depth_f[~mask_b] = 0.0
        return depth_f, mask_b

    # erode_fill — erode boundary + EDT NN-fill the rest.
    if erode_boundary > 0:
        k = 2 * erode_boundary + 1
        kernel = np.ones((k, k), np.uint8)
        interior = cv2.erode(mask_u8, kernel, iterations=1).astype(bool)
    else:
        interior = mask_u8.astype(bool)
    mask_b = mask_u8.astype(bool)
    valid = interior & (depth_f > 0)
    if not valid.any():
        return depth_f, mask_b
    boundary = (mask_u8 > 0) & ~interior
    depth_f[boundary] = 0.0
    need_fill = mask_b & ~valid
    if need_fill.any():
        _, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
        depth_f[need_fill] = depth_f[iy[need_fill], ix[need_fill]]
    return depth_f, mask_b

def _square_crop(rgb, depth, mask_u8, padding=1.22):
    """Square-crop tightly around the mask bbox center, zero-padded."""
    H, W = depth.shape
    ys, xs = np.where(mask_u8 > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    cx_crop = (x0 + x1) / 2.0
    cy_crop = (y0 + y1) / 2.0
    half_w = (x1 - x0) / 2.0 * padding
    half_h = (y1 - y0) / 2.0 * padding
    radius = max(half_w, half_h)

    size = int(np.ceil(2.0 * radius))
    if size % 2 == 1:
        size += 1
    half = size // 2

    cx_i = int(round(cx_crop))
    cy_i = int(round(cy_crop))
    y0c = cy_i - half
    x0c = cx_i - half

    out_rgb = np.zeros((size, size, 3), dtype=rgb.dtype)
    out_depth = np.zeros((size, size), dtype=depth.dtype)
    out_mask = np.zeros((size, size), dtype=mask_u8.dtype)

    sy0, sy1 = max(y0c, 0), min(y0c + size, H)
    sx0, sx1 = max(x0c, 0), min(x0c + size, W)
    dy0 = sy0 - y0c
    dx0 = sx0 - x0c

    out_rgb[dy0:dy0+(sy1-sy0), dx0:dx0+(sx1-sx0)] = rgb[sy0:sy1, sx0:sx1]
    out_depth[dy0:dy0+(sy1-sy0), dx0:dx0+(sx1-sx0)] = depth[sy0:sy1, sx0:sx1]
    out_mask[dy0:dy0+(sy1-sy0), dx0:dx0+(sx1-sx0)] = mask_u8[sy0:sy1, sx0:sx1]

    # Return crop origin (in original image coords) and crop size so the
    # caller can compute exact crop-frame intrinsics without brute-force IoU.
    return out_rgb, out_depth, out_mask, (x0c, y0c, size)

# ── Generator weights ────────────────────────────────────────────────────────

def _swap_ss_dit_resampled(pipeline, args):
    """Load the generator weights of the paper into the pretrained Affostruction pipeline:

      sparse_structure_flow_model  <- args.ss_ckpt         (trained with 3D rotation augmentation;
                                                            the EMA weights where the file has them)
      sparse_structure_decoder     <- args.ss_vae_decoder  (the decoder trained with that model)

    The two must be used together: the flow model's latents are only valid for its own decoder.
    The architecture is unchanged, so the rest of the pipeline runs as released.
    """
    import torch
    assert args.ss_ckpt and args.ss_ckpt != 'original', (
        '--ss_model resampled needs --ss_ckpt <resampled DiT .pt>')
    assert args.ss_vae_decoder, (
        '--ss_model resampled needs --ss_vae_decoder <resampled decoder .pt> '
        '(matched-decoder rule)')

    rp = pipeline.reconstruction_pipeline
    dit = rp.models['sparse_structure_flow_model']
    dec = rp.models['sparse_structure_decoder']

    obj = torch.load(args.ss_ckpt, map_location='cpu', weights_only=False)
    st = obj['model'] if isinstance(obj, dict) and 'model' in obj else obj
    miss, unexp = dit.load_state_dict(st, strict=False)
    used_ema = False
    if isinstance(obj, dict) and obj.get('ema'):
        dsd = dit.state_dict()
        for k, v in obj['ema'].items():
            if k in dsd:
                dsd[k].copy_(v.to(dsd[k].device, dsd[k].dtype))
        used_ema = True
    print(f'[resampled] DiT={args.ss_ckpt} step={obj.get("step") if isinstance(obj, dict) else None} '
          f'ema_overlay={used_ema} missing={len(miss)} unexpected={len(unexp)}')
    if miss or unexp:
        print(f'[resampled]   DiT miss={miss[:4]} unexp={unexp[:4]}')

    dobj = torch.load(args.ss_vae_decoder, map_location='cpu', weights_only=False)
    dst = dobj['model'] if isinstance(dobj, dict) and 'model' in dobj else dobj
    dmiss, dunexp = dec.load_state_dict(dst, strict=False)
    print(f'[resampled] decoder={args.ss_vae_decoder} '
          f'missing={len(dmiss)} unexpected={len(dunexp)}')
    if dmiss or dunexp:
        print(f'[resampled]   decoder miss={dmiss[:4]} unexp={dunexp[:4]}')
    print('[resampled] stock sampler/cond/SLAT unchanged; matched decoder set.')


def _clean_depth(frame, mask, i):
    """Clean the masked depth of a reference. The modes of DEPTH_CHAIN are tried in order until the
    cloud has enough valid pixels and is not elongated along the depth axis (such a cloud leaves
    the generator with an empty voxel grid). Returns (depth, mask), or None if no mode passes."""
    K = np.asarray(frame['K'], dtype=np.float64)
    last_reason = None
    for mode in DEPTH_CHAIN:
        depth, mask = _preprocess_depth(
            frame['depth'], mask, mode=mode,
            median_window=_DEPTH_ARGS.median_window, barrier_dilate=_DEPTH_ARGS.barrier_dilate,
            grad_cc_thresh=_DEPTH_ARGS.grad_cc_thresh,
            grad_cc_band_radius=_DEPTH_ARGS.grad_cc_band_radius,
            K=K, sphere_ratio=SPHERE_RATIO)
        valid = int((mask & (depth > 0)).sum())
        if valid < MIN_VALID_PX:
            last_reason = f'valid_px={valid}<{MIN_VALID_PX}'
            continue
        ys_, xs_ = np.where(mask & (depth > 0))
        zs_ = depth[ys_, xs_].astype(np.float64)
        x3 = (xs_ - K[0, 2]) * zs_ / K[0, 0]
        y3 = (ys_ - K[1, 2]) * zs_ / K[1, 1]
        xy_ext = max(float(x3.max() - x3.min()), float(y3.max() - y3.min()))
        ratio = float(zs_.max() - zs_.min()) / xy_ext if xy_ext > 1e-6 else float('inf')
        if ratio > MAX_Z_RATIO:
            last_reason = f'z/xy={ratio:.2f}>{MAX_Z_RATIO}'
            continue
        if mode != DEPTH_CHAIN[0]:
            print(f'[fallback] reference {i}: {DEPTH_CHAIN[0]} -> {mode} (valid_px={valid}, z/xy={ratio:.2f})')
        return depth, mask
    if last_reason and last_reason.startswith('z/xy'):
        res = _gate_rescue_zxy(frame, mask, _DEPTH_ARGS, max_ratio=MAX_Z_RATIO, min_valid=MIN_VALID_PX)
        if res is not None:
            depth, mask, ratio, how = res
            print(f'[rescue] reference {i}: {how} -> z/xy={ratio:.2f}')
            return depth, mask
    print(f'[skip] reference {i}: depth cleaning failed (last={last_reason})')
    return None


def run(args):
    from PIL import Image

    affo_dir = os.path.join(_THIS_DIR, 'affostruction')
    for _p in (affo_dir, os.path.join(affo_dir, 'examples')):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    os.environ.setdefault('SPCONV_ALGO', 'native')
    import reconstruction_unposed as _ru
    from affostruction import AffostructionPipeline
    from affostruction.utils import postprocessing_utils

    dataset = PoseAnchorDataset(args.dataset)
    _rebuild_bop_anchors(dataset)
    raw = dataset.dataset

    pipeline = AffostructionPipeline.from_pretrained(args.model_path)
    pipeline.cuda()
    _patch_depth_anchor(pipeline.reconstruction_pipeline, DEPTH_ANCHOR)
    _swap_ss_dit_resampled(pipeline, args)

    failed = []
    end = args.e if args.e is not None else len(dataset)
    indices = args.indices if args.indices is not None else list(range(args.s, end))
    for i in tqdm(indices, desc=f'reconstruct-{args.dataset}'):
      try:
        _seed_anchor(args.seed, i)
        frame = dataset[i]
        obj = frame['obj_id']
        K_fix = _corrected_intrinsics(args.dataset, obj)
        if K_fix is not None:
            frame = dict(frame, K=K_fix)
        rgb = frame['rgb']
        mask = frame['mask'].astype(np.bool_)
        if args.sam_mask_dir:        # precomputed mask of the reference, used instead of the dataset mask
            sam_path = os.path.join(args.sam_mask_dir, args.dataset, f'{i:04d}.png')
            if os.path.exists(sam_path):
                refined = np.array(Image.open(sam_path).convert('L'))
                if refined.shape == mask.shape and refined.any():
                    mask = (refined > 127).astype(np.bool_)

        cleaned = _clean_depth(frame, mask, i)
        if cleaned is None:
            failed.append(i)
            continue
        depth, mask = cleaned
        mask_u8 = mask.astype(np.uint8) * 255
        K = np.asarray(frame['K'], dtype=np.float64)
        H_orig, W_orig = rgb.shape[:2]

        save_path = resolve_save_path(args, dataset, i, obj)
        os.makedirs(save_path, exist_ok=True)

        # ── the cropped inputs of the generator: 512 x 512 color, mask and metric depth ──
        c_rgb, c_depth, c_mask, (x0c, y0c, crop_sz) = _square_crop(rgb, depth, mask_u8, CROP_PADDING)
        sz = (512, 512)
        c_rgb_masked = c_rgb.copy()
        c_rgb_masked[c_mask == 0] = 0
        Image.fromarray(c_rgb_masked).resize(sz, Image.LANCZOS).save(os.path.join(save_path, 'crop_color.png'))
        Image.fromarray(c_mask).resize(sz, Image.NEAREST).save(os.path.join(save_path, 'crop_mask.png'))
        c_depth_resized = np.array(Image.fromarray(c_depth).resize(sz, Image.NEAREST)).astype(np.float32)
        c_mask_resized = np.array(Image.fromarray(c_mask).resize(sz, Image.NEAREST))
        crop_depth = np.where(c_mask_resized > 0, c_depth_resized, 0.0).astype(np.float32)
        np.save(os.path.join(save_path, 'crop_depth.npy'), crop_depth)
        Image.fromarray(mask_u8).save(os.path.join(save_path, 'original_mask.png'))
        with open(os.path.join(save_path, 'original_intrinsics.json'), 'w') as _f:
            json.dump({'fx': float(K[0, 0]), 'fy': float(K[1, 1]),
                       'cx': float(K[0, 2]), 'cy': float(K[1, 2]),
                       'width': W_orig, 'height': H_orig}, _f, indent=2)
        with open(os.path.join(save_path, 'crop_geometry.json'), 'w') as _f:
            json.dump({'x0c': int(x0c), 'y0c': int(y0c), 'crop_sz': int(crop_sz)}, _f)

        # ── generate ──
        # The loader of the generator recovers the crop window from the masks; when the crop
        # extends beyond the image that search fails, and the known window is used instead.
        _orig_derive = _ru._derive_crop_intrinsics
        scale = sz[0] / crop_sz
        _known_intr = {'fx': float(K[0, 0]) * scale, 'fy': float(K[1, 1]) * scale,
                       'cx': (float(K[0, 2]) - x0c) * scale, 'cy': (float(K[1, 2]) - y0c) * scale}

        def _patched_derive(orig_intr, orig_mask, crop_mask):
            try:
                return _orig_derive(orig_intr, orig_mask, crop_mask)
            except ValueError:
                return _known_intr
        _ru._derive_crop_intrinsics = _patched_derive
        try:
            input_dict = _ru.load_unposed_metric_data(save_path)
        finally:
            _ru._derive_crop_intrinsics = _orig_derive

        outputs = pipeline.run(input_dict, seed=args.seed + i)
        mesh_scene = postprocessing_utils.to_glb(
            outputs['gaussian'][0], outputs['mesh'][0], simplify=0.95, texture_size=1024)

        # ── mesh in metric units and its pose in the reference camera ──
        # undo the Z-up -> Y-up rotation of to_glb, then the normalization of the generator
        mesh_scene.vertices = (np.asarray(mesh_scene.vertices, dtype=np.float64) @ _M_GLB_YUP_TO_AFFO_ZUP)
        centroid, affo_scale, _ = _compute_affo_norm_from_anchor_dir(save_path, anchor=DEPTH_ANCHOR)
        mesh_scene.vertices = mesh_scene.vertices / affo_scale
        mesh_scene.export(os.path.join(save_path, f'final_mesh_{obj}.glb'))

        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = _R_AFFO_TO_CAM
        pose[:3, 3] = centroid
        np.savetxt(os.path.join(save_path, f'{obj}_initial_pose.txt'), pose)

        Image.fromarray(rgb).save(os.path.join(save_path, f'input_{obj}.png'))
        if is_anchor_query(raw):
            np.savetxt(os.path.join(save_path, 'K.txt'), K)
            np.savetxt(os.path.join(save_path, f'{obj}_gt_pose.txt'), frame['gt_pose'])
      except Exception as e:
        traceback.print_exc()
        print(f'\n[WARN] reference {i} failed: {e}')
        failed.append(i)

    if failed:
        print(f'\n[SUMMARY] {len(failed)} failed references: {failed}')


def main():
    p = argparse.ArgumentParser(description='Reconstruct the reference meshes of one dataset.')
    p.add_argument('--dataset', required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--anchor_root', default=os.path.join(_THIS_DIR, 'anchor_results'),
                   help='output root; meshes go to <anchor_root>/<dataset>/affordancergbd/<reference>/')
    p.add_argument('--model_path', required=True,
                   help='the pretrained Affostruction folder (config.json and ckpts/)')
    p.add_argument('--ss_ckpt', required=True,
                   help='sparse-structure flow transformer trained with 3D rotation augmentation (.pt)')
    p.add_argument('--ss_vae_decoder', required=True,
                   help='the sparse-structure decoder that matches --ss_ckpt (.pt)')
    p.add_argument('--sam_mask_dir', default='',
                   help='precomputed reference masks <dir>/<dataset>/<index:04d>.png; where a file exists '
                        'it replaces the mask of the dataset')
    p.add_argument('--s', type=int, default=0, help='first reference index')
    p.add_argument('--e', type=int, default=None, help='end reference index (exclusive)')
    p.add_argument('--indices', type=str, default=None,
                   help='comma-separated reference indices (overrides --s / --e)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.backend = BACKEND
    if args.indices is not None:
        args.indices = [int(x) for x in args.indices.split(',') if x.strip()]
    _seed_all(args.seed)
    run(args)


if __name__ == '__main__':
    main()
