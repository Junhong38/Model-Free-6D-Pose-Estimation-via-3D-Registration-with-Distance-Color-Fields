"""Query lifting (§3.3): back-project the masked query depth into a colored point cloud in the
camera frame.

The depth is cleaned (erosion and bilateral filter) and back-projected by the pinhole model; no
outlier removal follows. The two depth kernels are the ones of FoundationPose, re-implemented here
so that this stage does not import it.
"""
import numpy as np

_WK = {'init': False}


def _warp_kernels():
    """Lazily import Warp and JIT the erode / bilateral depth kernels."""
    if not _WK['init']:
        import warp as wp
        wp.config.quiet = True
        wp.init()

        @wp.kernel(enable_backward=False)
        def _bilateral(depth: wp.array(dtype=float, ndim=2), out: wp.array(dtype=float, ndim=2),
                       radius: int, zfar: float, sigmaD: float, sigmaR: float):
            h, w = wp.tid(); H = depth.shape[0]; W = depth.shape[1]
            if w >= W or h >= H:
                return
            out[h, w] = 0.0
            mean_depth = float(0.0); num_valid = int(0)
            for u in range(w - radius, w + radius + 1):
                if u < 0 or u >= W:
                    continue
                for v in range(h - radius, h + radius + 1):
                    if v < 0 or v >= H:
                        continue
                    cur = depth[v, u]
                    if cur >= 0.001 and cur < zfar:
                        num_valid += 1; mean_depth += cur
            if num_valid == 0:
                return
            mean_depth /= float(num_valid)
            dc = depth[h, w]; sw = float(0.0); s = float(0.0)
            for u in range(w - radius, w + radius + 1):
                if u < 0 or u >= W:
                    continue
                for v in range(h - radius, h + radius + 1):
                    if v < 0 or v >= H:
                        continue
                    cur = depth[v, u]
                    if cur >= 0.001 and cur < zfar and abs(cur - mean_depth) < 0.01:
                        weight = wp.exp(-float((u - w) * (u - w) + (h - v) * (h - v)) / (2.0 * sigmaD * sigmaD)
                                        - (dc - cur) * (dc - cur) / (2.0 * sigmaR * sigmaR))
                        sw += weight; s += weight * cur
            if sw > 0 and num_valid > 0:
                out[h, w] = s / sw

        @wp.kernel(enable_backward=False)
        def _erode(depth: wp.array(dtype=float, ndim=2), out: wp.array(dtype=float, ndim=2),
                   radius: int, depth_diff_thres: float, ratio_thres: float, zfar: float):
            h, w = wp.tid(); H = depth.shape[0]; W = depth.shape[1]
            if w >= W or h >= H:
                return
            d_ori = depth[h, w]
            if d_ori < 0.001 or d_ori >= zfar:
                out[h, w] = 0.0
            bad = float(0); total = float(0)
            for u in range(w - radius, w + radius + 1):
                if u < 0 or u >= W:
                    continue
                for v in range(h - radius, h + radius + 1):
                    if v < 0 or v >= H:
                        continue
                    cur = depth[v, u]; total += 1.0
                    if cur < 0.001 or cur >= zfar or abs(cur - d_ori) > depth_diff_thres:
                        bad += 1.0
            if bad / total > ratio_thres:
                out[h, w] = 0.0
            else:
                out[h, w] = d_ori

        _WK.update(init=True, wp=wp, bilateral=_bilateral, erode=_erode)
    return _WK


def _erode_depth(depth, radius=2, depth_diff_thres=0.001, ratio_thres=0.8, zfar=100, device='cuda'):
    import torch
    K = _warp_kernels(); wp = K['wp']
    dwp = wp.from_torch(torch.as_tensor(depth, dtype=torch.float, device=device))
    owp = wp.zeros(depth.shape, dtype=float, device=device)
    wp.launch(K['erode'], device=device, dim=[depth.shape[0], depth.shape[1]],
              inputs=[dwp, owp, radius, depth_diff_thres, ratio_thres, zfar])
    out = wp.to_torch(owp)
    return out.data.cpu().numpy() if isinstance(depth, np.ndarray) else out


def _bilateral_filter_depth(depth, radius=2, zfar=100, sigmaD=2, sigmaR=100000, device='cuda'):
    K = _warp_kernels(); wp = K['wp']
    dwp = wp.array(depth, dtype=float, device=device) if isinstance(depth, np.ndarray) else wp.from_torch(depth)
    owp = wp.zeros(depth.shape, dtype=float, device=device)
    wp.launch(K['bilateral'], device=device, dim=[depth.shape[0], depth.shape[1]],
              inputs=[dwp, owp, radius, zfar, sigmaD, sigmaR])
    out = wp.to_torch(owp)
    return out.data.cpu().numpy() if isinstance(depth, np.ndarray) else out


def _backproject(depth, K, valid):
    """Pinhole back-projection of the VALID pixels only -> (N,3) float32 in the camera frame.

    The mask covers only a few percent of the frame, so projecting the valid pixels alone is
    several times faster than projecting the full H x W image and indexing it, with the same result.
    """
    vs, us = np.nonzero(valid)
    zs = depth[vs, us].astype(np.float32)
    return np.stack(((us - K[0, 2]) * zs / K[0, 0],
                     (vs - K[1, 2]) * zs / K[1, 1], zs), 1).astype(np.float32)


def lift_query(rgb, depth, mask, K):
    """Back-project the masked query depth into a colored point cloud.

    Returns (pts [n, 3] float64 in the camera frame, rgb [n, 3] in [0, 1]).
    """
    depth = np.array(depth, dtype=np.float32, copy=True)
    depth = np.asarray(_erode_depth(depth, radius=2, device='cuda'))
    depth = np.asarray(_bilateral_filter_depth(depth, radius=2, device='cuda'))
    mask = np.asarray(mask)
    depth[mask == False] = 0
    valid = (depth >= 0.001) & (mask > 0)
    if valid.sum() < 4:
        return np.zeros((0, 3), np.float64), np.zeros((0, 3), np.float64)
    pts = _backproject(depth, np.asarray(K), valid).astype(np.float64)
    obs_rgb = np.asarray(rgb, np.float64)[valid]
    if obs_rgb.size and obs_rgb.max() > 1.5:
        obs_rgb = obs_rgb / 255.0
    return pts, obs_rgb
