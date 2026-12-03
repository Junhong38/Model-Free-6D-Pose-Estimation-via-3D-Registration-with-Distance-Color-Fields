"""Helpers and pose metrics of the evaluation."""
import numpy as np
from sklearn.neighbors import KDTree


YCB_NAME2INT = {
    '019_pitcher_base':    11,
    '010_potted_meat_can':  9,
    '021_bleach_cleanser': 12,
    '006_mustard_bottle':   5,
    '003_cracker_box':      2,
    '004_sugar_box':        3,
    '005_tomato_soup_can':  4,
}


def is_anchor_query(dataset):
    """Check if dataset uses anchor-query paradigm (HO3D/YCBInEOAT)."""
    from datasets.ho3d import Ho3dDataset
    from datasets.ycbineoat import YcbineoatDataset
    return isinstance(dataset, (Ho3dDataset, YcbineoatDataset))


def eval_cls_id(obj_id, dataset):
    """Map obj_id to evaluator cls_id (integer BOP id for anchor-query datasets)."""
    if is_anchor_query(dataset):
        return YCB_NAME2INT.get(obj_id, obj_id)
    return obj_id


# ── Pose evaluation metrics ─────────────────────────────────────────────────

def _transform_pcd(pcd, r, t):
    return np.dot(pcd.astype(np.float16), r.astype(np.float16).T) + t.astype(np.float16)


def get_diameter(pcd: np.ndarray) -> float:
    xyz = pcd[:, :3]
    return float(max(np.max(xyz, axis=0) - np.min(xyz, axis=0)))


def compute_add(pcd: np.ndarray, pred_pose: np.ndarray, gt_pose: np.ndarray) -> float:
    model_pred = _transform_pcd(pcd, pred_pose[:3, :3], pred_pose[:3, 3])
    model_gt = _transform_pcd(pcd, gt_pose[:3, :3], gt_pose[:3, 3])
    return float(np.mean(np.linalg.norm(model_pred - model_gt, axis=1)))


def compute_adds(pcd: np.ndarray, pred_pose: np.ndarray, gt_pose: np.ndarray) -> float:
    model_pred = _transform_pcd(pcd, pred_pose[:3, :3], pred_pose[:3, 3])
    model_gt = _transform_pcd(pcd, gt_pose[:3, :3], gt_pose[:3, 3])
    kdt = KDTree(model_gt, metric='euclidean')
    distance, _ = kdt.query(model_pred, k=1)
    return float(np.mean(distance))


def compute_RT_distances(pose1: np.ndarray, pose2: np.ndarray):
    if pose1 is None or pose2 is None:
        return -1

    if len(pose1.shape) == 2:
        pose1 = np.expand_dims(pose1, axis=0)
        pose2 = np.expand_dims(pose2, axis=0)

    R1 = pose1[:, :3, :3] / np.cbrt(np.linalg.det(pose1[:, :3, :3]))[:, None, None]
    T1 = pose1[:, :3, 3]
    R2 = pose2[:, :3, :3] / np.cbrt(np.linalg.det(pose2[:, :3, :3]))[:, None, None]
    T2 = pose2[:, :3, 3]

    R = np.matmul(R1, R2.transpose(0, 2, 1))
    arccos_arg = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1 + 1e-12, 1 - 1e-12)
    theta = np.arccos(arccos_arg) * 180 / np.pi
    theta[np.isnan(theta)] = 180.
    shift = np.linalg.norm(T1 - T2, axis=-1) * 100

    return theta, shift
