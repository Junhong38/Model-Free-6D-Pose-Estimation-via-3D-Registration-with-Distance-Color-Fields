import json
import os
import pickle
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple, Union


import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
import torchvision
from torchvision.transforms import functional as F


# -------------------------
# Small IO helpers
# -------------------------
def read_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)

def read_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)

def list_lines(path: str) -> List[str]:
    with open(path, "r") as f:
        return f.read().splitlines()

# -------------------------
# Geometry / transform utils
# -------------------------
def scale_coords(coords: Tensor, source_scale: Union[Tensor, Tuple[int, int]], target_scale: Union[Tensor, Tuple[int, int]]) -> Tensor:
    """
    All measures are Y,X. Returns a copy.
    (same as the original loader)
    """
    new_coords = coords.clone().to(torch.float32)
    new_coords[:, 0] = new_coords[:, 0] * (target_scale[0] / source_scale[0])
    new_coords[:, 1] = new_coords[:, 1] * (target_scale[1] / source_scale[1])
    return new_coords

def inv_pose(T: np.ndarray) -> np.ndarray:
    """Rigid inverse for 4x4 pose."""
    R = T[:3, :3]
    t = T[:3, 3:4]
    Tinv = np.eye(4, dtype=np.float32)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3:4] = -R.T @ t
    return Tinv


class ResizePair:
    """
    Resize (rgb,mask,depth) + rescale 'boxes' + rescale corr coords.
    Matches the resize behavior of the original loader
    """
    def __init__(self, size: Tuple[int, int]):
        self.size = size

    def _resize_item(self, item: dict, coords_yx: Tensor) -> Tuple[dict, Tensor]:
        H, W = item["mask"].shape

        item["rgb"] = F.resize(item["rgb"], size=list(self.size), interpolation=F.InterpolationMode.BILINEAR)
        item["mask"] = F.resize(item["mask"].unsqueeze(0), size=list(self.size), interpolation=F.InterpolationMode.NEAREST).squeeze(0)
        item["depth"] = F.resize(item["depth"].unsqueeze(0), size=list(self.size), interpolation=F.InterpolationMode.BILINEAR).squeeze(0)

        # rescale box (even though is not used in this setting)
        y1, x1, h, w = item["metadata"]["boxes"]
        h_ratio, w_ratio = self.size[0] / float(H), self.size[1] / float(W)
        item["metadata"]["boxes"] = torch.tensor([y1 * h_ratio, x1 * w_ratio, h * h_ratio, w * w_ratio])

        coords_yx = scale_coords(coords_yx, (H, W), self.size)
        return item, coords_yx

    def __call__(self, sample):
        item1, item2, corrs = sample
        item1, corrs_a = self._resize_item(item1, corrs[:, :2])
        item2, corrs_q = self._resize_item(item2, corrs[:, 2:])
        corrs = torch.cat([corrs_a, corrs_q], dim=1)
        return item1, item2, corrs

@dataclass
class PairInstance:
    split: str
    scene_a: int
    img_a: int
    scene_q: int
    img_q: int
    obj_id: Union[int, str]   # NOCS uses name str, TOYL uses int
    instance_id: str          # precomputed for convenience


# -------------------------
# Base dataset
# -------------------------
class BasePairDataset(Dataset):
    """
    Base dataset:
    - keeps __getitem__ contract: (item_a, item_q, pose, obj_id, instance_id)
    - dataset-specific logic is delegated to:
        - get_item_data(...)
        - get_item_metadata(...) (optional, but both NOCS/TOYL already have it)
    """
    def __init__(self, root: str, eval: bool = True):
        self.eval = eval
        self.root = root

        self.img_size: Tuple[int, int] = (224, 224)
        self.mask_type: str = "oracle"

        # Filled by subclass
        self.K: np.ndarray = None
        self.local_root: str = None
        self.abs_poses: dict = {}
        self.obj_names: dict = {}
        self.obj_models: dict = {}
        self.obj_diams: dict = {}
        self.obj_symms: dict = {}
        self._gt_meshes: dict = {}

        # Pair data
        self.instances: List[PairInstance] = []
        self.poses: List[np.ndarray] = []
        self.corrs: List[Any] = []  # if you store corrs separately

        self.tracked_instances: List[str] = []

        self.augs_fn = self.build_test_preproc(self.img_size)

    def __len__(self) -> int:
        return len(self.instances)

    # ── Interface used by run.py ─────────────────────────────────────────────

    def frame_K(self, item: dict) -> np.ndarray:
        """Camera intrinsics (same for all frames in this dataset type)."""
        return self.K

    def anchor_subdir(self, idx: int) -> str:
        """Anchor folder sub-path (one anchor per pair index)."""
        return str(idx)

    def pose_np(self, pose) -> np.ndarray:
        """Normalize a pose (tensor or ndarray) to np.ndarray (4,4)."""
        return pose.detach().cpu().numpy() if isinstance(pose, Tensor) else np.asarray(pose)

    def pose_tensor(self, pose) -> Tensor:
        """Normalize a pose to Tensor (1,4,4) on CPU."""
        t = pose.cpu() if isinstance(pose, Tensor) else torch.from_numpy(np.asarray(pose, dtype=np.float32))
        return t.unsqueeze(0)

    @staticmethod
    def load_pair_split_instances(
        instance_list_path: str,
        tracked_path: str,
        annots_pkl_path: str,
        parse_instance_line_fn: Callable[[str, bool], Optional[Tuple[str, int, int, int, int, Any, str]]],
    ):
        """
        instance_list.txt + annots.pkl + tracked.txt
          -> (instances, poses, corrs, tracked_instances)

        parse_instance_line_fn(line, tracked=False) must return:
            (split, scene_a, img_a, scene_q, img_q, obj_id, annot_key)
        or None to skip.
        """
        instances: List[PairInstance] = []
        poses: List[np.ndarray] = []
        corrs: List[Any] = []

        annots = read_pickle(annots_pkl_path)

        for line in list_lines(instance_list_path):
            parsed = parse_instance_line_fn(line, False)
            if parsed is None:
                continue

            split, scene_a, img_a, scene_q, img_q, obj_id, annot_key = parsed

            pose = annots[annot_key]["gt"].copy()
            pose[:3, 3] = pose[:3, 3] / 1000.0  # millimetres -> metres

            poses.append(pose)
            corrs.append(annots[annot_key]["corrs"])

            instance_id = f"{scene_a}_{img_a}_{scene_q}_{img_q}_{obj_id}"
            instances.append(PairInstance(split, scene_a, img_a, scene_q, img_q, obj_id, instance_id))

        tracked_instances: List[str] = []
        for line in list_lines(tracked_path):
            parsed = parse_instance_line_fn(line, True)
            if parsed is None:
                continue
            _, scene_a, img_a, scene_q, img_q, obj_id, _ = parsed
            tracked_instances.append(f"{scene_a}_{img_a}_{scene_q}_{img_q}_{obj_id}")

        return instances, poses, corrs, tracked_instances

    def build_test_preproc(self, img_size: Tuple[int, int]) -> torchvision.transforms.Compose:
        return torchvision.transforms.Compose([ResizePair(img_size)])

    def get_mask_type(self, mask: str, eval: bool) -> str:
        """
        Semantics: during eval, 'predicted' -> 'oracle', else unchanged; train -> oracle
        """
        if eval:
            return "oracle" if mask == "predicted" else mask
        return "oracle"

    def preprocess_item(self, item: dict) -> dict:
        if "poses" in item["metadata"].keys():
            item["metadata"]["poses"] = [torch.tensor(v) for v in item["metadata"]["poses"]]

        item["mask_ori"] = item["mask"].copy()
        mask_id = item["metadata"]["mask_ids"][0]
        mask = torch.where(torch.from_numpy(item["mask"]) == mask_id, 1, 0)
        item["mask"] = mask.numpy()
        return item

    def get_obj_info(self, obj_id) -> Tuple[dict, float, list]:
        return self.obj_models[obj_id], self.obj_diams[obj_id], self.obj_symms[obj_id]

    def get_object_info(self) -> Tuple[dict, dict, dict]:
        return self.obj_models, self.obj_diams, self.obj_symms

    def get_item_data(
        self,
        root: str,
        scene_id: int,
        img_id: int,
        pose_annots: dict,
        obj_names: dict,
        obj_id: Optional[Union[int, str]] = None,
        mask_type: str = "oracle",
        hf_depth: bool = False,
    ) -> dict:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Tuple[dict, dict, np.ndarray, Union[int, str], str]:
        inst = self.instances[index]
        pose = self.poses[index]
        mask = self.get_mask_type(self.mask_type, self.eval)

        item_a = self.get_item_data(self.local_root, inst.scene_a, inst.img_a, self.abs_poses, self.obj_names, inst.obj_id, mask)
        item_q = self.get_item_data(self.local_root, inst.scene_q, inst.img_q, self.abs_poses, self.obj_names, inst.obj_id, mask)

        item_a["camera"] = self.K
        item_q["camera"] = self.K

        item_a = self.preprocess_item(item_a)
        item_q = self.preprocess_item(item_q)

        return item_a, item_q, pose, inst.obj_id, inst.instance_id

    def get_item(self, scene_id: int, img_id: int, obj_id: Union[int, str], mask_type: str = "oracle") -> dict:
        return self.get_item_data(self.local_root, scene_id, img_id, self.abs_poses, self.obj_names, obj_id, mask_type)

    def set_gt_meshes(self, gt_meshes: dict):
        self._gt_meshes = gt_meshes

    def get_gt_mesh(self, obj_id):
        return self._gt_meshes[obj_id]


def rgbd_to_pointcloud(rgb, depth, mask, K):
    """
    Convert RGB-D data to a colored point cloud in the camera frame.

    Args:
        rgb:   (H, W, 3) uint8 array, RGB image
        depth: (H, W)    float array, depth in meters
        mask:  (H, W)    bool/uint8 array, True/1 for valid pixels
        K:     (3, 3)    float array, camera intrinsic matrix

    Returns:
        pts:    (N, 3) float32 array, 3D points in camera frame
        colors: (N, 3) float32 array, RGB colors in [0, 1]
    """
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u = np.arange(W, dtype=np.float32)
    v = np.arange(H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    valid = (mask > 0) & (depth > 0)

    z = depth[valid]
    x = (uu[valid] - cx) * z / fx
    y = (vv[valid] - cy) * z / fy

    pts = np.stack([x, y, z], axis=-1).astype(np.float32)
    colors = rgb[valid].astype(np.float32) / 255.0

    return pts, colors


def pts_camera_to_world(pts_camera, gt_pose):
    """Transform points from camera frame to object/world frame."""
    R, t = gt_pose[:3, :3], gt_pose[:3, 3]
    return (R.T @ (pts_camera.T - t[:, None])).T


def calc_pts_diameter(pts: np.ndarray) -> float:
    """Maximum pairwise distance of a point set (diameter of the point cloud)."""
    if len(pts) > 500:
        pts = pts[np.linspace(0, len(pts) - 1, 500, dtype=int)]
    dists = np.sqrt(((pts[:, None] - pts[None, :]) ** 2).sum(-1))
    return float(dists.max())


class BaseRefDataset(Dataset):
    """
    Base dataset that returns:
        item_ref, item_q, rel_pose, obj_id, instance_id

    where item_* matches the NOCS/TOYL item structure:
        {
          'rgb': (H,W,3) uint8,
          'mask': (H,W) uint8/int,
          'depth': (H,W) float32 (meters),
          'metadata': {
              'cls_ids': [obj_id],
              'mask_ids': [mask_id],
              'poses': [4x4 pose (meters)],
              'boxes': [(x,y,w,h)] or [[x,y,w,h]],
              ... optional extras ...
          },
          'instance_id': str
        }
    """

    def __init__(self, mask_type: str = "oracle", zfar: float = np.inf):
        super().__init__()
        self.mask_type = mask_type
        self.zfar = zfar

        # subclasses populate these
        self.data_list = []
        self.ref_data  = {}   # ref_data[scene][obj_id] = {...}
        self._gt_meshes = {}

    def get_item_data(self, idx: int) -> dict:
        raise NotImplementedError

    def get_pose_4x4(self, idx: int) -> np.ndarray:
        raise NotImplementedError

    def get_ref_key(self, idx: int):
        """Return (scene_key, obj_id) to select reference."""
        raise NotImplementedError

    def prepare_ref_data(self, idx: int):
        """Store reference item per (scene,obj). Subclass may override."""
        scene, obj_id = self.get_ref_key(idx)
        if scene not in self.ref_data:
            self.ref_data[scene] = {}
        if obj_id not in self.ref_data[scene]:
            self.ref_data[scene][obj_id] = {
                "ref_idx": idx,
                "ref_pose": self.get_pose_4x4(idx),
                "ref_item": self.get_item_data(idx),
            }

    def __len__(self):
        return len(self.data_list)

    # ── Interface used by run.py ─────────────────────────────────────────────

    def frame_K(self, item: dict) -> np.ndarray:
        """Per-frame camera intrinsics from item metadata (BOP style)."""
        return item['metadata']['K']

    def anchor_subdir(self, idx: int) -> str:
        """Anchor folder sub-path (one anchor per unique (scene, obj_id))."""
        scene, obj_id = self.get_ref_key(idx)
        return f'{scene}/{obj_id}'

    def pose_np(self, pose) -> np.ndarray:
        """Normalize a pose to np.ndarray (4,4). Handles tensor or ndarray."""
        return pose if isinstance(pose, np.ndarray) else np.asarray(pose)

    def pose_tensor(self, pose) -> Tensor:
        """Normalize a pose to Tensor (1,4,4) on CPU."""
        arr = pose if isinstance(pose, np.ndarray) else np.asarray(pose, dtype=np.float32)
        return torch.from_numpy(arr).unsqueeze(0)

    def set_gt_meshes(self, gt_meshes: dict):
        self._gt_meshes = gt_meshes

    def get_gt_mesh(self, obj_id):
        return self._gt_meshes[obj_id]

    def iter_anchor_items(self):
        """Yield (obj_id, item_data) once per unique anchor object (first frame each)."""
        seen = {}
        for idx in range(len(self.data_list)):
            obj_id = self.get_ref_key(idx)[1]
            if obj_id not in seen:
                seen[obj_id] = idx
        for obj_id, idx in seen.items():
            yield obj_id, self.get_item_data(idx)

    def __getitem__(self, idx: int):
        item_q = self.get_item_data(idx)
        pose_q = self.get_pose_4x4(idx)

        scene, obj_id = self.get_ref_key(idx)
        ref = self.ref_data[scene][obj_id]
        item_ref = ref["ref_item"]
        pose_ref = ref["ref_pose"]

        # relative pose query wrt reference: T_q_ref = T_q * inv(T_ref)
        rel_pose = pose_q @ inv_pose(pose_ref)

        # a stable instance_id for evaluation/logging
        instance_id = item_q.get("instance_id", f"{scene}_{idx}_{obj_id}")

        return item_ref, item_q, rel_pose.astype(np.float32), obj_id, instance_id

