"""Shared BOP-style dataset loader for LINEMOD and YCBV.

Both datasets follow the same BOP directory layout and differ only in
the number of object IDs they contain.
"""
import os
import json
import cv2
import numpy as np
from os.path import join

from .base import BaseRefDataset


class BOPRefDataset(BaseRefDataset):
    """Generic BOP ref-dataset.  Subclasses set obj_id_range and dataset_name."""

    obj_id_range: range = range(1, 22)
    dataset_name: str   = 'BOP'

    def __init__(self, root: str, split_dir: str = 'test_bop',
                 mask_type: str = 'oracle', zfar: float = np.inf):
        super().__init__(mask_type=mask_type, zfar=zfar)
        self.root          = root
        self.split_dir     = split_dir
        self.split_path    = join(root, split_dir)
        self.eval_root     = root
        self.anchor_folder = join(root, 'anchor_results')
        self.mesh_root     = join(root, 'models')
        self.mesh_ext      = 'ply'
        self.mesh_scale    = 1 / 1000.

        for scene_id in sorted(os.listdir(self.split_path)):
            scene_path = join(self.split_path, scene_id)
            if not os.path.isdir(scene_path):
                continue

            with open(join(scene_path, 'scene_camera.json'))  as f: scene_camera  = json.load(f)
            with open(join(scene_path, 'scene_gt.json'))       as f: scene_gt      = json.load(f)
            with open(join(scene_path, 'scene_gt_info.json')) as f: scene_gt_info = json.load(f)

            for obj_id in self.obj_id_range:
                first_found = False
                for view_id in scene_camera:
                    sample_id = next(
                        (n for n, gt in enumerate(scene_gt[view_id])
                         if int(gt['obj_id']) == obj_id),
                        -1)
                    if sample_id < 0:
                        continue

                    self.data_list.append({
                        'scene':     scene_id,
                        'view':      f'{int(view_id):06d}',
                        'cam':       scene_camera[view_id],
                        'gt':        scene_gt[view_id],
                        'gt_info':   scene_gt_info[view_id],
                        'sample_id': sample_id,
                        'obj_id':    obj_id,
                    })

                    if not first_found:
                        self.prepare_ref_data(len(self.data_list) - 1)
                        first_found = True

        print(f'[{self.dataset_name}] split={split_dir}  #samples={len(self.data_list)}')

    # ── IO helpers ────────────────────────────────────────────────────────────

    def _rgb_path(self, scene: str, view: str) -> str:
        p = join(self.split_path, scene, 'rgb', f'{view}.png')
        return p if os.path.exists(p) else join(self.split_path, scene, 'rgb', f'{view}.jpg')

    def _depth_path(self, scene: str, view: str) -> str:
        p = join(self.split_path, scene, 'depth', f'{view}.png')
        return p if os.path.exists(p) else join(self.split_path, scene, 'depth', f'{view}.jpg')

    def _mask_path(self, scene: str, view: str, sample_id: int) -> str:
        if self.mask_type != 'oracle':
            raise RuntimeError(f'mask_type={self.mask_type!r} not implemented.')
        return join(self.split_path, scene, 'mask_visib', f'{view}_{int(sample_id):06d}.png')

    # ── Required BaseRefDataset overrides ─────────────────────────────────────

    def get_ref_key(self, idx: int):
        d = self.data_list[idx]
        return d['scene'], d['obj_id']

    def get_pose_4x4(self, idx: int) -> np.ndarray:
        d  = self.data_list[idx]
        gt = d['gt'][d['sample_id']]
        T  = np.eye(4, dtype=np.float32)
        T[:3, :3] = np.asarray(gt['cam_R_m2c'], dtype=np.float32).reshape(3, 3)
        T[:3, 3]  = np.asarray(gt['cam_t_m2c'], dtype=np.float32).reshape(3) / 1000.0
        return T

    def get_item_data(self, idx: int) -> dict:
        d         = self.data_list[idx]
        scene     = d['scene']
        view      = d['view']
        obj_id    = int(d['obj_id'])
        sample_id = int(d['sample_id'])
        cam       = d['cam']

        rgb = cv2.cvtColor(
            cv2.imread(self._rgb_path(scene, view), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2RGB)

        depth_scale = float(cam.get('depth_scale', 1.0))
        depth_path = self._depth_path(scene, view)
        depth = (cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
                 .astype(np.float32) * 1e-3 * depth_scale)
        if np.isfinite(self.zfar):
            depth[(depth < 1e-6) | (depth >= self.zfar)] = 0.0

        mask = cv2.imread(self._mask_path(scene, view, sample_id), cv2.IMREAD_UNCHANGED)

        info = d['gt_info'][sample_id]
        box  = info.get('bbox_visib', info.get('bbox_obj'))
        K    = np.asarray(cam['cam_K'], dtype=np.float32).reshape(3, 3)

        metadata = {
            'cls_ids':  [obj_id],
            'mask_ids': [255],
            'poses':    [self.get_pose_4x4(idx)],
            'boxes':    [box] if box is not None else [],
            'K':        K,
        }
        return {
            'rgb':         rgb,
            'mask':        mask,
            'depth':       depth.astype(np.float32),
            'metadata':    metadata,
            'instance_id': f'{scene}_{view}_{obj_id}_{sample_id}',
            'scene':       scene,
            'view':        view,
            'sample_id':   sample_id,
            'rgb_path':    self._rgb_path(scene, view),
            'depth_path':  depth_path,
        }


class LINEMODDataset(BOPRefDataset):
    obj_id_range = range(1, 16)
    dataset_name = 'LINEMOD'


class YCBVDataset(BOPRefDataset):
    obj_id_range = range(1, 22)
    dataset_name = 'YCBV'
