"""Self-contained YCBInEOAT dataset for anchor-based 6D pose evaluation.

Extends BaseRefDataset so __getitem__ returns the standard
(item_ref, item_q, rel_pose, obj_id, instance_id) 5-tuple.

item_ref['metadata'] keys:
    K, poses, gt_mesh, gt_diameter,
    gt_mesh_dict, trans_disc, ob_id

item_q['metadata'] keys:
    K, poses, obj_f, ycb_obj, ob_id, frame_idx
"""
import os
import glob
import json
import logging

import cv2
import numpy as np
import trimesh

from .base import BaseRefDataset, calc_pts_diameter


# ── Constants ─────────────────────────────────────────────────────────────────

_VIDEONAME_TO_OBJ = {
    'bleach0':                        '021_bleach_cleanser',
    'bleach_hard_00_03_chaitanya':    '021_bleach_cleanser',
    'cracker_box_reorient':           '003_cracker_box',
    'cracker_box_yalehand0':          '003_cracker_box',
    'mustard0':                       '006_mustard_bottle',
    'mustard_easy_00_02':             '006_mustard_bottle',
    'sugar_box1':                     '004_sugar_box',
    'sugar_box_yalehand0':            '004_sugar_box',
    'tomato_soup_can_yalehand0':      '005_tomato_soup_can',
}

_OBJ_NAME2ID = {
    '019_pitcher_base':   '11',
    '010_potted_meat_can': '9',
    '021_bleach_cleanser': '12',
    '006_mustard_bottle':  '5',
    '003_cracker_box':     '2',
    '004_sugar_box':       '3',
    '005_tomato_soup_can': '4',
}


# ── Anchor path helpers ───────────────────────────────────────────────────────

def _anchor_gt_pose_path(anchor_root: str, obj_name: str) -> str:
    return os.path.join(anchor_root, obj_name, f'{obj_name}_gt_pose.txt')

def _anchor_K_path(anchor_root: str, obj_name: str) -> str:
    return os.path.join(anchor_root, obj_name, 'K.txt')


# ── YcbineoatReader ───────────────────────────────────────────────────────────

class YcbineoatReader:
    """Minimal YCBInEOAT per-sequence reader (no foundationpose dependency)."""

    def __init__(self, video_dir: str, downscale: float = 1.0,
                 shorter_side: int = None, zfar: float = np.inf):
        self.video_dir   = video_dir
        self.downscale   = downscale
        self.zfar        = zfar
        self.color_files = sorted(glob.glob(os.path.join(video_dir, 'rgb', '*.png')))

        self.K = np.loadtxt(os.path.join(video_dir, 'cam_K.txt')).reshape(3, 3)

        self.id_strs = [
            os.path.basename(f).replace('.png', '') for f in self.color_files
        ]

        self.H, self.W = cv2.imread(self.color_files[0]).shape[:2]

        if shorter_side is not None:
            self.downscale = shorter_side / min(self.H, self.W)

        self.H = int(self.H * self.downscale)
        self.W = int(self.W * self.downscale)
        self.K[:2] *= self.downscale

        self.gt_pose_files = sorted(glob.glob(os.path.join(video_dir, 'annotated_poses', '*')))

    def __len__(self) -> int:
        return len(self.color_files)

    def get_video_name(self) -> str:
        return self.video_dir.rstrip('/').split('/')[-1]

    def get_video_name_full(self) -> str:
        return _VIDEONAME_TO_OBJ[self.get_video_name()]

    def get_obj_id(self) -> str:
        return _OBJ_NAME2ID[self.get_video_name_full()]

    def get_gt_pose(self, i: int):
        """Returns (4,4) GT pose or None if unavailable."""
        try:
            return np.loadtxt(self.gt_pose_files[i]).reshape(4, 4)
        except Exception:
            logging.info('GT pose not found, returning None')
            return None


# ── YcbineoatDataset ──────────────────────────────────────────────────────────

class YcbineoatDataset(BaseRefDataset):
    """YCBInEOAT dataset; extends BaseRefDataset for a unified 5-tuple output.

    __getitem__ returns (item_ref, item_q, rel_pose, obj_id, instance_id) where:
        obj_id – YCB object name string (e.g. '021_bleach_cleanser')
    """

    @staticmethod
    def get_anchor_objs(obj_folders: list, data_root: str) -> list:
        """Deduplicated YCB object names (in order) for the given sequences."""
        seen = {}
        for obj_f in obj_folders:
            video_dir = os.path.join(data_root, obj_f)
            reader    = YcbineoatReader(video_dir)
            seen.setdefault(reader.get_video_name_full(), True)
        return list(seen.keys())

    def __init__(self, data_root: str, obj_folders: list,
                 anchor_path: str = None,
                 ycbv_model_info_path: str = None,
                 ycb_model_path: str = None,
                 running_stride: int = 1):
        super().__init__()
        if anchor_path          is None: anchor_path          = os.path.join(data_root, 'anchor_results')
        if ycbv_model_info_path is None: ycbv_model_info_path = os.path.join(data_root, 'models_info.json')
        if ycb_model_path       is None: ycb_model_path       = os.path.join(data_root, 'models')
        self.eval_root     = data_root
        self.anchor_folder = anchor_path

        with open(ycbv_model_info_path) as f:
            model_info = json.load(f)
        self._model_info_path = ycbv_model_info_path

        # Pre-load heavy per-YCB-object data (once per unique ycb_obj).
        self._anchor_data = {}

        for obj_f in obj_folders:
            video_dir = os.path.join(data_root, obj_f)
            reader    = YcbineoatReader(video_dir)

            # apply stride to both colour and pose file lists
            reader.color_files   = reader.color_files[::running_stride]
            reader.gt_pose_files = reader.gt_pose_files[::running_stride]

            ob_id    = reader.get_obj_id()
            ycb_obj  = reader.get_video_name_full()

            if ycb_obj not in self._anchor_data:
                trans_disc = [{'R': np.eye(3), 't': np.zeros((3, 1))}]
                for sym in model_info[ob_id].get('symmetries_discrete', []):
                    M = np.reshape(sym, (4, 4))
                    trans_disc.append({'R': M[:3, :3], 't': M[:3, 3:4]})

                gt_mesh_path = os.path.join(ycb_model_path, 'models', ycb_obj, 'textured_simple.obj')
                gt_mesh = trimesh.load(gt_mesh_path)
                if not isinstance(gt_mesh, trimesh.Trimesh):
                    gt_mesh = trimesh.util.concatenate(list(gt_mesh.geometry.values()))
                gt_diameter = calc_pts_diameter(np.asarray(gt_mesh.vertices))

                try:
                    K_anchor    = np.loadtxt(_anchor_K_path(anchor_path, ycb_obj))
                    gt_pose_a   = np.loadtxt(_anchor_gt_pose_path(anchor_path, ycb_obj))
                except (FileNotFoundError, OSError):
                    K_anchor = gt_pose_a = None

                self._anchor_data[ycb_obj] = {
                    'ob_id':       ob_id,
                    'trans_disc':  trans_disc,
                    'gt_mesh':     gt_mesh,
                    'gt_mesh_path': gt_mesh_path,
                    'gt_diameter': gt_diameter,
                    'gt_mesh_dict': {
                        'pts':     np.asarray(gt_mesh.vertices) * 1e3,
                        'normals': np.asarray(gt_mesh.face_normals),
                        'faces':   np.asarray(gt_mesh.faces),
                    },
                    'K_anchor':    K_anchor,
                    'gt_pose_a':   gt_pose_a,
                }

            first_idx = len(self.data_list)
            frame_idx = 0
            for i in range(len(reader.color_files)):
                gt_pose = reader.get_gt_pose(i)
                if gt_pose is None:
                    continue
                color_file = reader.color_files[i]
                self.data_list.append({
                    'obj_f':      obj_f,
                    'ycb_obj':    ycb_obj,
                    'ob_id':      ob_id,
                    'K':          reader.K,
                    'H':          reader.H,
                    'W':          reader.W,
                    'zfar':       reader.zfar,
                    'gt_pose':    gt_pose,
                    'color_file': color_file,
                    'depth_file': color_file.replace('rgb', 'depth'),
                    'mask_file':  color_file.replace('rgb', 'gt_mask'),
                    'frame_idx':  frame_idx,
                })
                frame_idx += 1

            # Populate ref_data only when anchor files are available.
            if frame_idx > 0 and self._anchor_data[ycb_obj]['gt_pose_a'] is not None:
                self.prepare_ref_data(first_idx)

    # ── BaseRefDataset interface ───────────────────────────────────────────────

    def get_ref_key(self, idx: int):
        ycb_obj = self.data_list[idx]['ycb_obj']
        return ycb_obj, ycb_obj  # scene = obj_id = ycb_obj name

    def get_pose_4x4(self, idx: int) -> np.ndarray:
        return self.data_list[idx]['gt_pose'].astype(np.float32)

    def prepare_ref_data(self, idx: int):
        scene, obj_id = self.get_ref_key(idx)
        if scene in self.ref_data and obj_id in self.ref_data.get(scene, {}):
            return
        if scene not in self.ref_data:
            self.ref_data[scene] = {}

        ad        = self._anchor_data[obj_id]
        frame     = self.get_item_data(idx)
        self.ref_data[scene][obj_id] = {
            'ref_idx':  idx,
            'ref_pose': ad['gt_pose_a'],
            'ref_item': {
                'rgb':   frame['rgb'],
                'depth': frame['depth'],
                'mask':  frame['mask'],
                'metadata': {
                    'K':           ad['K_anchor'],
                    'poses':       [ad['gt_pose_a']],
                    'gt_mesh':     ad['gt_mesh'],
                    'gt_diameter': ad['gt_diameter'],
                    'gt_mesh_dict': ad['gt_mesh_dict'],
                    'trans_disc':  ad['trans_disc'],
                    'ob_id':       ad['ob_id'],
                },
            },
        }

    def get_item_data(self, idx: int) -> dict:
        d = self.data_list[idx]
        H, W, zfar = d['H'], d['W'], d['zfar']

        color = cv2.cvtColor(cv2.imread(d['color_file']), cv2.COLOR_BGR2RGB)

        depth_path = d['depth_file']
        depth_raw = cv2.imread(depth_path, -1)
        depth = cv2.resize(depth_raw, (W, H),
                           interpolation=cv2.INTER_NEAREST).astype(np.float32) / 1e3
        depth[(depth < 0.001) | (depth >= zfar)] = 0

        mask_raw = cv2.imread(d['mask_file'], -1)
        if mask_raw.ndim == 3:
            for c in range(3):
                if mask_raw[..., c].sum() > 0:
                    mask_raw = mask_raw[..., c]
                    break
        mask = cv2.resize(mask_raw.astype(np.uint8), (W, H),
                          interpolation=cv2.INTER_NEAREST).astype(np.bool_)

        return {
            'rgb':   color,
            'depth': depth,
            'mask':  mask,
            'metadata': {
                'K':         d['K'],
                'poses':     [d['gt_pose'].astype(np.float32)],
                'obj_f':     d['obj_f'],
                'ycb_obj':   d['ycb_obj'],
                'ob_id':     d['ob_id'],
                'frame_idx': d['frame_idx'],
            },
            'rgb_path':   d['color_file'],
            'depth_path': depth_path,
        }

    def anchor_subdir(self, idx: int) -> str:
        """Flat YCB object name as anchor subdir (e.g. '021_bleach_cleanser')."""
        return self.data_list[idx]['ycb_obj']

    def get_object_info(self):
        """Return (obj_models, obj_diams, obj_symms) keyed by BOP int id AND
        YCB name (e.g. 12 and '021_bleach_cleanser' both resolve to the same
        entry) so downstream code that receives either form works.

        Why: __getitem__ returns obj_id as the YCB name string, but the BOP
        toolkit / models_info.json use int ids — the two forms need to coexist
        in EvaluatorOryon's dicts.

        Compatible with EvaluatorOryon.add_object_info().
        obj_models: pts in mm.  obj_diams: mm.  obj_symms: raw sym transforms.
        """
        from bop_toolkit_oryon.misc import get_symmetry_transformations
        from evaluator import apply_ycbv_symmetry_overrides
        from evaluator import SYM_MODE, apply_hausdorff_symmetry_overrides
        with open(self._model_info_path) as f:
            model_info_all = json.load(f)
        obj_models, obj_diams, obj_symms = {}, {}, {}
        for ycb_obj, ad in self._anchor_data.items():
            int_id = int(ad['ob_id'])
            mi     = apply_ycbv_symmetry_overrides(model_info_all[ad['ob_id']], int_id)
            if SYM_MODE == 'hausdorff':
                mi = apply_hausdorff_symmetry_overrides(mi, 'ycbineoat', int_id)
            sym    = get_symmetry_transformations(mi, max_sym_disc_step=0.05)
            for k in (int_id, ycb_obj):
                obj_models[k] = ad['gt_mesh_dict']
                obj_diams[k]  = mi['diameter']   # mm from models_info.json
                obj_symms[k]  = sym
        return obj_models, obj_diams, obj_symms
