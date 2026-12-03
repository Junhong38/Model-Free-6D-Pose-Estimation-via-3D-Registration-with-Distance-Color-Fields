"""Self-contained HO3D dataset for anchor-based 6D pose evaluation.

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
import pickle

import cv2
import numpy as np
import trimesh

from .base import BaseRefDataset, calc_pts_diameter


# ── Constants ─────────────────────────────────────────────────────────────────

# OpenCV → OpenGL camera convention (flip Y and Z axes)
_GLCAM_IN_CVCAM = np.array(
    [[1,  0,  0, 0],
     [0, -1,  0, 0],
     [0,  0, -1, 0],
     [0,  0,  0, 1]], dtype=np.float64)

# Video-prefix → YCB object name
_VIDEO2NAME = {
    'AP10': '019_pitcher_base',
    'AP11': '019_pitcher_base',
    'AP':   '019_pitcher_base',
    'MPM':  '010_potted_meat_can',
    'SB':   '021_bleach_cleanser',
    'SM':   '006_mustard_bottle',
}

# YCB object name → BOP object id string
_OBJ_NAME2ID = {
    '019_pitcher_base':   '11',
    '010_potted_meat_can': '9',
    '021_bleach_cleanser': '12',
    '006_mustard_bottle':  '5',
    '003_cracker_box':     '2',
    '004_sugar_box':       '3',
    '005_tomato_soup_can': '4',
}

_DEPTH_SCALE = 0.00012498664727900177


# ── Anchor path helpers ───────────────────────────────────────────────────────

def _anchor_gt_pose_path(anchor_root: str, obj_name: str) -> str:
    return os.path.join(anchor_root, obj_name, f'{obj_name}_gt_pose.txt')

def _anchor_K_path(anchor_root: str, obj_name: str) -> str:
    return os.path.join(anchor_root, obj_name, 'K.txt')


# ── Ho3dReader ────────────────────────────────────────────────────────────────

class Ho3dReader:
    """Minimal HO3D per-sequence reader (no foundationpose dependency)."""

    def __init__(self, video_dir: str, root_dir: str):
        self.video_dir  = video_dir
        self.ho3d_root  = root_dir
        self.color_files = sorted(glob.glob(os.path.join(video_dir, 'rgb', '*.jpg')))

        meta_file = self.color_files[0].replace('.jpg', '.pkl').replace('rgb', 'meta')
        self.K = pickle.load(open(meta_file, 'rb'))['camMat']

        self.id_strs = [
            os.path.basename(f).split('.')[0] for f in self.color_files
        ]

    def __len__(self) -> int:
        return len(self.color_files)

    def get_video_name(self) -> str:
        return os.path.dirname(os.path.abspath(self.color_files[0])).split('/')[-2]

    def get_video_name_full(self) -> str:
        video_name = self.get_video_name()
        for prefix, obj_name in _VIDEO2NAME.items():
            if video_name.startswith(prefix):
                return obj_name
        raise RuntimeError(f'Unknown HO3D video name: {video_name}')

    def get_obj_id(self) -> str:
        return _OBJ_NAME2ID[self.get_video_name_full()]

    def get_gt_pose(self, i: int):
        """Returns (4,4) GT pose in metres, or None if unavailable."""
        meta_file = self.color_files[i].replace('.jpg', '.pkl').replace('rgb', 'meta')
        meta = pickle.load(open(meta_file, 'rb'))
        if meta['objTrans'] is None:
            return None
        T = np.eye(4)
        T[:3, 3]  = meta['objTrans']
        T[:3, :3] = cv2.Rodrigues(meta['objRot'].reshape(3))[0]
        return _GLCAM_IN_CVCAM @ T


# ── Ho3dDataset ───────────────────────────────────────────────────────────────

class Ho3dDataset(BaseRefDataset):
    """HO3D dataset; extends BaseRefDataset for a unified 5-tuple output.

    __getitem__ returns (item_ref, item_q, rel_pose, obj_id, instance_id) where:
        obj_id – YCB object name string (e.g. '010_potted_meat_can')
    """

    _depth_scale = _DEPTH_SCALE

    @staticmethod
    def get_anchor_objs(obj_folders: list, data_root: str) -> list:
        """Deduplicated YCB object names (in order) for the given sequences."""
        seen = {}
        for obj_f in obj_folders:
            video_dir = os.path.join(data_root, 'evaluation', obj_f)
            reader    = Ho3dReader(video_dir, data_root)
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
        # Stored temporarily in self._anchor_data; used by prepare_ref_data.
        self._anchor_data = {}

        for obj_f in obj_folders:
            video_dir = os.path.join(data_root, 'evaluation', obj_f)
            reader    = Ho3dReader(video_dir, data_root)
            ob_id     = reader.get_obj_id()
            ycb_obj   = reader.get_video_name_full()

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

            first_idx  = len(self.data_list)
            frame_idx  = 0
            for i in range(0, len(reader.color_files), running_stride):
                gt_pose = reader.get_gt_pose(i)
                if gt_pose is None:
                    continue
                color_file = reader.color_files[i]
                index      = int(os.path.basename(color_file).split('.')[0])
                self.data_list.append({
                    'obj_f':      obj_f,
                    'ycb_obj':    ycb_obj,
                    'ob_id':      ob_id,
                    'K':          reader.K,
                    'gt_pose':    gt_pose,
                    'color_file': color_file,
                    'depth_path': color_file.replace('.jpg', '.png').replace('rgb', 'depth'),
                    'mask_path':  os.path.join(
                        data_root, 'masks_XMem', obj_f, f'{index:05d}.png'),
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
        d         = self.data_list[idx]
        color     = cv2.cvtColor(cv2.imread(d['color_file']), cv2.COLOR_BGR2RGB)
        depth_path = d['depth_path']
        depth_raw = cv2.imread(depth_path, -1)
        depth     = (depth_raw[..., 2].astype(np.int32) + depth_raw[..., 1].astype(np.int32) * 256) * self._depth_scale
        mask      = cv2.imread(d['mask_path'], -1).astype(np.bool_)
        return {
            'rgb':   color,
            'depth': depth.astype(np.float32),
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
                mi = apply_hausdorff_symmetry_overrides(mi, 'ho3d', int_id)
            sym    = get_symmetry_transformations(mi, max_sym_disc_step=0.05)
            for k in (int_id, ycb_obj):
                obj_models[k] = ad['gt_mesh_dict']
                obj_diams[k]  = mi['diameter']   # mm from models_info.json
                obj_symms[k]  = sym
        return obj_models, obj_diams, obj_symms
