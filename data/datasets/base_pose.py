"""PoseAnchorDataset and PosePairDataset: one interface over the six benchmarks."""
import os
import numpy as np
import trimesh
from torch.utils.data import Dataset

from .bad_indices import get_bad_indices
from .base import (
    BaseRefDataset, rgbd_to_pointcloud, pts_camera_to_world,
)
from . import TOYLDataset, NOCSDataset, LINEMODDataset, YCBVDataset
from .ho3d import Ho3dDataset
from .ycbineoat import YcbineoatDataset


# ── Dataset configs ───────────────────────────────────────────────────────────

# Override via env var: POSE_DATA_ROOT=<dir> points the loaders at another copy of the tree.
_DATA_ROOT = os.environ.get('POSE_DATA_ROOT', './pose_data')

def _d(*parts):
    return os.path.join(_DATA_ROOT, *parts)

DATASET_CONFIGS = {
    'toyl': {
        'data_root':    _DATA_ROOT,
        'depth_scale':  1 / 1000.,
        'mesh_root':    _d('toyl', 'models'),
        'mesh_ext':     'ply',
        'mesh_scale':   1 / 1000.,
        'dataset_cls':  TOYLDataset,
        'dataset_kwargs': {'eval': True},
    },
    'nocs': {
        'data_root':    _DATA_ROOT,
        'depth_scale':  1 / 1000.,
        'mesh_root':    _d('nocs', 'models'),
        'mesh_ext':     'obj',
        'mesh_scale':   None,
        'dataset_cls':  NOCSDataset,
        'dataset_kwargs': {'eval': True},
    },
    'lm': {
        'data_root':    _d('lm'),
        'depth_scale':  1.0,
        'mesh_root':    _d('lm', 'models'),
        'mesh_ext':     'ply',
        'mesh_scale':   1 / 1000.,
        'dataset_cls':  LINEMODDataset,
        'dataset_kwargs': {},
    },
    'ycbv': {
        'data_root':    _d('ycbv'),
        'depth_scale':  1.0,
        'mesh_root':    _d('ycbv', 'models'),
        'mesh_ext':     'ply',
        'mesh_scale':   1 / 1000.,
        'dataset_cls':  YCBVDataset,
        'dataset_kwargs': {},
    },
    'ho3d': {
        'data_root':    _d('ho3d'),
        'depth_scale':  1.0,
        'mesh_root':    None,
        'mesh_ext':     None,
        'mesh_scale':   None,
        'dataset_cls':  Ho3dDataset,
        'dataset_kwargs': {
            'obj_folders': [
                'MPM10', 'MPM11', 'MPM12', 'MPM13', 'MPM14',
                'AP10',  'AP11',  'AP12',  'AP13',  'AP14',
                'SB11',  'SB13',  'SM1',
            ],
            'running_stride': 10,
        },
    },
    'ycbineoat': {
        'data_root':    _d('ycbineoat'),
        'depth_scale':  1.0,
        'mesh_root':    None,
        'mesh_ext':     None,
        'mesh_scale':   None,
        'dataset_cls':  YcbineoatDataset,
        'dataset_kwargs': {
            'obj_folders': [
                'bleach0',
                'bleach_hard_00_03_chaitanya',
                'cracker_box_reorient',
                'cracker_box_yalehand0',
                'mustard0',
                'mustard_easy_00_02',
                'sugar_box1',
                'sugar_box_yalehand0',
                'tomato_soup_can_yalehand0',
            ],
            'running_stride': 10,
        },
    },
}


# ── Lazy mesh loading ─────────────────────────────────────────────────────────

def _load_single_mesh(cfg, obj_id):
    """Load a single GT mesh by obj_id. Returns (mesh, path)."""
    mesh_root  = cfg['mesh_root']
    mesh_ext   = cfg['mesh_ext']
    mesh_scale = cfg['mesh_scale']

    if mesh_ext == 'ply':
        path = os.path.join(mesh_root, f'obj_{int(obj_id):06d}.ply')
        mesh = trimesh.load(path, process=False)
        mesh.vertices = mesh.vertices * mesh_scale
    else:  # obj (nocs)
        path = os.path.join(mesh_root, f'{obj_id}.obj')
        mesh = trimesh.load(path)
        if not isinstance(mesh, trimesh.Trimesh):
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    return mesh, path


class LazyMeshDict(dict):
    """Dict that loads GT meshes on first access. Also stores mesh paths."""
    def __init__(self, cfg, dataset):
        super().__init__()
        self._cfg = cfg
        self.paths = {}
        if cfg['mesh_root'] is None:
            self.update({obj_id: ad['gt_mesh']
                         for obj_id, ad in dataset._anchor_data.items()})
            self.paths.update({obj_id: ad['gt_mesh_path']
                               for obj_id, ad in dataset._anchor_data.items()})
            self._lazy = False
        else:
            self._lazy = True

    def __missing__(self, obj_id):
        if not self._lazy:
            raise KeyError(obj_id)
        mesh, path = _load_single_mesh(self._cfg, obj_id)
        self[obj_id] = mesh
        self.paths[obj_id] = path
        return mesh


# ── Frame construction ────────────────────────────────────────────────────────

def _to_frame(item, depth_scale, K, gt_meshes, obj_id):
    rgb     = item['rgb']
    depth   = item['depth'].astype(np.float32) * depth_scale
    mask    = item['mask'].astype(bool)
    p = item['metadata']['poses'][0]
    gt_pose = p.cpu().numpy().astype(np.float32) if hasattr(p, 'cpu') else np.asarray(p, dtype=np.float32)
    K       = np.asarray(K, dtype=np.float32)
    try:
        gt_mesh = gt_meshes[obj_id]
    except KeyError:
        gt_mesh = gt_meshes[str(obj_id)]
    gt_mesh_path = gt_meshes.paths.get(obj_id) or gt_meshes.paths.get(str(obj_id))

    pts_camera, colors = rgbd_to_pointcloud(rgb, depth, mask, K)
    pts_world = pts_camera_to_world(pts_camera, gt_pose)

    return {
        'rgb': rgb, 'depth': depth, 'mask': mask,
        'gt_pose': gt_pose, 'K': K,
        'gt_mesh': gt_mesh, 'gt_mesh_path': gt_mesh_path,
        'pts_camera': pts_camera, 'pts_world': pts_world, 'colors': colors,
        'rgb_path': item.get('rgb_path', ''),
        'depth_path': item.get('depth_path', ''),
    }


# ── PoseAnchorDataset ────────────────────────────────────────────────────────

class PoseAnchorDataset(Dataset):
    """Unified anchor dataset for the six pose datasets.

    Each item is a frame dict with: rgb, depth, mask, gt_pose, K, gt_mesh,
    gt_mesh_path, pts_camera, pts_world, colors, obj_id, instance_id.

    Args:
        dataset_name: One of the supported dataset names.
        preload: If True, load and cache all frames into memory at init time.
            If False (default), load each frame on-the-fly in __getitem__.
        anchor_mode: For anchor-query datasets (ho3d/ycbineoat), selects which
            frame supplies rgb/depth/mask/K/gt_pose.
                'any6d'    (default) — read color.png, depth.png, mask.png,
                           K.txt, <obj>_gt_pose.txt from the upstream
                           <anchor_folder>/<obj>/ (matches the Any6D
                           evaluation protocol — same frame as pose_data's
                           ref_data so downstream registration is consistent).
                'onthefly' — use the first frame of the dataset
                           loader. Ignored for datasets
                           that are not anchor-query.
    """

    DATASETS = list(DATASET_CONFIGS.keys())

    def __init__(self, dataset_name, preload=False, anchor_mode='any6d'):
        super().__init__()
        assert dataset_name in DATASET_CONFIGS, \
            f"Unknown dataset '{dataset_name}'. Choose from {self.DATASETS}"
        assert anchor_mode in ('any6d', 'onthefly'), \
            f"anchor_mode must be 'any6d' or 'onthefly', got {anchor_mode!r}"

        self.dataset_name = dataset_name
        self.cfg = DATASET_CONFIGS[dataset_name]
        self.depth_scale = self.cfg['depth_scale']
        self.preload = preload
        self.anchor_mode = anchor_mode

        # Build underlying dataset
        self.dataset = self.cfg['dataset_cls'](
            self.cfg['data_root'], **self.cfg['dataset_kwargs'])

        # Lazy mesh loader
        self.gt_meshes = LazyMeshDict(self.cfg, self.dataset)
        self.dataset.set_gt_meshes(self.gt_meshes)

        # Pre-compute anchor list: [(obj_id, idx_or_subdir_info), ...]
        self._anchors = self._build_anchor_list()

        # Preload all frames if requested
        self._cache = None
        if self.preload:
            self._cache = [self._load_frame(i) for i in range(len(self._anchors))]

    def _build_anchor_list(self):
        if isinstance(self.dataset, BaseRefDataset):
            # ho3d / ycbineoat: one per unique YCB object name
            seen = {}
            for idx in range(len(self.dataset.data_list)):
                obj_id = self.dataset.get_ref_key(idx)[1]
                if obj_id not in seen:
                    seen[obj_id] = idx
            return [('ref', obj_id, idx) for obj_id, idx in seen.items()]
        else:
            # BasePairDataset (toyl/nocs) and BOPRefDataset (lm/ycbv)
            anchors = []
            seen = set()
            for idx in range(len(self.dataset)):
                subdir = self.dataset.anchor_subdir(idx)
                if subdir in seen:
                    continue
                seen.add(subdir)
                anchors.append(('pair', idx))
            return anchors

    def __len__(self):
        return len(self._anchors)

    def _load_frame(self, index):
        """Load a single frame from disk."""
        entry = self._anchors[index]

        if entry[0] == 'ref':
            _, obj_id, idx = entry
            item = self.dataset.get_item_data(idx)
            K = item['metadata']['K']
            instance_id = f'{obj_id}_anchor'
            # Only ho3d/ycbineoat store per-obj color.png/depth.png/mask.png/
            # K.txt/<obj>_gt_pose.txt at <anchor_folder>/<obj>/. BOP datasets
            # (ycbv/lm) are also BaseRefDataset but use scene/obj_id nesting,
            # so skip them.
            if self.anchor_mode == 'any6d' \
                    and isinstance(self.dataset, (Ho3dDataset, YcbineoatDataset)):
                item, K = self._load_any6d_ref_item(item, obj_id)
        else:
            _, idx = entry
            item_a, _, _, obj_id, instance_id = self.dataset[idx]
            item = item_a
            K = self.dataset.frame_K(item)

        frame = _to_frame(item, self.depth_scale, K, self.gt_meshes, obj_id)
        frame['obj_id'] = obj_id
        frame['instance_id'] = instance_id
        return frame

    def _load_any6d_ref_item(self, item, obj_id):
        """Override rgb/depth/mask/K/gt_pose with files from the upstream
        <anchor_folder>/<obj>/ — the same frame Any6D's run_ho3d_anchor.py
        uses. Ensures the anchor mesh we generate is pose-consistent with
        the gt_pose_a that Ho3dDataset/YcbineoatDataset load from disk.

        Expected files (produced by the original Any6D anchor pipeline):
          color.png  — BGR (cv2 convention), converted to RGB here
          depth.png  — 16-bit mm, converted to float32 metres (/1000) here
          mask.png   — uint8 or 3-channel; truthy → object
          K.txt      — 3x3 camera intrinsics
          <obj>_gt_pose.txt — 4x4 camera-from-world pose for this frame
        """
        import cv2
        from PIL import Image
        folder = os.path.join(self.dataset.anchor_folder, obj_id)
        c_path = os.path.join(folder, 'color.png')
        d_path = os.path.join(folder, 'depth.png')
        m_path = os.path.join(folder, 'mask.png')
        k_path = os.path.join(folder, 'K.txt')
        g_path = os.path.join(folder, f'{obj_id}_gt_pose.txt')
        for p in (c_path, d_path, m_path, k_path, g_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(
                    f'PoseAnchorDataset(anchor_mode="any6d") expected {p} but '
                    'file is missing. Pass anchor_mode="onthefly" to fall '
                    'back to the dataset loader.')

        rgb = np.asarray(Image.open(c_path).convert('RGB'))
        depth_raw = cv2.imread(d_path, cv2.IMREAD_ANYDEPTH)
        depth = depth_raw.astype(np.float32) / 1000.0  # mm → m
        mask_raw = cv2.imread(m_path, cv2.IMREAD_UNCHANGED)
        mask = (mask_raw[..., 0] if mask_raw.ndim == 3 else mask_raw) > 0
        K = np.loadtxt(k_path).astype(np.float32)
        gt_pose = np.loadtxt(g_path).astype(np.float32)

        new_item = dict(item)
        new_item['rgb'] = rgb
        new_item['depth'] = depth
        new_item['mask'] = mask
        meta = dict(item.get('metadata', {}))
        meta['K'] = K
        meta['poses'] = [gt_pose]
        new_item['metadata'] = meta
        new_item['rgb_path'] = c_path
        new_item['depth_path'] = d_path
        return new_item, K

    def __getitem__(self, index):
        if self._cache is not None:
            return self._cache[index]
        return self._load_frame(index)


# ── PosePairDataset ──────────────────────────────────────────────────────────

class PosePairDataset(Dataset):
    """Unified pair dataset for the six pose datasets.

    Each item is a dict with: anchor, query (both frame dicts),
    rel_pose, obj_id, instance_id.

    Pairs where the query has no GT pose are skipped.
    """

    DATASETS = list(DATASET_CONFIGS.keys())

    def __init__(self, dataset_name):
        super().__init__()
        assert dataset_name in DATASET_CONFIGS, \
            f"Unknown dataset '{dataset_name}'. Choose from {self.DATASETS}"

        self.dataset_name = dataset_name
        self.cfg = DATASET_CONFIGS[dataset_name]
        self.depth_scale = self.cfg['depth_scale']
        self._bad_indices = get_bad_indices(dataset_name)

        # Build underlying dataset
        self.dataset = self.cfg['dataset_cls'](
            self.cfg['data_root'], **self.cfg['dataset_kwargs'])

        # Lazy mesh loader
        self.gt_meshes = LazyMeshDict(self.cfg, self.dataset)

        self.dataset.set_gt_meshes(self.gt_meshes)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if index in self._bad_indices:
            return None
        item_a, item_q, rel_pose, obj_id, instance_id = self.dataset[index]

        if item_q['metadata']['poses'][0] is None:
            return None

        K_a = self.dataset.frame_K(item_a)
        K_q = self.dataset.frame_K(item_q)

        anchor = _to_frame(item_a, self.depth_scale, K_a, self.gt_meshes, obj_id)
        query  = _to_frame(item_q, self.depth_scale, K_q, self.gt_meshes, obj_id)

        return {
            'anchor':      anchor,
            'query':       query,
            'rel_pose':    rel_pose,
            'obj_id':      obj_id,
            'instance_id': instance_id,
        }
