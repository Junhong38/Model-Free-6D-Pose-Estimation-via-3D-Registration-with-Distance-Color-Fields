"""Evaluator of the pose estimates: BOP AR (VSD, MSSD, MSPD), ADD / ADD-S and R/T errors.

    from evaluator import EvaluatorOryon
    evaluator = EvaluatorOryon('/path/to/dataset/root', compute_vsd=True)
    evaluator.register_test({
        'pred_pose':     pred_q_tensor.unsqueeze(0),   # (1,4,4)
        'gt_pose':       gt_pose_tensor,                # (1,4,4)
        'pred_pose_rel': pose_aq_tensor.unsqueeze(0),  # (1,4,4)
        'cls_id':        [obj_id],
        'camera':        [K],                           # (3,3)
        'depth':         [depth],                       # (H,W) in metres
        'instance_id':   [instance_id],
    })
    evaluator.test_summary()

The metrics use the BOP toolkit as adapted by Oryon (bop_toolkit_oryon, which handles continuous
symmetries); the symmetry sets are described in data/ANNOTATIONS.md.
"""
import os
import json
import numpy as np
import pandas as pd
from plyfile import PlyData
from torch import Tensor

from bop_toolkit_oryon.pose_error import my_mssd, my_mspd, vsd as vsd_oryon
from bop_toolkit_oryon.misc import format_sym_set, get_symmetry_transformations
from bop_toolkit_oryon.transform import euler_matrix
from helpers import compute_add, compute_adds, compute_RT_distances, get_diameter


# ── YCBV symmetry overrides (from FoundationPose) ────────────────────────────

def apply_ycbv_symmetry_overrides(model_info: dict, obj_id: int) -> dict:
    """Apply FoundationPose-style symmetry overrides for YCB-Video objects.

    These overrides add symmetries not present in models_info.json:
    - Cylinders (1, 4, 6, 18): continuous Z-axis + 180° discrete
    - Bowl (13): continuous Z-axis
    - Rectangular boxes (2, 3, 9, 21): 8 discrete symmetries
    """
    if obj_id in [1, 4, 6, 18]:   # cylinders
        model_info = dict(model_info)
        model_info['symmetries_continuous'] = [{'axis': [0, 0, 1], 'offset': [0, 0, 0]}]
        R = euler_matrix(0, np.pi, 0)
        model_info['symmetries_discrete'] = [R.reshape(-1).tolist()]
    elif obj_id in [13]:           # bowl
        model_info = dict(model_info)
        model_info['symmetries_continuous'] = [{'axis': [0, 0, 1], 'offset': [0, 0, 0]}]
    elif obj_id in [2, 3, 9, 21]:  # rectangular boxes
        model_info = dict(model_info)
        tfs = []
        for rz in [0, np.pi]:
            for rx in [0, np.pi]:
                for ry in [0, np.pi]:
                    tfs.append(euler_matrix(rx, ry, rz).reshape(-1).tolist())
        model_info['symmetries_discrete'] = tfs
    return model_info


# HO3D and YCBInEOAT evaluate YCB-V objects.
SYM_ALIAS = {'ho3d': 'ycbv', 'ycbineoat': 'ycbv'}


# ── Revised symmetry annotation (SYM_MODE=hausdorff, the default; data/ANNOTATIONS.md) ──────
# A candidate rotation S is accepted iff the HAUSDORFF distance between the model vertices and
# their image under S is below eps = max(15 mm, 0.1 d): step 1 of BOP Challenge 2020, sec. 2.3.
# BOP's step 2 -- keeping only the transformations "that cannot be resolved by the model texture
# (decided subjectively by the organizers of the challenge)" -- has no numeric form and is not
# reproduced. Entries carry the GENERATORS of the whole rotation group about one common point,
# so a brick is D2 (order 4) and a square-section prism D4 (order 8), not one cyclic subgroup.
#
# Regenerate with:
#   python evaluation/detect_symmetry.py --datasets ycbv lm toyl nocs --criterion bop --emit
HAUS_TOL = 'max(15 mm, 0.1 d) on the Hausdorff distance'

# (dataset, obj) -> (axis, offset).  BOTH IN MODEL MILLIMETRES, the frame models_info.json uses
# and the frame misc.get_symmetry_transformations() reads `offset` in.  The fit works in a
# centroid-centred, diameter-normalised frame, so every point here has been converted and then
# re-scored from the model mesh to prove the conversion (detect_symmetry.py --emit refuses to
# print a table that fails that check).
HAUS_CONTINUOUS = {
    ('ycbv', '1'): ([0.0001, -0.0, 1.0], [0.0216, -0.0176, -0.4151]),   # h 4.5 mm < eps 17.2
    ('ycbv', '4'): ([0.0008, -0.0005, 1.0], [-0.1203, 0.111, 6.7159]),   # h 5.8 mm < eps 15.0
    ('ycbv', '6'): ([0.0001, 0.0001, 1.0], [-0.0312, -0.0196, 1.49]),   # h 5.4 mm < eps 15.0
    ('ycbv', '13'): ([-0.0011, 0.002, 1.0], [0.0286, 0.2311, 2.5719]),   # h 3.4 mm < eps 16.2
    ('ycbv', '16'): ([-0.0109, 0.0006, 0.9999], [-0.7486, -0.2401, 8.602]),   # h 16.8 mm < eps 23.7
    ('ycbv', '18'): ([-0.0204, 0.9998, -0.0002], [-0.026, -3.1561, -0.1702]),   # h 3.8 mm < eps 15.0
    ('lm', '3'): ([0.0027, -0.005, 1.0], [-0.6174, -0.0562, 3.358]),   # h 4.3 mm < eps 16.7
    ('toyl', '7'): ([0.0036, 0.0189, 0.9998], [-0.0683, -0.0518, -2.4648]),   # h 4.2 mm < eps 15.4
    ('toyl', '8'): ([0.0001, 0.0006, 1.0], [0.0109, -0.0872, -13.6262]),   # h 5.2 mm < eps 24.3
    ('toyl', '10'): ([0.007, 0.0286, 0.9996], [-0.2325, -0.8665, 2.2061]),   # h 2.8 mm < eps 18.4
    ('toyl', '11'): ([0.0043, -0.0013, 1.0], [0.1058, 0.2794, 0.1288]),   # h 3.1 mm < eps 17.1
    ('toyl', '12'): ([0.0004, -0.0, 1.0], [-0.2434, 0.2486, 0.8563]),   # h 2.4 mm < eps 18.5
    ('toyl', '13'): ([-0.0049, -0.0011, 1.0], [0.3577, 0.5827, 0.7626]),   # h 2.7 mm < eps 18.7
    ('toyl', '17'): ([0.0126, 0.0002, 0.9999], [0.0468, 0.0199, -0.0647]),   # h 5.0 mm < eps 15.0
    ('toyl', '18'): ([0.0065, 0.0065, 1.0], [-0.1416, 0.0061, -0.0655]),   # h 2.6 mm < eps 15.0
    ('nocs', 'bottle_red_stanford_norm'): ([-0.0094, 1.0, -0.0032], [-0.4399, -0.3561, -0.5245]),   # h 15.4 mm < eps 16.6
    ('nocs', 'bottle_shampoo_norm'): ([0.0057, 1.0, -0.0026], [0.5277, -5.36, 0.1661]),   # h 4.9 mm < eps 18.4
    ('nocs', 'bottle_shengjun_norm'): ([-0.0001, 1.0, -0.0051], [-0.0683, 9.3117, 0.4348]),   # h 13.4 mm < eps 16.4
    ('nocs', 'bowl_blue_white_chinese_norm'): ([0.0021, 0.9999, 0.0135], [0.5416, 0.9077, -0.895]),   # h 11.8 mm < eps 15.7
    ('nocs', 'bowl_shengjun_norm'): ([-0.0037, 0.9999, -0.0104], [-0.5796, 5.0607, 1.1283]),   # h 11.6 mm < eps 17.2
    ('nocs', 'bowl_white_small_norm'): ([0.0241, 0.9997, -0.0071], [-0.809, 0.6072, -0.1594]),   # h 4.4 mm < eps 15.0
    ('nocs', 'can_arizona_tea_norm'): ([0.0002, 1.0, -0.0031], [-0.1775, 2.7202, 0.1638]),   # h 8.6 mm < eps 16.1
    ('nocs', 'can_green_norm'): ([0.0057, 1.0, -0.0002], [-0.4483, 8.3125, 0.2656]),   # h 15.5 mm < eps 19.3
    ('nocs', 'can_lotte_milk_norm'): ([0.0094, 0.9999, 0.0128], [0.0716, 6.4172, 0.2839]),   # h 11.6 mm < eps 15.0
}

# (dataset, obj) -> (point, [(n, axis), ...]) -- the GENERATORS of the object's rotation group
# about a single common point, in model millimetres.  evaluator._group_transforms() closes them
# into the group (a brick is D2, order 4; a square-section prism D4, order 8).
HAUS_DISCRETE = {
    ('ycbv', '2'): ([-1.9575, 0.0786, -0.4234], [(2, [0.9999, -0.0029, 0.0098]), (2, [0.0098, 0.0061, -0.9999]), (2, [0.0028, 1.0, 0.0061])]),   # D2 (Klein), order 4, h 7.2 mm < eps 27.0
    ('ycbv', '3'): ([-0.2499, -0.3299, -0.2402], [(2, [-0.0384, 0.0151, 0.9991]), (2, [0.0394, 0.9991, -0.0136]), (2, [-0.9985, 0.0388, -0.0389])]),   # D2 (Klein), order 4, h 5.2 mm < eps 19.8
    ('ycbv', '5'): ([0.5275, 0.3015, -17.6013], [(2, [-0.0059, 0.003, 1.0])]),   # C2, order 2, h 3.6 mm < eps 19.6
    ('ycbv', '7'): ([0.4285, -0.5314, -0.4136], [(4, [-0.0223, -0.004, 0.9997]), (2, [0.8853, 0.4644, 0.0216]), (2, [-0.4644, 0.8856, -0.0068])]),   # D4, order 8, h 14.1 mm < eps 15.0
    ('ycbv', '8'): ([0.1526, 0.2703, -0.6869], [(4, [0.0011, -0.0055, 1.0]), (2, [-0.2286, 0.9735, 0.0056]), (2, [0.9735, 0.2286, 0.0002])]),   # D4, order 8, h 9.9 mm < eps 15.0
    ('ycbv', '9'): ([0.0386, 0.3598, -1.0311], [(2, [-0.0009, 0.0015, 1.0]), (2, [0.9988, 0.0499, 0.0008]), (2, [-0.0499, 0.9988, -0.0015])]),   # D2 (Klein), order 4, h 6.2 mm < eps 15.0
    ('ycbv', '12'): ([4.7145, -0.0935, -13.9924], [(2, [0.0876, 0.0142, 0.9961])]),   # C2, order 2, h 16.2 mm < eps 26.0
    ('ycbv', '17'): ([11.3462, -17.3578, 0.0838], [(2, [0.2419, 0.9703, 0.004])]),   # C2, order 2, h 12.5 mm < eps 20.4
    ('ycbv', '19'): ([10.3071, -4.0423, -1.1682], [(2, [-0.1465, 0.9875, 0.0574])]),   # C2, order 2, h 6.6 mm < eps 17.5
    ('ycbv', '20'): ([-4.1067, -10.3903, 0.0854], [(2, [0.9929, 0.1188, -0.0023])]),   # C2, order 2, h 6.9 mm < eps 21.7
    ('ycbv', '21'): ([0.1078, 0.437, -0.31], [(4, [0.0051, 0.9999, 0.0092]), (2, [1.0, -0.005, -0.0011]), (2, [-0.001, 0.0092, -1.0])]),   # D4, order 8, h 13.4 mm < eps 15.0
    ('lm', '10'): ([0.2449, 0.4842, 0.7422], [(2, [-0.0066, 0.0027, 1.0])]),   # C2, order 2, h 11.3 mm < eps 16.5
    ('lm', '11'): ([-0.086, 0.0514, -18.2799], [(2, [-0.0, -0.0, 1.0])]),   # C2, order 2, h 9.2 mm < eps 17.6
    ('lm', '12'): ([-3.2055, 2.0809, -9.9892], [(2, [0.9774, -0.005, 0.2116])]),   # C2, order 2, h 13.3 mm < eps 15.0
    ('toyl', '1'): ([-0.1834, -0.867, 2.8639], [(2, [0.0066, 0.9997, -0.0233]), (2, [1.0, -0.0064, 0.006]), (2, [0.0059, -0.0233, -0.9997])]),   # D2 (Klein), order 4, h 11.6 mm < eps 15.2
    ('toyl', '2'): ([-6.1745, 0.0561, -0.2538], [(2, [0.0005, 1.0, -0.0012]), (2, [1.0, -0.0005, -0.0003]), (2, [0.0003, 0.0012, 1.0])]),   # D2 (Klein), order 4, h 12.0 mm < eps 21.9
    ('toyl', '9'): ([0.5445, 11.6583, -6.5587], [(2, [0.0373, 0.9993, -0.0102])]),   # C2, order 2, h 26.5 mm < eps 30.4
    ('toyl', '14'): ([0.023, 0.0118, -0.0127], [(2, [-0.0016, 0.0019, 1.0]), (2, [1.0, -0.0009, 0.0016]), (2, [0.0009, 1.0, -0.0019])]),   # D2 (Klein), order 4, h 4.4 mm < eps 27.5
    ('toyl', '15'): ([0.0722, -0.3646, -10.5962], [(6, [0.0008, -0.013, 0.9999]), (2, [0.0704, 0.9974, 0.0129]), (2, [-0.9975, 0.0704, 0.0017])]),   # D6, order 12, h 25.9 mm < eps 26.3
    ('toyl', '16'): ([0.511, -0.838, -0.6533], [(2, [-0.0082, 0.0052, 1.0]), (2, [0.0167, 0.9998, -0.0051]), (2, [0.9998, -0.0166, 0.0083])]),   # D2 (Klein), order 4, h 11.0 mm < eps 21.3
    ('toyl', '19'): ([1.3526, 0.7647, -51.9069], [(2, [-0.027, -0.0004, 0.9996])]),   # C2, order 2, h 9.6 mm < eps 33.8
    ('nocs', 'laptop_air_xin_norm'): ([-34.4019, -29.0725, 11.1606], [(2, [0.4927, 0.87, 0.0158])]),   # C2, order 2, h 39.7 mm < eps 40.0
    ('nocs', 'laptop_alienware_norm'): ([-35.4099, -36.5294, 3.2472], [(2, [0.4375, 0.8992, 0.0029])]),   # C2, order 2, h 26.2 mm < eps 45.7
}

# NOCS declarations the measurement does not support; dropped under the replace rule.
HAUS_REMOVED = {
    ('nocs', 'camera_canon_len_norm'),   # h 27.0 mm > eps 18.2
    ('nocs', 'camera_canon_wo_len_norm'),   # h 23.9 mm > eps 15.8
}

HAUS_REPLACE = {'nocs'}


def _group_transforms(point, generators, max_order=48, tol=1e-6):
    """Enumerate the group the generators close into, as flat 4x4 row-major lists.

    D2 comes out of three perpendicular half-turns, D4 out of a 4-fold plus a perpendicular
    half-turn, and the closure keeps working if a higher group ever turns up.  The identity is
    dropped: models_info.json lists only the non-identity elements.
    """
    p = np.asarray(point, np.float64)

    # The axes are stored rounded, so they are only NEARLY orthonormal, and a product of two
    # half-turns about axes 0.5 deg from perpendicular is 0.5 deg from the third half-turn --
    # not equal to it, so the closure never terminates and runs away to `max_order`. Snapping
    # the set to the nearest exact orthonormal frame first is what makes the group finite.
    axes = [np.asarray(a, np.float64) / np.linalg.norm(a) for _, a in generators]
    if len(axes) >= 2:
        M = np.stack(axes[:3] if len(axes) >= 3 else axes + [np.cross(axes[0], axes[1])])
        U, _, Vt = np.linalg.svd(M)
        axes[:len(M)] = list(U @ Vt)[:len(axes)]

    gens = []
    for (n, _), a in zip(generators, axes):
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        for k in range(1, n):
            ang = 2 * np.pi * k / n
            gens.append(np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K)

    elems = [np.eye(3)]
    frontier = list(gens)
    while frontier and len(elems) < max_order:
        R = frontier.pop()
        if any(np.abs(R - E).max() < tol for E in elems):
            continue
        elems.append(R)
        frontier.extend(R @ g for g in gens)

    out = []
    for R in elems[1:]:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p - R @ p          # rotation about an axis through `point`, not the origin
        out.append([float(x) for x in T.reshape(-1)])
    return out


def apply_hausdorff_symmetry_overrides(model_info: dict, dataset: str, obj_id) -> dict:
    """Apply the HAUS_* tables to one models_info entry and return a new one.

    Applied when SYM_MODE=hausdorff. The symmetries are ADDED to the shipped ones for YCB-V,
    LINEMOD and TOYL, and REPLACE them for NOCS, whose shipped annotation is generated from a
    substring match on the file name rather than from geometry (ANNOTATIONS.md section 4).
    """
    ds = SYM_ALIAS.get(dataset, dataset)
    key = (ds, str(obj_id))
    out = dict(model_info)
    if ds in HAUS_REPLACE:
        out.pop('symmetries_continuous', None)
        out.pop('symmetries_discrete', None)
        if key in HAUS_REMOVED:
            return out
    c = HAUS_CONTINUOUS.get(key)
    if c and not out.get('symmetries_continuous'):
        out['symmetries_continuous'] = [{'axis': list(c[0]), 'offset': list(c[1])}]
    d = HAUS_DISCRETE.get(key)
    if d:
        have = list(out.get('symmetries_discrete') or [])
        for t in _group_transforms(*d):
            if t not in have:
                have.append(t)
        out['symmetries_discrete'] = have
    return out


# ── Which objects ADD(S) scores with ADI ────────────────────────────────────

# BOP keeps the two symmetry annotations apart on purpose and they answer different questions:
#
#   models_info.json     symmetries_discrete / symmetries_continuous -- the model's exact
#                        geometric self-transformations. MSSD and MSPD minimise over this set.
#   dataset_params.py    symmetric_obj_ids -- "ID's of objects with ambiguous views evaluated
#                        using the ADI pose error function (the others are evaluated using ADD)".
#                        This is the list ADD(S) is defined on.
#
# The two are not interchangeable. A mug with a handle is view-ambiguous whenever the handle is
# hidden, so BOP evaluates it with ADI, but it admits no exact transform and therefore carries
# none in models_info -- ADD-S's nearest-neighbour matching is what absorbs the ambiguity. Using
# the models_info set for ADD(S) scores those objects with plain ADD instead: for tyol BOP lists
# 16 objects where models_info carries 8 (3, 4, 5, 6, 8, 17, 18, 21 missing), for lm 4 against 3
# (cup 7), for ycbv 8 against 7 (mug 14).
#
# The list is read from the toolkit rather than copied here. get_model_params only assembles
# paths and the two id lists -- it opens no files -- so datasets_path is irrelevant.
_BOP_NAME = {'toyl': 'tyol', 'lm': 'lm', 'ycbv': 'ycbv'}   # ours -> BOP's name for it
# Default: branch on whether the object carries an annotated rotation axis (ADI_FROM_BOP=0),
# not on symmetric_obj_ids. Set ADI_FROM_BOP=1 for the BOP list described above.
ADI_FROM_BOP = os.environ.get('ADI_FROM_BOP', '0') != '0'


def bop_adi_obj_ids(dataset_name: str):
    """symmetric_obj_ids for a BOP dataset; None for datasets BOP does not define."""
    try:
        from bop_toolkit_oryon import dataset_params
        v = dataset_params.get_model_params('', dataset_name)['symmetric_obj_ids']
        return set(v) if v else None
    except Exception:
        return None


# 'hausdorff' (default): the revised annotation of the paper, the HAUS_* tables above
# (data/ANNOTATIONS.md). 'bop': the original, shipped annotation.
SYM_MODE = os.environ.get('SYM_MODE', 'hausdorff')
assert SYM_MODE in ('bop', 'hausdorff'), f'unknown SYM_MODE={SYM_MODE!r}'


def _sym_dataset(root):
    """Dataset name from the last component of its root (<pose_data>/<dataset>)."""
    k = os.path.basename((root or '').rstrip('/')).lower()
    return k if k in ('ycbineoat', 'ycbv', 'ho3d', 'toyl', 'nocs', 'lm') else None


# ── Object model loaders ──────────────────────────────────────────────────────

def _load_ply_model(obj_data_dir, obj_id):
    """Load a PLY point cloud for rendering (pts in mm)."""
    pcd = PlyData.read(os.path.join(obj_data_dir, f'obj_{obj_id:06d}.ply'))
    xs = pcd['vertex']['x']
    ys = pcd['vertex']['y']
    zs = pcd['vertex']['z']
    xyz = np.stack((xs, ys, zs), axis=1)
    faces = np.stack([v for v in np.asarray(pcd['face']['vertex_indices'])], axis=0)
    result = {'pts': xyz, 'faces': faces}
    if 'nx' in pcd['vertex']:
        result['normals'] = np.stack(
            (pcd['vertex']['nx'], pcd['vertex']['ny'], pcd['vertex']['nz']), axis=1)
    return result


def _load_nocs_model(root, obj_id):
    """Load a NOCS obj model for rendering (pts in mm)."""
    base = os.path.join(root, 'obj_models', 'real_test', obj_id)
    pts, normals, faces = [], [], []
    with open(base + '_vertices.txt') as f:
        for line in f:
            pts.append([float(x) for x in line.split()])
    with open(base + '_normals.txt') as f:
        for line in f:
            normals.append([float(x) for x in line.split()])
    with open(base + '.obj') as f:
        for line in f:
            if line.startswith('f '):
                tokens = line.split()[1:]
                faces.append([int(t.split('/')[0]) for t in tokens])
    return {
        'pts':     np.asarray(pts) * 1000,
        'normals': np.asarray(normals),
        'faces':   np.asarray(faces),
    }


def _process_tensor(t: Tensor) -> np.ndarray:
    return t.clone().detach().cpu().numpy()


# ── EvaluatorOryon ────────────────────────────────────────────────────────────

class EvaluatorOryon:
    """Evaluator for TOYL / NOCS / LM / YCBV datasets.

    Computes: ADD(S)-0.1d, MSSD, MSPD, VSD, AR, R error, T error, pose recall.
    """

    def __init__(self, data_path: str = None, compute_vsd: bool = True, dataset: str = None):
        self.data_path   = data_path
        # the dataset decides the model folder and the symmetry tables; given by the caller,
        # else read from the last component of data_path -- never from the rest of the path
        self.dataset     = dataset or _sym_dataset(data_path)
        self.compute_vsd = compute_vsd

        self.mssd_rec = np.arange(0.05, 0.51, 0.05)
        self.mspd_rec = np.arange(5, 51, 5)
        self.pose_recall_th = [(5, 10), (10, 20), (15, 30)]  # (deg, cm)

        if self.compute_vsd:
            from bop_toolkit_oryon.renderer_vispy import RendererVispy
            self.renderer  = RendererVispy(640, 480, mode='depth')
            self.vsd_taus  = list(np.arange(0.05, 0.51, 0.05))
            self.vsd_rec   = np.arange(0.05, 0.51, 0.05)
            self.vsd_delta = 15.0

        self.obj_models = {}
        self.obj_diams  = {}
        self.obj_symms  = {}
        # objects ADD(S) scores with ADI; None -> fall back to "carries a models_info symmetry"
        self.adi_obj_ids = None

        if data_path is not None:
            # load object models, diameters, symmetries from disk
            if self.dataset == 'nocs':
                obj_models, obj_diams, obj_symms = self._get_obj_data_nocs(data_path)
            elif self.dataset == 'toyl':
                obj_models, obj_diams, obj_symms = self._get_obj_data(data_path, 'models_bop')
            else:
                obj_models, obj_diams, obj_symms = self._get_obj_data(data_path, 'models_eval')

            self.obj_models = obj_models
            self.obj_diams  = obj_diams
            self.obj_symms  = {k: format_sym_set(v) for k, v in obj_symms.items()}

            if ADI_FROM_BOP:
                if self.dataset in _BOP_NAME:
                    self.adi_obj_ids = bop_adi_obj_ids(_BOP_NAME[self.dataset])

            if self.compute_vsd:
                for obj_id, obj in self.obj_models.items():
                    self.renderer.my_add_object(obj, obj_id)

        self._init_metrics()

    def add_object_info(self, obj_models: dict, obj_diams: dict, obj_symms: dict):
        """Inject externally loaded object data (e.g. for YCB-based datasets)."""
        self.obj_models.update(obj_models)
        self.obj_diams.update(obj_diams)
        self.obj_symms.update({k: format_sym_set(v) for k, v in obj_symms.items()})
        if self.compute_vsd:
            for obj_id, obj in obj_models.items():
                self.renderer.my_add_object(obj, obj_id)

    # ── Object data loading ───────────────────────────────────────────────────

    def _get_obj_data(self, root: str, model_name: str):
        obj_data_dir = os.path.join(root, model_name)
        with open(os.path.join(obj_data_dir, 'models_info.json')) as f:
            models_info = json.load(f)

        is_ycbv = self.dataset == 'ycbv'
        obj_models, obj_diams, obj_symms = {}, {}, {}

        for obj_file in [f for f in os.listdir(obj_data_dir) if f.endswith('.ply')]:
            obj_id     = int(os.path.splitext(obj_file[4:])[0])
            model_info = models_info[str(obj_id)]
            if is_ycbv:
                model_info = apply_ycbv_symmetry_overrides(model_info, obj_id)
            if SYM_MODE == 'hausdorff':
                model_info = apply_hausdorff_symmetry_overrides(model_info, self.dataset, obj_id)
            obj_models[obj_id] = _load_ply_model(obj_data_dir, obj_id)
            obj_diams[obj_id]  = model_info['diameter']
            obj_symms[obj_id]  = get_symmetry_transformations(model_info, max_sym_disc_step=0.05)

        return obj_models, obj_diams, obj_symms

    def _get_obj_data_nocs(self, root: str):
        obj_data_dir = os.path.join(root, 'obj_models', 'real_test')
        with open(os.path.join(obj_data_dir, 'models_info.json')) as f:
            models_info = json.load(f)

        obj_models, obj_diams, obj_symms = {}, {}, {}
        for obj_name, model_info in models_info.items():
            if SYM_MODE == 'hausdorff':
                model_info = apply_hausdorff_symmetry_overrides(model_info, 'nocs', obj_name)
            obj_models[obj_name] = _load_nocs_model(root, obj_name)
            obj_diams[obj_name]  = model_info['diameter']
            obj_symms[obj_name]  = get_symmetry_transformations(model_info, max_sym_disc_step=0.05)

        return obj_models, obj_diams, obj_symms

    # ── Metrics storage ───────────────────────────────────────────────────────

    def _init_metrics(self):
        self.metrics = {
            'ADD-0.1d': [], 'ADD-S-0.1d': [], 'ADD(S)-0.1d': [],
            'ADD': [], 'ADD-S': [],          # RAW distances (m) -> ADD / ADD-S AUC (0..0.1 m)
            'MSSD': [], 'MSPD': [],
            'R error': [], 'T error': [],
            'cls_id': [], 'instance_id': [],
            **{f'Recall ({r}deg, {t}cm)': [] for r, t in self.pose_recall_th},
        }
        if self.compute_vsd:
            self.metrics['VSD'] = []
            self.metrics['AR']  = []

        # Per-sample detailed data (poses)
        self.detailed = {
            'gt_pose_rel': [],       # (4,4) GT relative pose (anchor→query)
            'pred_pose_rel': [],     # (4,4) predicted relative pose
            'pred_pose_anchor': [],  # (4,4) predicted anchor pose
            'pred_pose_query': [],   # (4,4) predicted query pose (absolute)
        }

    # ── Registration ──────────────────────────────────────────────────────────

    def register_test(self, results: dict):
        """Register one query result.

        Expected keys in results:
            pred_pose     – (1,4,4) tensor  (predicted absolute query pose)
            gt_pose       – (1,4,4) tensor  (GT absolute query pose)
            pred_pose_rel – (1,4,4) tensor  (relative A→Q pose, used for zero-pose check)
            cls_id        – list[obj_id]
            camera        – list[(3,3) K]
            depth         – list[(H,W) depth in metres]
            instance_id   – list[int]
        """
        pred_poses     = _process_tensor(results['pred_pose'])
        gt_poses       = _process_tensor(results['gt_pose'])
        pred_poses_rel = _process_tensor(results['pred_pose_rel'])

        # zero-pose guard
        for idx, rel in enumerate(pred_poses_rel):
            if np.count_nonzero(rel) <= 1 or (rel == np.eye(4)).all():
                pred_poses[idx] = np.eye(4)

        # R / T error & pose recall
        err_R, err_T = compute_RT_distances(pred_poses, gt_poses)
        self.metrics['R error'].extend(err_R.tolist())
        self.metrics['T error'].extend(err_T.tolist())
        for r_th, t_th in self.pose_recall_th:
            succ = np.logical_and(err_R <= r_th, err_T <= t_th).astype(float)
            self.metrics[f'Recall ({r_th}deg, {t_th}cm)'].extend(succ.tolist())

        # per-pose BOP metrics
        for cls_id, pred_pose, gt_pose, camera, depth in zip(
                results['cls_id'], pred_poses, gt_poses,
                results['camera'], results['depth']):

            is_nocs = self.data_path is not None and self.dataset == 'nocs'
            key = str(cls_id) if is_nocs else int(cls_id)
            obj_model, obj_diam, obj_sym = (
                self.obj_models[key], self.obj_diams[key], self.obj_symms[key])

            # ADD / ADD-S / ADD(S)
            pts_m = obj_model['pts'] / 1000.0
            add_val  = compute_add(pts_m, pred_pose, gt_pose)
            adds_val = compute_adds(pts_m, pred_pose, gt_pose)
            add_diam = obj_diam / 1000.0
            self.metrics['ADD'].append(float(add_val)); self.metrics['ADD-S'].append(float(adds_val))
            self.metrics['ADD-0.1d'].append(float(add_val <= add_diam * 0.1))
            self.metrics['ADD-S-0.1d'].append(float(adds_val <= add_diam * 0.1))
            # ADD(S): ADI for the objects that carry a symmetry, ADD otherwise (the default);
            # with ADI_FROM_BOP=1, ADI for the objects BOP lists as view-ambiguous
            use_adi = (cls_id in self.adi_obj_ids if self.adi_obj_ids is not None
                       else obj_sym.shape[0] > 1)
            if use_adi:
                self.metrics['ADD(S)-0.1d'].append(float(adds_val <= add_diam * 0.1))
            else:
                self.metrics['ADD(S)-0.1d'].append(float(add_val <= add_diam * 0.1))

            # MSSD / MSPD (bop_toolkit_oryon: inputs in mm, R/t separate)
            pred16, gt16 = pred_pose.astype(np.float16), gt_pose.astype(np.float16)
            pred_r = pred16[:3, :3]; pred_t = np.expand_dims(pred16[:3, 3], 1) * 1e3
            gt_r   = gt16[:3, :3];   gt_t   = np.expand_dims(gt16[:3, 3], 1) * 1e3

            mssd_err = my_mssd(pred_r, pred_t, gt_r, gt_t, obj_model['pts'], obj_sym)
            mspd_err = my_mspd(pred_r, pred_t, gt_r, gt_t,
                               camera.reshape(3, 3), obj_model['pts'], obj_sym)

            self.metrics['MSSD'].append((mssd_err < self.mssd_rec * obj_diam).mean())
            self.metrics['MSPD'].append((mspd_err < self.mspd_rec).mean())

            if self.compute_vsd:
                vsd_errs = vsd_oryon(pred_r, pred_t, gt_r, gt_t, depth * 1e3,
                               camera.reshape(3, 3), self.vsd_delta, self.vsd_taus,
                               True, obj_diam, self.renderer, key)
                vsd_errs = np.asarray(vsd_errs)
                mean_vsd = np.stack([vsd_errs < r for r in self.vsd_rec], axis=1).mean()
                self.metrics['VSD'].append(mean_vsd)
                self.metrics['AR'].append(
                    (self.metrics['MSSD'][-1] + self.metrics['MSPD'][-1] + mean_vsd) / 3.)

        self.metrics['cls_id'].extend(results['cls_id'])
        self.metrics['instance_id'].extend(results['instance_id'])

        # Store per-sample poses
        for i in range(len(results['cls_id'])):
            self.detailed['pred_pose_query'].append(pred_poses[i])
            self.detailed['pred_pose_rel'].append(pred_poses_rel[i])
            # gt_pose_rel and pred_pose_anchor are optional
            gt_rel = results.get('gt_pose_rel')
            if gt_rel is not None:
                self.detailed['gt_pose_rel'].append(
                    _process_tensor(gt_rel)[i] if isinstance(gt_rel, Tensor)
                    else np.asarray(gt_rel[i], dtype=np.float32))
            else:
                self.detailed['gt_pose_rel'].append(np.eye(4, dtype=np.float32))
            pred_a = results.get('pred_pose_anchor')
            if pred_a is not None:
                self.detailed['pred_pose_anchor'].append(
                    np.asarray(pred_a[i], dtype=np.float32))
            else:
                self.detailed['pred_pose_anchor'].append(np.eye(4, dtype=np.float32))

    # ── Summary ───────────────────────────────────────────────────────────────

    def _get_means(self, cls_id=None):
        idxs = (np.asarray(self.metrics['cls_id']) == cls_id
                if cls_id is not None else slice(None))
        means = {}
        for k, v in self.metrics.items():
            if k in ('cls_id', 'instance_id') or not v:
                continue
            means[k] = np.asarray(v)[idxs].mean()
        return means

    def test_summary(self, save_path: str = None):
        """Print the per-object means and their overall mean, in percent."""
        cols = [('AR', 'AR'), ('VSD', 'VSD'), ('MSSD', 'MSSD'), ('MSPD', 'MSPD'),
                ('ADD(S)', 'ADD(S)-0.1d'), ('ADD-S', 'ADD-S-0.1d'), ('ADD', 'ADD-0.1d')]
        cols += [(f'R{r}/T{t}', f'Recall ({r}deg, {t}cm)') for r, t in self.pose_recall_th]
        ids = np.unique(self.metrics['cls_id']).tolist()
        w = max([len('object')] + [len(str(i)) for i in ids]) + 2

        def row(name, m, n):
            vals = ''.join(f"{m[k] * 100:>8.1f}" if k in m else f"{'-':>8}" for _, k in cols)
            return f'{str(name):<{w}}{vals}{n:>7}'

        header = f"{'object':<{w}}" + ''.join(f'{h:>8}' for h, _ in cols) + f"{'n':>7}"
        print(header)
        print('-' * len(header))
        all_ids = np.asarray(self.metrics['cls_id'])
        for cls_id in ids:
            print(row(cls_id, self._get_means(cls_id), int((all_ids == cls_id).sum())))
        print('-' * len(header))
        print(row('mean', self._get_means(), len(all_ids)))

    def save_detailed(self, save_path: str):
        """Save per-sample results to summary.csv, summary.md, and poses.npz."""
        os.makedirs(save_path, exist_ok=True)
        n = len(self.metrics['cls_id'])

        # ── Per-sample CSV ───────────────────────────────────────────────
        metric_keys = ['R error', 'T error', 'ADD', 'ADD-S', 'ADD-0.1d', 'ADD-S-0.1d',
                        'ADD(S)-0.1d', 'MSSD', 'MSPD']
        if self.compute_vsd:
            metric_keys.extend(['VSD', 'AR'])
        for r_th, t_th in self.pose_recall_th:
            metric_keys.append(f'Recall ({r_th}deg, {t_th}cm)')

        rows = []
        for i in range(n):
            row = {
                'idx': i,
                'obj_id': self.metrics['cls_id'][i],
                'instance_id': self.metrics['instance_id'][i],
            }
            for k in metric_keys:
                row[k] = self.metrics[k][i] if i < len(self.metrics.get(k, [])) else ''
            rows.append(row)

        df = pd.DataFrame(rows)
        csv_path = os.path.join(save_path, 'summary.csv')
        df.to_csv(csv_path, index=False)

        # ── Summary markdown ─────────────────────────────────────────────
        md_lines = ['# Evaluation Results\n']

        # Per-object table
        cols = ['obj_id', 'AR', 'VSD', 'MSSD', 'MSPD', 'ADD(S)', 'ADD-S', 'ADD',
                'R err(deg)', 'T err(cm)', 'N']
        md_lines.append('## Per-object')
        md_lines.append('| ' + ' | '.join(cols) + ' |')
        md_lines.append('| ' + ' | '.join(['---'] * len(cols)) + ' |')

        for cls_id in np.unique(self.metrics['cls_id']).tolist():
            m = self._get_means(cls_id)
            cnt = (np.asarray(self.metrics['cls_id']) == cls_id).sum()
            md_lines.append(
                f"| {cls_id} | {m.get('AR',0)*100:.1f} | {m.get('VSD',0)*100:.1f} "
                f"| {m['MSSD']*100:.1f} | {m['MSPD']*100:.1f} "
                f"| {m['ADD(S)-0.1d']*100:.1f} | {m['ADD-S-0.1d']*100:.1f} "
                f"| {m['ADD-0.1d']*100:.1f} "
                f"| {m['R error']:.1f} | {m['T error']:.1f} | {cnt} |")

        m = self._get_means()
        md_lines.append(
            f"| **MEAN** | **{m.get('AR',0)*100:.1f}** | **{m.get('VSD',0)*100:.1f}** "
            f"| **{m['MSSD']*100:.1f}** | **{m['MSPD']*100:.1f}** "
            f"| **{m['ADD(S)-0.1d']*100:.1f}** | **{m['ADD-S-0.1d']*100:.1f}** "
            f"| **{m['ADD-0.1d']*100:.1f}** "
            f"| **{m['R error']:.1f}** | **{m['T error']:.1f}** | **{n}** |")
        md_lines.append('')

        md_path = os.path.join(save_path, 'summary.md')
        with open(md_path, 'w') as f:
            f.write('\n'.join(md_lines) + '\n')

        # ── Poses NPZ ────────────────────────────────────────────────────
        npz_path = os.path.join(save_path, 'poses.npz')
        npz_data = {
            'obj_id':            np.array(self.metrics['cls_id']),
            'instance_id':       np.array(self.metrics['instance_id']),
            'gt_pose_rel':       np.stack(self.detailed['gt_pose_rel']),
            'pred_pose_rel':     np.stack(self.detailed['pred_pose_rel']),
            'pred_pose_anchor':  np.stack(self.detailed['pred_pose_anchor']),
            'pred_pose_query':   np.stack(self.detailed['pred_pose_query']),
            'R_error':           np.array(self.metrics['R error']),
            'T_error':           np.array(self.metrics['T error']),
        }
        np.savez(npz_path, **npz_data)

        print(f"Saved: {csv_path}, {md_path}, {npz_path} ({n} samples)")
