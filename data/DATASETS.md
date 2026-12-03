# Datasets

The six benchmarks are read through two wrappers in `data/datasets/base_pose.py`:
`PoseAnchorDataset` (one reference frame per reference) and `PosePairDataset` (one
reference-query pair per item). `run.py` uses the second.

```python
from data.datasets import PosePairDataset

ds = PosePairDataset('lm')        # lm ycbv ho3d ycbineoat nocs toyl
item = ds[0]                      # None when the query has no ground-truth pose
# item: anchor (frame dict), query (frame dict), rel_pose, obj_id, instance_id
```

The loaders read `./pose_data/<dataset>/`, or `$POSE_DATA_ROOT/<dataset>/`. Archive 2 of
[`DATA.md`](../DATA.md) is this tree; the listings below are what the loaders and the evaluator
open in it. The archive holds a few more files per folder than are listed; they are not read.

## Frame dict

| Field | Shape | Description |
|---|---|---|
| `rgb` | (H, W, 3) uint8 | image |
| `depth` | (H, W) float32 | depth in metres |
| `mask` | (H, W) bool | object mask |
| `gt_pose` | (4, 4) float32 | ground-truth pose, object to camera (`x_cam = R x_obj + t`, metres) |
| `K` | (3, 3) float32 | camera intrinsics |
| `gt_mesh`, `gt_mesh_path` | | ground-truth model (used by the evaluator only) |
| `obj_id` | int or str | object identifier |
| `instance_id` | str | identifier of the frame |

## Overview

| | LINEMOD | YCB-V | HO3D | YCBInEOAT | REAL275 (`nocs`) | Toyota-Light (`toyl`) |
|---|---|---|---|---|---|---|
| Objects | 15 | 21 | 4 | 5 | 6 categories | 21 |
| Scenes / sequences | 15 | 12 | 13 | 9 | 6 | 21 |
| Reference | first view of the object in the scene | same | one frame per object | one frame per object | one per pair | one per pair |
| References | 15 | 55 | 4 | 5 | 2 000 | 2 000 |
| Queries | every 10th frame | every 10th frame | every 10th frame | every 10th frame | the pair list | the pair list |
| Object id | int | int | YCB name | YCB name | object name | int |

For HO3D and YCBInEOAT the reference frame comes from another recording than the queries; for
REAL275 and Toyota-Light every pair crosses two scenes. `data/datasets/bad_indices.py` lists the
21 queries (YCB-V 18, YCBInEOAT 3) that are skipped because their annotation is unusable.

## LINEMOD and YCB-V (BOP format)

```
pose_data/lm/                     pose_data/ycbv/
  test_bop/<scene>/
    rgb/<view>.png
    depth/<view>.png
    mask_visib/<view>_<k>.png
    scene_camera.json   scene_gt.json   scene_gt_info.json
  models/       obj_<id>.ply, models_info.json     # ground-truth models (mm)
  models_eval/  obj_<id>.ply, models_info.json     # models the evaluator scores with
```

The reference of object `o` in scene `s` is the first view of `s` in which `o` is annotated; its
mesh is looked up under `<mesh_root>/<dataset>/affordancergbd/<s>/<o>/`.

## HO3D

```
pose_data/ho3d/
  evaluation/<sequence>/          # MPM10-14, AP10-14, SB11, SB13, SM1
    rgb/<idx>.jpg   depth/<idx>.png   meta/<idx>.pkl
  masks_XMem/<sequence>/<idx>.png
  models/models/<ycb_name>/textured_simple.obj
  models_info.json
  anchor_results/<ycb_name>/      # the reference frame of the object
    color.png  depth.png  mask.png  K.txt  <ycb_name>_gt_pose.txt
```

## YCBInEOAT

```
pose_data/ycbineoat/
  <sequence>/                     # bleach0, mustard0, sugar_box1, ...
    rgb/<frame>.png   depth/<frame>.png   gt_mask/<frame>.png
    annotated_poses/<frame>   cam_K.txt
  models/models/<ycb_name>/textured_simple.obj
  models_info.json
  anchor_results/<ycb_name>/      # the reference frame of the object
    color.png  depth.png  mask.png  K.txt  <ycb_name>_gt_pose.txt
```

For both datasets the reference frames are the ones released with Any6D. The meshes of the paper
were reconstructed with corrected intrinsics for these frames
(`reconstruction/reference_intrinsics/`).

## REAL275 (`nocs`)

```
pose_data/nocs/
  split/real_test/scene_<k>/
    <img>_color.png  <img>_depth.png  <img>_mask.png  <img>_meta.txt
  gts/real_test/*.pkl
  models/<name>.obj
  obj_models/real_test/
  fixed_split/cross_scene_test/   # instance_list.txt, annots.pkl, tracked.txt
  templates.json  object_splits.json  obj_names.json
```

## Toyota-Light (`toyl`)

```
pose_data/toyl/
  split/test/<scene>/
    rgb/  depth/  mask_visib/  scene_camera.json  scene_gt.json  scene_gt_info.json
  models/      obj_<id>.ply, models_info.json
  models_bop/  obj_<id>.ply, models_info.json      # models the evaluator scores with
  fixed_split/cross_scene_test/   # instance_list.txt, annots.pkl, tracked.txt
  templates.json  object_splits.json  models_name.json
```

The pair lists of REAL275 and Toyota-Light (`fixed_split/cross_scene_test`, 2 000 pairs each) are
the ones of Oryon. Toyota-Light is read with the per-frame intrinsics of `scene_camera.json`;
`TOYL_FIXED_K=1` switches to the single fixed matrix of the Oryon loader (Sec. A.4 of the paper).

## Files

```
data/datasets/
  base.py          BasePairDataset, BaseRefDataset
  base_pose.py     PoseAnchorDataset, PosePairDataset, DATASET_CONFIGS
  bop.py           LINEMOD, YCB-V
  ho3d.py  ycbineoat.py  nocs.py  toyl.py
  bad_indices.py   the skipped queries
```
