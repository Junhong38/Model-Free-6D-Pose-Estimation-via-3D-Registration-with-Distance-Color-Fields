import os
import json
from os.path import join
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
from PIL import Image
from bop_toolkit_lib.misc import get_symmetry_transformations

from .base import (
    BasePairDataset,
    read_json,
)

def get_part_data(root: str) -> dict:
    """
    Loads per-image list of gt_RTs from pickles.
    (same as the original loader)
    """
    import pickle
    poses = {}
    for img_file in os.listdir(join(root, "gts", "real_test")):
        with open(join(root, "gts", "real_test", img_file), "rb") as f:
            data = pickle.load(f)["gt_RTs"]
        scene_id, img_id = os.path.splitext(img_file)[0].split("_")[-2:]
        poses[f"{int(scene_id)}_{int(img_id)}"] = data
    return poses

def get_obj_names(root: str) -> dict:
    return read_json(join(root, "obj_names.json"))

def get_obj_rendering(root: str, obj_id: str) -> dict:
    """
    same as the original loader
    """
    pts, normals, faces = [], [], []
    basepath = join(root, "obj_models", "real_test", obj_id)

    with open(basepath + "_vertices.txt") as f:
        for line in f.readlines():
            x, y, z = line.split(" ")[:3]
            pts.append([float(x), float(y), float(z)])

    with open(basepath + "_normals.txt") as f:
        for line in f.readlines():
            x, y, z = line.split(" ")[:3]
            normals.append([float(x), float(y), float(z)])

    with open(basepath + ".obj") as f:
        for line in f.readlines():
            if not line.startswith("f"):
                continue
            a, b, c = line.split(" ")[1:4]
            f1 = int(a.split("/")[0])
            f2 = int(b.split("/")[0])
            f3 = int(c.split("/")[0])
            faces.append([f1, f2, f3])

    return {
        "pts": np.asarray(pts) * 1000,   # matches original scaling
        "normals": np.asarray(normals),
        "faces": np.asarray(faces),
    }

def get_obj_data(root: str) -> Tuple[dict, dict, dict]:
    """
    same as the original loader
    """
    obj_models, obj_diams, obj_symm = {}, {}, {}
    models_info = read_json(join(root, "obj_models", "real_test", "models_info.json"))
    for obj_name, model_info in models_info.items():
        obj_models[obj_name] = get_obj_rendering(root, obj_name)
        obj_diams[obj_name] = model_info["diameter"]
        obj_symm[obj_name] = get_symmetry_transformations(model_info, max_sym_disc_step=0.05)
    return obj_models, obj_diams, obj_symm


class NOCSDataset(BasePairDataset):
    def __init__(self, root: str, eval: bool = True):
        super().__init__(root=root, eval=eval)

        self.name = "nocs"
        self.split = os.environ.get("POSE_PAIR_SPLIT", "cross_scene_test")  # fixed_split/<name>
        self.obj = "all"
        self.img_size = (224, 224)
        self.mask_type = "oracle"
        self.augs_fn = self.build_test_preproc(self.img_size)

        self.K = np.asarray([[591.0125, 0, 322.525], [0, 590.16775, 244.11084], [0, 0, 1]])

        self.local_root    = join(self.root, self.name)
        self.path_split    = join(self.local_root, "fixed_split", self.split)
        self.eval_root     = self.local_root
        self.anchor_folder = join(self.local_root, 'anchor_results')
        self.mesh_root     = join(self.local_root, 'models')
        self.mesh_ext      = 'obj'
        self.mesh_scale    = None

        self.prompt_templates = read_json(join(self.local_root, "templates.json"))
        self.obj_ids = [int(cat) for cat in read_json(join(self.local_root, "object_splits.json"))[self.obj]]

        self.abs_poses = get_part_data(self.local_root)
        self.obj_names = get_obj_names(self.local_root)

        self._obj_data_loaded = False

        # ---- parse split ----
        def parse_line(line: str, tracked: bool = False):
            # instance format: split, idx_a, idx_q, "cat_id obj_name"
            split, idx_a, idx_q, cat_id = line.split(",")
            cat_id_a, obj_name_a = cat_id.strip().split(" ")
            cat_id_a = int(cat_id_a)

            scene_a, img_a = [int(n) for n in idx_a.split(" ") if n != ""]
            scene_q, img_q = [int(n) for n in idx_q.split(" ") if n != ""]

            if cat_id_a not in self.obj_ids:
                return None

            annot_key = "_".join([str(e).strip("\n") for e in (scene_a, img_a, scene_q, img_q, cat_id_a, obj_name_a)])
            return split, scene_a, img_a, scene_q, img_q, obj_name_a, annot_key

        self.instances, self.poses, self.corrs, self.tracked_instances = self.load_pair_split_instances(
            instance_list_path=join(self.path_split, "instance_list.txt"),
            tracked_path=join(self.path_split, "tracked.txt"),
            annots_pkl_path=join(self.path_split, "annots.pkl"),
            parse_instance_line_fn=parse_line,
        )

    def _ensure_obj_data(self):
        if not self._obj_data_loaded:
            self.obj_models, self.obj_diams, self.obj_symms = get_obj_data(self.local_root)
            self._obj_data_loaded = True

    def get_obj_info(self, obj_id):
        self._ensure_obj_data()
        return super().get_obj_info(obj_id)

    def get_object_info(self):
        self._ensure_obj_data()
        return super().get_object_info()

    def get_item_metadata(
        self,
        root: str,
        scene_id: int,
        img_id: int,
        pose_annots: dict,
        obj_names: dict,
        obj_name: Optional[str] = None,
    ) -> dict:
        poses = []
        for pose in pose_annots[f"{scene_id}_{img_id}"]:
            new_pose = pose.copy()
            new_pose[:3, :3] = new_pose[:3, :3] / np.linalg.norm(new_pose[:3, :3], axis=1)
            poses.append(new_pose)

        cls_ids, mask_ids, cls_names, cls_descs, dets = [], [], [], [], []
        meta_path = join(root, "split/real_test", f"scene_{scene_id}/{img_id:04d}_meta.txt")
        det_path = join(root, "split/real_test", f"scene_{scene_id}/{img_id:04d}_detection.txt")

        with open(meta_path) as fm, open(det_path) as fd:
            for i, (meta_line, det_line) in enumerate(zip(fm.readlines(), fd.readlines())):
                mask_id, cls_id, cur_obj_name = meta_line.split(" ")
                cur_obj_name = cur_obj_name.strip()

                if obj_name is not None and cur_obj_name != obj_name:
                    continue
                if obj_name is not None and cur_obj_name == obj_name:
                    poses = [poses[i]]

                cls_ids.append(int(cls_id))
                mask_ids.append(int(mask_id))

                cls_names.append(obj_names[cur_obj_name][0])
                cls_descs.append(obj_names[cur_obj_name][1:])

                x, y, w, h = [int(x) for x in det_line.split(" ")[1:]]
                dets.append((x, y, w, h))

        return {
            "cls_ids": cls_ids,
            "mask_ids": mask_ids,
            "cls_names": cls_names,
            "cls_descs": cls_descs,
            "poses": poses,
            "boxes": dets,
        }

    def get_item_data(
        self,
        root: str,
        scene_id: int,
        img_id: int,
        pose_annots: dict,
        obj_names: dict,
        obj_name: Optional[str] = None,
        mask_type: str = "oracle",
        hf_depth: bool = False,
    ) -> dict:
        metadata = self.get_item_metadata(root, scene_id, img_id, pose_annots, obj_names, obj_name)

        base_path = join(root, "split/real_test", f"scene_{scene_id}/{img_id:04d}")
        rgb_file = base_path + "_color.png"
        img = np.asarray(Image.open(rgb_file).convert("RGB"))

        if mask_type == "oracle":
            mask_file = base_path + "_mask.png"
            mask = np.asarray(Image.open(mask_file).convert("L"))
        elif mask_type == "ovseg":
            mask_file = base_path + "_pred_mask.png"
            mask = np.asarray(Image.open(mask_file).convert("L"))
        elif mask_type == "san":
            mask_file = join(root, "san_name", f"{scene_id} {img_id} {obj_name}.png")
            mask = np.asarray(Image.open(mask_file).convert("L"))
            mask_id = metadata["mask_ids"][0]
            mask = np.where(mask == 1, mask_id, 255)
        elif mask_type == "oryon":
            mask_file = join(root, "oryon", f"{scene_id} {img_id} {obj_name}.png")
            mask = np.asarray(Image.open(mask_file).convert("L"))
            mask_id = metadata["mask_ids"][0]
            mask = np.where(mask == 1, mask_id, 255)
        else:
            raise RuntimeError(f"Mask type {mask_type} not implemented.")

        depth_file = base_path + ("_hfdepth.png" if hf_depth else "_depth.png")
        depth = np.asarray(Image.open(depth_file))

        instance_id = f"{scene_id} {img_id} {obj_name}"
        return {"rgb": img, "mask": mask, "depth": depth, "metadata": metadata, "instance_id": instance_id,
                "rgb_path": rgb_file, "depth_path": depth_file}
