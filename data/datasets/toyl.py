import os
import os
from os.path import join
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from plyfile import PlyData
from bop_toolkit_lib.misc import get_symmetry_transformations

from .base import (
    BasePairDataset,
    read_json,
)

def get_obj_rendering(root: str, obj_id: int) -> dict:
    """
    same as the original loader
    """
    pcd = PlyData.read(join(root, "models_bop", f"obj_{obj_id:06d}.ply"))

    xs, ys, zs = pcd["vertex"]["x"], pcd["vertex"]["y"], pcd["vertex"]["z"]
    nxs, nys, nzs = pcd["vertex"]["nx"], pcd["vertex"]["ny"], pcd["vertex"]["nz"]

    raw_vertexs = np.asarray(pcd["face"]["vertex_indices"])
    faces = np.stack([vert for vert in raw_vertexs], axis=0)

    xyz = np.stack((xs, ys, zs), axis=1)
    normals = np.stack((nxs, nys, nzs), axis=1)

    return {"pts": xyz, "normals": normals, "faces": faces}

def get_obj_names(root: str) -> dict:
    return read_json(join(root, "models_name.json"))

def get_part_data(root: str) -> dict:
    """
    as in the original loader: cam_t_m2c in mm -> meters
    """
    new_data = {}
    for scene_folder in os.listdir(join(root, "split", "test")):
        data = read_json(join(root, "split", "test", scene_folder, "scene_gt.json"))
        meta_data = read_json(join(root, "split", "test", scene_folder, "scene_gt_info.json"))

        for img_k, img_data in data.items():
            for i, (obj_data, obj_metadata) in enumerate(zip(img_data, meta_data[img_k])):
                pose = np.eye(4)
                r = np.asarray(obj_data["cam_R_m2c"]).reshape(3, 3)
                t = np.asarray(obj_data["cam_t_m2c"]) / 1000.0
                pose[:3, :3] = r
                pose[:3, 3] = t
                cls_id = int(obj_data["obj_id"])

                item = {
                    "pose": pose,
                    "cls_id": cls_id,
                    "box": obj_metadata["bbox_visib"],
                    "mask_idx": i + 1,
                }

                img_dk = f"{int(scene_folder)}_{int(img_k)}"
                cls_dk = f"{int(cls_id)}"
                if i == 0:
                    new_data[img_dk] = {}
                new_data[img_dk][cls_dk] = item
    return new_data

def get_obj_data(root: str) -> Tuple[dict, dict, dict]:
    """
    same as the original loader
    """
    obj_files = [f for f in os.listdir(join(root, "models_bop")) if f.endswith(".ply")]
    obj_models, obj_diams, obj_symm = {}, {}, {}

    models_info = read_json(join(root, "models_bop", "models_info.json"))
    for obj_file in obj_files:
        obj_id = int(os.path.splitext(obj_file[4:])[0])
        model_info = models_info[str(obj_id)]
        obj_models[obj_id] = get_obj_rendering(root, obj_id)
        obj_diams[obj_id] = model_info["diameter"]
        obj_symm[obj_id] = get_symmetry_transformations(model_info, max_sym_disc_step=0.05)

    return obj_models, obj_diams, obj_symm


class TOYLDataset(BasePairDataset):
    def __init__(self, root: str, eval: bool = True):
        super().__init__(root=root, eval=eval)

        self.name = "toyl"
        self.split = os.environ.get("POSE_PAIR_SPLIT", "cross_scene_test")  # fixed_split/<name>
        self.obj = "all"
        self.img_size = (224, 224)
        self.mask_type = "oracle"
        self.augs_fn = self.build_test_preproc(self.img_size)

        self.K = np.asarray([[572.4114, 0.0, 325.2611], [0.0, 573.5704, 242.0489], [0.0, 0.0, 1.0]])

        self.local_root    = join(self.root, self.name)
        self.path_split    = join(self.local_root, "fixed_split", self.split)
        self.eval_root     = self.local_root
        self.anchor_folder = join(self.local_root, 'anchor_results')
        self.mesh_root     = join(self.local_root, 'models')
        self.mesh_ext      = 'ply'
        self.mesh_scale    = 1 / 1000.

        self.prompt_templates = read_json(join(self.local_root, "templates.json"))
        self.obj_ids = [int(cat) for cat in read_json(join(self.local_root, "object_splits.json"))[self.obj]]

        self.abs_poses = get_part_data(self.local_root)
        self.obj_names = get_obj_names(self.local_root)

        self._obj_data_loaded = False

        # parse split lines (TOYL has cls_id int, no obj_name token)
        def parse_line(line: str, tracked: bool = False):
            split, idx_a, idx_q, cls_id = line.split(",")
            cls_id = int(cls_id)

            scene_a, img_a = [int(n) for n in idx_a.split(" ") if n != ""]
            scene_q, img_q = [int(n) for n in idx_q.split(" ") if n != ""]

            if cls_id not in self.obj_ids:
                return None

            annot_key = "_".join([str(e).strip("\n") for e in (scene_a, img_a, scene_q, img_q, cls_id)])
            return split, scene_a, img_a, scene_q, img_q, cls_id, annot_key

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

    def frame_K(self, item: dict) -> np.ndarray:
        return item['metadata']['K']

    def get_item_metadata(
        self,
        root: str,
        scene_id: int,
        img_id: int,
        pose_annots: dict,
        cls_names_dict: dict,
        cls_id: Optional[int] = None,
    ) -> dict:
        img_annots = pose_annots[f"{scene_id}_{img_id}"]
        img_cls_list = list(img_annots.keys())

        cls_ids, mask_ids, cls_names, cls_descs, poses, boxes = [], [], [], [], [], []
        for obj_id in img_cls_list:
            if cls_id is not None and int(obj_id) != int(cls_id):
                continue

            cls_ids.append(int(obj_id))
            mask_ids.append(img_annots[obj_id]["mask_idx"])
            cls_names.append(cls_names_dict[obj_id][0])
            cls_descs.append(cls_names_dict[obj_id][1:])
            poses.append(img_annots[obj_id]["pose"])
            boxes.append(img_annots[obj_id]["box"])

        cam_path = join(root, "split", "test", f"{scene_id:06d}", "scene_camera.json")
        cam_data = read_json(cam_path)[str(img_id)]
        K = np.asarray(cam_data["cam_K"], dtype=np.float32).reshape(3, 3)
        if os.environ.get("TOYL_FIXED_K"):   # the fixed intrinsics of the upstream Oryon Toyota-Light loader (Sec. A.4 of the paper)
            K = np.asarray(self.K, dtype=np.float32)

        return {
            "cls_ids": cls_ids,
            "mask_ids": mask_ids,
            "cls_names": cls_names,
            "cls_descs": cls_descs,
            "poses": poses,
            "boxes": boxes,
            "K": K,
        }

    def get_item_data(
        self,
        root: str,
        scene_id: int,
        img_id: int,
        pose_annots: dict,
        cls_names: dict,
        cls_id: Optional[int] = None,
        mask_type: str = "oracle",
        hf_depth: bool = False,
    ) -> dict:
        metadata = self.get_item_metadata(root, scene_id, img_id, pose_annots, cls_names, cls_id=cls_id)

        base_path = join(root, "split", "test", f"{scene_id:06d}")
        rgb_file = join(base_path, "rgb", f"{img_id:06d}.png")
        img = np.asarray(Image.open(rgb_file).convert("RGB"))

        if mask_type == "oracle":
            mask_file = join(base_path, "mask_visib", f"{img_id:06d}.png")
            mask = np.asarray(Image.open(mask_file).convert("L"))
        elif mask_type == "ovseg":
            mask_file = join(base_path, "mask_pred", f"{img_id:06d}.png")
            mask = np.asarray(Image.open(mask_file).convert("L"))
        elif mask_type == "san":
            mask_file = join(root, "san_name", f"{scene_id} {img_id} {cls_id}.png")
            mask = np.asarray(Image.open(mask_file).convert("L"))
            mask_id = metadata["mask_ids"][0]
            mask = np.where(mask == 1, mask_id, 255)
        elif mask_type == "oryon":
            mask_file = join(root, "oryon", f"{scene_id} {img_id} {cls_id}.png")
            mask = np.asarray(Image.open(mask_file).convert("L"))
            mask_id = metadata["mask_ids"][0]
            mask = np.where(mask == 1, mask_id, 255)
        else:
            raise RuntimeError(f"Mask type {mask_type} not implemented.")

        depth_dir = "hf_depth" if hf_depth else "depth"
        depth_file = join(base_path, depth_dir, f"{img_id:06d}.png")
        depth = np.asarray(Image.open(depth_file))

        instance_id = f"{scene_id} {img_id} {cls_id}"
        return {"rgb": img, "mask": mask, "depth": depth, "metadata": metadata, "instance_id": instance_id,
                "rgb_path": rgb_file, "depth_path": depth_file}
