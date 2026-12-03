# reconstructed_meshes — the reference meshes go here

`run.py` reads the reconstructed reference meshes from this folder by default
(`--mesh_root <dir>` or `MESH_ROOT=<dir>` point elsewhere). The meshes are **not versioned**
(6.9 GB unpacked for the paper); download `1_reference_meshes_camfix1000_kfix.zip` (see [`DATA.md`](../../DATA.md)) and unpack it
here, or symlink the six dataset folders:

```bash
unzip 1_reference_meshes_camfix1000_kfix.zip -d reconstruction/reconstructed_meshes/      # or:
ln -s /path/to/unpacked_meshes/* reconstruction/reconstructed_meshes/
python evaluation/check_mesh_root.py --mesh_root reconstruction/reconstructed_meshes
```

## Layout

```
reconstruction/reconstructed_meshes/
└── <dataset>/                       # ycbv | ycbineoat | ho3d | lm | nocs | toyl
    └── <backend>/                   # affordancergbd (default; .glb)   |   instantmesh (.obj)
        └── <reference>/             # <scene>/<obj> for lm / ycbv, the YCB name for ho3d / ycbineoat, the pair index for nocs / toyl
            ├── final_mesh_<obj>.glb       # textured mesh, in the frame of the generator
            ├── <obj>_initial_pose.txt     # 4×4 pose T^r of the mesh in the reference camera
            └── ...                        # crops and masks the generator saved (not read by run.py)
```

Number of references of the paper: YCB-V 55, YCBInEOAT 5, HO3D 4, LINEMOD 15, REAL275 2 000,
Toyota-Light 2 000 (one per query pair on the last two).

- `<obj>_initial_pose.txt` is used as the reference pose as it is: the generator reconstructs the
  object in the frame of the reference camera, so no alignment step runs.
- The meshes of the paper come from Affostruction trained with 3D rotation augmentation. The
  meshes of the generator trained without it (Tab. 6 of the paper) are not included.
