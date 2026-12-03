# Third-party components

The code written for this project is under the MIT License ([`LICENSE`](LICENSE)). The components
below are included from other projects and keep their own licenses.

| Path | Origin | License |
|---|---|---|
| `matching/feature_extractor/dGeDi/` | [dGeDi](https://github.com/tev-fbk/dGeDi) | CC BY-NC 4.0 (non-commercial) |
| `reconstruction/affostruction/` | Affostruction, built on [TRELLIS](https://github.com/microsoft/TRELLIS) | MIT (`reconstruction/affostruction/LICENSE`); FlexiCubes under its own license (`.../flexicubes/LICENSE.txt`) |
| `reconstruction/third_party/bop_toolkit_lib/` | [BOP toolkit](https://github.com/thodan/bop_toolkit) | MIT |
| `evaluation/bop_toolkit_oryon/` | BOP toolkit as adapted by [Oryon](https://github.com/jcorsetti/oryon) | MIT (BOP toolkit) |

The archives of the shared data folder ([`DATA.md`](DATA.md)) contain datasets and pretrained
weights. Each of them remains under the license of its source (YCB-Video, LINEMOD, HO3D,
YCBInEOAT, REAL275, Toyota-Light; dGeDi, TRELLIS, DINOv2, Affostruction). Because the descriptor
network and several datasets are limited to non-commercial use, the pipeline as a whole can be used
for non-commercial research only.
