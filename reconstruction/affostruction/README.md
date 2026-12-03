# Affostruction

This repository contains the official source code and data for our paper:

>[Affostruction: 3D Affordance Grounding with Generative Reconstruction](https://arxiv.org/abs/2601.09211)\
> [Chunghyun Park<sup>1</sup>](https://chrockey.github.io/),
> [Seunghyeon Lee<sup>1</sup>](https://llishyun.github.io/), and
> [Minsu Cho<sup>1,2</sup>](http://cvlab.postech.ac.kr/~mcho/)<br>
> <sup>1</sup>POSTECH and <sup>2</sup>RLWRLD<br>
> CVPR, 2026.

<div align="left">
  <a href="https://arxiv.org/abs/2601.09211"><img src="https://img.shields.io/badge/arXiv-2601.09211-b31b1b.svg"/></a>
  <a href="https://chrockey.github.io/Affostruction/"><img src="https://img.shields.io/static/v1?label=project%20page&message=Affostruction&color=9cf"/></a>
</div>

## Release notes

- **2026.03** - Reconstruction pipeline released

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.10 && source .venv/bin/activate
uv pip install -r requirements.txt
```

## Reconstruction examples

```bash
python examples/reconstruction.py --data_dir examples/data/sample1 --num_views 3
```

### Custom data

To use your own data, prepare data following the [TRELLIS](https://github.com/microsoft/TRELLIS) format:

- `view{i}_color.png`: RGB images
- `view{i}_depth.png`: Depth maps (16-bit PNG, normalized to 0-65535)
- `transforms.json`: Camera parameters

The `transforms.json` file should contain:

| Key | Description |
|-----|-------------|
| `aabb` | Axis-aligned bounding box of the scene `[[min_x, min_y, min_z], [max_x, max_y, max_z]]` |
| `scale` | Scale factor to normalize the scene |
| `offset` | Translation offset `[x, y, z]` to center the scene |
| `frames` | List of per-view camera parameters |

Each frame in `frames` contains:

| Key | Description |
|-----|-------------|
| `file_path` | Path to the RGB image |
| `camera_angle_x` | Horizontal field of view in radians (`fx = image_width / (2 * tan(fov/2))`) |
| `transform_matrix` | 4x4 camera-to-world transformation matrix |
| `depth.min` | Minimum depth value (in meters) |
| `depth.max` | Maximum depth value (in meters) |

## Acknowledgments

This project is built upon [TRELLIS](https://github.com/microsoft/TRELLIS) by Microsoft.

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{park2026affostruction,
  title={Affostruction: 3D Affordance Grounding with Generative Reconstruction},
  author={Park, Chunghyun and Lee, Seunghyeon and Cho, Minsu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```
