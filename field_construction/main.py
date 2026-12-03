"""Entry point: build the distance-color fields of one reference mesh (§3.3.2).

    python -m field_construction.main --mesh path/to/mesh.glb

Prints the shapes of the two lattices and the build time.
"""
import argparse
import time
from reconstruction.reference import load_reference_mesh
from field_construction.surface_field import build_surface_field, build_gradient_field


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True, help='reconstructed reference mesh')
    ap.add_argument('--res', type=int, default=64, help='lattice resolution R')
    ap.add_argument('--pad', type=float, default=0.25, help='padding of the bounding box, in diameters')
    args = ap.parse_args()

    mesh, _, diameter = load_reference_mesh(args.mesh)
    print(f'[mesh] {args.mesh}: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, diameter {diameter:.4f} m')
    build_surface_field(mesh, 8, args.pad)                      # compile the kernels before timing
    t0 = time.perf_counter()
    grid, lo, hi, has_col = build_surface_field(mesh, args.res, args.pad)
    aug = build_gradient_field(mesh, args.res, args.pad)
    dt = (time.perf_counter() - t0) * 1e3
    print(f'[Ω_d, Ω_c] lattice {tuple(grid.shape)} = (distance, r, g, b), color: {has_col}')
    print(f'[∇Ω_d]     lattice {tuple(aug.shape)} = (distance, gradient, gradient . node)')
    print(f'[build]    {dt:.1f} ms')


if __name__ == '__main__':
    main()
