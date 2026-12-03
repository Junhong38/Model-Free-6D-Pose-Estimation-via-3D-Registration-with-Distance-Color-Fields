# field_construction — Distance-Color Fields (§3.3.2)

Builds the distance field Ω_d and the color field Ω_c around the reference mesh that DCF-SAC
(`FASTSAC/`) evaluates hypotheses against. Both live on one R³ lattice over the bounding box of the
mesh padded by η·d: every node stores the unsigned distance to the closest surface point and the
color of that point, from one BVH query. Any point is read by trilinear interpolation Γ.

## Files
| File | Role | Main functions |
|---|---|---|
| `surface_field.py` | the lattice (distance, r, g, b) and the gradient lattice | `build_surface_field(mesh, R, pad) → (lattice, lo, hi, has_color)`, `build_gradient_field(mesh, R, pad)` |
| `lookup.py` | read-out: trilinear, first-order (distance + direction), and the ablation read-outs | `sample_lattice`, `gradient_lookup`, `tricubic_lookup`, `build_color_gradient_grid` |
| `objective.py` | the per-point cost shared by the evaluation and the ICP (truncated quadratic) | `rho_d(e, θ_d)`, `rho_c(r, θ_c)` |
| `constructor.py` | colors of the mesh (per face; per vertex for the ablation) | `mesh_face_color`, `mesh_vertex_color` |
| `color_field.py` | color space of the color term (RGB; chroma and log-chroma as ablations) | `color_transform(a, mode)` |
| `warp_backend.py` | Warp GPU kernels: closest point on the mesh BVH | `warp_setup()` |
| `adf.py` | adaptive distance field (field-representation ablation, Tab. 22 of the paper) | `build_adf(mesh)` |
| `main.py` | **entry point**: build the fields of one mesh | — |

## Run
```bash
python -m field_construction.main --mesh <reconstructed_mesh.glb>
```
Prints the shapes of the lattices (64³×4 = distance and RGB, 64³×5 = distance and gradient) and
the build time.

## Notes
- The distance is unsigned: the reconstructed meshes are not watertight, the cost reads only the
  magnitude, and the ICP is invariant to the sign.
- The fields are built once per reference and cached (the last four objects).
