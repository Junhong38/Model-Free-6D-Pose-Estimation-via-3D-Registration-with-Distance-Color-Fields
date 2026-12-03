# FASTSAC — DCF-SAC, the pose estimator of the paper (§3.3.3)

> The paper calls this stage **DCF-SAC**; the package keeps its working name `FASTSAC`.

The sample-consensus core. Hypotheses are solved from congruent triples of correspondences. Each
hypothesis is evaluated by a truncated point-to-field cost (distance + color) read from the
distance-color fields, instead of by counting inliers. The hypotheses that pass early stopping
are refined by DCF-based ICP, and the pose with the lowest cost is returned.

## Files
| File | Role | Main function |
|---|---|---|
| `config.py` | hyperparameters (Tab. 26 of the paper) and the ablation switches | `DCFSACConfig` |
| `hypotheses.py` | correspondences → congruent triples → Procrustes → hypotheses | `generate_hypotheses(ref_pts, query_pts, cfg, diameter) → (N,4,4)` |
| `cost.py` | cost J = J_d + α·J_c of every hypothesis, one field read per point | `evaluate_cost(mesh, poses, pts, rgb, diameter, cfg) → (N,)` |
| `icp.py` | DCF-based ICP: Gauss-Newton on the same cost, every iterate returned | `dcf_icp(mesh, poses, pts, rgb, diameter, cfg) → (P,L,4,4)` |
| `dcf_sac.py` | early stopping, refinement and selection; rebasing to the stored mesh | `dcf_sac(mesh, poses, pts, rgb, diameter, cfg) → (4,4)`, `rebase_to_original` |
| `main.py` | **entry point**: one (mesh, query) pair with the settings of the paper | — |

## Run
```bash
python -m FASTSAC.main --mesh <mesh.glb> --query_npz <frame.npz>     # npz with rgb, depth, mask, K
```
Prints the number of hypotheses and the estimated 4×4 pose of the mesh in the query camera.

## Settings of the paper (the defaults)
- generation: dGeDi → union top-k (the best match of every reference point and of every query point)
  → N = 20 000 congruent triples (tolerance 0.15 d) → Procrustes on each triple
- cost: J = mean min(e², θ_d²)/θ_d² + α · mean min(r², θ_c²)/θ_c², θ_d = 10 mm, θ_c = 0.4, α = 0.25
- early stopping: a hypothesis is refined only if its cost is within (1 + τ), τ = 0.05, of the
  lowest cost so far; its refinement stops when a step does not lower the cost or the cost leaves
  that margin
- refinement: DCF-based ICP, at most L = 8 steps, damping 10⁻³
- selection: the pose with the lowest cost over all iterates

`SEQ_STATS=1` makes `run.py` print the mean number of admitted hypotheses and ICP steps per query.
