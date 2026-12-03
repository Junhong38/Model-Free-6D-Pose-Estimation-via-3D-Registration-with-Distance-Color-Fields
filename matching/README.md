# matching — Point Correspondences for Pose Estimation (§3.3.1)

Links reference points `P_r` (sampled from the mesh) to query points `P_q` with
per-point dGeDi descriptors Φ (points centered and divided by the diameter). Cosine similarities form `S ∈ R^{m×n}`; the
correspondence set `C` is the union of each reference point's best query match and
each query point's best reference match.

## Files
| File | Role | Public functions |
|---|---|---|
| `correspondence.py` | dGeDi similarity + correspondence set | `dgedi_similarity(ref_pts,query_pts,cfg)→(S,ref_used,query_used)`, `build_correspondences(S,cfg)→matches` |
| `modules/dgedi_feat.py` | dGeDi descriptor wrapper | `dgedi_similarity(...)` (network forward) |
| `feature_extractor/dGeDi/` | dGeDi network + checkpoints (checkpoints not versioned) | — |
| `main.py` | **entry point** — build correspondences for one mesh | imports `correspondence` |

## Run
```bash
python -m matching.main --mesh <reconstructed_mesh.glb>
```
Prints the descriptor counts, the S shape, and the number of correspondences.

## Notes
- Points are centered per-cloud and divided by the mesh diameter d before Φ (dGeDi scale convention).
- Checkpoints: `5_dgedi_checkpoints.zip` of [`DATA.md`](../DATA.md), or `python matching/feature_extractor/dGeDi/download_ckpts.py` (not versioned).
- Descriptor ablation (`--proc sim=minispinnet` / `sim=geotransformer`): `modules/minispinnet_feat.py`
  and `modules/geo_feat.py` wrap the released networks and need their code and weights, which are
  not part of this repository. Point `RAP_ROOT` at a checkout of Rectified Point Flow (with
  `weights/mini_spinnet_t.pth`) or `GEOTRANSFORMER_ROOT` at a built checkout of GeoTransformer with
  its released weights. The paper configuration (`sim=dgedi`) needs neither.
