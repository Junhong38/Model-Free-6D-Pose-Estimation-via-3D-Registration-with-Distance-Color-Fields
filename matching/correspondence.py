"""Point correspondences for pose estimation (Sec. 3.3.1 of the paper).

dGeDi per-point descriptors Φ over the normalized reference/query point sets give
the cosine-similarity matrix S; the correspondence set C is the union of each
reference point's best query match and each query point's best reference match.

cfg['k'] (default 1) is how many matches each point keeps, and it is shared by both
directions: the row filter keeps k query matches per reference point and the column
filter keeps k reference matches per query point. The size of C is therefore (M+N)*k
minus the overlap of the two directions (<3%), with no further cap.
"""
import numpy as np

def _sim_dgedi(mesh, cam, cfg):
    """M×N cosine similarity from dGeDi descriptors (distilled GeDi, PointTransformer
    V3, BOP-trained). Returns (S, mesh_used, cam_used). See dgedi_feat.py."""
    from matching.modules.dgedi_feat import dgedi_similarity
    return dgedi_similarity(mesh.detach().cpu().numpy(),
                            cam.detach().cpu().numpy(), cfg)


def _sim_minispinnet(mesh, cam, cfg):
    """MiniSpinNet (BUFFER) patch descriptors -> cosine similarity (descriptor ablation)."""
    from matching.modules.minispinnet_feat import minispinnet_similarity
    return minispinnet_similarity(mesh, cam, cfg)


def _sim_geotransformer(mesh, cam, cfg):
    """GeoTransformer KPConv-FPN backbone descriptors -> cosine similarity (descriptor ablation)."""
    from matching.modules.geo_feat import geo_similarity
    return geo_similarity(mesh.detach().cpu().numpy(), cam.detach().cpu().numpy(), cfg)


def _filter_row_topk(S, cfg):
    """Coverage filter: each mesh row keeps its k best cam matches, so matches
    span ALL mesh points instead of piling onto a few hubs (global topk's failure
    mode on dGeDi's flat field). k from cfg['k'] (default 1) → M*k matches."""
    import torch
    k = min(int(cfg.get('k', 1)), S.shape[1])
    j = S.topk(k, dim=1).indices                         # (M,k) best cams per mesh
    i = torch.arange(S.shape[0], device=S.device).view(-1, 1).expand_as(j)
    return torch.stack([i.reshape(-1), j.reshape(-1)], dim=1)    # (M*k,2)


def _filter_col_topk(S, cfg):
    """QUERY-SIDE coverage filter: each CAM column keeps its k best mesh matches.
    Better posed than row_topk on partial observations — every observed cam point
    HAS a true mesh correspondence (it's real surface), whereas occluded mesh rows
    do not, so mesh-side row_topk manufactures garbage matches for the backside.
    k from cfg['k'] (default 1) → N*k matches."""
    import torch
    k = min(int(cfg.get('k', 1)), S.shape[0])
    i = S.topk(k, dim=0).indices                          # (k,N) best mesh per cam
    j = torch.arange(S.shape[1], device=S.device).view(1, -1).expand_as(i)
    return torch.stack([i.reshape(-1), j.reshape(-1)], dim=1)    # (N*k,2) [mesh,cam]


def _filter_union(S, cfg):
    """Union of row_topk and col_topk (deduped). row and col are nearly disjoint
    (<3% overlap), so the union combines row's full, spread-out MESH coverage with
    col's high-inlier visible-patch matches — the congruence guard then selects the
    consistent inliers from both. (M+N)*k matches minus the overlap, i.e. ~4000 for
    k=1 with 2048 reference and <=2048 query points (the paper setting)."""
    import torch
    pairs = torch.cat([_filter_row_topk(S, cfg), _filter_col_topk(S, cfg)], dim=0)
    key = pairs[:, 0] * S.shape[1] + pairs[:, 1]         # dedupe (i,j) pairs
    uniq = torch.unique(key)
    return torch.stack([uniq // S.shape[1], uniq % S.shape[1]], dim=1)


# ---- public API ----
minispinnet_similarity = _sim_minispinnet
geotransformer_similarity = _sim_geotransformer
dgedi_similarity = _sim_dgedi          # (ref_pts, query_pts, cfg) -> (S, ref_used, query_used)
build_correspondences = _filter_union  # (S, cfg) -> match index pairs (row-argmax ∪ col-argmax)
