"""DCF-SAC: hypothesis generation (§3.3.3).

Triples of correspondences that are congruent, i.e. whose three pairwise distances agree between
the reference and the query within a tolerance, are sampled from the correspondence set, and each
triple is solved for a rigid transform by Procrustes. The N transforms are the hypotheses.
"""
import numpy as np
import torch
from matching.correspondence import (dgedi_similarity, build_correspondences,
                                     minispinnet_similarity, geotransformer_similarity)


def _sample_congruent(matches, ref, qry, cfg):
    """Sample cfg['n_triples'] congruent triples of matches.

    The consistency graph links two matches a, b when | ||ref_a - ref_b|| - ||qry_a - qry_b|| | is
    below cfg['tol'] (metres). A triple is a triangle of that graph: a random edge (a, b) and a
    random common neighbor of a and b, so all three pairs are consistent by construction and no
    congruence test is needed afterwards. Returns (P, 3) indices into `matches`."""
    dev = matches.device
    Pm, Qc = ref[matches[:, 0]], qry[matches[:, 1]]
    C = ((torch.cdist(Pm, Pm) - torch.cdist(Qc, Qc)).abs() < cfg['tol'])
    C.fill_diagonal_(False)
    eu, ev = torch.triu(C, diagonal=1).nonzero(as_tuple=True)        # consistent edges
    E = len(eu)
    P = int(cfg['n_triples'])
    if E == 0:
        return torch.empty((0, 3), dtype=torch.long, device=dev)
    out, got, chunk, guard = [], 0, 8192, 0
    while got < P and guard < 256:
        guard += 1
        e = torch.randint(0, E, (chunk,), device=dev)
        a, c = eu[e], ev[e]
        common = C[a] & C[c]                                          # common neighbors of the edge
        has = common.any(dim=1)
        if not has.any():
            continue
        a, c, common = a[has], c[has], common[has]
        r = torch.rand(common.shape, device=dev)                      # uniform pick among them
        r[~common] = -1.0
        third = r.argmax(dim=1)
        out.append(torch.stack([a, c, third], dim=1))
        got += len(third)
    if not out:
        return torch.empty((0, 3), dtype=torch.long, device=dev)
    return torch.cat(out)[:P]


def _procrustes_batch(P, Q):
    """Rigid (R, t) mapping P to Q for batches of three points, (S, 3, 3) each (rows are points).
    R is a proper rotation."""
    cP, cQ = P.mean(1, keepdim=True), Q.mean(1, keepdim=True)
    H = (P - cP).transpose(1, 2) @ (Q - cQ)
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(1, 2)
    d = torch.sign(torch.det(V @ U.transpose(1, 2)))                  # reflection guard
    D = torch.eye(3, device=P.device).repeat(len(P), 1, 1)
    D[:, 2, 2] = d
    R = V @ D @ U.transpose(1, 2)
    t = cQ.squeeze(1) - (R @ cP.transpose(1, 2)).squeeze(2)
    return R, t


def _solve_kabsch(triples, matches, ref, qry, cfg):
    """Procrustes on each triple -> (P, 4, 4) hypotheses (the paper setting)."""
    mi = matches[triples]                                             # (P, 3, 2)
    Pp, Qp = ref[mi[..., 0]], qry[mi[..., 1]]                         # (P, 3, 3) each
    if len(Pp) == 0:
        return torch.zeros((0, 4, 4), device=ref.device, dtype=torch.float32)
    Rs, ts = [], []
    for a in range(0, len(Pp), 100000):
        R, t = _procrustes_batch(Pp[a:a + 100000], Qp[a:a + 100000])
        Rs.append(R); ts.append(t)
    R, t = torch.cat(Rs), torch.cat(ts)
    poses = torch.zeros((len(R), 4, 4), device=ref.device, dtype=torch.float32)
    poses[:, :3, :3], poses[:, :3, 3], poses[:, 3, 3] = R, t, 1.0
    return poses


# stages selectable by name; 'dgedi' is the paper setting
_SIMILARITY = {'dgedi': dgedi_similarity,
               'minispinnet': minispinnet_similarity,          # descriptor ablation
               'geotransformer': geotransformer_similarity}    # descriptor ablation
_SOLVER = {'kabsch': _solve_kabsch}


def generate_hypotheses(ref_pts, query_pts, cfg, diameter, device='cuda'):
    """Hypotheses (N, 4, 4), object frame -> query camera, as float64 numpy.

    ref_pts    (m, 3) points sampled on the centered reference mesh
    query_pts  (n, 3) query points in the camera frame
    cfg        generation settings (run.py `_PROC`); cfg['tol'] is relative to the diameter
    """
    cfg = dict(cfg)
    cfg['tol'] = cfg['tol'] * diameter
    if 'des_r' in cfg:                                   # MiniSpinNet patch radius, relative as well
        cfg['des_r'] = cfg['des_r'] * diameter
    ref = torch.as_tensor(ref_pts, device=device, dtype=torch.float32)
    qry = torch.as_tensor(query_pts, device=device, dtype=torch.float32)
    # similarity of the descriptors; the points are subsampled there, so use the returned ones
    S, ref, qry = _SIMILARITY[cfg['sim']](ref, qry, cfg)
    matches = build_correspondences(S, cfg)                              # (K, 2) [ref, query]
    triples = _sample_congruent(matches, ref, qry, cfg)                  # (P, 3)
    poses = _SOLVER[cfg['solve']](triples, matches, ref, qry, cfg)[:cfg['n_hyp']]
    if len(poses) == 0:                                  # no congruent triple: align the centroids
        poses = torch.eye(4, device=device)[None]
        poses[0, :3, 3] = qry.mean(0) - ref.mean(0)
    return poses.cpu().numpy().astype(np.float64)
