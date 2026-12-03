"""DCF-SAC: early stopping, refinement and selection over the hypotheses (§3.3.3, supp. A.2).

The hypotheses are visited in the order they were generated while the lowest cost so far is kept.

  admission    a hypothesis is refined only if its cost is within (1 + tau) of the lowest cost
               among the hypotheses seen so far;
  refinement   an admitted hypothesis takes DCF-based ICP steps and is re-evaluated after each one;
  termination  its refinement stops when a step does not lower its cost, or when its cost leaves
               the margin (1 + tau) of the lowest cost reached so far;
  selection    the pose with the lowest cost over all iterates is returned.

The cost of a hypothesis depends on that hypothesis alone, so the implementation is batched: all
N costs are evaluated in one pass, the admitted hypotheses are refined in one ICP call that
records every iterate, and the rules above are then applied in generation order on the stored
costs. The result is that of the one-at-a-time loop.
"""
import os
import numpy as np
from FASTSAC.cost import evaluate_cost
from FASTSAC.icp import dcf_icp

_STATS = [] if os.environ.get('SEQ_STATS') else None    # SEQ_STATS=1: collect the counts below


def dcf_sac(mesh, poses, pts, rgb, diameter, cfg):
    """Select and refine the pose among the hypotheses.

    mesh      centered reference mesh (its fields are built on first use and cached)
    poses     (N, 4, 4) hypotheses, object frame -> query camera, in generation order
    pts, rgb  (n, 3) query points in the camera frame and their colors in [0, 1]
    cfg       FASTSAC.config.DCFSACConfig
    Returns the (4, 4) pose with the lowest cost.
    """
    poses = np.asarray(poses, np.float64)
    N = len(poses)
    J0 = evaluate_cost(mesh, poses, pts, rgb, diameter, cfg)

    # admission: within (1 + tau) of the running minimum of the costs seen before
    prev = np.concatenate([[np.inf], np.minimum.accumulate(J0)[:-1]])
    adm = np.where(np.isfinite(J0) & (J0 <= (1.0 + cfg.tau) * prev))[0]
    if len(adm) == 0:
        return poses[0]

    # refinement of the admitted hypotheses, every iterate kept and evaluated
    L = cfg.iters
    traj = dcf_icp(mesh, poses[adm], pts, rgb, diameter, cfg)                  # (P, L, 4, 4)
    J = np.concatenate([J0[adm, None],
                        evaluate_cost(mesh, traj.reshape(-1, 4, 4), pts, rgb, diameter,
                                      cfg).reshape(len(adm), L)], 1)           # (P, L+1)
    T = np.concatenate([poses[adm, None], traj], 1)                            # (P, L+1, 4, 4)

    # termination and selection, in generation order
    best = np.inf; best_J = np.inf; best_T = poses[adm[0]]; steps = 0
    for k in range(len(adm)):
        best = min(best, J[k, 0])
        jk, tk = J[k, 0], T[k, 0]                      # lowest-cost iterate of this hypothesis
        for s in range(1, L + 1):
            steps += 1
            if not np.isfinite(J[k, s]):
                break
            if J[k, s] < jk:
                jk, tk = J[k, s], T[k, s]
            best = min(best, J[k, s])
            if J[k, s] > (1.0 + cfg.tau) * best:       # left the margin of the lowest cost
                break
            if J[k, s] > J[k, s - 1]:                  # the step did not lower the cost
                break
        if jk < best_J:
            best_J, best_T = jk, tk
    if _STATS is not None:
        _STATS.append((N, len(adm), steps))
    return best_T


def rebase_to_original(pose_centered, tf_to_center):
    """Pose of the centered mesh -> pose of the mesh as stored (right-multiply tf_to_center)."""
    return pose_centered @ tf_to_center


def report_stats():
    """Print the mean number of hypotheses, admitted hypotheses and ICP steps (SEQ_STATS=1)."""
    if _STATS:
        a = np.array(_STATS, float)
        print(f'[SEQ_STATS] n={len(a)}  hypotheses {a[:, 0].mean():.0f}  admitted {a[:, 1].mean():.1f}  '
              f'ICP steps {a[:, 2].mean():.1f}', flush=True)
