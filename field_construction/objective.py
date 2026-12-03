"""The per-point cost of DCF-SAC (§3.3.3, supp. A.3): one function for both the evaluation of the
hypotheses and the DCF-based ICP.

    rho_d(e) = min(e^2, theta_d^2) / theta_d^2        e = distance read from Ω_d
    rho_c(r) = min(r^2, theta_c^2) / theta_c^2        r = L2 color difference read from Ω_c
    J        = mean_m rho_d(e_m) + alpha * mean_m rho_c(r_m)            (both terms in [0, 1])

Each function also returns the IRLS weight W = rho'(x) / x, which is 2 / theta^2 inside the
truncation and 0 outside. The ICP therefore solves a plain least-squares problem on exactly the
points the cost counts, and a refinement step descends the cost that selects the pose.
"""
import torch


def _truncated(x, theta, weights):
    t2 = float(theta) ** 2
    x2 = x * x
    rho = torch.clamp(x2, max=t2) / t2
    if not weights:
        return rho
    return rho, torch.where(x2 < t2, torch.full_like(x, 2.0 / t2), torch.zeros_like(x))


def rho_d(e, theta_d, weights=False):
    """Distance term. e: distances (any shape, metres); theta_d: truncation radius in metres.
    Returns rho, or (rho, W) with weights=True."""
    return _truncated(e, theta_d, weights)


def rho_c(r, theta_c, weights=False):
    """Color term. r: L2 color differences (any shape); theta_c: truncation radius in color units.
    Returns rho, or (rho, W) with weights=True."""
    return _truncated(r, theta_c, weights)
