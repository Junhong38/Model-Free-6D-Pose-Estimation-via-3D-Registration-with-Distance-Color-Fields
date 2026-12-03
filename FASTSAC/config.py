"""Hyperparameters of DCF-SAC (Tab. 26 of the paper). The defaults are the paper setting."""
from dataclasses import dataclass


@dataclass
class DCFSACConfig:
    # cost  J = mean min(e^2, theta_d^2)/theta_d^2 + alpha * mean min(r^2, theta_c^2)/theta_c^2
    alpha: float = 0.25          # color weight
    theta_d: float = 0.010       # distance truncation, metres
    theta_c: float = 0.40        # color truncation, RGB in [0, 1]
    # early stopping and DCF-based ICP
    tau: float = 0.05            # admission and termination margin
    iters: int = 8               # maximum number of ICP iterations L
    damp: float = 1e-3           # damping, relative to the mean diagonal of the normal matrix
    # distance-color fields
    res: int = 64                # lattice resolution R
    pad: float = 0.25            # padding of the bounding box, in diameters
    # ablation options of the paper (the first value is the paper setting)
    sdf_kind: str = 'trilinear'  # 'trilinear' | 'gradaug' | 'tricubic' | 'adf'
    color_bake: str = 'face'     # 'face' | 'bary'
    color_space: str = 'rgb'     # 'rgb' | 'chroma' | 'logchroma'
    color_read: str = 'plain'    # 'plain' | 'projected'
    color_grad: bool = False     # face color + gradient
    color_nfade: float = 0.0     # > 0: normal-fade read-out with sigma = color_nfade * diameter
