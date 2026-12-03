"""Color space of the color term (§3.3.2).

The color field itself is baked together with the distance field (surface_field.py). The paper
uses RGB; chroma and log-chroma are the alternatives of the color ablation of the paper."""
import torch


def color_transform(a, mode):
    """Map RGB in [0, 1] (last dimension) to the color space `mode`."""
    if mode == 'rgb':
        return a
    if mode == 'chroma':
        return a / (a.sum(-1, keepdim=True) + 1e-6)
    if mode == 'logchroma':
        la = torch.log(a.clamp(min=1e-3))
        return la - la.mean(-1, keepdim=True)
    raise ValueError(mode)
