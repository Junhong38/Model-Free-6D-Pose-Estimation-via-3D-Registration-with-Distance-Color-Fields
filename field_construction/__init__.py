"""Distance-color fields (§3.3.2).

One padded R^3 lattice around the reference mesh stores, per node, the unsigned distance to the
surface (the distance field Ω_d) and the color of the closest surface point (the color field Ω_c);
a second lattice stores the gradient of the distance. Both are read by trilinear interpolation.
`objective` holds the per-point cost that the evaluation of the hypotheses and the ICP share.
"""
from field_construction import objective
from field_construction.surface_field import build_surface_field, build_gradient_field
from field_construction.color_field import color_transform
from field_construction.lookup import (sample_lattice, gradient_lookup, tricubic_lookup,
                                       build_color_gradient_grid)

__all__ = ['objective', 'build_surface_field', 'build_gradient_field', 'color_transform',
           'sample_lattice', 'gradient_lookup', 'tricubic_lookup', 'build_color_gradient_grid']
