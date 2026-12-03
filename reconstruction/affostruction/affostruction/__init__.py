"""
Affostruction: Multi-view RGBD to 3D with affordance grounding.

This package provides pipelines for:
1. 3D reconstruction from multi-view RGBD images
2. Affordance prediction from text queries (TODO)
3. Active view selection based on affordance visibility (TODO)

Example:
    >>> from affostruction import AffostructionPipeline
    >>> pipeline = AffostructionPipeline.from_pretrained()
    >>> pipeline.cuda()
    >>> outputs = pipeline.run(input_dict)
"""

from .pipeline import AffostructionPipeline, AffordancePipeline, ViewSelectionPipeline
from .reconstruction import ReconstructionPipeline

__all__ = [
    "AffostructionPipeline",
    "ReconstructionPipeline",
    "AffordancePipeline",
    "ViewSelectionPipeline",
]
