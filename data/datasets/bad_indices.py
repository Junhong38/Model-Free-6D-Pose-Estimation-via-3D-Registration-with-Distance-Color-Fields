"""Known-bad sample indices per dataset.

Samples here have insufficient valid depth pixels (or other unrecoverable
issues) and are skipped by run.py: fewer than 50 valid depth pixels inside the
query mask.
"""
from __future__ import annotations

KNOWN_BAD_INDICES: dict[str, list[int]] = {
    'ycbv': [561, 563, 564, 566,
             750, 751, 753, 754, 755, 756, 757, 758, 759, 760, 761, 762, 763, 764],
    'ycbineoat': [280, 281, 282],
}


def get_bad_indices(dataset_name: str) -> set[int]:
    return set(KNOWN_BAD_INDICES.get(dataset_name, []))
