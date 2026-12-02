"""Seed-to-target spectral connectivity, band-averaged, with a surrogate null.

``spectral_connectivity`` estimates; ``connectivity_permutation`` says whether
the estimate exceeds what unrelated signals of the same length would give.
"""
from .permutation import connectivity_permutation
from .spectral import (DIRECTED_METRICS, SPECTRAL_METRICS, TABLE_COLUMNS,
                       spectral_connectivity)

__all__ = ["DIRECTED_METRICS", "SPECTRAL_METRICS", "TABLE_COLUMNS",
           "connectivity_permutation", "spectral_connectivity"]
