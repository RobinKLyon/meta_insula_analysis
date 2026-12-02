"""Continuous lagged (FIR) encoding models."""
from .design import (build_design, centred_gram, contrast_efficiency,
                     fit_kernels, kernel_of, lag_range, sliding_windows, vif,
                     window_mean, window_slope)

__all__ = ["build_design", "centred_gram", "contrast_efficiency",
           "fit_kernels", "kernel_of", "lag_range", "sliding_windows", "vif",
           "window_mean", "window_slope"]
