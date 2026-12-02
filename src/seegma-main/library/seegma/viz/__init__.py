"""Plotting helpers that keep figures and tests in step."""
from .brain import (DISPLAY_MODE, LEFT_ALPHA, PALETTE, RIGHT_ALPHA, VIEWS_3D,
                    bipolar_midpoints, brain_groups, brain_groups_2d,
                    brain_groups_2d_compact, brain_groups_3d, brain_values,
                    brain_values_2d, brain_values_3d, fetch_fsaverage,
                    group_marker_specs, hemisphere_alpha, legend_handles,
                    palette_for, tile_views)
from .browser import DISPLAY_HIGHPASS, estimate_display_scalings
from .ied import plot_ied_rates, plot_ied_stage_rates, plot_ied_waveforms, plot_session_ied_rates
from .layout import fit_text_blocks, fit_to_screen, text_block
from .slices import (HCP_PERISYLVIAN, HCP_PERISYLVIAN_COLORS, head_box, mni_template, plane_grid,
                     region_box, region_masks, region_outlines, searchlight_slice, slice_figure,
                     template_slice, zoom_box)
from .timecourse import (channel_time_image, condition_timecourse,
                         effect_scatter, model_timecourse)

__all__ = [
    # shared
    "DISPLAY_MODE", "LEFT_ALPHA", "PALETTE", "RIGHT_ALPHA", "VIEWS_3D",
    "bipolar_midpoints", "group_marker_specs", "hemisphere_alpha",
    "legend_handles", "palette_for",
    # brain: 2D / 3D pairs, and the dispatchers
    "brain_values", "brain_values_2d", "brain_values_3d",
    "brain_groups", "brain_groups_2d", "brain_groups_3d",
    "brain_groups_2d_compact", "fetch_fsaverage", "tile_views",
    # a statistic as a map on one slice of the template, zoomed on any region
    "slice_figure", "searchlight_slice", "template_slice", "region_outlines", "region_box",
    "region_masks", "head_box", "zoom_box", "plane_grid", "mni_template",
    "HCP_PERISYLVIAN", "HCP_PERISYLVIAN_COLORS",
    # time courses
    "channel_time_image", "condition_timecourse", "effect_scatter",
    "model_timecourse",
    # interictal discharges
    "plot_ied_rates", "plot_ied_stage_rates", "plot_ied_waveforms", "plot_session_ied_rates",
    # windows: browser scale, figures fitted to the screen
    "DISPLAY_HIGHPASS", "estimate_display_scalings", "fit_text_blocks", "fit_to_screen", "text_block",
]
