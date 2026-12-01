"""Local MNI-to-fsLR registration and plot style."""

import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from . import surface_plot as plotting


CATEGORY_COLORS = {
    "gain_only": "#16803C",
    "both_prefer_gain": "#8CCB9B",
    "both_equal": "#A67C52",
    "both_prefer_loss": "#F4A6A6",
    "loss_only": "#A80000",
    "neither": "#BDBDBD",
}


EXPORT_CATEGORY_COLORS = {
    "loss_only": CATEGORY_COLORS["loss_only"],
    "gain_only": CATEGORY_COLORS["gain_only"],
    "both": CATEGORY_COLORS["both_equal"],
    "both_prefer_gain": CATEGORY_COLORS["both_prefer_gain"],
    "both_prefer_loss": CATEGORY_COLORS["both_prefer_loss"],
    "neither": CATEGORY_COLORS["neither"],
}


COLORS = EXPORT_CATEGORY_COLORS


SURFACE_STYLE = {'area_column': 'area',
 'bilateral_figsize': [14.0, 8.0],
 'colorbar_label_fontsize': 10,
 'colorbar_tick_fontsize': 8,
 'combined_figsize': [10.5, 8.0],
 'combined_target_hemisphere': 'right',
 'context_alpha': 0.12,
 'context_ambient': 0.62,
 'context_color': '#D9DDE2',
 'context_distance_mm': 48.0,
 'context_shading_strength': 0.62,
 'context_smoothing_rings': 3,
 'dorsal_regions': ['id4', 'id6', 'id7'],
 'dpi': 300,
 'dv_group_colors': {'Dorsale': '#D95F59', 'Ventrale': '#4C83B6'},
 'elev': 18,
 'family_region_colors': {'ia1': '#F8E7A2',
                          'ia2': '#2E718F',
                          'ia3': '#438BA5',
                          'id1': '#E9CC7B',
                          'id10': '#B4D9E0',
                          'id2': '#A98A29',
                          'id3': '#CEBA68',
                          'id4': '#B94F45',
                          'id5': '#FAE578',
                          'id6': '#D46D5F',
                          'id7': '#E99B8E',
                          'id8': '#62A6BA',
                          'id9': '#8BC1CE',
                          'ig1': '#C59A18',
                          'ig2': '#E3B729',
                          'ig3': '#F3D457'},
 'filled_marker_max_projection_radius_mm': 7.5,
 'focal_length': 0.92,
 'fold_flatten_fade_mm': 28.0,
 'fold_flatten_strength': 0.75,
 'left_azim': 180,
 'legend_fontsize': 8.0,
 'legend_title_fontsize': 9,
 'marker_edge_color': '#292929',
 'marker_edge_width': 0.35,
 'marker_size': 15,
 'max_site_extent_from_insula_mm': 30.0,
 'overlap_detect_distance_mm': 0.8,
 'overlap_offset_mm': 1.55,
 'overlap_tangent_neighborhood_mm': 5.0,
 'parcel_alpha': 1.0,
 'parcel_ambient': 0.78,
 'parcel_boundary_color': '#777E87',
 'parcel_boundary_linewidth': 0.7,
 'parcel_color_contrast': 1.18,
 'parcel_shading_strength': 0.22,
 'point_offset_mm': 0.0,
 'projection_type': 'persp',
 'region_legend_ncol': 8,
 'right_azim': 0,
 'save_fold_flattened_view': True,
 'show_category_legend': True,
 'side_title_fontsize': 11,
 'single_figsize': [8.5, 7.5],
 'status_colors': {'both': '#8C564B',
                   'both_prefer_gain': '#A66A50',
                   'both_prefer_loss': '#68483F',
                   'gain_only': '#2E9D55',
                   'loss_only': '#B9824A'},
 'title': 'Insular sites on fsLR inflated surface',
 'title_fontsize': 14,
 'tvalue_cmap': 'coolwarm',
 'tvalue_vlim': 12.5,
 'ventral_regions': ['ia2', 'ia3', 'id8', 'id9', 'id10'],
 'zoom_context_margin_mm': 5.0,
 'zoom_include_projected_sites': True,
 'zoom_min_padding_mm': 5.0,
 'zoom_padding_fraction': 0.1,
 'zoom_to_insula_only': True}


def surfaces(atlas, assets):
    meshes, lookup = {}, {}
    for side, letter in (("left", "L"), ("right", "R")):
        registration = np.loadtxt(assets / "regfusion" / f"tpl-MNI152_space-fsLR_den-32k_hemi-{letter}_regfusion.txt")
        surface = nib.load(assets / "fsLR" / f"tpl-fsLR_den-32k_hemi-{letter}_inflated.surf.gii")
        vertices = surface.agg_data("NIFTI_INTENT_POINTSET")
        meshes[side] = (vertices, surface.agg_data("NIFTI_INTENT_TRIANGLE"))
        mask = np.flatnonzero((getattr(atlas, side) > 0) & np.isfinite(registration).all(axis=1))
        lookup[side] = (mask, cKDTree(registration[mask]))
    return meshes, lookup


def register(sites, meshes, lookup):
    output = sites[np.isfinite(sites[list("xyz")]).all(axis=1)].copy()
    output["hemisphere"] = np.where(output.x < 0, "left", "right")
    output["surface_vertex"] = -1
    groups = {"dorsal": "Dorsale", "ventral": "Ventrale", "posterior": "Postérieure"}
    output["insula_dv_group"] = output["position"].map(groups)
    output["projection_method"] = "nearest_julich_vertex_in_registered_mni"
    for side, (mask, tree) in lookup.items():
        selected = output["hemisphere"].eq(side)
        distance, index = tree.query(output.loc[selected, list("xyz")])
        chosen = mask[index]
        output.loc[selected, "surface_vertex"] = chosen
        output.loc[selected, "projection_distance_mni_mm"] = distance
        for column, axis in enumerate("xyz"):
            output.loc[selected, f"surface_{axis}"] = meshes[side][0][chosen, column]
    return output


def surface_setup(options, assets):
    asset = Path(__file__).with_name("julich_insula_labels_fslr_32k.npz")
    with np.load(asset) as saved:
        atlas = SimpleNamespace(left=saved["left"].copy(), right=saved["right"].copy())
        metadata = SimpleNamespace(**{key: {int(k): val for k, val in json.loads(saved[name].item()).items()}
                                     for key, name in (("region_names", "label_names"), ("region_colors", "label_colors"))})
    meshes, lookup = surfaces(atlas, assets)
    style = SURFACE_STYLE.copy()
    style.update(status_colors=COLORS, tvalue_vlim=options["t_limit"], dpi=175, marker_size=31,
                 zoom_include_projected_sites=True)
    plotting.STATUS_ORDER = tuple(dict.fromkeys((*plotting.STATUS_ORDER, "neither")))
    return atlas, metadata, meshes, lookup, style
