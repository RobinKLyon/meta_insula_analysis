"""Render whole-task aperiodic exponents on the insula surfaces."""

import argparse
from pathlib import Path
import sys

from bids_to_analysis_tfr.common import DEFAULT_CONFIG, atomic_target, derivative_root, load_config, read_table, write_table


def render(config):
    paths = config["paths"]
    sys.path.insert(0, str(paths["insula_plotter"]))
    from insula_plotter.plotting import _colorbar_norm, _make_bilateral_panel_figure
    from src.insula_surface import register, surface_setup

    output = paths["output"]
    fits = read_table(output / "fits_sites.tsv")
    sites = fits.loc[fits["fit_ok"]].rename(columns={**dict(zip("XYZ", "xyz")), "region": "position"})
    root = derivative_root(paths["bids"], config["task"])
    regions = read_table(root / "selected_sites.tsv", usecols=["site_id", "method", "bipole_area"])
    parcels = regions.loc[regions["method"].eq(config["analysis"]["method"]), ["site_id", "bipole_area"]]
    sites = sites.merge(parcels.rename(columns={"bipole_area": "insula_area_for_dv"}),
                        on="site_id", validate="one_to_one")
    sites = sites.assign(label=sites["site_id"], colorbar_plot_values=sites["aperiodic_exponent"],
                         status="", color="#4a4a4a")
    atlas, metadata, meshes, lookup, style = surface_setup({"t_limit": 13}, paths["surface_assets"])
    projected = register(sites, meshes, lookup)
    style.update(title=f"{config['task']} · Exposant apériodique sur l’ensemble de la tâche",
                 colorbar_plot_values={"title": "Exposant apériodique", "cmap": "viridis"},
                 side_title_fontsize=10)
    if projected.empty:
        raise ValueError("No valid exponent has insular coordinates")
    with atomic_target(output / "carte_exposant_insula.png") as temporary:
        _make_bilateral_panel_figure(temporary.parent, meshes, atlas, projected, metadata, style,
                                     "region_labels", temporary.name, site_color_mode="t_value",
                                     tvalue_norm=_colorbar_norm(projected, style))
    write_table(output / "carte_exposant_sites.tsv", projected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    render(load_config(parser.parse_args().config, use_profiles=False))
