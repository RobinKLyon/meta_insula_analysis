"""Render historical MNI site exports and merged insula comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from bids_to_analysis_tfr.common import atomic_target, load_config, read_table, stage_log, write_csv, write_json
from src.parameters import BAND_DISPLAY_NAMES

from .comparisons import DISAGREEMENTS, METHOD_LABELS


def montage(images, target, columns=3):
    """Assemble already-rendered results for side-by-side comparison."""
    tiles = []
    for label, path in images:
        with Image.open(path) as original:
            tile = original.convert("RGB")
            tile.thumbnail((990, 690), Image.Resampling.LANCZOS)
            tiles.append((label, tile))
    if len(tiles) < 2:
        return
    width = max(tile.width for _, tile in tiles)
    heading = 28 if any(label for label, _ in tiles) else 0
    height = max(tile.height for _, tile in tiles) + heading
    columns = min(columns, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, tile) in enumerate(tiles):
        x, y = index % columns * width, index // columns * height
        if label:
            draw.text((x + 12, y + 6), label, fill="black")
        canvas.paste(tile, (x + (width - tile.width) // 2, y + heading))
    with atomic_target(target) as temporary:
        canvas.save(temporary)


def render_map(output, data, setup, style, *, t_value=False):
    from src import surface_plot

    if data.empty:
        return False
    atlas, metadata, meshes, _ = setup
    mode = "t_value" if t_value else "input_color"
    with atomic_target(output) as temporary:
        surface_plot._make_bilateral_panel_figure(
            temporary.parent, meshes, atlas, data, metadata, style, "region_labels", temporary.name,
            combined=True, site_color_mode=mode, tvalue_norm=surface_plot._tvalue_norm(data, style) if t_value else None,
        )
    return True


def legacy_site_csv(path, data):
    """Keep the historical seven-field export and its category-specific median."""
    category = data["status"]
    gain, loss = data["median_gain_plus1_minus_zero"], data["median_loss_minus1_minus_zero"]
    export = data[["site_id", "contact", "x", "y", "z", "color"]].rename(
        columns={"contact": "label", **{axis: axis.upper() for axis in "xyz"}}
    )
    export["t_value"] = np.select(
        [category.isin(["gain_only", "both_prefer_gain"]), category.isin(["loss_only", "both_prefer_loss"]),
         category.eq("both")],
        [gain, loss, (gain + loss) / 2], default=np.nan,
    )
    write_csv(path, export)


def render_method(target, method, cohort, responses, config, disagreements, bands):
    from src.insula_surface import COLORS, register, surface_setup

    options = config["insula"]
    task = config["task_definition"]
    map_contrast = task["contrasts"].get(task.get("map_contrast"))
    destination = target / method
    output = destination / "fig/summary/mni_sites"
    reduced = target / "comparisons/desaccords"
    full_maps, disagree_maps = {}, {}
    with stage_log(destination / "logs" / "08_insula.log", options):
        atlas, metadata, meshes, lookup, style = surface_setup(options, config["paths"]["surface_assets"])
        setup = (atlas, metadata, meshes, lookup)
        style["status_colors"] = COLORS
        selected = cohort.rename(columns={**{axis: axis.lower() for axis in "XYZ"}, "region": "position",
                                         "participant_id": "patient"})
        selected["contact"] = selected["positive"] + "–" + selected["negative"]
        selected["label"] = selected["patient"] + " " + selected["contact"]
        projected = register(selected, meshes, lookup)
        write_csv(destination / "data/insula/insula_coordinates.csv", projected)
        write_json(destination / "data/insula/config.json", {
            **options, "style": style, "surface_assets": config["paths"]["surface_assets"],
            "projection": "nearest_julich_vertex_in_registered_mni", "view": "merged", "asset": "fsLR-32k",
            "t_value_contrast": map_contrast["outcomes"] if map_contrast else None,
            "legacy_csv_t_value": "category-specific median contrast",
        })
        merged = projected.merge(responses, on="site_id", how="inner", validate="one_to_many")
        for band in bands:
            frame = merged.loc[merged["band"].eq(band)]
            measure_label = BAND_DISPLAY_NAMES.get(band, band)
            if task.get("response_categories") and "response" in options["colors"]:
                for sign in options["signs"]:
                    data = frame.loc[frame["available"]].copy()
                    if data.empty:
                        continue
                    data["status"] = data[f"{sign}_category"].replace({"both_equal": "both"})
                    data["color"] = data["status"].map(COLORS)
                    legacy_site_csv(destination / "insula_plot" / band / f"gain_loss_site_responses_{sign}.csv", data)
                    csv_path = destination / "data/gain_loss_responses/mni_site_csv" / f"{band}_{sign}.csv"
                    write_csv(csv_path, data)
                    direction = "positives" if sign == "positive" else "négatives"
                    color_style = {**style, "title": f"{METHOD_LABELS[method]} · {measure_label} · réponses {direction}"}
                    for include in sorted(options["include_neither"], reverse=True):
                        use = data if include else data.loc[data["status"].ne("neither")]
                        folder = "with_neither" if include else "without_neither"
                        path = output / sign / folder / f"{band}_mni_sites.png"
                        if render_map(path, use, setup, color_style):
                            full_maps.setdefault((band, f"response_{sign}"), path)
                    subset = data.loc[data["site_id"].isin(disagreements)]
                    if not subset.empty:
                        path = reduced / "fig" / f"{method}_{band}_{sign}.png"
                        title = {**color_style, "title": color_style["title"] + " · désaccords"}
                        if render_map(path, subset, setup, title):
                            disagree_maps[(band, sign)] = path
                            write_csv(reduced / "data" / f"{method}_{band}_{sign}.csv", subset)
            if map_contrast and "t_value" in options["colors"]:
                t_column = f"{map_contrast['response_key']}_t"
                data = frame.loc[frame[t_column].notna()].copy()
                data["status"], data["color"], data["t_value"] = "neither", COLORS["neither"], data[t_column]
                t_style = {**style, "title": f"{METHOD_LABELS[method]} · {measure_label} · Welch {map_contrast['label']}"}
                path = output / "t_value" / f"{band}_mni_sites.png"
                if render_map(path, data, setup, t_style, t_value=True):
                    full_maps[(band, "t_value")] = path
        print(f"{len(full_maps)} maps for comparisons, {len(disagree_maps)} disagreement panels")
    return method, full_maps, disagree_maps


def render(target, config, sites, responses):
    options = config["insula"]
    bands = responses["band"].drop_duplicates().tolist() if options["bands"] == "all" else options["bands"]
    if missing := set(bands) - set(responses["band"]):
        raise ValueError(f"Insula bands unavailable: {sorted(missing)}")
    settings = config["comparisons"]
    selected_bands = bands if settings["insula_bands"] == "all" else settings["insula_bands"]
    disagreements = {}
    if settings["enabled"] and settings["disagreement_maps"]:
        path = target / "comparisons/desaccords" / DISAGREEMENTS
        audit = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        for method in config["methods"]:
            choose = ((audit["method_a"].eq(method) & audit["position_a"].notna()) |
                      (audit["method_b"].eq(method) & audit["position_b"].notna()))
            disagreements[method] = set(audit.loc[choose, "site_id"])
    with ProcessPoolExecutor(max_workers=options["workers"]) as pool:
        pending = [
            pool.submit(render_method, target, method, cohort, responses, config, disagreements.get(method, set()), bands)
            for method, cohort in sites.groupby("method", sort=False)
        ]
        done = [job.result() for job in pending]
    if settings["enabled"]:
        for band in selected_bands:
            modes = {mode for _, maps, _ in done for b, mode in maps if b == band}
            for mode in sorted(modes):
                images = [("", maps[(band, mode)]) for _, maps, _ in done if (band, mode) in maps]
                montage(images, target / "comparisons/fig/insula" / f"insula_{band}_{mode}.png")
            for sign in options["signs"]:
                images = [("", maps[(band, sign)]) for _, _, maps in done if (band, sign) in maps]
                montage(images, target / "comparisons/desaccords" / f"comparaison_{band}_{sign}.png")
    print("Merged insula maps and comparisons written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("intermediate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile")
    args = parser.parse_args()
    settings = load_config(args.config, args.profile)
    sites = read_table(args.intermediate / "sites.tsv")
    sites = sites.loc[sites["method"].isin(settings["methods"])]
    render(args.output, settings, sites, read_table(args.output / "site_responses.tsv"))
