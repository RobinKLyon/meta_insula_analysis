"""3. Assign the strongest Jülich-Brain region to sites and their contacts."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .common import PROJECT, load_config, read_table, write_table


def atlas_labels(xyz, options):
    import siibra

    space = options["space"]
    print(f"Jülich: {len(xyz)} distinct MNI points in {space}", flush=True)
    with siibra.QUIET:
        atlas = siibra.get_map(parcellation=options["atlas"], space=space, maptype="statistical")
        assignments = atlas.assign(siibra.PointCloud(xyz, space=space))
    labels = np.full(len(xyz), "", dtype=object)
    if assignments is not None and not assignments.empty:
        first = (assignments.dropna(subset=["map value"]).sort_values("map value", ascending=False, kind="stable")
                 .drop_duplicates("input structure"))
        labels[first["input structure"].to_numpy(int)] = first["region"].map(
            lambda region: str(getattr(region, "name", None) or region)
        )
    return labels


def point_labels(coordinates, config):
    prefixes = (("bipole", ""), ("positive", "positive_"), ("negative", "negative_"))
    columns = ["atlas_X", "atlas_Y", "atlas_Z"]
    stacks = []
    for pole, prefix in prefixes:
        rows = coordinates[["site_id", *[prefix + axis for axis in "XYZ"]]].copy()
        rows.columns = ["site_id", *columns]
        rows["pole"] = pole
        rows["Julich_region_1"] = coordinates[f"{pole}_exported_region"].fillna("")
        rows["label_source"] = np.where(rows["Julich_region_1"].ne(""), "bids_export", "")
        stacks.append(rows)
    points = pd.concat(stacks, ignore_index=True)
    xyz = points[columns].to_numpy(float)
    use = np.isfinite(xyz).all(axis=1) & points["Julich_region_1"].eq("").to_numpy()
    unique = points.loc[use, columns].drop_duplicates().reset_index(drop=True)
    if not unique.empty:
        unique["Julich_region_1"] = atlas_labels(unique.to_numpy(float), config["selection"]["parcellation"])
        lookup = unique.set_index(columns)["Julich_region_1"]
        points.loc[use, "Julich_region_1"] = lookup.reindex(
            pd.MultiIndex.from_frame(points.loc[use, columns])
        ).to_numpy()
        points.loc[use & points["Julich_region_1"].ne(""), "label_source"] = "julich_atlas"
    pattern = r"\b(i[adg]\d+)\b"
    points["area"] = points["Julich_region_1"].str.replace("_", " ").str.extract(
        pattern, flags=re.IGNORECASE, expand=False
    ).str.casefold().fillna("")
    labels = {area.casefold(): region for region, areas in config["selection"]["regions"].items() for area in areas}
    points["region"] = points["area"].map(labels).fillna("")
    insula = points["area"].ne("") | points["Julich_region_1"].str.contains("insula", case=False)
    points["status"] = np.select(
        [points["region"].ne(""), insula, points["Julich_region_1"].ne("")],
        ["insula", "insula_unmapped", "outside"], default="unassigned",
    )
    result = coordinates.copy()
    for pole, _ in prefixes:
        frame = points[points["pole"].eq(pole)].set_index("site_id")
        for source, label in (("status", "status"), ("region", "region"), ("area", "area"),
                              ("Julich_region_1", "label"), ("label_source", "label_source")):
            result[f"{pole}_{label}"] = frame[source].reindex(result["site_id"]).to_numpy()
    return result


def assign(coordinates, config, config_path):
    interpreter = config["paths"].get("atlas_python") or sys.executable
    with TemporaryDirectory(prefix="pblt-atlas-") as folder:
        source = Path(folder) / "positions.tsv"
        result = Path(folder) / "labels.tsv"
        write_table(source, coordinates)
        profile_args = ["--profile", config["profile"]] if "profile" in config else []
        subprocess.run([str(interpreter), "-B", "-m", "bids_to_analysis_tfr.parcellation",
                        str(config_path), str(source), str(result), *profile_args], cwd=PROJECT, check=True)
        return read_table(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile")
    args = parser.parse_args()
    write_table(args.output, point_labels(read_table(args.coordinates), load_config(args.config, args.profile)))
