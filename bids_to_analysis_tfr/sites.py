"""4. Select anatomical cohorts, keeping coordinates and labels for each method."""

import numpy as np
import pandas as pd

from .common import METHODS, write_table


def select(labelled, config, root):
    methods = config["selection"]["methods"]
    options = config["coordinates"]
    selections = []
    for method, regions in methods.items():
        if method not in METHODS:
            raise ValueError(f"Unknown site selection: {method}")
        frame = labelled.copy()
        frame["method"] = method
        frame["region"] = frame["excel_region"] if method == "excel" else frame["bipole_region"]
        frame["label_source"] = frame["roi_excel_dv_source"] if method == "excel" else frame["bipole_label_source"]
        frame["anchor_contact"] = ""
        if method == "julich_contact" and options["use_insular_contact_for_mixed_bipoles"]:
            allowed_outside = {"outside"} if options["require_explicit_outside"] else {"outside", "unassigned"}
            for inside, other in (("positive", "negative"), ("negative", "positive")):
                axes = [f"{inside}_{axis}" for axis in "XYZ"]
                mask = (frame[f"{inside}_status"].eq("insula") & frame[f"{other}_status"].isin(allowed_outside)
                        & np.isfinite(frame[axes].to_numpy(float)).all(axis=1))
                frame.loc[mask, list("XYZ")] = frame.loc[mask, axes].to_numpy()
                frame.loc[mask, "coordinate_source"] = frame.loc[mask, f"{inside}_coordinate_source"]
                frame.loc[mask, "region"] = frame.loc[mask, f"{inside}_region"]
                frame.loc[mask, "label_source"] = frame.loc[mask, f"{inside}_label_source"]
                frame.loc[mask, "anchor_contact"] = frame.loc[mask, inside]
        frame["selected"] = frame["region"].isin(regions) & np.isfinite(frame[list("XYZ")]).all(axis=1)
        selections.append(frame)
    if not selections:
        raise ValueError("At least one site selection is required")
    sites = pd.concat(selections, ignore_index=True)
    task = config["task"]
    for subject, frame in sites.groupby("participant_id"):
        path = root / subject / "ieeg" / f"{subject}_task-{task}_desc-pbltbipoles_sites.tsv"
        write_table(path, frame)
    selected = sites.loc[sites["selected"]].reset_index(drop=True)
    if selected.empty:
        raise ValueError("No located SEEG site matches the requested regions")
    counts = selected.groupby("method").agg(sites=("site_id", "size"), patients=("participant_id", "nunique"))
    print(counts.to_string(), flush=True)
    return selected
