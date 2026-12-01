"""7. Integrate the shared TFRs by band and export trial/site intermediate tables."""

import h5py
import numpy as np
import pandas as pd

from .common import OUTCOMES, write_json, write_table
from src.power import get_baselined_data, integrate_trial_bands


def corrected_power(values, times, settings, unit):
    """Apply the same baseline as the integrated trials to trial × frequency × time."""
    use = values[:, None].transpose(0, 3, 2, 1)
    baseline = settings["baseline"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if baseline in {"div", "log_div"} and unit.startswith("dB"):
            use = np.power(10.0, use / 10.0)
        use = get_baselined_data(use, times, settings["baseline_tmin"], settings["baseline_tmax"], baseline)
    return use[:, :, :, 0].transpose(0, 2, 1)


def check_ranges(times, frequencies, settings):
    if not times[0] <= settings["tmin"] < settings["tmax"] <= times[-1]:
        raise ValueError("Integration window must be inside the saved TFR grid")
    mask = (times >= settings["tmin"]) & (times <= settings["tmax"])
    if mask.sum() < 2:
        raise ValueError("The integration window must include at least two TFR time points")
    if settings["baseline"] != "raw":
        lower, upper = settings["baseline_tmin"], settings["baseline_tmax"]
        if not times[0] <= lower < upper <= times[-1] or ((times >= lower) & (times < upper)).sum() < 2:
            raise ValueError("Baseline requires at least two time points within the saved TFR grid")
    for band, (low, high) in settings["bands"].items():
        if not frequencies[0] <= low < high <= frequencies[-1] or ((frequencies >= low) & (frequencies <= high)).sum() < 2:
            raise ValueError(f"Integration band {band} must be covered by at least two TFR frequency bins")
    return mask


def integrate_recording(path, selected, settings):
    with h5py.File(path) as data:
        identifiers = data["site_id"].asstr()[:]
        indexes = np.flatnonzero(np.isin(identifiers, sorted(selected)))
        if not len(indexes):
            return pd.DataFrame()
        times, frequencies = data["time"][:], data["frequency"][:]
        mask = check_ranges(times, frequencies, settings)
        unit = data.attrs["power_unit"]
        n_trials = len(data["trial_id"])
        sites = identifiers[indexes]
        frames = []
        for first in range(0, n_trials, 24):
            block = slice(first, first + 24)
            power = data["power"][block]
            if len(indexes) != len(identifiers):
                power = power[:, indexes]
            cube = power.transpose(0, 3, 2, 1)
            bands = integrate_trial_bands(
                cube, times, frequencies, settings["bands"], mask,
                settings["baseline"], settings["baseline_tmin"], settings["baseline_tmax"],
                linear_ratio_from_db=unit.startswith("dB"),
            )
            numbers = data["outcome"][block]
            # Exclude bands whose full requested range was outside the recording bandwidth.
            if frequencies[-1] > data.attrs["native_sampling_frequency"] / 2:
                for band, (_, high) in settings["bands"].items():
                    if high >= data.attrs["native_sampling_frequency"] / 2:
                        bands[band][:] = np.nan
            frame = pd.DataFrame({
                "participant_id": data.attrs["participant_id"],
                "site_id": np.tile(sites, len(numbers)),
                "trial_id": np.repeat(data["trial_id"].asstr()[block], len(sites)),
                "sample": np.repeat(data["sample"][block], len(sites)),
                "outcome": np.repeat(numbers, len(sites)),
                "outcome_code": np.repeat(data["outcome_code"][block], len(sites)),
                **{band: values.ravel() for band, values in bands.items()},
            })
            frames.append(frame.dropna(subset=list(bands), how="all"))
    return pd.concat(frames, ignore_index=True)


def make_intermediate(paths, selected, config, root):
    settings = config["integration"]
    folder = root / "intermediate_data"
    cohort = set(selected["site_id"])
    parts = []
    for path in paths:
        frame = integrate_recording(path, cohort, settings)
        if not frame.empty:
            parts.append(frame)
    if not parts:
        raise ValueError("No trial has finite band integrals")
    trials = pd.concat(parts, ignore_index=True)
    if trials.duplicated(["site_id", "trial_id"]).any():
        raise ValueError("Duplicate trial/site observations in the TFR derivatives")
    columns = ["method", "region", "site_id", "participant_id", "positive", "negative", "X", "Y", "Z",
               "coordinate_source", "bids_localization_source", "label_source", "anchor_contact", "roi_excel_region", "excel_region",
               "bipole_region", "bipole_status", "bipole_label", "positive_status", "negative_status"]
    sites = selected[columns].copy()
    sites["has_intermediate"] = sites["site_id"].isin(trials["site_id"])
    counts = []
    for (method, region), group in sites.groupby(["method", "region"], sort=False):
        included = trials.loc[trials["site_id"].isin(group["site_id"])]
        counts.append(dict(
            method=method, region=region, selected_sites=len(group),
            tested_sites=included["site_id"].nunique(), patients=included["participant_id"].nunique(),
            unique_trials=included["trial_id"].nunique(), observations=len(included),
            **{label: included.loc[included["outcome"].eq(code), "trial_id"].nunique()
               for code, label in OUTCOMES.items()},
        ))
    write_table(folder / "trials.tsv.gz", trials)
    write_table(folder / "sites.tsv", sites)
    write_table(folder / "counts.tsv", pd.DataFrame(counts))
    write_json(folder / "metadata.json", {
        "feature": "tfr_band_integral", "integration": settings, "outcomes": OUTCOMES,
        "power_unit": "dB re 1 µV²" if config["tfr"]["power_db"] else "V²",
        "sources": [path.relative_to(root).as_posix() for path in paths],
        "total_unique_trials": trials["trial_id"].nunique(),
        "total_unique_sites": trials["site_id"].nunique(), "observations": len(trials),
    })
    print(f"Intermediate: {trials['trial_id'].nunique()} distinct events, "
          f"{trials['site_id'].nunique()} sites, {len(trials)} site/trial rows", flush=True)
