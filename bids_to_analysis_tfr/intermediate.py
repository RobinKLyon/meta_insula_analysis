"""7. Export trial/site measurements from the TFRs and SEEGMA fits."""

import json

import h5py
import numpy as np
import pandas as pd

from .cache import analysis_signature, cached_analysis
from .common import write_json, write_table
from .spectral_features import BAND_POWER, FIT_COLUMNS, band_power_source, intermediate_measures, spectral_model
from src.power import get_baselined_data, integrate_trial_bands
from src.task_config import outcome_labels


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


def integrate_recording(path, selected, settings, measures, spectral_columns, integrate_tfr):
    with h5py.File(path) as data:
        identifiers = data["site_id"].asstr()[:]
        indexes = np.flatnonzero(np.isin(identifiers, sorted(selected)))
        if not len(indexes):
            return pd.DataFrame()
        bands_requested = settings["bands"] if integrate_tfr else {}
        if bands_requested:
            times, frequencies = data["time"][:], data["frequency"][:]
            mask = check_ranges(times, frequencies, {**settings, "bands": bands_requested})
            unit = data.attrs["power_unit"]
        if spectral_columns:
            spectral = data.get("specparam")
            if spectral is None or set(spectral_columns.values()) - spectral.keys():
                raise ValueError(f"Spectral measurements missing in {path}. Run without --from-derivatives to fit them.")
        code = data["outcome_code"]
        codes = code.asstr()[:] if h5py.check_string_dtype(code.dtype) else code[:]
        n_trials = len(data["trial_id"])
        sites = identifiers[indexes]
        frames = []
        for first in range(0, n_trials, 24):
            block = slice(first, first + 24)
            values = {}
            if bands_requested:
                power = data["power"][block]
                if len(indexes) != len(identifiers):
                    power = power[:, indexes]
                cube = power.transpose(0, 3, 2, 1)
                values = integrate_trial_bands(
                    cube, times, frequencies, bands_requested, mask,
                    settings["baseline"], settings["baseline_tmin"], settings["baseline_tmax"],
                    linear_ratio_from_db=unit.startswith("dB"),
                )
                # Exclude bands whose full requested range was outside the recording bandwidth.
                if frequencies[-1] > data.attrs["native_sampling_frequency"] / 2:
                    for band, (_, high) in bands_requested.items():
                        if high >= data.attrs["native_sampling_frequency"] / 2:
                            values[band][:] = np.nan
            numbers = data["outcome"][block]
            values.update({column: spectral[field][block, indexes] for column, field in spectral_columns.items()})
            frame = pd.DataFrame({
                "participant_id": data.attrs["participant_id"],
                "site_id": np.tile(sites, len(numbers)),
                "trial_id": np.repeat(data["trial_id"].asstr()[block], len(sites)),
                "sample": np.repeat(data["sample"][block], len(sites)),
                "outcome": np.repeat(numbers, len(sites)),
                "outcome_code": np.repeat(codes[block], len(sites)),
                **{name: values[name].ravel() for name in (*measures, *FIT_COLUMNS) if name in values},
            })
            frames.append(frame if spectral_columns else frame.dropna(subset=measures, how="all"))
    return pd.concat(frames, ignore_index=True)


def make_intermediate(paths, selected, config, root):
    folder = config["paths"].get("intermediate_data") or root / "intermediate_data"
    signature = analysis_signature({
        "stage": "intermediate", "integration": list(config["integration"]["bands"].items()),
        "settings": config["integration"], "measures": config.get("intermediate", {}),
        "selection": selected.to_csv(index=False), "task": config["task"],
        "events": config["task_definition"]["events"], "task_config": config["task_config"],
        "power_db": config["tfr"]["power_db"], "recordings": paths,
    }, paths, "bids_to_analysis_tfr")
    with cached_analysis(folder, "intermediate", signature,
                         outputs=("trials.tsv.gz", "sites.tsv", "counts.tsv", "metadata.json")) as pending:
        if pending:
            _make_intermediate(paths, selected, config, root, folder, signature)


def _make_intermediate(paths, selected, config, root, folder, signature):
    settings = config["integration"]
    task = config["task_definition"]
    outcomes = outcome_labels(task)
    measures = intermediate_measures(config)
    model = spectral_model(config)
    requested = config.get("intermediate", {}).get("measures", [BAND_POWER])
    band_source = band_power_source(config) if BAND_POWER in requested else None
    spectral_columns = {name: name for name in requested if name != BAND_POWER}
    if model:
        spectral_columns.update({name: name for name in FIT_COLUMNS})
    if band_source == "seegma":
        spectral_columns.update({name: f"periodic_{name}" for name in settings["bands"]})
    cohort = set(selected["site_id"])
    parts = []
    for path in paths:
        frame = integrate_recording(path, cohort, settings, measures, spectral_columns, band_source == "tfr")
        if not frame.empty:
            parts.append(frame)
    if not parts:
        raise ValueError("No trial/site observations are available for the requested intermediate measures")
    trials = pd.concat(parts, ignore_index=True)
    if trials.duplicated(["site_id", "trial_id"]).any():
        raise ValueError("Duplicate trial/site observations in the TFR derivatives")
    columns = ["method", "region", "site_id", "participant_id", "positive", "negative", "X", "Y", "Z",
               "coordinate_source", "bids_localization_source", "label_source", "anchor_contact", "roi_excel_region", "excel_region",
               "bipole_region", "bipole_status", "bipole_label", "positive_status", "negative_status"]
    sites = selected[columns].copy()
    measured = trials.dropna(subset=measures, how="all")
    sites["has_intermediate"] = sites["site_id"].isin(measured["site_id"])
    counts = []
    for (method, region), group in sites.groupby(["method", "region"], sort=False):
        included = measured.loc[measured["site_id"].isin(group["site_id"])]
        counts.append(dict(
            method=method, region=region, selected_sites=len(group),
            tested_sites=included["site_id"].nunique(), patients=included["participant_id"].nunique(),
            unique_trials=included["trial_id"].nunique(), observations=len(included),
            **{label: included.loc[included["outcome"].eq(code), "trial_id"].nunique()
               for code, label in outcomes.items()},
        ))
    write_table(folder / "trials.tsv.gz", trials)
    write_table(folder / "sites.tsv", sites)
    write_table(folder / "counts.tsv", pd.DataFrame(counts))
    metadata = {
        "signature": signature,
        "feature": "trial_measures" if model else "tfr_band_integral",
        "task": config["task"], "task_events": task["events"], "task_config": config["task_config"],
        "integration": settings, "outcomes": outcomes, "measures": measures, "band_power_source": band_source,
        "power_unit": "dB re 1 µV²" if config["tfr"]["power_db"] else "V²",
        "sources": [path.relative_to(root).as_posix() for path in paths],
        "total_unique_trials": trials["trial_id"].nunique(),
        "total_unique_sites": trials["site_id"].nunique(), "observations": len(trials),
    }
    if model:
        backends = set()
        for path in paths:
            with h5py.File(path) as source:
                backends.add(source["specparam"].attrs["backend"])
        metadata["specparam"] = {**model, "backends": [json.loads(entry) for entry in sorted(backends)],
                                 "fit_ok": int(trials["specparam_fit_ok"].sum()), "fits": len(trials),
                                 "spectrum_unit": "V²/Hz", "montage": "bipolar",
                                 "periodic_measure": "sum of fitted peak heights in log10 power, grouped by centre frequency"}
    write_json(folder / "metadata.json", metadata)
    print(f"Intermediate: {trials['trial_id'].nunique()} distinct events, "
          f"{trials['site_id'].nunique()} sites, {len(trials)} site/trial rows", flush=True)
