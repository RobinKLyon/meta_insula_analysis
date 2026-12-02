"""Read shared spectral derivatives once for the two historical temporal analyses."""

from collections import defaultdict

import h5py
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from bids_to_analysis_tfr.common import stage_log
from bids_to_analysis_tfr.intermediate import corrected_power
from src.category_traces import event_t_values, render_traces
from src.power import integrate_frequency
from src.temporal_categories import classify_window_rows, compare, render_temporal


def time_windows(settings):
    start, stop = settings["window_start"], settings["window_end"]
    step, size, count = settings["step"], settings["interval_size"], settings["n_points"]
    if stop <= start or min(size, step) <= 0 or settings["smooth_window"] < 1 or count is not None and count < 1:
        raise ValueError("Invalid temporal window, step, point count or smoothing")
    interval_starts = (np.linspace(start, stop - size, count) if count is not None
                       else np.arange(start, stop - size / 2, step))
    cumulative_ends = (np.linspace(0, stop, count + 1)[1:] if count is not None
                       else np.arange(step, stop + step / 2, step))
    windows = []
    if settings["mode"] in {"interval", "both"}:
        windows.extend(("interval", lo, lo + size) for lo in interval_starts if lo + size <= stop + 1e-9)
    if settings["mode"] in {"cumulative", "both"}:
        windows.extend(("cumulative_0_to_tmax", 0, hi) for hi in cumulative_ends if 0 < hi <= stop + 1e-9)
    return windows


def spectral_sites(paths, users, integration, bands):
    per_patient = defaultdict(list)
    with h5py.File(paths[0]) as first:
        times, frequencies = first["time"][:], first["frequency"][:]
    for path in paths:
        with h5py.File(path) as source:
            per_patient[source.attrs["participant_id"]].append(path)
    for patient, files in per_patient.items():
        sites = users.get(patient, ())
        if not sites:
            continue
        runs = []
        for path in files:
            with h5py.File(path) as source:
                if not np.array_equal(source["time"][:], times) or not np.array_equal(source["frequency"][:], frequencies):
                    raise ValueError(f"Spectral axes are inconsistent in {path}")
                names = {site: idx for idx, site in enumerate(source["site_id"].asstr()[:])}
                runs.append((source["power"][:], names, source["outcome"][:], source.attrs["power_unit"]))
        for site in sites:
            chunks = [(power[:, names[site]], outcomes, unit) for power, names, outcomes, unit in runs if site in names]
            if chunks:
                power = np.concatenate([array for array, _, _ in chunks])
                outcomes = np.concatenate([values for _, values, _ in chunks])
                corrected = corrected_power(power, times, integration, chunks[0][2]).transpose(0, 2, 1)[..., None]
                bands_by_site = integrate_frequency(corrected, frequencies, bands)
                yield site, times, outcomes, {band: value[:, :, 0] for band, value in bands_by_site.items()}


def window_row(site, band, trials, outcomes, times, spec, comparisons):
    mode, start, end = spec
    mask = (times >= start) & (times <= end)
    if mask.sum() < 2:
        return None
    integral = trapezoid(trials[:, mask], times[mask], axis=1)
    codes = {code for pair in comparisons.values() for code in pair}
    values = {code: integral[(outcomes == code) & np.isfinite(integral)] for code in codes}
    tests = {role: compare(values, *pair) for role, pair in comparisons.items()}
    if not any(np.isfinite(p_value) for _, p_value in tests.values()):
        return None
    return dict(site_id=site, band=band, window_start=start, window_end=end, window_mode=mode,
                interval_size=end-start, n_timepoints=int(mask.sum()),
                **{f"{role}_difference": difference for role, (difference, _) in tests.items()},
                **{f"p_raw_{role}": p_value for role, (_, p_value) in tests.items()})


def requested_bands(section, integration):
    bands = list(integration["bands"]) if section["bands"] == "all" else section["bands"]
    if not bands or set(bands) - integration["bands"].keys():
        raise ValueError(f"Requested bands are missing from the intermediate data: {bands}")
    return bands


def temporal_analyses(target, paths, sites, responses, integration, settings):
    task = settings["task_definition"]
    categories = task["response_categories"]
    comparisons = {role: task["contrasts"][categories[role]]["outcomes"] for role in ("gain", "loss", "overall")}
    trace_reference = categories["trace_reference"]
    trace_events = dict(zip(categories["trace_labels"], (comparisons[role][0] for role in ("gain", "loss"))))
    temporal = {**settings["temporal_response_categories"], "alpha": settings["alpha"]}
    category = settings["tfr_power_by_response_category"]
    temporal_bands = requested_bands(temporal, integration) if temporal["enabled"] else []
    category_bands = requested_bands(category, integration) if category["enabled"] else []
    bands = {band: bounds for band, bounds in integration["bands"].items()
             if band in temporal_bands or band in category_bands}
    windows = time_windows(temporal) if temporal_bands else []
    users = sites.groupby("patient")["site_id"].unique().map(tuple).to_dict()
    measurements, traces = [], {}
    with stage_log(target / "logs" / "06_07_spectral_read.log", {
        "temporal": temporal, "category": category, "bands": bands, "baseline": integration,
    }):
        for site, times, outcomes, values in spectral_sites(paths, users, integration, bands):
            for band in temporal_bands:
                for spec in windows:
                    row = window_row(site, band, values[band], outcomes, times, spec, comparisons)
                    if row is not None:
                        measurements.append(row)
            if category_bands:
                mask = (times >= category["tmin"]) & (times <= category["tmax"])
                if mask.sum() < 2:
                    raise ValueError("Too few TFR time points for the response-category plots")
                for band in category_bands:
                    events = {code: event_t_values(values[band][:, mask], outcomes, code, trace_reference)
                              for code in trace_events.values()}
                    traces[(site, band)] = {"times": times[mask], "by_event": events}
        print(f"{len(measurements)} site × band × window tests, {len(traces)} site × band traces")
    for method, cohort in sites.groupby("method", sort=False):
        destination = target / method
        identity = cohort[["site_id", "patient", "contact_index", "position"]]
        if measurements:
            with stage_log(destination / "logs" / "06_temporal_response_categories.log", temporal):
                rows = pd.DataFrame(measurements).merge(identity, on="site_id", validate="many_to_one")
                regions = [region for region in temporal["regions"] if region in set(identity["position"])]
                result = classify_window_rows(rows.loc[rows["position"].isin(regions)], settings["alpha"])
                render_temporal(destination, result, temporal, temporal_bands, regions)
        if traces:
            with stage_log(destination / "logs" / "07_tfr_power_by_response_category.log", category):
                regions = [region for region in category["regions"] if region in set(identity["position"])]
                labels = identity.merge(responses, on="site_id", validate="one_to_many")
                found = []
                for row in labels.loc[labels["available"] & labels["position"].isin(regions)].itertuples(index=False):
                    key = (row.site_id, row.band)
                    if key in traces:
                        found.append({"site_id": row.site_id, "band": row.band, "position": row.position,
                                      "positive": row.positive_category, "negative": row.negative_category,
                                      **traces[key]})
                render_traces(destination, found, category, integration, category_bands, regions,
                              trace_events, trace_reference)
