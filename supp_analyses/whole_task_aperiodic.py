"""Fit the pooled task spectrum of each site and test its association with response t values."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from statsmodels.api import OLS, add_constant
from statsmodels.stats.multitest import multipletests

from bids_to_analysis_tfr.bids_inputs import discover, open_raw
from bids_to_analysis_tfr.cache import analysis_signature, bids_inputs, cached_analysis, surface_inputs
from bids_to_analysis_tfr.common import (
    DEFAULT_CONFIG, PROJECT, REGIONS, derivative_root, load_config, read_table, write_json, write_table,
)
from bids_to_analysis_tfr.spectral_features import seegma_backend, spectral_model
from bids_to_analysis_tfr.tfr_analysis import plt, save_png
from src.parameters import format_band_label
from src.task_config import event_mapping, event_value


REGION_COLORS = {"dorsal": "#356b9b", "ventral": "#bb6034", "posterior": "#508568"}


def run_spectra(run, sites, model, event_column, starts, feedbacks, tail, library):
    """Use SEEGMA's Welch estimator independently on each continuous task run."""
    audit = {"run": run.key, "participant_id": run.subject, "sampling_frequency": run.fs,
             "sites": len(sites)}
    if model["fmax"] > run.fs / 2:
        return {**audit, "status": "above_native_nyquist"}, [], None, None
    events = read_table(run.input("events.tsv"))
    codes = events[event_column].map(event_value)
    onsets = pd.to_numeric(events["onset"], errors="coerce")
    first = onsets[codes.isin(starts)].min()
    last = onsets[codes.isin(feedbacks)].max()
    if not np.isfinite([first, last]).all() or last <= first:
        return {**audit, "status": "missing_task_bounds"}, [], None, None
    start = max(0, round(first * run.fs))
    stop = min(run.n_samples, round((last + tail) * run.fs))
    n_per_seg = round(model["segment_seconds"] * run.fs)
    if stop - start < n_per_seg:
        return {**audit, "status": "short_task_interval"}, [], None, None

    seegma_backend(library)
    from seegma.spectral import welch_psd
    from seegma.preprocess.ied import apply_montage

    pairs = [tuple(run.contacts[key] for key in run.pairs[site]) for site in sites]
    channels = list(dict.fromkeys(channel for pair in pairs for channel in pair))
    with open_raw(run.path) as raw:
        raw_data = raw.get_data(picks=channels, start=start, stop=stop)
    bipolar, _ = apply_montage(raw_data, channels, "bipolar", pairs)
    valid = np.isfinite(bipolar).all(axis=1) & (np.ptp(bipolar, axis=1) > 0)
    info = {**audit, "start_s": start / run.fs, "stop_s": stop / run.fs,
            "duration_s": (stop - start) / run.fs,
            "welch_segments": 1 + (stop - start - n_per_seg) // (n_per_seg - n_per_seg // 2),
            "valid_sites": int(valid.sum())}
    if not valid.any():
        return {**info, "status": "no_valid_signal"}, [], None, None
    psd, frequencies = welch_psd(bipolar[valid], run.fs, fmin=model["fmin"], fmax=model["fmax"],
                                 n_per_seg=n_per_seg)
    return {**info, "status": "ok"}, list(np.asarray(sites)[valid]), psd, frequencies


def pool_runs(config, model, sites):
    settings, paths = config["analysis"], config["paths"]
    feedbacks = set(event_mapping(config["task_definition"]))
    starts = {event_value(code) for code in settings["start_codes"]}
    selected = set(sites["site_id"])
    runs = discover(config, paths["output"])
    pooled, audits = {}, []
    frequencies = None
    with ProcessPoolExecutor(max_workers=settings["workers"]) as pool:
        jobs = [pool.submit(run_spectra, run, pairs, model, config["task_definition"]["events"]["column"],
                            starts, feedbacks, settings["seconds_after_last_feedback"],
                            paths.get("seegma"))
                for run in runs if (pairs := sorted(run.pairs.keys() & selected))]
        for job in jobs:
            audit, names, psd, grid = job.result()
            audits.append(audit)
            if not names:
                continue
            if frequencies is None:
                frequencies = grid
            elif not np.array_equal(frequencies, grid):
                raise ValueError("Use a segment length giving the same Welch frequency grid across sampling rates")
            weight = audit["welch_segments"]
            for site, spectrum in zip(names, psd):
                total = pooled.setdefault(site, {"sum_psd": np.zeros_like(spectrum), "welch_segments": 0,
                                                 "duration_s": 0.0, "runs": 0})
                total["sum_psd"] += weight * spectrum
                total["welch_segments"] += weight
                total["duration_s"] += audit["duration_s"]
                total["runs"] += 1
    write_table(paths["output"] / "fenetres_runs.tsv", pd.DataFrame(audits))
    if not pooled:
        raise ValueError("No task spectrum could be estimated")
    return frequencies, pooled


def fit_sites(sites, frequencies, pooled, model_options):
    from seegma.spectral.psd import _r_squared
    from specparam import SpectralModel
    from specparam.modutils.errors import SpecParamError

    rows, spectra = [], []
    for site in sites.to_dict("records"):
        name = site["site_id"]
        if name not in pooled:
            rows.append({**site, "fit_ok": False, "status": "no_usable_run", "runs": 0, "duration_s": 0})
            continue
        data = pooled[name]
        psd = data["sum_psd"] / data["welch_segments"]
        model = SpectralModel(aperiodic_mode="fixed", peak_width_limits=model_options["peak_width_limits"],
                              max_n_peaks=model_options["max_n_peaks"], verbose=False)
        row = {**site, **{key: data[key] for key in ("runs", "duration_s", "welch_segments")}, "fit_ok": False}
        curves = {"site_id": name, "frequency_hz": frequencies, "psd_v2_hz": psd,
                  "model_log10": np.nan, "aperiodic_log10": np.nan}
        try:
            model.fit(frequencies, psd)
            exponent = float(model.get_params("aperiodic", "exponent"))
            offset = float(model.get_params("aperiodic", "offset"))
            if not np.isfinite([exponent, offset]).all():
                raise ValueError("Non-finite fit parameters")
            quality = _r_squared(model)
            threshold = model_options["min_r_squared"]
            fit_ok = threshold is None or quality >= threshold
            row.update(aperiodic_exponent=exponent, aperiodic_offset=offset, r_squared=quality,
                       fit_ok=fit_ok, status="ok" if fit_ok else "below_min_r_squared")
            curves.update(model_log10=model.results.model.modeled_spectrum,
                          aperiodic_log10=offset - exponent * np.log10(frequencies))
        except (SpecParamError, ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            row["status"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        spectra.append(pd.DataFrame(curves))
    return pd.DataFrame(rows), pd.concat(spectra, ignore_index=True)


def plot_spectra(output, fits, spectra, settings, model):
    examples = (fits.loc[fits["fit_ok"]].sort_values(["region", "site_id"])
                .drop_duplicates(["region", "participant_id"]).groupby("region", sort=False)
                .head(settings["examples_per_region"]))
    figure, axes = plt.subplots((len(examples) + 1) // 2, 2, squeeze=False,
                                figsize=(11, 3.2 * ((len(examples) + 1) // 2) + 0.6), layout="constrained")
    for ax, row in zip(axes.flat, examples.itertuples(index=False)):
        curves = spectra.loc[spectra["site_id"].eq(row.site_id)]
        freq = curves["frequency_hz"]
        ax.semilogx(freq, np.log10(curves["psd_v2_hz"]), color="#315066", label="PSD de Welch")
        ax.semilogx(freq, curves["model_log10"], color="#c15a2f", linewidth=2, label="Modèle complet")
        ax.semilogx(freq, curves["aperiodic_log10"], "--", color="#73569a", label="Composante apériodique")
        ax.set(title=f"{row.site_id.removeprefix('sub-')} · {REGIONS.get(row.region, row.region)} · {row.duration_s / 60:.1f} min\n"
                     f"Exposant {row.aperiodic_exponent:.2f} · R² {row.r_squared:.4f}",
               xlabel="Fréquence (Hz)", ylabel="log₁₀ PSD (V²/Hz)")
        ax.grid(alpha=0.2)
    axes.flat[0].legend(frameon=False, loc="best")
    for ax in list(axes.flat)[len(examples):]:
        ax.set_visible(False)
    figure.suptitle(f"PBLT · Ajustements sur l’ensemble de la tâche · {model['fmin']:g}–{model['fmax']:g} Hz")
    save_png(figure, output / "fits_spectraux.png")


def response_table(config):
    paths = config["paths"]
    if source := paths.get("responses"):
        return source
    root = derivative_root(paths["bids"], config["task"])
    return root / "group" / "analysis" / config["analysis"]["response_variant"] / "site_responses.tsv"


def correlate(fits, config):
    paths, settings = config["paths"], config["analysis"]
    task = config["task_definition"]
    contrast = task["contrasts"][task["map_contrast"]]
    t_column = f"{contrast['response_key']}_t"
    bands = settings["response_bands"]
    responses = read_table(response_table(config), usecols=["site_id", "band", t_column])
    responses = responses.loc[responses["band"].isin(bands)].rename(columns={t_column: "t_value"})
    paired = fits.loc[fits["fit_ok"], ["site_id", "participant_id", "region", "aperiodic_exponent"]].merge(
        responses, on="site_id", validate="one_to_many")
    paired = paired.loc[np.isfinite(paired["t_value"])].copy()
    rows = []
    for band in bands:
        data = paired.loc[paired["band"].eq(band)]
        x, y = data["aperiodic_exponent"], data["t_value"]
        patients = data["participant_id"].nunique()
        result = {"band": band, "n_sites": len(data), "n_patients": patients}
        if patients >= 3 and x.nunique() > 1 and y.nunique() > 1:
            fit = OLS(y.to_numpy(), add_constant(x.to_numpy())).fit(
                cov_type="cluster", cov_kwds={"groups": data["participant_id"].to_numpy()}, use_t=True)
            low, high = fit.conf_int()[1]
            result.update(pearson_r=x.corr(y), intercept=fit.params[0], slope=fit.params[1],
                          slope_ci95_low=low, slope_ci95_high=high, p_patient_cluster=fit.pvalues[1])
        rows.append(result)
    table = pd.DataFrame(rows)
    if "p_patient_cluster" not in table:
        raise ValueError("No band has enough sites and patients for a correlation test")
    valid = table["p_patient_cluster"].notna()
    table.loc[valid, "p_fdr"] = multipletests(table.loc[valid, "p_patient_cluster"], method="fdr_bh")[1]
    write_table(paths["output"] / "correlations.tsv", table)
    write_table(paths["output"] / "correlations_sites.tsv", paired)

    columns = min(3, len(bands))
    figure, axes = plt.subplots((len(bands) + columns - 1) // columns, columns, squeeze=False,
                                figsize=(4 * columns, 3.8 * ((len(bands) + columns - 1) // columns)),
                                layout="constrained")
    for ax, row in zip(axes.flat, table.itertuples(index=False)):
        points = paired.loc[paired["band"].eq(row.band)]
        for region, group in points.groupby("region", sort=True):
            ax.scatter(group["aperiodic_exponent"], group["t_value"], s=21, alpha=0.76,
                       color=REGION_COLORS.get(region, "#555555"), label=REGIONS.get(region, region))
        subtitle = "Test indisponible"
        if np.isfinite(row.pearson_r):
            limits = points["aperiodic_exponent"].agg(["min", "max"]).to_numpy()
            ax.plot(limits, row.intercept + row.slope * limits, color="#242424", linewidth=1.3)
            subtitle = f"r = {row.pearson_r:.2f} · p BH = {row.p_fdr:.3g} · n = {row.n_sites}"
        ax.axhline(0, color="#999999", linestyle="--", linewidth=0.8)
        ax.set(title=f"{format_band_label(row.band)}\n{subtitle}", xlabel="Exposant apériodique de tâche",
               ylabel=f"t de Welch ({contrast['label']})")
        ax.grid(alpha=0.16)
    axes.flat[0].legend(frameon=False, fontsize=8)
    for ax in list(axes.flat)[len(bands):]:
        ax.set_visible(False)
    figure.suptitle("PBLT · Association entre l’exposant de tâche et la réponse des sites")
    save_png(figure, paths["output"] / "correlations.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    path = parser.parse_args().config.resolve()
    config = load_config(path, use_profiles=False)
    paths, settings = config["paths"], config["analysis"]
    output = paths["output"]
    model = spectral_model(config)
    if not model:
        raise ValueError("Configure a SEEGMA fit for this analysis")
    _, backend = seegma_backend(paths.get("seegma"))
    root = derivative_root(paths["bids"], config["task"])
    selection = read_table(root / "selected_sites.tsv")
    columns = ["site_id", "participant_id", "region", "positive", "negative", "X", "Y", "Z"]
    sites = selection.loc[selection["method"].eq(settings["method"]), columns]
    if sites.empty or sites["site_id"].duplicated().any():
        raise ValueError("The atlas selection must contain one row per insular site")
    inputs = bids_inputs(paths["bids"], config["task"], set(sites["participant_id"]))
    fit_signature = analysis_signature({
        "stage": "whole_task_fits", "task": config["task"], "events": config["task_definition"]["events"],
        "subjects": config["subjects"], "selection": sites.to_csv(index=False), "backend": backend,
        "model": model, "settings": {key: settings[key] for key in (
            "method", "start_codes", "seconds_after_last_feedback", "examples_per_region")},
    }, inputs, "supp_analyses", "bids_to_analysis_tfr")
    fit_outputs = ("fits_sites.tsv", "spectres.tsv.gz", "fenetres_runs.tsv", "recordings.tsv", "fits_spectraux.png")
    with cached_analysis(output, "whole_task_fits", fit_signature, outputs=fit_outputs) as pending:
        if pending:
            compute_fits(config, model, sites)

    report_signature = analysis_signature({
        "stage": "whole_task_reports", "fit_signature": fit_signature, "analysis": settings,
        "task_definition": config["task_definition"],
    }, [output / "fits_sites.tsv", root / "selected_sites.tsv", response_table(config), *surface_inputs(paths)],
       "supp_analyses", "bids_to_analysis_tfr")
    report_outputs = ("metadata.json", "correlations.tsv", "correlations_sites.tsv", "correlations.png",
                      "carte_exposant_insula.png", "carte_exposant_sites.tsv")
    with cached_analysis(output, "whole_task_reports", report_signature, outputs=report_outputs) as pending:
        if pending:
            compute_reports(path, config, model, backend, fit_signature, report_signature)
    print(output, flush=True)


def compute_fits(config, model, sites):
    output = config["paths"]["output"]
    frequencies, pooled = pool_runs(config, model, sites)
    fits, spectra = fit_sites(sites, frequencies, pooled, model)
    write_table(output / "fits_sites.tsv", fits)
    write_table(output / "spectres.tsv.gz", spectra)
    if not fits["fit_ok"].any():
        raise ValueError("No valid aperiodic fits")
    plot_spectra(output, fits, spectra, config["analysis"], model)


def compute_reports(path, config, model, backend, fit_signature, report_signature):
    paths, settings = config["paths"], config["analysis"]
    output = paths["output"]
    fits = read_table(output / "fits_sites.tsv")
    correlate(fits, config)
    write_json(output / "metadata.json", {
        "signature": report_signature, "fit_signature": fit_signature,
        "task": config["task"], "bids": paths["bids"], "config": path, "method": settings["method"],
        "responses": response_table(config), "frequencies_hz": [model["fmin"], model["fmax"]],
        "segment_seconds": model["segment_seconds"], "welch_overlap": 0.5,
        "peak_width_limits": model["peak_width_limits"], "max_n_peaks": model["max_n_peaks"],
        "aperiodic_mode": "fixed", "min_r_squared": model["min_r_squared"],
        "backend": backend, "analysis": settings,
        "fit_ok": int(fits["fit_ok"].sum()), "sites": len(fits),
        "test": "OLS slope with patient-clustered covariance, BH correction across response bands",
    })
    subprocess.run([str(paths.get("plot_python") or sys.executable), "-B", "-m", "supp_analyses.plot_insula",
                    "--config", str(path)], cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
