"""8. Site Welch maps, regional averages and time-resolved responses."""

from collections import defaultdict

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from .cache import analysis_signature, cached_analysis
from .common import REGIONS, atomic_target, write_json, write_table
from .intermediate import corrected_power
from src.power import integrate_frequency
from src.statistics import welch


def average(values, axis=0):
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    total = np.sum(values, axis=axis, where=valid, dtype=np.float64)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0), count


def moments(values):
    mean, n = average(values)
    squares = np.sum(np.square(values, dtype=np.float64), where=np.isfinite(values), axis=0)
    variance = np.maximum(squares - n * mean**2, 0)
    return n, mean, np.divide(variance, n * (n - 1), out=np.full(mean.shape, np.nan), where=n > 1)


def window_tests(first, second, windows, minimum):
    def bins(values):
        if not len(values):
            return np.full((0, values.shape[1], len(windows)), np.nan)
        return np.stack([average(values[:, :, indices], axis=2)[0] for indices in windows], axis=2)

    a, b = bins(first), bins(second)
    valid = (np.isfinite(a).sum(axis=0) >= minimum) & (np.isfinite(b).sum(axis=0) >= minimum)
    p = np.full(valid.shape, np.nan)
    if valid.any():
        p[valid] = mannwhitneyu(a[:, valid], b[:, valid], axis=0, nan_policy="omit").pvalue
    adjusted = p.copy()
    for index in range(len(p)):
        finite = np.isfinite(p[index])
        if finite.any():
            adjusted[index, finite] = multipletests(p[index, finite], method="fdr_bh")[1]
    return adjusted


def save_png(figure, target):
    """Publish the completed PNG through the same atomic writer as the data files."""
    try:
        with atomic_target(target) as temporary, temporary.open("wb") as stream:
            figure.savefig(stream, format="png", dpi=180)
    finally:
        plt.close(figure)


def plot_maps(folder, contrast, label, panels, freqs, times, limit):
    figure, axes = plt.subplots(1, len(panels), squeeze=False, figsize=(4 * len(panels), 4.3),
                                layout="constrained", sharey=True)
    order = sorted(panels, key=lambda region: list(REGIONS).index(region) if region in REGIONS else len(REGIONS))
    for ax, region in zip(axes[0], order):
        values, _ = panels[region]
        image = ax.pcolormesh(times, freqs, values, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto")
        ax.set(title=REGIONS.get(region, region), xlabel="Temps après événement (s)", yscale="log")
        if times[0] <= 0 <= times[-1]:
            ax.axvline(0, color="black", linewidth=0.7)
    axes[0, 0].set_ylabel("Fréquence (Hz)")
    figure.colorbar(image, ax=axes[0].tolist(), label="t moyen")
    figure.suptitle(label)
    save_png(figure, folder / f"cartes_t_{contrast}.png")


def plot_series(folder, name, contrast, label, table, band_names, field, xlabel, ylabel):
    regions = {"dorsal": "#3b6fb6", "ventral": "#d16f43", "posterior": "#5c9570"}
    have = [band for band in band_names if table["band"].eq(band).any()]
    if not have:
        return
    figure, axes = plt.subplots(len(have), 1, figsize=(8, 1.95 * len(have)), sharex=True, squeeze=False,
                                layout="constrained")
    for ax, band in zip(axes[:, 0], have):
        for region, group in table.loc[table["band"].eq(band)].groupby("region", sort=False):
            ax.plot(group["time"], group[field], label=REGIONS.get(region, region),
                    color=regions.get(region), **({"drawstyle": "steps-mid"} if field == "responsive_sites" else {}))
        ax.set_ylabel(band)
        ax.axvline(0, color="0.75", linewidth=0.6)
    axes[0, 0].legend(frameon=False, loc="upper right", ncol=len(regions))
    axes[-1, 0].set_xlabel(xlabel)
    figure.supylabel(ylabel)
    figure.suptitle(label)
    save_png(figure, folder / f"{name}_{contrast}.png")


def group_outputs(root, maps, series, intervals, counts, times, freqs, settings, bands, contrasts):
    root.mkdir(parents=True, exist_ok=True)
    with atomic_target(root / "cartes_t.h5") as temporary, h5py.File(temporary, "w") as output:
        output.create_dataset("time", data=times)
        output.create_dataset("frequency", data=freqs)
        output.attrs["weighting"] = "patient" if settings["weight_by_patient"] else "site"
        for (method, contrast), by_region in maps.items():
            for region, (values, n) in by_region.items():
                group = output.require_group(f"{method}/{contrast}/{region}")
                group.create_dataset("t", data=values)
                group.create_dataset("n_units", data=n)
    for (method, contrast), by_region in maps.items():
        plot_maps(root / method, contrast, contrasts[contrast]["label"], by_region, freqs, times, settings["vlim"])
    for mapping, name in ((series, "t_par_region"), (counts, "sites_responsifs")):
        rows = [row for values in mapping.values() for row in values]
        if rows:
            table = pd.DataFrame(rows)
            write_table(root / f"{name}.tsv", table)
            field = "t" if name == "t_par_region" else "responsive_sites"
            ylabel = "t moyen" if field == "t" else "Nombre de sites responsifs"
            for (method, contrast), data in table.groupby(["method", "contrast"], sort=False):
                plot_series(root / method, name, contrast, contrasts[contrast]["label"], data, bands, field,
                            "Temps après événement (s)", ylabel)
    write_json(root / "metadata.json", {
        "weighting": "patient" if settings["weight_by_patient"] else "site",
        "test_t": "two-sided Welch t, computed per site before averaging",
        "test_windows": "two-sided Mann–Whitney, Benjamini–Hochberg over windows within site/band/contrast",
        "n_intervals": len(intervals), **settings,
    })


def analyze_tfr(paths, selected, config, root):
    folder = root / "group" / "tfr"
    signature = analysis_signature({
        "stage": "tfr_statistics", "task": config["task"], "statistics": config["tfr_analysis"],
        "integration": config["integration"], "bands": list(config["integration"]["bands"]),
        "contrasts": config["task_definition"]["contrasts"], "recordings": paths,
        "selection": selected[["participant_id", "site_id", "method", "region"]].to_csv(index=False),
    }, paths, "bids_to_analysis_tfr")
    subjects = selected["participant_id"].unique()
    stats_files = [root / subject / "ieeg" / f"{subject}_task-{config['task']}_desc-pbltwelch_stats.h5"
                   for subject in subjects]
    with cached_analysis(folder, "tfr_statistics", signature, extra=stats_files) as pending:
        if pending:
            _analyze_tfr(paths, selected, config, root)


def _analyze_tfr(paths, selected, config, root):
    settings, analysis = config["tfr_analysis"], config["integration"]
    bands = list(analysis["bands"])
    definitions = config["task_definition"]["contrasts"]
    contrasts = {name: definitions[name]["outcomes"] for name in settings["contrasts"]}
    by_subject = defaultdict(list)
    for path in paths:
        with h5py.File(path) as source:
            by_subject[source.attrs["participant_id"]].append(path)
    with h5py.File(paths[0]) as first:
        times, freqs = first["time"][:], first["frequency"][:]
    width = settings["window_seconds"]
    if width <= 0 or settings["vlim"] <= 0 or settings["min_trials_per_outcome"] < 2:
        raise ValueError("Window and vlim must be positive and each outcome needs at least two trials")
    edges = np.arange(times[0], times[-1] + width, width)
    bins = [np.flatnonzero((times >= a) & (times < b if i < len(edges) - 2 else times <= b))
            for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    intervals = [(a, b, index) for a, b, index in zip(edges[:-1], edges[1:], bins) if len(index)]
    minimum = settings["min_trials_per_outcome"]
    method_maps, method_curves, window_counts = defaultdict(list), defaultdict(list), defaultdict(list)
    for subject, sites in selected.groupby("participant_id"):
        if subject not in by_subject:
            continue
        patient_maps, patient_curves = defaultdict(list), defaultdict(list)
        destination = root / subject / "ieeg" / f"{subject}_task-{config['task']}_desc-pbltwelch_stats.h5"
        sources = []
        for path in by_subject[subject]:
            with h5py.File(path) as data:
                if not np.array_equal(data["time"][:], times) or not np.array_equal(data["frequency"][:], freqs):
                    raise ValueError(f"TFR axes differ in {path}")
                indexes = {site: index for index, site in enumerate(data["site_id"].asstr()[:])}
                sources.append((data["power"][:], indexes, data["outcome"][:], data.attrs["power_unit"]))
        with atomic_target(destination) as temporary, h5py.File(temporary, "w") as output:
            output.create_dataset("time", data=times)
            output.create_dataset("frequency", data=freqs)
            for site, variants in sites.groupby("site_id"):
                available = [(data[:, indexes[site]], outcome, unit)
                             for data, indexes, outcome, unit in sources if site in indexes]
                if not available:
                    continue
                power = np.concatenate([data for data, _, _ in available])
                outcomes = np.concatenate([outcome for _, outcome, _ in available])
                power = corrected_power(power, times, analysis, available[0][2])
                band_values = integrate_frequency(power[:, None].transpose(0, 3, 2, 1), freqs, analysis["bands"])
                by_band = np.stack([band_values[band][:, :, 0] for band in bands], axis=1)
                for contrast, (a, b) in contrasts.items():
                    ia, ib = outcomes == a, outcomes == b
                    if min(ia.sum(), ib.sum()) < minimum:
                        continue
                    t, p = welch(moments(power[ia]), moments(power[ib]))
                    t_curve, _ = welch(moments(by_band[ia]), moments(by_band[ib]))
                    tested = window_tests(by_band[ia], by_band[ib], [i for _, _, i in intervals], minimum)
                    if np.isfinite(t).any():
                        group = output.require_group(f"{site}/{contrast}")
                        group.create_dataset("t", data=t.astype("float32"), compression="lzf")
                        group.create_dataset("p", data=p.astype("float32"), compression="lzf")
                        group.create_dataset("band_t", data=t_curve.astype("float32"))
                        group.create_dataset("window_p_fdr", data=tested.astype("float32"))
                    for row in variants.itertuples(index=False):
                        key = (row.method, contrast, row.region)
                        if np.isfinite(t).any():
                            patient_maps[key].append(t)
                        if np.isfinite(t_curve).any():
                            patient_curves[key].append(t_curve)
                        if np.isfinite(tested).any():
                            window_counts[key].append(tested)
            output.attrs["bands"] = bands
            output.attrs["window_edges"] = [edges[0], *[b for _, b, _ in intervals]]
            for local, total in ((patient_maps, method_maps), (patient_curves, method_curves)):
                for key, values in local.items():
                    sample = average(np.stack(values))[0]
                    if local is patient_maps:
                        group = output.require_group("/".join(("patient_mean", *key)))
                        group.create_dataset("t", data=sample.astype("float32"), compression="lzf")
                    total[key].extend([sample] if settings["weight_by_patient"] else values)
        if not patient_maps and not patient_curves and destination.is_file():
            destination.unlink()
        print(f"TFR statistics: {subject}", flush=True)

    maps, series, counts = defaultdict(dict), defaultdict(list), defaultdict(list)
    for (method, contrast, region), values in method_maps.items():
        maps[(method, contrast)][region] = average(np.stack(values))
    for (method, contrast, region), values in method_curves.items():
        means, n = average(np.stack(values))
        series[(method, contrast)].extend(
            dict(method=method, contrast=contrast, region=region, band=band, time=time, t=means[i, j], n_units=n[i, j])
            for i, band in enumerate(bands) for j, time in enumerate(times) if n[i, j]
        )
    for (method, contrast, region), values in window_counts.items():
        p = np.stack(values)
        tested, responding = np.isfinite(p).sum(axis=0), (p < settings["alpha"]).sum(axis=0)
        counts[(method, contrast)].extend(
            dict(method=method, contrast=contrast, region=region, band=band, time=(lo+hi)/2,
                 start=lo, stop=hi, responsive_sites=responding[i, j], tested_sites=tested[i, j])
            for i, band in enumerate(bands) for j, (lo, hi, _) in enumerate(intervals) if tested[i, j]
        )
    if maps:
        group_outputs(root / "group" / "tfr", maps, series, intervals, counts, times, freqs, settings, bands, definitions)
