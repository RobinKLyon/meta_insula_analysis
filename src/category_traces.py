"""Historical power-category traces, rendered from one Welch curve per site."""

from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from bids_to_analysis_tfr.common import write_csv, write_json


CATEGORIES = [
    "loss_only",
    "gain_only",
    "both",
    "both_prefer_loss",
    "both_prefer_gain",
    "neither",
]


def event_t_values(epochs: np.ndarray, outcomes: np.ndarray, event_code: int, reference: int) -> np.ndarray:
    """Test event power against the configured reference at each time."""
    event_epochs = epochs[outcomes == event_code]
    reference_epochs = epochs[outcomes == reference]
    if len(event_epochs) < 2 or len(reference_epochs) < 2:
        return np.full(epochs.shape[1], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ttest_ind(
            event_epochs,
            reference_epochs,
            axis=0,
            equal_var=False,
            nan_policy="omit",
        ).statistic


def render_traces(root, traces, settings, integration, bands, regions, outcome_codes, reference):
    """Save the original sign, band, category and region figures and trace CSVs."""
    if not traces:
        return
    args = SimpleNamespace(bands=bands, regions=regions, categories=settings["categories"])
    signs = ("positive", "negative") if settings["sign"] == "both" else (settings["sign"],)
    integration_tmin, integration_tmax = integration["tmin"], integration["tmax"]
    output_dir = root / "fig" / "summary" / "tfr_power_by_response_category"
    csv_dir = root / "data" / "tfr_power_by_response_category"
    write_json(csv_dir / "analysis_parameters.json", {
        **settings, "bands": bands, "regions": regions, "baseline": integration["baseline"],
        "shaded_window": [integration_tmin, integration_tmax], "reference_outcome_for_both_events": reference,
    })
    for sign in signs:
        for band in args.bands:
            for category in args.categories:
                figure_dir = output_dir / sign / band / category
                data_dir = csv_dir / sign / band / category
                for region in args.regions:
                    figure, axis = plt.subplots(figsize=(10, 5))
                    csv_rows = []
                    plotted = False
                    for event, outcome_code in outcome_codes.items():
                        site_t_values = []
                        site_ids = set()
                        for item in traces:
                            item_category = item[sign]
                            category_matches = (
                                item_category == category
                                or (
                                    category == "both"
                                    and item_category.startswith("both_")
                                )
                            )
                            if (
                                item["position"] != region
                                or item["band"] != band
                                or not category_matches
                            ):
                                continue
                            site_t = item["by_event"].get(outcome_code)
                            if site_t is not None and np.isfinite(site_t).any():
                                site_t_values.append(site_t)
                                site_ids.add(item["site_id"])
                        if not site_t_values:
                            continue
                        plotted = True
                        site_values = np.vstack(site_t_values)
                        counts = np.sum(np.isfinite(site_values), axis=0)
                        values = np.divide(np.nansum(site_values, axis=0), counts,
                                           out=np.full(len(counts), np.nan), where=counts > 0)
                        sem = np.zeros_like(values)
                        valid_sem = counts > 1
                        if np.any(valid_sem):
                            with np.errstate(invalid="ignore", divide="ignore"):
                                sem[valid_sem] = (
                                    np.nanstd(
                                        site_values[:, valid_sem], axis=0, ddof=1
                                    )
                                    / np.sqrt(counts[valid_sem])
                                )
                        time_values = next(
                            item["times"]
                            for item in traces
                            if item["position"] == region
                            and item["band"] == band
                        )
                        color = "#16803C" if event == next(iter(outcome_codes)) else "#A80000"
                        axis.plot(
                            time_values,
                            values,
                            color=color,
                            label=f"Event {event} (n sites={len(site_ids)})",
                        )
                        axis.fill_between(
                            time_values,
                            values - sem,
                            values + sem,
                            color=color,
                            alpha=0.2,
                            linewidth=0,
                        )
                        for index, (time, value) in enumerate(
                            zip(time_values, values)
                        ):
                            csv_rows.append(
                                {
                                    "sign": sign,
                                    "region": region,
                                    "band": band,
                                    "category": category,
                                    "event": event,
                                    "time": time,
                                    "mean_t_value": value,
                                    "sem_t_value": sem[index],
                                    "lower_sem": values[index] - sem[index],
                                    "upper_sem": values[index] + sem[index],
                                    "n_sites": len(site_ids),
                                }
                            )
                    if not plotted:
                        plt.close(figure)
                        continue
                    axis.axvline(0, color="black", linewidth=0.8, alpha=0.5)
                    axis.axvspan(
                        integration_tmin,
                        integration_tmax,
                        color="grey",
                        alpha=0.2,
                        linewidth=0,
                        label="Integration window",
                    )
                    axis.set_title(
                        f"{region.title()} — {band} — {category} ({sign})"
                    )
                    axis.set_xlabel("Time (s)")
                    axis.set_ylabel(f"t-value (event vs outcome {reference})")
                    axis.grid(alpha=0.25)
                    axis.legend(loc="best")
                    figure.tight_layout()
                    figure_dir.mkdir(parents=True, exist_ok=True)
                    figure.savefig(
                        figure_dir / f"{region}_power_over_time.png",
                        dpi=250,
                        bbox_inches="tight",
                    )
                    plt.close(figure)
                    write_csv(data_dir / f"{region}_power_over_time.csv", pd.DataFrame(csv_rows))
