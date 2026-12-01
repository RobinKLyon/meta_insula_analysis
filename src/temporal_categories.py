"""Historical temporal response categories and count-curve rendering."""

from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from bids_to_analysis_tfr.common import write_csv, write_json


CATEGORIES = [
    "gain_only",
    "both_prefer_gain",
    "both_equal",
    "both_prefer_loss",
    "loss_only",
]


def smooth_values(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="same")


def compare(values: np.ndarray, first: int, second: int) -> tuple[float, float]:
    x = values[first]
    y = values[second]
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    test = mannwhitneyu(x, y, alternative="two-sided")
    return float(np.median(x) - np.median(y)), float(test.pvalue)


def classify_window_rows(rows: list[dict], alpha: float) -> pd.DataFrame:
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    for comparison in ("gain", "loss", "overall"):
        p_column = f"p_raw_{comparison}"
        corrected_column = f"p_fdr_{comparison}"
        result[corrected_column] = np.nan
        for (_, _, _, band), indices in result.groupby(
            ["patient", "position", "contact_index", "band"]
        ).groups.items():
            valid = result.loc[indices, p_column].notna()
            valid_indices = result.loc[indices].index[valid]
            if len(valid_indices):
                result.loc[valid_indices, corrected_column] = multipletests(
                    result.loc[valid_indices, p_column], method="fdr_bh"
                )[1]
        result[f"significant_{comparison}"] = (
            result[corrected_column].notna()
            & (result[corrected_column] < alpha)
        )
    result["overall_response"] = np.select(
        [
        result["significant_overall"] & (result["overall_difference"] > 0),
        result["significant_overall"] & (result["overall_difference"] < 0),
        ],
        ["positive", "negative"],
        default="non_significant",
    )
    result["gain_positive"] = (
        result["significant_gain"] & (result["gain_difference"] > 0)
    )
    result["gain_negative"] = (
        result["significant_gain"] & (result["gain_difference"] < 0)
    )
    result["loss_positive"] = (
        result["significant_loss"] & (result["loss_difference"] > 0)
    )
    result["loss_negative"] = (
        result["significant_loss"] & (result["loss_difference"] < 0)
    )
    for sign in ("positive", "negative"):
        both = result[f"gain_{sign}"] & result[f"loss_{sign}"]
        result[f"{sign}_category"] = np.select(
            [
                result[f"gain_{sign}"] & ~result[f"loss_{sign}"],
                both & (result["overall_response"] == "positive"),
                both & (result["overall_response"] == "non_significant"),
                both & (result["overall_response"] == "negative"),
                result[f"loss_{sign}"] & ~result[f"gain_{sign}"],
            ],
            [
                "gain_only",
                "both_prefer_gain",
                "both_equal",
                "both_prefer_loss",
                "loss_only",
            ],
            default="neither",
        )
    return result


def render_temporal(root, results, settings, bands, regions):
    """Save interval and cumulative category tables and plots in the original layout."""
    if results.empty:
        return
    args = SimpleNamespace(
        bands=bands, regions=regions, sign=settings["sign"], smooth_window=settings["smooth_window"]
    )
    data_dir = root / "data" / "temporal_response_categories"
    figure_dir = root / "fig" / "summary" / "temporal_response_categories"
    write_csv(data_dir / "temporal_response_by_site_and_window.csv", results)
    write_json(data_dir / "analysis_parameters.json", {**settings, "bands": bands, "regions": regions})
    for window_mode in results["window_mode"].unique():
        mode_data_dir = data_dir / window_mode
        mode_figure_dir = figure_dir / window_mode
        mode_data_dir.mkdir(parents=True, exist_ok=True)
        mode_figure_dir.mkdir(parents=True, exist_ok=True)
        mode_results = results[results["window_mode"] == window_mode]
        mode_results.to_csv(
            mode_data_dir / "temporal_response_by_site_and_window.csv",
            index=False,
        )
        for band in args.bands:
            band_data_dir = mode_data_dir / band
            band_data_dir.mkdir(parents=True, exist_ok=True)
            mode_results[mode_results["band"] == band].to_csv(
                band_data_dir / "temporal_response_by_site_and_window.csv",
                index=False,
            )

    signs = ("positive", "negative") if args.sign == "both" else (args.sign,)
    count_rows = []
    for sign in signs:
        category_column = f"{sign}_category"
        selected = results[results[category_column].isin(CATEGORIES)]
        counts = (
            selected.groupby(
                [
                    "window_mode",
                    "window_start",
                    "window_end",
                    "band",
                    "position",
                    category_column,
                ]
            )
            .agg(n_sites=("contact_index", "nunique"))
            .reset_index()
            .rename(columns={category_column: "category"})
        )
        grid = (
            results[
                ["window_mode", "window_start", "window_end"]
            ].drop_duplicates()
            .merge(
                pd.DataFrame(
                    {
                        "band": args.bands,
                        "key": 1,
                    }
                ),
                how="cross",
            )
            .merge(
                pd.DataFrame(
                    {
                        "position": args.regions,
                        "key": 1,
                    }
                ),
                on="key",
            )
            .merge(
                pd.DataFrame({"category": CATEGORIES, "key": 1}),
                on="key",
            )
            .drop(columns="key")
        )
        counts = grid.merge(
            counts,
            on=[
                "window_mode",
                "window_start",
                "window_end",
                "band",
                "position",
                "category",
            ],
            how="left",
        )
        counts["n_sites"] = counts["n_sites"].fillna(0).astype(int)
        counts["sign"] = sign
        count_rows.append(counts)
        for band in args.bands:
            band_counts = counts[counts["band"] == band]
            for mode in band_counts["window_mode"].unique():
                mode_band_counts = band_counts[band_counts["window_mode"] == mode]
                mode_band_counts = mode_band_counts.copy()
                mode_band_counts["n_sites_smoothed"] = np.nan
                for (position, category), indices in mode_band_counts.groupby(
                    ["position", "category"]
                ).groups.items():
                    ordered = mode_band_counts.loc[indices].sort_values(
                        ["window_start", "window_end"]
                    )
                    mode_band_counts.loc[
                        ordered.index, "n_sites_smoothed"
                    ] = smooth_values(
                        ordered["n_sites"].to_numpy(dtype=float),
                        args.smooth_window,
                    )
                band_data_dir = data_dir / mode / band
                band_data_dir.mkdir(parents=True, exist_ok=True)
                mode_band_counts.to_csv(
                    band_data_dir / f"{sign}_response_category_counts.csv",
                    index=False,
                )
        for region in args.regions:
            for band in args.bands:
                for mode in counts["window_mode"].unique():
                    region_data = counts[
                        (counts["position"] == region)
                        & (counts["band"] == band)
                        & (counts["window_mode"] == mode)
                    ]
                    band_figure_dir = figure_dir / mode / band
                    band_figure_dir.mkdir(parents=True, exist_ok=True)
                    fig, axis = plt.subplots(figsize=(10, 6))
                    for category in CATEGORIES:
                        line = region_data[region_data["category"] == category]
                        x_values = (
                            line["window_end"]
                            if mode == "cumulative_0_to_tmax"
                            else line["window_start"]
                        )
                        y_values = line["n_sites"].to_numpy(dtype=float)
                        smoothed = smooth_values(y_values, args.smooth_window)
                        line = line.copy()
                        line["n_sites_smoothed"] = smoothed
                        axis.plot(
                            x_values,
                            line["n_sites_smoothed"],
                            marker="o",
                            label=category,
                        )
                    axis.set(
                        title=f"{region.title()} — {band} — "
                        f"{sign} response categories by {mode}",
                        xlabel="Integration end t (s)"
                        if mode == "cumulative_0_to_tmax"
                        else "Integration interval start (s)",
                        ylabel="Number of responding electrodes",
                    )
                    axis.grid(alpha=0.25)
                    axis.legend(loc="best")
                    fig.tight_layout()
                    fig.savefig(
                        band_figure_dir / f"{sign}_{region}_counts.png",
                        dpi=250,
                        bbox_inches="tight",
                    )
                    plt.close(fig)
    pd.concat(count_rows, ignore_index=True).to_csv(
        data_dir / "response_category_counts_by_tmax.csv", index=False
    )
    print(f"Temporal response data: {data_dir.resolve()}")
    print(f"Temporal response figures: {figure_dir.resolve()}")
