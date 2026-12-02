"""Historical regional and stacked PBLT barplots."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .parameters import BANDS, BAND_DISPLAY_NAMES


def _write_response_barplot(
    summary,
    output_path,
    title,
    positive_subtitle,
    negative_subtitle,
    bands=None,
):
    """Save a positive/negative response barplot for each band and region."""
    bands = list(bands) if bands is not None else list(BANDS)
    colors = {
        "dorsal": "#4C78A8",
        "ventral": "#F58518",
        "posterior": "#55A868",
        "outside": "#777777",
    }
    light_colors = {
        "dorsal": "#A9C4E0",
        "ventral": "#F8C28D",
        "posterior": "#AED4B5",
        "outside": "#C7C7C7",
    }
    figure, axis = plt.subplots(figsize=(12, 7))
    x_positions = np.arange(len(bands))
    max_value = 0.0

    present_positions = [
        position for position in ("dorsal", "ventral", "posterior", "outside")
        if position in set(summary["position"])
    ]
    width = min(0.34, 0.9 / max(len(present_positions), 1))
    offsets = np.linspace(
        -width * (len(present_positions) - 1) / 2,
        width * (len(present_positions) - 1) / 2,
        len(present_positions),
    )
    for position, offset in zip(present_positions, offsets):
        subset = summary[summary["position"] == position].set_index("band")
        positive_values = [
            float(subset.loc[band, "positive_percent"])
            if band in subset.index else 0.0
            for band in bands
        ]
        negative_values = [
            float(subset.loc[band, "negative_percent"])
            if band in subset.index else 0.0
            for band in bands
        ]
        max_value = max(max_value, *(positive_values or [0]), *(negative_values or [0]))
        bars_x = x_positions + offset
        if position not in {"dorsal", "ventral"}:
            positive_colors = [light_colors[position]] * len(bands)
            negative_colors = [light_colors[position]] * len(bands)
        else:
            positive_colors = [
                colors[position]
                if band in subset.index and bool(subset.loc[band, "fisher_positive_significant"])
                else light_colors[position]
                for band in bands
            ]
            negative_colors = [
                colors[position]
                if band in subset.index and bool(subset.loc[band, "fisher_negative_significant"])
                else light_colors[position]
                for band in bands
            ]
        axis.bar(bars_x, positive_values, width=width, color=positive_colors,
                 label=position.title())
        axis.bar(bars_x, [-value for value in negative_values], width=width,
                 color=negative_colors)

        for x_value, band, positive, negative in zip(
            bars_x, bands, positive_values, negative_values
        ):
            total = int(subset.loc[band, "n_sites"]) if band in subset.index else 0
            positive_count = (
                int(subset.loc[band, "n_positive"]) if band in subset.index else 0
            )
            negative_count = (
                int(subset.loc[band, "n_negative"]) if band in subset.index else 0
            )
            axis.annotate(
                f"{positive_count}/{total}\n{positive:.1f}%",
                (x_value, positive), ha="center", va="bottom", fontsize=8,
                xytext=(0, 3), textcoords="offset points",
            )
            axis.annotate(
                f"{negative_count}/{total}\n{negative:.1f}%",
                (x_value, -negative), ha="center", va="top", fontsize=8,
                xytext=(0, -3), textcoords="offset points",
            )

    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x_positions)
    axis.set_xticklabels([BAND_DISPLAY_NAMES.get(band, band) for band in bands])
    axis.set_xlabel("Frequency band" if all(band in BANDS for band in bands) else "Measure")
    axis.set_ylabel("Responding sites (%)")
    axis.set_title(f"{title}\n{positive_subtitle}   ·   {negative_subtitle}\n"
                   "Barres foncées si le test de Fisher est significatif", pad=12)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):g}%"))
    axis.legend(title="Region")
    axis.grid(axis="y", alpha=0.25)
    limit = max_value * 1.25 if max_value else 1
    axis.set_ylim(-limit, limit)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_bar_plot_compare_gain_loss_responses_multiple_bands(
    results,
    figure_dir,
    BANDS,
    metric=" \\% ",
    categories=None,
    bands_for_final_bar_plot=None,
    output_name=None,
    response_sign=None,
    denominator_results=None,

):

    if categories is None:
        categories = [
            "gain_only",
            "both_prefer_gain",
            "both_equal",
            "both_prefer_loss",
            "loss_only",
            "neither",
        ]
    if bands_for_final_bar_plot is not None:
        bands = [band for band in bands_for_final_bar_plot if band in BANDS]
    else:
        bands = list(BANDS.keys())

    color_by_category = {
        "gain_only": "#16803C",
        "both_prefer_gain": "#8CCB9B",
        "both_equal": "#A67C52",
        "both_prefer_loss": "#F4A6A6",
        "loss_only": "#A80000",
        "neither": "#BDBDBD",
    }
    positions = [
        position for position in ("dorsal", "ventral", "posterior", "outside")
        if position in set(results["position"])
    ]

    figure, axis = plt.subplots(figsize=(12, 7))

    x_positions = np.arange(len(bands))
    width = min(0.34, 0.9 / max(len(positions), 1))

    offsets = np.linspace(
        -width * (len(positions) - 1) / 2,
        width * (len(positions) - 1) / 2,
        len(positions),
    )
    for position, offset in zip(positions, offsets):
        counts_by_band = []
        totals_by_band = []

        for band in bands:
            subset = results[
                results["band"].str.lower().eq(band.lower())
                & results["position"].eq(position)
            ]
            denominator_subset = (
                denominator_results[
                    denominator_results["band"].str.lower().eq(band.lower())
                    & denominator_results["position"].eq(position)
                ]
                if denominator_results is not None
                else subset
            )
            counts_by_band.append(
                subset["response_category"]
                .value_counts()
                .reindex(categories, fill_value=0)
                .astype(int)
                .to_numpy()
            )
            totals_by_band.append(int(len(denominator_subset)))

        counts_by_band = np.asarray(counts_by_band, dtype=int)
        totals_by_band = np.asarray(totals_by_band, dtype=int)
        if metric in {" \\% ", "percent"}:
            values_by_category = np.divide(
                counts_by_band * 100,
                totals_by_band[:, None],
                out=np.zeros_like(counts_by_band, dtype=float),
                where=totals_by_band[:, None] > 0,
            )
        else:
            values_by_category = counts_by_band.astype(float)
        bars_x = x_positions + offset
        bottoms = np.zeros(len(bands))

        for i, category in enumerate(categories):
            heights = values_by_category[:, i]

            bars = axis.bar(
                bars_x,
                heights,
                width=width,
                bottom=bottoms,
                color=color_by_category[category],
                label=category if position == "dorsal" else "_nolegend_",
                edgecolor="white",
                linewidth=0.5,
            )

            labels = [
                f"{int(count)}/{int(total_sites)}" if count > 0 else ""
                for count, total_sites in zip(
                    counts_by_band[:, i], totals_by_band
                )
            ]

            axis.bar_label(
                bars,
                labels=labels,
                label_type="center",
                fontsize=8,
                color="white",
            )

            bottoms += heights

    axis.set_xticks(x_positions)
    axis.set_xticklabels([BAND_DISPLAY_NAMES.get(band, band) for band in bands])
    has_scalar_measures = any(BANDS[band] is None for band in bands)
    measure_label = "measure" if has_scalar_measures else "frequency band"
    axis.set_xlabel(measure_label.capitalize())
    axis.set_ylabel("Sites (%)" if metric in {" \\% ", "percent"} else "Sites (count)")
    sign_label = f" ({response_sign} responses)" if response_sign else ""
    axis.set_title(
        f"Gain/loss response categories by {measure_label} and insular subregion"
        + sign_label,
        pad=15,
    )

    if metric in {" \\% ", "percent"}:
        axis.set_ylim(0, 100)

    # Legend of the six sign-specific response categories.
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(
        handles,
        labels,
        title="Response category",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)

    # Indicate the region below each bar group.
    for x in x_positions:
        for position, offset in zip(positions, offsets):
            axis.text(
                x + offset,
                -0.08,
                {
                    "dorsal": "D",
                    "ventral": "V",
                    "posterior": "P",
                    "outside": "O",
                }[position],
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=9,
            )

    figure.tight_layout()
    figure_dir.mkdir(parents=True, exist_ok=True)
    metric_ = "percent" if metric in {" \\% ", "percent"} else "count"
    filename = output_name or f"gain_loss_site_responses_by_region_all_bands{metric_}"
    figure_path = (Path(figure_dir) / f"{filename}.png").resolve()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)
