"""Export the historical response CSVs, Fisher tests and summary barplots."""

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from bids_to_analysis_tfr.common import write_csv
from src.parameters import BANDS
from src.response_plots import _write_response_barplot, plot_bar_plot_compare_gain_loss_responses_multiple_bands

from .responses import CATEGORY_ORDER


def fisher_summary(tested, contrast, bands, options):
    """Compare dorsal and ventral proportions for each response sign and band."""
    responses = f"{contrast}_response"
    data = tested.assign(positive=tested[responses].eq("positive"), negative=tested[responses].eq("negative"))
    summary = data.groupby(["band", "position"], as_index=False).agg(
        n_sites=("site_id", "size"), n_positive=("positive", "sum"), n_negative=("negative", "sum"),
    )
    rows = []
    for band in bands:
        frame = summary.loc[summary["band"].eq(band)].set_index("position")
        totals = frame["n_sites"].reindex(["dorsal", "ventral"]).fillna(0).astype(int)
        row = {"band": band, "n_dorsal": totals.iloc[0], "n_ventral": totals.iloc[1]}
        for sign in ("positive", "negative"):
            n = frame[f"n_{sign}"].reindex(totals.index).fillna(0).astype(int)
            odds, p = fisher_exact(np.column_stack((n, totals - n)), alternative="two-sided") if (
                totals.gt(0).all()
            ) else (np.nan, np.nan)
            row.update({f"fisher_{sign}_odds_ratio": odds, f"fisher_{sign}_p_value": p,
                        f"n_dorsal_{sign}": n.iloc[0], f"n_ventral_{sign}": n.iloc[1]})
        rows.append(row)
    tests = pd.DataFrame(rows)
    for sign in ("positive", "negative"):
        summary[f"{sign}_percent"] = 100 * summary[f"n_{sign}"] / summary["n_sites"]
        values = tests[f"fisher_{sign}_p_value"]
        adjusted = values.copy()
        valid = values.notna()
        if options["correction"] != "none" and valid.any():
            adjusted.loc[valid] = multipletests(values.loc[valid], method=options["correction"])[1]
        tests[f"fisher_{sign}_p_adjusted"] = adjusted
        tests[f"fisher_{sign}_significant"] = adjusted.lt(options["alpha"])
    return summary.merge(tests, on="band", validate="many_to_one"), tests


def response_reports(root, cohort, responses, settings):
    task = settings["task_definition"]
    categories = task.get("response_categories")
    data_dir = root / "data" / task["response_directory"]
    results = cohort.merge(responses, on="site_id", how="inner", validate="one_to_many")
    if categories:
        for sign in ("positive", "negative"):
            results[f"{sign}_merged_response_category"] = results[f"{sign}_category"]
    write_csv(root / "resultats_statistiques_tous_patients.csv", results)
    for position, rows in results.groupby("position", sort=False):
        write_csv(root / "data" / position / "resultats_statistiques.csv", rows)
    write_csv(data_dir / "pairwise_comparison_results_by_band.csv", results)
    if categories:
        write_csv(data_dir / "gain_loss_results_by_band.csv", results)

    full_exports, tests = [], []
    columns = ["site_id", "patient", "position", "contact_index", "contact", "band", *list("XYZ")]
    options = settings["barplots"]
    bands = settings["response_measures"] if options.get("bands", "all") == "all" else options["bands"]
    regions = [region for region in options["regions"] if region in set(results["position"])]
    for name in options["contrasts"]:
        spec = task["contrasts"][name]
        contrast, calculation, label = spec["response_key"], spec["figure"], spec["label"]
        frame = results.loc[results[f"tested_{contrast}"]].copy()
        export_name = spec["electrode_export"]
        export = frame[columns + [f"{contrast}_response", f"p_fdr_{contrast}"]].rename(
            columns={f"{contrast}_response": "response", f"p_fdr_{contrast}": "p_fdr"}
        ).assign(comparison=export_name)
        stem = "electrode_responses_" + export_name
        write_csv(data_dir / f"{stem}.csv", export)
        for sign in ("positive", "negative"):
            direction = export.loc[export["response"].eq(sign)]
            write_csv(data_dir / f"{stem}_{sign}.csv", direction)
            filtered = direction.loc[direction["band"].isin(bands) & direction["position"].isin(regions)]
            filtered_name = f"{stem.removeprefix('electrode_responses_')}_{sign}_bands_{'_'.join(bands)}_regions_{'_'.join(regions)}"
            write_csv(data_dir / "filtered_electrode_lists" / f"{filtered_name}.csv", filtered)
        full_exports.append(export)
        if categories and name != categories["overall"]:
            write_csv(
                data_dir / f"outside_significant_{contrast}_sites_by_band.csv",
                frame.loc[frame["position"].eq("outside") & frame[f"{contrast}_response"].ne("non_significant")],
            )
        plotted = frame.loc[frame["band"].isin(bands) & frame["position"].isin(regions)]
        if plotted.empty:
            continue
        summary, fisher = fisher_summary(plotted, contrast, bands, options["fisher"])
        tests.append(fisher.assign(contrast=calculation))
        write_csv(root / "data" / "summary" / calculation / f"{calculation}_by_band_and_region.csv", summary)
        if categories and name != categories["overall"]:
            write_csv(data_dir / f"{contrast}_{calculation}_by_band_and_region.csv", summary)
        if options["enabled"]:
            _write_response_barplot(
                summary, root / "fig" / "summary" / calculation / f"{calculation}_by_band_and_region.png",
                f"{label} · réponses par mesure et région",
                f"Réponses positives ({label})", f"Réponses négatives ({label})", bands,
            )
    if full_exports:
        write_csv(data_dir / "electrode_responses_all_comparisons.csv", pd.concat(full_exports, ignore_index=True))
    if tests:
        write_csv(data_dir / "fisher_two_sided_by_band_and_sign.csv", pd.concat(tests, ignore_index=True))

    if categories:
        grouped_reports(root, data_dir, results, columns, bands, regions, options)
    report = (
        f"{cohort['patient'].nunique()} patients, {cohort['site_id'].nunique()} bipôles sélectionnés\n"
        f"{results['site_id'].nunique()} bipôles avec mesures par essai\n"
        f"Mann–Whitney bilatéral, BH entre mesures par site, alpha = {settings['alpha']}\n"
        f"Fisher dorsal–ventral bilatéral, alpha = {options['fisher']['alpha']}, "
        f"correction = {options['fisher']['correction']}\n"
    )
    (root / "compte_rendu.txt").write_text(report, encoding="utf-8")
    (data_dir / "report.txt").write_text(report, encoding="utf-8")


def grouped_reports(root, data_dir, results, columns, bands, regions, options):
    flags = [f"{effect}_{sign}" for sign in ("positive", "negative") for effect in ("gain", "loss")]
    by_site = results.groupby(columns[:-4], as_index=False).agg(
        **{flag: (flag, "any") for flag in flags}, **{axis: (axis, "first") for axis in "XYZ"}
    )
    both_tested = results.loc[results["available"]]
    stacked = both_tested.loc[both_tested["band"].isin(bands) & both_tested["position"].isin(regions)]
    grouping_bands = {band: BANDS.get(band) for band in bands}
    directory = (root / "fig" / "summary" / "plus1_vs_zero_and_zero_vs_minus1" / f"bands_{'_'.join(bands)}" /
                 f"regions_{'_'.join(regions)}" / f"categories_{'_'.join(CATEGORY_ORDER)}")
    summaries = []
    for sign in ("positive", "negative"):
        category = f"{sign}_category"
        gain, loss = by_site[f"gain_{sign}"], by_site[f"loss_{sign}"]
        by_site[f"{sign}_response_category"] = np.select(
            [gain & loss, gain, loss], ["both", "gain_only", "loss_only"], default="neither"
        )
        totals = by_site.groupby(["position", f"{sign}_response_category"]).size().unstack(fill_value=0)
        write_csv(data_dir / f"gain_loss_site_responses_{sign}_by_region.csv", totals.reset_index())
        write_csv(data_dir / f"gain_loss_site_responses_{sign}_by_band.csv", both_tested)
        plot = stacked.rename(columns={category: "response_category"})
        summary = plot.groupby(["position", "band", "response_category"]).size().rename("n_sites").reset_index()
        if not summary.empty:
            summary["n_tested"] = summary.groupby(["position", "band"])["n_sites"].transform("sum")
            summaries.append(summary.assign(sign=sign))
            if options["enabled"]:
                plot_bar_plot_compare_gain_loss_responses_multiple_bands(
                    plot, directory / sign, grouping_bands, metric="percent", categories=CATEGORY_ORDER,
                    bands_for_final_bar_plot=bands, output_name=f"merged_gain_loss_site_responses_{sign}_by_region",
                    response_sign=sign, denominator_results=stacked,
                )
    write_csv(data_dir / "gain_loss_site_responses.csv", by_site)
    if summaries:
        write_csv(data_dir / "merged_comparisons_all_by_band.csv", pd.concat(summaries, ignore_index=True))
