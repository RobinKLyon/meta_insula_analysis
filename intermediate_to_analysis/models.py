"""Restore the historical regional and site-slope model outputs per cohort."""

import warnings

import numpy as np
import pandas as pd

from bids_to_analysis_tfr.common import stage_log, write_csv, write_json
from src import lmm, lmm_joint
from src.parameters import BANDS


LMM_NAMES = {"gain": "gain_plus1_vs_zero", "loss": "loss_zero_vs_minus1", "gain_vs_loss": "minus1_vs_plus1"}
PER_BAND = "mixed_model_regression"


def joint_figures(destination, contrasts):
    data_dir = destination / "data" / lmm_joint.RESULT_FOLDER
    figure_root = destination / "fig" / "summary" / lmm_joint.RESULT_FOLDER / "regional_model"
    tables = []
    for contrast in contrasts:
        table = pd.read_csv(data_dir / contrast / "model_results_by_band.csv")
        tables.append(table.assign(model="all_bands", contrast=contrast))
        for mode in ("raw", "scaled"):
            folder = figure_root / mode
            lmm.plot_regional_delta_forest(
                table, contrast, folder / f"{contrast}_regional_delta_forest.png", scaled=mode == "scaled",
            )
            lmm.plot_regional_deltas(
                table, contrast, folder / f"{contrast}_regional_deltas.png", scaled=mode == "scaled",
            )
    return tables


def fit_method(destination, trials, cohort, bands, settings):
    BANDS.clear()
    BANDS.update(bands)
    columns = ["site_id", "position", "contact_index", "patient"]
    joined = trials.merge(cohort[columns], on="site_id", validate="many_to_one")
    joined = joined.loc[joined["position"].isin(["dorsal", "ventral"])].rename(columns={"trial_id": "trial_index"})
    frames = [group for _, group in joined.groupby("site_id", sort=False)]
    method = cohort["method"].iloc[0]
    stats, issues, messages = [], [], []
    contrasts = [LMM_NAMES[name] for name in settings["contrasts"]]
    adjustment = settings["p_adjustment"]
    with stage_log(destination / "logs" / "04_05_lmm.log", settings):
        if joined["position"].nunique() < 2:
            issues.append(dict(error="Requires dorsal and ventral observations"))
        else:
            if settings["per_band"]:
                for contrast in contrasts:
                    print(f"Per-band LMM: {contrast}", flush=True)
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            table, sites, errors = lmm.analyze_contrast(
                                frames, contrast, adjustment, model_name=settings["per_band_preset"],
                            )
                            issues.extend(dict(model="per_band", contrast=contrast, **error) for error in errors)
                            if not table.empty:
                                lmm.save_results(destination, contrast, table, sites, errors)
                                stats.append(table.drop(columns=["region_summary", "site_summary"], errors="ignore")
                                             .assign(model="per_band", contrast=contrast))
                        messages.extend(dict(model="per_band", contrast=contrast, message=message)
                                        for message in sorted({str(item.message) for item in caught}))
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                        issues.append(dict(model="per_band", contrast=contrast, error=str(error)))
            if settings["all_bands"]:
                try:
                    lmm_joint.fit_and_save(destination, frames, adjustment, contrasts=contrasts)
                    stats.extend(joint_figures(destination, contrasts))
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                    issues.append(dict(model="all_bands", error=str(error)))
        if stats:
            write_csv(destination / "comparaison_lmm.csv", pd.concat(stats, ignore_index=True))
        report = {"method": method, "estimates": sum(len(table) for table in stats),
                  "errors": issues, "warnings": messages}
        write_json(destination / "data" / "lmm_diagnostics.json", report)
        print(report, flush=True)
    return report
