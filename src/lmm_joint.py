"""Fit one trial-level mixed model per dataset and contrast all bands from it."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from .lmm import adjust_p_values, normal_two_sided_p_value
from .mixed_reml import GROUPS, fit_reml


RESULT_FOLDER = "mixed_model_regression_all_bands"
FORMULA = "response ~ band * outcome * position"


def trial_table(integrated, measures, outcomes):
    columns = ["patient", "position", "contact_index", "trial_index", "outcome"]
    sites = [frame.loc[frame["outcome"].isin(outcomes), [*columns, *measures]] for frame in integrated
             if frame["position"].iloc[0] in {"dorsal", "ventral"}]
    if not sites:
        raise ValueError("The joint model needs dorsal and ventral sites.")
    trials = pd.concat(sites, ignore_index=True)
    trials["site_id"] = trials["contact_index"].astype(str)
    if trials.duplicated(["patient", "site_id", "trial_index"]).any():
        raise ValueError("Each trial must occur once per site before stacking frequency bands.")
    data = trials.melt(id_vars=[*columns, "site_id"], value_vars=measures,
                       var_name="band", value_name="power")
    data = data[np.isfinite(data.power)].reset_index(drop=True)
    powers = data.groupby("band")["power"]
    scales = powers.std()
    if set(scales.index) != set(measures) or not (np.isfinite(scales) & scales.gt(0)).all():
        raise ValueError("Each modeled measure needs finite, non-constant trial values.")
    if data.groupby(["band", "outcome", "position"]).ngroups != len(measures) * len(outcomes) * 2:
        raise ValueError("Every modeled measure requires all requested contrast outcomes in both regions.")
    data["response"] = (data.power - data.band.map(powers.mean())) / data.band.map(scales)
    data["site_band"] = data.site_id + ":" + data.band
    data["site_outcome"] = data.site_id + ":" + data.outcome.astype(str)
    return data, scales


def fit_and_save(output, integrated, p_adjust_method, *, contrasts, measures):
    outcomes = {code for spec in contrasts for code in spec["model_outcomes"]}
    data, scales = trial_table(integrated, measures, outcomes)
    print(f"Joint LMM: {len(data)} band-by-trial observations, {len(scales)} bands, "
          f"{data.patient.nunique()} patients", flush=True)
    labels, beta, cov, diagnostics = fit_reml(data)
    bands = measures
    cells = dict(zip(labels, np.eye(len(beta))))
    target = Path(output) / "data" / RESULT_FOLDER
    target.mkdir(parents=True, exist_ok=True)
    metadata = {
        "fixed_effects": FORMULA, "random_patient_intercept": True, "within_patient": list(GROUPS[1:]),
        "response_scaling": "center and divide by trial standard deviation within each band",
        "n_fit": 1, "n_observations": len(data), "n_patients": data.patient.nunique(),
        "bands": bands, "multiple_testing_correction": p_adjust_method,
        "confidence_intervals": "Wald 95%, GLS covariance at fitted REML variances",
        **diagnostics,
    }
    (target / "model_summary.txt").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    def effect(vector, scale):
        estimate = float(vector @ beta * scale)
        variance = float(vector @ cov @ vector)
        if not np.isfinite(variance) or variance <= 0:
            raise RuntimeError("Invalid covariance of an all-bands model contrast.")
        se = float(np.sqrt(variance) * scale)
        return estimate, se, normal_two_sided_p_value(estimate, se)

    for spec in contrasts:
        name = spec["model_name"]
        before, after = spec["model_outcomes"]
        rows = []
        for band in bands:
            scale = float(scales[band])
            delta_d = cells[band, after, "dorsal"] - cells[band, before, "dorsal"]
            delta_v = cells[band, after, "ventral"] - cells[band, before, "ventral"]
            dorsal, se_d, p_d = effect(delta_d, scale)
            ventral, se_v, p_v = effect(delta_v, scale)
            interaction, se, p_value = effect(delta_v - delta_d, scale)
            observed = data[data.band.eq(band) & data.outcome.isin((before, after))]
            rows.append({
                "band": band, "interaction_estimate": interaction, "interaction_standard_error": se,
                "interaction_p_value": p_value,
                "interaction_ci_low": interaction - 1.96 * se, "interaction_ci_high": interaction + 1.96 * se,
                "dorsal_delta": dorsal, "dorsal_delta_se": se_d, "dorsal_delta_p_value": p_d,
                "ventral_delta": ventral, "ventral_delta_se": se_v, "ventral_delta_p_value": p_v,
                "n_trials": len(observed), "n_sites": observed[["patient", "site_id"]].drop_duplicates().shape[0],
                "response_scale_factor": 1.0 / scale, "p_adjust_method": p_adjust_method,
                "model_preset": "all_bands",
            })
        results = pd.DataFrame(rows)
        for prefix in ("interaction", "dorsal_delta", "ventral_delta"):
            results[prefix + "_p_fdr"] = adjust_p_values(results[prefix + "_p_value"].to_numpy(), p_adjust_method)
        folder = target / name
        folder.mkdir(exist_ok=True)
        results.to_csv(folder / "model_results_by_band.csv", index=False)
    config_path = Path(output) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    config.setdefault("additional_analyses", {})[RESULT_FOLDER] = metadata
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Joint LMM completed: {target}", flush=True)
