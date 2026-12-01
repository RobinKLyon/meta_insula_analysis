"""Classify site responses once and associate the measurements with each anatomy."""

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from src.statistics import compare_gain_loss_outcomes, compare_outcomes, response_direction


CATEGORY_ORDER = ("gain_only", "both_prefer_gain", "both_equal", "both_prefer_loss", "loss_only", "neither")
CONTRAST_NAMES = {"gain": "plus1_vs_zero", "loss": "minus1_vs_zero", "overall": "minus1_vs_plus1"}


def site_identity(sites):
    identities = sites.copy()
    identifiers = {site: index for index, site in enumerate(sorted(identities["site_id"].unique()))}
    identities["contact_index"] = identities["site_id"].map(identifiers)
    identities["contact"] = identities["positive"] + "-" + identities["negative"]
    return identities.rename(columns={"participant_id": "patient", "region": "position"})


def site_responses(trials, integration, alpha):
    results = []
    for index, (site_id, frame) in enumerate(trials.groupby("site_id", sort=False)):
        patient = frame["participant_id"].iloc[0]
        result = compare_gain_loss_outcomes(frame, patient, site_id, index, "", alpha)
        overall = compare_outcomes(frame, patient, site_id, index, "", None,
                                   integration["tmin"], integration["tmax"], alpha)
        result["overall_response"] = overall["response"]
        result["p_raw_overall"] = overall["p_raw"]
        result["p_fdr_overall"] = overall["p_fdr"]
        result["median_difference_2_minus_1"] = overall["median_difference_2_minus_1"]
        result["n_outcome_1"] = overall["n_outcome_1"]
        result["n_outcome_2"] = overall["n_outcome_2"]
        result["tested_overall"] = overall["p_raw"].notna()
        result["overall_t"] = [
            ttest_ind(frame.loc[frame["outcome"].eq(2), band].dropna(),
                      frame.loc[frame["outcome"].eq(1), band].dropna(), equal_var=False).statistic
            if min(n_gain, n_loss) >= 2 else np.nan
            for band, n_gain, n_loss in zip(overall["band"], overall["n_outcome_2"], overall["n_outcome_1"])
        ]
        for contrast, prefix in (("gain", "gain_plus1_minus_zero"), ("loss", "loss_minus1_minus_zero")):
            result[f"tested_{contrast}"] = result[f"p_raw_{contrast}"].notna()
            result[f"{contrast}_response"] = response_direction(
                result[f"significant_{contrast}"], result[f"median_{prefix}"]
            )
        result["available"] = result["tested_gain"] & result["tested_loss"]
        for sign in ("positive", "negative"):
            gain, loss = result["gain_response"].eq(sign), result["loss_response"].eq(sign)
            both, preference = gain & loss, result["overall_response"]
            category = np.select(
                [gain & ~loss, loss & ~gain, both & preference.eq("positive"), both & preference.eq("negative"), both],
                ["gain_only", "loss_only", "both_prefer_gain", "both_prefer_loss", "both_equal"], default="neither",
            )
            result[f"{sign}_category"] = np.where(result["available"], category, "unavailable")
            result[f"gain_{sign}"] = gain
            result[f"loss_{sign}"] = loss
        result["site_id"] = site_id
        results.append(result.drop(columns=["position", "contact_index", "contact", "patient"]))
    if not results:
        raise ValueError("No site has trial-level band integrals")
    return pd.concat(results, ignore_index=True)
