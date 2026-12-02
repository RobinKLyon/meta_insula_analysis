"""Classify site responses once and associate the measurements with each anatomy."""

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from src.statistics import compare_outcomes


CATEGORY_ORDER = ("gain_only", "both_prefer_gain", "both_equal", "both_prefer_loss", "loss_only", "neither")


def site_identity(sites):
    identities = sites.copy()
    identifiers = {site: index for index, site in enumerate(sorted(identities["site_id"].unique()))}
    identities["contact_index"] = identities["site_id"].map(identifiers)
    identities["contact"] = identities["positive"] + "-" + identities["negative"]
    return identities.rename(columns={"participant_id": "patient", "region": "position"})


def grouped_categories(result, definitions, categories, tests):
    gain_key, loss_key, overall_key = (definitions[categories[role]]["response_key"]
                                      for role in ("gain", "loss", "overall"))
    result["available"] = result[f"tested_{gain_key}"] & result[f"tested_{loss_key}"]
    for role, prefix in (("gain", "gain_plus1_minus_zero"), ("loss", "loss_minus1_minus_zero")):
        comparison = tests[categories[role]]
        result[f"n_{prefix}"] = comparison["n_first"]
        result[f"n_{prefix}_reference"] = comparison["n_second"]
        result[f"median_{prefix}"] = comparison["difference"]
    overall = tests[categories["overall"]]
    result["median_difference_2_minus_1"] = overall["difference"]
    result["n_outcome_1"], result["n_outcome_2"] = overall["n_second"], overall["n_first"]
    preference = result[f"{overall_key}_response"]
    for sign in ("positive", "negative"):
        gain, loss = result[f"{gain_key}_response"].eq(sign), result[f"{loss_key}_response"].eq(sign)
        both = gain & loss
        category = np.select(
            [both & preference.eq("positive"), both & preference.eq("negative"), both, gain, loss],
            ["both_prefer_gain", "both_prefer_loss", "both_equal", "gain_only", "loss_only"], default="neither",
        )
        result[f"{sign}_category"] = np.where(result["available"], category, "unavailable")
        result[f"gain_{sign}"], result[f"loss_{sign}"] = gain, loss


def site_responses(trials, measures, config):
    task = config["task_definition"]
    definitions = task["contrasts"]
    categories = task.get("response_categories")
    map_contrast = task.get("map_contrast")
    names = list(config["barplots"]["contrasts"])
    if categories:
        names.extend(categories[key] for key in ("gain", "loss", "overall"))
    if map_contrast:
        names.append(map_contrast)
    names = list(dict.fromkeys(names or definitions))
    results = []
    for site_id, frame in trials.groupby("site_id", sort=False):
        result = pd.DataFrame({"band": measures, "site_id": site_id})
        tests = {}
        for name in names:
            spec = definitions[name]
            key = spec["response_key"]
            comparison = compare_outcomes(frame, spec["outcomes"], measures, config["alpha"])
            tests[name] = comparison
            for column in ("n_first", "n_second", "median_first", "median_second", "difference", "p_raw", "p_fdr", "significant"):
                result[f"{column}_{key}"] = comparison[column]
            result[f"{key}_response"] = comparison["response"]
            result[f"tested_{key}"] = comparison["p_raw"].notna()
            if name == map_contrast:
                first, second = (frame.loc[frame["outcome"].eq(code)] for code in spec["outcomes"])
                result[f"{key}_t"] = [
                    ttest_ind(first[measure].dropna(), second[measure].dropna(), equal_var=False).statistic
                    if min(n_a, n_b) >= 2 else np.nan
                    for measure, n_a, n_b in zip(measures, comparison["n_first"], comparison["n_second"])
                ]
        if categories:
            grouped_categories(result, definitions, categories, tests)
        results.append(result)
    if not results:
        raise ValueError("No site has intermediate trial measurements")
    return pd.concat(results, ignore_index=True)
