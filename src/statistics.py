"""Site-level Mann–Whitney and Welch comparisons."""

import numpy as np
import pandas as pd
from scipy.special import stdtr
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


def compare_outcomes(trials, pair, measures, alpha):
    first, second = (trials.loc[trials["outcome"].eq(code), measures] for code in pair)
    rows = []
    for measure in measures:
        a = first[measure].dropna().to_numpy()
        b = second[measure].dropna().to_numpy()
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        available = len(a) and len(b)
        rows.append({
            "band": measure, "n_first": len(a), "n_second": len(b),
            "median_first": np.median(a) if len(a) else np.nan,
            "median_second": np.median(b) if len(b) else np.nan,
            "difference": np.median(a) - np.median(b) if available else np.nan,
            "p_raw": mannwhitneyu(a, b, alternative="two-sided").pvalue if available else np.nan,
        })
    result = pd.DataFrame(rows)
    valid = result["p_raw"].notna()
    result["p_fdr"] = np.nan
    if valid.any():
        result.loc[valid, "p_fdr"] = multipletests(result.loc[valid, "p_raw"], method="fdr_bh")[1]
    result["significant"] = result["p_fdr"].lt(alpha)
    result["response"] = response_direction(result["significant"], result["difference"])
    return result


def welch(first, second):
    n1, x, vx = first
    n2, y, vy = second
    with np.errstate(invalid="ignore", divide="ignore"):
        variance = vx + vy
        t = (x - y) / np.sqrt(variance)
        df = variance**2 / (vx**2 / (n1 - 1) + vy**2 / (n2 - 1))
        p = 2 * stdtr(np.where(np.isnan(df), 1, df), -np.abs(t))
    valid = (n1 >= 2) & (n2 >= 2)
    return np.where(valid, t, np.nan), np.where(valid, p, np.nan)


def response_direction(significant, change):
    return np.select([significant & change.gt(0), significant & change.lt(0)],
                     ["positive", "negative"], default="non_significant")
