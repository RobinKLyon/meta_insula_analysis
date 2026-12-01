"""Site-level Mann–Whitney and Welch contrasts for PBLT outcomes."""

import numpy as np
import pandas as pd
from scipy.special import stdtr
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from .parameters import ALPHA_DEFAULT, BANDS


def compare_outcomes(df, patient, contact_name, contact_idx, position,
                     output_dir, tmin, tmax, alpha=ALPHA_DEFAULT):
    """
    Compare outcome 1 (-1 €) à outcome 2 (+1 €) pour chaque bande.
    Une réponse positive signifie outcome 2 > outcome 1 ; négative signifie
    outcome 2 < outcome 1. Significance is based on FDR-adjusted p-values.
    """
    bands = [b for b in BANDS if b in df.columns]
    results = []
    for band in bands:
        x = df.loc[df["outcome"] == 1, band].dropna().to_numpy()  # outcome 1
        y = df.loc[df["outcome"] == 2, band].dropna().to_numpy()  # outcome 2
        p = mannwhitneyu(x, y, alternative="two-sided").pvalue if len(x) and len(y) else np.nan
        results.append({
            "patient": patient,
            "position": position,
            "contact_index": int(contact_idx),
            "contact": str(contact_name),
            "band": band,
            "n_outcome_1": len(x),
            "n_outcome_2": len(y),
            "median_outcome_1": float(np.median(x)) if len(x) else np.nan,
            "median_outcome_2": float(np.median(y)) if len(y) else np.nan,
            "median_difference_2_minus_1": (
                float(np.median(y) - np.median(x)) if len(x) and len(y) else np.nan
            ),
            "p_raw": p,
        })

    valid_indices = [i for i, r in enumerate(results) if np.isfinite(r["p_raw"])]
    if valid_indices:
        corrected = multipletests(
            [results[i]["p_raw"] for i in valid_indices], method="fdr_bh"
        )[1]
        for i, p_corr in zip(valid_indices, corrected):
            results[i]["p_fdr"] = float(p_corr)
    for r in results:
        r.setdefault("p_fdr", np.nan)
        r["significant"] = bool(np.isfinite(r["p_fdr"]) and r["p_fdr"] < alpha)
        diff = r["median_difference_2_minus_1"]
        r["response"] = (
            "positive" if r["significant"] and diff > 0 else
            "negative" if r["significant"] and diff < 0 else
            "non_significant"
        )

    result_df = pd.DataFrame(results)
    return result_df


def compare_gain_loss_outcomes(
    df, patient, contact_name, contact_idx, position, alpha=ALPHA_DEFAULT
):
    """Compare gain (+1 - 0) and loss (-1 - 0) outcomes by band."""
    comparisons = {
        "gain": (2, 0, "gain_plus1_minus_zero"),
        "loss": (1, 3, "loss_minus1_minus_zero"),
    }
    results = []
    for band in [b for b in BANDS if b in df.columns]:
        row = {
            "patient": patient,
            "position": position,
            "contact_index": int(contact_idx),
            "contact": str(contact_name),
            "band": band,
        }
        for name, (higher_outcome, lower_outcome, prefix) in comparisons.items():
            higher = df.loc[df["outcome"] == higher_outcome, band].dropna().to_numpy()
            lower = df.loc[df["outcome"] == lower_outcome, band].dropna().to_numpy()
            p_value = (
                mannwhitneyu(higher, lower, alternative="two-sided").pvalue
                if len(higher) and len(lower)
                else np.nan
            )
            row.update({
                f"n_{prefix}": len(higher),
                f"n_{prefix}_reference": len(lower),
                f"median_{prefix}": (
                    float(np.median(higher) - np.median(lower))
                    if len(higher) and len(lower)
                    else np.nan
                ),
                f"p_raw_{name}": p_value,
            })
        results.append(row)

    for comparison in comparisons:
        p_column = f"p_raw_{comparison}"
        corrected_column = f"p_fdr_{comparison}"
        valid = [i for i, row in enumerate(results) if np.isfinite(row[p_column])]
        corrected = (
            multipletests([results[i][p_column] for i in valid], method="fdr_bh")[1]
            if valid
            else []
        )
        for i, p_value in zip(valid, corrected):
            results[i][corrected_column] = float(p_value)
        for row in results:
            row.setdefault(corrected_column, np.nan)
            row[f"significant_{comparison}"] = bool(
                np.isfinite(row[corrected_column]) and row[corrected_column] < alpha
            )
    return pd.DataFrame(results)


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
