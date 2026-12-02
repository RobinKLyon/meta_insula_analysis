"""
The group tests compared on simulated cohorts where the truth is known: the numbers of mixed_models.md.

Runs anywhere, needs no data, takes about twenty minutes (section 2 is the long one):

    python docs/analysis/mixed_models.py

A cohort: each patient has 2 to 4 channels in the region and 80 to 120 trials. On every trial a
regressor x (a standardised decision time) and, per channel, the log high-gamma power (dB):

    y = patient level + channel level + (beta + patient slope) * x + trial noise + noise

The trial noise (sd 0.5) is shared by the patient's channels, as trial-to-trial fluctuations are in
a real recording, and no model below knows about it; the other noise has sd 1. These are
simulations: they show which test keeps its error rate in which situation. They do not replace
`calibrate_group_lmm` on your own table. Output is deterministic.
"""

import warnings

import numpy as np
import pandas as pd

from seegma.stats import (calibrate_group_lmm, channel_table, group_signflip, fit_mixedlm, group_lmm,
                          mixed_residual_checks, signflip_floor, signflip_fwe)

warnings.filterwarnings("ignore")


def cohort(n_patients, beta, sd_slope, seed, sd_trial=0.5):
    """One row per trial and channel: subject, channel, trial, x, effect (log power, dB)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_patients):
        n_trials, n_channels = int(rng.integers(80, 121)), int(rng.integers(2, 5))
        x = rng.normal(0, 1, n_trials)
        slope, level, shared = beta + rng.normal(0, sd_slope), rng.normal(0, 0.5), rng.normal(0, sd_trial, n_trials)
        for c in range(n_channels):
            rows.append(pd.DataFrame({
                "subject": f"sub-{s + 1:02d}", "channel": f"A{c + 1}-A{c + 2}", "trial": np.arange(n_trials),
                "x": x, "effect": level + rng.normal(0, 0.3) + slope * x + shared + rng.normal(0, 1, n_trials)}))
    return pd.concat(rows, ignore_index=True)


def channel_slopes(df):
    """The first level of the two-stage route: each channel's OLS slope of the response on x."""
    rows = [(s, c, np.polyfit(g["x"].to_numpy(), g["effect"].to_numpy(), 1)[0])
            for (s, c), g in df.groupby(["subject", "channel"])]
    subjects, channels, slopes = zip(*rows)
    return channel_table(slopes, subjects, channels, roi=["region"] * len(rows))


def all_tests(df):
    """The p-value each route gives the same cohort."""
    tab = channel_slopes(df)
    _, p_signflip = signflip_fwe({"region": (tab["subject"].to_numpy(), tab["effect"].to_numpy(),
                                              np.zeros(len(tab)))}, n_perms=5000)["region"]
    lmm = group_lmm(df)
    return {"intercepts only": group_lmm(df, random="intercept")["p_satterthwaite"],
            "group_lmm": lmm["p_satterthwaite"],
            "slopes, Wald (fit_mixedlm)": float(fit_mixedlm(tab).pvalues["Intercept"]),
            "slopes, sign flip": p_signflip,
            # the rule of mixed_models.md: the mixed model, unless its slope variance is zero
            "group_lmm, else sign flip": p_signflip if lmm["slope_sd"] == 0 else lmm["p_satterthwaite"],
            "slope variance 0": lmm["slope_sd"] == 0}


def one_cohort():
    print("1. One cohort (8 patients, a slope of 0.10 dB per sd on average, patients differing by sd 0.10), "
          "five routes to a p-value")
    df = cohort(8, beta=0.10, sd_slope=0.10, seed=3)
    tab = channel_slopes(df)
    print(f"  {len(df)} rows: {df['subject'].nunique()} patients, {len(tab)} channels")
    print("  the patients' slopes (mean of their channels):",
          np.round(tab.groupby("subject")["effect"].mean().to_numpy(), 2).tolist())
    wald = fit_mixedlm(tab)
    print(f"  fit_mixedlm on the channels' slopes, effect ~ 1 + (1 | subject): estimate {wald.params['Intercept']:.3f}, "
          f"Wald z p = {wald.pvalues['Intercept']:.2g}")
    roi = group_signflip(tab, n_perms=5000, wald=True).iloc[0]
    print(f"  group_signflip on the channels' slopes: estimate {roi['estimate_signflip']:.3f}, "
          f"p_signflip = {roi['p_signflip']:.4f} (floor {signflip_floor(8):.4f}), p_wald = {roi['p_wald']:.2g}")
    for random in ("slope", "intercept"):
        out = group_lmm(df, random=random)
        print(f"  group_lmm(random={random!r}): {out['structure']}\n"
              f"      estimate {out['estimate']:.3f}, se {out['se']:.3f}, df {out['df']:.1f}, "
              f"p_satterthwaite = {out['p_satterthwaite']:.2g}"
              + (f", sd of the patients' slopes {out['slope_sd']:.3f}" if random == "slope" else ""))
    return df


def rates(reps=200):
    print(f"\n2. Share of cohorts with p <= 0.05, {reps} cohorts per cell")
    truths = [("nobody has a relation (beta 0, patients alike)", 0.0, 0.0),
              ("each patient has one, none on average (beta 0, sd 0.10)", 0.0, 0.10),
              ("a relation on average (beta 0.10, sd 0.10)", 0.10, 0.10)]
    rows, split = [], []
    for t, (truth, beta, sd_slope) in enumerate(truths):
        for n in (6, 8, 12):
            p = pd.DataFrame([all_tests(cohort(n, beta, sd_slope, seed=10000 * t + 1000 * n + k))
                              for k in range(reps)])
            zero = p.pop("slope variance 0").to_numpy(bool)
            reject = p["group_lmm"].to_numpy() <= 0.05
            rows.append({"truth": truth, "patients": n, **(p <= 0.05).mean().round(3).to_dict()})
            split.append({"truth": truth, "patients": n, "slope variance 0": round(zero.mean(), 3),
                          "group_lmm rejects, variance 0": round(reject[zero].mean(), 3) if zero.any() else np.nan,
                          "group_lmm rejects, variance > 0": round(reject[~zero].mean(), 3) if (~zero).any() else np.nan})
            print("  ", rows[-1], split[-1], flush=True)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print("\n   group_lmm apart, by whether the variance of the patients' slopes is estimated at zero")
    print(pd.DataFrame(split).to_string(index=False))
    return table


def calibration(df):
    print("\n3. calibrate_group_lmm on the cohort of section 1 (100 null data sets per null)")
    cal = calibrate_group_lmm(df, random=["slope", "intercept"], n_null=100, seed=0)
    print(cal["rates"].round(3).to_string(index=False))


def residuals(df):
    print("\n4. Residual checks of the cohort of section 1 (mixed_residual_checks, 250 simulations)")
    cols = ["ks_d", "ks_p", "dispersion", "dispersion_p", "outliers", "outliers_expected", "x_rho", "x_p_bins"]
    for label, table in (("log power (as simulated)", df),
                         ("power (the same data, exponentiated)", df.assign(effect=np.exp(df["effect"] / 4)))):
        checks = mixed_residual_checks(group_lmm(table)["result"], {"x": table["x"]})
        print(f"  {label}\n{checks[cols].astype(float).round(3).to_string()}")


if __name__ == "__main__":
    first = one_cohort()
    calibration(first)
    residuals(first)
    rates()
