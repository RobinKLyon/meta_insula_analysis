"""Trial-level mixed models across patients (stats.lmm) and the checks of a fit (stats.diagnostics)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from seegma.stats import (calibrate_group_lmm, fit_checks, fit_mixedlm, group_lmm,
                          mixed_residual_checks, null_regressor, refit_optimisers,
                          residual_checks, residual_dispersion, residual_outliers,
                          residual_uniformity, satterthwaite, scaled_residuals, simulate_mixed)
from seegma.stats.diagnostics import _conditional_fitted
from seegma.stats.lmm import BEST_OF, _blocks, _boundary, _group_cov, _reml, _theta


def _trial_table(n_sub=8, n_ch=3, n_trials=60, slope=0.4, sd_slope=0.15, sd_trial=0.0, seed=0,
                 balanced=False):
    """One row per trial and channel. Unbalanced by default: patient s has ``n_trials + 5 s``
    trials and one channel fewer when s is odd. `sd_trial` adds noise shared by the channels of a
    trial, which no model below knows about."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sub):
        nt = n_trials if balanced else n_trials + 5 * s
        x = np.linspace(-1, 1, nt) if balanced else rng.normal(0, 1, nt)
        b, a, shared = slope + rng.normal(0, sd_slope), rng.normal(0, 0.5), rng.normal(0, sd_trial, nt)
        for c in range(n_ch if balanced else n_ch - s % 2):
            rows.append(pd.DataFrame({
                "subject": f"s{s}", "channel": f"A{c}-A{c + 1}", "trial": np.arange(nt), "x": x,
                "effect": a + rng.normal(0, 0.3) + b * x + shared + rng.normal(0, 1, nt)}))
    return pd.concat(rows, ignore_index=True)


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


# --------------------------------------------------------------------------- satterthwaite

# lmerTest 3.1-3 (lme4 1.1-35.3, R 4.2.3) on the two tables below, written to a file:
#   m <- lmer(effect ~ x + (1 | subject) + (0 + x | subject) + (1 | subject:channel), d, REML = TRUE)
#   summary(m)$coefficients["x", ]     # estimate, standard error, df, p; then without (0 + x | subject)
LMERTEST = {
    ("varying", "slope"): (0.38364470, 0.05177354, 6.388460, 0.00023092166),
    ("varying", "intercept"): (0.37909404, 0.02560116, 1521.049776, 1.9024982e-46),
    ("none", "slope"): (0.00628933, 0.02962452, 1064.193617, 0.83191249),       # slope variance 0
    ("none", "intercept"): (0.00628933, 0.02962452, 1064.193600, 0.83191253),
}
TABLES = {"varying": dict(seed=0), "none": dict(seed=1, n_sub=6, slope=0.0, sd_slope=0.0)}


@pytest.mark.parametrize("table,random", list(LMERTEST))
def test_group_lmm_gives_the_estimate_df_and_p_of_lmertest(table, random):
    out = _quiet(group_lmm, _trial_table(**TABLES[table]), random=random)
    estimate, se, df, p = LMERTEST[table, random]
    assert out["estimate"] == pytest.approx(estimate, abs=2e-6)
    assert out["se"] == pytest.approx(se, rel=1e-4)
    assert out["df"] == pytest.approx(df, rel=1e-3)
    assert out["p_satterthwaite"] == pytest.approx(p, rel=2e-3)
    assert out["reml_short"] < 1e-4


def test_a_balanced_design_gives_the_t_test_of_the_patients_slopes():
    df = _trial_table(n_sub=7, seed=2, balanced=True)
    out = group_lmm(df)
    slopes = [np.polyfit(g["x"], g["effect"], 1)[0] for _, g in df.groupby("subject")]
    t = stats.ttest_1samp(slopes, 0)
    assert out["df"] == pytest.approx(6, abs=0.01)
    assert out["t"] == pytest.approx(t.statistic, rel=1e-3)
    assert out["p_satterthwaite"] == pytest.approx(t.pvalue, rel=5e-3)


def test_reml_through_the_small_matrix_is_the_reml_of_the_full_covariance():
    result = _quiet(group_lmm, _trial_table(n_sub=5, n_trials=20, seed=3), min_subjects=0)["result"]
    theta, k_re, _ = _theta(result)
    theta = theta * np.array([1.3, 0.7, 1.1, 0.9])            # away from the estimates
    blocks = _blocks(result.model)
    ll, beta, C = _reml(theta, blocks, k_re)

    XtVX, XtVy, logdet, parts = 0.0, 0.0, 0.0, []
    for b in blocks:
        y, X = result.model.endog[b["rows"]], result.model.exog[b["rows"]]
        V = b["U"] @ _group_cov(theta, k_re, b["sizes"]) @ b["U"].T + theta[-1] * np.eye(b["n"])
        Vi = np.linalg.inv(V)
        logdet += np.linalg.slogdet(V)[1]
        XtVX, XtVy = XtVX + X.T @ Vi @ X, XtVy + X.T @ Vi @ y
        parts.append((y, X, Vi))
    beta_full = np.linalg.solve(XtVX, XtVy)
    rVr = sum((y - X @ beta_full) @ Vi @ (y - X @ beta_full) for y, X, Vi in parts)
    assert beta == pytest.approx(beta_full, rel=1e-9)
    assert C == pytest.approx(np.linalg.inv(XtVX), rel=1e-9)
    assert ll == pytest.approx(-0.5 * (logdet + np.linalg.slogdet(XtVX)[1] + rVr), rel=1e-10)


def test_the_rebuilt_reml_has_the_fixed_effects_and_the_likelihood_of_statsmodels():
    df = _trial_table(seed=4)
    lls = []
    for random in ("slope", "intercept"):
        result = _quiet(group_lmm, df, random=random)["result"]
        theta, k_re, _ = _theta(result)
        ll, beta, _ = _reml(theta, _blocks(result.model), k_re)
        assert beta == pytest.approx(np.asarray(result.fe_params), abs=1e-9)
        lls.append(ll - result.llf)
    assert lls[0] == pytest.approx(lls[1], abs=1e-6)          # the same constant for both models


def test_satterthwaite_refuses_a_term_that_is_not_in_the_model_and_an_ml_fit():
    df = _trial_table(n_sub=4, n_trials=20)
    m = fit_mixedlm(df, "effect ~ x")
    with pytest.raises(ValueError, match="not a fixed effect"):
        satterthwaite(m, "trial")
    import statsmodels.formula.api as smf
    ml = _quiet(smf.mixedlm("effect ~ x", df, groups=df["subject"]).fit, reml=False)
    with pytest.raises(ValueError, match="REML"):
        satterthwaite(ml, "x")


def test_a_variance_left_just_above_zero_is_read_as_zero():
    # statsmodels' optimisers can stop at a slope sd of 1e-4 residual sd where lme4 returns 0; the
    # curvature there gives no degrees of freedom
    flat = _quiet(group_lmm, _trial_table(**TABLES["none"]))["result"]
    theta, k_re, k_vc = _theta(flat)
    blocks = _blocks(flat.model)
    slope = k_re * (k_re + 1) // 2 + list(flat.model.exog_vc.names).index("slope")
    nearly = theta.copy()
    nearly[slope] = 2e-8 * theta[-1]
    snapped, zero = _boundary(nearly, blocks, k_re, k_vc)
    assert snapped[slope] == 0 and zero == [slope]

    varying = _quiet(group_lmm, _trial_table(**TABLES["varying"]))
    theta, k_re, k_vc = _theta(varying["result"])
    snapped, zero = _boundary(theta, _blocks(varying["result"].model), k_re, k_vc)
    assert np.array_equal(snapped, theta) and zero == [] and not varying["boundary"]
    # a variance that is small but that the data support stays
    small = theta.copy()
    small[slope] = 5e-5 * theta[-1]
    assert _boundary(small, _blocks(varying["result"].model), k_re, k_vc)[1] == []


def test_a_fit_with_an_infinite_likelihood_never_wins(monkeypatch):
    # L-BFGS can stop at a variance of zero with llf = inf (meta_rdk, Phase 3 tables): p = 1e-9
    # where lmerTest gives 0.24. Such a fit must not be kept, wherever it comes in the list.
    from statsmodels.regression.mixed_linear_model import MixedLM

    from seegma.stats.group import _fit_best

    fit = MixedLM.fit

    def broken_lbfgs(self, *args, method=None, **kwargs):
        result = fit(self, *args, method=method, **kwargs)
        if method == "lbfgs":
            result.llf = np.inf
        return result

    monkeypatch.setattr(MixedLM, "fit", broken_lbfgs)
    df = _trial_table(n_sub=6, n_trials=20, seed=13)
    for methods in (("lbfgs", "powell"), ("powell", "lbfgs")):
        result, messages = _quiet(_fit_best, df, "effect ~ x", "subject", "1", None, methods)
        assert np.isfinite(result.llf) and messages[-1] == "optimizer: powell"
    with pytest.raises(RuntimeError, match="no optimiser"):
        _fit_best(df, "effect ~ x", "subject", "1", None, ("lbfgs",))


# --------------------------------------------------------------------------- group_lmm

@pytest.mark.slow
def test_group_lmm_keeps_its_level_where_intercepts_only_does_not():
    # no slope on average, but each patient has their own: the population null
    reject = {"slope": 0, "intercept": 0}
    for seed in range(30):
        df = _trial_table(n_sub=8, n_ch=2, n_trials=30, slope=0.0, sd_slope=0.3, seed=100 + seed)
        for random in reject:
            reject[random] += _quiet(group_lmm, df, random=random)["p_satterthwaite"] <= 0.05
    assert reject["slope"] <= 5                    # 5 % expected: P(more than 5 of 30) = 0.003
    assert reject["intercept"] >= 10               # far above it (14 here)


def test_group_lmm_reads_channel_labels_within_each_patient():
    df = _trial_table(n_sub=7, seed=5)
    unique = df.assign(channel=df["subject"] + "_" + df["channel"])
    a, b = group_lmm(df), group_lmm(unique)
    assert a["p_satterthwaite"] == pytest.approx(b["p_satterthwaite"], rel=1e-6)
    assert a["n_nested"] == b["n_nested"] == df.groupby("subject")["channel"].nunique().sum()


def test_group_lmm_does_not_depend_on_the_index_or_the_order_of_the_rows():
    df = _trial_table(n_sub=7, seed=6)
    shuffled = df.sample(frac=1, random_state=0)
    shuffled.index = np.zeros(len(df), int)                   # duplicated labels
    assert group_lmm(shuffled)["t"] == pytest.approx(group_lmm(df)["t"], rel=1e-4)


def test_group_lmm_with_one_signal_per_patient_and_with_a_covariate():
    df = _trial_table(n_sub=8, n_ch=1, balanced=True, seed=7)
    out = group_lmm(df)                    # one channel each: no channel term to tell apart
    assert out["structure"] == "(1 | subject) + (0 + x | subject)" and out["n_nested"] == 0
    assert group_lmm(df, nested=None)["t"] == pytest.approx(out["t"])

    df = _trial_table(seed=8)
    df["drift"] = df["trial"] / 60 + 0.5 * df["x"]
    df["effect"] += df["drift"]
    with pytest.raises(ValueError, match="several fixed effects"):
        group_lmm(df, "effect ~ x + drift")
    adjusted = group_lmm(df, "effect ~ x + drift", term="x")
    assert abs(adjusted["estimate"] - 0.4) < 3 * adjusted["se"]
    assert group_lmm(df)["estimate"] > adjusted["estimate"] + 0.3      # the drift read as x


def test_group_lmm_refuses_a_term_it_cannot_give_a_slope():
    df = _trial_table(n_sub=4, n_trials=20)
    df["seen"] = np.where(df["x"] > 0, "yes", "no")
    with pytest.raises(ValueError, match="numeric column"):
        group_lmm(df, "effect ~ seen")
    with pytest.raises(ValueError, match="does not vary"):
        group_lmm(df.assign(x=df["subject"].str[1:].astype(float)))
    with pytest.raises(ValueError, match="random must be"):
        group_lmm(df, random="maximal")
    holes = df.copy()
    holes.loc[::7, "effect"] = np.nan
    with pytest.raises(ValueError, match="missing value"):
        group_lmm(holes)
    with pytest.raises(ValueError, match="cannot be read"):
        group_lmm(df, "effect ~ x + absent", term="x")


def _warned(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = function(*args, **kwargs)
    return out, " | ".join(str(w.message) for w in caught)


def test_group_lmm_warns_of_what_makes_its_p_untrustworthy():
    assert _warned(group_lmm, _trial_table(seed=0))[1] == ""
    assert "intercepts only" in _warned(group_lmm, _trial_table(seed=0), random="intercept")[1]

    # five patients whose slopes happen to be alike (0.20 to 0.39): the slope variance is estimated
    # at zero, and the test is the intercepts-only one, as in lmerTest (df 376.085, p 1.648e-09)
    few = _trial_table(n_sub=5, n_trials=20, sd_slope=0.4, seed=9)
    out, said = _warned(group_lmm, few)
    assert "5 subjects" in said and "estimated at zero" in said and "no optimiser" not in said
    assert out["slope_sd"] == 0 and out["checks"]["singular"]
    assert out["df"] == pytest.approx(376.085, rel=1e-3)
    assert out["p_satterthwaite"] == pytest.approx(1.648460e-09, rel=1e-2)
    assert "5 subjects" not in _warned(group_lmm, few, min_subjects=5)[1]


def test_a_singular_correlated_slope_is_flagged():
    out, said = _warned(group_lmm, _trial_table(**TABLES["none"]), random="slope_correlated",
                        min_subjects=0)
    assert out["checks"]["singular"] and "neither is to be trusted" in said


@pytest.mark.slow
def test_parsimonious_selection_reports_its_steps_and_keeps_a_supported_slope():
    out = _quiet(group_lmm, _trial_table(n_sub=10, sd_slope=0.4, seed=10), random="parsimonious")
    steps = out["steps"]
    assert out["random"] == steps["random"].iloc[-1] == "slope"
    assert list(steps["random"]) == ["maximal", "uncorrelated", "slope"]
    assert steps["p_lrt"].iloc[-1] < 0.2 and steps["usable"].iloc[-1]
    # without slope variance the rule ends on intercepts only
    flat = _quiet(group_lmm, _trial_table(**TABLES["none"]), random="parsimonious")
    assert flat["random"] == "intercept" and len(flat["steps"]) == 4


# --------------------------------------------------------------------------- calibration

def test_null_regressor_shuffles_trials_and_reflects_patients():
    df = _trial_table(n_sub=6, n_trials=20, seed=11)
    sharp = df.assign(x=null_regressor(df, "x", trial="trial", null="sharp", seed=0))
    assert sharp.groupby(["subject", "trial"])["x"].nunique().max() == 1      # one value per trial
    for (_, a), (_, b) in zip(df.groupby("subject"), sharp.groupby("subject")):
        assert np.sort(a["x"].unique()) == pytest.approx(np.sort(b["x"].unique()))
        assert not np.array_equal(a["x"].to_numpy(), b["x"].to_numpy())

    flipped = 0
    for (_, a), (_, b) in zip(df.groupby("subject"), df.assign(
            x=null_regressor(df, "x", trial="trial", null="population", seed=0)).groupby("subject")):
        mean = a.drop_duplicates("trial")["x"].mean()
        same = np.allclose(a["x"], b["x"])
        assert same or np.allclose(b["x"], 2 * mean - a["x"])
        flipped += not same
    assert 0 < flipped < 6

    with pytest.raises(ValueError, match="differs between rows"):
        null_regressor(df.assign(x=np.arange(len(df), dtype=float)), "x", trial="trial")
    with pytest.raises(ValueError, match="null must be"):
        null_regressor(df, "x", null="blunt")


@pytest.mark.slow
def test_calibrate_group_lmm_counts_the_false_positives_of_each_structure():
    df = _trial_table(n_sub=8, n_ch=2, n_trials=30, slope=0.0, sd_slope=0.4, seed=12)
    cal = calibrate_group_lmm(df, random=["slope", "intercept"], n_null=12, seed=0)
    rates = cal["rates"].set_index(["random", "null"])
    assert len(rates) == 4 and (rates["n"] == 12).all() and (rates["n_failed"] == 0).all()
    assert (rates["n_rejected"] == rates["false_positive_rate"] * 12).all()
    assert {"slope_zero", "rate_slope_zero", "rate_slope_positive"} <= set(rates.columns)
    # patients differ in slope: with their signs drawn at random, intercepts only rejects most often
    assert rates.loc[("intercept", "population"), "false_positive_rate"] > 0.5
    assert not rates.loc[("intercept", "population"), "calibrated"]
    assert rates.loc[("slope", "population"), "false_positive_rate"] <= 0.25
    assert len(cal["fits"]) == 2 * (1 + 24) and set(cal["observed"]) == {"slope", "intercept"}
    assert cal["observed"]["slope"]["p_satterthwaite"] == pytest.approx(
        _quiet(group_lmm, df)["p_satterthwaite"])
    with pytest.raises(ValueError, match="no 'trial' column"):
        calibrate_group_lmm(df.drop(columns="trial"), n_null=2)


def test_the_calibration_bound_is_nine_of_a_hundred():
    # the rule of the docs: calibrated when the count is not significantly above alpha
    assert stats.binom.sf(9 - 1, 100, 0.05) >= 0.05 > stats.binom.sf(10 - 1, 100, 0.05)
    assert stats.binom.sf(62 - 1, 1000, 0.05) >= 0.05 > stats.binom.sf(63 - 1, 1000, 0.05)


# --------------------------------------------------------------------------- diagnostics

def test_scaled_residuals_are_uniform_for_the_right_model_and_break_ties_at_random():
    rng = np.random.default_rng(0)
    y, sim = rng.normal(0, 1, 2000), rng.normal(0, 1, (2000, 250))
    r = scaled_residuals(y, sim)
    assert residual_uniformity(r)[1] > 0.05
    assert residual_dispersion(y, sim, np.zeros(2000))[0] == pytest.approx(1, abs=0.1)
    assert residual_outliers(r, 250)[2] > 0.01

    counts, sim_counts = rng.poisson(2, 2000), rng.poisson(2, (2000, 250))
    assert residual_uniformity(scaled_residuals(counts, sim_counts))[1] > 0.05
    with pytest.raises(ValueError, match="n_obs"):
        scaled_residuals(y, sim.T)


def test_residual_checks_see_a_wrong_spread_and_a_wrong_shape():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 2, 2000)                                  # twice the modelled spread
    row, r = residual_checks(y, rng.normal(0, 1, (2000, 250)), np.zeros(2000))
    assert row["dispersion"][0] == pytest.approx(4, rel=0.15) and row["dispersion_p"][0] < 0.01
    assert row["outliers"][0] > 5 * row["outliers_expected"][0] and row["outliers_p"][0] < 0.001

    skewed = rng.gamma(2.0, 1.0, 2000)                          # modelled as Gaussian
    sim = rng.normal(skewed.mean(), skewed.std(), (2000, 250))
    assert residual_checks(skewed, sim, np.full(2000, skewed.mean()))[0]["ks_p"][0] < 0.001


def test_fit_checks_flag_a_slope_without_variance_and_refits_agree():
    df = _trial_table(**TABLES["none"])
    vc = {"slope": "0 + x", "channel": "0 + C(channel)"}
    flat = _quiet(fit_mixedlm, df, "effect ~ x", vc_formula=vc, best_of=BEST_OF)
    assert fit_checks(flat)["singular"] and fit_checks(flat)["se_finite"]
    # one random effect left just above zero: its only eigenvalue is also its largest
    from types import SimpleNamespace as Fit
    for variance, singular in ((1e-9, True), (1e-3, False)):
        one = Fit(model=Fit(k_re=1), cov_re=np.array([[variance]]), vcomp=np.array([]), scale=1.0,
                  converged=True, bse_fe=np.array([0.1]))
        assert fit_checks(one)["singular"] is singular
    varying = _quiet(fit_mixedlm, _trial_table(seed=0), "effect ~ x", vc_formula=vc, best_of=BEST_OF)
    checks = fit_checks(varying, ["a warning", "another"])
    assert not checks["singular"] and checks["converged"] and checks["warnings"] == "a warning | another"

    refits = _quiet(refit_optimisers, _trial_table(seed=0), "effect ~ x", vc_formula=vc,
                    methods=("powell", "nm", "cg"))
    assert list(refits["method"]) == ["powell", "nm", "cg"]
    best = refits[refits["llf"] > refits["llf"].max() - 1e-3]
    assert len(best) >= 2 and np.ptp(best["fe_x"]) < 1e-3
    assert varying.llf >= refits["llf"].max() - 1e-6            # best_of keeps the highest


def test_conditional_predictions_are_statsmodels_and_exist_for_a_singular_fit():
    varying = _quiet(group_lmm, _trial_table(seed=0))["result"]
    assert _conditional_fitted(varying) == pytest.approx(np.asarray(varying.fittedvalues), abs=1e-6)
    flat = _quiet(group_lmm, _trial_table(**TABLES["none"]))["result"]
    assert np.all(np.isfinite(_conditional_fitted(flat)))


def test_simulations_keep_or_redraw_the_random_effects():
    result = _quiet(group_lmm, _trial_table(seed=0))["result"]
    conditional = simulate_mixed(result, n_sim=200, conditional=True, seed=0)
    free = simulate_mixed(result, n_sim=200, conditional=False, seed=0)
    assert conditional.shape == free.shape == (result.model.endog.size, 200)
    fitted = _conditional_fitted(result)
    assert (conditional - fitted[:, None]).std() == pytest.approx(np.sqrt(result.scale), rel=0.02)
    assert conditional.mean(axis=1) == pytest.approx(fitted, abs=0.4)
    # redrawn random effects: the spread around the fixed effects holds every variance
    marginal = result.model.exog @ np.asarray(result.fe_params)
    assert (free - marginal[:, None]).var() > 1.15 * result.scale


def test_mixed_residual_checks_report_both_simulations():
    df = _trial_table(seed=0)
    out = _quiet(group_lmm, df)
    checks = mixed_residual_checks(out["result"], {"x": df["x"]}, n_sim=200)
    assert list(checks.index) == ["conditional", "unconditional"]
    assert checks.loc["conditional", "dispersion"] == pytest.approx(1, abs=0.1)
    assert checks.loc["conditional", "ks_d"] < 0.05 and "x_rho" in checks
    # eight patients redrawn spread more than the eight observed ones
    assert checks.loc["unconditional", "dispersion"] < checks.loc["conditional", "dispersion"]

    # power instead of log power: the conditional row sees the wrong family
    skewed = df.assign(effect=np.exp(df["effect"]))
    bad = mixed_residual_checks(_quiet(group_lmm, skewed)["result"], n_sim=200)
    assert bad.loc["conditional", "ks_d"] > 0.1 and bad.loc["conditional", "ks_p"] < 0.001
