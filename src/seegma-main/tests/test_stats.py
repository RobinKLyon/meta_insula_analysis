"""Statistics: OLS, FDR, adjacency, cluster/TFCE, mixed models, injection."""

import numpy as np
import pandas as pd
import pytest

from seegma.stats import (TFCE_DEFAULT, chain_adjacency, channel_adjacency, channel_table,
                              correspondence, describe_adjacency,
                              detection_threshold, design_matrix, fdr_bh,
                              fir_event_weights, fir_injection_curve, group_signflip, fit_mixedlm,
                              injection_curve,
                              projection_gains,
                              marginal_effect_centring, ols_tvals,
                              parse_bipolar, permutation_cluster_1samp,
                              permutation_cluster_nulls, plant, prevalence_inference,
                              permutation_cluster_glm, responsive_channels,
                              shaft_adjacency, signflip_floor, signflip_fwe, signflip_p,
                              subsample_power)

sm = pytest.importorskip("statsmodels.api")
smf = pytest.importorskip("statsmodels.formula.api")


# --------------------------------------------------------------------------- OLS

def test_ols_matches_statsmodels_to_machine_precision():
    rng = np.random.default_rng(0)
    n, n_ch, n_t = 120, 3, 4
    df = pd.DataFrame({"a": rng.choice([-0.5, 0.5], n),
                       "m": rng.integers(-3, 4, n).astype(float)})
    Y = rng.normal(size=(n, n_ch, n_t)) + 2.0 * df["a"].to_numpy()[:, None, None]

    X, names = design_matrix("a * m", df)
    beta, t, p = ols_tvals(X, Y)

    worst = 0.0
    for c in range(n_ch):
        for k in range(n_t):
            d = df.assign(y=Y[:, c, k])
            m = smf.glm("y ~ a * m", data=d, family=sm.families.Gaussian()).fit()
            for j, nm in enumerate(names):
                worst = max(worst, abs(m.params[nm] - beta[j, c, k]),
                            abs(m.tvalues[nm] - t[j, c, k]),
                            abs(m.pvalues[nm] - p[j, c, k]))
    assert worst < 1e-9


def test_ols_raises_on_rank_deficiency_and_nan():
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(50, 2, 3))
    df = pd.DataFrame({"a": rng.normal(size=50), "const": np.ones(50)})
    X, _ = design_matrix("a * const", df)
    with pytest.raises(ValueError, match="rank deficient"):
        ols_tvals(X, Y)
    with pytest.raises(ValueError, match="non-finite"):
        ols_tvals(np.c_[np.ones(50), np.full(50, np.nan)], Y)


def test_marginal_centring_turns_simple_effect_into_marginal():
    rng = np.random.default_rng(2)
    n = 400
    df = pd.DataFrame({"a": rng.choice([-0.5, 0.5], n),
                       "m": rng.normal(3.0, 1.0, n)})
    Y = (1.0 * df["a"] + 0.5 * df["a"] * df["m"]
         + rng.normal(0, 0.1, n)).to_numpy()[:, None, None]

    at_zero = ols_tvals(*[design_matrix("a * m", df)[0], Y])[0][1, 0, 0]
    centred = marginal_effect_centring(df, "m")
    marginal = ols_tvals(design_matrix("a * m", centred)[0], Y)[0][1, 0, 0]
    assert abs(at_zero - 1.0) < 0.05                    # simple effect at m == 0
    assert abs(marginal - (1.0 + 0.5 * df["m"].mean())) < 0.05


# --------------------------------------------------------------------------- FDR

def test_fdr_bh_is_monotone_and_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(3)
    p = np.r_[rng.uniform(0, 1, 40), rng.uniform(0, 1e-4, 10)]
    rej, adj = fdr_bh(p, alpha=0.05)
    ref_rej, ref_adj, *_ = multipletests(p, alpha=0.05, method="fdr_bh")
    assert np.allclose(adj, ref_adj)
    assert np.array_equal(rej, ref_rej)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-12), "adjusted p must be monotone in p"


def test_fdr_bh_handles_nan():
    rej, adj = fdr_bh([0.001, np.nan, 0.9])
    assert rej[0] and not rej[2] and not rej[1]
    assert np.isnan(adj[1])


# --------------------------------------------------------------------------- adjacency

def test_parse_bipolar_keeps_hemispheres_apart():
    assert parse_bipolar("A1-A2") == ("A", 1, 2)
    assert parse_bipolar("A'1-A'2") == ("A'", 1, 2)
    assert parse_bipolar("A1-B2") is None
    assert parse_bipolar("nonsense") is None


def test_shaft_adjacency_links_only_touching_intervals():
    names = ["A1-A2", "A2-A3", "A3-A4", "A5-A6", "A'1-A'2", "weird"]
    g = shaft_adjacency(names).tocsr()
    assert g[0, 1] and g[1, 2]
    assert not g[2, 3], "A3-A4 and A5-A6 do not share a contact"
    assert not g[0, 4], "different hemispheres must never be adjacent"
    d = describe_adjacency(g, names)
    assert "weird" in d["isolated"] and "A'1-A'2" in d["isolated"]

    bridged = shaft_adjacency(names, max_gap=1).tocsr()
    assert bridged[2, 3], "max_gap=1 bridges a single rejected channel"


def test_channel_adjacency_none_mode():
    assert channel_adjacency(["A1-A2"], mode="none") is None


# --------------------------------------------------------------------------- cluster

def test_cluster_recovers_a_planted_spatiotemporal_effect():
    pytest.importorskip("mne")
    rng = np.random.default_rng(4)
    names = [f"A{i}-A{i+1}" for i in range(1, 9)]
    x = rng.normal(size=(30, 8, 40))
    x[:, 2:5, 15:25] += 1.2                              # broad, weak-ish effect

    adj = channel_adjacency(names, mode="shaft")
    res = permutation_cluster_1samp(x, adj, n_perms=80, tfce=TFCE_DEFAULT, seed=0)
    assert res["tmap"].shape == (8, 40)
    assert set(np.flatnonzero(res["significant"])) >= {2, 3, 4}
    assert not res["significant"][7]


def test_cluster_is_calibrated_on_noise():
    pytest.importorskip("mne")
    rng = np.random.default_rng(5)
    x = rng.normal(size=(25, 6, 30))
    res = permutation_cluster_1samp(x, None, n_perms=80, tfce=TFCE_DEFAULT, seed=1)
    assert res["p_fwe"].min() > 0.01


def _with_a_flat_channel(value, seed=0):
    """Three channels, a response on channel 1, and a fourth channel holding `value` in every
    observation (a flat contact)."""
    x = np.random.default_rng(seed).normal(size=(20, 4, 30))
    x[:, 1, 10:20] += 1.5
    x[:, 3] = value
    return x


def test_cluster_1samp_refuses_a_constant_non_zero_channel_rather_than_crash():
    pytest.importorskip("mne")
    # rounding left it a variance of ~1e-32: a t of ~1e16, and TFCE asked for 488 PiB
    with pytest.raises(ValueError, match=r"channel\(s\) \[3\].*sigma > 0"):
        permutation_cluster_1samp(_with_a_flat_channel(0.7), None, n_perms=50)
    res = permutation_cluster_1samp(_with_a_flat_channel(0.7), None, n_perms=50, sigma=0.01)
    assert np.isfinite(res["tmap"]).all()


def test_cluster_1samp_scores_an_all_zero_channel_as_no_effect():
    pytest.importorskip("mne")
    for kw in ({}, {"t_crit": 2.1}):
        res = permutation_cluster_1samp(_with_a_flat_channel(0.0), None, n_perms=100, **kw)
        alone = permutation_cluster_1samp(_with_a_flat_channel(0.0)[:, :3], None, n_perms=100, **kw)
        assert np.isnan(res["tmap"][3]).all() and res["p_fwe"][3] == 1.0
        np.testing.assert_array_equal(res["p_fwe"][:3], alone["p_fwe"])   # the others untouched


def test_cluster_glm_gives_a_constant_channel_no_effect_and_leaves_the_others_alone():
    pytest.importorskip("mne")
    X = np.column_stack([np.ones(20), np.r_[np.zeros(10), np.ones(10)]])
    alone = permutation_cluster_glm(X, _with_a_flat_channel(0.7)[:, :3], 1, n_perms=100)
    for value in (0.7, 0.0):
        with pytest.warns(UserWarning, match=r"channel\(s\) \[3\]"):
            res = permutation_cluster_glm(X, _with_a_flat_channel(value), 1, n_perms=100)
        assert (res["tmap"][3] == 0).all() and res["p_fwe"][3] == 1.0
        # its t was the ratio of two rounding errors, and entered the max-null of every channel
        np.testing.assert_array_equal(res["p_fwe"][:3], alone["p_fwe"])


# --------------------------------------------------------------------------- mixed

def _group_table(effect=0.6, n_sub=8, n_ch=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sub):
        off = rng.normal(0, 0.2)
        for c in range(n_ch):
            rows.append({"subject": f"s{s}", "channel": f"A{c}-A{c+1}",
                         "effect": effect + off + rng.normal(0, 0.5),
                         "roi": "STG" if c < n_ch // 2 else "OCC",
                         "responsiveness": rng.normal(0, 1)})
    return pd.DataFrame(rows)


def test_channel_table_rejects_duplicate_channels():
    with pytest.raises(ValueError, match="duplicate"):
        channel_table([1.0, 2.0], ["s1", "s1"], ["A1-A2", "A1-A2"])


def test_sign_flip_null_is_centred_and_detects_a_real_effect():
    df = _group_table(effect=0.0, seed=1)
    obs, p, null = signflip_p(df, n_perms=400, seed=0)
    assert abs(np.mean(null)) < 0.1
    assert p > 0.05

    obs2, p2, _ = signflip_p(_group_table(effect=1.5, seed=2), n_perms=400, seed=0)
    assert obs2 > 1.0 and p2 < 0.05


def test_group_signflip_reports_untested_regions():
    df = _group_table()
    df.loc[df["roi"] == "OCC", "effect"] = 0.0
    out = group_signflip(df, n_perms=200, seed=0, min_channels=5)
    assert set(out["roi"]) == {"STG", "OCC"}
    assert out.loc[out.roi == "STG", "significant"].iat[0]

    tiny = pd.concat([df[df.roi == "STG"], df[df.roi == "OCC"].head(2)])
    out2 = group_signflip(tiny, n_perms=100, seed=0, min_channels=5)
    assert not out2.loc[out2.roi == "OCC", "tested"].iat[0]


def test_group_signflip_fits_the_mixed_model_only_on_request():
    # the fit took most of the time and gave a p-value (p_wald) not to be read with few subjects
    df = _group_table()
    plain = group_signflip(df, n_perms=200, seed=0)
    with_model = group_signflip(df, n_perms=200, seed=0, wald=True)
    assert not {"estimate", "p_wald"} & set(plain.columns)
    assert {"estimate", "p_wald"} <= set(with_model.columns)
    shared = list(plain.columns)
    pd.testing.assert_frame_equal(plain, with_model[shared])        # no other column changes
    assert list(with_model.columns[:6]) == ["roi", "n_channels", "n_subjects", "tested", "estimate", "p_wald"]


def test_group_signflip_covariates_enter_the_permutation_too():
    # The covariate used to reach the Wald model only: p_signflip, the p-value to read, tested the
    # unadjusted mean whatever the formula. Here the effect follows the signal-to-noise of each
    # channel around a small mean: removing that variance must sharpen p_signflip, and the estimate is
    # the effect at the average snr.
    rng = np.random.default_rng(11)
    n_sub, n_ch = 8, 12
    df = pd.DataFrame({"subject": np.repeat([f"s{s}" for s in range(n_sub)], n_ch),
                       "channel": np.tile([f"A{c}-A{c+1}" for c in range(n_ch)], n_sub),
                       "roi": "STG", "snr": rng.uniform(0, 4, n_sub * n_ch)})
    df["snr"] += 2 - df["snr"].mean()          # balanced: the average snr is 2, where the effect is 0.1
    df["effect"] = 0.1 + 1.5 * (df["snr"] - 2) + rng.normal(0, 0.3, len(df))

    plain = group_signflip(df, n_perms=300, seed=0).iloc[0]
    adjusted = group_signflip(df, formula="effect ~ 1 + snr", n_perms=300, seed=0, wald=True).iloc[0]
    assert adjusted["p_signflip"] < 0.05 < plain["p_signflip"]
    assert abs(adjusted["estimate"] - 0.1) < 0.05        # the mixed model's intercept (wald=True)
    # the observed statistic is the unadjusted mean of subject means either way
    assert adjusted["estimate_signflip"] == pytest.approx(plain["estimate_signflip"])


def test_fit_mixed_intercept_is_the_grand_mean_of_a_balanced_design():
    # With L-BFGS, statsmodels 0.15 stopped at an intercept of exactly 0 (p = 1) in about half of
    # such fits. In a balanced random-intercept design the GLS intercept is the grand mean.
    for seed in range(20):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"subject": np.repeat(np.arange(8), 12)})
        df["effect"] = 0.2 + np.repeat(rng.normal(0, 0.3, 8), 12) + rng.normal(0, 1, 96)
        m = fit_mixedlm(df)
        assert m.params["Intercept"] == pytest.approx(df["effect"].mean(), abs=1e-4), seed


@pytest.mark.slow
def test_correspondence_permutes_within_subject():
    rng = np.random.default_rng(6)
    df = _group_table(seed=3)
    df["other"] = 0.8 * df["effect"] + rng.normal(0, 0.3, len(df))
    res = correspondence(df, x="effect", y="other",
                         covariates=("responsiveness",), n_perms=150, seed=0)
    assert res["coef"] > 0.3 and res["p_perm"] < 0.05


# --------------------------------------------------------------------------- injection

def test_injection_curve_and_threshold():
    rng = np.random.default_rng(7)
    data = rng.normal(size=(80, 4, 60))
    template = np.exp(-((np.arange(60) - 30) ** 2) / 50.0)
    trials = np.zeros(80, bool); trials[:40] = True
    channels = np.zeros(4, bool); channels[:2] = True

    def test_fn(planted, _rng):
        a = planted[trials][:, :2, 25:35].mean()
        b = planted[~trials][:, :2, 25:35].mean()
        return (a - b) > 0.3

    curve = injection_curve(data, template, trials, channels, test_fn,
                            amplitudes=[0.0, 0.5, 1.0, 2.0], n_reps=1)
    assert curve["rate"].iat[0] == 0.0 and curve["rate"].iat[-1] == 1.0
    thr = detection_threshold(curve, power=0.8)
    assert 0.0 < thr <= 2.0


def test_detection_threshold_is_nan_when_never_reached():
    curve = pd.DataFrame({"amplitude": [0.1, 0.2], "rate": [0.0, 0.1]})
    assert np.isnan(detection_threshold(curve, power=0.8))


def test_plant_leaves_untouched_cells_alone():
    data = np.zeros((10, 3, 20))
    out = plant(data, np.ones(20), np.arange(4), [1], 2.0)
    assert np.allclose(out[:4, 1], 2.0)
    assert np.allclose(out[4:], 0.0) and np.allclose(out[:, 0], 0.0)
    assert np.allclose(data, 0.0), "input must not be modified"


def test_subsample_power_preserves_proportions():
    labels = np.r_[np.zeros(80), np.ones(20)].astype(int)
    seen = {}

    def test_fn(idx):
        seen["frac"] = labels[idx].mean()
        return len(idx) == 50

    out = subsample_power(labels, test_fn, target_n=50, n_draws=5, seed=0)
    assert out["pass_rate"] == 1.0
    assert abs(seen["frac"] - 0.2) < 0.05


def test_projection_gains_mean_one_on_the_trials_that_made_the_template():
    rng = np.random.default_rng(0)
    shape = np.sin(np.linspace(0, np.pi, 50))
    trials = rng.lognormal(0, 0.5, 200)[:, None] * shape[None] + rng.normal(0, 0.3, (200, 50))
    g = projection_gains(trials, trials.mean(0))
    assert abs(g.mean() - 1.0) < 1e-9 and g.std() > 0.3


def test_plant_with_gains_scales_each_trial_by_a_drawn_gain():
    out = plant(np.zeros((6, 1, 4)), np.ones(4), np.arange(6), [0], 2.0, gains=[0.5, 3.0], rng=1)
    got = out[:, 0, 0]
    assert set(np.round(got, 6)) <= {1.0, 6.0} and np.allclose(out[:, 0], got[:, None])


def _fir_design(n, events, n_lags, rng):
    """One family of lag columns for the events, plus an intercept and a drift."""
    X = np.zeros((n, n_lags + 2))
    for e in events:
        for l in range(n_lags):
            if e + l < n:
                X[e + l, l] = 1.0
    X[:, -2] = 1.0
    X[:, -1] = np.linspace(-1, 1, n)
    return X


def test_fir_event_weights_equal_a_refit():
    """The shortcut is exact: planting g_i * M at the events and refitting changes the contrast by
    sum_i g_i w_i, to machine precision."""
    rng = np.random.default_rng(3)
    n, n_lags = 4000, 20
    events = np.sort(rng.choice(np.arange(50, n - 50), 60, replace=False))
    X = _fir_design(n, events, n_lags, rng)
    y = rng.normal(0, 1, n)
    c = np.zeros(X.shape[1]); c[8:16] = 1 / 8                   # window mean of the kernel
    M = np.exp(-((np.arange(25) - 10) / 4.0) ** 2)             # template longer than the kernel
    g = rng.lognormal(0, 0.6, len(events))
    y2 = y.copy()
    for gi, e in zip(g, events):
        idx = e - 2 + np.arange(len(M))
        ok = idx < n
        y2[idx[ok]] += gi * M[ok]
    b1 = np.linalg.lstsq(X, y, rcond=None)[0]
    b2 = np.linalg.lstsq(X, y2, rcond=None)[0]
    w = fir_event_weights(X, c, M, events, lag0=2)
    assert np.isclose(c @ (b2 - b1), g @ w, rtol=1e-8, atol=1e-10)


def test_fir_injection_curve_power_rises_with_amplitude():
    rng = np.random.default_rng(5)
    obs = rng.normal(0, 0.05, 14)
    weights = [np.full(40, 1 / 40) for _ in obs]              # each subject: the mean over its events

    def test_fn(v):
        return abs(v.mean()) / (v.std(ddof=1) / np.sqrt(len(v))) > 2.16   # t, 13 df, two-sided 5 %

    gains = rng.lognormal(0, 0.8, 500)
    gains = gains / gains.mean()
    curve = fir_injection_curve(obs, weights, gains, test_fn, amplitudes=[0.0, 0.02, 0.05, 0.2], n_reps=200)
    assert curve.rate.iat[0] < 0.2 and curve.rate.iat[-1] == 1.0
    assert (np.diff(curve.rate.to_numpy()) >= -0.05).all()


def test_fir_injection_curve_centred_bound_ignores_the_lean_of_the_null():
    """Injected on top of a null that already leans its way, the as-observed curve jumps; centred and
    bootstrapped, it does not depend on the lean."""
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.15, 20)
    weights = [np.full(30, 1 / 30) for _ in base]

    def test_fn(v):
        return abs(v.mean()) / (v.std(ddof=1) / np.sqrt(len(v))) > 2.09

    amps = np.round(np.arange(0, 0.31, 0.02), 2)
    bounds = []
    for lean in (-0.05, 0.0, 0.05):
        c = fir_injection_curve(base - base.mean() + lean, weights, np.ones(1), test_fn, amps, n_reps=300,
                                center=True, bootstrap=True)
        bounds.append(detection_threshold(c))
    assert max(bounds) - min(bounds) < 0.03
    raw = fir_injection_curve(base - base.mean() + 0.05, weights, np.ones(1), test_fn, amps, n_reps=50)
    assert detection_threshold(raw) < min(bounds)


def test_group_signflip_says_when_p_signflip_cannot_reach_alpha():
    # Three subjects: 8 sign patterns, so p_signflip >= 0.25 whatever the effect. It used to be reported
    # bare, read as "no effect"; two subjects were tested too.
    df = _group_table(effect=2.0, n_sub=3)
    with pytest.warns(UserWarning, match="too few subjects"):
        out = group_signflip(df, n_perms=200, seed=0)
    assert (out["p_signflip_min"] == 0.25).all() and (out["p_signflip"] >= 0.25).all()
    assert list(out.columns[out.columns.get_loc("p_signflip"):][:2]) == ["p_signflip", "p_signflip_min"]
    two = group_signflip(_group_table(n_sub=2), n_perms=50, seed=0)
    assert not two["tested"].any()
    assert signflip_floor(6) < 0.05 < signflip_floor(5)


def test_permutation_cluster_glm_holds_its_level_and_keeps_strata():
    from seegma.stats import permutation_cluster_glm

    rng = np.random.default_rng(3)
    n = 80
    intensity = np.repeat([0, 1, 2, 3], n // 4)
    # detection follows intensity, the signal follows intensity only: no effect of detection
    hit = (rng.uniform(size=n) < 0.15 + 0.25 * intensity).astype(float)
    Y = rng.normal(size=(n, 4, 20)) + 0.8 * intensity[:, None, None]
    X = np.column_stack([np.ones(n), hit, intensity])
    res = permutation_cluster_glm(X, Y, 1, n_perms=200, seed=0, strata=intensity)
    assert res["null"].shape == (200, 4) and not res["significant"].any()

    # a difference planted on channel 0 is found
    Y[:, 0, 5:15] += 1.5 * hit[:, None]
    res = permutation_cluster_glm(X, Y, 1, n_perms=200, seed=0, strata=intensity)
    assert res["significant"][0] and not res["significant"][1:].any()

    with pytest.raises(ValueError, match="no stratum"):
        permutation_cluster_glm(X, Y, 1, n_perms=5, strata=np.arange(n))


# --------------------------------------------------------------------------- the rules of the p names

def test_significant_includes_p_equal_to_alpha():
    # A permutation p-value of (1 + 0) / (1 + 19) is exactly 0.05 and is a valid level-0.05 test: it
    # must be called significant, in the cluster test as in fdr_bh (which rejects at <= alpha).
    pytest.importorskip("mne")
    x = np.random.default_rng(0).normal(size=(20, 1, 12)) + 5.0
    res = permutation_cluster_1samp(x, None, n_perms=19, seed=0)
    assert res["p_fwe"][0] == 0.05 and res["significant"][0]
    rej, _ = fdr_bh([0.05])
    assert rej[0]


# --------------------------------------------------------------------------- family-wise across regions

def _regions(rng, effects, n_sub=6, n_ch=6, balanced=False):
    """{region: (subjects, resid, fitted)} with that region's mean effect and a subject offset.

    `balanced`: the offsets of the subjects cancel in pairs, so a region without an effect cannot
    show one by chance (six subjects all of one sign happen once in 32).
    """
    out = {}
    for name, eff in effects.items():
        subjects = np.repeat([f"s{k}" for k in range(n_sub)], n_ch)
        offsets = rng.normal(0, 0.2, n_sub)
        if balanced:
            offsets[n_sub // 2:] = -offsets[: n_sub // 2]
        y = eff + np.repeat(offsets, n_ch) + rng.normal(0, 0.05 if balanced else 0.3, n_sub * n_ch)
        out[name] = (subjects, y, np.zeros_like(y))
    return out


def test_signflip_fwe_keeps_each_regions_floor_whatever_the_number_of_regions():
    # Six subjects: no two-sided p below 2/64 in a region. Benjamini-Hochberg across five regions
    # multiplies the best p by five (0.156); the shared-flip maximum does not.
    rng = np.random.default_rng(0)
    regions = _regions(rng, {"strong": 3.0, "r1": 0.0, "r2": 0.0, "r3": 0.0, "r4": 0.0},
                       balanced=True)
    res = signflip_fwe(regions, n_perms=200, seed=0)         # 2 ** 6 <= 200: all patterns, exact
    assert res["strong"][1] == signflip_floor(6) == 2 / 64
    assert min(res[r][1] for r in ("r1", "r2", "r3", "r4")) > 0.2
    _, bh = fdr_bh([signflip_p(pd.DataFrame({"subject": regions[r][0], "effect": regions[r][1]}),
                                n_perms=200)[1] for r in regions])
    assert bh.min() > 0.05 > res["strong"][1]


def test_signflip_fwe_holds_its_level_when_no_region_has_an_effect():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(300):
        res = signflip_fwe(_regions(rng, dict.fromkeys("abcd", 0.0), n_sub=8), n_perms=256)
        hits += min(p for _, p in res.values()) <= 0.05
    assert hits / 300 < 0.10                                   # nominal 0.05, 300 runs


def test_signflip_fwe_accepts_regions_with_different_subjects():
    rng = np.random.default_rng(2)
    a = _regions(rng, {"a": 2.0}, n_sub=6)["a"]
    b = _regions(rng, {"b": 0.0}, n_sub=4, n_ch=8)["b"]
    b = (np.array([f"t{s[1:]}" for s in b[0]]), b[1], b[2])    # four other subjects
    res = signflip_fwe({"a": a, "b": b}, n_perms=2000, seed=0)
    assert res["a"][1] >= signflip_floor(6) and res["b"][1] > 0.2


def _covariate_table(rng, n_subjects):
    """Channels of a few regions whose effect follows a covariate; region 'few' has an effect."""
    rows = []
    for roi, n_sub in n_subjects.items():
        for k in range(n_sub):
            for c in range(8):
                snr = rng.uniform(0, 2)
                rows.append({"subject": f"s{k}", "roi": roi, "snr": snr,
                             "effect": (1.5 if roi == "few" else 0.0) + 0.8 * snr + rng.normal(0, 0.3)})
    return pd.DataFrame(rows)


def test_group_signflip_p_fwe_keeps_the_floor_with_a_covariate():
    # Seen on meta_rdk (2026-10-10): with a covariate, p_fwe of a region of five subjects came out
    # at 1/32, below its p_signflip and its floor 2/32: the fitted part, added back unflipped
    # before the t, let the mirror of the observed pattern miss the observed |t|.
    table = _covariate_table(np.random.default_rng(3), {"few": 5, "b": 8, "c": 7})
    with pytest.warns(UserWarning, match="too few subjects"):
        out = group_signflip(table, formula="effect ~ 1 + snr", n_perms=5000, seed=1,
                         correction="fwe").set_index("roi")      # 2 ** 8 patterns: enumerated
    assert out.loc["few", "p_signflip"] == signflip_floor(5) == 2 / 32
    assert (out["p_fwe"] >= out["p_signflip"]).all() and (out["p_fwe"] >= out["p_signflip_min"]).all()


def test_signflip_fwe_of_one_region_is_its_signflip_p_with_a_covariate():
    table = _covariate_table(np.random.default_rng(4), {"only": 7})
    out = group_signflip(table, formula="effect ~ 1 + snr", n_perms=200, seed=0, correction="fwe")
    assert out.loc[0, "p_fwe"] == out.loc[0, "p_signflip"]
    plain = group_signflip(table, n_perms=200, seed=0, correction="fwe")
    assert plain.loc[0, "p_fwe"] == plain.loc[0, "p_signflip"]


def test_signflip_fwe_refuses_a_fitted_part_that_is_not_centred():
    rng = np.random.default_rng(5)
    subjects, y, _ = _regions(rng, {"a": 1.0})["a"]
    with pytest.raises(ValueError, match="nuisance_design"):
        signflip_fwe({"a": (subjects, y - 0.5, np.full_like(y, 0.5))}, n_perms=200)


def test_group_signflip_reports_both_corrections_and_follows_the_chosen_one():
    rng = np.random.default_rng(3)
    rows = []
    for roi, eff in {"strong": 3.0, "r1": 0.0, "r2": 0.0, "r3": 0.0, "r4": 0.0}.items():
        for k in range(6):
            off = rng.normal(0, 0.2)
            for c in range(6):
                rows.append({"subject": f"s{k}", "channel": f"{roi}{c}", "roi": roi,
                             "effect": eff + off + rng.normal(0, 0.3)})
    df = pd.DataFrame(rows)
    fdr = group_signflip(df, n_perms=200, seed=0, correction="fdr")
    fwe = group_signflip(df, n_perms=200, seed=0)                    # "fwe" is the default
    row = fdr.set_index("roi").loc["strong"]
    assert row["p_signflip_min"] == 2 / 64 and row["p_fwe"] == 2 / 64 and row["p_fdr"] > 0.05
    assert not fdr["significant"].any()
    assert fwe.set_index("roi")["significant"].to_dict() == {
        "strong": True, "r1": False, "r2": False, "r3": False, "r4": False}
    for col in ("p_signflip", "p_signflip_min", "t_signflip", "p_fdr", "p_fwe"):
        assert col in fdr
    with pytest.raises(ValueError, match="correction"):
        group_signflip(df, correction="bonferroni")


# --------------------------------------------------------------------------- a null of each subject's own

def test_cluster_nulls_find_a_rise_over_a_null_that_is_not_centred_on_a_known_value():
    pytest.importorskip("mne")
    rng = np.random.default_rng(0)
    null = 0.45 + 0.05 * rng.normal(size=(8, 150, 40))        # e.g. a cross-validated AUC
    observed = 0.45 + 0.05 * rng.normal(size=(8, 40))
    observed[:, 15:25] += 0.08
    res = permutation_cluster_nulls(observed, null, n_draws=200, seed=0)
    assert res["significant"].tolist() == [True]
    assert res["zmap"].shape == (1, 40) and res["zmap"][0, 20] > 3 > res["zmap"][0, 2]


@pytest.mark.slow
def test_cluster_nulls_hold_their_level_when_the_data_come_from_the_null():
    pytest.importorskip("mne")
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(30):
        null = 0.45 + 0.05 * rng.normal(size=(8, 120, 30))
        observed = 0.45 + 0.05 * rng.normal(size=(8, 30))
        hits += permutation_cluster_nulls(observed, null, n_draws=100, seed=0)["p_fwe"][0] <= 0.05
    assert hits / 30 <= 0.2                                    # nominal 0.05


def test_cluster_nulls_cluster_a_generalisation_matrix_over_both_axes():
    pytest.importorskip("mne")
    rng = np.random.default_rng(2)
    null = rng.normal(size=(6, 120, 10, 10))
    observed = rng.normal(size=(6, 10, 10))
    observed[:, 2:6, 3:8] += 1.5                               # train 2-5, test 3-7: a square
    res = permutation_cluster_nulls(observed, null, chain_adjacency(10), n_draws=150, seed=0)
    assert res["zmap"].shape == (10, 10)
    assert res["significant"][2:6].all() and not res["significant"][[0, 9]].any()


def test_cluster_nulls_check_their_inputs():
    pytest.importorskip("mne")
    with pytest.raises(ValueError, match="do not match"):
        permutation_cluster_nulls(np.zeros((4, 10)), np.zeros((3, 200, 10)))
    with pytest.raises(ValueError, match="at least two"):
        permutation_cluster_nulls(np.zeros((1, 10)), np.zeros((1, 200, 10)))
    with pytest.warns(UserWarning, match="permutations per subject"):
        permutation_cluster_nulls(np.random.default_rng(0).normal(size=(4, 10)),
                                  np.random.default_rng(1).normal(size=(4, 20, 10)), n_draws=10)


def test_chain_adjacency_links_neighbours_only():
    a = chain_adjacency(5).toarray()
    assert a.sum() == 8 and a[0, 1] and a[3, 4] and not a[0, 2] and not a.diagonal().any()
    assert chain_adjacency(1).shape == (1, 1) and chain_adjacency(1).nnz == 0


# --------------------------------------------------------------------------- prevalence

def test_prevalence_inference_matches_the_closed_forms_on_a_case_small_enough_to_enumerate():
    # Two patients, a neutral value and two permuted values each: 3 ** 2 = 9 combinations, enumerated.
    obs = np.array([5.0, 4.0])
    null = np.array([[1.0, 2.0], [3.0, 6.0]])
    res = prevalence_inference(obs, null, gamma0=0.5, alpha=0.2)
    assert res["exact"] and res["n_draws"] == 9
    # minima: patient 0 takes 5, 1, 2; patient 1 takes 4, 3, 6 -> 4,3,5,1,1,1,2,2,2; observed 4
    assert res["min_statistic"][0] == 4.0
    assert res["p_exist"][0] == pytest.approx(2 / 9)                  # minima >= 4: {4, 5}
    q = (2 / 9) ** 0.5                                                # Eq. 19 and 20 by hand
    assert res["p_prev"][0] == pytest.approx((0.5 * q + 0.5) ** 2)
    assert res["prevalence_lower"][0] == 0.0                           # p_exist > alpha: nothing rejected
    res = prevalence_inference(obs, null, gamma0=0.5, alpha=0.3)
    assert res["prevalence_lower"][0] == pytest.approx((0.3 ** 0.5 - q) / (1 - q))


def test_prevalence_inference_tests_existence_and_prevalence_when_everyone_has_the_effect():
    rng = np.random.default_rng(0)
    null = rng.normal(0.5, 0.05, size=(8, 200))
    res = prevalence_inference(np.full(8, 0.8), null, gamma0=0.5, n_draws=100000)
    assert res["p_exist"][0] < 0.001 and res["p_prev"][0] < 0.05 and res["significant"][0]
    assert 0.3 < res["prevalence_lower"][0] <= res["prevalence_max"] < 1
    assert res["prevalence_lower_fwe"][0] <= res["prevalence_lower"][0]


def test_prevalence_inference_holds_its_level_when_nobody_has_the_effect():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(300):
        null = rng.normal(size=(6, 60))
        hits += prevalence_inference(rng.normal(size=6), null, n_draws=500, seed=0)["p_exist"][0] <= 0.05
    assert hits / 300 < 0.09                                           # nominal 0.05


def test_prevalence_inference_holds_its_level_at_the_prevalence_it_tests():
    # Half of the patients (the first 4 of 8) have a strong effect, the rest none: testing
    # "prevalence <= 0.5" is testing a true null at its boundary and must reject at most alpha.
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(300):
        has = np.arange(8) < 4
        obs = rng.normal(size=8) + 6.0 * has
        hits += prevalence_inference(obs, rng.normal(size=(8, 60)), gamma0=0.5,
                                     n_draws=500, seed=0)["p_prev"][0] <= 0.05
    assert hits / 300 < 0.08


def test_prevalence_inference_corrects_over_tests_with_the_maximum():
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(200):
        res = prevalence_inference(rng.normal(size=(6, 5)), rng.normal(size=(6, 60, 5)),
                                   n_draws=500, seed=0)
        hits += res["p_exist_fwe"].min() <= 0.05
    assert hits / 200 < 0.09
    # a real effect in test 2 only: the corrected p stays small there, and larger than the raw one
    obs = rng.normal(size=(6, 5)); obs[:, 2] += 6.0
    res = prevalence_inference(obs, rng.normal(size=(6, 60, 5)), gamma0=0.0, n_draws=5000, seed=0)
    assert res["significant"].tolist() == [False, False, True, False, False]
    assert (res["p_exist_fwe"] >= res["p_exist"]).all()


def test_prevalence_inference_checks_its_inputs():
    with pytest.raises(ValueError, match="do not match"):
        prevalence_inference(np.zeros(4), np.zeros((3, 20)))
    with pytest.raises(ValueError, match="at least two"):
        prevalence_inference(np.zeros(1), np.zeros((1, 20)))
    with pytest.raises(ValueError, match="non-finite"):
        prevalence_inference(np.array([1.0, np.nan]), np.zeros((2, 20)))
    with pytest.raises(ValueError, match="gamma0"):
        prevalence_inference(np.zeros(3), np.zeros((3, 20)), gamma0=1.0)


# --------------------------------------------------------------------------- sensitivity tools
# Validated on simulations only, as the docs say: these tests check exactness against statsmodels
# and the level of each test under its null; the power gains are measured in docs/analysis/sensitivity.py.

def test_ols_with_a_per_channel_covariate_matches_statsmodels():
    rng = np.random.default_rng(0)
    n, n_ch, n_t = 80, 3, 2
    df = pd.DataFrame({"cond": rng.choice([-0.5, 0.5], n), "x": rng.normal(size=n)})
    base = rng.normal(size=(n, n_ch))
    Y = rng.normal(size=(n, n_ch, n_t)) + 0.4 * base[:, :, None] + df["cond"].to_numpy()[:, None, None]
    X, names = design_matrix("cond + x", df)
    beta, t, p = ols_tvals(X, Y, covariate=base, use_t=True)
    assert beta.shape == (4, n_ch, n_t)
    for c in range(n_ch):
        for k in range(n_t):
            d = df.assign(y=Y[:, c, k], b=base[:, c])
            m = smf.ols("y ~ cond + x + b", d).fit()
            assert np.allclose(beta[:, c, k], m.params[["Intercept", "cond", "x", "b"]], atol=1e-10)
            assert np.allclose(t[:, c, k], m.tvalues[["Intercept", "cond", "x", "b"]], atol=1e-8)
            assert np.allclose(p[:, c, k], m.pvalues[["Intercept", "cond", "x", "b"]], atol=1e-8)
    with pytest.raises(ValueError, match="covariate"):
        ols_tvals(X, Y, covariate=base[:, :2])


@pytest.mark.slow
def test_cluster_glm_with_a_covariate_uses_the_same_t_and_holds_its_level():
    pytest.importorskip("mne")
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({"hit": rng.choice([-0.5, 0.5], n)})
    base = rng.normal(size=(n, 4))
    Y = rng.normal(size=(n, 4, 10)) + 0.5 * base[:, :, None]
    X, names = design_matrix("hit", df)
    res = permutation_cluster_glm(X, Y, "hit", names=names, n_perms=50, covariate=base)
    _, t, _ = ols_tvals(X, Y, covariate=base)
    assert np.allclose(res["tmap"], t[1])
    hits = 0
    for seed in range(40):
        Yn = rng.normal(size=(n, 4, 10)) + 0.5 * base[:, :, None]
        hits += permutation_cluster_glm(X, Yn, "hit", names=names, n_perms=60, seed=seed,
                                        covariate=base)["p_fwe"].min() <= 0.05
    assert hits / 40 <= 0.2                                   # nominal 0.05, 40 runs


@pytest.mark.slow
def test_sigma_zero_is_the_plain_t_and_a_regularised_test_holds_its_level():
    pytest.importorskip("mne")
    rng = np.random.default_rng(2)
    x = rng.normal(size=(8, 3, 15))
    a = permutation_cluster_1samp(x, None, n_perms=40, seed=0)
    b = permutation_cluster_1samp(x, None, n_perms=40, seed=0, sigma=0.0)
    assert np.array_equal(a["p_fwe"], b["p_fwe"])
    c = permutation_cluster_1samp(x, None, n_perms=40, seed=0, sigma=1e-2)
    assert np.all(np.abs(c["tmap"]) <= np.abs(a["tmap"]) + 1e-12)   # a larger variance, a smaller |t|
    hits = 0
    for seed in range(40):
        xn = rng.normal(size=(6, 3, 15)) * rng.uniform(0.2, 2.0, size=(1, 3, 15))
        hits += permutation_cluster_1samp(xn, None, n_perms=63, seed=seed, sigma=1e-3)["p_fwe"].min() <= 0.05
    assert hits / 40 <= 0.2


def test_weighted_sign_flip_reduces_to_the_unweighted_one_and_weights_by_channel():
    df = _group_table(seed=4)
    obs0, p0, null0 = signflip_p(df, n_perms=200, seed=0)
    obs1, p1, null1 = signflip_p(df.assign(w=1.0), n_perms=200, seed=0, weights="w")
    assert obs0 == pytest.approx(obs1) and p0 == pytest.approx(p1)
    # one channel per subject with weight 1000: the statistic becomes the mean of those channels
    w = np.where(df["channel"] == "A0-A1", 1000.0, 1e-9)
    obs, _, _ = signflip_p(df, n_perms=50, seed=0, weights=w)
    assert obs == pytest.approx(df[df["channel"] == "A0-A1"]["effect"].mean(), rel=1e-6)
    with pytest.raises(ValueError, match="weights"):
        signflip_p(df, weights=-np.ones(len(df)))


@pytest.mark.parametrize("n_sub,n_perms", [(6, 1000), (12, 500)])     # enumerated, then drawn
def test_signflip_p_computes_its_null_in_one_product_as_the_loop_did(n_sub, n_perms):
    rng = np.random.default_rng(3)
    # subjects out of order, of unequal sizes, with weights and a covariate
    subjects = rng.permutation(np.repeat([f"s{k}" for k in range(n_sub)], rng.integers(2, 7, n_sub)))
    df = pd.DataFrame({"subject": subjects, "snr": rng.uniform(0, 2, subjects.size),
                       "w": rng.uniform(0.5, 2, subjects.size)})
    df["effect"] = 0.3 + (df["snr"] - 1) + rng.normal(0, 0.5, len(df))
    from seegma.stats.group import _subject_mean, nuisance_design
    Z = nuisance_design(df, "effect ~ 1 + snr", weights="w")

    def statistic(w):               # the default statistic, given: signflip_p then takes the loop
        return lambda d: float(_subject_mean(d["effect"], d["subject"].to_numpy(), w).mean())

    for weights, nuisance in ((None, None), ("w", Z)):
        w = np.ones(len(df)) if weights is None else df[weights].to_numpy()
        fast = signflip_p(df, n_perms=n_perms, seed=1, weights=weights, nuisance=nuisance)
        loop = signflip_p(df, statistic=statistic(w), n_perms=n_perms, seed=1, nuisance=nuisance)
        assert fast[0] == loop[0]
        np.testing.assert_allclose(fast[2], loop[2], rtol=0, atol=1e-12)
        assert fast[1] == loop[1]


def test_group_signflip_with_precision_weights_holds_its_level():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(150):
        rows = []
        for s in range(8):
            for c in range(10):
                se = rng.choice([0.2, 1.0])                   # well and poorly estimated channels
                rows.append({"subject": f"s{s}", "roi": "R", "effect": rng.normal(0, se), "w": 1 / se ** 2})
        df = pd.DataFrame(rows)
        _, p, _ = signflip_p(df, n_perms=256, weights="w")
        hits += p <= 0.05
    assert hits / 150 < 0.10
    out = group_signflip(df.assign(channel=[f"c{i}" for i in range(len(df))]), n_perms=256, weights="w")
    assert {"estimate_signflip", "p_signflip", "p_fwe"} <= set(out.columns)


@pytest.mark.slow
def test_responsive_channels_then_glm_is_exact_and_finds_what_the_full_map_misses():
    pytest.importorskip("mne")
    rng = np.random.default_rng(6)
    n, n_ch, n_t = 80, 30, 20
    hit = np.repeat([-0.5, 0.5], n // 2)
    X = np.column_stack([np.ones(n), hit])
    # under the null of the contrast: 4 channels respond to every trial, none differs by condition
    hits, selected = 0, []
    for seed in range(30):
        Y = rng.normal(size=(n, n_ch, n_t))
        Y[:, :4, 8:14] += 0.8
        mask, _ = responsive_channels(Y, n_perms=100, seed=seed, select="fwe")
        selected.append(mask[:4].sum())
        if mask.any():
            hits += permutation_cluster_glm(X, Y[:, mask], 1, n_perms=100, seed=seed)["p_fwe"].min() <= 0.05
    assert np.mean(selected) >= 3                             # the localiser does select
    assert hits / 30 <= 0.2
    with pytest.raises(ValueError, match="select"):
        responsive_channels(np.zeros((4, 2, 3)), select="bh")
    with pytest.warns(UserWarning, match="permutations"):
        responsive_channels(rng.normal(size=(20, 40, 5)), n_perms=100, select="fdr")


def test_cluster_1samp_enumerates_the_sign_patterns_of_few_observations():
    """With 2**n <= n_perms every pattern is used once: the p-value is exact, the same for any seed,
    and never below the floor 2 / 2**n of a two-sided test (random flips could go below it)."""
    from seegma.stats import permutation_cluster_1samp, signflip_floor
    rng = np.random.default_rng(0)
    six = rng.normal(1.0, 0.2, size=(6, 2, 30))
    six[:, 1] = rng.normal(0.0, 1.0, size=(6, 30))
    a = permutation_cluster_1samp(six, None, n_perms=1000, seed=0)
    b = permutation_cluster_1samp(six, None, n_perms=1000, seed=7)
    assert len(a["null"]) == 64
    assert np.array_equal(a["p_fwe"], b["p_fwe"]) and np.array_equal(a["p_fwe_time"], b["p_fwe_time"])
    assert a["p_fwe"][0] == pytest.approx(signflip_floor(6)) and a["p_fwe"][1] > 0.05
    assert np.all(a["p_fwe_time"] >= signflip_floor(6) - 1e-12)
    many = permutation_cluster_1samp(rng.normal(size=(12, 2, 30)), None, n_perms=200, seed=0)
    assert len(many["null"]) == 200                    # 2**12 > 200: drawn at random, as before


def test_ols_with_two_per_channel_covariates_matches_statsmodels():
    from seegma.stats.ols import fit_formula
    rng = np.random.default_rng(11)
    n = 90
    x = rng.normal(size=n)
    base = rng.normal(size=(n, 3))
    load = rng.poisson(1.0, size=(n, 3, 5)).astype(float)       # one that varies over time too
    Y = rng.normal(size=(n, 3, 5)) + 0.7 * base[:, :, None] - 0.4 * load + 0.5 * x[:, None, None]
    X = np.column_stack([np.ones(n), x])
    beta, t, p = ols_tvals(X, Y, covariate=[base, load], use_t=True)
    assert beta.shape == (4, 3, 5)
    ref = sm.OLS(Y[:, 1, 2], np.column_stack([X, base[:, 1], load[:, 1, 2]])).fit()
    np.testing.assert_allclose(beta[:, 1, 2], ref.params, rtol=1e-9)
    np.testing.assert_allclose(t[:, 1, 2], ref.tvalues, rtol=1e-9)
    np.testing.assert_allclose(p[:, 1, 2], ref.pvalues, rtol=1e-7)
    one = ols_tvals(X, Y, covariate=base, use_t=True)             # a list of one is the single case
    for a, b in zip(one, ols_tvals(X, Y, covariate=[base], use_t=True)):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    res, names = fit_formula("x", pd.DataFrame({"x": x}), Y, covariate=[base, load],
                             covariate_name=["baseline", "ied"])
    assert names == ["Intercept", "x", "baseline", "ied"] and res["t"].shape == (4, 3, 5)
    with pytest.raises(ValueError, match="covariate_name"):
        fit_formula("x", pd.DataFrame({"x": x}), Y, covariate=[base, load])


def test_ols_covariates_not_identified_give_nan_on_that_channel_only():
    rng = np.random.default_rng(12)
    n = 60
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    Y = rng.normal(size=(n, 3, 4))
    base, load = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    load[:, 0] = 0.0                                             # no discharge on channel 0
    load[:, 2] = 2 * base[:, 2] + 1                              # a combination of the others
    _, t, _ = ols_tvals(X, Y, covariate=[base, load])
    assert np.isnan(t[:, [0, 2]]).all() and np.isfinite(t[:, 1]).all()


def test_cluster_glm_with_two_covariates_uses_the_same_t():
    rng = np.random.default_rng(13)
    n = 80
    df = pd.DataFrame({"hit": rng.integers(0, 2, n)})
    base, load = rng.normal(size=(n, 3)), rng.poisson(1.0, size=(n, 3)).astype(float)
    Y = rng.normal(size=(n, 3, 12)) + base[:, :, None] + 0.5 * load[:, :, None]
    Y[:, 1, 4:9] += 1.5 * df["hit"].to_numpy()[:, None]
    X, names = design_matrix("hit", df)
    res = permutation_cluster_glm(X, Y, "hit", names=names, n_perms=100, covariate=[base, load])
    _, t, _ = ols_tvals(X, Y, covariate=[base, load])
    np.testing.assert_allclose(res["tmap"], t[1], rtol=1e-9)
    assert res["significant"].tolist() == [False, True, False]


def test_cluster_tests_return_a_p_per_point_consistent_with_the_channel_p():
    rng = np.random.default_rng(14)
    data = rng.normal(size=(20, 3, 30))
    data[:, 1, 10:20] += 1.5
    for kwargs in ({}, {"t_crit": "auto"}):
        res = permutation_cluster_1samp(data, None, n_perms=300, seed=0, **kwargs)
        assert res["score_map"].shape == res["p_fwe_map"].shape == res["p_fwe_time_map"].shape == (3, 30)
        np.testing.assert_array_equal(res["score_map"].max(axis=1), res["observed"])
        np.testing.assert_array_equal(res["p_fwe_map"].min(axis=1), res["p_fwe"])
        np.testing.assert_array_equal(res["p_fwe_time_map"].min(axis=1), res["p_fwe_time"])
        assert (res["p_fwe_time_map"] <= res["p_fwe_map"]).all()
        # counted directly against the null, point by point
        gmax = res["null"].max(axis=1)
        direct = (1 + (gmax[:, None, None] >= res["score_map"][None]).sum(axis=0)) / (len(gmax) + 1)
        np.testing.assert_array_equal(res["p_fwe_map"], direct)
        when = res["p_fwe_map"] <= 0.05
        assert when[1, 11:19].all() and not when[[0, 2]].any() and not when[1, :6].any()
    # a fixed threshold: every point of a cluster carries the cluster's p, the others 1
    inside = res["score_map"] > 0
    assert len(np.unique(res["p_fwe_map"][1][inside[1] & when[1]])) == 1
    assert (res["p_fwe_map"][~inside] == 1).all()


def test_cluster_1samp_p_per_point_keeps_the_exact_floor():
    six = np.random.default_rng(1).normal(1.0, 0.3, size=(6, 1, 40))
    res = permutation_cluster_1samp(six, None, n_perms=1000)      # 64 patterns, enumerated
    assert res["p_fwe_map"].min() == res["p_fwe"][0] == 2 / 64
    assert (res["p_fwe_map"] >= 2 / 64).all()


def test_cluster_point_scores_are_what_cluster_channel_max_reduces():
    from seegma.stats import TFCE_DEFAULT, cluster_channel_max, combined_graph
    from seegma.stats.cluster import cluster_point_scores
    rng = np.random.default_rng(15)
    tmap = rng.normal(size=(4, 25)) * 2
    graph = combined_graph(shaft_adjacency([f"A{i}" for i in range(1, 5)]), 25, 4)
    for kwargs in ({"t_crit": 2.0}, {"tfce": dict(TFCE_DEFAULT)}):
        scores = cluster_point_scores(tmap, graph, **kwargs)
        assert scores.shape == tmap.shape
        np.testing.assert_array_equal(scores.max(axis=1), cluster_channel_max(tmap, graph, **kwargs))
    assert (cluster_point_scores(tmap, graph, t_crit=2.0)[np.abs(tmap) < 2.0] == 0).all()


# --------------------------------------------------------------------------- the group tests' names

def test_group_signflip_time_is_the_cluster_test_with_patients_as_observations():
    from seegma.stats import group_signflip_time

    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.5, size=(7, 30))
    y[:, 8:18] += 1.0
    res = group_signflip_time(y, seed=3)
    ref = permutation_cluster_1samp(y[:, None, :], None, n_perms=5000, seed=3)
    assert res["p_fwe"] == ref["p_fwe"][0] == res["p_signflip_min"] == signflip_floor(7)
    assert np.array_equal(res["p_fwe_map"], ref["p_fwe_map"][0]) and res["significant"]
    assert res["tmap"].shape == res["score_map"].shape == (30,) and res["null"].shape == (2 ** 7,)
    # most of the planted period (8 of its 10 points: the edges of a period are approximate)
    assert (res["p_fwe_map"][8:18] <= 0.05).mean() >= 0.7 and not (res["p_fwe_map"][22:] <= 0.05).any()
    # the options of the cluster test pass through
    assert group_signflip_time(y, t_crit="auto")["p_fwe"] == signflip_floor(7)
    with pytest.raises(ValueError, match="one time course per patient"):
        group_signflip_time(y[:, None, :])


def test_the_group_functions_have_one_name_each():
    # renamed on 2026-10-12 without aliases (CHANGELOG.md): an old name must fail loudly
    import seegma.stats as stats

    # and, later the same day: one spelling of the sign flip, British spelling, stats.mixed is stats.group
    for old in ("fit_by_roi", "fit_mixed", "calibrate_group_model", "sign_flip_p", "sign_flip_fwe",
                "sign_flip_floor", "refit_optimizers", "marginal_effect_centering"):
        assert not hasattr(stats, old) and old not in stats.__all__
    for new in ("group_signflip", "group_signflip_time", "group_lmm", "fit_mixedlm",
                "calibrate_group_lmm", "signflip_p", "signflip_floor",
                "refit_optimisers", "marginal_effect_centring"):
        assert callable(getattr(stats, new)) and new in stats.__all__
    # the helpers left out of __all__ stay importable from seegma.stats
    for helper in ("signflip_fwe", "nuisance_design", "combined_graph", "cluster_channel_max",
                   "shaft_adjacency", "scaled_residuals", "plant", "fir_injection_curve", "TFCE_DEFAULT"):
        assert hasattr(stats, helper) and helper not in stats.__all__
    assert stats.group_signflip.__module__ == stats.group_signflip_time.__module__ == "seegma.stats.group"
