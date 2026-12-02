"""Decoding, FIR encoding models, MUA, plotting, and the package surface."""

import numpy as np
import pytest

# --------------------------------------------------------------------------- decoding

def test_decoder_recovers_a_planted_effect_and_is_null_on_noise():
    pytest.importorskip("sklearn")
    from seegma.decoding import decode, window_features

    rng = np.random.default_rng(0)
    n, n_ch, n_t = 80, 12, 30
    y = np.r_[np.zeros(40), np.ones(40)].astype(int)
    times = np.linspace(-0.5, 1.0, n_t)

    ep = rng.normal(size=(n, n_ch, n_t))
    ep[np.ix_(np.flatnonzero(y == 1), np.arange(4),
              np.flatnonzero((times > 0.1) & (times < 0.5)))] += 1.0
    X = window_features(ep, times, (0.1, 0.5))
    res = decode(X, y, n_perms=60, seed=0)
    assert res["auc"] > 0.8 and res["p_perm"] < 0.05

    Xn = window_features(rng.normal(size=(n, n_ch, n_t)), times, (0.1, 0.5))
    assert decode(Xn, y, n_perms=60, seed=0)["p_perm"] > 0.05


@pytest.mark.slow
def test_time_resolved_null_has_the_shape_the_group_test_needs_and_the_observed_curve_beats_it():
    pytest.importorskip("sklearn")
    from seegma.decoding import time_resolved_auc, time_resolved_auc_null

    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 25)
    times = np.arange(8) / 10
    ep = rng.normal(size=(50, 4, 8))
    ep[y == 1, :, 3:6] += 1.5
    auc, _ = time_resolved_auc(ep, times, y, n_splits=4)
    null = time_resolved_auc_null(ep, times, y, n_perms=40, n_splits=4, seed=1)
    assert null.shape == (40, 8)
    assert (auc[3:6] > np.quantile(null[:, 3:6], 0.95, axis=0)).all()
    assert np.array_equal(null, time_resolved_auc_null(ep, times, y, n_perms=40, n_splits=4, seed=1))
    groups = np.tile(np.arange(5), 10)
    assert time_resolved_auc_null(ep, times, y, n_perms=3, n_splits=4, groups=groups).shape == (3, 8)


def test_generalisation_null_has_one_matrix_per_permutation():
    pytest.importorskip("sklearn")
    from seegma.decoding import generalisation_matrix_null

    rng = np.random.default_rng(0)
    null = generalisation_matrix_null(rng.normal(size=(40, 3, 4)), np.arange(4) / 10,
                                      np.repeat([0, 1], 20), n_perms=3, n_splits=4)
    assert null.shape == (3, 4, 4)


@pytest.mark.slow
def test_group_test_of_a_decoding_time_course_from_each_subjects_own_null():
    # Subjects decode a planted window; the group test takes each one's permuted time courses as the
    # null (cross-validated AUC is not centred on 0.5) and finds the window.
    pytest.importorskip("sklearn")
    pytest.importorskip("mne")
    from seegma.decoding import time_resolved_auc, time_resolved_auc_null
    from seegma.stats import permutation_cluster_nulls

    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    times = np.arange(10) / 10
    observed, nulls = [], []
    for s in range(5):
        ep = rng.normal(size=(40, 4, 10))
        ep[y == 1, :, 4:8] += 1.2
        observed.append(time_resolved_auc(ep, times, y, n_splits=4, seed=s)[0])
        nulls.append(time_resolved_auc_null(ep, times, y, n_perms=100, n_splits=4, seed=s))
    res = permutation_cluster_nulls(np.array(observed), np.array(nulls), n_draws=200, seed=0)
    assert res["significant"].tolist() == [True]
    assert res["zmap"][0, 4:8].min() > 2 > res["zmap"][0, :2].max()


def test_decoders_take_any_two_class_coding():
    # labels 1/2 used to give NaN (np.bincount(y).min() is 0, so no fold), strings an error
    pytest.importorskip("sklearn")
    from seegma.decoding import cv_auc, decode, generalisation_matrix, time_resolved_auc

    rng = np.random.default_rng(3)
    y01 = np.repeat([0, 1], 40)
    X = rng.normal(size=(80, 6)) + y01[:, None] * 1.5
    auc = cv_auc(X, y01)[0]
    assert auc > 0.8
    for coding in (y01 + 1, np.where(y01, "unseen", "seen"), np.where(y01, 7.5, -2.0)):
        assert cv_auc(X, coding)[0] == auc
    assert decode(X, y01 + 1, n_perms=20)["auc"] == auc

    ep = np.repeat(X[:, :, None], 3, axis=2)
    assert np.allclose(time_resolved_auc(ep, np.arange(3.0), y01 + 1)[0], auc)
    assert np.allclose(np.diag(generalisation_matrix(ep, np.arange(3.0), y01 + 1)), auc)

    with pytest.raises(ValueError, match="two classes"):
        cv_auc(X, np.arange(80) % 3)


def test_cv_auc_folds_never_exceed_the_groups():
    pytest.importorskip("sklearn")
    from seegma.decoding import cv_auc

    rng = np.random.default_rng(4)
    y = np.tile([0, 1], 40)
    X = rng.normal(size=(80, 4)) + y[:, None]
    auc, scores = cv_auc(X, y, n_splits=5, groups=np.repeat([1, 2, 3], [27, 27, 26]))
    assert np.isfinite(auc) and np.isfinite(scores).all()
    # with groups, the folds are stratified and seeded: another seed, other folds, the same groups whole
    groups = np.repeat(np.arange(8), 10)
    a = cv_auc(X, y, n_splits=4, groups=groups, seed=0)[1]
    b = cv_auc(X, y, n_splits=4, groups=groups, seed=1)[1]
    assert np.array_equal(a, cv_auc(X, y, n_splits=4, groups=groups, seed=0)[1]) and not np.array_equal(a, b)


def test_half_width_is_measured_around_the_trough_only():
    from seegma.spikes import waveform_metrics

    t = np.arange(-30, 61) / 30000.0
    wave = -100 * np.exp(-0.5 * (t / 1.5e-4) ** 2) + 40 * np.exp(-0.5 * ((t - 5e-4) / 2.5e-4) ** 2)
    alone = waveform_metrics(np.tile(wave, (10, 1)), 30000.0)["half_width_s"]
    # a second, smaller negative lobe late in the window: the width of the trough does not change
    second = wave - 60 * np.exp(-0.5 * ((t - 1.5e-3) / 1.5e-4) ** 2)
    assert waveform_metrics(np.tile(second, (10, 1)), 30000.0)["half_width_s"] == alone


def test_transfer_correlation_reads_out_a_continuous_variable():
    pytest.importorskip("sklearn")
    from seegma.decoding import fit_frozen, transfer_correlation

    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(40), np.ones(40)].astype(int)
    X = rng.normal(size=(80, 6)) + y[:, None] * np.r_[3.0, 3.0, 0, 0, 0, 0]
    clf = fit_frozen(X, y)

    intensity = rng.uniform(0, 1, 60)
    Xt = rng.normal(size=(60, 6)) + intensity[:, None] * np.r_[3.0, 3.0, 0, 0, 0, 0]
    rho, p, scores = transfer_correlation(clf, Xt, intensity)
    assert rho > 0.5 and p < 0.01 and scores.shape == (60,)


def test_time_resolved_auc_peaks_inside_the_effect():
    pytest.importorskip("sklearn")
    from seegma.decoding import time_resolved_auc

    rng = np.random.default_rng(2)
    times = np.linspace(-0.5, 1.0, 24)
    y = np.r_[np.zeros(40), np.ones(40)].astype(int)
    ep = rng.normal(size=(80, 8, times.size))
    ep[np.ix_(np.flatnonzero(y == 1), np.arange(8),
              np.flatnonzero((times > 0.2) & (times < 0.6)))] += 1.5

    aucs, centres = time_resolved_auc(ep, times, y, seed=0)
    assert np.nanargmax(aucs) in np.flatnonzero((centres > 0.2) & (centres < 0.6))


# --------------------------------------------------------------------------- FIR

def test_fir_design_shape_and_kernel_recovery():
    from seegma.fir import build_design, fit_kernels, kernel_of, window_mean

    sfreq, n = 100.0, 4000
    rng = np.random.default_rng(3)
    onsets = np.sort(rng.choice(np.arange(50, n - 200), 60, replace=False))

    X, names, fam, lag = build_design({"stim": onsets}, n, sfreq,
                                      tmin=0.0, tmax=0.5)
    n_lags = int(0.5 * sfreq) + 1
    assert X.shape == (n, n_lags + 1)                     # + intercept
    assert names[-1] == "intercept"

    truth = np.exp(-((np.arange(n_lags) / sfreq - 0.2) ** 2) / 0.005)
    y = np.zeros((1, n))
    for o in onsets:
        y[0, o:o + n_lags] += truth[:max(0, min(n_lags, n - o))][:n - o]
    y += rng.normal(0, 0.05, y.shape)

    beta, _ = fit_kernels(X, y)
    lags, vals = kernel_of(beta, fam, lag, "stim")
    assert np.corrcoef(vals[:, 0], truth)[0, 1] > 0.95
    assert window_mean(lags, vals, (0.15, 0.25))[0] > window_mean(lags, vals, (0.4, 0.5))[0]


def test_window_slope_separates_a_ramp_from_a_step_of_the_same_mean():
    from seegma.fir import window_mean, window_slope
    lags = np.linspace(0.0, 1.0, 101)
    ramp, step = 2.0 * lags, np.ones_like(lags)
    assert np.isclose(window_mean(lags, ramp, (0.0, 1.0)), window_mean(lags, step, (0.0, 1.0)))
    assert np.isclose(window_slope(lags, ramp, (0.0, 1.0)), 2.0)
    assert np.isclose(window_slope(lags, step, (0.0, 1.0)), 0.0)
    kernels = np.column_stack([ramp, step, ramp + 5.0])          # one column per channel
    assert np.allclose(window_slope(lags, kernels, (0.2, 0.8)), [2.0, 0.0, 2.0])   # an offset changes nothing
    with pytest.raises(ValueError, match="selects 1 lags"):
        window_slope(lags, ramp, (0.0, 0.005))


def test_sliding_windows_cover_the_range_and_stop_at_its_end():
    from seegma.fir import sliding_windows
    windows = sliding_windows(-0.5, 2.0, 0.5, 0.25)
    assert len(windows) == 9 and windows[0] == (-0.5, 0.0) and windows[-1] == (1.5, 2.0)
    assert all(np.isclose(end - start, 0.5) for start, end in windows)
    assert sliding_windows(0.0, 1.0, 2.0, 0.5) == []             # a window longer than the range: none


def test_centred_gram_is_the_correlation_of_the_columns_and_ignores_the_intercept():
    from seegma.fir import centred_gram
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    b = a + 0.5 * rng.normal(size=500)
    X = np.column_stack([np.ones(500), a, b, 3.0 * a + 7.0])
    gram = centred_gram(X)
    assert np.allclose(gram[1:, 1:], np.corrcoef(X[:, 1:].T))
    assert np.isclose(gram[1, 3], 1.0)                           # a column rescaled and shifted: the same
    assert np.isnan(gram[0]).all() and np.isnan(gram[:, 0]).all()    # the constant has no scale


@pytest.mark.slow
def test_vif_flags_a_collinear_design():
    from seegma.fir import build_design, vif

    sfreq, n = 100.0, 3000
    rng = np.random.default_rng(4)
    stim = np.sort(rng.choice(np.arange(50, n - 200), 40, replace=False))

    yoked = stim + int(0.1 * sfreq)                        # fixed delay: unidentifiable
    X, names, _, _ = build_design({"stim": stim, "motor": yoked}, n, sfreq,
                                  tmin=0.0, tmax=0.3)
    worst_yoked = np.nanmax(vif(X, names))

    jittered = stim + rng.integers(5, 60, stim.size)       # jitter breaks it
    Xj, namesj, _, _ = build_design({"stim": stim, "motor": jittered}, n, sfreq,
                                    tmin=0.0, tmax=0.3)
    assert worst_yoked > np.nanmax(vif(Xj, namesj))


def test_contrast_efficiency_prefers_the_identifiable_design():
    from seegma.fir import build_design, contrast_efficiency

    sfreq, n = 100.0, 3000
    rng = np.random.default_rng(5)
    stim = np.sort(rng.choice(np.arange(50, n - 200), 40, replace=False))

    def eff(motor):
        X, _, fam, _ = build_design({"stim": stim, "motor": motor}, n, sfreq,
                                    tmin=0.0, tmax=0.3)
        c = np.zeros(X.shape[1])
        c[fam == "stim"] = 1.0 / (fam == "stim").sum()
        c[fam == "motor"] = -1.0 / (fam == "motor").sum()
        return contrast_efficiency(X, c)

    assert eff(stim + rng.integers(5, 60, stim.size)) > eff(stim + 10)


# --------------------------------------------------------------------------- spikes

def test_bandpass_mua_keeps_the_spike_band_and_refuses_a_rate_too_low():
    from seegma.spikes import bandpass_mua
    sfreq = 10000.0
    t = np.arange(int(sfreq)) / sfreq
    slow, fast = np.sin(2 * np.pi * 20 * t), np.sin(2 * np.pi * 1000 * t)
    out = bandpass_mua(np.vstack([slow, fast, slow + fast]), sfreq)
    middle = slice(1000, -1000)
    assert out.shape == (3, t.size)
    assert out[0, middle].std() < 0.01 * slow.std()                  # 20 Hz: removed
    assert abs(out[1, middle].std() / fast.std() - 1) < 0.02         # 1 kHz: kept
    assert np.allclose(out[2, middle], out[1, middle], atol=0.02)
    with pytest.raises(ValueError, match="not representable"):
        bandpass_mua(slow, 512.0)                                    # 0.45 x 512 Hz is below 300 Hz


def test_mua_crossings_respect_threshold_scope_and_refractory():
    from seegma.spikes import epoch_crossings, firing_rate, psth

    sfreq = 30000.0
    rng = np.random.default_rng(6)
    times = np.arange(int(1.0 * sfreq)) / sfreq - 0.5
    n_tr = 40
    x = rng.normal(0, 1.0, (n_tr, times.size))

    post = np.flatnonzero(times > 0.05)
    for tr in range(n_tr):
        for k in rng.choice(post, 25, replace=False):
            x[tr, k] -= 12.0

    spikes, thr = epoch_crossings(x, times, sfreq, k=5.0, scope="prestim")
    assert thr.shape == (n_tr,)
    rate_post = firing_rate(spikes, (0.05, 0.5)).mean()
    rate_pre = firing_rate(spikes, (-0.5, -0.05)).mean()
    assert rate_post > 5 * max(rate_pre, 1e-6)

    rate, centres = psth(spikes, times, bin_s=0.05)
    assert rate[centres > 0.1].mean() > rate[centres < -0.1].mean()

    for st in spikes:
        if st.size > 1:
            assert np.min(np.diff(st)) >= 1.0 / sfreq


def test_isi_violations_and_waveform_metrics():
    from seegma.spikes import isi_violations, stability, waveform_metrics

    clean = np.arange(0, 10, 0.05)
    assert isi_violations(clean) == 0.0
    contaminated = np.sort(np.r_[clean, clean + 0.0005])
    assert isi_violations(contaminated) > 0.4
    # every interval below the refractory period counts, up to it: 1.8 ms is within 2 ms
    late = np.sort(np.r_[clean, clean[::4] + 0.0018])
    assert isi_violations(late) == pytest.approx(0.2, abs=0.01)
    assert isi_violations(late, refractory_s=0.0015) == 0.0

    t = np.linspace(-1, 1, 64)
    wf = np.tile(-np.exp(-t ** 2 / 0.02) + 0.4 * np.exp(-(t - 0.4) ** 2 / 0.05), (50, 1))
    m = waveform_metrics(wf, 30000.0)
    assert m["peak_to_trough_s"] > 0 and m["n_spikes"] == 50

    st = stability(np.r_[np.arange(0, 5, 0.1)], duration_s=10.0, n_bins=10)
    assert st["empty_bin_fraction"] == 0.5


# --------------------------------------------------------------------------- viz

def test_plots_are_smoke_testable_headless():
    plt = pytest.importorskip("matplotlib")
    plt.use("Agg")
    import matplotlib.pyplot as pp

    from seegma.viz import (channel_time_image, condition_timecourse,
                                effect_scatter, model_timecourse)

    rng = np.random.default_rng(7)
    times = np.linspace(-0.5, 1.0, 40)
    data = rng.normal(size=(60, 40))
    labels = rng.choice(["hit", "miss"], 60)

    fig, axes = pp.subplots(2, 2)
    condition_timecourse(times, data, labels, ax=axes[0, 0],
                         sig_mask=times > 0.5)
    model_timecourse(times, {"hit": (data[:30].mean(0), np.full(40, 0.1)),
                             "miss": data[30:].mean(0)}, ax=axes[0, 1])
    channel_time_image(times, rng.normal(size=(8, 40)),
                       ch_names=[f"A{i}-A{i+1}" for i in range(8)],
                       sig=rng.random((8, 40)) > 0.9, ax=axes[1, 0])
    effect_scatter(rng.normal(size=50), rng.normal(size=50),
                   subjects=rng.choice(["s1", "s2"], 50), ax=axes[1, 1])
    pp.close(fig)


# --------------------------------------------------------------------------- surface

def test_lazy_subpackage_import():
    import seegma

    assert seegma.__version__
    assert hasattr(seegma, "stats")
    assert "preprocess" in dir(seegma)
    # the top-level modules too, not only the subpackages (seegma.bids raised AttributeError)
    for name in ("bids", "naming", "triggers", "log", "dialogs"):
        assert name in dir(seegma)
    assert callable(seegma.naming.rename_channels)
    with pytest.raises(AttributeError):
        seegma.not_a_subpackage


# --------------------------------------------------------------------------- glass brain

def test_palette_is_deterministic_and_grey_free():
    from seegma.viz import PALETTE, hemisphere_alpha, palette_for

    labels = ["STG", "Insula", "VC", "STG"]
    assert palette_for(labels) == palette_for(list(reversed(labels)))
    assert len(set(palette_for(labels).values())) == 3

    # grey would vanish into the all-channel backdrop
    for hexcol in PALETTE:
        r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
        assert max(r, g, b) - min(r, g, b) > 20, f"{hexcol} is too close to grey"

    assert hemisphere_alpha("L") > hemisphere_alpha("R")


def test_bipolar_midpoints_and_missing_contacts():
    from seegma.viz import bipolar_midpoints

    coords = {"A1": [0, 0, 0], "A2": [10, 0, 0], "A3": [20, 0, 0]}
    out = bipolar_midpoints(["A1-A2", "A2-A3", "A9-A10", "rubbish"], coords)
    assert np.allclose(out[0], [5, 0, 0]) and np.allclose(out[1], [15, 0, 0])
    assert np.isnan(out[2]).all(), "missing contact must not be guessed"
    assert np.isnan(out[3]).all(), "unparseable name must not be guessed"


def test_group_marker_specs_rings_the_centroid():
    from seegma.viz import group_marker_specs

    coords = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0], [-30, 5, 5.]])
    groups = np.array(["STG", "STG", "STG", "VC"])
    grey, colored, ringed = group_marker_specs(
        coords, groups, ring=["STG"], size_effect={"STG": 1.0}, base_size=40)

    assert len(grey) == 4
    assert {c["label"] for c in colored} == {"STG", "VC"}
    stg = next(c for c in colored if c["label"] == "STG")
    assert len(stg["coords"]) == 3 and stg["size"] > 40      # scaled by size_effect
    assert len(ringed) == 1 and ringed[0]["coords"].shape == (1, 3)
    assert np.allclose(ringed[0]["coords"][0], [10, 0, 0])   # the centroid


def test_glass_brain_renders_headless(tmp_path):
    pytest.importorskip("nilearn")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as pp

    from seegma.viz import (brain_groups_2d, brain_groups_2d_compact,
                                brain_values_2d, group_marker_specs,
                                legend_handles, palette_for)

    rng = np.random.default_rng(0)
    coords = rng.uniform([-60, -90, -40], [60, 60, 70], size=(80, 3))
    groups = rng.choice(["STG", "Insula", "VC"], 80)
    values = rng.normal(size=80)
    sig = np.abs(values) > 1.0
    coords[3] = np.nan                                        # must be tolerated

    fig = pp.figure(figsize=(12, 4))
    disp = brain_values_2d(coords, values, significant=sig, figure=fig,
                              cbar_label="t", title="continuous")
    assert disp.n_dropped == 1
    fig.savefig(tmp_path / "values.png", dpi=60)
    pp.close(fig)

    grey, colored, ringed = group_marker_specs(coords, groups, ring=["STG"])
    fig, ax = pp.subplots(figsize=(12, 4))
    brain_groups_2d(coords_grey=grey, colored=colored, ringed=ringed,
                      figure=fig, axes=ax, title="categorical")
    ax.legend(handles=legend_handles(palette_for(groups)), frameon=False)
    fig.savefig(tmp_path / "panel.png", dpi=60)
    pp.close(fig)

    fig = pp.figure(figsize=(6, 6))
    gs = fig.add_gridspec(1, 1)
    top, bot = brain_groups_2d_compact(fig, gs[0], coords_grey=grey, colored=colored,
                               ringed=ringed, title="compact")
    assert top is not bot
    fig.savefig(tmp_path / "compact.png", dpi=60)
    pp.close(fig)

    for name in ("values.png", "panel.png", "compact.png"):
        assert (tmp_path / name).stat().st_size > 5000


# --------------------------------------------------------------------------- 3D brain

class _FakeBrain:
    """Stands in for mne.viz.Brain, so the 3D logic is testable without a
    700 MB fsaverage download or a GL context."""

    def __init__(self):
        self.foci, self.views, self.closed = [], [], False

    def add_foci(self, coords, hemi=None, **kw):
        self.foci.append({"coords": np.asarray(coords, float), "hemi": hemi, **kw})

    def show_view(self, *a, **k):
        self.views.append((a, k))

    def screenshot(self):
        return np.zeros((40, 60, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


def test_add_foci_splits_on_the_sign_of_x():
    from seegma.viz.brain import _add_foci

    b = _FakeBrain()
    _add_foci(b, [[-10, 0, 0], [-20, 0, 0], [30, 0, 0], [np.nan, 0, 0]], "red")
    hemis = {f["hemi"]: len(f["coords"]) for f in b.foci}
    assert hemis == {"lh": 2, "rh": 1}, "a focus on the wrong hemisphere is misplaced, not rejected"

    b2 = _FakeBrain()
    _add_foci(b2, np.empty((0, 3)), "red")
    assert b2.foci == []


def test_brain_values_3d_dims_and_bins():
    from seegma.viz import brain_values_3d

    rng = np.random.default_rng(0)
    coords = rng.uniform([-60, -90, -40], [60, 60, 70], size=(60, 3))
    values = rng.normal(size=60)
    sig = np.abs(values) > 0.5

    b = _FakeBrain()
    out = brain_values_3d(coords, values, significant=sig, n_colors=8, brain=b)
    assert out is b and not b.closed, "an injected Brain must not be closed"

    # non-significant channels drawn once, in the neutral colour, smaller
    dim = [f for f in b.foci if f["color"] == "0.25"]
    assert dim and all(f["scale_factor"] < 0.6 for f in dim)
    # significant channels quantised into at most n_colors bins (x2 hemispheres)
    coloured = [f for f in b.foci if f["color"] != "0.25"]
    assert 0 < len(coloured) <= 8 * 2
    assert all(isinstance(f["color"], tuple) for f in coloured)   # RGBA


def test_brain_groups_3d_takes_the_same_specs_as_2d():
    from seegma.viz import brain_groups_3d, group_marker_specs

    coords = np.array([[-10, 0, 0], [-20, 0, 0], [30, 0, 0], [40, 0, 0.]])
    groups = np.array(["STG", "STG", "STG", "VC"])
    sides = np.array(["L", "L", "R", "R"])
    grey, colored, ringed = group_marker_specs(coords, groups, ring=["STG"], sides=sides)

    b = _FakeBrain()
    assert brain_groups_3d(coords_grey=grey, colored=colored, ringed=ringed, brain=b) is b
    assert any(f["color"] == "0.6" for f in b.foci), "grey backdrop drawn"
    assert len(b.foci) > 2


def test_tile_views_captures_and_closes():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as pp

    from seegma.viz import tile_views

    b = _FakeBrain()
    fig = tile_views(b, title="four views")
    assert len(b.views) == 4 and b.closed
    assert len(fig.axes) >= 4
    pp.close(fig)

    b2 = _FakeBrain()
    pp.close(tile_views(b2, views=[("dorsal", "Dorsal")], close=False))
    assert not b2.closed


def test_dispatchers_validate_mode():
    from seegma.viz import brain_groups, brain_values

    with pytest.raises(ValueError, match="'2d' or '3d'"):
        brain_values(np.zeros((2, 3)), np.zeros(2), mode="surface")
    with pytest.raises(ValueError, match="'2d' or '3d'"):
        brain_groups(mode="nope")


def test_dispatcher_reaches_the_3d_backend():
    from seegma.viz import brain_groups

    b = _FakeBrain()
    assert brain_groups(coords_grey=[[-5, 0, 0]], mode="3d", brain=b) is b
    assert len(b.foci) == 1
