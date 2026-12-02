"""Spectra and band power, seed-target connectivity, crossnobis RSA."""

import numpy as np
import pytest

from seegma.connectivity import (connectivity_permutation,
                                     spectral_connectivity)
from seegma.rsa import (categorical_rdm, crossnobis_rdm,
                            crossnobis_timecourse, graded_rdm, rdm_regression,
                            rdm_vector, rsa_timecourse)
from seegma.stats import fdr_bh, maxstat_p
from seegma.spectral import (SPECTRAL_BANDS, band_power, morlet_tfr,
                                 spectral_parameters, welch_psd)

SFREQ = 256.0


def sine_plus_noise(freq, n_times, sfreq=SFREQ, amp=5.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / sfreq
    return amp * np.sin(2 * np.pi * freq * t) + rng.normal(size=n_times)


# --------------------------------------------------------------------------- PSD

def test_welch_psd_peaks_at_the_injected_frequency():
    data = sine_plus_noise(10.0, int(20 * SFREQ))[None, :]
    psd, freqs = welch_psd(data, SFREQ, fmin=1, fmax=80)
    assert psd.shape == (1, freqs.size)
    assert abs(freqs[psd[0].argmax()] - 10.0) < 0.6


LOW_BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
             "beta": (13.0, 30.0), "lowGamma": (30.0, 50.0)}
# specparam is fitted from 2 Hz, so the band set it scores must start there too.
FIT_BANDS = {k: v for k, v in LOW_BANDS.items() if k != "delta"}


def test_band_power_is_per_channel_and_finds_the_right_band():
    data = np.vstack([sine_plus_noise(10.0, int(20 * SFREQ), seed=0),   # alpha
                      sine_plus_noise(20.0, int(20 * SFREQ), seed=1)])  # beta
    out = band_power(data, SFREQ, bands=LOW_BANDS)

    assert all(v.shape == (2,) for v in out.values())
    assert out["alpha"][0] > out["beta"][0]
    assert out["beta"][1] > out["alpha"][1]


def test_band_power_range_defaults_to_the_span_of_the_bands():
    data = sine_plus_noise(10.0, int(20 * SFREQ))[None, :]
    assert set(band_power(data, SFREQ, bands=LOW_BANDS)) == set(LOW_BANDS)


def test_welch_refuses_a_range_above_nyquist():
    # The default SPECTRAL_BANDS reach 150 Hz, which 256 Hz data cannot support.
    data = sine_plus_noise(10.0, int(10 * SFREQ))[None, :]
    with pytest.raises(ValueError, match="above the Nyquist frequency"):
        band_power(data, SFREQ)


def test_band_power_refuses_a_band_outside_the_spectrum():
    data = sine_plus_noise(10.0, int(10 * SFREQ))[None, :]
    with pytest.raises(ValueError, match="outside the requested spectrum"):
        band_power(data, SFREQ, bands={"highGamma": (70.0, 150.0)}, fmin=0.5, fmax=40)


def test_spectral_bands_are_single_edges_not_sub_band_lists():
    # preprocess.BANDS maps to a list of sub-bands; confusing the two silently
    # changes the shape of everything downstream.
    assert all(len(v) == 2 and np.isscalar(v[0]) for v in SPECTRAL_BANDS.values())


# --------------------------------------------------------------------------- specparam

def test_spectral_parameters_recovers_a_known_aperiodic_slope():
    pytest.importorskip("specparam")
    rng = np.random.default_rng(0)
    # Pink-ish noise: exponent should come back clearly positive.
    n = int(60 * SFREQ)
    white = rng.normal(size=n)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / SFREQ)
    spec[1:] /= f[1:]                      # 1/f amplitude -> exponent 2 in power
    data = np.fft.irfft(spec, n)[None, :]

    out = spectral_parameters(data, SFREQ, bands=FIT_BANDS, fmin=2, fmax=50)
    assert out["fit_ok"]
    assert out["aperiodic_exponent"] > 1.0
    assert 0.0 <= out["r_squared"] <= 1.0


def test_spectral_parameters_reports_failure_rather_than_pretending():
    pytest.importorskip("specparam")
    out = spectral_parameters(np.zeros((1, int(10 * SFREQ))), SFREQ,
                              bands=FIT_BANDS, fmin=2, fmax=50)
    assert set(out) >= {"fit_ok", "aperiodic_exponent", "r_squared"}
    if not out["fit_ok"]:
        assert np.isnan(out["aperiodic_exponent"])


# --------------------------------------------------------------------------- TFR

def test_morlet_tfr_shape_and_padding_slice():
    pytest.importorskip("mne")
    data = sine_plus_noise(10.0, int(8 * SFREQ))[None, :]
    freqs = np.array([8.0, 10.0, 12.0])
    power, keep = morlet_tfr(data, SFREQ, freqs, n_cycles=5.0, pad_s=1.0)

    assert power.shape == (1, 3, data.shape[-1])
    assert power[:, :, keep].shape[-1] == data.shape[-1] - 2 * int(SFREQ)
    per_freq = power[0][:, keep].mean(axis=1)          # mean over time, per frequency
    assert freqs[per_freq.argmax()] == 10.0


def test_morlet_tfr_rejects_padding_that_eats_the_segment():
    pytest.importorskip("mne")
    with pytest.raises(ValueError, match="removes the whole segment"):
        morlet_tfr(np.zeros((1, 100)), SFREQ, [10.0], pad_s=1.0)


# --------------------------------------------------------------------------- connectivity

def test_connectivity_is_higher_for_a_coupled_pair():
    pytest.importorskip("mne_connectivity")
    rng = np.random.default_rng(0)
    n = int(60 * SFREQ)
    t = np.arange(n) / SFREQ
    common = np.sin(2 * np.pi * 10 * t)

    seed_sig = common + 0.5 * rng.normal(size=n)
    coupled = common + 0.5 * rng.normal(size=n)      # shares the 10 Hz driver
    independent = rng.normal(size=n)

    data = np.vstack([seed_sig, coupled, independent])
    names = ["seed", "coupled", "independent"]
    df = spectral_connectivity(data, SFREQ, seed=["seed"],
                               target=["coupled", "independent"],
                               metrics=("coh",), bands={"alpha": (8.0, 13.0)},
                               epoch_dur=3.0, ch_names=names)

    assert list(df.columns) == ["metric", "band", "seed", "target", "value"]
    assert len(df) == 2
    value = df.set_index("target")["value"]
    assert value["coupled"] > value["independent"]


def test_connectivity_accepts_indices_and_rejects_unknown_metrics():
    pytest.importorskip("mne_connectivity")
    rng = np.random.default_rng(1)
    data = rng.normal(size=(3, int(30 * SFREQ)))

    df = spectral_connectivity(data, SFREQ, seed=[0], target=[1, 2],
                               bands={"alpha": (8.0, 13.0)})
    assert set(df["target"]) == {1, 2}

    with pytest.raises(ValueError, match="unknown metrics"):
        spectral_connectivity(data, SFREQ, seed=[0], target=[1], metrics=("nope",))


def test_connectivity_refuses_a_segment_shorter_than_one_epoch():
    pytest.importorskip("mne_connectivity")
    with pytest.raises(ValueError, match="shorter than one"):
        spectral_connectivity(np.zeros((2, 100)), SFREQ, seed=[0], target=[1],
                              epoch_dur=3.0)


def test_connectivity_refuses_a_band_above_nyquist():
    # the default bands reach 150 Hz: at 256 Hz, "highGamma" would be 70-128 Hz under the name of 70-150
    pytest.importorskip("mne_connectivity")
    data = np.random.default_rng(0).normal(size=(2, int(SFREQ) * 30))
    with pytest.raises(ValueError, match="above the Nyquist"):
        spectral_connectivity(data, SFREQ, seed=[0], target=[1])
    with pytest.raises(ValueError, match="above the Nyquist"):
        connectivity_permutation(data, SFREQ, seed=[0], target=[1], n_perms=2)
    table = spectral_connectivity(data, SFREQ, seed=[0], target=[1], bands={"gamma": (30.0, 128.0)})
    assert len(table) == 1


def test_connectivity_refuses_a_channel_that_is_both_seed_and_target():
    pytest.importorskip("mne_connectivity")
    data = np.random.default_rng(0).normal(size=(3, int(30 * SFREQ)))
    with pytest.raises(ValueError, match="both seed and target"):
        spectral_connectivity(data, SFREQ, seed=[0], target=[0, 1])


# --------------------------------------------------------------------------- null

def coupled_triplet(n_sec=120, seed=0):
    """Channels 0 and 1 share an alpha-band drive; channel 2 is independent.

    The drive is band-limited noise rather than a sine on purpose. A pure tone
    has the same phase difference in every epoch, which the epoch shuffle
    cannot disturb, so the surrogate would reproduce the observed coherence and
    the test would have no power. Real oscillations drift in phase, which is
    the regime the null is built for.
    """
    from scipy.signal import butter, filtfilt

    rng = np.random.default_rng(seed)
    n = int(n_sec * SFREQ)
    b, a = butter(4, [8 / (SFREQ / 2), 13 / (SFREQ / 2)], btype="band")
    drive = filtfilt(b, a, rng.normal(size=n))
    drive /= drive.std()
    return np.vstack([drive + rng.normal(size=n),
                      drive + rng.normal(size=n),
                      rng.normal(size=n)])


def test_a_stationary_shared_tone_is_not_called_connectivity():
    # The documented blind spot, pinned so it cannot change silently: a shared
    # sine has a constant phase difference, the shuffle preserves it, and the
    # surrogate matches the observation. This is what keeps a shared line
    # artifact from being reported as coupling.
    pytest.importorskip("mne_connectivity")
    rng = np.random.default_rng(0)
    n = int(120 * SFREQ)
    tone = np.sin(2 * np.pi * 10 * np.arange(n) / SFREQ)
    data = np.vstack([tone + rng.normal(size=n), tone + rng.normal(size=n)])

    table, _ = connectivity_permutation(
        data, SFREQ, seed=[0], target=[1], bands={"alpha": (8.0, 13.0)},
        n_perms=40, random_state=0)

    assert table["value"][0] > 0.5      # the raw coherence is large
    assert table["p_surrogate"][0] > 0.05         # and the null reproduces it


def test_permutation_separates_a_real_coupling_from_an_independent_pair():
    pytest.importorskip("mne_connectivity")
    table, null = connectivity_permutation(
        coupled_triplet(), SFREQ, seed=[0], target=[1, 2],
        bands={"alpha": (8.0, 13.0)}, n_perms=60, random_state=0)

    assert null.shape == (60, len(table))
    coupled, independent = table.iloc[0], table.iloc[1]
    assert coupled["p_surrogate"] < 0.05
    assert independent["p_surrogate"] > 0.05
    assert coupled["z"] > independent["z"]


def test_null_is_centred_on_what_unrelated_signals_give():
    pytest.importorskip("mne_connectivity")
    rng = np.random.default_rng(1)
    data = rng.normal(size=(2, int(120 * SFREQ)))
    table, null = connectivity_permutation(
        data, SFREQ, seed=[0], target=[1], bands={"alpha": (8.0, 13.0)},
        n_perms=60, random_state=0)

    # Independent signals: the observed value sits inside the surrogate spread,
    # which is the point -- a raw coherence here is far from zero.
    assert table["value"][0] > 0.01
    assert abs(table["z"][0]) < 3.0
    assert table["p_surrogate"][0] > 0.01


def test_null_composes_with_the_existing_correction_helpers():
    pytest.importorskip("mne_connectivity")
    table, null = connectivity_permutation(
        coupled_triplet(), SFREQ, seed=[0], target=[1, 2],
        bands={"alpha": (8.0, 13.0)}, n_perms=40, random_state=0)

    fw = maxstat_p(np.abs(table["value"].to_numpy()), null)
    assert fw.shape == (len(table),)
    assert fw[0] < fw[1]

    reject, adj = fdr_bh(table["p_surrogate"].to_numpy())
    assert reject.shape == (len(table),) and adj.shape == (len(table),)


def test_permutation_rejects_a_nonsense_perm_count():
    pytest.importorskip("mne_connectivity")
    with pytest.raises(ValueError, match="n_perms must be"):
        connectivity_permutation(coupled_triplet(n_sec=10), SFREQ, seed=[0],
                                 target=[1], n_perms=0,
                                 bands={"alpha": (8.0, 13.0)})


# --------------------------------------------------------------------------- RSA

def test_crossnobis_is_near_zero_when_conditions_do_not_differ():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 12))
    labels = np.repeat([0, 1, 2, 3], 50)
    D, conditions = crossnobis_rdm(X, labels, n_splits=40, seed=0)

    assert conditions.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(D, D.T)
    np.testing.assert_allclose(np.diag(D), 0.0)
    # Unbiased: the null is zero, and it is allowed to go negative.
    assert abs(rdm_vector(D).mean()) < 0.5


def test_crossnobis_grows_with_true_separation():
    rng = np.random.default_rng(0)
    n_per, n_feat = 60, 10
    labels = np.repeat([0, 1, 2], n_per)
    offsets = {0: 0.0, 1: 1.0, 2: 4.0}
    X = np.vstack([rng.normal(loc=offsets[c], size=(n_per, n_feat)) for c in [0, 1, 2]])

    D, _ = crossnobis_rdm(X, labels, n_splits=40, seed=0)
    assert D[0, 2] > D[0, 1] > 0


def test_crossnobis_across_runs_ignores_patterns_of_one_run():
    # Each run gives each condition its own random pattern, with no difference common to the runs:
    # random halves share every run, so the run patterns pass for a distance; halves made of
    # different runs do not.
    pytest.importorskip("sklearn")
    within, across = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        runs, labels = np.repeat(np.arange(4), 40), np.tile(np.repeat([0, 1], 20), 4)
        X = rng.normal(0, 1, (4, 2, 20))[runs, labels] + rng.normal(0, 1, (160, 20))
        within.append(crossnobis_rdm(X, labels)[0][0, 1])
        across.append(crossnobis_rdm(X, labels, groups=runs)[0][0, 1])
    assert np.mean(within) > 5
    assert abs(np.mean(across)) < 2.5


def test_crossnobis_groups_must_split_every_condition():
    pytest.importorskip("sklearn")
    X = np.random.default_rng(0).normal(size=(40, 5))
    labels = np.repeat([0, 1], 20)
    with pytest.raises(ValueError, match="two groups"):
        crossnobis_rdm(X, labels, groups=np.zeros(40))
    with pytest.raises(ValueError, match="both sides"):
        crossnobis_rdm(X, labels, groups=labels)      # each condition in one run only


def test_crossnobis_refuses_a_condition_it_cannot_split():
    X = np.random.default_rng(0).normal(size=(5, 4))
    with pytest.raises(ValueError, match=">=2 trials per condition"):
        crossnobis_rdm(X, np.array([0, 0, 0, 0, 1]))


def test_rdm_regression_separates_a_graded_from_a_categorical_geometry():
    intensities = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    graded = graded_rdm(intensities)
    categ = categorical_rdm(intensities >= 1.0)

    models = {"graded": graded, "categ": categ}
    on_graded = rdm_regression(graded, models)
    on_categ = rdm_regression(categ, models)

    assert on_graded["beta_graded"] > on_graded["beta_categ"]
    assert on_categ["beta_categ"] > on_categ["beta_graded"]
    assert on_graded["r_graded"] == pytest.approx(1.0)


def test_rdm_regression_checks_shapes_and_constant_models():
    neural = graded_rdm([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="has shape"):
        rdm_regression(neural, {"bad": np.zeros((4, 4))})
    with pytest.raises(ValueError, match="constant"):
        rdm_regression(neural, {"flat": np.zeros((3, 3))})


def test_crossnobis_timecourse_finds_when_conditions_separate():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 8, 60))
    labels = np.repeat([0, 1, 2], 30)
    X[labels == 2, :, 30:40] += 4.0                     # condition 2 responds late

    rdms, centres, conditions = crossnobis_timecourse(X, labels, window=10, step=10)

    assert rdms.shape == (6, 3, 3)
    assert centres.shape == (6,) and conditions.tolist() == [0, 1, 2]
    assert rdms[:, 0, 2].argmax() == 3                  # the window at 30-40
    assert rdms[3, 0, 2] > rdms[0, 0, 2]


def test_crossnobis_timecourse_maps_centres_onto_supplied_times():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4, 50))
    labels = np.repeat([0, 1], 20)
    times = np.linspace(-0.5, 0.5, 50)

    _, centres, _ = crossnobis_timecourse(X, labels, window=10, step=10, times=times)
    assert centres.min() >= times.min() and centres.max() <= times.max()
    assert np.all(np.diff(centres) > 0)


def test_crossnobis_timecourse_checks_its_inputs():
    X = np.random.default_rng(0).normal(size=(20, 4, 30))
    labels = np.repeat([0, 1], 10)
    with pytest.raises(ValueError, match="n_trials, n_channels, n_times"):
        crossnobis_timecourse(X[:, :, 0], labels)
    with pytest.raises(ValueError, match="longer than the epoch"):
        crossnobis_timecourse(X, labels, window=99)
    with pytest.raises(ValueError, match="times has"):
        crossnobis_timecourse(X, labels, times=np.arange(5))


def test_rsa_timecourse_tracks_a_model_that_strengthens():
    graded = graded_rdm([0.0, 1.0, 2.0])
    rdms = np.stack([graded * w for w in (0.1, 0.5, 2.0)])

    out = rsa_timecourse(rdms, {"graded": graded}, centres=[0.0, 0.1, 0.2])
    assert list(out.columns) == ["window", "centre", "model", "beta", "r"]
    assert len(out) == 3
    # A pure scaling of the model is a perfect fit at every window.
    np.testing.assert_allclose(out["r"].to_numpy(), 1.0)
    np.testing.assert_allclose(out["centre"].to_numpy(), [0.0, 0.1, 0.2])


def test_rsa_timecourse_reports_one_row_per_window_and_model():
    graded = graded_rdm([0.0, 1.0, 2.0])
    categ = categorical_rdm([0, 0, 1])
    out = rsa_timecourse(np.stack([graded, categ]), {"g": graded, "c": categ})

    assert len(out) == 4
    assert out.groupby("window")["model"].count().tolist() == [2, 2]
    first = out[out.window == 0].set_index("model")
    assert first.loc["g", "beta"] > first.loc["c", "beta"]


def test_rsa_timecourse_checks_shapes():
    graded = graded_rdm([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="n_windows, K, K"):
        rsa_timecourse(graded, {"g": graded})
    with pytest.raises(ValueError, match="centres has"):
        rsa_timecourse(np.stack([graded]), {"g": graded}, centres=[0.0, 1.0])


def test_rdm_vector_is_the_lower_triangle():
    M = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    np.testing.assert_allclose(rdm_vector(M), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="square"):
        rdm_vector(np.zeros((2, 3)))
