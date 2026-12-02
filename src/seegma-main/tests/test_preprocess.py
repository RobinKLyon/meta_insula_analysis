"""Preprocessing: baselining, envelopes, rejection, IED detection."""

import os

import numpy as np
import pytest

from seegma.preprocess import (HIGH_GAMMA, ChannelRejectConfig,
                                   EpochRejectConfig, band_envelope,
                                   baseline_normalise, compute_metrics, detect_bad_channels, flag_channels,
                                   detect_ieds_synchronous, detect_ieds_aied, detect_ieds_janca, envelope_outliers,
                                   ied_epoch_table, reject_trials,
                                   suggest_baseline_window, to_db,
                                   trials_overlapping_ieds)

SFREQ = 512.0


def _epochs(n_tr=80, n_ch=6, drift=0.35, response=1.15, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(3 * SFREQ)) / SFREQ - 1.0
    trial = np.exp(rng.normal(0, drift, (n_tr, 1, 1)))
    env = trial * np.exp(rng.normal(0, 0.25, (n_tr, n_ch, t.size)))
    env[:, :, t >= 0] *= response
    return env, t


# --------------------------------------------------------------------------- baseline

@pytest.mark.parametrize("mode", ["pct", "ratio", "db", "db_block"])
def test_baseline_modes_run_and_preserve_shape(mode):
    env, t = _epochs()
    out = baseline_normalise(env, t, baseline=(-0.5, -0.15), mode=mode,
                             block_ids=np.arange(env.shape[0]) // 20)
    assert out.shape == env.shape
    assert np.all(np.isfinite(out))


def test_db_baseline_is_per_trial():
    """Each trial's own baseline is exactly zero — this is what makes an
    intercept-only model a paired post-vs-baseline test."""
    env, t = _epochs()
    out = baseline_normalise(env, t, baseline=(-0.5, -0.15), mode="db")
    m = (t >= -0.5) & (t <= -0.15)
    assert np.abs(out[:, :, m].mean(axis=2)).max() < 1e-10


def test_db_removes_trial_drift_that_ratio_leaves():
    """Both are unbiased; only the per-trial version removes the drift."""
    env, t = _epochs(drift=0.5)
    m_post = t > 0.2
    db = baseline_normalise(env, t, (-0.5, -0.15), "db")[:, :, m_post].mean(2)
    ratio = baseline_normalise(env, t, (-0.5, -0.15), "ratio")[:, :, m_post].mean(2)
    assert db.std(axis=0).mean() < 0.5 * to_db(ratio).std(axis=0).mean()


def test_baseline_rejects_bad_window():
    env, t = _epochs()
    with pytest.raises(ValueError, match="baseline"):
        baseline_normalise(env, t, baseline=(-9.0, -8.0), mode="db")


def test_suggest_baseline_window_ends_before_onset():
    lo, hi = suggest_baseline_window(HIGH_GAMMA[:3], SFREQ, n_trials=200)
    assert lo < hi <= 0.0
    assert hi < 0.0, "a zero-phase filter smears the onset backwards"


def test_suggest_baseline_window_narrow_band_ends_earlier():
    # a 5-Hz-wide band smears further back than 20-Hz sub-bands: its reference level must be read
    # far enough from the onset, which a fixed 1-s window before it did not do (it returned -0.01 s)
    _, end_low = suggest_baseline_window([(1, 6)], SFREQ, order=5, n_trials=300)
    _, end_high = suggest_baseline_window(HIGH_GAMMA[:3], SFREQ, order=5, n_trials=300)
    assert end_low <= -0.15
    assert end_low < end_high


# --------------------------------------------------------------------------- envelope

def test_band_envelope_positive_and_tracks_power():
    rng = np.random.default_rng(1)
    n = int(4 * SFREQ)
    x = rng.standard_normal((3, n))
    x[:, n // 2:] *= 3.0
    env = band_envelope(x, SFREQ, sub_bands=HIGH_GAMMA[:3])
    assert env.shape == x.shape
    assert np.all(env > 0)
    assert env[:, n // 2 + 100:].mean() > 2 * env[:, :n // 2 - 100].mean()


def test_band_envelope_rejects_band_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist|inside"):
        band_envelope(np.zeros((2, 1000)), 100.0, sub_bands=[(70, 90)])


# --------------------------------------------------------------------------- channels

def test_detect_bad_channels_finds_flat_loud_and_spiky():
    rng = np.random.default_rng(2)
    n_ch, n = 24, int(20 * SFREQ)
    data = rng.normal(0, 1e-5, (n_ch, n))
    data[3] = 0.0                                    # flat
    data[7] *= 60.0                                  # loud
    for k in rng.integers(0, n, 400):                # spiky
        data[11, k] += 3e-4

    bad, tbl = detect_bad_channels(data, SFREQ, ch_names=[f"c{i}" for i in range(n_ch)],
                                   config=ChannelRejectConfig(z_thresh=4.0))
    assert {"c3", "c7", "c11"} <= set(bad)
    assert "flat" in tbl.loc[tbl.channel == "c3", "reason"].iat[0]
    assert len(bad) < n_ch // 2


def test_detect_bad_channels_ceiling_raises():
    rng = np.random.default_rng(3)
    data = rng.normal(0, 1e-5, (8, 5000))
    with pytest.raises(ValueError, match="ceiling"):
        detect_bad_channels(data, SFREQ,
                            config=ChannelRejectConfig(z_thresh=0.01,
                                                    max_bad_fraction=0.1))


def test_detect_bad_channels_groups_score_within_region():
    # 20 cortical pairs, 8 deep ones 5 times louder (anatomy, not quality), one loud cortical pair
    # and one deep pair loud for the deep ones (issue #7)
    rng = np.random.default_rng(4)
    data = rng.normal(0, 1e-5, (28, int(20 * SFREQ)))
    data[20:] *= 5.0
    data[2] *= 60.0
    data[25] *= 60.0
    names = [f"c{i}" for i in range(28)]
    regions = ["cortex"] * 20 + ["thalamus"] * 8
    config = ChannelRejectConfig(reject_on=("log_std", "ptp"), max_bad_fraction=0.5)

    bad_all, tbl_all = detect_bad_channels(data, SFREQ, ch_names=names, config=config)
    assert set(names[20:]) <= set(bad_all)                       # the whole thalamus read as noise
    assert "group" not in tbl_all                                # the default table is unchanged

    bad, tbl = detect_bad_channels(data, SFREQ, ch_names=names, config=config, groups=regions)
    assert set(bad) == {"c2", "c25"}
    assert tbl["group"].tolist() == regions and tbl["z_within_group"].all()


def test_flag_channels_small_group_and_missing_label_take_the_global_z():
    rng = np.random.default_rng(5)
    data = rng.normal(0, 1e-5, (14, int(20 * SFREQ)))
    data[12:] *= 5.0                                             # two deep pairs: too few for a z of their own
    metrics = compute_metrics(data, SFREQ)
    groups = ["cortex"] * 11 + [None, "thalamus", "thalamus"]
    tbl = flag_channels(metrics, groups=groups)
    assert tbl["z_within_group"].tolist() == [True] * 11 + [False] * 3
    np.testing.assert_allclose(tbl["z_log_std"].iloc[11:], flag_channels(metrics)["z_log_std"].iloc[11:])
    assert tbl["bad"].iloc[12:].all()
    with pytest.raises(ValueError, match="13 labels for 14 channels"):
        flag_channels(metrics, groups=groups[:-1])


# --------------------------------------------------------------------------- epochs

def test_reject_trials_is_per_cell_and_catches_planted_spikes():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 20.0, (100, 5, 300))
    x[7, 2] += 5000.0                                # one cell, one huge artefact
    keep, tbl = reject_trials(x, EpochRejectConfig(mad_k=6.0))
    assert not keep[7, 2]
    assert keep[7].sum() == 4, "other channels of that trial survive"
    assert tbl.loc[2, "rejected_frac"] > 0


def test_reject_epochs_needs_many_channels_to_condemn_an_epoch_and_never_judges_the_response():
    from seegma.preprocess import reject_epochs
    rng = np.random.default_rng(5)
    x = rng.normal(0, 20.0, (60, 8, 300))
    x[11] += 5000.0 * (rng.random((8, 300)) > 0.98)      # a movement: every channel
    x[20, 3, 100:105] += 5000.0                          # one noisy contact: the channel detector's job
    bad, table = reject_epochs(broadband=x)
    assert bad.tolist() == [11] and "amplitude" in table.loc[11, "reason"]
    assert table.loc[20, "frac_channels_rejected"] == 1 / 8 and not table.loc[20, "bad"]

    times = np.linspace(-0.5, 1.0, 300)
    env = np.abs(rng.normal(1.0, 0.1, (60, 8, 300)))
    env[30][:, times < 0] *= 40                          # an unstable baseline
    env[5][:, times > 0.2] *= 40                         # a large response: no reason to reject
    assert reject_epochs(env=env, times=times)[0].tolist() == [30]
    assert reject_epochs(broadband=x, env=env, times=times)[0].tolist() == [11, 30]    # either criterion

    with pytest.raises(ValueError, match="supply broadband epochs"):
        reject_epochs()
    with pytest.raises(ValueError, match="times is required"):
        reject_epochs(env=env)
    x[::3] += 5000.0 * (rng.random((20, 8, 300)) > 0.98)
    with pytest.raises(ValueError, match="ceiling"):     # a third of the epochs: look, do not drop
        reject_epochs(broadband=x)


def test_amplitude_threshold_says_what_it_lacks(monkeypatch):
    # it used to return None, the same answer as "no threshold", when autoreject was missing or failed
    import sys
    from seegma.preprocess import amplitude_threshold
    monkeypatch.setitem(sys.modules, "autoreject", None)
    with pytest.raises(ImportError, match="pip install autoreject"):
        amplitude_threshold(None)


def test_amplitude_threshold_on_seeg_epochs():
    pytest.importorskip("autoreject")
    mne = pytest.importorskip("mne")
    from seegma.preprocess import amplitude_threshold
    rng = np.random.default_rng(0)
    info = mne.create_info([f"A{i}-A{i+1}" for i in range(1, 9)], 512.0, "seeg")
    epochs = mne.EpochsArray(rng.normal(0, 20e-6, (60, 8, 512)), info, verbose="error")
    reject = amplitude_threshold(epochs)
    assert set(reject) == {"seeg"} and 50e-6 < reject["seeg"] < 500e-6


def test_envelope_outliers_defaults_to_prestimulus():
    """A large *response* must not be what gets a trial rejected."""
    env, t = _epochs(n_tr=60, response=1.0)
    env[5, :, t > 0] *= 50.0                          # huge response, clean baseline
    db = baseline_normalise(env, t, (-0.5, -0.15), "db")
    bad, _ = envelope_outliers(db, t, config=EpochRejectConfig(z_thresh=5.0))
    assert 5 not in bad

    bad_resp, _ = envelope_outliers(db, t, window=(0.2, 0.8),
                                    config=EpochRejectConfig(z_thresh=5.0))
    assert 5 in bad_resp, "selecting on the response window would reject it"


# --------------------------------------------------------------------------- IED

def test_detect_ieds_needs_spatial_synchrony():
    rng = np.random.default_rng(5)
    n_ch, n = 10, int(30 * SFREQ)
    d = rng.normal(0, 1.0, (n_ch, n))

    onsets = [int(5 * SFREQ), int(12 * SFREQ), int(20 * SFREQ)]
    for o in onsets:                                  # synchronous on 5 contacts
        d[:5, o:o + 5] += 40.0
    d[7, int(25 * SFREQ):int(25 * SFREQ) + 5] += 40.0  # single-channel noise

    ev = detect_ieds_synchronous(d, SFREQ, spike_z=6.0, min_channels=3,
                     ch_names=[f"c{i}" for i in range(n_ch)])
    assert len(ev) == len(onsets)
    assert np.allclose(sorted(ev["onset_sec"]), [o / SFREQ for o in onsets], atol=0.02)
    assert (ev["n_chan"] >= 3).all()

    tbl = ied_epoch_table(ev, n, SFREQ, epoch_sec=10.0)
    assert tbl["ied_contaminated"].sum() == 3

    mask = trials_overlapping_ieds(ev, [5.0, 40.0], window=(-0.3, 1.5))
    assert mask[0] and not mask[1]


def test_detect_ieds_empty_is_a_valid_answer():
    rng = np.random.default_rng(6)
    ev = detect_ieds_synchronous(rng.normal(0, 1, (8, 5000)), SFREQ, spike_z=12.0)
    assert len(ev) == 0
    assert list(ev.columns)[:2] == ["onset_sec", "dur_sec"]


def _spike_train(fs, dur=240.0, seed=0):
    """1/f background with sharp-and-slow-wave transients at known times."""
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    f = np.fft.rfftfreq(n, 1 / fs)
    W = np.fft.rfft(rng.normal(0, 1, n))
    W[1:] /= np.sqrt(f[1:])
    x = np.fft.irfft(W, n)
    x = x / x.std() * 20
    truth = np.arange(15.0, dur - 15, 7.3)
    tt = np.arange(-0.1, 0.1, 1 / fs)
    shape = -np.exp(-(tt / 0.012) ** 2) + 0.35 * np.exp(-((tt - 0.05) / 0.03) ** 2)
    for t0 in truth:
        i = int(t0 * fs) - len(tt) // 2
        x[i:i + len(tt)] += 200 * shape
    return x, truth


@pytest.mark.parametrize("fs", [512, 1000])
def test_janca_times_are_right_at_non_multiple_rates(fs):
    """epycom 0.3 resampled 512 Hz by an integer factor (2, not 2.56) and reported every time
    stretched x1.28; 1000 Hz, an integer multiple of 200, was never affected."""
    from seegma.preprocess.ied_janca import detect_spikes_janca
    x, truth = _spike_train(fs)
    one = detect_spikes_janca(x, fs, buffering=int(len(x) / fs) + 1).time_s.to_numpy()
    err = np.array([np.abs(one - t).min() for t in truth])
    assert (err < 0.01).all() and len(one) == len(truth)
    # buffers only bound memory: the same detections, at the same times
    buffered = detect_spikes_janca(x, fs, buffering=60).time_s.to_numpy()
    assert len(buffered) == len(one) and np.allclose(buffered, one, atol=0.01)


def test_detect_ieds_janca_merges_channels_into_events():
    fs = 512
    x, truth = _spike_train(fs)
    quiet = np.random.default_rng(2).normal(0, 20, len(x))                 # a channel with no discharge
    data = np.vstack([x, x + np.random.default_rng(3).normal(0, 2, len(x)), quiet])
    spikes, events = detect_ieds_janca(data, fs, ch_names=["a1-a2", "a2-a3", "b1-b2"])
    assert set(spikes.channel) <= {"a1-a2", "a2-a3", "b1-b2"}
    near = [np.abs(events.onset_sec.to_numpy() - t).min() for t in truth]
    assert np.max(near) < 0.02 and len(events) == len(truth)
    assert (events.n_chan >= 2).all()
    mask = trials_overlapping_ieds(events, truth - 0.5, window=(0.0, 1.0))
    assert mask.all()


def test_ied_channel_rates_count_silent_channels():
    import pandas as pd
    from seegma.preprocess import ied_channel_rates
    spk = pd.DataFrame({"channel": ["a1-a2"] * 30 + ["b1-b2"] * 2, "time_s": np.arange(32.0)})
    r = ied_channel_rates(spk, minutes=10, channels=["a1-a2", "b1-b2", "c1-c2"], threshold=2.0)
    assert r.per_min.tolist() == [3.0, 0.2, 0.0] and r.high_rate.tolist() == [True, False, False]


def test_aied_template_stage_finds_planted_spikes():
    """AiED's first stage at 200 Hz: candidates sit on the transients, reported at the template
    centre (start + template length)."""
    from seegma.preprocess.ied_aied import FS, aied_candidates, template
    x, truth = _spike_train(FS)
    t = (aied_candidates(x) + len(template())) / FS
    err = np.array([np.abs(t - s).min() for s in truth])
    assert (err < 0.03).all()


def test_detect_ieds_aied_pipeline_with_a_stub_network():
    """Everything but the network (which needs torch and the downloaded weights): preprocessing,
    candidates, image rendering, thresholding, events. The notebook drops candidates in the first
    second."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("mne")
    pytest.importorskip("PIL")
    fs = 512
    x, truth = _spike_train(fs, dur=60.0)
    seen = []

    def stub(images):
        seen.extend(im.size for im in images)
        return np.full(len(images), 0.9)

    spikes, events, cand = detect_ieds_aied(x[None], fs, ch_names=["a1-a2"], classifier=stub,
                                            return_candidates=True)
    assert seen and set(seen) == {(900, 900)}                 # the notebook's 3 in x 300 dpi image
    assert cand.detected.all() and len(spikes) == len(cand) and (spikes.time_s > 1.0).all()
    err = np.array([np.abs(spikes.time_s.to_numpy() - s).min() for s in truth])
    assert (err < 0.03).all()
    rejected = detect_ieds_aied(x[None], fs, classifier=lambda im: np.full(len(im), 0.1))[0]
    assert len(rejected) == 0
    # no threshold: every candidate, with its probability, the threshold chosen afterwards
    every = detect_ieds_aied(x[None], fs, classifier=lambda im: np.full(len(im), 0.1), threshold=None)[0]
    assert len(every) == len(cand) and np.allclose(every.p_ied, 0.1)


def _fake_published_model(tmp_path, monkeypatch):
    """A small pickled model standing for model_aied.pt, served by a slow fake download into an empty cache."""
    import hashlib
    import time
    import urllib.request
    torch = pytest.importorskip("torch")
    from seegma.preprocess import ied_aied
    published = tmp_path / "published.pt"
    torch.save(torch.nn.Linear(2, 2), published)
    monkeypatch.setattr(ied_aied, "AIED_SHA256", hashlib.sha256(published.read_bytes()).hexdigest())
    monkeypatch.setattr(ied_aied, "CACHE", str(tmp_path / "cache"))
    fetched = []

    def urlretrieve(url, filename):
        fetched.append(filename)
        with open(filename, "wb") as f:              # written in two halves, slowly: workers overlap
            data = published.read_bytes()
            f.write(data[:len(data) // 2])
            time.sleep(0.05)
            f.write(data[len(data) // 2:])
    monkeypatch.setattr(urllib.request, "urlretrieve", urlretrieve)
    return ied_aied, published, fetched


def test_aied_weights_fetched_by_several_workers_at_once(tmp_path, monkeypatch):
    """Issue #25: on an empty cache, the workers of detect_ieds_aied all downloaded to the same
    model_aied.pt.part, and every one but the first failed renaming it."""
    from concurrent.futures import ThreadPoolExecutor
    torch = pytest.importorskip("torch")
    ied_aied, _, fetched = _fake_published_model(tmp_path, monkeypatch)
    with ThreadPoolExecutor(8) as pool:
        states = list(pool.map(lambda _: ied_aied.aied_weights(), range(8)))
    assert len(set(states)) == 1 and len(set(fetched)) == len(fetched)          # each its own file
    assert set(torch.load(states[0], weights_only=True)) == {"weight", "bias"}
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == ["aied_resnet18_state.pt", "model_aied.pt"]
    umask = os.umask(0)
    os.umask(umask)
    assert all((p.stat().st_mode & 0o777) == 0o666 & ~umask for p in (tmp_path / "cache").iterdir())


def test_aied_weights_refetches_a_damaged_download_and_never_caches_a_wrong_one(tmp_path, monkeypatch):
    ied_aied, published, fetched = _fake_published_model(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "model_aied.pt").write_bytes(published.read_bytes()[:100])      # left by an interrupted fetch
    ied_aied.aied_weights()
    assert len(fetched) == 1 and (cache / "model_aied.pt").read_bytes() == published.read_bytes()
    for f in cache.iterdir():
        f.unlink()
    monkeypatch.setattr(ied_aied, "AIED_SHA256", "0" * 64)                  # the server sends another file
    with pytest.raises(ValueError, match="not the published AiED model"):
        ied_aied.aied_weights()
    assert list(cache.iterdir()) == []


def test_detect_ieds_aied_fetches_the_weights_before_its_workers(monkeypatch):
    from seegma.preprocess import ied_aied
    calls = []
    monkeypatch.setattr(ied_aied, "aied_weights", lambda path=None: calls.append(path) or "state.pt")
    monkeypatch.setattr(ied_aied, "detect_spikes_aied", lambda *a, **k: __import__("pandas").DataFrame(
        {"time_s": [], "p_ied": [], "detected": []}))
    monkeypatch.setattr(ied_aied, "aied_preprocess", lambda d, *a: d)
    detect_ieds_aied(np.zeros((3, 1000)), 200.0, n_jobs=1)
    assert calls == [None]
    detect_ieds_aied(np.zeros((3, 1000)), 200.0, classifier=lambda im: np.zeros(len(im)))
    assert calls == [None]                                                   # a stub network needs no weights


def test_apply_montage_and_contacts_to_pairs():
    import pandas as pd
    from seegma.preprocess import contacts_to_pairs, apply_montage
    rng = np.random.default_rng(0)
    d = rng.normal(0, 1, (4, 100))
    names = ["a1", "a2", "a3", "b1"]
    X, n = apply_montage(d, names, "car")
    assert np.allclose(X.mean(0), 0) and n == names
    X, _ = apply_montage(d, names, "cmr")
    assert np.allclose(np.median(X, 0), 0)
    X, n = apply_montage(d, names, "bipolar", pairs=[("a1", "a2"), ("a2", "a3")])
    assert n == ["a1-a2", "a2-a3"] and np.allclose(X[1], d[1] - d[2])
    with pytest.raises(ValueError):
        apply_montage(d, names, "bipolar", pairs=[("a1", "zz")])
    cs = pd.DataFrame({"channel": ["a1", "a2", "a2", "a3"], "time_s": [1.0, 1.05, 3.0, 5.0]})
    p = contacts_to_pairs(cs, [("a1", "a2"), ("a2", "a3"), ("a3", "b1")])
    # one discharge on both contacts of a1-a2 counts once there
    assert p.groupby("channel").time_s.apply(list).to_dict() == {
        "a1-a2": [1.0, 3.0], "a2-a3": [1.05, 3.0, 5.0], "a3-b1": [5.0]}


@pytest.mark.parametrize("montage", ["car", "cmr", "bipolar"])
def test_detect_ieds_seeg_reports_a_focal_discharge_on_its_pairs(montage):
    """A discharge on one contact reaches the two pairs that contain it and no other, whichever
    montage it was detected on."""
    from seegma.preprocess import detect_ieds_seeg
    fs = 512
    x, truth = _spike_train(fs, dur=120.0)
    rng = np.random.default_rng(5)
    names = [f"a{i}" for i in range(1, 7)]
    d = np.vstack([rng.normal(0, 20, len(x)) for _ in names])
    d[2] += x                                                         # contact a3 discharges
    pairs = list(zip(names[:-1], names[1:]))
    spikes, events = detect_ieds_seeg(d, fs, names, pairs, montage=montage, detector="janca")
    hits = spikes.groupby("channel").size()
    assert set(hits[hits >= 0.8 * len(truth)].index) == {"a2-a3", "a3-a4"}
    near = [np.abs(events.onset_sec.to_numpy() - t).min() for t in truth]
    assert np.max(near) < 0.02
    with pytest.raises(ValueError):
        detect_ieds_seeg(d, fs, names, pairs, montage="average")


def test_aied_reproduces_the_published_sample():
    """The repository's sample recording and its published detections (not shipped: set
    SEEGMA_AIED_SAMPLE to a folder with sample_eegdata.csv and sample_finalspikes.csv from
    github.com/ecoglab/aied). Needs torch and the weights. The notebook's own post-processing
    (3-s bins, < 12 channels) is applied here to compare like with like."""
    import os
    import pandas as pd
    d = os.environ.get("SEEGMA_AIED_SAMPLE")
    if not d:
        pytest.skip("SEEGMA_AIED_SAMPLE not set")
    pytest.importorskip("torch")
    X = pd.read_csv(os.path.join(d, "sample_eegdata.csv"), header=None).to_numpy(float)
    X = X.T if X.shape[0] > X.shape[1] else X
    from seegma.preprocess.ied_aied import FS, detect_spikes_aied, template
    n = len(template())
    starts, chans = [], []
    for i, x in enumerate(X):                                         # already at 200 Hz, US mains
        r = detect_spikes_aied(x, FS, line_freq=60.0, preprocessed=True)
        s = np.round(r.time_s[r.detected].to_numpy() * FS).astype(int) - n
        starts += list(s)
        chans += [i] * len(s)
    df = pd.DataFrame({"start": starts, "chan": chans}).sort_values("start")
    g = np.digitize(df.start, np.arange(df.start.min(), df.start.max(), FS * 3))
    ev = pd.DataFrame({"s": df.groupby(g).start.mean().astype(int), "k": df.groupby(g).chan.nunique()})
    ours = ev[ev.k < 12].s.to_numpy()
    ref = pd.read_csv(os.path.join(d, "sample_finalspikes.csv")).spikeStart.to_numpy()
    exact = np.mean([np.abs(ours - t).min() == 0 for t in ref])
    assert exact > 0.9, exact


def test_log_mode_subtracts_nothing_and_baseline_level_is_the_window_mean():
    from seegma.preprocess import baseline_level, baseline_level_from_db, baseline_normalise, to_db
    rng = np.random.default_rng(0)
    times = np.linspace(-0.6, 0.8, 90)
    env = rng.rayleigh(1.0, (5, 3, 90)) + 0.1
    log = baseline_normalise(env, times, baseline=(-0.5, -0.15), mode="log")
    assert np.allclose(log, to_db(env))
    lvl = baseline_level(env, times, baseline=(-0.5, -0.15))
    mask = (times >= -0.5) & (times <= -0.15)
    assert np.allclose(lvl, to_db(env)[:, :, mask].mean(axis=2))
    assert np.allclose(baseline_level_from_db(log, times, (-0.5, -0.15)), lvl)
    db = baseline_normalise(env, times, baseline=(-0.5, -0.15), mode="db")
    assert np.allclose(db, log - lvl[:, :, None])             # db is log minus the level: slope 1
