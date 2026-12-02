"""The envelopes of step05_B at cfg.envelope_down_freq: low-passed on the continuous signal, one sample
in `decim` kept - from the first for a continuous envelope, from the event for an epoch -, the same
envelope as at the rate of the signal where it varies slowly, and refused when it would be too slow
for a sub-band or fall off the samples of the signal."""
import numpy as np
import pytest

from seegma.preprocess.baseline import suggest_baseline_window
from seegma.preprocess.envelope import (anti_alias, band_epochs, continuous_band_db, downsampling_record,
                                        envelope_decimation, epoch_array)

SFREQ = 512.0
HIGH_GAMMA = [(70, 90), (80, 100), (90, 110), (100, 120), (110, 130), (120, 140), (130, 148)]


def _modulated(seconds=20, seed=0):
    """Two channels of noise whose 70-150 Hz amplitude rises and falls at 0.5 Hz: an envelope that
    varies far below any rate tested here."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SFREQ)
    t = np.arange(n) / SFREQ
    gain = 1 + 0.8 * np.sin(2 * np.pi * 0.5 * t)
    return rng.standard_normal((2, n)) * gain, t


def test_the_rate_must_divide_the_signal_and_suit_the_widest_sub_band():
    assert envelope_decimation(SFREQ, None, [[(30, 70)]]) == 1
    assert envelope_decimation(SFREQ, 128, [[(1, 4)], [(30, 70)], HIGH_GAMMA]) == 4
    assert envelope_decimation(SFREQ, 64, [[(1, 4)], HIGH_GAMMA]) == 8        # 20 Hz sub-bands: 25.6 Hz passed
    with pytest.raises(ValueError, match="does not divide"):
        envelope_decimation(SFREQ, 100, [HIGH_GAMMA])
    with pytest.raises(ValueError, match="does not divide"):
        envelope_decimation(SFREQ, 1024, [HIGH_GAMMA])
    with pytest.raises(ValueError, match=r"too slow for the sub-band \(30, 70\) Hz.*128 Hz"):
        envelope_decimation(SFREQ, 64, [[(30, 70)]])


def test_a_continuous_envelope_down_sampled_is_the_full_rate_one_where_it_varies_slowly():
    data, _ = _modulated()
    full = continuous_band_db(data, SFREQ, HIGH_GAMMA)
    down = continuous_band_db(data, SFREQ, HIGH_GAMMA, decim=4)
    assert down.shape == (2, -(-data.shape[1] // 4)) and down.dtype == np.float32
    # the samples kept are those of the full rate, from the first; the low-pass smooths the fast
    # fluctuations of the noise's envelope, not its 0.5 Hz modulation
    inside = slice(256, -256)
    smooth = lambda x: np.convolve(x, np.ones(64) / 64, mode="same")      # noqa: E731
    for ch in range(2):
        a = smooth(full[ch][::4].astype(float))[inside]
        b = smooth(down[ch].astype(float))[inside]
        assert np.abs(a - b).max() < 0.5, np.abs(a - b).max()          # dB
    # its mean, all a baseline period takes, is the same: the band low-passed in dB, at a gain of 1
    assert np.abs(full[:, 2048:-2048].mean(axis=1) - down[:, 512:-512].mean(axis=1)).max() < 0.005


def test_no_amplitude_near_zero_is_taken_below_it_by_the_filter():
    # low-passed as an amplitude, before its log, the filter's ripple took ~1 sample in 10^5 of a
    # 30-70 Hz envelope below zero, and its log to -760 dB; low-passed in dB, nothing goes below
    # what the full rate holds
    data = np.random.default_rng(1).standard_normal((4, int(300 * SFREQ)))
    full = continuous_band_db(data, SFREQ, [(30, 70)])
    down = continuous_band_db(data, SFREQ, [(30, 70)], decim=4)
    assert down.min() >= full.min()
    by_mode, _ = band_epochs(data, SFREQ, np.arange(5000, data.shape[1] - 2000, 1501), [(30, 70)],
                             ["db", "ratio", "log"], (-0.5, -0.15), -1.0, 1.0, decim=4)
    assert by_mode["db"].min() > -100 and by_mode["log"].min() > -100 and by_mode["ratio"].min() >= 0


def test_epochs_keep_the_samples_a_whole_number_of_decim_from_their_event():
    cont = np.tile(np.arange(5000, dtype=float), (2, 1))       # each sample holds its own index
    onsets = np.array([1001, 2502, 4003])                       # none a multiple of 4
    epochs, times, kept = epoch_array(cont, 500.0, onsets, -0.5, 0.5, decim=4)
    assert kept.all() and 0.0 in times and np.allclose(np.diff(times), 4 / 500)
    zero = int(np.flatnonzero(times == 0)[0])
    assert epochs[:, 0, zero].tolist() == onsets.tolist()      # time zero on the event in every trial
    assert (np.diff(epochs[0, 0]) == 4).all()
    assert times[0] >= -0.5 and times[-1] <= 0.5


def test_band_epochs_down_sampled_follow_the_full_rate_ones():
    data, _ = _modulated(seconds=12)
    onsets = [1537, 3075, 4610]
    full, times_full = band_epochs(data, SFREQ, onsets, HIGH_GAMMA, ["db", "ratio"], (-0.5, -0.15), -1.0, 2.0)
    down, times = band_epochs(data, SFREQ, onsets, HIGH_GAMMA, ["db", "ratio"], (-0.5, -0.15), -1.0, 2.0,
                              decim=4)
    assert 0.0 in times and np.allclose(np.diff(times), 4 / SFREQ)
    picked = np.searchsorted(np.round(times_full * SFREQ), np.round(times * SFREQ))
    for mode in ("db", "ratio"):
        assert down[mode].shape == (3, 2, times.size)
        a, b = full[mode][..., picked].mean(axis=0), down[mode].mean(axis=0)    # the evoked response
        assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9, mode


def test_the_anti_alias_filter_moves_the_end_of_the_baseline_by_less_than_10_ms():
    for sub_bands in ([(1, 4)], [(30, 70)], HIGH_GAMMA):
        assert suggest_baseline_window(sub_bands, SFREQ, n_trials=200) == \
            suggest_baseline_window(sub_bands, SFREQ, n_trials=200, decim=4)


def test_anti_alias_passes_below_the_new_nyquist_and_stops_above():
    t = np.arange(10240) / SFREQ
    slow, fast = np.sin(2 * np.pi * 20 * t), np.sin(2 * np.pi * 70 * t)     # 51.2 Hz passband at 128 Hz
    assert np.abs(anti_alias(slow, 4) - slow)[512:-512].max() < 0.02
    assert np.abs(anti_alias(fast, 4))[512:-512].max() < 0.01
    assert anti_alias(slow, 1) is slow


def test_the_sidecar_says_how_the_envelope_was_down_sampled():
    assert downsampling_record(SFREQ, 1) is None
    record = downsampling_record(SFREQ, 4)
    assert record["from_hz"] == 512.0 and record["to_hz"] == 128.0 and record["factor"] == 4
    assert "51.2 Hz" in record["anti_alias"]


def test_map_channels_writes_a_down_sampled_signal_on_disk(tmp_path):
    mne = pytest.importorskip("mne")
    pytest.importorskip("psutil")
    from seegma.io.ondisk import RawOnDisk, decimated_info, map_channels

    info = mne.create_info(["A01-A02", "A02-A03"], SFREQ, "seeg")
    raw = RawOnDisk.create(tmp_path / "x.npy", info, n_times=1030)
    raw.write(info["ch_names"], np.tile(np.arange(1030.0), (2, 1)))
    raw.set_annotations(mne.Annotations([0.5], [0.25], ["BAD_x"]))
    out = map_channels(raw, lambda x, _names: x[:, ::4], tmp_path / "y.npy", decim=4)
    assert out.info["sfreq"] == 128.0 and out.info["lowpass"] <= 64.0
    assert out.n_times == 258 and out.first_samp == 0
    assert out.get_data()[0, :3].tolist() == [0.0, 4.0, 8.0]
    assert list(out.annotations.description) == ["BAD_x"] and out.annotations.onset[0] == 0.5
    assert decimated_info(info, 1)["sfreq"] == SFREQ
    with pytest.raises(ValueError, match="new RawOnDisk only"):
        map_channels(raw, lambda x, _names: x[:, ::4], decim=4)
