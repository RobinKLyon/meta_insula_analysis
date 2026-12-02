"""A baseline taken around another event than the one epoched (cfg.baseline_trig): epochs locked to
the response, each normalised by the window before the stimulus of its own trial."""
import numpy as np
import pandas as pd
import pytest

from seegma.preprocess.baseline import baseline_window, to_db
from seegma.preprocess.envelope import band_epochs, sub_band_envelope

SFREQ = 500.0
SUB_BANDS = [(70, 90), (90, 110)]
MODES = ["db", "pct", "ratio", "db_block"]


def _recording(n_trials=12, seed=0):
    """Noise, a stimulus every 4 s, and a response after a delay that varies (0.17 to 0.67 s),
    with a gamma burst from the stimulus to the response: the decision, not neutral."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((3, int((4 * n_trials + 4) * SFREQ)))
    stims = (np.arange(n_trials) * 4 + 2) * int(SFREQ)
    rts = rng.uniform(0.17, 0.67, n_trials)
    responses = stims + np.round(rts * SFREQ).astype(int)
    for s, r in zip(stims, responses):
        data[:, s:r] *= 3.0
    return data, stims, responses


def test_without_baseline_onsets_nothing_changes():
    """baseline_onsets = the epoched events is the baseline of the epoch itself: the same output."""
    data, stims, _ = _recording()
    common = dict(sub_bands=SUB_BANDS, modes=MODES, baseline=(-0.4, -0.15), tmin=-0.5, tmax=0.5,
                  block_ids=np.arange(len(stims)) // 6)
    ref, times = band_epochs(data, SFREQ, stims, **common)
    same, times2 = band_epochs(data, SFREQ, stims, baseline_onsets=stims, **common)
    np.testing.assert_array_equal(times, times2)
    for mode in MODES:
        np.testing.assert_allclose(same[mode], ref[mode], rtol=1e-5, atol=1e-5)


def test_response_locked_db_equals_the_continuous_envelope_by_hand():
    data, stims, responses = _recording()
    baseline, tmin, tmax = (-0.75, -0.40), -0.3, 0.5
    by_mode, times = band_epochs(data, SFREQ, responses, SUB_BANDS, ["db"], baseline, tmin, tmax,
                                 baseline_onsets=stims)
    a, b = int(round(tmin * SFREQ)), int(round(tmax * SFREQ))
    ba, bb = int(round(baseline[0] * SFREQ)), int(round(baseline[1] * SFREQ))
    expected = 0
    for lo, hi in SUB_BANDS:
        db = to_db(sub_band_envelope(data, SFREQ, lo, hi))
        epochs = np.stack([db[:, r + a:r + b + 1] for r in responses])
        base = np.stack([db[:, s + ba:s + bb + 1].mean(axis=1) for s in stims])
        expected = expected + epochs - base[:, :, None]
    expected /= len(SUB_BANDS)
    np.testing.assert_allclose(by_mode["db"], expected, atol=1e-3)

    # the window before the response, in the decision, is not neutral: before it, the epoch sits
    # below 0 dB against itself, and at about 0 dB against the stimulus
    locked, _ = band_epochs(data, SFREQ, responses, SUB_BANDS, ["db"], (-0.15, -0.05), tmin, tmax)
    assert locked["db"][:, :, -1].mean() < -5        # after the response, under the decision
    assert abs(by_mode["db"][:, :, -1].mean()) < 2


def test_a_baseline_window_outside_the_recording_raises():
    data, stims, responses = _recording()
    with pytest.raises(ValueError, match="outside the recording"):
        band_epochs(data, SFREQ, responses, SUB_BANDS, ["db"], (-3.0, -2.5), -0.2, 0.2,
                    baseline_onsets=stims)
    with pytest.raises(ValueError, match="baseline onsets"):
        band_epochs(data, SFREQ, responses, SUB_BANDS, ["db"], (-0.5, -0.2), -0.2, 0.2,
                    baseline_onsets=stims[1:])


def test_baseline_window_out_of_the_epoch_only_without_epoch_interval():
    with pytest.raises(ValueError, match="before epoch_interval"):
        baseline_window(SUB_BANDS, SFREQ, (-0.75, -0.40), (-0.3, 0.5), 0.2)
    assert baseline_window(SUB_BANDS, SFREQ, (-0.75, -0.40), None, 0.2) == (-0.75, -0.40)


# --------------------------------------------------------------------------- step05_B: the pairing

class _BidsPath:
    def __init__(self, fpath):
        self.fpath = fpath

    def copy(self):
        return self

    def update(self, **_):
        return self


def test_each_event_is_paired_with_its_own_trial_and_a_trial_without_one_is_left_out(tmp_path):
    pytest.importorskip("mne_bids")
    from functions.epochs import pair_baseline_events

    # trial 2 lost its stimulus: its response must not take trial 1's
    rows = [(1, "stim_onset", 1000), (1, "move", 1300),
            (2, "move", 3300),
            (3, "stim_onset", 5000), (3, "move", 5150)]
    table = pd.DataFrame(rows, columns=["trial", "trial_type", "sample"])
    table["onset"] = table["sample"] / SFREQ
    tsv = tmp_path / "events.tsv"
    table.to_csv(tsv, sep="\t", index=False)
    events = table[table["trial_type"] == "move"].reset_index(drop=True)
    metadata = events[["trial"]].copy()

    events2, metadata2, samples = pair_baseline_events(None, {"bids": _BidsPath(str(tsv))},
                                                       events, metadata, "stim_onset")
    assert metadata2["trial"].tolist() == [1, 3]
    assert events2["sample"].tolist() == [1300, 5150]
    assert samples.tolist() == [1000, 5000]

    with pytest.raises(ValueError, match="no event of that name"):
        pair_baseline_events(None, {"bids": _BidsPath(str(tsv))}, events, metadata, "noise_onset")
