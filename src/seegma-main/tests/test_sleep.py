"""The sleep scoring (seegma.sleep, step05_A): SleepSEEG's montage, epochs, features and trees, the
hypnogram drawn from the two methods, and the table step05_B reads back."""
import json

import numpy as np
import pandas as pd
import pytest

from support import require

from seegma.sleep import (EPOCH_SEC, artefact_index, combine_stages, count_epochs, epoch_features, epoch_start,
                          epoch_window_std, expert_codes, final_stage, first_epoch, is_epoch_offset, notch_bands,
                          prepare_signal, read_expert, score_night, sleepseeg_pairs, stability_index, stable_wake,
                          window_std)
from seegma.sleep.model import SleepSEEGModel, _Tree


# --------------------------------------------------------------------------- montage and epochs

def test_pairs_join_neighbours_of_one_electrode_and_never_bridge_a_missing_contact():
    names = ["A01", "A02", "A03", "A05", "A06", "B'01", "B'02", "Cz"]
    assert sleepseeg_pairs(names) == (["A01", "A02", "A05", "B'01"], ["A02", "A03", "A06", "B'02"])
    # read by the naming of the recording, o'1 and op02 are one electrode
    assert sleepseeg_pairs(["o'1-G2", "o'2-G2", "o'3-G2"], "grenoble") == (["o'1-G2", "o'2-G2"],
                                                                           ["o'2-G2", "o'3-G2"])


@pytest.mark.parametrize("second, sample, aligned", [(0, 29 * 256, 29), (27.5, 384, 29),
                                                     (27.75, 31.25 * 256, 59), (57.75, 31.25 * 256, 29)])
def test_the_first_epoch_starts_at_29_or_59_seconds_at_least_1_25_s_in(second, sample, aligned):
    assert first_epoch(second, 256) == (int(round(sample)), aligned)


def test_by_default_the_first_epoch_starts_with_the_run_whatever_its_clock():
    assert epoch_start(10, 256) == epoch_start(41.5, 256) == 0
    assert epoch_start(10, 256, "run") == epoch_start(41.5, 256, "run") == 320
    assert epoch_start(10, 256, "sleepseeg") == first_epoch(10, 256)[0]
    with pytest.raises(ValueError, match="epoch start"):
        epoch_start(10, 256, "clock")


def test_the_first_epoch_may_start_a_number_of_seconds_in_0_for_a_scoring_made_on_the_recording():
    assert epoch_start(10, 256, 0) == epoch_start(41.5, 256, 0) == 0
    assert epoch_start(10, 256, 1.25) == epoch_start(10, 256, "run") == 320
    assert epoch_start(10, 256, 15) == 15 * 256
    for rule in (-1, True, float("nan"), "0", None):
        assert not is_epoch_offset(rule)
        with pytest.raises(ValueError, match="epoch start"):
            epoch_start(10, 256, rule)


def test_a_first_epoch_less_than_1_25_s_in_is_scored_on_a_padded_window_or_not_at_all():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal((2, 256 * 200)), axis=1)
    n = count_epochs(x.shape[1], 0, 256)
    with pytest.raises(ValueError, match="pad=True"):
        epoch_features(x, 256, 0, n)
    zero = epoch_features(x, 256, 0, n, pad=True)
    assert zero.shape == (2, n, 24) and np.isfinite(zero).all()
    # only the window of the first epoch is padded: every other epoch is the one a grid 30 s later scores
    later = epoch_features(x, 256, 30 * 256, n - 1)
    np.testing.assert_allclose(zero[:, 1:], later)
    assert not np.allclose(zero[:, 0], later[:, 0])


def test_starting_with_the_run_gains_at_most_one_epoch_over_sleepseeg_grid():
    n_times = 3960 * 256                                       # a run of 66 min, as at Grenoble
    for second in np.arange(0, 60, 0.5):
        run = count_epochs(n_times, epoch_start(second, 256, "run"), 256)
        grid = count_epochs(n_times, epoch_start(second, 256, "sleepseeg"), 256)
        assert run - grid in (0, 1)


def test_an_epoch_is_kept_only_with_1_25_s_after_it():
    start = 29 * 256
    whole = start + 10 * EPOCH_SEC * 256
    assert count_epochs(whole + 330, start, 256) == 10        # 1.25 s left: the 10th has its margin
    assert count_epochs(whole + 300, start, 256) == 9


def test_features_of_every_epoch_are_finite():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal((2, 256 * 200)), axis=1)     # brown noise, µV
    start, n = first_epoch(10, 256)[0], 3
    features = epoch_features(x, 256, start, n)
    assert features.shape == (2, 3, 24) and np.isfinite(features).all()
    with pytest.raises(ValueError, match="resample first"):
        epoch_features(x, 300, start, n)


# --------------------------------------------------------------------------- the trees

def test_the_models_are_read_cluster_by_cluster_from_the_flat_export():
    model = SleepSEEGModel.load()
    assert model.GC.shape == (20, 24) and len(model.models) == 20
    assert all([t.nclasses for t in trees] == [4, 2, 2, 2] for trees in model.models)


def test_a_nan_feature_stops_the_descent_at_its_branch():
    tree = _Tree({"children": [[2, 3], [0, 0], [0, 0]], "cutpredictor": [1, 0, 0],
                  "cutpoint": [0.5, np.nan, np.nan], "nodescore": [[0.5, 0.5], [1, 0], [0, 1]],
                  "nclasses": 2})
    fe = np.zeros((3, 24))
    fe[:, 0] = [0.0, 1.0, np.nan]
    np.testing.assert_array_equal(tree.predict(fe), [[1, 0], [0, 1], [0.5, 0.5]])


def test_a_night_is_scored_with_stages_and_confidences():
    rng = np.random.default_rng(1)
    features = rng.standard_normal((4, 60, 24))
    stage, confidence, posterior = score_night(features)
    assert stage.shape == (60,) and set(stage) <= {0, 1, 2, 3, 4}
    assert ((confidence >= 0) & (confidence <= 1)).all() and posterior.shape == (60, 7)


def test_the_features_are_normalised_over_the_night_proper_and_every_epoch_scored():
    from seegma.sleep.sleepseeg import normalise_features
    rng = np.random.default_rng(2)
    features = rng.standard_normal((2, 80, 24))
    features[:, :30] += 4.0                 # the evening: another level, left out of the statistics
    night = np.arange(80) >= 30
    normalised = features.copy()
    normalise_features(normalised, night)
    on_night = normalised[:, night]
    assert np.nanmean(on_night, axis=1) == pytest.approx(np.zeros((2, 24)), abs=1e-9)
    assert np.nanstd(on_night, axis=1, ddof=1) == pytest.approx(np.ones((2, 24)))
    assert np.nanmean(normalised[:, :30]) > 2          # the evening, far from the night it is scored against
    stage, _, _ = score_night(features, night=night)
    assert stage.shape == (80,)
    # the whole night as its own night proper: as without a mask
    assert (score_night(features, night=np.ones(80, bool))[0] == score_night(features)[0]).all()


# --------------------------------------------------------------------------- the signal

def test_prepare_removes_the_line_noise_and_resamples_to_256_hz():
    sfreq = 512
    t = np.arange(sfreq * 60) / sfreq
    x = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t)
    y, rate = prepare_signal(x, sfreq, 50)
    spectrum = np.abs(np.fft.rfft(y[1024:-1024]))
    freqs = np.fft.rfftfreq(y[1024:-1024].size, 1 / rate)
    assert rate == 256 and y.size == x.size // 2
    assert spectrum[np.argmin(abs(freqs - 50))] < 0.01 * spectrum[np.argmin(abs(freqs - 10))]
    assert notch_bands(60, 200) == [(58.0, 62.0)]


def test_prepare_stops_the_line_noise_at_a_high_rate_too():
    # in transfer-function form the band-stop of 48-52 Hz was no filter any more at 4096 Hz: its output
    # differed from the signal by more than the signal itself. In second-order sections, what is left
    # outside the stopped bands is the signal
    sfreq = 4096
    t = np.arange(sfreq * 30) / sfreq
    slow = np.sin(2 * np.pi * 10 * t)
    y, rate = prepare_signal(slow + np.sin(2 * np.pi * 50 * t), sfreq, 50)
    assert rate == 256 and np.isfinite(y).all()
    expected = slow[::16]
    assert np.abs(y - expected)[1024:-1024].max() < 0.01


# --------------------------------------------------------------------------- the hypnogram

def test_a_flat_window_is_an_artefact_and_the_others_are_z_scored_per_stage():
    rng = np.random.default_rng(2)
    stds = np.exp(rng.standard_normal((40, 6)) * 0.1)
    stds[5, 2] = 0.0                     # a flat window
    stds[7] *= 100                       # a loud epoch
    index = artefact_index(stds, np.r_[np.zeros(20), np.full(20, 2)])
    assert index[5] == np.inf and index[7] > 3 and np.nanmedian(index) < 3


def test_window_std_cuts_each_epoch_in_whole_windows():
    signal = np.repeat([1.0, -1.0], 5 * 10)            # 10 s at 10 Hz
    with pytest.raises(ValueError, match="whole number"):
        window_std(signal, 10, [0], window_sec=7)


def test_both_keeps_the_agreement_and_yasa_its_stages_without_artefacts():
    seeg, psg = [0, 2, 3, 4, 1], [0, 3, 3, 1, np.nan]
    c = combine_stages(seeg, psg, [0, 0, 0, 5, np.nan], 3)
    assert final_stage("both", seeg, c["stage_PSG_rej"], c["stage_final"]).tolist() == \
        ["wake", "disagreement", "N3", "REM", "unscored"]
    assert final_stage("yasa", seeg, c["stage_PSG_rej"], c["stage_final"]).tolist() == \
        ["wake", "N3", "N3", "artefact", "unscored"]
    assert final_stage("sleepseeg", seeg).tolist() == ["wake", "N2", "N3", "REM", "N1"]
    assert c["stage_final_N2N3"].tolist()[:4] == [0, 2, 2, 4]


def test_an_epoch_sleepseeg_could_not_score_is_unscored_and_never_wake():
    # step05_A turns SleepSEEG's wake of probability 0 into NaN: no method calls it wake, not even
    # 'both' where YASA's scalp EEG is an artefact (its stage then replaced by SleepSEEG's)
    seeg, psg = [0, np.nan, np.nan], [0, 0, 0]
    c = combine_stages(seeg, psg, [0, 0, 5], 3)
    assert final_stage("sleepseeg", seeg).tolist() == ["wake", "unscored", "unscored"]
    assert final_stage("both", seeg, c["stage_PSG_rej"], c["stage_final"]).tolist() == \
        ["wake", "unscored", "unscored"]


def test_the_windows_of_many_channels_are_those_of_each_channel_alone():
    rng = np.random.default_rng(1)
    signals = rng.standard_normal((3, 30 * 10 * 3 + 7))     # 3 epochs and a bit, at 10 Hz
    many = epoch_window_std(signals, 10, 5, 4)
    assert many.shape == (3, 4, 6) and np.isnan(many[:, 3]).all()
    for channel in range(3):
        alone = window_std(signals[channel], 10, [5, 305, 605, 905])
        np.testing.assert_allclose(many[channel], alone)


def test_the_stability_follows_what_moves_many_channels_not_one_contact():
    rng = np.random.default_rng(3)
    stds = np.exp(rng.standard_normal((9, 40, 6)) * .1)
    stds[:, 10] *= 20                    # every channel at once: a movement
    stds[4, 20] *= 1000                  # one contact alone
    stds[2, 30, 1] = 0.0                 # one flat window on one contact
    index = stability_index(stds, ["wake"] * 20 + ["N2"] * 20)
    assert np.argmax(index) == 10 and index[10] > 3
    assert index[20] < 3 and index[30] < 3
    # z-scored within each stage: a stage louder than another is not unstable for it
    stds[:, 20:] *= 10
    assert np.nanmax(np.delete(stability_index(stds, ["wake"] * 20 + ["N2"] * 20), 10)) < 3


def test_the_stable_wake_is_the_most_stable_in_one_run_without_a_gap():
    onset = np.r_[0:8] * 30.0
    wake, run, prob = np.ones(8, bool), np.array(["01"] * 8), np.full(8, .9)
    index = np.array([1, 1, .2, .2, .3, 1, .1, .1])
    assert stable_wake(wake, run, onset, index, prob, 2) == (6, 7)
    assert stable_wake(wake, run, onset, index, prob, 3) == (2, 4)
    # a window across two runs, past a gap or over a non-wake epoch is never taken
    assert stable_wake(wake, np.array(["01"] * 7 + ["02"]), onset, index, prob, 2) == (2, 3)
    assert stable_wake(wake, run, np.r_[onset[:7], 300.0], index, prob, 2) == (2, 3)
    assert stable_wake(np.r_[wake[:6], False, True], run, onset, index, prob, 2) == (2, 3)
    assert stable_wake(wake, run, onset, index, prob, 9) is None
    assert stable_wake(np.tile([True, False], 4), run, onset, index, prob, 2) is None


def test_wake_on_which_both_methods_agree_comes_before_the_most_stable():
    onset, run = np.r_[0:6] * 30.0, ["01"] * 6
    index, prob = np.array([1, 1, 1, .1, .1, 1]), np.full(6, .9)
    sure = np.array([True, True, True, False, True, True])
    assert stable_wake(np.ones(6, bool), run, onset, index, prob, 2) == (3, 4)
    assert stable_wake(np.ones(6, bool), run, onset, index, prob, 2, sure) in [(0, 1), (1, 2), (4, 5)]
    # no window of agreement: the one with the fewest doubtful epochs
    assert stable_wake(np.ones(6, bool), run, onset, index, prob, 6, sure) == (0, 5)


def test_without_a_stability_the_stable_wake_is_the_surest():
    prob = np.array([.6, .7, .95, .9, .5])
    found = stable_wake(np.ones(5, bool), ["01"] * 5, np.r_[0:5] * 30.0, np.full(5, np.nan), prob, 2)
    assert found == (2, 3)


# --------------------------------------------------------------------------- the table of step05_A

require("mne", "mne_bids", "psutil")

from functions._cfg_defaults import CONSTANTS, DEFAULTS, check_sleep_scoring  # noqa: E402
from functions.night_baseline import table_period  # noqa: E402
from seegma.sleep.table import (clock_minutes, last_wake_baseline, night_start, period_stages, sleep_onset,  # noqa: E402
                                stage_annotations, suggest_baseline)
from functions.sleep_scoring import last_wake_period, read_sleep_stages, suggest_period  # noqa: E402
from functions.tracking import step_params  # noqa: E402


def _table():
    return pd.DataFrame({"run": ["01"] * 4 + ["02"] * 2, "onset": [9, 39, 69, 99, 29, 59],
                         "duration": 30.0, "stage": ["wake", "wake", "N1", "N2", "wake", "REM"]})


def test_the_stages_of_a_run_become_annotations():
    annotations = stage_annotations(_table(), "2")
    assert list(annotations.description) == ["stage/wake", "stage/REM"]
    assert list(annotations.onset) == [29, 59] and set(annotations.duration) == {30}


def test_the_stages_of_a_baseline_period_are_counted_in_time():
    shares = period_stages(_table(), [("01", 9, 69), ("02", 0, 29)])
    assert shares == pytest.approx({"wake": 60 / 89, "unscored": 29 / 89})
    assert period_stages(_table(), [("01", 54, 84)]) == pytest.approx({"wake": 0.5, "N1": 0.5})


def _night():
    n = 14
    return pd.DataFrame({
        "run": ["01"] * 7 + ["02"] * 7, "onset": np.r_[0:7, 0:7] * 30.0 + 1.25, "duration": 30.0,
        "stage": ["N2"] * 2 + ["wake"] * 5 + ["wake"] * 6 + ["N1"],
        "stage_SEEG": pd.array([2] * 2 + [0] * 11 + [1], dtype="Int64"), "probStage_SEEG": .9,
        "stability_SEEG": [1.0] * 7 + [2.0, .5, .4, .5, .6, 2.0, 1.0],
        "stage_PSG": pd.array([2] * 2 + [0] * 11 + [1], dtype="Int64"), "probStage_PSG": .8,
        "stage_PSG_rej": pd.array([2] * 2 + [0] * 11 + [1], dtype="Int64"),
        "absMaxSTDval_PSG": [9.0] * n})        # the scalp EEG plays no part


def test_the_baseline_suggested_is_in_the_format_of_the_preproc_table_and_to_the_second():
    suggestion = suggest_baseline(_night(), 100, "both")
    assert suggestion["text"] == "02: 31.25-131.25" and suggestion["rows"] == (8, 11)
    assert suggestion["n_doubtful"] == 0
    rows = pd.DataFrame({"baseline": [suggestion["text"]]})
    assert table_period(rows, [("a.edf", "01"), ("b.edf", "02")]) == (("02", 31.25, 131.25),)
    assert suggest_baseline(_night(), 300, "both") is None


def test_with_both_the_baseline_suggested_is_where_yasa_too_says_wake():
    night = _night()
    night.loc[9, "stage_PSG_rej"] = -1      # YASA's EEG an artefact: wake by SleepSEEG alone
    both = suggest_baseline(night, 60, "both")
    assert both["rows"] == (10, 11) and both["n_doubtful"] == 0
    assert suggest_baseline(night, 60, "sleepseeg")["rows"] == (8, 9)     # epoch 9 taken again
    assert suggest_baseline(night, 180, "both")["n_doubtful"] == 1     # only run 02 holds 180 s


def _written(tmp_path, yasa=True):
    # a table as step05_A writes it: the stage of every method, n/a for those of YASA without it
    table = pd.DataFrame({"run": ["01", "01"], "onset": [1.25, 31.25], "duration": 30.0,
                          "stage_both": ["wake", "disagreement"], "stage_sleepseeg": ["wake", "N2"],
                          "stage_yasa": ["wake", "N1"], "stability_SEEG_both": [.5, .6],
                          "stability_SEEG_sleepseeg": [.1, .2], "stability_SEEG_yasa": [.3, .4]})
    if not yasa:
        table[["stage_both", "stage_yasa", "stability_SEEG_both", "stability_SEEG_yasa"]] = None
    path = tmp_path / "ses_sleepstages.tsv"
    table.to_csv(path, sep="	", index=False, na_rep="n/a")
    return str(path)


def test_step05_B_reads_the_stages_of_its_method_among_those_step05_A_wrote(tmp_path):
    path = _written(tmp_path)
    yasa = read_sleep_stages(path, "yasa")
    assert yasa["stage"].tolist() == ["wake", "N1"] and yasa["stability_SEEG"].tolist() == [.3, .4]
    assert read_sleep_stages(path, "sleepseeg")["stage"].tolist() == ["wake", "N2"]


def test_step05_B_suggests_the_most_stable_wake_of_the_night_for_the_preproc_table():
    assert suggest_period(None, _night(), "both", 100) == "02: 31.25-131.25"
    assert suggest_period(None, _night(), "both", 300) == ""


def test_a_method_step05_A_could_not_score_or_an_older_table_stops_the_night(tmp_path):
    path = _written(tmp_path, yasa=False)
    assert read_sleep_stages(path, "sleepseeg")["stage"].tolist() == ["wake", "N2"]
    with pytest.raises(ValueError, match="SleepSEEG only"):
        read_sleep_stages(path, "both")
    pd.DataFrame({"run": ["01"], "onset": [1.25], "duration": 30.0, "stage": ["wake"]}).to_csv(
        path, sep="	", index=False)
    with pytest.raises(ValueError, match="older step05_A"):
        read_sleep_stages(path, "sleepseeg")
    assert read_sleep_stages(str(tmp_path / "none.tsv"), "both") is None


def test_a_night_scored_by_the_expert_only_stops_step05_B_on_an_automatic_method(tmp_path):
    path = _written(tmp_path, yasa=False)
    table = pd.read_csv(path, sep="\t")
    table["stage_sleepseeg"] = table["stability_SEEG_sleepseeg"] = None
    table["stage_expert"], table["stability_SEEG_expert"] = ["wake", "N2"], None
    table.to_csv(path, sep="\t", index=False, na_rep="n/a")
    assert read_sleep_stages(path, "expert")["stage"].tolist() == ["wake", "N2"]
    with pytest.raises(ValueError, match="expert's scoring only"):
        read_sleep_stages(path, "sleepseeg")


class _Cfg:
    def __init__(self, **values):
        vars(self).update({k: v for k, v in {**DEFAULTS, **CONSTANTS}.items()
                           if k.startswith(("sleep_", "sleepseeg_", "yasa_", "thresh_reject", "artefact", "baseline_dur",
                                            "baseline_last_wake", "check_baseline", "automatic_scoring", "start_night", "psd_"))})
        vars(self).update(values)


@pytest.mark.parametrize("values, message", [({"sleep_scoring_method": "yasa_only"}, "sleep_scoring_method"),
                                             ({"yasa_eeg": ["C3", "A2", "Cz"]}, "yasa_eeg"),
                                             ({"yasa_eog": 3}, "yasa_eog"),
                                             ({"yasa_eog": " "}, "yasa_eog"),
                                             ({"yasa_scope": "session"}, "yasa_scope"),
                                             ({"sleep_epoch_start": "clock"}, "sleep_epoch_start"),
                                             ({"sleep_epoch_start": True}, "sleep_epoch_start"),
                                             ({"sleep_epoch_start": -5}, "sleep_epoch_start"),
                                             ({"sleep_scoring_method": "expert"}, "needs cfg.sleep_expert_file"),
                                             ({"sleep_expert_file": "hypnogram.txt", "sleep_scoring_method": "expert",
                                               "sleep_expert_labels": ["5", "REM"]}, "sleep_expert_labels"),
                                             ({"sleep_expert_file": "{subject}/hypnogram.txt"}, "sleep_expert_file"),
                                             ({"sleep_expert_file": 3}, "sleep_expert_file"),
                                             ({"automatic_scoring": "no"}, "automatic_scoring"),
                                             ({"automatic_scoring": False}, "needs cfg.sleep_expert_file"),
                                             ({"artefact_window": 7}, "artefact_window"),
                                             ({"baseline_dur": 10}, "baseline_dur"),
                                             ({"baseline_last_wake_search_sec": 60}, "baseline_last_wake_search_sec"),
                                             ({"check_baseline": "yes"}, "check_baseline"),
                                             ({"psd_chans": "yes"}, "psd_chans"),
                                             ({"psd_atlas": ""}, "psd_atlas"),
                                             ({"sleep_scoring_all_channels": 1}, "sleep_scoring_all_channels"),
                                             ({"sleep_scoring_set": "last"}, "sleep_scoring_set"),
                                             ({"sleep_scoring_set": 0}, "sleep_scoring_set"),
                                             ({"sleepseeg_set": True}, "sleepseeg_set"),
                                             ({"sleepseeg_set": "again"}, "sleepseeg_set"),
                                             ({"start_night": "25:00"}, "start_night"),
                                             ({"start_night": "evening"}, "start_night"),
                                             ({"sleep_onset_min_sec": -1}, "sleep_onset_min_sec"),
                                             ({"sleep_onset_max_wake_sec": "2 min"}, "sleep_onset_max_wake_sec"),
                                             ({"sleep_night_runs": {"QZAe": (5, 13)}}, "sleep_night_runs"),
                                             ({"sleep_night_runs": {"QZAe": {1: 5}}}, "sleep_night_runs"),
                                             ({"sleep_night_runs": {"QZAe": {1: (13, 5)}}}, "the first after the last"),
                                             ({"sleep_night_runs": {"QZAe": {1: (0, 4)}}}, "whole number above 0"),
                                             ({"sleep_night_runs": {"QZAe": {"x": (1, 4)}}}, "session"),
                                             ({"sleep_night_runs": [5, 13]}, "sleep_night_runs")])
def test_the_sleep_settings_are_refused_when_they_cannot_be_what_they_say(values, message):
    check_sleep_scoring(_Cfg(yasa_eeg="Cz"))
    check_sleep_scoring(_Cfg(sleep_epoch_start=0, sleep_scoring_method="expert", sleep_expert_file="/h/{sub}/ses-{ses}.txt",
                             sleep_expert_labels={"5": "REM", "MT": None}))
    # without the automatic scoring, the method is the expert's whatever cfg.sleep_scoring_method says
    check_sleep_scoring(_Cfg(automatic_scoring=False, sleep_scoring_method="both", sleep_expert_file="/h/{sub}.txt"))
    for check in (True, False, "only"):
        check_sleep_scoring(_Cfg(yasa_eeg="Cz", check_baseline=check))
    check_sleep_scoring(_Cfg(sleep_night_runs={"QZAe": {1: (5, 13), "02": [2, 2]}}))
    for number in (None, 2, "02"):
        check_sleep_scoring(_Cfg(sleep_scoring_set=number, sleepseeg_set=number))
    check_sleep_scoring(_Cfg(sleepseeg_set="new"))
    for start in ("20:00", "20h", "8pm", 21, None):
        check_sleep_scoring(_Cfg(start_night=start))
    with pytest.raises(ValueError, match=message):
        check_sleep_scoring(_Cfg(**values))


def test_without_the_automatic_scoring_the_stage_kept_is_the_experts():
    from functions.sleep_scoring import SleepScoringSettings

    cfg = _Cfg(automatic_scoring=False, sleep_scoring_method="both", sleep_expert_file="/h/{sub}.txt",
               line_freq=50, channel_naming="plain")
    settings = SleepScoringSettings.from_cfg(cfg)
    assert settings.method == "expert" and not settings.automatic and not settings.needs_yasa
    cfg.automatic_scoring = True
    assert SleepScoringSettings.from_cfg(cfg).method == "both"


def test_the_method_kept_is_a_setting_of_step06_for_a_recording_with_sleep_only():
    # step05_B no longer writes the stages: step06 judges the epochs of a night - or of a task
    # recorded during sleep - by those of the method
    night, task = _Cfg(has_task=False, has_sleep=True), _Cfg(has_task=True, has_sleep=False)
    sleep_task = _Cfg(has_task=True, has_sleep=True)
    assert "s06_sleep_scoring_method" in step_params(night, "step06")
    assert "s06_sleep_scoring_method" in step_params(sleep_task, "step06")
    assert "s06_sleep_scoring_method" not in step_params(task, "step06")
    assert "s05_sleep_scoring_method" not in step_params(night, "step05_B")
    assert "s05_sleep_scoring_method" not in step_params(sleep_task, "step05_B")
    assert "s05a_sleep_scoring_method" not in step_params(night, "step05_A")
    for cfg in (night, sleep_task):
        assert "s06_automatic_scoring" in step_params(cfg, "step06")
        assert "s05a_automatic_scoring" in step_params(cfg, "step05_A")
    assert "s06_automatic_scoring" not in step_params(task, "step06")
    # a task keeps its own settings, a night does not read them
    assert "s05_trig_epochs" in step_params(sleep_task, "step05_B")
    assert "s05_trig_epochs" not in step_params(night, "step05_B")


def test_the_baseline_of_the_preproc_table_is_shaded_on_every_hypnogram():
    import matplotlib
    matplotlib.use("Agg")
    from seegma.sleep.plots import plot_hypnograms

    times = pd.date_range("2026-01-01 22:00", periods=10, freq="30s").to_numpy()
    rows = [("A", np.zeros(10), "None"), ("B", np.ones(10), "None")]
    chosen = [(times[1], times[3], "run-01"), (times[5], times[6])]
    fig = plot_hypnograms(times, rows, chosen=chosen, spans=[(times[0], times[2]), None])
    for ax in fig.axes:
        labels = [h.get_label() for h in ax.get_legend().legend_handles]
        assert labels.count("baseline (preproc table)") == 1
    assert len(fig.axes[1].patches) == 2 and len(fig.axes[0].patches) == 3     # the suggestion on A only


def test_the_night_proper_is_dashed_on_every_hypnogram():
    import matplotlib
    matplotlib.use("Agg")
    from seegma.sleep.plots import plot_hypnograms

    times = pd.date_range("2026-01-01 22:00", periods=10, freq="30s").to_numpy()
    rows = [("A", np.zeros(10), "None"), ("B", np.ones(10), "None")]
    for ax in plot_hypnograms(times, rows).axes:
        assert not [l for l in ax.get_lines() if l.get_linestyle() == "--"] and ax.get_legend() is None
    fig = plot_hypnograms(times, rows, night=(times[2], times[8]))
    for ax in fig.axes:
        dashed = [l for l in ax.get_lines() if l.get_linestyle() == "--"]
        assert [l.get_xdata()[0] for l in dashed] == [times[2], times[8]]
        assert [h.get_label() for h in ax.get_legend().legend_handles] == ["night proper (SleepSEEG normalisation)"]


def test_a_night_of_sleep_night_runs_the_table_has_not_is_reported():
    from functions._cfg_defaults import unmatched_night_runs

    nights = [("GRE_2026_QZAe", 1), ("GRE_2026_QZAe", "02")]
    assert unmatched_night_runs({"GRE_2026_QZAe": {1: (5, 13), 2: (2, 9)}}, nights) == []
    assert unmatched_night_runs({}, nights) == []
    missing = unmatched_night_runs({"QZAe": {1: (5, 13), 2: (2, 9)}, "GRE_2026_QZAe": {3: (1, 2)}}, nights)
    assert missing == ["'QZAe' is not a CHU_ID of the preproc table (its CHU_IDs: ['GRE_2026_QZAe'])",
                       "'GRE_2026_QZAe' has no session 3 in the preproc table (its sessions: [1, 2])"]


@pytest.mark.parametrize("dated", [True, False])
def test_the_stages_are_added_to_a_recording_that_already_has_annotations(dated):
    # a recording of the BIDS dataset holds annotations timed from its measurement date: mne adds
    # only annotations of the same origin
    import mne
    from datetime import datetime, timezone
    from seegma.sleep.table import add_annotations

    raw = mne.io.RawArray(np.zeros((1, 2000)), mne.create_info(["a"], 10.0), first_samp=50, verbose="error")
    if dated:
        raw.set_meas_date(datetime(2026, 3, 18, 18, 46, 26, tzinfo=timezone.utc))
    raw.set_annotations(mne.Annotations([3.0], [1.0], ["already"]))     # 3 s after the first sample
    add_annotations(raw, stage_annotations(_table(), "01"))
    events, ids = mne.events_from_annotations(raw, verbose="error")
    # the first stage 9 s after the first sample, the annotation already there kept
    assert events[events[:, 2] == ids["stage/wake"], 0][0] == raw.first_samp + 90
    assert events[events[:, 2] == ids["already"], 0][0] == raw.first_samp + 30


# --------------------------------------------------------------------------- the scoring of an expert

def test_an_expert_scoring_is_read_whatever_its_labels_and_layout(tmp_path):
    one_per_line = tmp_path / "hypnogram.txt"                      # no header, no onset: from the start of the run
    one_per_line.write_text("W\nN1\nS2\nstage 3\nR\nMT\n\n")
    table = read_expert(str(one_per_line))
    assert table["stage"].tolist() == [0, 1, 2, 3, 4, -1]
    assert table["onset"].tolist() == [0, 30, 60, 90, 120, 150] and table["run"].isna().all()

    coded = tmp_path / "scoring.csv"                               # the header, the pipeline's codes, a run
    coded.write_text("Run,Onset,Stage\n1,1.25,0\n1,31.25,2.0\n2,1.25,4\n")
    table = read_expert(str(coded))
    assert table["run"].tolist() == ["01", "01", "02"] and table["stage"].tolist() == [0, 2, 4]
    assert table["onset"].tolist() == [1.25, 31.25, 1.25]

    tsv = tmp_path / "scoring.tsv"                                 # R&K: stage 4 is N3 by name, REM is 5 by label
    tsv.write_text("stage\nS4\nN4\n5\n")
    assert read_expert(str(tsv), {"5": "REM"})["stage"].tolist() == [3, 3, 4]
    with pytest.raises(ValueError, match="cannot read: \\['5'\\]"):
        read_expert(str(tsv))


def test_an_expert_scoring_is_refused_when_it_cannot_be_read_as_it_says(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("epoch\tscore\n1\tW\n")
    with pytest.raises(ValueError, match="no stage column"):
        read_expert(str(path))
    path.write_text("stage\tduration\nW\t20\n")
    with pytest.raises(ValueError, match="epochs of \\[20.0\\] s"):     # to be compared: 30 s only
        read_expert(str(path))
    path.write_text("stage\nwake\nsleepy\n")
    with pytest.raises(ValueError, match="sleepy"):
        read_expert(str(path))
    with pytest.raises(FileNotFoundError):
        read_expert(str(tmp_path / "none.txt"))
    with pytest.raises(ValueError, match="expert label meaning"):
        read_expert(pd.DataFrame({"stage": ["W"]}), {"W": "awake-ish"})


def test_alone_an_expert_scoring_may_have_epochs_of_any_length_but_never_overlapping():
    twenty = pd.DataFrame({"stage": ["W", "N2", "N3"], "duration": ["20", "20", "10"]})
    table = read_expert(twenty, any_duration=True)
    assert table["onset"].tolist() == [0.0, 20.0, 40.0] and table["duration"].tolist() == [20.0, 20.0, 10.0]
    with pytest.raises(ValueError, match="the pipeline scores epochs of 30 s"):
        read_expert(twenty)                                  # to be compared with SleepSEEG: 30 s only
    gaps = read_expert(pd.DataFrame({"onset": ["5", "25", "100"], "duration": ["20", "20", "20"],
                                     "stage": ["W", "W", "N2"]}), any_duration=True)
    assert gaps["onset"].tolist() == [5.0, 25.0, 100.0]
    # epochs of 20 s without their duration: read as 30 s, they overlap
    with pytest.raises(ValueError, match="overlap.*duration column"):
        read_expert(pd.DataFrame({"onset": ["0", "20", "40"], "stage": ["W", "N1", "N2"]}), any_duration=True)
    with pytest.raises(ValueError, match="above 0"):
        read_expert(pd.DataFrame({"stage": ["W"], "duration": ["0"]}), any_duration=True)


def test_the_stable_wake_of_epochs_of_any_length_lasts_the_seconds_asked():
    table = pd.DataFrame({"run": ["01"] * 6, "onset": [0.0, 20, 40, 60, 100, 120], "duration": 20.0,
                          "stage": ["wake"] * 6, "stability_SEEG": [3.0, 1, 1, 1, .1, .1],
                          "stage_SEEG": np.nan, "probStage_SEEG": np.nan, "stage_PSG": np.nan,
                          "probStage_PSG": np.nan})
    suggestion = suggest_baseline(table, 60, "expert")
    # 100-140 s is the most stable but holds 40 s only: a gap at 80 s
    assert suggestion["text"] == "01: 20-80" and suggestion["rows"] == (1, 3)
    assert suggest_baseline(table, 100, "expert") is None


def test_the_expert_stage_goes_to_the_epoch_that_starts_where_its_own_does():
    expert = read_expert(pd.DataFrame({"run": ["01", "01", "02"], "onset": [0, 30, 0], "stage": ["W", "N2", "REM"]}))
    codes, left = expert_codes(expert, "01", [0.0, 30.004, 60.0])
    assert codes[:2].tolist() == [0, 2] and np.isnan(codes[2]) and left == 0     # no epoch at 60 s: unscored
    assert expert_codes(expert, 2, [0.0, 30.0])[0][0] == 4                      # the run as a number
    codes, left = expert_codes(expert, "01", [1.25, 31.25])                     # another grid: none, and all unmatched
    assert np.isnan(codes).all() and left == 2
    assert final_stage("expert", [0, 0, 0], stage_expert=[0, -1, np.nan]).tolist() == ["wake", "unscored", "unscored"]
    with pytest.raises(ValueError, match="stages were not given"):
        final_stage("expert", [0])


# --------------------------------------------------------------------------- the last wake before sleep

def _evening(stages, stability=None, run="01"):
    """A night of 30 s epochs from 0 s: `stages`, its stability (1 everywhere unless given), every
    method saying what `stages` says (SleepSEEG and YASA agree)."""
    n = len(stages)
    codes = pd.array([{"wake": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}.get(st, -1) for st in stages], dtype="Int64")
    return pd.DataFrame({"run": run, "onset": np.arange(n) * 30.0, "duration": 30.0, "stage": stages,
                         "stage_SEEG": codes, "probStage_SEEG": .9, "stage_PSG": codes, "probStage_PSG": .9,
                         "stage_PSG_rej": codes,
                         "stability_SEEG": np.ones(n) if stability is None else np.asarray(stability, float)})


def test_the_last_wake_is_the_most_stable_2_min_of_the_10_min_before_the_first_epoch_of_sleep():
    # 30 min of wake, N1 at 900 s: the 10 min searched are 300-900 s (epochs 10-29). The most stable
    # stretch of the night (epochs 0-3) is before them, not taken
    stability = np.ones(40)
    stability[0:4] = .1
    stability[16:20] = .3
    night = _evening(["wake"] * 30 + ["N1"] + ["N2"] * 9, stability)
    found = last_wake_baseline(night, 120, 600, "both")
    assert found["onset"] == {"row": 30, "run": "01", "start": 900.0, "stage": "N1", "time": None}
    assert found["search"] == [("01", 300.0, 900.0)] and found["longest"] == 600.0
    assert found["text"] == "01: 480-600" and found["rows"] == (16, 19)
    assert found["mean_stability"] == pytest.approx(.3) and found["n_doubtful"] == 0


def test_the_first_epoch_of_sleep_is_any_stage_but_wake_unscored_and_artefacts():
    night = _evening(["wake"] * 6 + ["artefact", "unscored", "disagreement"] + ["wake"] * 6 + ["REM", "N2"])
    found = last_wake_baseline(night, 60, 600, "sleepseeg")
    assert found["onset"]["stage"] == "REM" and found["onset"]["start"] == 450.0
    # the stretch is wake without a gap: not across the unscored epochs; equal stability, the closest to sleep
    assert found["text"] == "01: 390-450"


def test_without_a_stability_the_last_wake_is_the_one_just_before_sleep():
    night = _evening(["wake"] * 25 + ["N1"] * 3, np.full(28, np.nan))
    assert last_wake_baseline(night, 120, 600, "expert")["text"] == "01: 630-750"


def test_with_both_the_last_wake_is_where_yasa_too_says_wake():
    night = _evening(["wake"] * 10 + ["N2"] * 2, [1, 1, 1, 1, 1, 1, 1, .1, .1, 1, 1, 1])
    night.loc[8, "stage_PSG_rej"] = -1       # YASA's EEG an artefact there: wake by SleepSEEG alone
    assert last_wake_baseline(night, 60, 600, "both")["rows"] != (7, 8)
    assert last_wake_baseline(night, 60, 600, "sleepseeg")["rows"] == (7, 8)


def test_no_sleep_or_no_wake_long_enough_before_it_gives_no_last_wake():
    assert last_wake_baseline(_evening(["wake"] * 10), 120, 600) is None
    # 90 s of wake before sleep, the longest of the search window: none, saying how long it was
    found = last_wake_baseline(_evening(["unscored"] * 7 + ["wake"] * 3 + ["N1"]), 120, 600, "sleepseeg")
    assert found["onset"]["start"] == 300.0 and found["text"] == "" and found["start"] is None
    assert found["longest"] == 90.0
    # the onset of sleep in the first epochs of the night: the search window starts with it
    found = last_wake_baseline(_evening(["wake"] * 3 + ["N1"]), 60, 600, "sleepseeg")
    assert found["search"] == [("01", 0.0, 90.0)] and found["text"] == "01: 30-90"
    assert last_wake_baseline(_evening(["N1"] + ["wake"] * 10), 60, 600, "sleepseeg")["longest"] == 0.0


def test_sleep_early_in_a_run_takes_the_last_wake_at_the_end_of_the_run_before():
    # without a datetime, the runs end to end: run 02 starts where the 300 s of run 01 end
    night = pd.concat([_evening(["wake"] * 10, run="01"), _evening(["wake"] * 2 + ["N1"], run="02")],
                      ignore_index=True)
    found = last_wake_baseline(night, 60, 600, "sleepseeg")
    assert found["onset"]["run"] == "02" and found["text"] == "02: 0-60"      # the closest to sleep
    assert found["search"] == [("01", 0.0, 300.0), ("02", 0.0, 60.0)]
    # 2 min do not fit in run 02: the end of run 01; a stretch is never across two runs
    found = last_wake_baseline(night, 120, 600, "sleepseeg")
    assert found["text"] == "01: 180-300" and found["rows"] == (6, 9)
    assert last_wake_baseline(night, 120, 100, "sleepseeg")["text"] == ""


def test_the_search_window_is_on_the_clock_of_the_night_when_the_epochs_have_one():
    night = pd.concat([_evening(["wake"] * 10, run="01"), _evening(["wake"] * 2 + ["N1"], run="02")],
                      ignore_index=True)
    start = pd.Timestamp("2026-01-01 22:00")
    # run 02 starts 15 min after the end of run 01: the 10 min before sleep hold only its 60 s
    night["datetime"] = [start + pd.Timedelta(seconds=30 * i) for i in range(10)] +         [start + pd.Timedelta(minutes=20, seconds=30 * i) for i in range(3)]
    found = last_wake_baseline(night, 60, 600, "sleepseeg")
    assert found["search"] == [("02", 0.0, 60.0)] and found["text"] == "02: 0-60"
    assert last_wake_baseline(night, 120, 600, "sleepseeg")["text"] == ""
    assert last_wake_baseline(night, 120, 1800, "sleepseeg")["text"] == "01: 180-300"


def test_step05_B_finds_the_last_wake_in_the_table_step05_A_wrote(tmp_path):
    # the table as step05_A writes it, read back as step05_B reads it: the stage and stability of the method
    stability = np.ones(40)
    stability[16:20] = .3
    night = _evening(["wake"] * 30 + ["N1"] + ["N2"] * 9, stability)
    table = night.rename(columns={"stage": "stage_sleepseeg", "stability_SEEG": "stability_SEEG_sleepseeg"})
    path = tmp_path / "ses_sleepstages.tsv"
    table.to_csv(path, sep="	", index=False, na_rep="n/a")
    found = last_wake_period(read_sleep_stages(str(path), "sleepseeg"), "sleepseeg", 120, 600)
    assert found["text"] == "01: 480-600" and found["search"] == [("01", 300.0, 900.0)]
    assert found["onset"]["stage"] == "N1" and found["mean_stability"] == pytest.approx(.3)


def test_a_night_without_a_last_wake_says_why_and_what_to_change():
    with pytest.raises(ValueError, match="no onset of sleep"):
        last_wake_period(_evening(["wake"] * 10), "sleepseeg", 120, 600)
    with pytest.raises(ValueError, match=r"no 120 s of consecutive wake.*longest wake 90 s.*cfg.baseline_dur"):
        last_wake_period(_evening(["unscored"] * 7 + ["wake"] * 3 + ["N1"]), "sleepseeg", 120, 600)


def test_the_expert_s_scoring_alone_needs_no_column_of_sleepseeg_or_yasa():
    night = _evening(["wake"] * 6 + ["N2"], np.full(7, np.nan))[["run", "onset", "duration", "stage", "stability_SEEG"]]
    assert last_wake_period(night, "expert", 60, 600)["text"] == "01: 120-180"


# --------------------------------------------------------------------------- the onset of sleep

def test_the_onset_of_sleep_is_the_first_stretch_of_sleep_long_enough_its_interruptions_short():
    # a doze of 2 min, 10 min of wake, then 6 min of sleep broken by 1 min of wake
    night = _evening(["wake"] * 10 + ["N1"] * 4 + ["wake"] * 20 + ["N2"] * 6 + ["wake"] * 2 + ["N2"] * 4)
    assert sleep_onset(night) == 10                                       # the first epoch of sleep
    assert sleep_onset(night, min_sleep=300, max_wake=60) == 34           # the doze too short; 1 min bridged
    assert sleep_onset(night, min_sleep=300, max_wake=30) is None         # 1 min breaks the stretch: 3 + 2 min
    assert sleep_onset(night, min_sleep=120, max_wake=30) == 10           # the doze is 2 min
    # only wake interrupts: 10 min unscored between the doze and the sleep, and a gap between two runs, do not
    night = _evening(["N1"] * 4 + ["unscored"] * 20 + ["N2"] * 6)
    assert sleep_onset(night, min_sleep=900, max_wake=0) == 0
    night = pd.concat([_evening(["N2"] * 4, run="01"), _evening(["N2"] * 4, run="02")], ignore_index=True)
    night["datetime"] = [pd.Timestamp("2026-01-01 23:00") + pd.Timedelta(seconds=30 * i + (600 if i > 3 else 0))
                         for i in range(8)]
    assert sleep_onset(night, min_sleep=840, max_wake=0) == 0             # 2 + 10 + 2 min on the clock


def test_the_onset_of_sleep_is_looked_for_from_start_night_on_the_day_nearest_the_recording():
    night = _evening(["N2"] * 4 + ["wake"] * 8 + ["N2"] * 8)
    start = pd.Timestamp("2026-01-01 19:55")
    night["datetime"] = [start + pd.Timedelta(seconds=30 * i) for i in range(len(night))]
    assert sleep_onset(night, min_sleep=60) == 0
    assert sleep_onset(night, "20:00", min_sleep=60) == 12                # the doze before 20:00 left out
    assert str(night_start(night, "8pm")) == "2026-01-01 20:00:00"
    night["datetime"] = night["datetime"] + pd.Timedelta(hours=5)         # from 00:55: the night started the day before
    assert str(night_start(night, "20:00")) == "2026-01-01 20:00:00" and sleep_onset(night, "20:00") == 0
    assert night_start(night.assign(datetime=None), "20:00") is None      # no datetime: not read
    assert sleep_onset(night.assign(datetime=None), "23:00", min_sleep=60) == 0
    with pytest.raises(ValueError, match="time of day"):
        clock_minutes("25h")


def test_the_last_wake_is_before_the_onset_of_sleep_of_cfg(tmp_path):
    # a doze of 1 min at 5 min, then wake to 20 min, then 1 h of sleep
    night = _evening(["wake"] * 10 + ["N1"] * 2 + ["wake"] * 28 + ["N2"] * 120)
    found = last_wake_period(night, "sleepseeg", 120, 600, None, 3600, 120)
    assert found["onset"]["row"] == 40 and found["text"] == "01: 1080-1200" and found["night_start"] is None
    assert last_wake_period(night, "sleepseeg", 120, 600)["onset"]["row"] == 10          # by default, the doze
    with pytest.raises(ValueError, match=r"no stretch of 7200 s of sleep.*cfg.sleep_onset_min_sec"):
        last_wake_period(night, "sleepseeg", 120, 600, None, 7200, 120)


# --------------------------------------------------------------------------- the night proper

def test_the_runs_of_the_night_proper_are_those_of_cfg_for_that_night_only():
    import logging
    from functions.sleep_scoring import SleepScoringSettings, _night_runs
    settings = SleepScoringSettings(night_runs={("QZAe", 1): ("05", "13")})
    assert settings.night_runs_of("QZAe", "01") == ("05", "13")
    assert settings.night_runs_of("QZAe", 2) is None and SleepScoringSettings().night_runs_of("QZAe", 1) is None
    runs = [f"{r:02d}" for r in range(1, 12)]
    logger = logging.getLogger("test")
    assert _night_runs(logger, runs, None) == runs
    assert _night_runs(logger, runs, ("05", "13")) == runs[4:]        # 12 and 13 not in the session: a warning
    with pytest.raises(ValueError, match="has none of them"):
        _night_runs(logger, runs, ("20", "22"))


def test_the_first_epoch_of_sleep_is_looked_for_in_the_night_proper_its_wake_on_the_clock(tmp_path):
    # run 01, the evening: a doze (N2) then wake; run 02, the night proper: 1 min of wake, then sleep
    night = pd.concat([_evening(["wake"] * 4 + ["N2"] + ["wake"] * 5, run="01"),
                       _evening(["wake"] * 2 + ["N1"] + ["N2"] * 3, run="02")], ignore_index=True)
    assert last_wake_baseline(night, 60, 600, "sleepseeg")["onset"]["run"] == "01"    # every run: the doze
    night["night"] = night["run"] == "02"
    found = last_wake_baseline(night, 120, 600, "sleepseeg")
    assert found["onset"] == {"row": 12, "run": "02", "start": 60.0, "stage": "N1", "time": None}
    # 2 min do not fit in run 02: the wake at the end of run 01, after the doze, within the 10 min
    assert found["text"] == "01: 180-300"
    assert found["search"][0][0] == "01" and found["run"] == "01"
    # read back from the table as step05_A writes it (True / False), the same
    table = night.rename(columns={"stage": "stage_sleepseeg", "stability_SEEG": "stability_SEEG_sleepseeg"})
    path = tmp_path / "ses_sleepstages.tsv"
    table.to_csv(path, sep="	", index=False, na_rep="n/a")
    assert last_wake_period(read_sleep_stages(str(path), "sleepseeg"), "sleepseeg", 120, 600)["onset"]["run"] == "02"


# --------------------------------------------------------------------------- YASA over the night

def _yasa_parts(counts, eog=(True, True, True), seed=0):
    rng = np.random.default_rng(seed)
    samples = int(EPOCH_SEC * 256)
    return [(f"{k + 1:02d}", n, {"eeg": rng.normal(size=n * samples) + 10 * k,
                                 "eog": rng.normal(size=n * samples) if has else None, "emg": None})
            for k, (n, has) in enumerate(zip(counts, eog))]


def test_yasa_scores_the_runs_of_a_night_in_one_call():
    """The runs are put end to end and scored at once: one call, on the signal of every run in order,
    and each run gets back its own epochs."""
    require("mne_bids")
    import logging
    from functions.sleep_scoring import _yasa_night

    calls = []

    def score(eeg, sfreq, eog, emg, age, male):
        calls.append((eeg, eog, emg, age, male))
        n = len(eeg) // int(EPOCH_SEC * sfreq)
        # the stage of an epoch: the run it comes from, read on the level of its signal
        level = eeg.reshape(n, -1).mean(axis=1)
        return np.round(level / 10).astype(int), np.linspace(0.5, 1.0, n)

    runs = _yasa_parts([3, 2, 4])
    scalp = {run: {"EEG": "cz", "EOG": "eog1", "EMG": ""} for run, _, _ in runs}
    stages, probs = _yasa_night(logging.getLogger("test"), score, runs, scalp, 30, 1)
    assert len(calls) == 1
    eeg, eog, emg, age, male = calls[0]
    assert len(eeg) == len(eog) == 9 * int(EPOCH_SEC * 256) and emg is None and (age, male) == (30, 1)
    assert np.array_equal(eeg, np.concatenate([parts["eeg"] for _, _, parts in runs]))
    assert [s.tolist() for s in stages] == [[0, 0, 0], [1, 1], [2, 2, 2, 2]]
    assert np.allclose(np.concatenate(probs), np.linspace(0.5, 1.0, 9))
    assert scalp["02"]["EOG"] == "eog1"


def test_yasa_over_the_night_reads_the_eog_only_when_every_run_has_it(caplog):
    require("mne_bids")
    import logging
    from functions.sleep_scoring import _yasa_night

    seen = {}

    def score(eeg, sfreq, eog, emg, age, male):
        seen["eog"] = eog
        n = len(eeg) // int(EPOCH_SEC * sfreq)
        return np.zeros(n - 1, int), np.ones(n - 1)        # and one epoch short: the last one unscored

    runs = _yasa_parts([2, 2, 2], eog=(True, False, True))
    scalp = {run: {"EEG": "cz", "EOG": "eog1" if parts["eog"] is not None else "", "EMG": ""}
             for run, _, parts in runs}
    with caplog.at_level(logging.WARNING):
        stages, _ = _yasa_night(logging.getLogger("test"), score, runs, scalp, None, None)
    assert seen["eog"] is None and all(v["EOG"] == "" for v in scalp.values())
    assert "scores without the EOG" in caplog.text and "the last 1 unscored" in caplog.text
    assert np.isnan(stages[2][-1]) and not np.isnan(np.concatenate(stages)[:-1]).any()


def test_yasa_over_the_night_refuses_a_run_off_its_grid():
    require("mne_bids")
    import logging
    from functions.sleep_scoring import _yasa_night

    runs = _yasa_parts([2, 2])
    runs[0][2]["eeg"] = runs[0][2]["eeg"][:-5]
    with pytest.raises(ValueError, match="would not fall on those of its runs"):
        _yasa_night(logging.getLogger("test"), lambda *a: None, runs, {}, None, None)
@pytest.mark.parametrize("eog, bads, expected", [(True, [], ("eog1", "eog2")), (True, ["eog1"], ("eog2",)),
                                                 ("EOG2", [], ("eog2",)), ("eog2", ["eog2"], ()),
                                                 (False, [], ())])
def test_cfg_yasa_eog_picks_the_pair_the_one_left_a_named_one_or_none(eog, bads, expected):
    require("mne_bids")
    import logging
    import mne
    from functions.sleep_scoring import SleepScoringSettings, _scalp_channels
    raw = mne.io.RawArray(np.zeros((3, 10)), mne.create_info(["cz", "eog1", "eog2"], 256, ["eeg", "eog", "eog"]),
                          verbose="ERROR")
    found = _scalp_channels(logging.getLogger("test"), raw, bads, SleepScoringSettings(eeg=("cz",), eog=eog))
    assert found == (("cz",), expected, ())


def test_cfg_yasa_eog_naming_a_channel_the_recording_lacks_is_refused():
    require("mne_bids")
    import logging
    import mne
    from functions.sleep_scoring import SleepScoringSettings, _scalp_channels
    raw = mne.io.RawArray(np.zeros((2, 10)), mne.create_info(["cz", "eog1"], 256, ["eeg", "eog"]), verbose="ERROR")
    with pytest.raises(ValueError, match="its EOG channels: \\['eog1'\\]"):
        _scalp_channels(logging.getLogger("test"), raw, [], SleepScoringSettings(eeg=("cz",), eog="LOC"))


