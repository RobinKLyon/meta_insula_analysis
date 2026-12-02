"""Sleep graphoelements (seegma.sleep.events): stages of times, density per stage, the evoked-event test
and its sham onsets; the YASA detectors on synthetic spindles and slow waves when YASA is installed."""
import numpy as np
import pandas as pd
import pytest

from seegma.sleep import (detect_slow_waves, detect_spindles, event_density, events_after, evoked_events,
                          sham_onsets, stage_intervals, stage_of)

SF = 256


def night_table():
    """Ten 30-s epochs: wake, N2 x4, REM, N3 x3, wake."""
    return pd.DataFrame({"onset": np.arange(10) * 30.0, "duration": 30.0,
                         "stage": [0, 2, 2, 2, 2, 4, 3, 3, 3, 0]})


def test_stages_of_times_and_merged_intervals():
    t = night_table()
    assert stage_of([1, 31, 160, 200, 299, 301], t).tolist() == [0, 2, 4, 3, 0, -1]
    assert stage_intervals(t, (2, 3)).tolist() == [[30.0, 150.0], [180.0, 270.0]]


def test_density_counts_events_per_minute_of_their_stage():
    ev = pd.DataFrame({"peak": [35.0, 40.0, 100.0, 200.0, 5.0]})
    d = event_density(ev, night_table())
    assert d[2] == pytest.approx(3 / 2.0)          # three events in two minutes of N2
    assert d[3] == pytest.approx(1 / 1.5) and d[0] == pytest.approx(1 / 1.0) and d[4] == 0


def test_sham_onsets_stay_in_the_allowed_stages_and_away_from_the_stimuli():
    allowed = stage_intervals(night_table(), (2, 3))
    stim = np.array([60.0, 100.0, 200.0])
    sham = sham_onsets(allowed, 30, n_sets=50, avoid=stim, margin=3.0)
    assert np.all(np.isin(stage_of(sham.ravel() - 1.3, night_table()), [2, 3]))
    assert np.all(np.isin(stage_of(sham.ravel() + 1.3, night_table()), [2, 3]))
    assert np.min(np.abs(sham.ravel()[:, None] - stim[None, :])) >= 3.0


def test_evoked_events_finds_an_evoked_rate_and_not_a_flat_one():
    rng = np.random.default_rng(0)
    onsets = np.sort(rng.uniform(40, 1960, 120))
    onsets = onsets[np.r_[True, np.diff(onsets) > 3]]
    background = np.sort(rng.uniform(0, 2000, 300))             # 0.15 events/s, unrelated to stimuli
    evoked = onsets[rng.random(onsets.size) < 0.5] + rng.uniform(0.4, 0.9)
    allowed = np.array([[0.0, 2000.0]])
    sham = sham_onsets(allowed, onsets.size, n_sets=200, avoid=onsets)
    flat = evoked_events(background, onsets, sham=sham)
    assert flat["p_mcnemar"] > 0.05 and flat["p_sham"] > 0.05
    r = evoked_events(np.sort(np.r_[background, evoked]), onsets, sham=sham)
    assert r["post"] > r["pre"] + 0.3 and r["p_mcnemar"] < 1e-4 and r["p_sham"] < 0.01


def test_close_onsets_are_flagged():
    with pytest.warns(UserWarning, match="closer than the windows"):
        evoked_events([5.2], [5.0, 6.0, 30.0])
    assert events_after([], [1.0, 2.0], (0.3, 1.3)).tolist() == [False, False]


# --------------------------------------------------------------------------- the detectors (YASA)

def synthetic_n2(minutes=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(minutes * 60 * SF) / SF
    x = rng.normal(0, 10e-6, t.size)
    sp, sw = np.arange(20, minutes * 60 - 20, 20.0), np.arange(30, minutes * 60 - 20, 20.0)
    for s in sp:
        w = (t >= s) & (t < s + 1)
        x[w] += 40e-6 * np.sin(2 * np.pi * 13 * t[w]) * np.hanning(w.sum())
    for s in sw:
        w = (t >= s) & (t < s + 1.25)
        x[w] -= 120e-6 * np.sin(2 * np.pi * 0.8 * (t[w] - s))
    table = pd.DataFrame({"onset": np.arange(minutes * 2) * 30.0, "duration": 30.0, "stage": 2})
    return x, sp, sw, table


def test_detectors_find_the_planted_spindles_and_slow_waves():
    pytest.importorskip("yasa")
    x, sp, sw, table = synthetic_n2()
    spindles = detect_spindles(x, SF, table)
    waves = detect_slow_waves(x, SF, table)
    assert len(spindles) == sp.size and len(waves) == sw.size
    assert np.all(np.abs(np.sort(spindles["peak"].to_numpy()) - (sp + 0.5)) < 0.3)
    assert set(spindles["Stage"]) == {2}


def test_detection_is_restricted_to_the_stages_asked():
    pytest.importorskip("yasa")
    x, sp, sw, table = synthetic_n2()
    table.loc[table["onset"] >= 120, "stage"] = 4              # the last two minutes in REM
    spindles = detect_spindles(x, SF, table, stages=(2, 3))
    assert spindles["peak"].max() < 120 and len(spindles) == np.sum(sp + 1 < 120)


def test_scalp_amplitude_limits_drop_large_intracranial_slow_waves_unless_raised():
    pytest.importorskip("yasa")
    x, sp, sw, table = synthetic_n2()
    big = x * 5                                                # slow waves of -600 uV
    assert len(detect_slow_waves(big, SF, table)) == 0
    assert len(detect_slow_waves(big, SF, table, amp_neg=(40, 1000), amp_pos=(10, 800),
                                 amp_ptp=(75, 2000))) == sw.size


def test_stage_table_reads_the_method_asked_from_the_table_of_step05a(tmp_path):
    from seegma.sleep import stage_intervals, stage_of, stage_table
    night = pd.DataFrame({"run": ["1"] * 4 + ["2"] * 2, "onset": [1.25, 31.25, 61.25, 91.25, 1.25, 31.25],
                          "duration": 30.0,
                          "stage_both": ["wake", "N2", "disagreement", "N3", "REM", "artefact"],
                          "stage_sleepseeg": ["wake", "N2", "N2", "N3", "REM", "N1"],
                          "stage_yasa": [np.nan] * 6})
    both = stage_table(night)
    assert list(both.columns) == ["run", "onset", "duration", "stage"]
    assert both["stage"].tolist() == [0, 2, -1, 3, 4, -1] and both["run"].tolist() == ["01"] * 4 + ["02"] * 2
    first = stage_table(night, "sleepseeg", run=1)
    assert first["stage"].tolist() == [0, 2, 2, 3]
    # what the other functions read
    assert stage_of([40.0, 70.0], first).tolist() == [2, 2]
    assert stage_intervals(stage_table(night, run="01"), (2, 3)).tolist() == [[31.25, 61.25], [91.25, 121.25]]

    path = tmp_path / "sub-01_ses-01_sleepstages.tsv"             # as step05_A writes it: n/a, the run as 01
    night.assign(run=night["run"].str.zfill(2)).to_csv(path, sep="\t", index=False, na_rep="n/a")
    assert stage_table(str(path), "sleepseeg", run="02")["stage"].tolist() == [4, 1]

    with pytest.raises(ValueError, match="did not score this night with that method"):
        stage_table(night, "yasa")
    with pytest.raises(ValueError, match="no stage_both column"):
        stage_table(night.drop(columns="stage_both"))
    with pytest.raises(ValueError, match="no epoch of run '03'"):
        stage_table(night, run=3)
    with pytest.raises(ValueError, match="expected one of"):
        stage_table(night, "nobody")
    with pytest.raises(ValueError, match="before step05_A knew that method"):
        stage_table(night, "expert")

