"""The numbered sets of the sleep stages of step05_A (functions/sleep_scoring.py, seegma.io.epochs): which set
step05_B and step06 read, a scoring made before the sets made set 01, and the SleepSEEG an earlier set
keeps, taken by a later one instead of reading the sEEG again. The runs of step05_A itself, with these
sets, are in test_pipeline_smoke_night.py."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne_bids")

from mne_bids import BIDSPath  # noqa: E402

from functions.paths import Layout, sleep_scoring_paths, sleep_set_paths  # noqa: E402
from functions.sleep_scoring import (SLEEPSEEG_COLUMNS, _sleepseeg_rows, number_unnumbered_scoring,  # noqa: E402
                                     read_sleepseeg, sleepseeg_source, write_sleepseeg)
from seegma.io.epochs import find_sleep_stages, read_sets, scoring_sets_table  # noqa: E402


def _paths(tmp_path, scoring_set=None):
    layout = Layout(data_path=str(tmp_path / "data"), dest_dir=str(tmp_path / "out"), task="sleep", acq="",
                    datatype="ieeg", pipeline="ieeg_preproc", study="night", sleep_scoring_set=scoring_set)
    bids = BIDSPath(subject="01", session="01", task="sleep", run="01", datatype="ieeg", root=layout.bids_root)
    return sleep_scoring_paths(bids, layout)


def _set(paths, number, row=True):
    """Set `number` on disk: its table, and its row in the table of the sets when `row`."""
    on_set = sleep_set_paths(paths, number)
    os.makedirs(os.path.dirname(on_set["sleep_stages"]), exist_ok=True)
    pd.DataFrame({"run": ["01"], "onset": [0.0]}).to_csv(on_set["sleep_stages"], sep="\t", index=False)
    if row:
        registry = scoring_sets_table(paths["sleep_stem"])
        table = pd.read_csv(registry, sep="\t", dtype=str) if os.path.isfile(registry) else pd.DataFrame()
        pd.concat([table, pd.DataFrame([{"set": number, "date": "2026-11-23"}])]).to_csv(registry, sep="\t", index=False)
    return on_set


def test_step05_B_and_step06_read_the_last_complete_set_or_the_one_cfg_names(tmp_path):
    paths = _paths(tmp_path)
    assert paths["sleep_set"] is None and paths["sleep_stages"].endswith("_task-sleep_sleepstages.tsv")    # not scored
    for number in ("01", "02"):
        _set(paths, number)
    _set(paths, "03", row=False)                  # stopped before its row: never read
    found = _paths(tmp_path)
    assert found["sleep_set"] == "02" and found["sleep_stages"].endswith("_task-sleep-02_sleepstages.tsv")
    assert found["sleep_figures"].endswith(os.path.join("figures", "sub-01_ses-01_task-sleep-02"))
    assert _paths(tmp_path, 1)["sleep_set"] == "01" and _paths(tmp_path, "01")["sleep_stages"].endswith("-01_sleepstages.tsv")
    missing = _paths(tmp_path, 7)                 # a set not on disk: its path, which the step says is missing
    assert missing["sleep_set"] == "07" and not os.path.isfile(missing["sleep_stages"])
    with pytest.raises(FileNotFoundError, match="No set 07"):
        find_sleep_stages(paths["sleep_stem"], 7)


def test_a_scoring_made_before_the_sets_is_read_as_it_is_then_made_set_01(tmp_path):
    paths = _paths(tmp_path)
    stem, figures = paths["sleep_stem"], paths["sleep_figures_stem"]
    os.makedirs(os.path.dirname(stem))
    os.makedirs(os.path.dirname(figures))
    pd.DataFrame({"run": ["01"], "onset": [0.0]}).to_csv(f"{stem}_sleepstages.tsv", sep="\t", index=False)
    with open(f"{stem}_sleepstages.json", "w") as f:
        json.dump({"AutomaticScoring": True, "ArtefactThreshold": 3.0, "EpochStart": {"Rule": 0},
                   "YASA": {"Scope": {"Value": "night"}}, "SleepSEEG": {"ExcludedChannels": ["A3"]}}, f)
    for name in (f"{stem}_psd.tsv", f"{figures}_hypnogram.png"):
        open(name, "w").close()
    os.utime(f"{stem}_sleepstages.tsv", (1.7e9, 1.7e9))
    # read as it is until step05_A runs again
    assert _paths(tmp_path)["sleep_set"] is None and os.path.isfile(_paths(tmp_path)["sleep_stages"])
    number_unnumbered_scoring(None, paths)
    assert sorted(os.listdir(os.path.dirname(stem))) == sorted(
        os.path.basename(f"{stem}{rest}") for rest in ("-01_sleepstages.tsv", "-01_sleepstages.json", "-01_psd.tsv",
                                                       "_sleepstages_sets.tsv"))
    assert os.listdir(os.path.dirname(figures)) == [os.path.basename(f"{figures}-01_hypnogram.png")]
    row = read_sets(scoring_sets_table(stem)).iloc[0]
    assert row["set"] == "01" and row["commit"] == "unknown" and row["date"].startswith("2023-11-14")
    assert row["thresh_reject_eeg"] == "3.0" and row["yasa_scope"] == "night" and row["note"].startswith("scored before")
    assert row["channels_excluded"] == '["A3"]' and row["sleepseeg_from"] == ""
    assert _paths(tmp_path)["sleep_set"] == "01"
    number_unnumbered_scoring(None, paths)        # done once: the night has its sets
    assert len(pd.read_csv(scoring_sets_table(stem), sep="\t")) == 1


def _scored(n=4, channels=2, windows=6, spectra=False):
    """A table and what score_session used, as step05_A has them once SleepSEEG has scored."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"run": ["01"] * (n - 1) + ["02"], "onset": [0.0, 30.0, 60.0, 0.0][:n]})
    for column in SLEEPSEEG_COLUMNS:
        table[column] = rng.random(n)
    table["stage_SEEG"] = pd.array([0, 2, None, 4][:n], dtype="Int64")
    used = {"seeg_stds": rng.random((channels, n, windows)), "bipolar_channels": ["A1-A2", "B1-B2"][:channels],
            "bipolar_channels_all": None,
            "channels": {"names": ["A1-A2", "B1-B2"][:channels], "bad": [], "stages": rng.integers(0, 5, (channels, n))},
            "spectra": {"seeg": {"A1-A2": rng.random((n, 3))} if spectra else {}}}
    return table, used


KEY = {"input": '{"01": "1 bytes"}', "channels_excluded": '["A3"]', "line_freq": "50"}


def test_the_sleepseeg_a_set_keeps_is_read_back_as_it_was_written(tmp_path):
    table, used = _scored(spectra=True)
    path = str(tmp_path / "night-01_sleepseeg.npz")
    write_sleepseeg(path, table, used, KEY, "01")
    found = read_sleepseeg(path)
    assert found["set"] == "01" and found["key"] == KEY and found["bipolar_channels"] == ["A1-A2", "B1-B2"]
    np.testing.assert_array_equal(found["seeg_stds"], used["seeg_stds"])
    np.testing.assert_array_equal(found["own"], used["channels"]["stages"])
    assert np.isnan(found["table"]["stage_SEEG"][2]) and found["table"]["stage_SEEG"][3] == 4
    assert list(found["spectra"]) == ["A1-A2"] and found["spectra"]["A1-A2"].shape == (4, 3)
    # the epochs of a later scoring in another order: each finds its row; other epochs are refused
    later = table.iloc[[3, 0, 2, 1]].reset_index(drop=True)
    assert _sleepseeg_rows(later, found).tolist() == [3, 0, 2, 1]
    with pytest.raises(ValueError, match="are not those of this scoring"):
        _sleepseeg_rows(table.assign(onset=table["onset"] + 1.25), found)


def test_a_new_set_takes_the_sleepseeg_of_the_last_set_scored_with_the_same_settings(tmp_path):
    paths = _paths(tmp_path)
    stem = paths["sleep_stem"]
    table, used = _scored()
    for number, key in (("01", KEY), ("02", {**KEY, "line_freq": "60"}), ("03", KEY)):
        _set(paths, number)
        if number != "03":                      # set 03 took the SleepSEEG of set 01: it keeps none
            write_sleepseeg(f"{stem}-{number}_sleepseeg.npz", table, used, key, number)
    registry = scoring_sets_table(stem)
    pd.read_csv(registry, sep="\t", dtype=str).assign(sleepseeg_from=["01", "02", "01"]).to_csv(registry, sep="\t", index=False)
    assert sleepseeg_source(None, stem, None, KEY, False, "04")["set"] == "01"
    assert sleepseeg_source(None, stem, None, {**KEY, "line_freq": "60"}, False, "04")["set"] == "02"
    assert sleepseeg_source(None, stem, "03", KEY, False, "04")["set"] == "01"     # the SleepSEEG set 03 took
    assert sleepseeg_source(None, stem, "new", KEY, False, "04") is None
    # other settings: scored again (None), refused (a number)
    assert sleepseeg_source(None, stem, None, {**KEY, "channels_excluded": "[]"}, False, "04") is None
    with pytest.raises(ValueError, match=r"line_freq 50 -> 60"):
        sleepseeg_source(None, stem, 1, {**KEY, "line_freq": "60"}, False, "04")
    with pytest.raises(ValueError, match="no complete set 09"):
        sleepseeg_source(None, stem, 9, KEY, False, "04")
    # the spectra of the sEEG (cfg.psd_chans) that set 01 did not keep
    assert sleepseeg_source(None, stem, None, KEY, True, "04") is None
    with pytest.raises(ValueError, match="cfg.psd_chans"):
        sleepseeg_source(None, stem, "01", KEY, True, "04")
