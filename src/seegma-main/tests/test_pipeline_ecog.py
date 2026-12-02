"""An ECoG grid beside the sEEG leads, through the pipeline: typed ecog (cfg.ecog_electrodes), judged by
step03 against the median of the grid and not of the leads, written to BIDS as ECOG, and referenced by
step05_B to its common average - minus the contacts cfg.car_exclude leaves out of the mean - while the leads
stay bipolar. The synthetic night of tests/pipeline_data.py with grid=True: a grid at eight times the
amplitude of the leads, one of its contacts dead, one left out of the mean.
"""
import glob

import numpy as np
import pandas as pd
import pytest

from support import PIPELINE_PACKAGES, one, require, run_step

require(*PIPELINE_PACKAGES)

from pipeline_data import DEAD, GRID_LEFT_OUT, NOISY, make_study  # noqa: E402

pytestmark = pytest.mark.slow     # the steps of the pipeline on a study: a minute or more

STEPS = ["step01_clean_and_export_edf.py", "step03_check_channels_quality.py",
         "step04_create_bids_dataset.py", "step05_A_score_sleep_stages.py",
         "step05_B_referencing_filtering.py", "step06_check_epochs_quality.py"]


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    root = tmp_path_factory.mktemp("night_grid")
    cfg_dir = make_study(str(root), grid=True)
    for script in STEPS:
        run_step(script, cfg_dir, str(root))
    return root


def test_step03_judges_the_grid_against_its_own_median(night):
    table = pd.read_csv(one(night, "*_bad_channels.tsv"), sep="\t", index_col="channel", keep_default_na=False)
    assert set(table.loc[table.index.str.startswith("G"), "type"]) == {"ecog"}
    assert set(table.loc[table.index.str.startswith(("A", "B")), "type"]) == {"seeg"}
    contacts = table[table["type"].isin(["seeg", "ecog"])]
    bad = set(contacts.index[contacts["bad"].astype(str) == "True"])
    # the leads' broken contacts and the grid's, and nothing else: with one median over the 22 contacts, the
    # grid (eight times louder) would be flagged as loud, or the leads as dead
    assert bad == {NOISY, DEAD, "G05"}, bad     # GRID_DEAD, as step01 names it


def test_step04_writes_the_grid_as_ecog(night):
    channels = [f for f in glob.glob(str(night / "out" / "**" / "*_channels.tsv"), recursive=True)
                if "derivatives" not in f]
    table = pd.read_csv(channels[0], sep="\t", index_col="name", keep_default_na=False)
    assert set(table.loc[table.index.str.startswith("G"), "type"]) == {"ECOG"}
    assert set(table.loc[table.index.str.startswith(("A", "B")), "type"]) == {"SEEG"}


def test_step05_B_references_the_grid_to_its_common_average_and_the_leads_stay_bipolar(night):
    import mne

    raw = mne.io.read_raw_fif(one(night, "*_bipolar-01_raw.fif"), preload=True, verbose="error")
    grid = [ch for ch in raw.ch_names if ch.startswith("G")]
    assert grid == ["G01", "G02", "G03", "G04", "G06"]                # G05 is bad; G03 is still a channel
    assert all("-" in ch for ch in raw.ch_names if not ch.startswith("G"))
    assert set(raw.get_channel_types(picks=grid)) == {"ecog"}
    # the mean of the contacts that are not left out is nil: each is its contact minus that mean
    in_mean = raw.get_data(picks=[ch for ch in grid if ch != GRID_LEFT_OUT])
    assert np.abs(in_mean.mean(axis=0)).max() < 1e-3 * np.abs(in_mean).max()
    # ... and the contact left out is not part of it
    assert np.abs(raw.get_data(picks=[GRID_LEFT_OUT]).mean()) < np.abs(in_mean).max()
    assert "but ['G03']" in raw.info["description"]


def test_the_tracking_table_says_which_contacts_were_left_out_of_the_mean(night):
    table = pd.read_csv(one(night, "preproc_tracking.tsv"), sep="\t", dtype=str, keep_default_na=False)
    row = table.iloc[-1]
    assert row["s05_montage"] == "seeg bipolar;ecog car" or row["s05_montage"] == "ecog car;seeg bipolar"
    assert row["s05_car_left_out"] == GRID_LEFT_OUT          # 'not-a-contact' of cfg.car_exclude: ignored
    assert "'ecog': 'car'" in row["s05_reference"] and "not-a-contact" in row["s05_car_exclude"]
    assert row["s01_ecog_electrodes"] == "['G']"


def test_step06_detects_the_discharges_on_the_channels_of_the_montage_grid_included(night):
    """The detector sees the good contacts minus their average and reports on the channels of step05_B: a
    pair of contacts for a lead, the contact itself for a channel of the grid."""
    import mne

    raw = mne.io.read_raw_fif(one(night, "*_bipolar-01_raw.fif"), verbose="error")
    rates = pd.read_csv(one(night, "*_ied-*_rates.tsv"), sep="\t")
    assert sorted(rates["channel"]) == sorted(raw.ch_names)
    assert "G03" in set(rates["channel"])


TASK_STEPS = ["step01_clean_and_export_edf.py", "step02_get_and_analyze_triggers.py",
              "step03_check_channels_quality.py", "step04_create_bids_dataset.py",
              "step05_B_referencing_filtering.py", "step06_check_epochs_quality.py"]


def test_a_task_with_a_grid_is_epoched_on_the_montage_and_judged_by_step06(tmp_path):
    import mne

    cfg_dir = make_study(str(tmp_path), task=True, grid=True)
    for script in TASK_STEPS:
        run_step(script, cfg_dir, str(tmp_path))
    epochs = mne.read_epochs(one(tmp_path, "*_raw-epo.fif"), verbose="error")
    assert [ch for ch in epochs.ch_names if ch.startswith("G")] == ["G01", "G02", "G03", "G04", "G06"]
    assert set(epochs.get_channel_types(picks=["G01"])) == {"ecog"}
    table = pd.read_csv(one(tmp_path, "preproc_tracking.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert table.iloc[-1]["s05_car_left_out"] == GRID_LEFT_OUT
    rates = pd.read_csv(one(tmp_path, "*_ied-*_rates.tsv"), sep="\t")
    assert sorted(rates["channel"]) == sorted(epochs.ch_names)
