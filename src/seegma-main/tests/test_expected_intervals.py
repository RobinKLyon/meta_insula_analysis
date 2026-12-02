"""step02's check of the interval the task sets between two of its triggers
(functions/triggers.check_expected_intervals, cfg.expected_intervals): at Brno the end of the sound
came 120 ms early on every trial, which the comparison with the behaviour - on the epoching trigger
only - could not see. Called with no cfg.py.
"""

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")

from functions._cfg_defaults import check_interval_settings  # noqa: E402
from functions.triggers import check_expected_intervals  # noqa: E402

SFREQ = 100.0
DESC = {4: "stim_start", 8: "stim_end"}


def _events(duration, n=20):
    onsets = 1000 + 500 * np.arange(n)
    rows = [(o, 0, 4) for o in onsets] + [(o + int(round(duration * SFREQ)), 0, 8) for o in onsets]
    return np.array(sorted(rows))


@pytest.mark.parametrize("duration, ok", [(2.0, True), (1.97, True), (1.88, False)])
def test_an_interval_off_by_more_than_err_is_reported(tmp_path, duration, ok, caplog):
    path = str(tmp_path / "run_trigger_intervals.tsv")
    table = check_expected_intervals(str(tmp_path / "run.log"), _events(duration), DESC,
                                     {("stim_start", "stim_end"): 2.0}, SFREQ, 0.05, path)
    row = table.iloc[0]
    assert row["n_pairs"] == 20 and row["median_s"] == pytest.approx(duration)
    assert bool(row["as_expected"]) is ok
    assert row["offset_ms"] == pytest.approx((duration - 2.0) * 1000)
    assert pd.read_csv(path, sep="\t").shape[0] == 1


def test_a_trigger_the_recording_lacks_is_said_not_checked(tmp_path):
    path = str(tmp_path / "run_trigger_intervals.tsv")
    table = check_expected_intervals(str(tmp_path / "run.log"), _events(2.0), DESC,
                                     {("stim_start", "response"): 0.5}, SFREQ, 0.05, path)
    assert table.iloc[0]["n_pairs"] == 0


def test_nothing_is_checked_by_default(tmp_path):
    path = tmp_path / "run_trigger_intervals.tsv"
    assert check_expected_intervals(str(tmp_path / "run.log"), _events(2.0), DESC, {}, SFREQ, 0.05,
                                    str(path)).empty
    assert not path.exists()


@pytest.mark.parametrize("setting", [
    [("stim_start", "stim_end")], {"stim_start": 2.0}, {("stim_start",): 2.0},
    {("stim_start", "stim_end"): 0}, {("stim_start", "stim_end"): "2"},
])
def test_a_malformed_setting_is_refused(setting):
    with pytest.raises(ValueError, match="expected_intervals"):
        check_interval_settings(setting)
