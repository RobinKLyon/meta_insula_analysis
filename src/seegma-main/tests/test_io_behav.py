"""seegma.io.behav: a session's behavioural blocks concatenated, nothing skipped on the way."""
import os

import numpy as np
import pandas as pd
import pytest

from seegma.io.behav import load_mat_block, load_session


def _mat_block(folder, name, onsets):
    from scipy.io import savemat

    trials = np.array([(t, k) for k, t in enumerate(onsets)],
                      dtype=[("actual_start", "f8"), ("trial", "i4")])
    savemat(os.path.join(folder, name), {"P": {"T": trials, "paradigm": "nap"}})


def _read(path):
    return load_mat_block(path, {"onset": "actual_start", "trial_in_block": "trial"})


def test_blocks_are_concatenated_in_run_order(tmp_path):
    _mat_block(tmp_path, "s_ses-nap_run-10.mat", [100.0, 101.0])
    _mat_block(tmp_path, "s_ses-nap_run-2.mat", [10.0, 11.0, 12.0])
    df = load_session(str(tmp_path / "*_ses-nap_run-*.mat"), read_block=_read)
    assert df["run"].tolist() == [2, 2, 2, 10, 10]               # 2 before 10, not as text
    assert df["trial"].tolist() == list(range(5))
    assert df.attrs["duplicate_runs"] == {} and df.attrs["companions_without_block"] == []


def test_a_restarted_block_is_not_guessed(tmp_path):
    _mat_block(tmp_path, "s_ses-psy_run-01_1530.mat", [10.0])
    _mat_block(tmp_path, "s_ses-psy_run-01_1542.mat", [20.0])
    with pytest.raises(ValueError, match="several files for one run"):
        load_session(str(tmp_path / "*_ses-psy_run-*.mat"), read_block=_read)
    df = load_session(str(tmp_path / "*_ses-psy_run-*.mat"), read_block=_read, strict=False)
    assert list(df.attrs["duplicate_runs"]) == [1]


def test_a_block_without_its_mat_is_reported_and_onsets_out_of_order_raise(tmp_path):
    _mat_block(tmp_path, "s_ses-nap_run-01.mat", [10.0, 11.0])
    pd.DataFrame({"onset": [1.0]}).to_csv(tmp_path / "s_ses-nap_run-02.tsv", sep="\t", index=False)
    pd.DataFrame({"onset": [1.0]}).to_csv(tmp_path / "s_ses-psy_run-01.tsv", sep="\t", index=False)
    df = load_session(str(tmp_path / "*_ses-nap_run-*.mat"), read_block=_read)
    assert df.attrs["companions_without_block"] == ["s_ses-nap_run-02.tsv"]

    _mat_block(tmp_path, "s_ses-nap_run-03.mat", [5.0])        # earlier than run 1
    with pytest.raises(ValueError, match="do not increase.*rows \\[2\\]"):
        load_session(str(tmp_path / "*_ses-nap_run-*.mat"), read_block=_read)


def test_no_block_at_all_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_session(str(tmp_path / "*_run-*.mat"))
