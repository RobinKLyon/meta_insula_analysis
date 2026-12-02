"""preprocessing/concatenate_behavior.py: the logs of the blocks of a session, one .tsv and one .mat
each, concatenated into the behavioural files step02 reads - one per group of logs (a recording
session holding the blocks of several tasks) - and no block left out in silence. The functions are
in functions/behavior.py (the concatenation itself: seegma.io.behav.load_session).
"""
import os

import numpy as np
import pandas as pd
import pytest

from support import PIPELINE_PACKAGES, require, run_step

require(*PIPELINE_PACKAGES)
from scipy.io import savemat  # noqa: E402

from pipeline_data import SUBJECT, make_study  # noqa: E402

from functions.behavior import block_groups, concatenate_group  # noqa: E402

SCRIPT = "concatenate_behavior.py"


def _block(folder, run, onsets, mat=True, tag="task", sub="sub-03", ses="ses-nap"):
    """One block: a .tsv with a timing line after each trial, and its .mat (P.T(k).actual_start)."""
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, f"{sub}_{ses}_run-{run:02d}_{tag}")
    rows = []
    for k, _onset in enumerate(onsets):
        rows.append({"sub": sub, "trial_in_block": k, "resp": k % 2})
        rows.append({"sub": "12:00:00", "trial_in_block": np.nan, "resp": np.nan})
    pd.DataFrame(rows).to_csv(base + ".tsv", sep="\t", index=False)
    if mat:
        T = np.array([(t,) for t in onsets], dtype=[("actual_start", "f8")])
        savemat(base + ".mat", {"P": {"T": T}})


def test_the_blocks_of_a_group_are_concatenated_in_run_order(tmp_path):
    _block(tmp_path, 2, [300.0, 310.0])
    _block(tmp_path, 1, [100.0, 110.0, 120.0])
    table = concatenate_group(str(tmp_path), "sub-03", "ses-nap")
    assert table["actual_start"].tolist() == [100.0, 110.0, 120.0, 300.0, 310.0]
    assert table["run"].tolist() == [1, 1, 1, 2, 2] and table["trial"].tolist() == [0, 1, 2, 3, 4]
    assert table["k_in_block"].tolist() == [0, 1, 2, 0, 1]
    assert table["sub"].unique().tolist() == ["sub-03"]       # the timing lines are gone


def test_the_groups_follow_the_session_of_the_log_names(tmp_path):
    # a patient with the psychometric and the nap in one recording session; a sound test in .mat only
    _block(tmp_path, 1, [50.0], ses="ses-psychometric")
    _block(tmp_path, 3, [100.0])
    savemat(str(tmp_path / "sub-03_ses-soundtest_down_run-01_x.mat"), {"P": {}})
    assert block_groups(str(tmp_path)) == {"nap": ("sub-03", "ses-nap"),
                                           "psychometric": ("sub-03", "ses-psychometric")}


def test_a_file_extending_a_block_is_not_reported(tmp_path):
    # sub-garj_ses-nap_run-07_..._soundvect.mat beside each block: a file of that block
    _block(tmp_path, 1, [100.0])
    savemat(str(tmp_path / "sub-03_ses-nap_run-01_task_soundvect.mat"), {"v": np.zeros(3)})
    savemat(str(tmp_path / "sub-03_ses-nap_run-02_task.mat"), {"P": {}})     # a block's .tsv lost
    table = concatenate_group(str(tmp_path), "sub-03", "ses-nap")
    assert table.attrs["companions_without_block"] == ["sub-03_ses-nap_run-02_task.mat"]


def test_a_block_without_its_mat_stops_the_group(tmp_path):
    # the bug of the earlier concatenation: such a block was skipped, and the session misaligned
    _block(tmp_path, 1, [100.0])
    _block(tmp_path, 2, [300.0], mat=False)
    with pytest.raises(FileNotFoundError, match="has no .mat beside it"):
        concatenate_group(str(tmp_path), "sub-03", "ses-nap")


def test_a_restarted_block_stops_the_group(tmp_path):
    _block(tmp_path, 1, [100.0], tag="taskA")
    _block(tmp_path, 1, [150.0], tag="taskB")
    with pytest.raises(ValueError, match="several files for one run"):
        concatenate_group(str(tmp_path), "sub-03", "ses-nap")


def _study_with_blocks(tmp_path, behav_file):
    """The synthetic study, its session's behaviour given as the logs of three blocks of two groups
    in its behav folder, and `behav_file` in the preproc table."""
    cfg_dir = make_study(str(tmp_path), task=True)
    session = tmp_path / "data" / SUBJECT / "ses-01"
    _block(session / "behav", 1, [50.0], ses="ses-psychometric")
    _block(session / "behav", 2, [100.0, 110.0])
    _block(session / "behav", 3, [200.0])
    table_path = tmp_path / "data" / "preproc_table.csv"
    table = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    table["behav_file"] = behav_file
    table.to_csv(table_path, index=False)
    return cfg_dir, session


@pytest.mark.slow
def test_the_script_writes_one_file_per_group(tmp_path):
    cfg_dir, session = _study_with_blocks(tmp_path, "")
    proc = run_step(SCRIPT, cfg_dir, str(tmp_path))
    nap = pd.read_csv(session / "sub-01_ses-01_nap_concatenated_beh.tsv", sep="\t")
    psychometric = pd.read_csv(session / "sub-01_ses-01_psychometric_concatenated_beh.tsv", sep="\t")
    assert nap["actual_start"].tolist() == [100.0, 110.0, 200.0]
    assert psychometric["actual_start"].tolist() == [50.0]
    # no row names them: pointed out, with the name to write
    out = proc.stdout + proc.stderr
    assert "names sub-01_ses-01_nap_concatenated_beh.tsv" in out
    assert "names sub-01_ses-01_psychometric_concatenated_beh.tsv" in out
    # run again: the files are kept as they are
    proc = run_step(SCRIPT, cfg_dir, str(tmp_path))
    assert "already exists: skipping" in proc.stdout + proc.stderr


def test_no_reminder_for_the_file_a_row_names(tmp_path):
    cfg_dir, _session = _study_with_blocks(tmp_path, "sub-01_ses-01_nap_concatenated_beh.tsv")
    proc = run_step(SCRIPT, cfg_dir, str(tmp_path))
    out = proc.stdout + proc.stderr
    assert "names sub-01_ses-01_nap_concatenated_beh.tsv" not in out
    assert "names sub-01_ses-01_psychometric_concatenated_beh.tsv" in out


def test_a_number_the_tsv_rounds_is_taken_from_the_mat(tmp_path):
    # the .tsv logs keep 6 decimals: an intensity of 0.000123456 is 0.000123 there (3 digits)
    exact = [0.000123456, 0.000234567]
    base = tmp_path / "sub-03_ses-nap_run-01_task"
    pd.DataFrame({"sub": ["sub-03"] * 2, "intens_sound": [round(v, 6) for v in exact],
                  "level": [0.000111, 0.000222], "resp": [1, 0]}).to_csv(
        str(base) + ".tsv", sep="\t", index=False)
    T = np.array([(100.0 + k, v, 0.5, 1 - k) for k, v in enumerate(exact)],
                 dtype=[("actual_start", "f8"), ("intens_sound", "f8"), ("level", "f8"), ("resp", "f8")])
    savemat(str(base) + ".mat", {"P": {"T": T}})
    table = concatenate_group(str(tmp_path), "sub-03", "ses-nap")
    assert table["intens_sound"].tolist() == exact
    assert table.attrs["exact_from_mat"] == ["intens_sound"]
    # 'level' means something else in the .mat (0.5): the .tsv is kept, and said so
    assert table["level"].tolist() == [0.000111, 0.000222]
    assert table.attrs["mat_disagrees"] == ["level"]
    # and it is left with 3 significant digits: reported; 'resp' (integers) is not
    assert table.attrs["coarse"] == ["level"]
