"""The tracking table (functions/tracking.py): one row per version of the preprocessing of a run.

A step fills its columns in the last row of the run, only dates them again when nothing changed,
and starts a new row when something did - the steps before it copied, those after it left empty.
"""
import os

import pandas as pd

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)

from functions.tracking import decision_row, prefix, text, track_run, update_table  # noqa: E402

# the subject by its number: no CHU_ID, nor the name of the recording (redaction.py)
KEY = {"study": "s", "task": "t", "subject": "sub-01", "session": "01", "run": "01"}
COMMON = {}


def step(table, name, date, **values):
    p = prefix(name) + "_"
    return update_table(table, KEY, COMMON, name, {p + k: v for k, v in values.items()}, date, "code")


def test_the_steps_of_one_preprocessing_fill_one_row():
    table, what = step(pd.DataFrame(), "step01", "d1", down_freq="None")
    assert what == "new"
    table, what = step(table, "step03", "d2", bad_channels="a01")
    assert what == "filled" and len(table) == 1
    assert table.loc[0, "s01_date"] == "d1" and table.loc[0, "s03_bad_channels"] == "a01"


def test_a_step_run_again_the_same_way_is_only_dated_again():
    table, _ = step(pd.DataFrame(), "step03", "d1", bad_channels="a01")
    table, what = step(table, "step03", "d2", bad_channels="a01")
    assert what == "same" and len(table) == 1 and table.loc[0, "s03_date"] == "d2"


def test_a_step_run_another_way_starts_a_new_row():
    table, _ = step(pd.DataFrame(), "step01", "d1", down_freq="None")
    table, _ = step(table, "step03", "d2", bad_channels="a01")
    table, _ = step(table, "step05_B", "d3", freqs="[[(1, 6)]]")
    table, what = step(table, "step03", "d4", bad_channels="a01;b02")
    assert what == "version" and len(table) == 2
    old, new = table.iloc[0], table.iloc[1]
    assert old["s03_bad_channels"] == "a01" and old["s05_freqs"] == "[[(1, 6)]]"   # kept as it was
    assert new["s01_date"] == "d1"                                     # before step03: still valid
    assert new["s03_bad_channels"] == "a01;b02" and new["s03_date"] == "d4"
    assert new["s05_freqs"] == "" and new["s05_date"] == ""            # after: to run again
    # step05_B then run again fills the new row
    table, what = step(table, "step05_B", "d5", freqs="[[(1, 6)]]")
    assert what == "filled" and len(table) == 2 and table.iloc[1]["s05_date"] == "d5"


def test_step05_B_keeps_the_columns_of_step05_and_step05_A_comes_before_it():
    # a row written by step05 before it was split: s05_ columns, which step05_B fills again
    old = pd.DataFrame([{**KEY, **COMMON, "s05_date": "d0", "s05_code": "c", "s05_freqs": "[[(1, 6)]]"}])
    table, what = step(old, "step05_B", "d1", freqs="[[(1, 6)]]")
    assert what == "same" and len(table) == 1 and table.loc[0, "s05_date"] == "d1"
    # a new scoring of the night (step05_A) is a new version: step05_B's columns to fill again
    table, what = step(table, "step05_A", "d2", method="both")
    assert what == "filled" and prefix("step05_A") == "s05a"
    table, what = step(table, "step05_A", "d3", method="sleepseeg")
    assert what == "version" and table.iloc[1]["s05_date"] == "" and table.iloc[1]["s05a_method"] == "sleepseeg"


def test_each_run_has_its_rows():
    table, _ = step(pd.DataFrame(), "step03", "d1", bad_channels="a01")
    other = dict(KEY, run="02")
    table, what = update_table(table, other, COMMON, "step03", {"s03_bad_channels": "a01"}, "d2", "c")
    assert what == "new" and len(table) == 2


def test_the_values_as_written():
    assert text(["a01", "b02"]) == "a01;b02" and text([]) == "none"
    assert text((-1, 2)) == "(-1, 2)" and text([[(1, 6)]]) == "[[(1, 6)]]"
    assert text("db") == "db" and text(None) == "None"


def test_the_table_on_disk_and_a_locked_table(tmp_path, monkeypatch):
    path = str(tmp_path / "deriv" / "preproc_tracking.tsv")
    log = str(tmp_path / "run.log")
    track_run(log, path, "step03", KEY, COMMON, {"s03_bad_channels": ["a01"]})
    track_run(log, path, "step01", KEY, COMMON, {"s01_down_freq": None})
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert len(table) == 1
    assert list(table.columns[:5]) == ["study", "task", "subject", "session", "run"]
    assert list(table.columns).index("s01_date") < list(table.columns).index("s03_date")
    # open in Excel: the table cannot be replaced - the step goes on, the log says so
    def locked(*_):
        raise PermissionError("in use")
    monkeypatch.setattr(os, "replace", locked)
    track_run(log, path, "step03", KEY, COMMON, {"s03_bad_channels": ["b02"]})
    assert len(pd.read_csv(path, sep="\t")) == 1
    assert "not updated" in open(log).read()


LINE = "scoring=sleepseeg, bad_epochs_artefact_share=0.25, ied=aied (P(IED) > {p}, montage car)"


def decided(path, log, number, rejected, threshold, config, code="code-then"):
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False) if os.path.isfile(path) else pd.DataFrame()
    table, _ = update_table(table, KEY, COMMON, "step06",
                            {"s06_decision": number, "s06_n_rejected": rejected, "s06_bad_epochs_artefact_share": "0.25",
                             "s06_ied_aied_threshold": threshold, "s06_ied_montage": "'car'"}, "d-then", code, config)
    table.to_csv(path, sep="\t", index=False)


def restore(path, log, number, rejected, threshold):
    track_run(log, path, "step06", KEY, COMMON, {"s06_decision": number, "s06_n_rejected": rejected},
              restored=LINE.format(p=threshold))
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def test_a_decision_restored_copies_its_row_its_date_that_of_the_restoration(tmp_path):
    path, log = str(tmp_path / "t.tsv"), str(tmp_path / "log.txt")
    decided(path, log, "01", "3", "0.9", "cfg_a.py", "code-a")
    decided(path, log, "02", "5", "0.7", "cfg_b.py", "code-b")
    table = restore(path, log, "01", "3", 0.9)
    assert len(table) == 3
    last = table.iloc[-1]
    assert (last["s06_decision"], last["s06_ied_aied_threshold"]) == ("01", "0.9")
    assert (last["s06_code"], last["s06_cfg"]) == ("code-a", "cfg_a.py")    # what it ran with, not today's
    assert last["s06_date"] != "d-then"


def test_a_number_of_several_settings_is_told_by_the_line_of_the_decision(tmp_path):
    path, log = str(tmp_path / "t.tsv"), str(tmp_path / "log.txt")
    decided(path, log, "01", "3", "0.7", "cfg_a.py")
    decided(path, log, "01", "3", "0.9", "cfg_b.py")
    decided(path, log, "02", "5", "0.5", "cfg_c.py")
    last = restore(path, log, "01", "3", 0.7).iloc[-1]
    assert (last["s06_ied_aied_threshold"], last["s06_cfg"]) == ("0.7", "cfg_a.py")


def test_a_decision_without_a_row_of_its_own_leaves_the_settings_empty(tmp_path):
    path, log = str(tmp_path / "t.tsv"), str(tmp_path / "log.txt")
    decided(path, log, "02", "5", "0.7", "cfg_b.py")
    last = restore(path, log, "01", "3", 0.9).iloc[-1]
    assert (last["s06_decision"], last["s06_n_rejected"]) == ("01", "3")
    assert last["s06_ied_aied_threshold"] == "" and last["s06_code"] == "" and last["s06_cfg"] == ""
    assert "no row can be told" in open(log).read()


def test_rows_that_differ_under_a_number_are_not_chosen_between():
    table = pd.DataFrame([{**KEY, "s06_decision": "01", "s06_n_rejected": "3", "s06_code": "c", "s06_n_proposed": n}
                          for n in ("3", "4")])
    assert decision_row(table, KEY, {"s06_decision": "01", "s06_n_rejected": "3"}, "") is None


def test_the_log_files_write_the_subjects_by_their_number(tmp_path):
    # the console shows the CHU_ID, the log file - an output - the number (redaction.py)
    import redaction
    from logger_config import setup_logger
    redaction.add({"GRE_2026_QZAg": "sub-08", "GRE_2026_QZAg night 09-04-2025": "sub-08_ses-01_run-01"})
    log = tmp_path / "run.log"
    setup_logger("test - redaction", str(log)).info("Reading D:/data/GRE_2026_QZAg/ses-01/GRE_2026_QZAg night "
                                                    "09-04-2025.TRC of gre_2026_qzag, not GRE_2026_LOGsX")
    text = log.read_text()
    assert "Reading D:/data/sub-08/ses-01/sub-08_ses-01_run-01.TRC of sub-08, not GRE_2026_LOGsX" in text