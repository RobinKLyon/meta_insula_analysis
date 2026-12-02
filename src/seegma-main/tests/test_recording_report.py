"""functions/recording_report.py: the page of a recording and the index of the study, read from the
tracking table, the files and the logs - and never the reason a step fails. The pages of a whole
study processed by the steps: test_pipeline_smoke.py."""
import pandas as pd

from functions import recording_report as rr
from functions.paths import Layout
from functions.tracking import TABLE_NAME


def _layout(tmp_path):
    return Layout(data_path=str(tmp_path / "data"), dest_dir=str(tmp_path / "out"), task="faces",
                  acq="seeg", datatype="ieeg", pipeline="ieeg_preproc", study="demo", trig_epochs=[["stim"]])


def _table(layout, rows):
    deriv = layout.bids_root / "derivatives" / layout.pipeline
    deriv.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(deriv / TABLE_NAME, sep="\t", index=False)
    return deriv


def test_the_warnings_are_those_of_the_last_time_the_step_ran(tmp_path):
    log = tmp_path / "run.log"
    header = "2026-11-19 10:00:00 - main - step03 - INFO - " + "_" * 90
    log.write_text("\n".join([
        header, "step: step03",
        "2026-11-19 10:00:01 - main - step03 - WARNING - an old warning",
        header, "step: step03",
        "2026-11-19 11:00:01 - seegma.x - INFO - nothing to see",
        "2026-11-19 11:00:02 - main - step03 - WARNING - a warning on",
        "two lines",
        "2026-11-19 11:00:03 - main - step03 - ERROR - run FAILED: ValueError: no",
        "Traceback (most recent call last):",
        '  File "x.py", line 1, in <module>',
        "ValueError: no",
        "2026-11-19 11:00:04 - main - step03 - WARNING - a warning on",
        "two lines"]))
    assert rr.log_warnings(str(log)) == [("WARNING", "a warning on\ntwo lines"),
                                         ("ERROR", "run FAILED: ValueError: no (traceback in the log)")]
    assert rr.log_warnings(str(tmp_path / "none.log")) == []


def test_a_recording_part_way_through_gets_the_sections_of_its_steps(tmp_path):
    layout = _layout(tmp_path)
    _table(layout, [
        {"study": "demo", "task": "faces", "subject": "sub-01", "session": "01", "run": "01",
         "s01_date": "2026-11-19 10:00:00", "s01_code": "seegma 0.3.0 @ abc", "s01_cfg": "cfg_1.py",
         "s01_extreme_samples": "0"},
        # an earlier version of the same run, then the current one: the last row stands
        {"study": "demo", "task": "faces", "subject": "sub-02", "session": "01", "run": "01",
         "s01_date": "2026-11-18 10:00:00", "s03_date": "2026-11-18 11:00:00", "s03_n_bad": "9"},
        {"study": "demo", "task": "faces", "subject": "sub-02", "session": "01", "run": "01",
         "s01_date": "2026-11-19 10:00:00", "s03_date": "2026-11-19 11:00:00", "s03_n_bad": "3"},
        {"study": "demo", "task": "other", "subject": "sub-03", "session": "01", "run": "01",
         "s01_date": "2026-11-19 10:00:00"}])
    written = rr.write_reports(layout)
    assert sorted(p.split("/")[-1] for p in written) == [
        "report_faces.html", "sub-01_ses-01_task-faces_report.html", "sub-02_ses-01_task-faces_report.html"]
    page = open(rr.report_path(layout, "sub-01", "01"), encoding="utf-8").read()
    assert ">Recording</h2>" in page and ">Channels</h2>" in page
    assert ">Rejection</h2>" not in page and ">Triggers and behaviour</h2>" not in page
    index = open(rr.index_path(layout), encoding="utf-8").read()
    assert "sub-03" not in index                                 # another task: not this index
    assert ">3</td>" in index and ">9</td>" not in index         # the current version of sub-02
    # only the sessions asked for: the page of sub-01 alone, and the index
    assert len(rr.write_reports(layout, {("sub-01", "01")})) == 2


def test_a_tracking_table_that_cannot_be_read_writes_nothing_and_raises_nothing(tmp_path):
    layout = _layout(tmp_path)
    deriv = layout.bids_root / "derivatives" / layout.pipeline
    (deriv / TABLE_NAME).mkdir(parents=True)                     # a folder where the table should be
    assert rr.write_reports(layout) == []
    assert rr.write_reports(_layout(tmp_path / "empty")) == []   # no table at all
