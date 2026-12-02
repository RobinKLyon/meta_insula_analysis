"""The paths of a run (functions/paths.py), called with a Layout and no cfg.py.

Rule 1 of the pipeline: only the step scripts read cfg.py, every function takes what it needs as
arguments - so these run on a table and a folder made here, with no configuration loaded.
"""
import os

import pandas as pd
import pytest

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)


from datetime import datetime, timezone  # noqa: E402

from functions import paths  # noqa: E402
from functions.paths import (Layout, get_bids_paths, get_session_runs, get_sub_session_paths,  # noqa: E402
                             load_patient_info, recording_key, session_runs_path)

# The recordings made here are empty files: their headers, read to put the runs of a session in the
# order of time (paths.recording_span), are given instead - {name: (start, duration_s)}; a name not
# in it has no date, and the runs then keep the order of the names
SPANS = {}


def _at(hour, minute=0):
    return datetime(2025, 9, 8, hour, minute, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def headers(monkeypatch):
    SPANS.clear()
    monkeypatch.setattr(paths, "recording_span",
                        lambda filepath: SPANS.get(os.path.basename(filepath), (None, 0.0)))


@pytest.fixture
def study(tmp_path):
    table = pd.DataFrame({"CHU_ID": ["sub-a", "sub-a", "sub-b"], "session": [1, 2, 1],
                          "patient_number": [1, 1, 2], "ieeg_file": ["", "rec.TRC", ""],
                          "anat_file": ["a_anat.csv", "a_anat.csv", "b_anat.csv"],
                          "behav_file": ["", "", ""]})
    table.to_csv(tmp_path / "preproc_table.csv", index=False)
    night = tmp_path / "data" / "sub-a" / "ses-01"
    night.mkdir(parents=True)
    for name in ("n1.TRC", "n2.TRC", "notes.txt"):
        (night / name).write_bytes(b"")
    copies = tmp_path / "out" / "sub-01" / "ses-01"              # step01's copies, in dest_dir
    copies.mkdir(parents=True)
    # n1.edf: step01's copy of n1.TRC, named after it as before 2026-11 (functions/anonymity.py)
    (copies / "n1.edf").write_bytes(b"")
    layout = Layout(data_path=str(tmp_path / "data"), dest_dir=str(tmp_path / "out"), task="sleep",
                    acq="seeg", datatype="ieeg", pipeline="ieeg_preproc", study="nights",
                    trig_epochs=[["stim", "resp"]])
    return tmp_path, layout


def test_the_selection_of_the_preproc_table(study):
    root, _ = study
    table = str(root / "preproc_table.csv")
    assert len(load_patient_info(table)) == 3
    assert load_patient_info(table, include={"sub-a": [2]}).session.tolist() == [2]
    assert load_patient_info(table, exclude={"sub-a": None}).CHU_ID.tolist() == ["sub-b"]
    # one session given as a number, not a list: the same selection, in check_config too
    import types
    from functions.check import selected
    assert load_patient_info(table, include={"sub-a": 2}).session.tolist() == [2]
    assert load_patient_info(table, exclude={"sub-a": 2}).session.tolist() == [1, 1]
    rows = load_patient_info(table)
    for include, exclude, sessions in (({"sub-a": 2}, {}, [2]), ({"sub-a": [2]}, {}, [2]), ({}, {"sub-a": 2}, [1, 1]),
                                       ({"sub-a": []}, {}, [1, 2]), ({}, {"sub-b": None}, [1, 2])):
        got = selected(types.SimpleNamespace(include=include, exclude=exclude), rows)
        assert got.session.tolist() == sessions, (include, exclude)


def test_the_runs_of_a_session(study):
    root, layout = study
    info = load_patient_info(str(root / "preproc_table.csv"))
    # the recordings of the folder, the EDF copy of step01 left out; the one the table names, run 01
    assert get_session_runs(info, "sub-a", 1, layout) == [("n1.TRC", "01"), ("n2.TRC", "02")]
    assert get_session_runs(info, "sub-a", 2, layout) == [("rec.TRC", "01")]


def test_the_paths_of_a_run_follow_the_layout(study):
    root, layout = study
    info = load_patient_info(str(root / "preproc_table.csv"))
    subject_id, paths, _ = get_sub_session_paths(info, "sub-a", 1, "01", "n1.TRC", layout)
    assert subject_id == "01"
    deriv = root / "out" / "nights_bids" / "derivatives" / "ieeg_preproc" / "sub-01" / "ses-01"
    assert paths["log1"] == str(deriv / "sub-01_ses-01_task-sleep_acq-seeg_run-01_step01.log")
    # what step01 writes goes to dest_dir, the data folder only read
    # named after the subject's number and the run, never the CHU_ID nor the recording
    assert paths["edf"] == str(root / "out" / "sub-01" / "ses-01" / "sub-01_ses-01_task-sleep_acq-seeg_run-01.edf")
    assert paths["anat"] == str(root / "data" / "sub-a" / "a_anat.csv")
    assert paths["names_table"] == str(root / "out" / "sub-01" / "sub-01_electrode_names.csv")
    assert paths["events_file"].endswith("_run-01_events_stim-resp.csv")


def test_an_anatomy_file_given_by_its_full_path_is_read_where_it_is(study):
    # an anatomy shared by several studies, in a folder of its own: its names table in this study's dest_dir
    root, layout = study
    anat = root / "imaging" / "patient-a" / "a_anat.csv"
    base = {"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "anat_file": str(anat), "behav_file": ""}
    info = _table(root, [dict(base, ieeg_file="r1.TRC")])
    paths = get_sub_session_paths(info, "sub-g", 1, "01", "r1.TRC", layout)[1]
    assert paths["anat"] == str(anat)
    assert paths["names_table"] == str(root / "out" / "sub-03" / "sub-03_electrode_names.csv")


def test_the_runs_of_a_night_follow_the_numbers_of_the_file_names(study):
    # plain sorting made n10 run 02, between n1 and n2; n10.edf, a copy an earlier step01 left beside
    # its recording, is not a recording of its own
    root, layout = study
    for name in ("n10.TRC", "n10.edf"):
        (root / "data" / "sub-a" / "ses-01" / name).write_bytes(b"")
    info = load_patient_info(str(root / "preproc_table.csv"))
    assert get_session_runs(info, "sub-a", 1, layout) == [("n1.TRC", "01"), ("n2.TRC", "02"),
                                                          ("n10.TRC", "03")]


def test_the_runs_of_a_neuralynx_folder_are_runs_of_the_session(study):
    # each stretch of the Pegasus folder a recording of its own, its EDF copy left out
    pytest.importorskip("neo")
    from neuralynx_data import write_pegasus_folder
    from seegma.io.neuralynx import register_ncs_reader
    root, layout = study
    night = root / "data" / "sub-b" / "ses-01"
    write_pegasus_folder(str(night / "2026-06-02_12-40-06"))
    (night / "2026-06-02_12-40-06_seg-01.edf").write_bytes(b"")
    register_ncs_reader(["*_tt*"], 1.0)
    try:
        info = load_patient_info(str(root / "preproc_table.csv"))
        assert get_session_runs(info, "sub-b", 1, layout) == [
            ("2026-06-02_12-40-06_seg-01", "01"), ("2026-06-02_12-40-06_seg-02", "02"),
            ("2026-06-02_12-40-06_seg-04", "03")]
        _, run_paths, _ = get_sub_session_paths(info, "sub-b", 1, "01", "2026-06-02_12-40-06_seg-01", layout)
        assert run_paths["edf"] == str(root / "out" / "sub-02" / "ses-01" / "sub-02_ses-01_task-sleep_acq-seeg_run-01.edf")
    finally:
        register_ncs_reader()


def test_a_config_without_a_task_does_not_write_over_the_events_of_a_task(tmp_path):
    from mne_bids import BIDSPath

    from functions.bids import check_events_kept

    path = BIDSPath(subject="01", session="01", task="nap", run=1, datatype="ieeg", root=tmp_path)
    events = path.copy().update(suffix="events", extension=".tsv")
    os.makedirs(os.path.dirname(events.fpath))
    log = str(tmp_path / "run.log")
    # the markers of a night (no trial_status): written again freely
    pd.DataFrame({"onset": [1.0], "duration": [0], "trial_type": ["marker"]}).to_csv(
        events.fpath, sep="\t", index=False)
    check_events_kept(log, path, has_task=False)
    # the events of a task configuration: refused, unless this one has a task too
    pd.DataFrame({"onset": [1.0], "duration": [0], "trial_type": ["stim"],
                  "trial_status": ["good"]}).to_csv(events.fpath, sep="\t", index=False)
    check_events_kept(log, path, has_task=True)
    with pytest.raises(ValueError, match="run step05_B only"):
        check_events_kept(log, path, has_task=False)


def test_a_channel_bad_in_one_run_is_left_out_of_the_whole_session(tmp_path):
    # with a task as without: the runs of a session are analysed together, with the same channels
    from mne_bids import BIDSPath

    from functions.channel_quality import get_latest_channels_removed
    from functions.epochs import session_bad_channels

    session_paths = []
    for run, bads in ((1, ["A01"]), (2, ["B02", "A01"])):
        ieeg = BIDSPath(subject="01", session="01", task="x", run=run, datatype="ieeg", root=tmp_path)
        tsv = ieeg.copy().update(suffix="channels", extension=".tsv").fpath
        os.makedirs(os.path.dirname(tsv), exist_ok=True)
        names = ["A01", "A02", "B01", "B02"]
        pd.DataFrame({"name": names, "status": ["bad" if n in bads else "good" for n in names]}).to_csv(
            tsv, sep="\t", index=False)
        session_paths.append({"ieeg": ieeg})
    recap = str(tmp_path / "sub-01_ses-01_task-x_bad_channels_session.txt")
    log = str(tmp_path / "run.log")
    assert session_bad_channels(log, session_paths, recap) == ["A01", "B02"]
    assert get_latest_channels_removed(log, recap) == ["A01", "B02"]
    # once written (by step03), the file is read and checked against the dataset: the same union
    # passes - a channel of the copy BIDS does not hold is not compared - another one stops
    with open(recap, "a") as file:
        file.write("date: x \t method: session \t channels removed: ['A01', 'B02', 'Z99'] \n")
    assert session_bad_channels(log, session_paths, recap) == ["A01", "B02"]
    with open(recap, "a") as file:
        file.write("date: x \t method: session \t channels removed: ['A01'] \n")
    with pytest.raises(RuntimeError, match="run step04"):
        session_bad_channels(log, session_paths, recap)


def test_step03_writes_the_bad_channels_and_the_psd_of_the_session(tmp_path):
    # once all the runs of a session are checked: their union, and the PSD of the channels left from
    # the spectra of the runs; nothing when a run was never checked, no figure without its spectra
    import matplotlib
    import numpy as np
    from mne_bids import BIDSPath

    matplotlib.use("Agg")
    from functions.channel_quality import check_session_quality, get_latest_channels_removed
    from seegma.preprocess.data_quality import ChannelSpectra

    session = tmp_path / "sub-01_ses-01_task-x"
    session_paths = []
    for run, bads in ((1, ["A01"]), (2, ["B02"])):
        base = tmp_path / f"sub-01_ses-01_task-x_run-{run:02d}"
        paths = {"ieeg": BIDSPath(subject="01", session="01", task="x", run=run, datatype="ieeg",
                                  root=tmp_path),
                 "bad_channels": f"{base}_bad_channels.txt", "PSD_spectra": f"{base}_PSD_allChannels.npz",
                 "bad_channels_session": f"{session}_bad_channels_session.txt",
                 "PSD_session_fig": f"{session}_PSD_session.png"}
        session_paths.append(paths)
    log = str(tmp_path / "run.log")
    assert check_session_quality(log, session_paths) is None
    assert not os.path.isfile(session_paths[0]["bad_channels_session"])

    names = ["A01", "A02", "B01", "B02"]
    for paths, bads in zip(session_paths, (["A01"], ["B02"])):
        with open(paths["bad_channels"], "w") as file:
            file.write(f"date: x \t method: auto \t channels removed: {bads} \n")
    assert check_session_quality(log, session_paths) == ["A01", "B02"]
    assert get_latest_channels_removed(log, session_paths[0]["bad_channels_session"]) == ["A01", "B02"]
    assert not os.path.isfile(session_paths[0]["PSD_session_fig"])   # no spectra: no figure

    for k, paths in enumerate(session_paths):
        spectra = ChannelSpectra(256, 256 * 30)
        spectra.add(names, np.random.default_rng(k).standard_normal((4, 256 * 30)))
        spectra.save(paths["PSD_spectra"], names, ["seeg"] * 4)
    check_session_quality(log, session_paths)
    assert os.path.isfile(session_paths[0]["PSD_session_fig"])


def _table(tmp_path, rows):
    pd.DataFrame(rows).to_csv(tmp_path / "preproc_table.csv", index=False)
    return load_patient_info(str(tmp_path / "preproc_table.csv"))


def test_a_session_on_several_rows_is_one_run_per_row(study):
    # a patient with the psychometric and the nap in one session, a recording and a behaviour each
    from functions.paths import _behav_file, sessions_of

    root, layout = study
    base = {"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "anat_file": "g_anat.csv"}
    info = _table(root, [dict(base, ieeg_file="r1.TRC", behav_file="psy.tsv"),
                         dict(base, ieeg_file="r2.TRC", behav_file="nap.tsv")])
    assert sessions_of(info, "sub-g") == [1]
    assert get_session_runs(info, "sub-g", 1, layout) == [("r1.TRC", "01"), ("r2.TRC", "02")]
    assert _behav_file(info, "sub-g", 1, "r2.TRC") == "nap.tsv"
    # a recording no row names (an ieeg_file cell that does not match the file on disk): said, not an IndexError
    with pytest.raises(ValueError, match="names the recording 'r3.TRC'"):
        _behav_file(info, "sub-g", 1, "r3.TRC")
    with pytest.raises(ValueError, match="no row"):
        _behav_file(info, "sub-h", 1, "r1.TRC")
    # the run column, when given, numbers them
    info = _table(root, [dict(base, ieeg_file="r1.TRC", behav_file="psy.tsv", run=3),
                         dict(base, ieeg_file="r2.TRC", behav_file="nap.tsv", run=4)])
    assert get_session_runs(info, "sub-g", 1, layout) == [("r1.TRC", "03"), ("r2.TRC", "04")]


def test_the_run_column_numbers_a_single_recording(study):
    root, layout = study
    info = _table(root, [{"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "ieeg_file": "r.TRC",
                          "anat_file": "g_anat.csv", "behav_file": "", "run": 5}])
    assert get_session_runs(info, "sub-g", 1, layout) == [("r.TRC", "05")]


@pytest.mark.parametrize("rows, message", [
    ([{"ieeg_file": "r1.TRC"}, {"ieeg_file": ""}], "some with no ieeg_file"),
    ([{"ieeg_file": "r1.TRC", "run": 1}, {"ieeg_file": "r2.TRC", "run": ""}], "some rows of this session only"),
    ([{"ieeg_file": "r1.TRC", "run": 1}, {"ieeg_file": "r2.TRC", "run": 1}], "given to several rows"),
])
def test_several_rows_that_cannot_be_runs_are_refused(study, rows, message):
    root, layout = study
    base = {"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "anat_file": "g_anat.csv",
            "behav_file": ""}
    info = _table(root, [dict(base, **row) for row in rows])
    with pytest.raises(ValueError, match=message):
        get_session_runs(info, "sub-g", 1, layout)


def test_the_run_column_of_the_template_is_read_as_run(study):
    # the template writes 'run (optional)'
    root, layout = study
    pd.DataFrame([{"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "run (optional)": 7,
                   "ieeg_file": "r.TRC", "anat_file": "g_anat.csv", "behav_file": ""}]).to_csv(
        root / "preproc_table.csv", index=False)
    info = load_patient_info(str(root / "preproc_table.csv"))
    assert get_session_runs(info, "sub-g", 1, layout) == [("r.TRC", "07")]


def test_a_single_recording_with_no_run_column_is_run_01(study):
    root, layout = study
    info = _table(root, [{"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "ieeg_file": "r.TRC",
                          "anat_file": "g_anat.csv", "behav_file": ""}])
    assert get_session_runs(info, "sub-g", 1, layout) == [("r.TRC", "01")]


def test_the_tasks_of_a_study_share_its_bids_dataset(study):
    import dataclasses

    root, layout = study
    psychom, main = (dataclasses.replace(layout, study="MetaMosquito", task=t) for t in ("psychom", "main"))
    assert psychom.bids_root == main.bids_root == root / "out" / "MetaMosquito_bids"
    names = [get_bids_paths("01", "01", "01", lay)["ieeg"].basename for lay in (psychom, main)]
    assert names == ["sub-01_ses-01_task-psychom_acq-seeg_run-01_ieeg.edf",
                     "sub-01_ses-01_task-main_acq-seeg_run-01_ieeg.edf"]


@pytest.mark.parametrize("with_run_column", [True, False])
def test_two_runs_cut_out_of_one_recording(study, with_run_column):
    # one patient: the procedure twice in one recording, a behavioural file each. Two rows
    # name the same recording; the run - its column, or the rank of the row - tells them apart, and
    # names the files of each, so that the second does not overwrite the first
    root, layout = study
    base = {"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "anat_file": "g_anat.csv",
            "ieeg_file": "both.TRC"}
    rows = [dict(base, behav_file="sweep1.tsv"), dict(base, behav_file="sweep2.tsv")]
    if with_run_column:
        rows = [dict(rows[0], run=1), dict(rows[1], run=2)]
    info = _table(root, rows)
    assert get_session_runs(info, "sub-g", 1, layout) == [("both.TRC", "01"), ("both.TRC", "02")]
    p1 = get_sub_session_paths(info, "sub-g", 1, "01", "both.TRC", layout)[1]
    p2 = get_sub_session_paths(info, "sub-g", 1, "02", "both.TRC", layout)[1]
    assert (os.path.basename(p1["behav"]), os.path.basename(p2["behav"])) == ("sweep1.tsv", "sweep2.tsv")
    assert os.path.basename(p1["edf"]) == "sub-03_ses-01_task-sleep_acq-seeg_run-01.edf"
    for key in ("edf", "nans", "extremes", "events_analysis", "crop", "bad_channels", "epochs"):
        assert p1[key] != p2[key], key


def test_the_files_of_a_run_are_named_after_the_run(study):
    root, layout = study
    base = {"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "anat_file": "g_anat.csv"}
    info = _table(root, [dict(base, ieeg_file="r1.TRC", behav_file="psy.tsv"),
                         dict(base, ieeg_file="r2.TRC", behav_file="nap.tsv")])
    paths = get_sub_session_paths(info, "sub-g", 1, "02", "r2.TRC", layout)[1]
    assert os.path.basename(paths["edf"]) == "sub-03_ses-01_task-sleep_acq-seeg_run-02.edf"
    assert os.path.basename(paths["nans"]) == "sub-03_ses-01_task-sleep_acq-seeg_run-02_nans.csv"


def test_the_runs_of_a_night_follow_the_order_of_time(study):
    # n2 recorded before n1: the runs follow the start of the recordings, not their names
    root, layout = study
    (root / "out" / "sub-01" / "ses-01" / "n1.edf").unlink()     # not copied yet
    SPANS.update({"n1.TRC": (_at(23), 3600.0), "n2.TRC": (_at(21), 3600.0)})
    info = load_patient_info(str(root / "preproc_table.csv"))
    assert get_session_runs(info, "sub-a", 1, layout) == [("n2.TRC", "01"), ("n1.TRC", "02")]
    written = pd.read_csv(session_runs_path(info, "sub-a", 1, layout), sep="	", dtype=str)
    # the recordings by their key: their names may hold the CHU_ID or the date
    assert written[["run", "recording", "numbered_by"]].values.tolist() == [
        ["01", recording_key("n2.TRC"), "start"], ["02", recording_key("n1.TRC"), "start"]]


def test_the_runs_numbered_are_read_back_and_a_recording_added_stops_the_session(study):
    root, layout = study
    SPANS.update({"n1.TRC": (_at(21), 3600.0), "n2.TRC": (_at(23), 3600.0)})
    info = load_patient_info(str(root / "preproc_table.csv"))
    runs = get_session_runs(info, "sub-a", 1, layout)
    SPANS.clear()                       # read back: the headers are not read again
    assert get_session_runs(info, "sub-a", 1, layout) == runs
    (root / "data" / "sub-a" / "ses-01" / "n0.TRC").write_bytes(b"")
    with pytest.raises(ValueError, match=r"added: \['n0.TRC'\]"):
        get_session_runs(info, "sub-a", 1, layout)


def test_a_night_copied_in_the_order_of_its_names_is_not_renumbered(study):
    # step01 copied n1 as run 01 before the runs followed the time: n2, earlier, would take its number
    root, layout = study
    SPANS.update({"n1.TRC": (_at(23), 3600.0), "n2.TRC": (_at(21), 3600.0)})
    info = load_patient_info(str(root / "preproc_table.csv"))   # the fixture's n1.edf: its copy
    with pytest.raises(ValueError, match="n1.TRC run-01 -> run-02"):
        get_session_runs(info, "sub-a", 1, layout)


def test_overlapping_recordings_are_refused(study):
    root, layout = study
    SPANS.update({"n1.TRC": (_at(21), 3600.0), "n2.TRC": (_at(21, 30), 3600.0)})
    info = load_patient_info(str(root / "preproc_table.csv"))
    with pytest.raises(ValueError, match="overlap"):
        get_session_runs(info, "sub-a", 1, layout)


@pytest.mark.parametrize("with_run_column", [True, False])
def test_runs_of_the_table_out_of_the_order_of_time_are_refused(study, with_run_column):
    root, layout = study
    SPANS.update({"r1.TRC": (_at(14), 600.0), "r2.TRC": (_at(10), 600.0)})
    base = {"CHU_ID": "sub-g", "session": 1, "patient_number": 3, "anat_file": "g_anat.csv",
            "behav_file": ""}
    rows = [dict(base, ieeg_file="r1.TRC"), dict(base, ieeg_file="r2.TRC")]
    if with_run_column:
        rows = [dict(rows[0], run=1), dict(rows[1], run=2)]
    info = _table(root, rows)
    with pytest.raises(ValueError, match="do not follow the order of time"):
        get_session_runs(info, "sub-g", 1, layout)
    # numbered in that order, they are kept as the table numbers them
    rows = [dict(rows[0], run=2), dict(rows[1], run=1)] if with_run_column else rows[::-1]
    info = _table(root, rows)
    assert get_session_runs(info, "sub-g", 1, layout) == [("r2.TRC", "01"), ("r1.TRC", "02")]


def test_the_outputs_named_after_the_chu_id_are_renamed_once(study):
    # before 2026-11: the folder of the subject in dest_dir named by its CHU_ID, the files of a run
    # after its recording, the names table after the anatomy file - renamed when the runs are listed
    import redaction
    from functions.tracking import TABLE_NAME

    root, layout = study
    old = root / "out" / "sub-a"
    (root / "out" / "sub-01").rename(old)                          # the fixture's copy, under the CHU_ID
    (old / "a_anat_electrode_names.csv").write_text("recording,anatomy,figure\nA,A,a_anat_electrode_names.png\n")
    deriv = root / "out" / "nights_bids" / "derivatives" / "ieeg_preproc"
    ieeg = deriv / "sub-01" / "ses-01" / "ieeg"
    ieeg.mkdir(parents=True)
    (deriv / "sub-01" / "a_anat_electrode_names.png").write_bytes(b"png")
    for name in ("n1_nans.csv", "n1_trigger_analysis.csv", "n2_extreme-values.csv"):
        (ieeg / name).write_text("Channel\n")
    log = deriv / "sub-01" / "ses-01" / "sub-01_ses-01_task-sleep_acq-seeg_run-01_step01.log"
    log.write_text("subject: sub-a (sub-01)   |   reading /data/sub-a/ses-01/n1.TRC\n")
    pd.DataFrame([{"study": "nights", "task": "sleep", "CHU_ID": "sub-a", "session": "01", "run": "01",
                   "subject": "sub-01", "data_file": "n1.TRC", "s01_edf": "n1.edf"}]).to_csv(
        deriv / TABLE_NAME, sep="\t", index=False)

    info = load_patient_info(str(root / "preproc_table.csv"))
    assert get_session_runs(info, "sub-a", 1, layout) == [("n1.TRC", "01"), ("n2.TRC", "02")]
    new = root / "out" / "sub-01"
    assert not old.exists()
    assert (new / "ses-01" / "sub-01_ses-01_task-sleep_acq-seeg_run-01.edf").is_file()
    assert "sub-01_electrode_names.png" in (new / "sub-01_electrode_names.csv").read_text()
    assert (deriv / "sub-01" / "sub-01_electrode_names.png").is_file()
    base = "sub-01_ses-01_task-sleep_acq-seeg_run-0"
    assert sorted(os.listdir(ieeg)) == sorted([base + "1_nans.csv", base + "1_trigger_analysis.csv",
                                               base + "2_extreme-values.csv",
                                               "sub-01_ses-01_task-sleep_acq-seeg_runs.tsv"])
    assert "sub-a" not in log.read_text() and "sub-01" in log.read_text()
    tracking = pd.read_csv(deriv / TABLE_NAME, sep="\t", dtype=str)
    assert "CHU_ID" not in tracking and "data_file" not in tracking
    assert tracking["s01_edf"].tolist() == [base + "1.edf"]
    assert (new / "ses-01" / ".anonymised").is_file()
    # what the log files write from now on: the CHU_ID as the number
    assert redaction.redact("E:/data/sub-a/ses-01") == "E:/data/sub-01/ses-01"
    # and once only: listed again, nothing changes
    assert get_session_runs(info, "sub-a", 1, layout) == [("n1.TRC", "01"), ("n2.TRC", "02")]

def test_a_copy_moved_in_after_the_session_was_anonymised_is_renamed(study):
    # step01 warns of copies an earlier version wrote beside the recordings, to move into
    # <dest_dir>/sub-XX/ses-XX/: by then the listing that warned has marked the session anonymised,
    # and a copy moved in afterwards must still be renamed after its run, or step01 copies again
    root, layout = study
    info = load_patient_info(str(root / "preproc_table.csv"))
    get_session_runs(info, "sub-a", 1, layout)
    copies = root / "out" / "sub-01" / "ses-01"
    assert (copies / ".anonymised").is_file()
    (copies / "n2.edf").write_bytes(b"moved")                     # named after its recording, as before
    get_session_runs(info, "sub-a", 1, layout)
    renamed = copies / "sub-01_ses-01_task-sleep_acq-seeg_run-02.edf"
    assert renamed.read_bytes() == b"moved" and not (copies / "n2.edf").exists()
    # a copy already under its run's name is never overwritten by one moved in
    (copies / "n2.edf").write_bytes(b"second")
    get_session_runs(info, "sub-a", 1, layout)
    assert renamed.read_bytes() == b"moved" and (copies / "n2.edf").exists()


def test_a_subject_folder_of_another_study_stops_the_session(study):
    # two studies sharing a dest_dir each number their subjects: sub-01 of the two may be two patients
    import dataclasses

    root, layout = study
    info = load_patient_info(str(root / "preproc_table.csv"))
    get_session_runs(info, "sub-a", 1, layout)
    assert (root / "out" / "sub-01" / ".study").read_text().strip() == "nights"
    with pytest.raises(ValueError, match="dest_dir of its own"):
        get_session_runs(info, "sub-a", 1, dataclasses.replace(layout, study="days"))