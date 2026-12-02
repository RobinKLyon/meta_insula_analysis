"""Smoke test of preprocessing on a task recording, steps 01 to 06, on the synthetic studies of
tests/pipeline_data.py: a task, the same task with movement artefacts and discharges (the study of
the workshop, tutorial/make_workshop_study.py), and a task recorded during sleep. The night is in
test_pipeline_smoke_night.py.

Each study is built once, and the tests that only read it share it. The ones that run a step again or
change a setting work on a copy (`study_copy`), so that they pass in any order and on any worker.

It guards the moves of pipeline functions into the library: a step that no longer imports, or a
function that lost an argument on the way, stops the run here instead of on a patient's night. It
checks that each step produced its outputs, not that their content is right.

Needs the seegma environment (environments/seegma.yml): mne-bids, pyprep, edfio, micromed-io.
Skipped otherwise.
"""
import glob
import json
import os

import pytest

from support import PIPELINE_PACKAGES, one, require, run_step

require(*PIPELINE_PACKAGES)

from pipeline_data import ARTEFACT_TRIALS, make_study  # noqa: E402

pytestmark = pytest.mark.slow     # each study runs the steps of the pipeline: a minute or more

TASK_STEPS = ["step01_clean_and_export_edf.py", "step02_get_and_analyze_triggers.py",
              "step03_check_channels_quality.py", "step04_create_bids_dataset.py",
              "step05_B_referencing_filtering.py", "step06_check_epochs_quality.py"]
STEP05_B = "step05_B_referencing_filtering.py"
STEP06 = "step06_check_epochs_quality.py"


@pytest.fixture(scope="module")
def task_study(tmp_path_factory):
    root = tmp_path_factory.mktemp("task")
    cfg_dir = make_study(str(root), task=True)
    for script in TASK_STEPS:
        run_step(script, cfg_dir, str(root))
    return root


SLEEP_TASK_STEPS = TASK_STEPS[:4] + ["step05_A_score_sleep_stages.py"] + TASK_STEPS[4:]


@pytest.fixture(scope="module")
def sleep_task_study(tmp_path_factory):
    """The task study recorded during sleep (cfg.sleep_task): step05_A scores the session before step05_B."""
    root = tmp_path_factory.mktemp("sleeptask")
    cfg_dir = make_study(str(root), task=True, artefacts=True, sleep_task=True)
    for script in SLEEP_TASK_STEPS:
        run_step(script, cfg_dir, str(root))
    return root, cfg_dir


def test_a_sleep_task_has_the_stage_of_each_epoch_in_its_metadata(sleep_task_study):
    import mne
    import pandas as pd

    root, _ = sleep_task_study
    epochs = mne.read_epochs(one(root, "*_raw-epo.fif"), verbose="error")
    meta = epochs.metadata
    # the stage of every method step05_A scored (SleepSEEG alone here), at the trigger
    assert "stage_sleepseeg" in meta and "stage_yasa" not in meta and "stage_both" not in meta
    assert set(meta["stage_sleepseeg"].dropna()) <= {"wake", "N1", "N2", "N3", "REM"}
    assert meta["stage_sleepseeg"].notna().all()
    # the same stage as the table of step05_A gives at the trigger
    table = pd.read_csv(one(root, "*_sleepstages.tsv"), sep="\t", dtype={"run": str})
    onset = epochs.events[:, 0] / epochs.info["sfreq"]
    stage = table["stage_sleepseeg"].to_numpy()[((onset - table["onset"].iloc[0]) // 30).astype(int)]
    assert meta["stage_sleepseeg"].tolist() == stage.tolist()
    sets = pd.read_csv(one(root, "*_epochs_*_sets.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert sets["sleep_stages_input"][0] and "stage_sleepseeg" in sets["sleep_stages_methods"][0]


def test_step06_judges_a_sleep_task_by_stage_and_names_the_method(sleep_task_study):
    import pandas as pd

    root, _ = sleep_task_study
    path = one(root, "*_bad_epochs-01.tsv")
    table = pd.read_csv(path, sep="\t", keep_default_na=False)
    assert {"stage", "judged"} <= set(table.columns) and table["stage"].ne("n/a").all()
    with open(path.replace(".tsv", ".json"), encoding="utf-8") as f:
        assert json.load(f)["ScoringMethod"] == "sleepseeg"
    assert "scoring=sleepseeg, " in open(one(root, "*_bad_epochs.txt"), encoding="utf-8").read()
    # a stage with fewer than 10 epochs is not judged, and never proposed for its artefacts
    counts = table["stage"].value_counts()
    assert (table.loc[table["stage"].isin(counts[counts < 10].index), "judged"] == False).all()  # noqa: E712
    assert not table.loc[~table["judged"].astype(bool), "reason"].str.contains("artefact").any()


def test_the_tracking_table_records_the_scoring_of_a_sleep_task(sleep_task_study):
    import pandas as pd

    root, _ = sleep_task_study
    table = pd.read_csv(one(root, "preproc_tracking.tsv"), sep="\t", dtype=str, keep_default_na=False)
    row = table.iloc[-1]
    assert row["s05a_automatic_scoring"] == "True" and row["s06_automatic_scoring"] == "True"
    assert row["s06_sleep_scoring_method"] == "'sleepseeg'" and row["s05_stages"]
    assert row["s06_rejected_by_stage"] and row["s06_n_not_judged"] != ""


def test_a_sleep_task_scored_by_a_method_step05_A_did_not_run_stops_step06_saying_so(sleep_task_study,
                                                                                    study_copy):
    root, cfg_dir = study_copy(sleep_task_study[0])
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nsleep_scoring_method = 'yasa'\n")
    with pytest.raises(AssertionError, match="stage_yasa"):
        run_step(STEP06, cfg_dir, str(root))


def test_step02_finds_every_trial_good(task_study):
    import pandas as pd

    ev = pd.read_csv(one(task_study, "*_events_*.csv"))
    stims = ev[ev["name"] == "stim"]
    assert len(stims) > 50
    assert (stims["trial_status"] == "good").all(), stims["trial_status"].value_counts()


def test_step04_writes_what_the_cfg_says_of_the_task_and_its_run(task_study):
    import pandas as pd

    sidecar = json.load(open(one(task_study, "sub-01_ses-01_task-smoketask_*_ieeg.json")))
    assert sidecar["TaskDescription"] == "Sounds at threshold"
    assert sidecar["Instructions"] == "Press the button whenever you hear a sound"
    assert "Run_description" not in sidecar
    scans = pd.read_csv(one(task_study, "sub-01_ses-01_scans.tsv"), sep="\t")
    assert scans["run_label"].tolist() == ["main"]
    assert "run_label" in json.load(open(one(task_study, "sub-01_ses-01_scans.json")))
    # the dataset is named after the study, not the task
    root = task_study / "out" / "smoke_bids"
    assert json.load(open(root / "dataset_description.json"))["Name"] == "smoke"


def test_step04_declares_native_positions_only_in_a_native_space(task_study, study_copy):
    """An anatomy file whose positions are in the patient's own T1 (column MRI, as
    create_anatomy_file_from_vera.py writes it): step04 refuses the template of the cfg, and writes
    the native space it is given, with its description."""
    root, cfg_dir = study_copy(task_study)
    anat = next(root.rglob("*_anat.csv"))
    anat.write_text(anat.read_text().replace("Contact,MNI", "Contact,MRI", 1))
    with pytest.raises(AssertionError, match="patient's own T1"):
        run_step("step04_create_bids_dataset.py", cfg_dir, str(root))
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\ncoord_space = 'ScanRAS'\ncoord_desc = 'Scanner coordinates of the T1 (test)'\n")
    run_step("step04_create_bids_dataset.py", cfg_dir, str(root))
    coordsystem = json.load(open(one(root, "*_space-ScanRAS_coordsystem.json")))
    assert coordsystem["iEEGCoordinateSystem"] == "ScanRAS"
    assert coordsystem["iEEGCoordinateSystemDescription"] == "Scanner coordinates of the T1 (test)"
    assert not glob.glob(str(root / "out" / "**" / "*space-MNI152*"), recursive=True)


def test_step04_writes_the_events_with_the_behaviour(task_study):
    import pandas as pd

    ev = pd.read_csv(one(task_study, "sub-01_ses-01_task-smoketask_*_events.tsv"), sep="\t")
    assert {"onset", "trial_type", "condition"} <= set(ev.columns)
    assert set(ev.loc[ev["trial_type"] == "stim", "condition"]) == {"A", "B"}


def test_step05_epochs_show_the_high_gamma_response(task_study):
    import mne

    raw_epochs = mne.read_epochs(one(task_study, "*_raw-epo.fif"), verbose="error")
    assert all("-" in ch for ch in raw_epochs.ch_names)          # the bipolar montage
    band = mne.read_epochs(one(task_study, "*_db-epo.fif"), verbose="error")
    # the baseline as resolved for this band, beside it (it used to be in the step05 log only)
    sidecar = json.load(open(one(task_study, "*_db-epo.json")))
    assert sidecar["baseline_mode"] == "db" and len(sidecar["baseline_s"]) == 2
    assert sidecar["baseline_s"][0] < sidecar["baseline_s"][1] <= 0
    # the envelope at cfg.envelope_down_freq (128 Hz), time zero on the event; the montage at 512 Hz
    assert raw_epochs.info["sfreq"] == 512.0 and band.info["sfreq"] == 128.0 and 0.0 in band.times
    assert sidecar["sfreq_hz"] == 128.0 and sidecar["downsampling"]["from_hz"] == 512.0
    assert (band.events == raw_epochs.events).all()
    evoked = band.average()
    # A01-A02 and A02-A03 carry the burst (0.1-0.5 s after the stimulus), the B pairs do not
    resp = [ch for ch in evoked.ch_names if ch.split("-")[0] in ("A01", "A02")]
    other = [ch for ch in evoked.ch_names if ch.startswith("B")]
    window = (evoked.times > 0.15) & (evoked.times < 0.45)
    on = evoked.copy().pick(resp).data[:, window].mean()
    off = evoked.copy().pick(other).data[:, window].mean()
    assert on > off + 3, (on, off)   # dB


def test_step02_writes_the_issues_file(task_study):
    issues = open(one(task_study, "*_cmp_triggers_*_issues.txt"), encoding="utf-8").read()
    assert "No problem." in issues, issues


def test_step06_writes_the_clean_epochs(task_study):
    import mne
    import pandas as pd

    table = pd.read_csv(one(task_study, "*_bad_epochs-01.tsv"), sep="\t")
    # no window here: the proposal is applied as it is, and every clean file keeps the same epochs
    assert (table["bad"] == table["proposed"]).all()
    cleans = glob.glob(str(task_study / "out" / "**" / "*_clean-01-epo.fif"), recursive=True)
    assert cleans
    for clean in cleans:
        assert len(mne.read_epochs(clean, verbose="error")) == int((~table["bad"]).sum()), clean
    # what the decision removed, in the format of the bad channels file
    removed = ", ".join(str(i) for i in table.index[table["bad"]])
    line = open(one(task_study, "*_bad_epochs.txt"), encoding="utf-8").read().splitlines()[-1]
    assert line.startswith("date: ") and f"\t file 01 \t epochs removed: [{removed}] \t settings: " in line
    assert "bad_epochs_ied_share=0.1" in line and "ied=aied (P(IED) > 0.7, montage car)" in line
    # the bipolar signal step06 built again on disk for the IEDs, removed once they are detected
    assert not glob.glob(str(task_study / "out" / "**" / "*_tmp.npy"), recursive=True)


def test_the_tracking_table_holds_the_six_steps_of_the_task(task_study):
    import pandas as pd

    table = pd.read_csv(one(task_study, "preproc_tracking.tsv"), sep="	", dtype=str,
                        keep_default_na=False)
    assert len(table) == 1, table
    row = table.iloc[0]
    assert all(row[f"s0{i}_date"] for i in range(1, 7))
    assert row["s05_epoch_interval"] and row["s06_bad_epochs_artefact_share"] == "0.25"
    bad = pd.read_csv(one(task_study, "*_bad_epochs-01.tsv"), sep="	")["bad"]
    assert row["s06_decision"] == "01"
    assert row["s06_n_rejected"] == str(int(bad.sum()))


def test_the_steps_write_the_page_of_the_recording_and_the_index(task_study):
    # functions/recording_report.py, through Runs.summary: what each step found, on one page
    from pipeline_data import SUBJECT

    page = open(one(task_study, "sub-01_ses-01_task-*_report.html"), encoding="utf-8").read()
    index = open(one(task_study, "report_*.html"), encoding="utf-8").read()
    for section in ("Recording", "Warnings and errors", "Triggers and behaviour", "Channels", "Epochs",
                    "Rejection", "Files"):
        assert f">{section}</h2>" in page, section
    assert "data:image/png;base64," in page                   # the figures, in the page
    assert 'href="sub-01/ses-01/sub-01_ses-01_task-' in index    # the index links to it
    assert SUBJECT not in page and SUBJECT not in index         # the subject by its number only


def test_a_step_run_again_says_where_the_report_is(task_study, study_copy):
    root, cfg_dir = study_copy(task_study)
    proc = run_step("step04_create_bids_dataset.py", cfg_dir, str(root))
    assert "report" in proc.stderr and "report_" in proc.stderr


@pytest.fixture(scope="module")
def artefact_study(tmp_path_factory):
    """The task study with movement artefacts and discharges (make_study(artefacts=True)), run
    through step06 without a window."""
    root = tmp_path_factory.mktemp("artefacts")
    cfg_dir = make_study(str(root), task=True, artefacts=True)
    for script in TASK_STEPS:
        run_step(script, cfg_dir, str(root))
    return root, cfg_dir


def test_step06_proposes_the_artefact_trials(artefact_study):
    import pandas as pd

    root, _ = artefact_study
    table = pd.read_csv(one(root, "*_bad_epochs-01.tsv"), sep="\t", keep_default_na=False)
    # the trials of the stimuli are numbered from 1; the artefacts are placed by 0-based index
    artefacts = table[table["reason"].str.contains("artefact")]
    assert artefacts["trial"].tolist() == [k + 1 for k in ARTEFACT_TRIALS], table[table["proposed"]]
    assert table.loc[table["proposed"], "trial"].isin(artefacts["trial"]).sum() == len(ARTEFACT_TRIALS)
    # the discharges of A06 are proposed on their own, in more trials than the artefacts
    assert (table["reason"] == "ied").sum() > len(ARTEFACT_TRIALS)
    assert (table["bad"] == table["proposed"]).all()


def test_step06_run_again_without_a_window_applies_its_new_proposal(artefact_study, study_copy):
    """Issue #8, 1: a change of the settings (bad_epochs_ied_share None: the discharges of A06 no
    longer propose their epochs) changes the proposal, and a step06 run again with no window must
    apply the new one, beside the earlier decision."""
    import mne
    import pandas as pd

    root, cfg_dir = study_copy(artefact_study[0])
    first = pd.read_csv(one(root, "*_bad_epochs-01.tsv"), sep="\t", keep_default_na=False)
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nbad_epochs_ied_share = None\n")
    run_step(STEP06, cfg_dir, str(root))
    second = pd.read_csv(one(root, "*_bad_epochs-02.tsv"), sep="\t", keep_default_na=False)
    assert 0 < second["proposed"].sum() < first["proposed"].sum()
    assert (second["bad"] == second["proposed"]).all()          # the new proposal, not the old decision
    assert one(root, "*_bad_epochs-01.tsv")                    # the earlier one stays beside it
    removed = ", ".join(str(i) for i in second.index[second["bad"]])
    line = open(one(root, "*_bad_epochs.txt"), encoding="utf-8").read().splitlines()[-1]
    assert f"\t file 02 \t epochs removed: [{removed}] \t settings: " in line
    assert "bad_epochs_ied_share=None" in line and ", ied=" not in line
    for clean in glob.glob(str(root / "out" / "**" / "*_clean-02-epo.fif"), recursive=True):
        assert len(mne.read_epochs(clean, verbose="error")) == int((~second["bad"]).sum()), clean


def test_step05_B_run_again_writes_its_set_again_and_a_new_one_when_a_setting_changes(artefact_study,
                                                                                         study_copy):
    """step05_B run again with all the same settings (the code and the input among them) writes its
    set again; with one changed (epoch_interval), a new set beside it."""
    import pandas as pd

    root, cfg_dir = study_copy(artefact_study[0])
    registry = one(root, "*_epochs_*_sets.tsv")
    first = pd.read_csv(registry, sep="\t", dtype=str, keep_default_na=False)
    assert list(first["set"]) == ["01"] and first["commit"][0].startswith("seegma ") and len(first["code"][0]) == 12
    assert first["input"][0].split(" bytes, ")[0].isdigit() and first["baseline_leak"][0] == "0.05"
    run_step(STEP05_B, cfg_dir, str(root))
    again = pd.read_csv(registry, sep="\t", dtype=str, keep_default_na=False)
    assert list(again["set"]) == ["01"], again
    assert not glob.glob(str(root / "out" / "**" / "*_epochs_*-02_raw-epo.fif"), recursive=True)
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nepoch_interval = (-1, 1.5)\n")
    run_step(STEP05_B, cfg_dir, str(root))
    changed = pd.read_csv(registry, sep="\t", dtype=str, keep_default_na=False)
    assert list(changed["set"]) == ["01", "02"] and changed["epoch_interval"][1] == "[-1, 1.5]"
    assert one(root, "*_epochs_*-01_raw-epo.fif") and one(root, "*_epochs_*-02_raw-epo.fif")
