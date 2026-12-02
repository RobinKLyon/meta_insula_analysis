"""The safety net of preprocessing: the functions import without a cfg.py, one recording that fails
does not stop a step, and check_config.py finds what is wrong before a run.

Needs the seegma environment (environments/seegma.yml), as the smoke test. A few seconds.
"""
import os
from types import SimpleNamespace
import re
import subprocess
import sys

import pandas as pd
import pytest

from support import PIPELINE, require, run_step

require("mne_bids", "pyprep", "edfio", "micromed_io", "psutil", "filelock")

os.environ.setdefault("MPLBACKEND", "Agg")      # importing functions must not ask for Qt here

from pipeline_data import SUBJECT, edf_copy, make_study  # noqa: E402

import functions as func  # noqa: E402
from functions.check import check_all  # noqa: E402


def test_functions_import_without_a_cfg(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (PIPELINE, os.environ.get("PYTHONPATH")) if p))
    proc = subprocess.run([sys.executable, "-c", "import functions, sys; print('cfg' in sys.modules)"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip().splitlines()[-1] == "False"


def test_a_failing_recording_is_logged_and_the_others_go_on(tmp_path):
    runs = func.Runs("stepXX", cfg=None)
    logs = {name: str(tmp_path / f"{name}.log") for name in ("a", "b", "c")}
    for name in ("a", "b", "c"):
        with runs.recording(name, 1, "01", f"{name}.edf"):
            runs._log_path = logs[name]            # what runs.start sets, without its header
            if name == "b":
                raise ValueError("a truncated file")
    assert runs.processed == ["a ses-01 run 01 (a.edf)", "c ses-01 run 01 (c.edf)"]
    assert [label for label, *_ in runs.failed] == ["b ses-01 run 01 (b.edf)"]
    log = open(logs["b"]).read()
    assert "FAILED" in log and "Traceback" in log and "a truncated file" in log
    with pytest.raises(SystemExit, match="1 of 3 failed"):
        runs.summary()


def test_a_step_without_runs_says_it_processes_every_run(monkeypatch):
    import functions.runs as runs_module
    said = []
    monkeypatch.setattr(runs_module, "setup_logger", lambda name, *a: SimpleNamespace(warning=said.append))
    monkeypatch.setattr(sys, "argv", ["step05_B.py", "--runs", "03"])
    func.Runs("step05_B", cfg=None)
    assert len(said) == 1 and "does not take --runs" in said[0]
    func.Runs("step03", cfg=None)
    monkeypatch.setattr(sys, "argv", ["step05_B.py", "--runs", "all"])
    func.Runs("step05_B", cfg=None)
    assert len(said) == 1


def test_ctrl_c_still_stops_the_step():
    runs = func.Runs("stepXX", cfg=None)
    with pytest.raises(KeyboardInterrupt):
        with runs.recording("a", 1, "01"):
            raise KeyboardInterrupt
    assert not runs.failed and not runs.processed


def test_step01_goes_on_after_a_missing_recording(tmp_path):
    cfg_dir = make_study(str(tmp_path))
    table = tmp_path / "data" / "preproc_table.csv"
    with open(table, "a") as f:            # a second subject whose recording is not there
        f.write("GRE_MISSING,2,1,gone.edf,GRE_MISSING_anat.csv,,n/a,30,M,R\n")
    with pytest.raises(AssertionError, match="step01_clean_and_export_edf.py failed") as failed:
        run_step("step01_clean_and_export_edf.py", cfg_dir, str(tmp_path))
    assert re.search(r"step01: 1 processed, 1 failed", str(failed.value))
    assert os.path.isfile(edf_copy(tmp_path / "out"))


def _settings_of(template):
    """{setting: value} of a configuration template, its plain values only."""
    import ast
    tree = ast.parse(open(os.path.join(PIPELINE, template)).read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:                     # built from another setting: preproc_table
                pass
    return out


def test_the_template_lists_every_default_with_its_value():
    # the reference of the settings: a default changed in one place and not the other would make the
    # template lie about what an absent setting does
    from functions._cfg_defaults import DEFAULTS
    written = _settings_of("template_cfg.py")
    assert not set(DEFAULTS) - set(written), "a default the template does not list"
    assert {k: (written[k], v) for k, v in DEFAULTS.items() if written[k] != v} == {}


def test_the_methods_are_the_same_for_every_study():
    # the constants of the methods (docs/preprocessing/constants.md) are no settings: absent from the
    # template, and a cfg.py that still writes one gets the constant
    import types
    from functions._cfg_defaults import CONSTANTS, complete_cfg
    assert not set(CONSTANTS) & set(_settings_of("template_cfg.py"))
    cfg = types.ModuleType("cfg")
    exec(open(os.path.join(PIPELINE, "template_cfg.py"), encoding="utf-8").read(), cfg.__dict__)
    cfg.data_path = cfg.dest_dir = "somewhere/"
    cfg.study, cfg.task, cfg.baseline = "demo", "sleep", "period"
    cfg.thresh_noise_ratio, cfg.filter_order = 5, 2
    complete_cfg(cfg)
    assert {k: getattr(cfg, k) for k in CONSTANTS} == CONSTANTS


@pytest.mark.parametrize("task", [True, False])
def test_each_step_reads_its_settings_once_and_they_hold_what_it_tracks(tmp_path, task):
    """Each step script gathers its settings with one StepXXSettings.from_cfg; every setting the
    tracking table records for a step (tracking.STEP_PARAMS) must be one that object reads, or the
    table would record a setting the step no longer uses (a rename, a setting moved to another step).
    The settings read beyond it are those that change no result (displays, n_jobs, BIDS metadata)."""
    from functions._cfg_defaults import complete_cfg
    from functions.tracking import NIGHT_ONLY, STEP_PARAMS, TASK_ONLY

    class Reads:                     # a cfg that records the names read from it
        def __init__(self, cfg):
            object.__setattr__(self, "cfg", cfg)
            object.__setattr__(self, "names", set())

        def __getattr__(self, name):
            self.names.add(name)
            return getattr(self.cfg, name)

    cfg = func.read_config(os.path.join(make_study(str(tmp_path), task=task), "cfg.py"))
    complete_cfg(cfg)
    settings = {"step01": func.Step01Settings, "step02": func.Step02Settings, "step03": func.Step03Settings,
                "step04": func.Step04Settings, "step05_A": func.Step05ASettings,
                "step05_B": func.Step05BSettings, "step06": func.Step06Settings}
    assert set(settings) == set(STEP_PARAMS)
    for step, cls in settings.items():
        if step == "step02" and not task:
            continue                 # step02 stops on a recording without a task
        read = Reads(cfg)
        cls.from_cfg(read)
        if "night_baselines" in read.names:          # cfg.baseline of a night, checked (complete_cfg)
            read.names.add("baseline")
        tracked = set(STEP_PARAMS[step]) - (TASK_ONLY if not task else NIGHT_ONLY if not cfg.has_sleep else set())
        assert not tracked - read.names, f"{step} tracks {sorted(tracked - read.names)}, which its {cls.__name__} does not read"


@pytest.mark.parametrize("eeg, eog, judged", [(False, False, False), (True, False, True), (False, True, True)])
def test_step03_judges_the_scalp_over_the_session_only_when_it_judges_it_in_the_runs(tmp_path, eeg, eog, judged):
    # cfg.scalp_bad_fraction has a default (0.2): with cfg.reject_eeg and reject_eog off, the scalp
    # channels are in no table, and the rule over the session must not run on them
    from functions._cfg_defaults import complete_cfg
    cfg = func.read_config(os.path.join(make_study(str(tmp_path)), "cfg.py"))
    cfg.reject_eeg, cfg.reject_eog = eeg, eog
    complete_cfg(cfg)
    fraction = func.Step03Settings.from_cfg(cfg).scalp_bad_fraction
    assert fraction == (cfg.scalp_bad_fraction if judged else None) and cfg.scalp_bad_fraction is not None


def test_check_config_passes_a_study_as_built(tmp_path):
    cfg_dir = make_study(str(tmp_path), task=True)
    report = check_all(func.read_config(os.path.join(cfg_dir, "cfg.py")))
    assert not report.problems, report.text()
    assert len(report.recordings) == 1


@pytest.mark.parametrize("line, message", [
    ("envelope_down_freq = 64\nfreqs = [[(30, 70)]]", "too slow for the sub-band (30, 70) Hz"),
    ("envelope_down_freq = 100", "does not divide the rate of the signal"),
])
def test_check_config_checks_the_rate_of_the_envelopes(tmp_path, line, message):
    # found by step05_B only, after steps 01 to 04, without it
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write("\n" + line + "\n")
    report = check_all(func.read_config(path))
    assert any(message in text for _, _, text in report.problems), report.text()


def test_check_config_finds_what_is_wrong(tmp_path):
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    text = re.sub(r"^baseline = .*$", "", open(path).read(), flags=re.M)
    text += ("\nvisual_inspections = True\n"
             f"include = {{'{SUBJECT}': [1, 2], 'GRE_NOBODY': []}}\n"
             "freqs = [[(70, 90)], [(200, 300)]]\n")
    open(path, "w").write(text)
    with open(tmp_path / "data" / "preproc_table.csv", "a") as f:
        f.write("GRE_OTHER,1,1,,GRE_OTHER_anat.csv,,n/a,30,M,L\n")
        f.write("GRE_THIRD,,1,x.trc,a.csv,,n/a,30,M,L\n")
    os.remove(tmp_path / "data" / SUBJECT / f"{SUBJECT}_anat.csv")

    report = check_all(func.read_config(path))
    found = "\n".join(message for _, _, message in report.problems)
    for expected in ("visual_inspections: no step reads it - misspelt visual_inspection?",
                     "baseline: missing",
                     "(GRE_THIRD): ['patient_number'] empty",
                     "patient_number 1 given to several subjects",
                     f"cfg.include names {SUBJECT} session 2, absent",
                     "cfg.include names GRE_NOBODY, absent",
                     "anatomy file",
                     "the sub-band (200, 300) Hz must lie between 0 and the Nyquist"):
        assert expected in found, (expected, found)
    assert len(report.errors) == 7


def test_check_config_refuses_a_night_of_sleep_night_runs_the_table_has_not(tmp_path):
    # keyed by a short name rather than the CHU_ID of the table, the setting would never be read
    cfg_dir = make_study(str(tmp_path))
    path = os.path.join(cfg_dir, "cfg.py")
    open(path, "a").write(f"\nsleep_night_runs = {{'{SUBJECT}': {{1: (1, 1)}}}}\n")
    assert not check_all(func.read_config(path)).errors
    open(path, "a").write(f"\nsleep_night_runs = {{'QZAe': {{1: (5, 13)}}, '{SUBJECT}': {{2: (1, 1)}}}}\n")
    errors = "\n".join(m for _, _, m in check_all(func.read_config(path)).errors)
    assert f"'QZAe' is not a CHU_ID of the preproc table (its CHU_IDs: ['{SUBJECT}'])" in errors, errors
    assert f"'{SUBJECT}' has no session 2" in errors, errors


def test_check_config_says_no_step_reads_a_constant(tmp_path):
    # a constant of a method written in a cfg.py (an older one) is overruled: check_config says so,
    # as for any setting no step reads, and refuses nothing
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    open(path, "a").write("\nthresh_noise_ratio = 5\nfilter_order = 2\n")
    report = check_all(func.read_config(path))
    assert not report.errors, report.text()
    warned = "\n".join(m for _, _, m in report.problems)
    assert "thresh_noise_ratio: no step reads it" in warned and "filter_order: no step reads it" in warned


def test_check_config_finds_a_reserved_events_tsv_column(tmp_path):
    # found by step04 only, after steps 01 to 03, until check_config called check_events_tsv_config
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write("\nevents_tsv = {'columns': {'trial': 'trial number of the log'}}\n")
    report = check_all(func.read_config(path))
    assert [m for _, _, m in report.errors if "names ['trial'], which events.tsv already holds" in m], \
        report.text()


def test_check_config_checks_the_settings_of_the_ied_detector(tmp_path):
    # those of the detector of step06 are checked
    cfg_dir = make_study(str(tmp_path / "band"), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write("\nied_aied_threshold = 1.5\n")
    report = check_all(func.read_config(path))
    assert [m for _, _, m in report.errors if "cfg.ied_aied_threshold" in m], report.text()
    # the detector and its montage are constants: one a cfg.py writes is reported, and not used
    cfg_dir = make_study(str(tmp_path / "detector"), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write("\nied_detector = 'janca'\nied_montage = 'bipolar'\n")
    report = check_all(func.read_config(path))
    for name in ("ied_detector", "ied_montage"):
        assert [m for kind, _, m in report.problems
                if kind == "warning" and m.startswith(f"{name}: no step reads it")], report.text()
    cfg = func.load_config(path)
    assert (cfg.ied_detector, cfg.ied_montage) == ("aied", "car")


def test_check_config_says_to_concatenate_the_logs_of_the_blocks(tmp_path):
    cfg_dir = make_study(str(tmp_path), task=True)
    session = tmp_path / "data" / SUBJECT / "ses-01"
    os.remove(session / "task_behaviour.csv")
    (session / "behav").mkdir()
    report = check_all(func.read_config(os.path.join(cfg_dir, "cfg.py")))
    assert [m for _, _, m in report.errors if "run concatenate_behavior.py" in m], report.text()


def test_check_config_refuses_a_session_on_several_rows_without_its_recordings(tmp_path):
    # several rows for one session are one run each: every row names its recording
    cfg_dir = make_study(str(tmp_path), task=True)
    table_path = tmp_path / "data" / "preproc_table.csv"
    table = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    pd.concat([table, table.assign(ieeg_file="")]).to_csv(table_path, index=False)
    report = check_all(func.read_config(os.path.join(cfg_dir, "cfg.py")))
    assert [m for _, _, m in report.errors if "some with no ieeg_file" in m], report.text()


def test_check_config_reports_a_setting_no_step_reads(tmp_path):
    # left in an older cfg.py, it would be ignored: check_config.py says so
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write("\nreject_ied = True\n")
    report = check_all(func.read_config(path))
    assert [m for _, _, m in report.problems if m.startswith("reject_ied: no step reads it")], report.text()


@pytest.mark.parametrize("extra, said", [
    ("baseline = 'last_wake'\nsleep_scoring_method = 'both'\nyasa_eeg = None", True),
    ("baseline = 'last_wake'\nsleep_scoring_method = 'yasa'\nyasa_eeg = None", True),
    ("baseline = 'last_wake'\nsleep_scoring_method = 'both'\nyasa_eeg = 'cz'", False),
    ("baseline = 'last_wake'\nsleep_scoring_method = 'sleepseeg'\nyasa_eeg = None", False),
    # step05_A is not needed against a period or a sliding window: nothing to say
    ("baseline = ['period', ('sliding', 120)]\nsleep_scoring_method = 'both'\nyasa_eeg = None", False)])
def test_a_night_whose_method_needs_yasa_without_its_channel_is_said(tmp_path, extra, said):
    # step05_A stops on it, and the baseline 'last_wake' needs step05_A; the settings are sound, so
    # the steps before it run: a warning
    cfg_dir = make_study(str(tmp_path))
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write(f"\n{extra}\n")
    report = check_all(func.read_config(path))
    found = [(level, m) for level, _, m in report.problems if "needs YASA" in m]
    assert bool(found) == said, report.text()
    assert all(level == "warning" for level, _ in found)


@pytest.mark.parametrize("old", ["step05_B_n_jobs", "ied_n_jobs"])
def test_the_former_n_jobs_settings_are_read_by_no_step(tmp_path, old):
    # cfg.n_jobs replaced them: one left in a cfg.py is said, not taken
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write(f"\n{old} = 4\n")
    report = check_all(func.read_config(path))
    assert [m for _, _, m in report.problems if m.startswith(f"{old}: no step reads it")], report.text()


@pytest.mark.parametrize("value, refused", [("'nice'", False), ("None", False), ("6", False),
                                            ("-1", True), ("'all'", True)])
def test_check_config_takes_n_jobs_as_cores_none_or_nice(tmp_path, value, refused):
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write(f"\nn_jobs = {value}\n")
    report = check_all(func.read_config(path))
    said = [m for _, _, m in report.problems if m.startswith("cfg.n_jobs = ")]
    assert bool(said) == refused, report.text()


@pytest.mark.parametrize("line, message", [
    ("task = 'conscious_nap'", "cfg.task = 'conscious_nap': expected letters and digits only"),
    ("study = ''", "cfg.study = '': expected the name of the study"),
    ("instructions = {0: 'x'}", "cfg.instructions: run 0: expected a whole number above 0"),
    ("run_labels = 'nap'", "cfg.run_labels = 'nap': expected {run: text}"),
])
def test_check_config_refuses_what_bids_cannot_name(tmp_path, line, message):
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write(f"\n{line}\n")
    report = check_all(func.read_config(path))
    assert [m for _, _, m in report.errors if message in m], report.text()


@pytest.mark.parametrize("line, message", [
    ("reference = {'ecog': 'average'}", "a type is referenced as one of ['bipolar', 'car']"),
    ("reference = {'eeg': 'car'}", "cfg.reference names the type(s) ['eeg']"),
    ("reference = ['ecog']", "cfg.reference = ['ecog']: expected a dict"),
    ("car_exclude = ['ga6']", "no type is referenced to a common average"),
    ("ecog_electrodes = 'ga'", "cfg.ecog_electrodes = 'ga': expected a list of names"),
])
def test_check_config_refuses_a_reference_it_cannot_apply(tmp_path, line, message):
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write(f"\n{line}\n")
    report = check_all(func.read_config(path))
    assert [m for _, _, m in report.errors if message in m], report.text()


def test_check_config_names_the_runs_the_instructions_leave_out(tmp_path):
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write("\ninstructions = {'02': 'Fall asleep'}\n")
    report = check_all(func.read_config(path))
    assert not report.errors, report.text()
    assert [m for _, _, m in report.problems if "cfg.instructions has no entry for run(s) ['01']" in m], \
        report.text()
