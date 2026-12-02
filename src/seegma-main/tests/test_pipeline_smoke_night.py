"""Smoke test of preprocessing on a night, a recording without a task (steps 01, 03, 04, 05_A, 05_B,
then 06), on the synthetic study of tests/pipeline_data.py, and the same night scored by an expert.

One night is built once (`night`) and the tests that only read it share it. The ones that run a step
again or change a setting work on a copy of a built study (copy_study), so that they pass in any
order and on any worker. The nights scored by an expert are copies of the night that run step05_A
again: step05_B does not depend on the scoring, and is the longest step.

It guards the moves of pipeline functions into the library: a step that no longer imports, or a
function that lost an argument on the way, stops the run here instead of on a patient's night. It
checks that each step produced its outputs, not that their content is right - except for the two
contacts step03 must reject, which tell a broken rejection from a working one.

Needs the seegma environment (environments/seegma.yml): mne-bids, pyprep, edfio, micromed-io.
Skipped otherwise. The task recordings are in test_pipeline_smoke.py.
"""
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from support import PIPELINE_PACKAGES, copy_study, one, require, run_step

require(*PIPELINE_PACKAGES)

from pipeline_data import DEAD, NIGHT_PERIOD, NOISY, SPIKE, SUBJECT, edf_copy, make_study  # noqa: E402

pytestmark = pytest.mark.slow     # each study runs the steps of the pipeline: a minute or more

NIGHT_STEPS = ["step01_clean_and_export_edf.py", "step03_check_channels_quality.py",
               "step04_create_bids_dataset.py", "step05_A_score_sleep_stages.py",
               "step05_B_referencing_filtering.py"]
STEP03 = "step03_check_channels_quality.py"
STEP05_A = "step05_A_score_sleep_stages.py"
STEP06 = "step06_check_epochs_quality.py"


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    """The night, through step05_B. Read only: a test that changes it works on a copy."""
    root = tmp_path_factory.mktemp("night")
    cfg_dir = make_study(str(root))
    for script in NIGHT_STEPS:
        run_step(script, cfg_dir, str(root))
    return root


def test_step01_writes_the_edf_copy(night):
    # in dest_dir, the data folder only read
    # named by the subject's number and the run, never the CHU_ID nor the recording (anonymity.py)
    assert os.path.isfile(edf_copy(night / "out"))
    assert not (night / "out" / SUBJECT).exists()
    assert glob.glob(str(night / "data" / SUBJECT / "ses-01" / "*.edf")) == [
        str(night / "data" / SUBJECT / "ses-01" / "night.edf")]          # the recording only, no copy


def test_step01_repairs_and_reports_the_aberrant_sample(night):
    report = pd.read_csv(one(night, "sub-01_ses-01_task-sleep_acq-seeg_run-01_extreme-values.csv"))
    # A4 of the recording is A04 in the copy (cfg.channel_naming = 'plain' pads the number)
    assert report.to_dict("records") == [{"Channel": "A04", "start": SPIKE[1], "stop": SPIKE[1],
                                          "n_samples": 1}]
    assert not glob.glob(str(night / "out" / "**" / "*_nans.csv"), recursive=True)


def test_step03_rejects_the_noisy_and_the_dead_contact(night):
    found = glob.glob(str(night / "out" / "**" / "*_bad_channels.txt"), recursive=True)
    assert found, "step03 wrote no bad-channel list"
    bads = open(found[0]).read()
    assert NOISY in bads and DEAD in bads, bads
    # no figure of a run: the spectra of every channel, for the PSD of the session, which is drawn
    assert not glob.glob(str(night / "out" / "**" / "*_channel_metrics.png"), recursive=True)
    assert not glob.glob(str(night / "out" / "**" / "*_PSD_allChannels.png"), recursive=True)
    spectra = glob.glob(str(night / "out" / "**" / "*_PSD_allChannels.npz"), recursive=True)
    assert spectra and NOISY in np.load(spectra[0])["names"]
    assert glob.glob(str(night / "out" / "**" / "*_PSD_session.png"), recursive=True)


def test_step04_writes_a_bids_dataset(night):
    edf = glob.glob(str(night / "out" / "**" / "sub-01" / "ses-01" / "ieeg" / "*_ieeg.*"), recursive=True)
    assert edf, "no BIDS iEEG file"
    assert glob.glob(str(night / "out" / "**" / "*_electrodes.tsv"), recursive=True)
    channels = [f for f in glob.glob(str(night / "out" / "**" / "*_channels.tsv"), recursive=True)
                if "derivatives" not in f]   # not *_bad_channels.tsv
    assert channels
    # why each bad channel is bad, from the table of step03's automatic rejection
    table = pd.read_csv(channels[0], sep="\t", index_col="name", keep_default_na=False)
    for ch in (NOISY, DEAD):
        assert table.at[ch, "status"] == "bad"
        assert table.at[ch, "status_description"] not in ("", "n/a", "visual"), table.loc[ch]
    # the validator's report only when it is installed (validate_dataset)
    reports = glob.glob(str(night / "out" / "*_bids" / "derivatives" / "*" / "bids_validator.txt"))
    assert bool(reports) == bool(shutil.which("bids-validator"))


def test_step05_without_a_task_writes_continuous_envelopes_in_db_of_each_baseline(night):
    import mne

    assert glob.glob(str(night / "out" / "**" / "*_bad_channels_session.txt"), recursive=True)
    raw = mne.io.read_raw_fif(one(night, "*_bipolar-01_raw.fif"), verbose="error")
    assert all("-" in ch for ch in raw.ch_names)                    # the bipolar montage
    # the set of the night: what it was made with
    sets = pd.read_csv(one(night, "*_bipolar_sets.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert list(sets["set"]) == ["01"] and sets["commit"][0].startswith("seegma ") and len(sets["code"][0]) == 12
    assert set(json.loads(sets["input"][0])) == {"01"} and "band-70-148Hz" in json.loads(sets["freqs"][0])
    # the baselines of the night, numbered: the period of the preproc table, then the sliding window
    registry = pd.read_csv(one(night, "*_baselines.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert registry["baseline"].tolist() == ["01", "02"], registry
    assert registry["type"].tolist() == ["period", "sliding"] and registry.at[0, "source"] == "preproc_table"
    # baseline 01: each channel minus its own mean over the period is centred on 0 dB over that period
    path = one(night, "*_bipolar-01_band-70-148Hz_db-baseline01_raw.fif")
    band = mne.io.read_raw_fif(path, preload=True, verbose="error")
    start, stop = (int(round(t * band.info["sfreq"])) for t in NIGHT_PERIOD)
    assert abs(band.get_data()[:, start:stop].mean(axis=1)).max() < 1e-3
    sidecar = json.load(open(path.replace(".fif", ".json")))
    # the envelope at cfg.envelope_down_freq, the bipolar signal at the rate of the BIDS dataset
    assert raw.info["sfreq"] == 512.0 and band.info["sfreq"] == 128.0 and sidecar["sfreq_hz"] == 128.0
    assert sidecar["downsampling"]["factor"] == 4 and band.n_times == -(-raw.n_times // 4)
    assert json.loads(sets["envelope_down_freq"][0]) == 128
    assert sidecar["baseline"] == {"number": "01", "type": "period",
                                   "period_s": [{"run": "01", "start": NIGHT_PERIOD[0], "end": NIGHT_PERIOD[1]}],
                                   "source": "preproc_table"}
    # baseline 02: a local reference, around 0 dB everywhere
    sliding = mne.io.read_raw_fif(one(night, "*_bipolar-01_band-70-148Hz_db-baseline02_raw.fif"),
                                  preload=True, verbose="error")
    assert abs(sliding.get_data().mean(axis=1)).max() < 0.5
    # the temporary files of the bipolar signal and the bands (seegma.io.ondisk), removed once done
    assert not glob.glob(str(night / "out" / "**" / "*_tmp_raw.fif"), recursive=True)
    assert not glob.glob(str(night / "out" / "**" / "*_tmp.npy"), recursive=True)
    assert not glob.glob(str(night / "out" / "**" / "*_db_raw.fif"), recursive=True)


def test_step05_A_scores_every_epoch_of_the_night(night):
    path = one(night, "*_sleepstages.tsv")
    assert os.sep + os.path.join("derivatives", "sleep_scoring", "sub-01", "ses-01", "ieeg") in path
    table = pd.read_csv(path, sep="\t", dtype={"run": str}, keep_default_na=False)
    # 600 s from 22:13:20 (the meas_date of the recording): the first epoch with the run, then every 30 s
    assert len(table) == 19 and table["run"].eq("01").all()
    assert table["onset"].tolist()[:2] == [0, 30] and set(table["duration"]) == {30}
    assert table["datetime"].iloc[0].endswith("22:13:20.000")
    assert set(table["stage_sleepseeg"]) <= {"wake", "N1", "N2", "N3", "REM"}      # every epoch
    assert set(table["stage_SEEG"]) <= {0, 1, 2, 3, 4}
    assert pd.to_numeric(table["stability_SEEG_sleepseeg"]).notna().all()     # the stability of the sEEG
    # SleepSEEG's posteriors: the four stages sum to 1; nothing on every contact without the setting
    four = table[["post_SEEG_wake", "post_SEEG_N2", "post_SEEG_N3", "post_SEEG_REM"]].astype(float).sum(axis=1)
    assert ((four - 1).abs() < 1e-4).all() and table["post_SEEG_N1_vs_REM"].astype(float).between(0, 1).all()
    assert table["stage_SEEG_allchans"].eq("n/a").all()
    assert {"stage_both", "stage_yasa"} <= set(table)                   # every method, n/a without YASA
    assert os.path.isfile(path.replace(".tsv", ".json"))
    with open(path.replace(".tsv", ".json"), encoding="utf-8") as f:
        assert not [key for key in json.load(f) if key.startswith("Baseline")]     # step05_B's, not here
    assert glob.glob(str(night / "out" / "*_bids" / "derivatives" / "sleep_scoring" / "dataset_description.json"))
    assert one(night, "*_hypnogram.png") and one(night, "*_donut_sleepseeg.png")
    # the control of the scoring: the spectrum of each stage on the scalp EEG, the probabilities
    assert one(night, "*_psd_scalp.png") and one(night, "*_probabilities.png")
    assert not glob.glob(str(night / "out" / "**" / "*_psd_regions.png"), recursive=True)     # cfg.psd_chans False
    psd = pd.read_csv(path.replace("_sleepstages.tsv", "_psd.tsv"), sep="\t")
    assert set(psd["kind"]) == {"scalp"} and set(psd["group"]) <= {"fz", "cz", "pz"}
    assert psd["freq"].min() == 0.5 and psd["freq"].max() == 40


def test_step05_A_scores_the_night_again_on_every_contact_when_asked(night, study_copy):
    root, cfg_dir = study_copy(night)
    before = pd.read_csv(one(root, "*_sleepstages.tsv"), sep="\t", dtype={"run": str}, keep_default_na=False)
    # the spectra of the regions too: a region per electrode, in a column of the anatomy file
    anat_path = glob.glob(str(root / "data" / "**" / f"{SUBJECT}_anat.csv"), recursive=True)[0]
    anat = pd.read_csv(anat_path)
    anat["Region"] = ["hippocampus" if c.startswith("A") else "amygdala" for c in anat["Contact"]]
    anat.to_csv(anat_path, index=False)
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        # 10 minutes of night: its onset of sleep, for the latencies, is its first epoch of sleep
        f.write("\nsleep_scoring_all_channels = True\npsd_chans = True\npsd_atlas = 'Region'\n"
                "sleep_onset_min_sec = 0\n")
    run_step(STEP05_A, cfg_dir, str(root))
    # other settings: a new set beside the first, which stays; SleepSEEG scored again (every contact)
    assert one(root, "*-01_sleepstages.tsv") and one(root, "*-01_hypnogram.png")
    sets = pd.read_csv(one(root, "*_sleepstages_sets.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert sets["set"].tolist() == ["01", "02"] and sets["sleepseeg_from"].tolist() == ["01", "02"]
    assert "no set scored it with these settings" in open(one(root, "*step05_A.log"), encoding="utf-8").read()
    psd = pd.read_csv(one(root, "*-02_psd.tsv"), sep="\t")
    assert {g.split(" (")[0] for g in psd.loc[psd["kind"] == "region", "group"]} == {"hippocampus", "amygdala"}
    assert one(root, "*-02_psd_regions.png")
    # the control over the night: the channels alone (the bad ones marked), the stability, the time-frequency
    channels = pd.read_csv(one(root, "*-02_channel_agreement.tsv"), sep="\t")
    assert channels["bad"].any() and channels["agreement"].between(0, 1).all()
    assert one(root, "*-02_channel_agreement.png") and one(root, "*-02_stability.png")
    assert one(root, "*-02_spectrogram_seeg.png")
    assert len(pd.read_csv(one(root, "*-02_stability.tsv"), sep="\t")) == 1         # 10 minutes: one hour
    stats = pd.read_csv(one(root, "*-02_sleepstats.tsv"), sep="\t", keep_default_na=False)
    assert {"n_wake", "min_N2", "pct_REM", "onset", "latency_REM"} <= set(stats["measure"])
    path = one(root, "*-02_sleepstages.tsv")
    table = pd.read_csv(path, sep="\t", dtype={"run": str}, keep_default_na=False)
    with open(path.replace(".tsv", ".json"), encoding="utf-8") as f:
        sidecar = json.load(f)
    # the stages kept are those without the bad channels, unchanged; the scoring on every contact beside them
    assert table["stage_SEEG"].tolist() == before["stage_SEEG"].tolist()
    assert set(table["stage_SEEG_allchans"]) <= {0, 1, 2, 3, 4}
    every = sidecar["AllChannels"]["BipolarChannels"]
    assert set(sidecar["SleepSEEG"]["BipolarChannels"]) < set(every)
    assert {pair for pair in every if NOISY in pair.split("-") or DEAD in pair.split("-")}      # the bad contacts in
    assert not [pair for pair in sidecar["SleepSEEG"]["BipolarChannels"] if NOISY in pair.split("-")]
    assert float(sidecar["AllChannels"]["Agreement"]["SleepSEEG"]["Share"]) >= 0
    assert one(root, "*-02_confusion_allchans.png")


def _night_decision(root, number):
    """The table of decision `number` of step06 on the night, and its scoring method."""
    tsv = one(root, f"*_bipolar-01_bad_epochs-{number}.tsv")
    with open(tsv.replace(".tsv", ".json"), encoding="utf-8") as f:
        method = json.load(f)["ScoringMethod"]
    return pd.read_csv(tsv, sep="\t", keep_default_na=False), method


@pytest.fixture(scope="module")
def night_judged(night, tmp_path_factory):
    """A copy of the night with step06 run, then step03 run again without a window. Returns its root and
    the bad channels file as it was before step03 ran again.

    The bad channels already marked are the subject of a question in a window, which a server cannot
    open. There, a run again applies the settings anew: the automatic rejection is run again, its line
    added to the file - the earlier ones kept -, and with the same settings it finds the same channels."""
    root, cfg_dir = copy_study(night, tmp_path_factory.mktemp("night_judged"))
    run_step(STEP06, cfg_dir, str(root))
    before = open(one(root, "*_bad_channels.txt")).read()
    with pytest.MonkeyPatch.context() as env:
        env.delenv("DISPLAY", raising=False)
        env.delenv("WAYLAND_DISPLAY", raising=False)
        run_step(STEP03, cfg_dir, str(root))
    return root, before


def test_step06_judges_the_night_by_the_stages_of_step05_A_not_written_by_step05_B(night_judged):
    import mne

    root, _ = night_judged
    raw = mne.io.read_raw_fif(one(root, "*_bipolar-01_raw.fif"), verbose="error")
    assert not [d for d in raw.annotations.description if d.startswith("stage/")]
    assert "by the sleep scoring of step05_A" in open(one(root, "*step05_B.log")).read()
    table, method = _night_decision(root, "01")
    stages = pd.read_csv(one(root, "*_sleepstages.tsv"), sep="\t", keep_default_na=False)
    assert method == "sleepseeg" and table["stage"].tolist() == stages["stage_sleepseeg"].tolist()
    assert "\t file 01 \t" in open(one(root, "*_bipolar-01_bad_epochs.txt")).read()
    assert "scoring=sleepseeg, " in open(one(root, "*_bipolar-01_bad_epochs.txt")).read()
    assert one(root, "*_bipolar-01_epoch_measures.npz")
    # a night of one run has the figure of its IEDs per stage too, under the number of the decision
    assert one(root, "*_bipolar-01_ied_stages-01.png")
    assert "IEDs per minute, all channels, before the epochs rejected for them: wake" in open(
        one(root, "*step06.log")).read()


# step06 run with a screen, the user answering No (the last decision kept): nothing may be computed
KEEP_STEP06 = """
import os, runpy, sys
import functions
import functions.epochs_quality as quality
import functions.step06 as step06


def computed(*args, **kwargs):
    raise AssertionError('computed for a decision kept')


quality.can_show_windows = lambda: True
quality.ask_yes_no = lambda *args, **kwargs: False
functions.night_session_bounds = step06.night_session_bounds = computed
step06.night_measures = step06.bipolar_ieds = step06.propose_night_epochs = computed
runpy.run_path(os.path.join(sys.argv[2], 'step06_check_epochs_quality.py'), run_name='__main__')
"""


def test_step06_run_again_keeping_the_decision_computes_nothing_and_rewrites_nothing(night_judged, study_copy):
    root, cfg_dir = study_copy(night_judged[0])
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:     # the settings of cfg.py do not touch it
        f.write("\nbad_epochs_artefact_share = 0.99\n")
    keeping = os.path.join(cfg_dir, "keep_step06.py")
    with open(keeping, "w", encoding="utf-8") as f:
        f.write(KEEP_STEP06)
    table = one(root, "*_bipolar-01_bad_epochs-01.tsv")
    with open(table, "rb") as f:
        before = f.read()
    figure = os.path.getmtime(table.replace(".tsv", ".png"))
    proc = run_step(keeping, cfg_dir, str(root))
    assert "1 processed, 0 failed" in proc.stdout + proc.stderr
    with open(table, "rb") as f:
        assert f.read() == before
    assert os.path.getmtime(table.replace(".tsv", ".png")) == figure
    assert not glob.glob(str(root / "out" / "**" / "*_bipolar-01_bad_epochs-02.tsv"), recursive=True)
    with open(one(root, "*_bipolar-01_bad_epochs.txt"), encoding="utf-8") as f:
        assert "kept:" not in f.read()                      # no decision taken: no line


RESTORE_STEP06 = """
import os, runpy, sys
script = os.path.join(sys.argv[2], 'step06_check_epochs_quality.py')
sys.argv = ['step06', '--restore', '1', '--session', '1', '--yes']
runpy.run_path(script, run_name='__main__')
"""


def test_step06_other_settings_take_the_next_number_and_the_first_can_be_restored(night_judged, study_copy):
    root, cfg_dir = study_copy(night_judged[0])
    first = one(root, "*_bipolar-01_bad_epochs-01.tsv")
    with open(first, "rb") as f:
        before = f.read()
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nbad_epochs_artefact_share = 0.99\n")
    run_step(STEP06, cfg_dir, str(root))
    second = one(root, "*_bipolar-01_bad_epochs-02.tsv")
    log = one(root, "*_bipolar-01_bad_epochs.txt")
    with open(log, encoding="utf-8") as f:
        assert "\t file 02 \t" in f.read().splitlines()[-1]
    restoring = os.path.join(cfg_dir, "restore_step06.py")
    with open(restoring, "w", encoding="utf-8") as f:
        f.write(RESTORE_STEP06)
    proc = run_step(restoring, cfg_dir, str(root))
    assert "1 processed, 0 failed" in proc.stdout + proc.stderr
    with open(log, encoding="utf-8") as f:
        last = f.read().splitlines()[-1]
    assert "\t file 01 \t" in last and f"restored: {os.path.basename(first)} (entry 1)" in last
    with open(first, "rb") as f:
        assert f.read() == before                           # no table changed
    assert os.path.isfile(second)
    # the tracking table: the row of the decision restored again, not the settings of cfg.py
    rows = pd.read_csv(one(root, "preproc_tracking.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert list(rows["s06_decision"])[-3:] == ["01", "02", "01"]
    assert rows.iloc[-1]["s06_bad_epochs_artefact_share"] == rows.iloc[-3]["s06_bad_epochs_artefact_share"] != "0.99"
    assert rows.iloc[-1]["s06_cfg"] == rows.iloc[-3]["s06_cfg"] != rows.iloc[-2]["s06_cfg"]


def test_step03_runs_again_without_a_window_and_marks_the_bad_channels_again(night_judged):
    import ast

    def latest(text):
        return sorted(ast.literal_eval(text.splitlines()[-1].split("channels removed: ")[1].strip()))

    def of_run(text):
        """The run's own decisions: the decision over the session (check_session_quality) left out."""
        return [line for line in text.splitlines() if "method: session" not in line]

    root, before = night_judged
    after = open(one(root, "*_bad_channels.txt")).read()
    assert of_run(after)[:-1] == of_run(before) and "method: auto" in of_run(after)[-1]
    assert "method: session" in after.splitlines()[-1]   # the decision over the session, again last
    assert latest(after) == latest(before)
    assert "marking them again" in open(one(root, "*step03*.log")).read()


def test_the_tracking_table_holds_one_row_for_the_night(night_judged):
    # step03 ran twice with the same settings and the same bad channels: its date updated, no new row
    root, _ = night_judged
    table = pd.read_csv(one(root, "preproc_tracking.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert len(table) == 1, table
    row = table.iloc[0]
    assert all(row[f"{s}_date"] for s in ("s01", "s03", "s04", "s05a", "s05", "s06")) and "s02_date" not in table
    assert row["s05a_n_epochs"] == "19" and row["s05_night_set"] == "01"
    # the stages are those step06 judges the epochs by: its setting, no longer step05_B's
    assert row["s06_sleep_scoring_method"] == "'sleepseeg'" and "s05a_sleep_scoring_method" not in table
    assert "s05_sleep_scoring_method" not in table and "s05_sleep_stages" not in table
    assert {NOISY, DEAD} <= set(row["s03_bad_channels"].split(";"))
    assert row["s01_extreme_samples"] == "1" and row["s05_bands"]
    assert row["s05_baselines"] == (f"01: period run 01 {NIGHT_PERIOD[0]:g}-{NIGHT_PERIOD[1]:g} s (preproc_table);"
                                    f"02: sliding 120 s")


# ----------------------------------------------------------------------------- scored by an expert

EXPERT_STAGES = {"W": "wake", "MT": "unscored"}      # the expert's codes, as the table names them


@pytest.fixture(scope="module")
def expert_study(night, tmp_path_factory):
    """A night scored on the grid of an expert: epochs from the first sample (cfg.sleep_epoch_start = 0),
    the expert's scoring - one stage per line, a twentieth epoch no epoch of the pipeline matches -
    as the stage step05_B keeps. Step05_A run again on a copy of the night."""
    root, cfg_dir = copy_study(night, tmp_path_factory.mktemp("expert_study"))
    stages = ["W", "W", "N1", "N2", "N2", "N3", "N3", "REM", "REM", "MT"] * 2
    with open(root / "data" / SUBJECT / "ses-01" / "hypnogram.txt", "w") as f:
        f.write("\n".join(stages) + "\n")
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write(f"\nsleep_epoch_start = 0\nsleep_scoring_method = 'expert'\n"
                f"sleep_expert_file = {str(root / 'data') + os.sep!r} + '{{sub}}/ses-{{ses}}/hypnogram.txt'\n")
    run_step(STEP05_A, cfg_dir, str(root))
    return root, cfg_dir, stages


def test_step05_A_scores_the_grid_of_an_expert_and_brings_its_scoring_in(expert_study):
    root, _, stages = expert_study
    path = one(root, "*-02_sleepstages.tsv")
    table = pd.read_csv(path, sep="\t", dtype={"run": str}, keep_default_na=False, na_values=["n/a"])
    # 600 s: the epochs start with the recording and the last of the twenty has no signal after it
    assert len(table) == 19 and table["onset"].tolist() == [30.0 * i for i in range(19)]
    assert table["sample"].iloc[0] == 0 and table["datetime"].iloc[0].endswith("22:13:20.000")
    assert table["stage_expert"].tolist() == [EXPERT_STAGES.get(s, s) for s in stages[:19]]
    assert table["stage_expert"].iloc[9] == "unscored" and table["stability_SEEG_expert"].notna().all()
    assert set(table["stage_sleepseeg"]) <= {"wake", "N1", "N2", "N3", "REM"}      # every epoch, padded or not
    with open(path.replace(".tsv", ".json"), encoding="utf-8") as f:
        sidecar = json.load(f)
    assert "sleepseeg" in sidecar["Methods"] and sidecar["Methods"][-1] == "expert"     # YASA too, when installed
    assert sidecar["EpochStart"]["Rule"] == 0
    assert sidecar["Expert"]["Epochs"] == 20 and sidecar["Expert"]["EpochsMatched"] == 19
    assert sidecar["Expert"]["EpochsOnNoEpochOfThePipeline"] == 1
    assert 0 <= float(sidecar["Expert"]["Agreement"]["sleepseeg"]["Share"]) <= 1
    assert one(root, "*-02_hypnogram.png") and one(root, "*-02_donut_expert.png") and one(root, "*-02_confusion_expert.png")
    against_yasa = glob.glob(str(root / "out" / "**" / "*-02_confusion_expert_yasa.png"), recursive=True)
    assert len(against_yasa) == ("yasa" in sidecar["Methods"])                       # only when YASA ran
    log = open(one(root, "*step05_A.log"), encoding="utf-8").read()
    assert "padded with the mirror" in log and "matches 19 of 19 epochs" in log


def test_step06_takes_the_stage_of_the_method_cfg_says_and_another_one_is_another_decision(expert_study,
                                                                                           study_copy):
    root, cfg_dir = study_copy(expert_study[0])
    stages = expert_study[2]
    run_step(STEP06, cfg_dir, str(root))
    table, method = _night_decision(root, "01")
    assert method == "expert"
    assert table["stage"].tolist() == [EXPERT_STAGES.get(s, s) for s in stages[:19]]
    # the stages of SleepSEEG: step06 alone run again, a decision of its own beside the expert's
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nsleep_scoring_method = 'sleepseeg'\n")
    run_step(STEP06, cfg_dir, str(root))
    table, method = _night_decision(root, "02")
    sleep = pd.read_csv(one(root, "*-02_sleepstages.tsv"), sep="\t", keep_default_na=False)
    assert method == "sleepseeg" and table["stage"].tolist() == sleep["stage_sleepseeg"].tolist()
    assert _night_decision(root, "01")[1] == "expert"                 # the earlier one stays


def test_step05_A_stops_a_night_whose_expert_grid_is_not_that_of_the_pipeline(expert_study, study_copy):
    root, cfg_dir = study_copy(expert_study[0])
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nsleep_epoch_start = 'run'\n")
    with pytest.raises(AssertionError, match="starts where an epoch of the pipeline does"):
        run_step(STEP05_A, cfg_dir, str(root))


@pytest.fixture(scope="module")
def expert_only_study(night, tmp_path_factory):
    """A night scored by its expert only (cfg.automatic_scoring = False), its baseline period given by
    the preproc table: step05_A does not read the sEEG. The expert's epochs are of 20 s from 5 s - on
    no grid of the pipeline, cfg.sleep_epoch_start left as it is -, the last past the end of the run."""
    root, cfg_dir = copy_study(night, tmp_path_factory.mktemp("expert_only_study"))
    stages = ["W", "W", "N1", "N2", "N2", "N3", "N3", "REM", "REM", "MT"] * 3
    with open(root / "data" / SUBJECT / "ses-01" / "hypnogram.tsv", "w") as f:
        f.write("onset\tduration\tstage\n" + "".join(f"{5 + 20 * i}\t20\t{s}\n" for i, s in enumerate(stages)))
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write(f"\nautomatic_scoring = False\n"
                f"sleep_expert_file = {str(root / 'data') + os.sep!r} + '{{sub}}/ses-{{ses}}/hypnogram.tsv'\n")
    # the copy holds the figures of the night's own scoring (with YASA, its confusion matrix), set 01:
    # the scoring of the expert alone is another set, without them
    run_step(STEP05_A, cfg_dir, str(root))
    return root, cfg_dir, stages


def _sleep_table(root):
    path = one(root, "*-02_sleepstages.tsv")
    with open(path.replace(".tsv", ".json"), encoding="utf-8") as f:
        sidecar = json.load(f)
    return pd.read_csv(path, sep="\t", dtype={"run": str}, keep_default_na=False, na_values=["n/a"]), sidecar


def test_without_the_automatic_scoring_step05_A_writes_the_expert_and_the_stability_of_the_seeg(
        expert_only_study):
    root, _, stages = expert_only_study
    table, sidecar = _sleep_table(root)
    # its own epochs: 20 s from 5 s, the thirtieth (585-605 s) past the end of the 600 s run left out
    assert table["stage_expert"].tolist() == [EXPERT_STAGES.get(s, s) for s in stages[:29]]
    assert table["onset"].tolist() == [5.0 + 20 * i for i in range(29)] and set(table["duration"]) == {20.0}
    assert table["stage_sleepseeg"].isna().all() and table["stage_SEEG"].isna().all()
    assert table["stability_SEEG_expert"].notna().all()       # the sEEG read for its stability only
    assert sidecar["EpochStart"]["Rule"] == "expert" and sidecar["Expert"]["EpochsOnNoEpochOfThePipeline"] == 1
    assert sidecar["Methods"] == ["expert"] and sidecar["AutomaticScoring"] is False
    assert sidecar["SleepSEEG"] is None and sidecar["StabilityOfTheSEEG"]["BipolarChannels"]
    assert not [key for key in sidecar if key.startswith("Baseline")]
    assert one(root, "*-02_hypnogram.png") and one(root, "*-02_donut_expert.png")
    assert not glob.glob(str(root / "out" / "**" / "*-02_confusion*.png"), recursive=True)
    assert not glob.glob(str(root / "out" / "**" / "*-02_sleepseeg.npz"), recursive=True)     # no SleepSEEG


def test_without_the_automatic_scoring_step06_takes_the_epochs_and_stages_of_the_expert(expert_only_study,
                                                                                       study_copy):
    root, cfg_dir = study_copy(expert_only_study[0])
    stages = expert_only_study[2]
    run_step(STEP06, cfg_dir, str(root))
    table, method = _night_decision(root, "01")
    assert method == "expert" and set(table["duration"]) == {20.0}
    assert table["stage"].tolist() == [EXPERT_STAGES.get(s, s) for s in stages[:29]]
    assert table["onset"].tolist() == [5.0 + 20 * i for i in range(29)]




# A stand-in for yasa, put beside cfg.py (first on the path of a step): the scoring of step05_A runs with
# YASA where yasa is not installed, the same everywhere, and each call of its staging is counted
YASA_STAND_IN = '''
import os
import numpy as np
import pandas as pd
__version__ = "stand-in"


class SleepStaging:
    def __init__(self, raw, eeg_name, eog_name=None, emg_name=None, metadata=None):
        self.n = int(raw.n_times / raw.info["sfreq"] // 30)
        with open(os.path.join(os.path.dirname(__file__), "yasa_calls.txt"), "a") as f:
            f.write(f"{self.n} {eog_name} {emg_name}\\n")

    def predict(self):
        return np.array(["W", "N2"])[np.arange(self.n) % 2]

    def predict_proba(self):
        return pd.DataFrame({"W": np.full(self.n, 0.8), "N2": np.full(self.n, 0.2)})
'''


def test_step05_A_gives_yasa_the_night_in_one_call_and_each_run_alone_when_asked(night, study_copy):
    root, cfg_dir = study_copy(night)
    with open(os.path.join(cfg_dir, "yasa.py"), "w") as f:
        f.write(YASA_STAND_IN)

    def scored(number):
        path = one(root, f"*-{number}_sleepstages.tsv")
        table = pd.read_csv(path, sep="\t", dtype={"run": str}, keep_default_na=False, na_values=["n/a"])
        with open(path.replace(".tsv", ".json"), encoding="utf-8") as f:
            sidecar = json.load(f)
        with open(os.path.join(cfg_dir, "yasa_calls.txt")) as f:
            calls = f.read().split("\n")[:-1]
        os.remove(os.path.join(cfg_dir, "yasa_calls.txt"))
        return table, sidecar, calls, open(one(root, "*step05_A.log"), encoding="utf-8").read()

    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nsleepseeg_set = 'new'\n")          # SleepSEEG scored again, not taken from set 01
    run_step(STEP05_A, cfg_dir, str(root))
    table, sidecar, calls, log = scored("01")          # the settings of set 01: written again, no other set
    assert not glob.glob(str(root / "out" / "**" / "*-02_sleepstages.tsv"), recursive=True)
    assert "set of the sleep stages 01 was made with the same settings" in log.lower()
    assert "cfg.sleepseeg_set = 'new': SleepSEEG scores the night" in log and "FromSet" not in sidecar["SleepSEEG"]
    # the whole night in one call, cut to its epochs: as many as SleepSEEG scored, none left unscored
    assert sidecar["YASA"]["Scope"]["Value"] == "night" and "yasa" in sidecar["Methods"]
    assert len(calls) == 1 and int(calls[0].split()[0]) == len(table)
    assert table["stage_PSG"].tolist() == [0, 2] * (len(table) // 2) + [0] * (len(table) % 2)
    assert "of the night together (cfg.yasa_scope = 'night')" in log

    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nyasa_scope = 'run'\nsleepseeg_set = None\n")
    run_step(STEP05_A, cfg_dir, str(root))
    again, sidecar, calls, log = scored("02")          # another setting of YASA: set 02
    assert sidecar["YASA"]["Scope"]["Value"] == "run" and len(calls) == 1      # one run in this night
    assert again["stage_PSG"].tolist() == table["stage_PSG"].tolist()
    # SleepSEEG of set 01, the sEEG not read again: its stages and the stability of the sEEG the same
    assert sidecar["SleepSEEG"]["FromSet"] == "01" and "SleepSEEG taken from set 01" in log
    assert not glob.glob(str(root / "out" / "**" / "*-02_sleepseeg.npz"), recursive=True)
    for column in ("stage_SEEG", "probStage_SEEG", "post_SEEG_wake", "stability_SEEG_sleepseeg", "stability_SEEG_yasa"):
        assert again[column].tolist() == pytest.approx(table[column].tolist(), nan_ok=True), column
    sets = pd.read_csv(one(root, "*_sleepstages_sets.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert sets["sleepseeg_from"].tolist() == ["01", "01"] and sets["yasa_scope"].tolist() == ["night", "run"]
    # step05_B and step06 read the last set, or that of cfg.sleep_scoring_set (tests/test_sleep_sets.py)
    assert "the run scored on its own (cfg.yasa_scope = 'run')" in log
