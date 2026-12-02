# A first run

Install the `seegma` environment first ([install.md](install.md)), and run every command from the
root of the clone with the environment active.

<!-- site:skip -->

On the lab servers, use the shared installation instead
([server.md](server.md#the-shared-seegma-installation)): `/opt/seegma` is then the clone.

<!-- /site:skip -->

| you have | start with |
|---|---|
| nothing yet | [a task recording](#a-task-recording), on the synthetic patient of the workshop |
| a sleep night | [a sleep night](#a-sleep-night) |
| a CT and a T1 | [a first localisation](#a-first-localisation) |
| epochs, or no data at all | [a first group analysis](#a-first-group-analysis) |

With your own data, the order is localisation, preprocessing (which reads the anatomy file), then
analysis.

## A task recording

The workshop's synthetic patient runs through the whole pipeline in under a minute: ten minutes of
recording, 80 trials, two sEEG electrodes, with a noisy contact, a dead one, movement artefacts and
interictal-like discharges to find.

```bash
python tutorial/make_workshop_study.py ~/seegma_ws        # the recording, its table, its cfg.py
CFG=~/seegma_ws/cfg/cfg.py
python preprocessing/check_config.py --config $CFG        # 0 error(s), 0 warning(s)
python preprocessing/step01_clean_and_export_edf.py --config $CFG
python preprocessing/step02_get_and_analyze_triggers.py --config $CFG
python preprocessing/step03_check_channels_quality.py --config $CFG
python preprocessing/step04_create_bids_dataset.py --config $CFG
python preprocessing/step05_B_referencing_filtering.py --config $CFG
python preprocessing/step06_check_epochs_quality.py --config $CFG
```

`seegma-preproc run --config $CFG --steps all` does the same in one command. step03 and step06 open
a viewer and wait until you close it; `export MPLBACKEND=Agg` first skips the windows and keeps the
automatic decisions. Run that way on 2026-11-19 (`dev`, 1c39c4f), every step ended without an
error, step03 rejected `B05` and `B07`, and step06 rejected 32 of the 80 epochs.

The outputs are in `~/seegma_ws/out/smoke_bids/derivatives/ieeg_preproc/sub-01/ses-01/ieeg/` (bad
channels `*_bad_channels.tsv`, band epochs `*-epo.fif`, bad epochs `*_bad_epochs-01.tsv`, clean
epochs `*_clean-01-epo.fif`), the step logs one folder up. Hands-on 1 of the
[workshop](../tutorial/README.md) says what to look for; it copies the configuration to
`preprocessing/cfg.py` instead of passing `--config`.

For your own recording, fill in `cfg.py` and the preproc table, then run `check_config.py`
([setting up a study](preprocessing/README.md#setting-up-a-study)).

## A sleep night

A night skips step02: step01, step03, step04, step05_A, step05_B, step06. This configuration loads
without an error (paths and channel names are examples):

```python
data_path = r"/data/mystudy/"            # one folder per subject: <data_path>/<CHU_ID>/ses-XX/
dest_dir = r"/data/mystudy/output/"      # everything the steps write
preproc_table = data_path + "preproc_table.csv"
study = 'mystudy'
task = 'sleep'
line_freq = 50
channel_naming = 'plain'                 # the convention of the recording site (template_cfg.py)
dict_chans = {'eeg': ['Cz'], 'eog': ['*EOG*']}   # the scalp EEG and EOG to keep; other non-contacts are dropped
yasa_eeg = 'Cz'                          # the scalp EEG YASA scores; or sleep_scoring_method = 'sleepseeg'
```

Starting from `template_cfg.py` instead, delete its two TASK sections: their `baseline` is a
task's, and a night refuses it. The defaults of a night:

| default | what follows | to change it |
|---|---|---|
| `baseline = 'last_wake'` | step05_B finds the baseline in the last wake before sleep, from the stages of step05_A: run step05_A first, or step05_B stops. The `baseline` column of the preproc table is not read | `baseline = 'period'` reads that column |
| `sleep_scoring_method = 'both'` | step05_A needs YASA, and so the scalp EEG named by `yasa_eeg`: it stops when none is named (`check_config.py` warns of it) | `sleep_scoring_method = 'sleepseeg'` |
| `detect_ied_chans = True` | step03 detects the IEDs of every contact with AiED: hours per night on one core, so set `n_jobs`; step06 then reuses that detection | `detect_ied_chans = False` and `reject_ied_chans = False`: step06 detects them itself |
| `visual_inspection = False` | no viewer opens; the automatic decisions of step03 and step06 stand | `True`, where a window can be shown |

This step order runs without an error on the test suite's synthetic night (`make_study` in
`tests/pipeline_data.py`: SleepSEEG alone, `baseline = 'period'`, no IED detection in step03). The
defaults in the table were checked by loading the configuration above, not on a night.

What each step writes and what to check: [preprocessing](preprocessing/README.md).

<!-- site:skip -->

A night is long: run it on a lab server ([server_jobs.md](server_jobs.md#the-long-steps)).

<!-- /site:skip -->

## A first localisation

The localisation turns a post-implant CT and a pre-implant T1 into a patient's anatomy file. It
needs FreeSurfer 8 (Linux, macOS or Ubuntu under WSL:
[install.md](install.md#freesurfer-for-the-localisation)) and one folder per patient with the CT,
the T1 and the naming reference of the electrodes.

1. Copy `localisation/template_cfg_anatomy.py` to `localisation/cfg_anatomy.py` and set
   `data_path`, `subjects`, `output_dir` and `electrode_models` (your centre's catalogue, in
   `localisation/electrode_models/`).
2. Run `localisation/generate_anatomy_file.py` cell by cell with the template's `steps`: a few
   minutes, up to the names and the QC report.
3. Check the QC report, `<output_dir>/<subject>/qc/index.html`.
4. Run the rest with `steps = []` (steps already done are skipped). `recon_all` takes 1-3 h per
   subject and can run on a server. Put the result, `<subject>_anat.csv`, in the `anat_file` column
   of the preproc table.

Not run for this page: it needs a patient's images and FreeSurfer. Details, and what to do without a
naming reference: [localisation](localisation/README.md); the contacts in a browser:
[the viewer](localisation/viewer.md).

## A first group analysis

The tutorial analyses a synthetic cohort with a known answer, from raw traces to a group result, in
a few seconds:

```bash
python docs/analysis/tutorial.py
```

Read it with [the tutorial](analysis/tutorial.md), then [decisions](analysis/decisions.md) to
choose a baseline, test and correction. From the preprocessing outputs,
[from the pipeline to a contrast](analysis/from_pipeline.md) goes from the clean epochs of step06
(`seegma.io.load_epochs`) to a group test, on six synthetic patients
(`python docs/analysis/from_pipeline.py`).
