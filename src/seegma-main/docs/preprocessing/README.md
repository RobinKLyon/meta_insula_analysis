# Preprocessing

The preprocessing turns each raw recording into an iEEG-BIDS dataset, then into bipolar band
envelopes and clean epochs. It is a series of numbered scripts in `preprocessing/`, each run over
every recording of a study. Everything specific to a study is set in one file,
`preprocessing/cfg.py`.

| step | script | runs on | does |
|---|---|---|---|
| [01](#step01-clean-and-export-to-edf) | `step01_clean_and_export_edf.py` | all | selects, renames and cleans the channels; writes an EDF copy |
| [02](#step02-triggers-and-behaviour-task) | `step02_get_and_analyze_triggers.py` | task | reads the triggers, groups them into trials, matches them to the behavioural file |
| [03](#step03-channel-quality) | `step03_check_channels_quality.py` | all | marks bad channels, automatically then by eye |
| [04](#step04-bids-dataset) | `step04_create_bids_dataset.py` | all | writes the iEEG-BIDS dataset |
| [05_A](#step05_a-sleep-stages) | `step05_A_score_sleep_stages.py` | sleep | scores the sleep stages (SleepSEEG, YASA) |
| [05_B](#step05_b-bipolar-montage-band-envelopes-and-epochs) | `step05_B_referencing_filtering.py` | all | bipolar montage and band envelopes; epochs for a task, continuous for a night |
| [06](#step06-bad-epochs) | `step06_check_epochs_quality.py` | all | proposes bad epochs and lets you review them |

- Task: 01 → 02 → 03 → 04 → 05_B → 06
- Sleep night: 01 → 03 → 04 → 05_A → 05_B → 06
- Task recorded during sleep (`sleep_task = True`): as a task, with 05_A before 05_B

To pseudonymise the raw data before step01, use [seegma-intake](intake.md).

Each step writes a log per run and adds its columns to the [tracking table](#tracking-table). When
a recording fails, the step logs the error, moves on to the next one, lists the failures at the end
and exits with status 1. step05_A and step05_B process the runs of a night together, so a failure
there stops the whole night. When a step stops, read its log first.

How each step computes its results: [technical_details.md](technical_details.md). Every setting
and its default: [settings.md](settings.md). Fixed constants of the methods:
[constants.md](constants.md).

## Setting up a study

### Data organization

```
<data_path>/
├── preproc_table.csv
└── <CHU_ID>/
    ├── <anatomy file>          one per subject
    ├── ses-01/
    │   ├── <recording(s)>      .TRC, .dat, .edf, .vhdr, .fif, or a Neuralynx folder
    │   ├── <behavioural file>  task only
    │   └── behav/              per-block logs, when the task writes one per block
    └── ses-02/ ...
```

The steps only read `data_path`, which can be read-only (the lab vault mounted on a server, for
instance). They write everything to `dest_dir`:

```
<dest_dir>/
├── sub-XX/
│   ├── sub-XX_electrode_names.csv   electrode names (step01)
│   └── ses-01/<run>.edf             EDF copy of each run (step01)
└── <study>_bids/                    BIDS dataset (step04)
    └── derivatives/<pipeline>/sub-XX/ses-XX/
        ├── ieeg/                    outputs of the steps, written "derivatives/ieeg/" below
        └── beh/                     behavioural outputs of step02
```

Outputs name each subject by its `patient_number` (`sub-12`) and each run by its BIDS name; the
preproc table is the only link to the `CHU_ID`. Logs, saved configurations and the tracking table
follow the same rule. Give each study its own `dest_dir`: subject numbers are unique only within one
preproc table, and a step stops if `dest_dir` already holds another study's subjects.

Each subject needs an anatomy file, made by the [localisation](../localisation/README.md). Its
position column must agree with `coord_space` in `cfg.py`
([details](../localisation/README.md#using-the-file-in-the-preprocessing)).

### Preproc table

`cfg.preproc_table` (template in `preprocessing/data/`) has one row per session, or one row per run
when a session holds several recordings of the task ([special cases](#special-cases)).

| column | |
|---|---|
| `CHU_ID` | the subject's folder in `data_path` |
| `patient_number` | BIDS subject number (`1` → `sub-01`) |
| `session` | `1` → `ses-01` |
| `run` (optional) | `1` → `run-01`; by default, the order of the rows within the session |
| `ieeg_file` | the recording; empty: every recording in the session folder, each a run ([runs of a session](#runs-of-a-session)) |
| `anat_file` | the anatomy file, in the subject's folder, or its full path |
| `recording_anat_file` (optional) | contact positions under the recording's electrode names, to pair names by position ([electrode names](#electrode-names)) |
| `channel_map_file` (optional) | for channels named after amplifier inputs (`C1` … `C256`): a table with columns `input` and `contact` |
| `behav_file` | the behavioural file (task), one per session or per run |
| `ieeg_reference` | the recording reference (`z12`, `left mastoid`); required by BIDS |
| `age`, `sex`, `hand` (optional) | written to `participants.tsv`; YASA uses `age` and `sex` |
| `baseline` (optional) | night with `baseline = 'period'` only: the baseline period, in s from the start of its run (`2: 3600-3900`; pieces separated by `;`) |

### Configuration: cfg.py

Copy `preprocessing/template_cfg.py` to `preprocessing/cfg.py` and fill in its first section: the
paths, `study`, `task`, `line_freq`, `channel_naming` and `dict_chans` (the channels to keep that are
not contacts; anything else is dropped). For a task, fill in the second section too. For a sleep
night, delete the two TASK sections and set `yasa_eeg` unless `sleep_scoring_method = 'sleepseeg'`.
Every other setting has a default that suits most studies; [settings.md](settings.md) lists them all,
with the steps that read them. A minimal night configuration is in
[A first run](../first_run.md#a-sleep-night).

### check_config.py

Run `python check_config.py` (or `seegma-preproc check`) before any long run. It reads `cfg.py`, the
preproc table and the headers of the recordings, not their signal, so it takes seconds and writes
nothing. It reports invalid, missing or unused settings, problems in the preproc table, missing
files, and the columns `events.tsv` will hold, then lists the recordings selected. It exits with
status 1 on any error.

## Running the steps

Run a step from VS Code (cell by cell, or F5), from a terminal in `preprocessing/`
(`python step01_clean_and_export_edf.py`), or with `seegma-preproc`, which runs the same scripts,
each in its own process, in pipeline order, and stops at the first failure:

```bash
seegma-preproc steps  --config cfg_brno.py                 # the steps this configuration needs
seegma-preproc check  --config cfg_brno.py                 # check_config.py
seegma-preproc run    --config cfg_brno.py --steps all     # every step it needs, in order
seegma-preproc run    --config cfg_brno.py --steps 03 04 05_B 06
seegma-preproc run    --config cfg_night.py --steps 03 06 --runs 01,03
seegma-preproc status --config cfg_brno.py                 # date of each step for each run
seegma-preproc report --config cfg_brno.py                 # a page per recording, and the index
```

`--runs` applies to step03 and step06 only, and `--dry-run` prints the commands without running
them. `--host big-volta` runs the steps on a server over ssh, with the shared installation there
([server_jobs.md](../server_jobs.md#from-your-pc-seegma-preproc-on-a-server)). `seegma-preproc web`
offers the same commands as a page at `http://127.0.0.1:8765`.

### Several configurations for one task

Keep one configuration file per condition in `preprocessing/` (`cfg_brno.py`, `cfg_night.py`; files
starting with `cfg` are ignored by git). A step uses the file given with `--config`, else the one in
the environment variable `SEEGMA_CFG`, else `preprocessing/cfg.py`. The log names the file used.

In VS Code, this entry of `.vscode/launch.json` asks which file to use when you press F5:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python: current file, configuration of your choice (external terminal)",
            "type": "debugpy",
            "request": "launch",
            "program": "${file}",
            "console": "externalTerminal",
            "args": ["--config", "${input:cfg}"]
        }
    ],
    "inputs": [
        {
            "id": "cfg",
            "type": "pickString",
            "description": "Configuration file (in preprocessing/)",
            "options": ["cfg.py", "cfg_brno.py", "cfg_grenoble_continuous.py"],
            "default": "cfg.py"
        }
    ]
}
```

A second entry with `"program": "${workspaceFolder}/preprocessing/step06_check_epochs_quality.py"`
and `"args": ["--config", "${input:cfg}", "--decisions"]` opens the
[step06 decisions menu](#earlier-decisions) from F5.

### Steps that open a window

| step | window | on a server (no screen) |
|---|---|---|
| step01 | electrode names (`anat_name_matching = 'interactive'`), crop (`crop_manually`) | set `anat_name_matching = 'file'` and `crop_manually = False` |
| step02 | trigger corrections (`trigger_corrections = 'interactive'`) | corrections are read from their table |
| step03, step06 | "mark again?" question and review viewer | the automatic decision is applied |
| step05_B | `check_baseline`, `sleep_stages_display` | set them to `False` |

## step01: clean and export to EDF

Reads each recording and the subject's anatomy file.

### Main actions

For each recording:

1. Crop it, with `crop_manually = True`. The choice is saved in `*_crop.csv` and reused.
2. Keep the contacts of the anatomy file and the channels declared in `dict_chans` or `stim_chans`.
   Electrode names that differ between the recording and the anatomy file are paired by step01 and
   validated by you, once per subject ([electrode names](#electrode-names)). A subject's data is not
   copied until its names are settled.
3. Rename each contact after the anatomy file (`LTP3` → `LTPOcc03`), with its number written as
   `channel_naming` says (`PUL6` → `PUL06`). Other channels only lose their reference (`MG-G2` →
   `MG`).
4. Interpolate NaNs and samples above `thresh_extremes`. A channel with too few valid samples in a
   chunk is set to 0 there instead, reported, and marked bad by step04.
5. Down-sample to `down_freq`.
6. Write the EDF copy.

The signal is processed in chunks sized to the available memory, so a 35 GB night runs like a short
task. A recording whose EDF copy exists is skipped: delete the copy to make it again.

### Outputs

- `<dest_dir>/sub-XX/ses-XX/<run>.edf`, the EDF copy, `<run>` being
  `sub-XX_ses-XX_task-<task>_acq-<acq>_run-XX`
- `<dest_dir>/sub-XX/sub-XX_electrode_names.csv` and its figure, when names differ
- in `derivatives/ieeg/`: `*_nans.csv`, `*_extreme-values.csv` and `*_summary.csv` (samples
  interpolated or set to 0, per channel), `*_crop.csv`, and `<session>_runs.tsv` for a session of
  several recordings

### User guidelines

<a id="electrode-names"></a>**Electrode names**

- `anat_name_matching = 'interactive'` (default): in the window, click a proposed pair once to
  refuse it (red), twice to refuse it and ignore both electrodes (grey), a third time to accept it
  again. To pair two electrodes yourself, click their `[pair]` boxes one after the other. Validate
  with `Done`.
- `anat_name_matching = 'file'`: write `yes`, `no` or `ignored` in the `validated` column of
  `sub-XX_electrode_names.csv`, then run step01 again. `ignored` on a pair refuses it and removes
  both electrodes from further proposals; after `no`, they can be proposed in other pairs.
- Check the contact counts of each pair: 10 recorded contacts against 12 in the anatomy file may be
  the same electrode with unrecorded contacts, or another electrode. Contacts recorded beyond those
  the anatomy file describes are dropped (`SAME NAME, MORE CONTACTS RECORDED` on the figure).
- When the recording and the anatomy file use unrelated names, give the contact positions under the
  recording's names in `recording_anat_file`: pairs are then proposed from the positions.
- When channels are named after amplifier inputs (`C1` … `C256`), give `channel_map_file`. Unlisted
  inputs keep their name and appear as an electrode `C`, to ignore.

**Manual crop** (`crop_manually = True`): in the MNE window, press `a`, add an annotation (`TASK`,
say) and drag over the period to keep, then close the window.

## step02: triggers and behaviour (task)

Reads the EDF copy and the behavioural file.

### Main actions

For each recording:

1. Read the events from the EDF annotations and, with `stim_chans`, from the stimulus channels.
2. Group them into trials and check each trial against `correct_sequence`.
3. Match the trials to those of the behavioural file.
4. Propose corrections: add missing triggers, remove triggers with no behavioural trial.
5. Give each event its behavioural trial and a status.
6. Check the intervals between trigger types against `expected_intervals`. With
   `analyze_events_timings`, also measure the delays between event types.

### Outputs

- `derivatives/ieeg/*_events_<trig_epochs>.csv`: every event with its trial and status, read by
  step03 and step04
- `derivatives/beh/`: `*_derivative-beh.csv` (the behavioural trials kept), `*_cmp_triggers_*`
  (the matching with the behaviour, problems listed in `*_issues.txt`), `*_trigger_corrections.csv`
- `derivatives/ieeg/*_trigger_intervals.tsv` and, with `analyze_events_timings`, the delay tables
  and figures

### User guidelines

- `trigger_corrections = 'interactive'`: every proposed correction starts refused; click those to
  accept.
- `trigger_corrections = 'file'`: write `yes` or `no` in the `apply` column of
  `*_trigger_corrections.csv`, then run step02 again.

Decisions are applied again at every run; write `no` to undo one. When no trial is matched, read
`*_issues.txt` first ([statuses and matching](technical_details.md#step02-triggers-and-behaviour-task)).

## step03: channel quality

Reads the EDF copy and, for a task, the events of step02.

### Main actions

For each recording:

1. Type each channel from its name: sEEG, ECoG, EEG, EOG, ECG... Contacts are always judged, scalp
   EEG only with `reject_eeg`, EOG only with `reject_eog`.
2. For a task, crop the signal to the experimental blocks.
3. Mark bad channels automatically, chunk by chunk, each type by its own criteria
   ([how](technical_details.md#automatic-marking); thresholds in [constants.md](constants.md)).
4. With `detect_ied_chans` (default), detect interictal discharges (IEDs) on each contact with AiED.
   With `reject_ied_chans` (default), a contact with `ied_chans_rate` (20) or more IEDs per minute is
   proposed bad. AiED takes hours for a night of 100 contacts on one core: set `n_jobs`.

Once every run of the session is checked:

5. Combine the runs: the union of their bad channels, the spectrum over the session, and for each
   scalp channel the share of the session it is bad over (bad for the session above
   `scalp_bad_fraction`).
6. With `visual_inspection`, open the whole session for review.

### Outputs

In `derivatives/ieeg/`:

- `*_bad_channels.txt`: one line per decision; step04 uses the last one
- `*_bad_channels.tsv`: for each channel and chunk, whether it was proposed, why (`reason`: `hf
  noise`, `dead`, `loud`, `ied`, or `visual`), the final decision (`bad`) and, with
  `detect_ied_chans`, its IEDs per minute (`ied_per_min`)
- `<session>_bad_channels_session.txt`: the bad channels of each run and their union, removed from
  every run by step05_B
- `<session>_PSD_session.png`: the spectrum of the remaining channels over the session. A channel
  abnormal over the session but under the thresholds in each run stands out here
- the measures of the scalp channels (`*_scalp_*.tsv`) and the IEDs of the contacts
  (`*_ied-<tag>_*_contacts.tsv`, reused by step06; `<session>_ied-<tag>_contacts.png`)

### User guidelines

- **Visual inspection** (`visual_inspection = True`, the default for a task): the browser shows the
  whole session, its runs one after the other (a blue line at the start of each), the channels bad
  for the session in grey. Click a channel to mark or unmark it; closing the window saves the
  decision for every run. The panel under the signals shows where each channel was found bad (hover
  for the reason, click to jump there). With EOG, the scalp channels open first, in their own window.
- **Mark again?** When the session already has bad channels, a window asks whether to mark them
  again. **No** keeps them and goes straight to the inspection. Without a screen, the channels are
  marked again and the automatic decision stands.
- **One run**: `--runs 03` checks run 03 only; the session files are rebuilt from every run.
- **IED rate**: no rate is standard. Look at `ied_per_min` and at the session figure before
  settling `ied_chans_rate`, then run step03 again: the IEDs are read back, not detected again.

## step04: BIDS dataset

Writes each run to the iEEG-BIDS dataset in `<dest_dir>/<study>_bids/` with mne-bids, then
completes what mne-bids leaves out. It reads the EDF copy and its reports, the header of the
recording (amplifier filters, else `hardware_filters`), the anatomy file, the bad channels of
step03, the events of step02 and the preproc table.

- `channels.tsv`: bad channels in `status`; the reason, and any interpolation by step01, in
  `status_description`
- `electrodes.tsv` and `coordsystem.json`: contact positions, in `coord_space`
- `events.tsv`: each event with its behavioural trial, status and duration
- `ieeg.json`, `scans.tsv`, `participants.tsv`, `dataset_description.json`

When the BIDS validator is installed, step04 runs it on the dataset and writes its report to
`derivatives/<pipeline>/bids_validator.txt`. Every field and its source:
[technical details](technical_details.md#what-step04-writes). step04 needs nothing from you.

## step05_A: sleep stages

Scores the sleep stage of each 30 s epoch of a night with SleepSEEG (sEEG) and, when `yasa_eeg`
names a scalp EEG channel, YASA. The runs of a night are scored together. An expert's scoring can be
compared with them, or used instead (`automatic_scoring = False`).

### Main actions

For each night:

1. Remove the channels bad in any run.
2. Notch the line noise, resample to 256 Hz and cut into 30 s epochs.
3. Score each epoch with SleepSEEG and YASA, or read the expert's scoring.
4. Measure how stable the sEEG is in each epoch; step05_B uses it to find the night's baseline.

### Outputs

In `derivatives/sleep_scoring/sub-XX/ses-XX/`, one numbered set per run of the step with other
settings (`<session>-NN_*`, the earlier sets kept;
[details](technical_details.md#the-sets-of-the-sleep-stages)):

- `ieeg/<session>-NN_sleepstages.tsv`: one row per epoch, with its run, onset and the stage given by
  each method (`stage_sleepseeg`, `stage_yasa`, `stage_expert`, and `stage_both` where SleepSEEG and
  YASA agree). The `.json` sidecar describes every column and gives the agreement between methods
  (Cohen's kappa).
- `ieeg/<session>_sleepstages_sets.tsv`: the settings of each set, and the set its SleepSEEG comes
  from
- `ieeg/<session>-NN_sleepstats.tsv`: time in each stage, sleep onset, and N2 and REM latencies, per
  method
- `figures/`: hypnograms, stage proportions, SleepSEEG against YASA, spectra per stage, and controls
  of the scoring ([what they show](technical_details.md#the-controls-of-the-scoring))

### User guidelines

- Check the hypnogram and the agreement between methods. A REM latency of a few minutes, or a
  scalp spectrum that does not fit its stage, points to a scoring to check.
- **Long wake before sleep**: SleepSEEG normalises its features over the night, so a long evening
  wake can be scored as sleep. Give the runs of the night proper, `sleep_night_runs =
  {'<CHU_ID>': {1: (5, 13)}}` (runs 5 to 13 of session 1): the features are normalised over those
  runs only, and every run is still scored. Check that the runs left out come out awake.
- **Expert's scoring**: put each night's file where `sleep_expert_file` says
  ([format](technical_details.md#comparison-with-an-experts-scoring)). With `automatic_scoring =
  True` (default), it is compared with each method; set `sleep_epoch_start` to the onset of the
  expert's first epoch so that the epochs line up. With `automatic_scoring = False`, it is the only
  scoring, and its epochs are used as they are.
- `sleep_scoring_method` (`'both'`, `'sleepseeg'`, `'yasa'` or `'expert'`) chooses the stages the
  later steps use ([changing it](#sleep-stages-kept)).
- **Trying other YASA settings**: change them and run step05_A again. A new set is written beside
  the earlier ones, with SleepSEEG taken from the last set that scored it with the same settings, so
  the sEEG is not read again (`sleepseeg_set = 'new'` scores it again). step05_B and step06 read the
  last set; `sleep_scoring_set = 2` makes them read set 02.

## step05_B: bipolar montage, band envelopes and epochs

For each session, builds the bipolar montage and the band envelopes. For a task, the envelopes are
cut into epochs around the triggers; for a night, they stay continuous. Reads the BIDS dataset
(signal, bad channels, events) and, for a night or a task recorded during sleep, the stages of
step05_A.

### Main actions

1. Remove from every run the channels bad in any run.
2. Notch the line noise and build the montage: bipolar for sEEG. For an ECoG grid
   (`ecog_electrodes`), `reference` says which; `{'ecog': 'car'}` is the common average, without
   the contacts listed in `car_exclude`.
3. For each band of `freqs`, compute the Hilbert envelope of each sub-band and down-sample it to
   `envelope_down_freq` (128 Hz). For a task, cut it into epochs, normalise each epoch to its
   baseline (`baseline_mode`, by default dB minus the mean of the baseline) and average the
   sub-bands. For a night, convert it to dB and subtract its mean over the night's baseline period.

### Outputs

In `derivatives/ieeg/`:

| file | |
|---|---|
| `<run>_epochs_<trig_epochs>-NN_raw-epo.fif` (task), `<run>_bipolar-SS_raw.fif` (night) | bipolar signal, at the rate of the BIDS dataset |
| `<run>_epochs_<trig_epochs>-NN_band-<low>-<high>Hz_<mode>-epo.fif` (task) | envelope epochs, one file per band and normalisation, with a `.json` sidecar |
| `<run>_bipolar-SS_band-<low>-<high>Hz_db-baseline<NN>_raw.fif` (night) | continuous envelope, one file per band and baseline |
| `*_sets.tsv`, `<session>_baselines.tsv` | the settings of each set; the baselines of the night |

`NN` (task) and `SS` (night) number the set. Running step05_B again with the same settings rewrites
that set; changing any setting writes a new set beside the old ones. Delete the sets you will not
use: they are large. step06 and the analysis (`seegma.io.load_epochs`, `load_night_epochs`) use the
last complete set by default.

FIF files larger than 2 GB are split into `<name>.fif`, `<name>-1.fif`, `<name>-2.fif`... Keep the
parts together under their names; reading `<name>.fif` loads them all.

### User guidelines

- <a id="baseline-of-a-night"></a>**Baseline of a night**. With `baseline = 'last_wake'` (default),
  step05_B takes the most stable 2 min (`baseline_dur`) of wake in the 10 min before sleep onset
  ([how](technical_details.md#the-baseline-period-of-a-night)); a night without such a stretch is
  skipped. `check_baseline = True` shows the period before computing, and a `baseline` annotation
  drawn there replaces it. With `baseline = 'period'`, give the period in the preproc table;
  step05_B suggests one in its log, and `sleep_stages_display = 'hypnogram'` shows each run with its
  stages.
- <a id="sleep-stages-kept"></a>**Changing the sleep stages used**. After changing
  `sleep_scoring_method`, run step06 again. For a night with `baseline = 'last_wake'`, run step05_B
  again first: its baseline was found on the earlier stages. A task recorded during sleep needs only
  step06.
- **Disk space of a night**: 9 hours with 4 bands and 2 baselines take about 30 GB of temporary
  files and 30 GB of outputs. step05_B checks the free space before starting. List only the bands
  you need in `freqs`; they can also be computed a few at a time.
- **Continuous envelopes of a task recording**: use a second configuration with the same `study`
  and no triggers (no `original_mapping`, no `trig_epochs`), and run only step05_B with it.

## step06: bad epochs

Proposes bad epochs, lets you review them, and writes the decision. For a task, the epochs are those
of step05_B; for a night, the 30 s epochs of the sleep scoring. step06 works on the last set of
step05_B.

### Main actions

1. Over the whole session (every run, even with `--runs`), compute each channel's artefact bounds
   from the peak amplitude of its epochs (median and robust SD), per stage for a night or a task
   recorded during sleep. For a task, the channels that respond to the task do not vote.
2. For each run, propose an epoch as bad:
   - for an artefact, when at least `bad_epochs_artefact_share` of the channels are out of bounds
     (for a night, during at least `bad_epochs_min_artefact` s, in 1 s windows). A stage with fewer
     than 10 epochs in the session is not judged;
   - for IEDs, when at least `bad_epochs_ied_share` of the channels hold one. The IEDs are detected
     with AiED on the common average, or taken from step03 when it detected them.
3. Open the viewer, the proposed epochs already rejected, for you to review.
4. Write the decision. For a task, also write each epochs file of step05_B without the rejected
   epochs, so that all files keep the same trials. The files of step05_B are not modified.

### Outputs

In `derivatives/ieeg/`, for decision `NN`:

- `<...>_bad_epochs-NN.tsv`: one row per epoch: `bad`, its `reason` (`artefact`, `ied`, `visual`)
  and whether it was `proposed`; for a night, also `onset`, `duration` and `stage`
  ([all columns](technical_details.md#decisions-and-their-numbers)). The `.json` sidecar records
  how the epochs were proposed.
- `<file>_clean-NN-epo.fif` (task): the epochs without the rejected ones
- `<...>_bad_epochs.txt`: one line per decision; analyses use the last one
- figures: the rejected epochs along the run or the night (`_bad_epochs-NN.png`), control plots of
  the epochs, IED rates per stage ([what they show](technical_details.md#figures-of-step06))
- IED detections and rates per run (`*_ied-<tag>_detections.tsv`, `*_rates.tsv`), reused when step06
  runs again

A decision number stands for one set of proposal settings and is shared by the runs of a session:
other settings get the next number, and no decision is overwritten
([how](technical_details.md#decisions-and-their-numbers)).

### User guidelines

In both viewers, the proposed epochs open already rejected. Keep those that are fine, reject what the
proposal missed, and close the window: what is marked bad when it closes is the decision.

**Reviewing the epochs of a task** (MNE epochs viewer, bipolar signal). A channel holding an IED in
an epoch is drawn in red.

| action | effect |
|---|---|
| click an epoch | reject or keep it (red: rejected; orange: proposed but kept) |
| ← / → | previous / next epochs |
| ↑ / ↓, Page Up / Page Down, `+` / `-` | other channels, more or fewer channels, trace size |
| `?` | every key |

Clicking a channel name does nothing here: mark a bad channel in step03, then run step04 and
step05_B again. With the matplotlib browser instead of mne-qt-browser, proposed epochs show in
orange and are rejected only if you click them.

**Reviewing a night**. Two linked windows per run: the bipolar signal, one 30 s epoch wide, above
the hypnogram of the run; and control plots with one point per epoch, coloured by stage.

| action | effect |
|---|---|
| `n` / `Shift+n` | jump to the next / previous epoch that is proposed, rejected or not judged |
| `r`, or right click on the signal or the hypnogram | mark the epoch under the mouse bad or good |
| click a point | mark its epoch bad or good and go to it (right click: go to it only) |
| click / mouse wheel on the hypnogram | go to that time / zoom |
| `i` | show or hide the IEDs (red traces) |
| `?` | every key |

Red marks a rejected epoch, orange a proposed epoch you kept, grey a stage with too few epochs to be
judged: check the grey ones yourself. Press `n` from the start of the night, then look in the
control plots for points far from the rest of their stage. Avoid MNE's annotation mode (`a`), where
a right click edits annotations.

**Mark again?** When a run already has a decision, a window asks whether to mark it again. **Yes**
proposes the epochs anew; **No** keeps the last decision and, with `visual_inspection`, opens it in
the viewer, where any change makes a new decision. On a server, the proposal is applied as it is: to
review it on your computer, run step06 there with `visual_inspection = True` and answer **No**.

<a id="earlier-decisions"></a>**Earlier decisions**. `python step06_check_epochs_quality.py
--decisions` lists the decisions of a session and lets you look at one (`l`) or restore it (`r`).
Restoring makes it the last decision without changing any table. `--review 2 --session 01` and
`--restore 2 --session 01` do the same without the menu.

**After the review**

- Look at `<...>_bad_epochs-NN.png`. Many rejected epochs in one stage (all of REM, say) need a look
  before that stage is analysed.
- Too strict or too lax: change `bad_epochs_artefact_share` (and, for a night,
  `bad_epochs_min_artefact`), then run step06 again. The `artefact_s` column shows what another
  value would propose.
- Many epochs proposed for IEDs: IEDs are more frequent in deep sleep, so rejecting them removes N3
  first. On a night of 131 epochs and 144 channels, `bad_epochs_ied_share` 0.1 with
  `bad_epochs_min_ied` 1 proposed 90 epochs (all 7 of N3); `bad_epochs_min_ied` 4 proposed 19.
  Choose these settings for the study, not night by night, and report them.
- To try settings on one run of a night: `--runs 01`.

## Checking a recording

Each step ends by writing a page per recording it processed, and the study's index, both in
`derivatives/<pipeline>/`:

- `report_<task>.html`: one row per recording (bad channels, trials kept, unmatched trials, epochs
  rejected, warnings), sortable by any column, each subject linked to its page. Look there for the
  recording that stands out.
- `sub-XX/ses-XX/sub-XX_ses-XX_task-<task>_report.html`: that recording on one page. It shows the
  steps run with their code and configuration, the warnings and errors of the logs, then the trials,
  bad channels, epochs and rejected epochs, with each step's figures, and where every file is.

The pages read the tracking table, the files and the logs, and compute nothing. They name subjects
by number. `seegma-preproc report` (or `python report.py`) writes them again for every run, for
example after copying a study's outputs from a server.

## Tracking table

`derivatives/<pipeline>/preproc_tracking.tsv` records what each step did to each run. A row is one
version of the preprocessing of a run; each step fills its own columns (`s01_` … `s06_`, with
`s05a_` for step05_A and `s05_` for step05_B): the settings its results depend on, what it found
(channels removed, triggers corrected, bad channels, stages, epochs rejected), its date, the code
(`sNN_code`: seegma version and git commit, `+dirty` for uncommitted changes) and the configuration
(`sNN_cfg`).

When a step runs again with the same values, it updates its date, code and configuration. With
different values, it adds a row, leaving the columns of the later steps empty until they run again.
No row is overwritten. `seegma-preproc status` prints the table.

Each configuration used is saved whole in `derivatives/<pipeline>/configs/cfg_<hash>.py`, one file per
distinct configuration. Run it again with `--config`.

## Common errors

Run [`check_config.py`](#check_configpy) first: it catches most of these in seconds.

| message | fix |
|---|---|
| `step02 needs triggers, and none is named for …` | a night has no task: skip step02 |
| `No 'ieeg_file' for … and no folder …` | the preproc table names a session with no `ses-XX` folder |
| `Ignoring N step01 EDF copies beside the recordings` | move them to `<dest_dir>/sub-XX/ses-XX/` (the next step renames them after their run), and the names tables to `<dest_dir>/sub-XX/` |
| `the runs the preproc table gives do not follow the order of time` | number the runs in recording order |
| `the two recordings overlap` | two files of the session hold the same stretch: a duplicate, or another session's recording |
| `the recordings of its folder are no longer those whose runs were numbered` | put the recording back, or delete `<session>_runs.tsv` and the outputs of the runs renumbered |
| `The runs of ses-XX of … do not hold the same channels` | check the recordings, the anatomy file, `dict_chans` and `stim_chans` |
| `Several channels would be written under the same name` | check `channel_naming` and the patterns of `dict_chans` |
| `No event of cfg.trig_epochs … in a good trial` | step02 matched no trial: read its `*_issues.txt` |
| `cfg.events_tsv names the column(s) …, absent from …` | run step04 again |
| `… holds the events of a task and this cfg.py has no task` | with a configuration without a task, run step05_B only |
| `cfg.freqs: the sub-band (…) Hz must lie between 0 and the Nyquist frequency` | lower the band, or raise `down_freq` |
| `… less than cfg.baseline_min` | start `baseline` and `epoch_interval` earlier |
| `… needs ~N GB in …, which has M GB free` | free some disk space, or list fewer bands in `freqs` |
| `epochs file(s) of step05_B missing for the current cfg.freqs` | run step05_B again |
| a `.csv` opens in one column in Excel | the steps write `.csv` with commas: use Data > Convert |

## Special cases

### Runs of a session

When `ieeg_file` is empty, every recording in the session folder is a run, numbered in order of start
time (of name, for a format that stores no date). The numbering is saved in `<session>_runs.tsv` and
checked by the later steps: adding or removing a recording afterwards stops the session
([details](technical_details.md#for-several-runs-in-one-session)).

### Several rows for one session

Several runs of one task in a session (same triggers, same `cfg.py`) take one row each, with its
`ieeg_file` and `behav_file`, in recording order.

### Several runs in one recording

Give two rows the same `ieeg_file`, each with its `behav_file`, and set `crop_manually = True`:
step01 opens the recording once per run, and you mark each run's period in its window.

### Several tasks in one study

Tasks with different triggers (a psychometric phase and the main task, say) each take their own
preproc table and `cfg.py`, with a different `task` and the same `study`. Both write into the same
BIDS dataset.

### A Neuralynx folder

A Pegasus folder (one `.ncs` file per channel) sits in the session folder. Each continuous stretch
of acquisition is a run, named `<folder>_seg-01`, `<folder>_seg-02`...; stretches shorter than
`neuralynx_min_run_s` (1 s) are skipped. Leave out the micro-electrodes with
`neuralynx_exclude = ['*_tt*']`. Only macro contacts are read; files holding no data are left out.

### A discontinuous EDF (EDF+D)

An `EDF+D` file (a Natus export of an acquisition stopped and started again) is split at its gaps
into runs named `<file stem>_seg-01.EDF`, `<file stem>_seg-02.EDF`... These are names, not files on
disk: put one in `ieeg_file`, or leave `ieeg_file` empty to take them all.

### A behavioural log per block

When the task writes one behavioural file per block, merge them before step02 with
`preprocessing/concatenate_behavior.py` and put the result in `behav_file`. It reads the session's
`behav/` folder, where each block is a `sub-<id>_ses-<group>_run-<n>_<...>.tsv` with a `.mat` of the
same name (`P.T(k).actual_start`, the onset of each trial as a Unix timestamp), and writes one
`sub-<patient_number>_ses-XX_<group>_concatenated_beh.tsv` per group in the session folder: the
trial rows in run order, with `actual_start` and the columns `run`, `log_file`, `k_in_block` and
`trial`. It reminds you when no row of the preproc table names that file, never overwrites an
existing one (delete it to make it again), and leaves a session without `behav/` as it is. A session
stops on a block without its `.mat`, a `.tsv` and `.mat` with different numbers of trials, two files
with one run number (a restarted block: keep the run that went to the end) or onsets out of order;
a `.mat` without its `.tsv` is reported, unless its name extends a block's (`..._soundvect.mat`).
Another paradigm needs its own reader in place of `func.read_block_log`.

Extending the pipeline (a new data format, say): [upgrade.md](upgrade.md). The functions step01
calls, and where each one is: [functions.md](functions.md).
