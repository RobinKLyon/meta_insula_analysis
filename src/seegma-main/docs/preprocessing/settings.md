# The settings of cfg.py

<!-- Written by docs/preprocessing/make_settings.py from preprocessing/template_cfg.py and
     preprocessing/functions/: do not edit, run the script again. -->

Every setting a `cfg.py` may write, in the order of
[`preprocessing/template_cfg.py`](../../preprocessing/template_cfg.py): its default (what a
`cfg.py` that leaves it out gets), the steps that read it and what it is. What a step does with a
setting is in its section of the [guide](README.md), how in
[technical_details.md](technical_details.md); the values of the methods, which no `cfg.py` sets,
are in [constants.md](constants.md). `check_config.py` reports a setting of a `cfg.py` that is not
in this table: no step reads it.

## Every study: fill in

| setting | default | read by | what it is |
|---|---|---|---|
| `data_path` | none: required | all | folder of the recordings, one sub-folder per subject (\<data_path\>/\<CHU_ID\>/ses-XX/), only read |
| `dest_dir` | none: required | all | folder of everything the steps write: \<dest_dir\>/sub-XX/ and the BIDS dataset \<dest_dir\>/\<study\>\_bids/ |
| `preproc_table` | none: required | all | table of the recordings to process (README, "Preproc table") |
| `study` | none: required | all | name of the study, shared by its tasks; its BIDS dataset is \<dest_dir\>/\<study\>\_bids/ |
| `task` | none: required | all | BIDS task label, letters and digits: 'main', 'psychom' (one cfg.py per task), 'sleep' for a night |
| `line_freq` | none: required | 02, 03, 04, 05_A, 05_B, 06 | power line frequency: 50 (Europe) or 60 (Americas) |
| `channel_naming` | none: required | 01, 05_A, 05_B, 06 | channel names of the recordings: 'plain' (A1 -\> A01) or 'grenoble' (o'1-G2 -\> op01, MG-G2 -\> MG) |
| `dict_chans` | `{}` | 01 | channels to keep that are not contacts, {mne type: names or patterns}, e.g. {'eeg': ['Fz', 'Cz'], 'emg': 'del\*'} |

## A task: fill in (a night deletes this section and the next)

| setting | default | read by | what it is |
|---|---|---|---|
| `original_mapping` | `{}` | 01, 02, 05_B | trigger codes and their names, {code: name} |
| `trig_epochs` | `[]` | all | name(s) of the trigger(s) the epochs are centred on |
| `nbTrig_trial` | none: required with a task | 02 | number of triggers in one trial, extra triggers excluded |
| `min_inter_bloc` | none: required with a task | 02, 03, 05_B | gap (s) between two events from which they belong to different blocks |
| `min_inter_events` | none: required with a task | 02 | shortest interval (s) between two detected events |
| `epoch_interval` | none: required with a task | 02, 05_B | window (s) of the epochs around their events |
| `baseline` | none with a task (required); `'last_wake'` without | 05_B | baseline of the epochs, (start, end) in s around the events; end None: where the filter leak of each band falls below baseline_leak |

## A task: optional

### Trials

| setting | default | read by | what it is |
|---|---|---|---|
| `correct_sequence` | `[]` | 02 | the trigger names, in order, that make a valid trial ([]: not checked) |
| `is_catch` | `0` | 02 | 1 when the task has catch trials (no stimulus), named with 'catch'; 0 otherwise |
| `extra_trigger_key` | `None` | 02 | trigger codes that depend on the response, not counted in nbTrig_trial |
| `nbTrials_train` | `0` | 02 | number of training trials to leave out: the first valid ones |
| `align_block` | `None` | 02 | column of columns_behav holding the block of each trial; None: blocks cut at min_inter_bloc |
| `correct_trials_behav` | `None` | 02 | pandas query keeping the usable trials, e.g. "timeout == 0"; None keeps all |
| `trials_meta` | `None` | 05_B | pandas query on the columns of events_tsv choosing the trials step05_B epochs; None keeps all |

### The behavioural file

| setting | default | read by | what it is |
|---|---|---|---|
| `columns_behav` | `{}` | 02 | columns of the behavioural file to keep, {name: column or [columns] summed}, e.g. {'stim_onset': ['stim.started']} |
| `cmp_behav` | `[]` | 02 | behavioural column(s) holding the event compared with the recording (summed) |
| `cmp_behav_ref` | `None` | 02 | behavioural column(s) of the same-trial reference; None: the first trial |
| `cmp_ephy_ref` | `None` | 02 | trigger of the same-trial reference in the recording; None: the first trial |
| `trigger_corrections` | `'file'` | 02 | how step02's proposed trigger corrections are decided: 'file' (a yes/no table) or 'interactive' (a window) |
| `analyze_events_timings` | `False` | 02 | True: step02 compares every pair of triggers |
| `expected_intervals` | `{}` | 02 | interval (s) the task sets between two triggers, checked on every trial, e.g. {('stim_start', 'stim_end'): 2.0} |

### Events.tsv

| setting | default | read by | what it is |
|---|---|---|---|
| `events_tsv` | `{}` | 04, 05_B | extra columns step04 writes to events.tsv, also in the epochs' metadata: 'duration' and 'columns' |

### Epochs

| setting | default | read by | what it is |
|---|---|---|---|
| `baseline_trig` | `None` | 05_B | trigger the baseline is taken around; None: trig_epochs |
| `baseline_min` | `0.2` | 05_B | shortest baseline accepted (s); shorter, step05_B stops |
| `baseline_mode` | `'db'` | 05_B, 06 | normalisation of the envelopes, one epochs file each: 'db', 'log', 'db_block', 'ratio', 'pct' (docs/analysis/baselines.md) |

## Sleep: a night, or a task with sleep_task

| setting | default | read by | what it is |
|---|---|---|---|
| `sleep_task` | `False` | 05_A, 05_B, 06 | True: a task recorded during sleep; step05_A scores it and step06 judges its epochs within their stage |
| `yasa_eeg` | `None` | 05_A | scalp EEG channel YASA scores ('Cz'), or two for their difference (['C3', 'A2']); None: no YASA |
| `start_night` | `'8pm'` | 05_A, 05_B | time of day the night starts, from which the onset of sleep is looked for ('20:00', '8pm'; None: the start) |

### Scoring by step05_A

| setting | default | read by | what it is |
|---|---|---|---|
| `sleep_scoring_method` | `'both'` | 05_A, 06 | the stages the steps keep: 'both' (where SleepSEEG and YASA agree), 'sleepseeg', 'yasa' or 'expert' |
| `automatic_scoring` | `True` | 05_A, 05_B, 06 | True: SleepSEEG and YASA score the night; False: the expert's scoring (sleep_expert_file) only |
| `yasa_eog` | `True` | 05_A | EOG for YASA: True (the eog channels, two as their difference), a name, or False |
| `yasa_emg` | `None` | 05_A | EMG channel(s) for YASA (chin, not the deltoid); None: none |
| `yasa_scope` | `'night'` | 05_A | what YASA scores in one call: 'night' (the runs of the session end to end) or 'run' (each alone) |
| `sleep_epoch_start` | `0` | 05_A | start of the first 30 s epoch: seconds into the run, 'run' (1.25 s in) or 'sleepseeg' (next :29 or :59 s) |
| `sleep_expert_file` | `None` | 05_A | an expert's scoring file, '{sub}' and '{ses}' standing for CHU_ID and session, e.g. data_path + '{sub}/ses-{ses}/hypnogram.txt' |
| `sleep_expert_labels` | `None` | 05_A | meaning of the expert's labels when unusual, e.g. {'5': 'REM', 'MT': None}; None: W, N1-N3, R, 0-4 |
| `sleep_night_runs` | `{}` | 05_A | the runs of the night proper, {CHU_ID: {session: (first, last)}}: SleepSEEG normalises over them only |
| `sleep_scoring_all_channels` | `False` | 05_A | True: SleepSEEG also scores on every contact, bad ones included, for comparison |
| `sleep_scoring_set` | `None` | all | the set of step05_A (\<session\>-NN_sleepstages.tsv) step05_B and step06 read, 2 or '02'; None: the last |
| `sleepseeg_set` | `None` | 05_A | the set whose SleepSEEG step05_A takes instead of scoring it again: None the last with the same settings, a number, or 'new' |
| `psd_chans` | `False` | 05_A | True: step05_A also draws the spectrum of each stage per region of the anatomy file |
| `psd_atlas` | `'Destrieux'` | 05_A | column of the anatomy file giving the region of a contact (psd_chans) |

### The baseline of a night

| setting | default | read by | what it is |
|---|---|---|---|
| `baseline_dur` | `120` | 05_B | length (s) of a night's baseline that step05_B finds ('last_wake') or suggests ('period') |
| `baseline_last_wake_search_sec` | `600` | 05_B | 'last_wake': how far (s) before the onset of sleep the baseline is looked for |
| `sleep_onset_min_sec` | `3600` | 05_A, 05_B | the onset of sleep starts the first sleep stretch lasting this long (s; 0: the first epoch) |
| `sleep_onset_max_wake_sec` | `120` | 05_A, 05_B | longest wake (s) that does not end that first stretch of sleep |
| `sleep_stages_display` | `False` | 05_B | 'period' with no period given: show the night to choose one, stages as 'annotations' or 'hypnogram'; False: no window |
| `check_baseline` | `False` | 05_B | True: step05_B shows each night's baseline in the browser first; 'only': shows them and computes nothing |

## Optional: every study

### Which subjects

| setting | default | read by | what it is |
|---|---|---|---|
| `include` | `{}` | all | subjects to process, {CHU_ID: [sessions]}, [] for every session, {'P01': 1} for one; empty: all |
| `exclude` | `{}` | all | subjects to leave out, in the same form; read only when include is empty |

### BIDS description

| setting | default | read by | what it is |
|---|---|---|---|
| `acq` | `'seeg'` | all | acquisition label of the BIDS file names |
| `task_description` | `''` | 04 | TaskDescription of ieeg.json |
| `instructions` | `''` | 04 | Instructions of ieeg.json: one text, or {run: text} |
| `run_labels` | `{}` | 04 | {run: label}, e.g. {1: 'psychom', 2: 'nap'}: run_label column of scans.tsv |
| `pipeline` | `'ieeg_preproc'` | all | name of the derivatives folder: \<dest_dir\>/\<study\>\_bids/derivatives/\<pipeline\>/ |
| `authors` | `[]` | 04 | authors of dataset_description.json; empty: mne-bids writes two placeholders |
| `electrode_manufacturer` | `''` | 04 | manufacturer of the electrodes (DIXI, AdTech), ElectrodeManufacturer of ieeg.json |
| `manufacturer` | `'n/a'` | 04 | manufacturer of the acquisition system (Micromed), used when the recording does not say |
| `hardware_filters` | `{}` | 04 | amplifier filters in Hz, e.g. {'HighPass': 0.15, 'LowPass': None} (None: not engaged); give both |

### Recordings

| setting | default | read by | what it is |
|---|---|---|---|
| `ecog_electrodes` | `[]` | 01, 03, 04 | electrodes of the anatomy file that are ECoG grids or strips, e.g. ['ga', 'gb']: typed ecog, they need a reference |
| `stim_chans` | `{}` | 01, 02, 05_B | stimulus channels to read events from, {name: {'channel': [names], 'event_value': code}} |
| `event_code_dat` | `''` | 01 | BCI2000 .dat only: the state variable holding the stimulus code, e.g. 'StimulusCode' |
| `neuralynx_exclude` | `[]` | 01, 04 | Neuralynx only: patterns of the .ncs files not read (the micro-electrodes), e.g. ['\*\_tt\*'] |
| `neuralynx_min_run_s` | `1.0` | 01, 04 | Neuralynx only: shortest stretch (s) between a Start and a Stop kept as a run |

### Anatomy

| setting | default | read by | what it is |
|---|---|---|---|
| `anat_name_matching` | `'interactive'` | 01 | how proposed electrode-name pairs are validated: 'interactive' (a window) or 'file' (a yes/no table) |
| `coord_frame` | `'mni_tal'` | 04 | mne coordinate frame of the contact positions; only 'mni_tal' is accepted |
| `coord_space` | `'MNI152NLin2009cAsym'` | 04 | BIDS name of the template the positions are in; empty: 'Other', explained in coord_desc |
| `coord_desc` | `''` | 04 | iEEGCoordinateSystemDescription of coordsystem.json; empty: the template's own BIDS description |

### The EDF copy, step01

| setting | default | read by | what it is |
|---|---|---|---|
| `thresh_extremes` | `1000.0` | 01, 04 | amplitude (V) above which a sample is aberrant and interpolated |
| `down_freq` | `None` | 01 | rate (Hz) of the EDF copy, anti-aliased; None: the rate of the recording |
| `crop_manually` | `False` | 01 | True: step01 lets you mark the period of interest by hand |
| `crop_display_chans` | `[]` | 01, 05_B | channels shown when a period is marked (names or prefixes); empty: the stimulus channels, else all |

### Bad channels, step03

| setting | default | read by | what it is |
|---|---|---|---|
| `visual_inspection` | True with a task, False without | 03, 06 | True: step03 and step06 open their viewer to check the automatic decisions by eye |
| `reject_eeg` | `False` | 03 | True: step03 judges the scalp EEG channels and shows them at the inspection |
| `reject_eog` | `False` | 03 | True: step03 judges the EOG channels and shows them at the inspection |

### IEDs, step03 and step06

| setting | default | read by | what it is |
|---|---|---|---|
| `ied_aied_threshold` | `0.7` | 03, 06 | probability from which an AiED candidate is an IED (benchmarks/README.md); changing it detects nothing again |
| `detect_ied_chans` | `True` | 03 | True: step03 detects the IEDs of each contact (slow: hours for a night on one core) |
| `reject_ied_chans` | `True` | 03 | True: step03 proposes as bad a contact with ied_chans_rate IEDs per minute or more |
| `ied_chans_rate` | `20.0` | 03 | IEDs per minute from which step03 proposes a contact as bad; check the rates before settling it |
| `force_ied_epochs` | `False` | 06 | False: step06 takes over step03's IEDs where it can; True: it detects them again |
| `bad_epochs_ied_share` | `0.1` | 06 | share of the channels holding an IED for an epoch (a night: a 1 s window) to hold one; 0.2 for task epochs of about 3 s |
| `bad_epochs_min_ied` | `1.0` | 06 | night: step06 proposes a 30 s epoch whose windows holding an IED last this long (s) |

### Bands and references, step05_B

| setting | default | read by | what it is |
|---|---|---|---|
| `freqs` | `[[(1, 4)], [(4, 8)], [(8, 12)], [(13, 30)], [(30, 70)], [(70 ...` | 05_B, 06 | frequency bands: a list of bands, each a list of (low, high) Hz sub-bands averaged after their envelopes |
| `envelope_down_freq` | `128` | 05_B | rate (Hz) of the envelopes; it must divide the signal's rate (None: that rate) |
| `reference` | `{}` | 05_B, 06 | referencing per contact type, {type: 'bipolar' or 'car'}; sEEG is bipolar unless said, ecog must be said |
| `car_exclude` | `[]` | 05_B, 06 | contacts left out of the mean of a common average (frequent dischargers), e.g. ['ga6', 'gd4'] |

### Bad epochs, step06

| setting | default | read by | what it is |
|---|---|---|---|
| `bad_epochs_artefact_share` | `0.25` | 06 | share of the channels out of bounds from which step06 proposes an epoch as bad (None: none) |
| `bad_epochs_min_artefact` | `1.0` | 06 | night: step06 proposes a 30 s epoch whose 1 s windows out of bounds last this long (s) |

### Computing

| setting | default | read by | what it is |
|---|---|---|---|
| `n_jobs` | `'nice'` | 03, 05_B, 06 | cores for the long computations: 'nice' (every core, lower priority), a number, or None (the free ones); never -1 |
