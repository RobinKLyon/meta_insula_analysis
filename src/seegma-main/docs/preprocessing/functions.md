# The functions step01 calls

`step01_clean_and_export_edf.py` calls the functions below in order; those shown without a file are
in [functions/step01.py](../../preprocessing/functions/step01.py). The other steps follow the same pattern (a `Layout`, the step's settings, a `Runs`, then one or two functions
per run); step05_B and step06 also have their own modules,
[functions/step05_B.py](../../preprocessing/functions/step05_B.py) and
[functions/step06.py](../../preprocessing/functions/step06.py). Each script and each module of
[functions/](../../preprocessing/functions/) lists its functions at the top.

Each step reads its settings once, with `StepXXSettings.from_cfg`, and passes that object or its
contents to its functions, never `cfg`: `Step01Settings` ([step01.py](../../preprocessing/functions/step01.py)),
`Step02Settings` ([triggers.py](../../preprocessing/functions/triggers.py)), `Step03Settings`
([channel_quality.py](../../preprocessing/functions/channel_quality.py)), `Step04Settings`
([bids.py](../../preprocessing/functions/bids.py)), `Step05ASettings` ([sleep_scoring.py](../../preprocessing/functions/sleep_scoring.py)),
`Step05BSettings` ([step05_B.py](../../preprocessing/functions/step05_B.py)) and `Step06Settings`
([step06.py](../../preprocessing/functions/step06.py)). Each holds the shared objects it needs
(`ChannelRules`, `TaskDesign`, `BidsSettings`, `SleepScoringSettings`...). The script reads `cfg`
only for what every step shares: `Layout`, the selected sessions (`load_patient_info`) and the
tracking (`Runs`). The settings a step records in the tracking table (`STEP_PARAMS` of
[tracking.py](../../preprocessing/functions/tracking.py)) must be among those its object reads;
tests/test_pipeline_checks.py checks this.

## What the script calls, in order

| function | what it does |
|---|---|
| `load_config` ([config.py](../../preprocessing/functions/config.py)) | loads `cfg.py` (or the file `--config` names) and completes it: defaults, derived values, checks |
| `Layout.from_cfg` ([paths.py](../../preprocessing/functions/paths.py)) | gathers the settings every path depends on (`data_path`, `dest_dir`, `study`, `task`, `acq`...) |
| `Step01Settings.from_cfg` ([step01.py](../../preprocessing/functions/step01.py)) | step01's settings: `rules` (`ChannelRules.from_cfg` in [channels.py](../../preprocessing/functions/channels.py): `channel_naming`, `dict_chans`, `stim_chans`, `anat_name_matching`, `ecog_electrodes`), `crop_manually`, `crop_display_chans`, `down_freq`, `thresh_extremes`, and `event_code_dat` / `original_mapping` for the BCI2000 reader |
| `load_patient_info` ([paths.py](../../preprocessing/functions/paths.py)) | reads the preproc table, keeps the subjects and sessions `cfg.include` / `cfg.exclude` select |
| `Runs` ([runs.py](../../preprocessing/functions/runs.py)) | keeps a failing recording from stopping the others ([below](#runs)) |
| `list_recordings` | a `Recording` per recording of the selected sessions, with its paths (`get_sub_session_paths`, which also creates its BIDS and derivatives folders) and status: `copied` if its EDF copy exists, else `to_copy` |
| **pass 1** `open_recordings` | reads the header of each recording to copy (`seegma.io.export.open_recording`: channels, rates, units, date; no signal) after `register_dat_reader` ([bci2000.py](../../preprocessing/functions/bci2000.py)) gives the BCI2000 reader its state and trigger names; renames channels after the contact on their input when the preproc table gives a `channel_map_file` (`apply_channel_map`, [channels.py](../../preprocessing/functions/channels.py)) |
| `choose_channels` | decides each subject's electrode names once for all its recordings (`decide_electrode_names`, [channels.py](../../preprocessing/functions/channels.py) and [electrode_matching.py](../../preprocessing/functions/electrode_matching.py): in a window or a csv table, from contact positions first with `recording_anat_file`; `NamesToDecide` when names are left to decide), then the channels each recording keeps (`get_aux_channels`, [cleaning.py](../../preprocessing/functions/cleaning.py): the anatomy file's contacts, typed `ecog` on `ecog_electrodes` and `seeg` elsewhere, plus what `dict_chans` / `stim_chans` declare, as `(to_drop, declared, renames, types)`) |
| `check_session_channels` | checks that a session's runs hold the same channels, rate and unit (`kept_channels` and `copy_channels` give each copy's channels, existing or planned; `session_channel_differences` compares them): an error for a missing channel or a different unit or rate, a warning for a missing stimulus channel |
| **pass 2** `choose_periods` | with `cfg.crop_manually`, opens the mne browser to mark the period to keep (`seegma.preprocess.crop.crop_manually`); the choice is saved in `paths['crop']` and narrows the exported window |
| **pass 3**, for each recording ready: | |
| `remove_aux_channels` ([seegma/preprocess/cleaning.py](../../library/seegma/preprocess/cleaning.py)) | takes the channels of `to_drop` out of the selection: they are never read |
| `rename_channels` ([seegma/naming.py](../../library/seegma/naming.py)) | gives the final names (`o'1-G2` → `op01`, `MG-G2` → `MG`) |
| `clean_and_export_edf` ([seegma/io/export.py](../../library/seegma/io/export.py)) | reads the signal chunk by chunk, interpolates NaNs and extreme values, down-samples if asked, and writes the EDF with the triggers as annotations |
| `step01_results` ([tracking.py](../../preprocessing/functions/tracking.py)) | what step01 did (copy, channels dropped, period kept, samples repaired), for the tracking table |
| `report_names_left` | at the end, lists the subjects not copied because of their names, and the tables to fill in |

## Runs

| method | what it does |
|---|---|
| `of_session` | the `(data_file, run)` pairs of a session |
| `recording(...)` | a `with` block that catches one recording's error, logs it and moves on to the next; `count=False`: not yet counted as processed (a pass before the last) |
| `start` | opens the run's log, with the step's header |
| `resume` | continues that log in a later pass |
| `track` | writes what the step did to the tracking table |
| `summary` | lists what was processed and what failed; exits with status 1 when anything failed |
