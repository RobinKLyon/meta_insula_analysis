# Internal constants

These constants belong to a method, not to a study, so `cfg.py` leaves them out. Listed here are
those that change a result (what is rejected, paired or detected) or decide what fits in memory. To
change one, edit its file and record the change in the CHANGELOG: every later run depends on it.

The steps read the constants of `CONSTANTS` (`preprocessing/functions/_cfg_defaults.py`) on the cfg,
where they are set whatever `cfg.py` says; `check_config.py` reports one written in `cfg.py` as read
by no step.

Not listed: display (colours, sizes, figure layout), the structure of file formats (Micromed,
EDF...: see [upgrade.md](upgrade.md)), and the constants of a published method that only reproduce
it (SleepSEEG, AiED, Janca's detector).

## Every step

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `datatype` | `'ieeg'` | `preprocessing/functions/_cfg_defaults.py`, `complete_cfg` | BIDS datatype of every output (`ieeg/` folder, `_ieeg` suffix): the pipeline handles iEEG only. Set on the cfg, not in `cfg.py` |

## step01: reading and export

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `OVERLAP_TOLERANCE_SEC` | 1 s | `preprocessing/functions/paths.py` | overlap allowed between two recordings of a session: a header gives the clock to the second |
| `ANAT_MISMATCH_LIMIT` | 0.2 | `library/seegma/naming.py` | step01 stops when more than this share of the anatomy file's electrodes are absent from the recording, rather than attach the anatomy to the wrong contacts |
| `MIN_NAME_SIMILARITY` | 0.5 | `library/seegma/naming.py` | electrode names less alike than this (0 to 1, abbreviations expanded) are not proposed as a pair: two unrelated names of a montage rarely reach 0.5 |
| `MIN_CONTACTS_RATIO` | 0.5 | `library/seegma/naming.py` | electrodes whose contact counts differ by more than this ratio are not proposed as a pair: keeps the amplifier's filler channels (C1..C256) out |
| `POSITION_MAX_MM` | 2 mm | `library/seegma/naming.py` | a contact of `recording_anat_file` and one of the anatomy file are the same when each is the other's nearest and they lie at most this far apart. sEEGma's localisation and VERA place a contact 0.17 mm apart in the T1 (median of ans903); neighbouring contacts are 3.5 mm apart or more on most leads, 2 mm on the two Alcis models, where a pair could slip by one contact ([details](technical_details.md#pairs-proposed-from-positions)) |
| `POSITION_MIN_SHARE` | 0.5 | `library/seegma/naming.py` | share of the `recording_anat_file` contacts that must be paired before positions are trusted at all (below it, the tables are not in one space); also the share of an electrode's contacts, two at least, that must be paired for it to be proposed |
| share on one electrode | 0.8 | `library/seegma/naming.py`, `PositionPair.proposable` | an electrode is proposed only when at least this share of its paired contacts lie on one anatomy electrode, numbered alike |
| `MIN_RUN_S` | 1 s | `library/seegma/io/edf.py` | a shorter EDF+D stretch is not a run (the copy is written in whole seconds); `cfg.neuralynx_min_run_s` does the same for Neuralynx |

## step02: triggers and behaviour

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `err` | 0.05 s | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | largest difference accepted between the behavioural and recorded timing of an event; a median trigger interval (`expected_intervals`) off by more gives a warning |
| `STIM_ON_PERCENTILE` | 99.9 | `library/seegma/triggers.py` | "on" level of an analog stimulus channel: a pulse needs only 0.1 % of the recording to be found |
| `STIM_HYSTERESIS` | (0.6, 0.4) | `library/seegma/triggers.py` | a pulse starts above 60 % of the way from "off" to "on" and ends below 40 % |
| `STIM_GAP_S` | 0.05 s | `library/seegma/triggers.py` | a shorter dip inside a pulse (screen flicker) does not end it |
| `STIM_MIN_S` | 0.01 s | `library/seegma/triggers.py` | a shorter pulse is a glitch |
| `STIM_MIN_CONTRAST` | 100 | `library/seegma/triggers.py` | a stimulus channel whose "on" level stands less than this many noise units above "off" carries no pulse: a real pulse stands 1000+ above it, an unused line picking up a few uV far less |
| `EDGE_EVENT_S` | 0.1 s | `library/seegma/triggers.py` | an event this close to the start or end of the recording is reported as an edge, not a pulse |
| `tol` | 0.10 s | `library/seegma/io/align.py`, `match_session` | interval or duration difference at which a trial pair scores 0 (+1 when equal, -1 from 2 × `tol`): large next to normal jitter, small next to the spread of randomised intervals |
| `gap_penalty` | 0.6 | `library/seegma/io/align.py`, `match_session` | cost of a trial left without a partner, on either side |
| `MAX_GROUPS_PER_BLOCK` | 3 | `library/seegma/io/align.py` | trigger groups one behavioural block can take when lost triggers split it |
| `dur_tol_ms`, `resid_tol_ms` | 80 ms, 25 ms | `library/seegma/io/align.py`, `match_verdict` | tolerances of the pairing verdict: on trial durations, and on the residual within a block once offset and drift are removed |
| `DUR_TOL` | 80 ms | `preprocessing/functions/trigger_alignment.py` | tolerance on trial durations in the issues file, as in `match_verdict` |
| `MAX_CLOCK_DRIFT_PPM` | 200 | `preprocessing/functions/behavior.py` | two quartz clocks differ by 200 ppm at most: a larger fitted drift is a trial missing or added on one side, and is not removed |
| `DRIFT_AGREEMENT_PPM` | 10 | `preprocessing/functions/behavior.py` | difference between the drift fitted on the triggers and the drift measured on the clocks above which it is reported: the fit is precise to a few ppm |

## step03: channel quality

Each scalp channel (`reject_eeg`, `reject_eog`) is judged on its own
([criteria and why](technical_details.md#automatic-marking)). The thresholds shared by EEG and EOG
were set on sleep_Grenoble when EEG and EOG were judged by the same rule, before the EEG thickness
and burst criteria were added (their numbers are in their rows). With that rule, on 339 chunks of 5
nights labelled by eye from 30 s of signal at 0.3-35 Hz (43 bad), 11 of the 16 bad EEG and 24 of
the 27 bad EOG are found and no healthy one; a pyprep z-score found 3 of the 16 bad EEG and rejected
30 healthy ones. On sleep_UAB (ans904 ses-02, ans905 ses-01, ans908 ses-05: 405 chunks, every EEG
and EOG healthy by eye) no chunk is bad, where the z-score rejected Pz in 3 runs of 5. Grenoble scalp
EEG are referenced to an intracranial contact and carry its large signal (~55 uV at 1-40 Hz, against
~10 uV at UAB): hence amplitudes measured against the recording's scalp channels, not in uV. On
bipolar scalp derivations of the Grenoble nights, which cancel that contact, the rule still rejects
no healthy chunk but finds fewer bad ones. No bad scalp channel from another centre has been
available yet to check what the rule misses there; `*_bad_channels.tsv` gives the medians each
scalp channel is judged on (`scalp_*`) for that check.

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `thresh_noise_ratio` | 3 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a sEEG contact is bad when pyprep's high-frequency noisiness (amplitude above about 47 Hz over that below), line frequency and harmonics notched, is at least this many times the contacts' median. Unnotched, a ~1 uV harmonic at 100 Hz made 18 healthy contacts of sleep_Grenoble sub-08 3 to 7 times the median. Relative, not z-scored: on six labelled recordings every broken contact was at 3.7 times the median or more and every good one at 2.6 or less (measured without the notch, not yet measured again), whereas a z-score in a montage where nothing stands out reaches 5 for a contact twice as noisy as the others |
| `thresh_dead_ratio` | 0.1 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a sEEG contact is dead when its amplitude (1-40 Hz) is below this many times the contacts' median |
| `thresh_loud_ratio` | 10 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a sEEG contact is too loud (saturated, disconnected, picking up an artefact) when that amplitude is at least this many times the median, at every frequency. On 22 meta_rdk recordings (3271 contacts) the loudest contact kept was at 4.4 times the median and none reached 5; whether 10 catches real loud contacts was checked only on a synthetic channel. `ChunkRejectConfig` leaves it `None` (not judged) unless given |
| `thresh_line_ratio` | 1000 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a sEEG contact has line noise when its line ratio (power at `line_freq` over the bands around it) is at least this many times the contacts' median. On AudioWake (UAB, sub-18 ses-02 and ses-03, sub-20), 10 of the 14 contacts broken by eye that the notched noisiness missed were at 3300 to 63000 times the median, the other 4 at 15 to 300; healthy contacts of sleep_Grenoble sub-08 (run 01) reached 205, the median contact is at 1. 1000 lies in that gap, not yet calibrated on more recordings. `ChunkRejectConfig` leaves it `None` (not judged) unless given |
| `bad_chunk_sec` | None (300 s, `REJECT_CHUNK_SEC`) | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | chunk duration, the same for every recording: the time resolution of the verdict |
| `bad_chunk_fraction` | 0.2 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a contact is rejected when bad in more than this share of the chunks (scalp channels: `scalp_bad_fraction`) |
| `thresh_flat` | 0.5 uV | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a scalp channel is flat below this amplitude (1-40 Hz): an EEG per 5 s window, an EOG per chunk (RMS, median over 10 s windows) |
| `thresh_clip_scalp` | 0.05 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a scalp channel is saturated when more than this share of its samples (per 5 s window for an EEG, per chunk for an EOG) are held at one value for 50 ms or more (`STUCK_MIN_SEC`, `held_samples`): a saturated amplifier stays exactly at its limit (the step01 copy is quantised to 16 bits). The limit itself is not looked for: step01's resampling leaves a few samples beyond it ([details](technical_details.md#automatic-marking)) |
| `thresh_dead_scalp` | 0.1 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a scalp channel is dead when its amplitude (1-40 Hz; EEG per 5 s window, EOG per chunk) is below this many times the scalp channels' median over the recording |
| `thresh_loud_scalp` | 10 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | EOG only: too loud when that amplitude is at least this many times the scalp channels' median. Healthy chunks reached 6.6 (EEG) and 7.0 (EOG) times at Grenoble, 3.1 at UAB; broken ones at Grenoble up to 31 times. 10 is ~550 uV at Grenoble, ~100 uV at UAB |
| `thresh_loud_scalp_uv` | 500 uV | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a scalp channel is too loud from this amplitude (1-40 Hz; EEG per 5 s window, EOG per chunk) whatever the others: when most scalp channels are broken over most of the recording, their median is a broken level and the relative criterion sees nothing |
| `thresh_slow_scalp` | 1200 uV | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | EOG only: bad when its RMS at 0.3-5 Hz (median over 30 s windows) is above this: sweat, a loose electrode. Absolute, as eye movements stand far above the EEG of a quiet montage (a healthy EOG at 52 times the scalp median at UAB). Healthy chunks reached 986 uV at Grenoble, 768 uV at UAB |
| `thresh_noise_scalp` | 1.0 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | EOG only: bad when pyprep's high-frequency noisiness (line noise notched) is above this, that is, more noise above about 47 Hz than signal below; absolute, as a ratio of the channel to itself. Healthy chunks reached 0.23 at Grenoble (0.8 on sub-12 ses-03, kept: noise above 95 Hz, which the scoring filters out), 0.73 at UAB, 0.82 on bipolar derivations; bad Grenoble EOG were at 1.0 to 1.9. Set on copies at 512 Hz (`cfg.down_freq = 512` in both studies). The ratio's upper band runs to the Nyquist frequency, so a channel reads higher at a higher rate (a 1/f signal: 0.55 at 512 Hz, 0.66 at 1024, 0.77 at 2048): step03 warns when it judges an EOG at another rate (`NOISE_SCALP_SFREQ`) |
| `thresh_thick_eeg` | 30 uV | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a 5 s window of a scalp EEG is bad when its trace thickness, the RMS amplitude at 45-200 Hz with the mains included (Welch PSD of the window, `eeg_window_measures`), is above this: unlike the amplitude below 40 Hz, it does not depend on the reference ([why](technical_details.md#automatic-marking)). Chosen experimentally, on recordings whose bad EEG were labelled by eye |
| `burst_ratio_eeg` | 3 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a 5 s window of a scalp EEG is a burst when its standard deviation (1-40 Hz) is at least this many times the median of the scalp EEG in that window; a patient movement, on every channel at once, is not. Chosen experimentally, as `thresh_thick_eeg`. Not judged with fewer than 3 EEG |
| `scalp_bad_fraction` | 0.2 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a scalp EEG or EOG is rejected from a run when bad over more than this share of it (5 s windows for an EEG, chunks for an EOG), and from the session when bad over more than this share of its pooled runs. Below it, the channel is kept in every run and its bad stretches are listed ([details](technical_details.md#automatic-marking)). Chosen experimentally, as `thresh_thick_eeg` |
| `LFfilt_eog` | 45 Hz | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | display low-pass of the EOG at the visual inspection; judges nothing, and the BIDS data stay unfiltered |
| `LFfilt_eog_bipolar` | 3 Hz | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | display low-pass of the bipolar EOG (difference of the two) at the inspection |
| `WINDOW_SEC`, `WELCH_SEC` | 10 s, 4 s | `library/seegma/preprocess/data_quality.py` | measurement windows; a 4 s Welch segment gives 0.25 Hz, enough to isolate the line frequency |
| `AMPLITUDE_BAND`, `CONTACT_AMPLITUDE_LOWPASS` | 1 Hz, 40 Hz | `library/seegma/preprocess/data_quality.py` | amplitude band (dead and loud contacts): above drift, below any line frequency, which a dead input still picks up |
| `STUCK_MIN_SEC` | 50 ms | `library/seegma/preprocess/data_quality.py` | a sample is held (`thresh_clip_scalp`) when the signal stays at its value at least this long: seconds for a saturated amplifier, never 50 ms for a recorded signal, even at the top of a coarsely quantised slow wave |
| `SCALP_SLOW_BAND`, `SCALP_SLOW_WINDOW_SEC` | 0.3-5 Hz, 30 s | `library/seegma/preprocess/data_quality.py` | band and windows of a scalp channel's slow amplitude (`thresh_slow_scalp`) |
| `EEG_THICK_BAND`, `EEG_THICK_MIN_TOP` | 45-200 Hz, 70 Hz | `library/seegma/preprocess/data_quality.py` | thickness band (`thresh_thick_eeg`), cut sharply from the Welch PSD (a filter would weaken the 50 Hz mains, next to the 45 Hz edge). It stops at 0.45 times the sampling rate or at the recording's low-pass; below 70 Hz, nothing is judged on it |
| `EEG_WINDOW_SEC`, `EEG_WELCH_SEC`, `EEG_AMPLITUDE_BAND`, `EEG_PAD_SEC` | 5 s, 1 s, 1-40 Hz, 10 s | `library/seegma/preprocess/data_quality.py` | the window a scalp EEG is judged in (a burst lasts a few seconds); the Welch segment of its thickness (1 Hz, enough for a 155 Hz band); the band of its amplitude (Butterworth, order 4); signal read on each side of a chunk for that filter, then discarded ([details](technical_details.md#automatic-marking)). A chunk remainder shorter than a window is left out |
| `EEG_BURST_MIN_CHANNELS` | 3 | `library/seegma/preprocess/data_quality.py` | with fewer scalp EEG, their median in a window is no reference, and bursts are not judged |
| `HF_NOISE_MIN_SFREQ` | 100 Hz | `library/seegma/preprocess/data_quality.py` | at or below this rate, pyprep computes no high-frequency noise |
| `METRIC_OUTLIER_Z` | 3.5 | `library/seegma/preprocess/data_quality_figures.py` | on the figures, width (robust SD) of the band holding contacts that do not stand out; rejects nothing |
| `margin` | 5 s | `library/seegma/triggers.py`, `get_raw_task` | for a task, signal kept around each block when the blocks are cut out |

## step05_A: sleep scoring

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `thresh_reject_eeg` | 3 SD | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | an epoch whose scalp EEG has an artefact index above this is not scored by YASA |
| `artefact_window` | 5 s | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | windows of that index within each 30 s epoch (30 holds a whole number of them), and of the sEEG stability |
| `EPOCH_SEC` | 30 s | `library/seegma/sleep/sleepseeg.py` | scoring epoch (AASM) |
| `MARGIN_SEC` | 1.25 s | `library/seegma/sleep/sleepseeg.py` | signal an epoch needs on each side: its window starts 1.25 s before it |

## step05_B: band envelopes and epochs

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `baseline_leak` | 0.05 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | share of the response that filter leak may still hold at the end of the baseline: sets that end, band by band, when `baseline` leaves it `None` |
| `filter_order` | 4 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | order of the Butterworth band-pass filters, applied twice (zero phase) |

## step06: bad epochs and IEDs

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `bad_epochs_robust_sd` | 6 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | out of bounds: a peak above the channel's median over the epochs of all the session's runs (for a night, over the windows of same-stage epochs) plus this many robust SD |
| `bad_epochs_evoked_ratio` | 3 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | a channel whose evoked response is this many times larger (RMS) after the stimulus than before does not vote, so that a large response cannot propose its epoch |
| `bad_epochs_ied_margin` | 0 s | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | seconds added on each side of an epoch (a 1 s window for a night) when looking for IEDs |
| `ied_detector` | 'aied' | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | IED detector of step03 and step06, the same for every study so that their IEDs compare: AiED (Quon et al. 2022), thresholded on the probability of an IED (`ied_aied_threshold` in `cfg.py`, 0.7). Why not Janca's (`'janca'`, Janca et al. 2015, kept in the library for the benchmarks), and what AiED needs: [technical details](technical_details.md#interictal-discharges-of-the-contacts), [benchmarks](../../benchmarks/README.md) |
| `ied_montage` | 'car' | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | the detector sees the run's good contacts minus their common average, the montage AiED was trained on; an IED marks the two bipolar pairs holding its contact. Why not `'cmr'` or `'bipolar'`, which the code also knows: [technical details](technical_details.md#interictal-discharges-of-the-contacts) |
| `ied_janca_k1` | 5.5 | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | read only with `ied_detector = 'janca'`: a discharge is an envelope peak above this many times its local background. On expert-annotated sleep sEEG, 5.5 finds as many IEDs, and as many false ones, as AiED at 0.7; the published 3.65 finds more, but most of its detections are not IEDs ([benchmarks](../../benchmarks/README.md)) |
| `ied_janca_band` | (10, 60) Hz | `preprocessing/functions/_cfg_defaults.py`, `CONSTANTS` | read only with `ied_detector = 'janca'`: the band of that envelope, the published one, below 100 Hz (the detector works at 200 Hz). Sleep spindles (12-15 Hz) fall in it |
| `WINDOW` | 1 s | `library/seegma/preprocess/night_epochs.py` | windows a 30 s epoch is cut into to judge its artefacts: an artefact is located to within this |
| `MIN_STAGE_EPOCHS` | 10 | `library/seegma/preprocess/epochs.py` | a stage with fewer epochs over the session's runs is not judged: too few to be their own reference |
| `IED_CHUNK_SEC` | 300 s | `preprocessing/functions/ied_detection.py` | IED detection chunks, the same on every machine: where the junctions fall can move a detection |
| `JANCA_MARGIN_SEC` | 15 s | `library/seegma/preprocess/ied.py` | signal read on each side of a chunk and discarded: the margin Janca's detector reads around its own segments |
| `MIN_JANCA_SEC` | 8 s | `library/seegma/preprocess/ied.py` | shortest signal Janca's detector accepts |

## Memory and chunks

None of these changes a result: they decide how much signal is held at once. Lower them when a step
stops for lack of RAM.

| constant | value | where | what it does, why this value |
|---|---|---|---|
| `MEMORY_FRACTION` | 0.8 | `library/seegma/chunking.py` | share of the available RAM one chunk may occupy; the rest is a margin for other programs |
| `MEMORY_EXPANSION_FACTOR` | 3.5 | `library/seegma/chunking.py` | copies of the signal held at once, as a multiple of the signal in float64: the measured peak when exporting a 256-channel TRC |
| `CHUNK_DURATION_SEC` | 300 s | `library/seegma/chunking.py` | upper limit on the seconds per chunk; a machine short of memory gets shorter chunks instead of a MemoryError |
| `CHUNK_OVERLAP_SEC` | 5 s | `library/seegma/io/export.py` | read on each side of a step01 chunk and discarded, so that NaNs or extreme values near a boundary have valid neighbours to be interpolated from |
| `REJECT_MEMORY_FRACTION` | 0.5 | `library/seegma/preprocess/data_quality.py` | share of the available RAM one channel group may occupy in step03; it sets how many channels are processed at once, not the verdict |
| `REJECT_COPIES` | 7 | `library/seegma/preprocess/data_quality.py` | copies of a group's signal held at once in step03 (read, notched, filtered, difference, temporaries) |
| `WORKERS_MEMORY_FRACTION` | 0.5 | `library/seegma/io/ondisk.py` | with `cfg.n_jobs = 'nice'` or `None` (`plan_cores`), share of the RAM available at the start of a computation that its worker processes may take; a number in `n_jobs` is used as it is, with a warning when the memory holds fewer workers |
| `AIED_WORKER_BYTES` | 512 MB | `library/seegma/preprocess/ied.py` | memory counted for each AiED worker (step03, step06): 380-400 MB were measured for one worker scoring 300 s at 2048 Hz |
