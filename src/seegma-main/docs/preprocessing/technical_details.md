# Preprocessing: technical details

How each step of [the preprocessing](README.md) computes its results, and why.

## Names in the outputs

Every output names a subject `sub-XX` and a run by its BIDS name: the subject folder of `dest_dir`,
step01's EDF copy (`sub-XX/ses-XX/<run>.edf`) and reports (`<run>_nans.csv`), step02's trigger
analysis (`<run>_trigger_analysis.csv`), the electrode names table and figure
(`sub-XX_electrode_names.csv`, `.png`), and the log of `create_anatomy_file_from_vera.py`. The text a
step writes (logs, saved configurations, the tracking table, keyed by `subject`) goes through
`redaction.redact`, which writes the preproc table's CHU_IDs and each session's file names under their
pseudonym; the console shows them as they are. `<session>_runs.tsv` keys each recording by 12
characters of the SHA-1 of its name (`paths.recording_key`), and the names table names a recording by
session and run (`ses-01 run-02`). Only a file name holding a digit or 12 characters or more is
redacted (not `night.edf`). A name made of digits alone (`001.TRC`) is never replaced inside a larger
number (`0.001`, `2023-04-05`), and under 6 characters only in a path or a file name, not as a value
standing alone. Outputs written before this rule are renamed and their texts redacted the
first time a step lists their session, nothing computed again (`functions/anonymity.py`;
`<dest_dir>/sub-XX/ses-XX/.anonymised` once done); names decisions for another anatomy file are kept
as `sub-XX_electrode_names_previous-N.csv`, and a figure drawn before keeps what it shows until drawn
again. There is one names table per subject: move it aside to decide the names again after the
anatomy file changes. `<dest_dir>/sub-XX/.study` names the study, and a step of another study stops
on it.

## step01: clean and export to EDF

### What needs you comes first

The anatomy file must be final before step01: one row per contact known for sure, each with its
coordinates. step01 stops on a contact without coordinates, and when more than 20 % of the anatomy
file's electrodes are absent from the recording (`ANAT_MISMATCH_LIMIT` in `seegma/naming.py`).

step01 makes three passes over the selected recordings: the electrode names of every subject
([below](#matching-of-channels-names)), then the crop of every recording (`crop_manually`), then the
copies, which take hours on a cohort and run unattended. A subject with undecided names is not
copied.

#### The space of the anatomy file

The position column's name gives the space: `MNI` (a template) or `MRI` (the patient's T1). One
exception: a file with exactly the header `create_anatomy_file_from_vera.py` wrote before it named its
column `MRI` (`Contact, MNI, ElectrodeName, ElectrodeLabel, MarsAtlasDescription, ROI`;
`OLD_VERA_COLUMNS` in `seegma/io/tables.py`) holds T1 positions under `MNI`, and is read as `MRI` with
a warning. Any other file with `MNI` and `ElectrodeName` is read as template positions, with a warning
to rename the column `MRI` if it holds T1 positions, since the header cannot tell (anesth_uab's UAB
tables hold both kinds). step04 writes and checks this space, and step01's position pairing works in
it ([below](#pairs-proposed-from-positions)).

### For several runs in one session

When `ieeg_file` is empty, runs are numbered in time order. Run numbers in the preproc table (the
`run` column, or the row order) that do not follow the recording order stop the step, and two
recordings overlapping by more than 1 s (`OVERLAP_TOLERANCE_SEC` in `functions/paths.py`) are
refused.

A discontinuous EDF (EDF+D) is split into runs at the gaps between its data records, found from the
record timestamps within the precision they are written with: a shorter gap (Natus writes
milliseconds) cannot be told from rounding and is ignored. Each stretch is read alone, from its first
record's timestamp; gaps are never filled. A stretch under 1 s (`MIN_RUN_S` in `seegma/io/edf.py`) is
not a run but keeps its number, so the others keep theirs; an EDF+D without a gap is one recording.
mne (1.13) reads the records back to back as if contiguous, so its duration is the sum of the
stretches and annotations after a gap fall beyond the data; the reader is still checked against it at
each run's first record. Run names: [README](README.md#a-discontinuous-edf-edfd).

All runs of a session must hold the same channels, at the same sampling rate and in the same unit.
step01 checks every run, including those an earlier step01 copied; when they differ, nothing in the
session is copied and the error lists the channels and runs concerned. Only kept channels count: an
electrode ignored in `_electrode_names.csv` plays no part, and a `stim_chans` channel missing from
some runs is a warning.

### Matching of channels names

When the recording and the anatomy file name an electrode differently (`LAIN` and `LAI`), unmatched
electrodes are paired by name similarity (at least `MIN_NAME_SIMILARITY`, 0.5) and contact count (the
smaller over the larger at least `MIN_CONTACTS_RATIO`, 0.5), both in `seegma/naming.py`. A pair is
only proposed. Decisions go to `<dest_dir>/sub-XX/sub-XX_electrode_names.csv`, with a figure in
`derivatives/<pipeline>/sub-XX/` showing where each electrode lies and which regions it crosses:
check the regions, not only the names. In the table, `ignored` also marks an electrode present in one
file only; in the window, a selected `[pair]` box turns green (a second click unmarks it).

Names are decided once per subject, over every recording step01 is about to copy (all its sessions
and runs: one window, one table), and for every subject before any copy. With `'interactive'` the
windows open subject by subject; with `'file'` every table is written and only the subjects already
decided are copied.

A recording that spells an electrode differently (`LTP_OCC` where the others write `LTP`) gets its
own proposal, so one anatomy electrode can take several recording names. When some recordings lack an
electrode, the figure gives the count (`1/2 recordings`) and the `recordings` column names them. Once
the subject has an EDF copy, a recording that needs a new decision stops step01: delete the subject's
copies and run step01 again so that all its recordings are decided together (the table keeps its
decisions).

Some IntrAnat exports number several leads under one prefix in hundreds (`L101`-`L115`,
`L201`-`L215`) where the recording names them apart (`l1_1`, `l2_1`). Each lead becomes an electrode
named after the prefix, the lead and `xx` (`L1xx`), proposed for the recording electrode with that
prefix and lead (`L1_` → `L1xx`); once validated, `l1_1` is written `L101` in the copy.

#### Pairs proposed from positions

Names cannot pair unrelated lists. sEEGma's localisation names electrodes after the surgical plan
(`LPI-STN`, `RSTG-PUL`, `1-RPI`), the UAB recordings and their VERA tables after another list (`STN`,
`PUL`, `RPIN`): the recording's `PUL` is the plan's `M`, yet resembles `RSTG-PUL`. A table that names
electrodes as the recording does and gives their contact positions (VERA's), set in the
`recording_anat_file` column of the preproc table, is paired with the anatomy file by position before
any name is compared (`pair_by_position` in `seegma/naming.py`, `position_proposals` in
[electrode_matching.py](../../preprocessing/functions/electrode_matching.py)).

Two contacts, one per table, are the same when each is the other's nearest, at most
`POSITION_MAX_MM` (2 mm) apart (why 2 mm: [constants.md](constants.md#step01-reading-and-export)).
Each table electrode goes with the anatomy electrode most of its contacts paired with, and the
numbering most of them agree on. The pair
is proposed when at least half its contacts (two at least) pair with that electrode, numbered alike,
and no more than a fifth of its paired contacts went elsewhere. It joins the usual table and figure,
with `position` in `paired_by` and, in `positions`, how many contacts matched and how far apart
(`13/14 at 0.10 mm`). Electrodes placed by position are not proposed by name.

The tables are compared in the first space they share: the patient's T1 (`MRI`, or the localisation's
`T1pre Scanner Based`), then `MNI`. When fewer than half the contacts match (`POSITION_MIN_SHARE`),
the tables are not in one space: nothing is proposed from positions, the log says so, and names are
proposed as usual. Two normalisations to MNI differ by several millimetres, about one contact spacing.
Four UAB patients whose VERA tables are in MNI pair few contacts within 2 mm (medians of 2.7 to 5.8 mm
to the nearest localisation contact in MNI), and an affine fit between the tables, tried by hand, put
PUL on M and STN on LPI-STN for ans906 but shifted contact numbers by one or two on several leads of
ans909, ans912 and ans913. In practice, positions are trusted in the T1. The log also lists electrodes
that positions pair but that are numbered differently, without proposing them (`contact k of the
recording is contact k+1 of the anatomy`: a pair renames the electrode and keeps the contact numbers),
and warns when an electrode named alike in both files lies on another anatomy electrode.

On ans903 (localisation against VERA, both in the T1), 98 % of the VERA contacts paired, and 16 VERA
electrodes were proposed by position at medians of 0.09 to 0.36 mm, where names proposed 14 and left
`LMC` and `RMC` unpaired. `RSTN` is proposed with 13 of its 14 contacts: VERA places `RSTN14` 1.4 mm
from contact 15 of the localisation.

#### Channels named after the inputs of the amplifier

Channels named after amplifier inputs (`C1` ... `C256`, some UAB exports) are renamed from the channel
map (`channel_map_file` in the preproc table) as soon as step01 opens the recording, before names are
paired and channels selected (`apply_channel_map` in `functions/channels.py`). Only the names change,
channels being read by their position in the file: the copy holds contact names and the unchanged
signal. The map gives each input's contact (columns `input` or `edf_channel`, and `contact`; other
columns are ignored, so an anatomy table holding both can serve). step01 stops on a missing column,
an input given two contacts or two inputs given one, a map none of whose inputs is in the recording
(another recording's map, or another spelling of the inputs), or a new name already taken by another
channel; an input missing from the recording is a warning.

#### Channel selection

In order:

1. A channel declared in `dict_chans` or `stim_chans` is kept with that type; any other is a
   candidate contact.
2. A candidate whose cleaned name, once electrode names are paired, is a contact of the anatomy file
   is `seeg`, or `ecog` when its electrode is in `cfg.ecog_electrodes` (a grid or strip,
   [below](#ecog-grids-and-the-common-average)).
3. Everything else is dropped and logged: amplifier channels, an unpaired implanted electrode, and a
   recorded contact the anatomy file does not describe, even on one of its electrodes.

### Channels renaming

Each electrode takes its anatomy-file name, whatever recording and spelling it comes from: once the
recording's `LTP` (or `LTP_OCC`) is validated as the anatomy's `LTP-Occ` (read `LTPOcc`), contact
`LTP3` is written `LTPOcc03`. A contact thus has one name in every file of the subject.

Hyphens are removed from anatomy-file names, since the pipeline writes bipolar pairs with them.
IntrAnat files list bipolar pairs themselves (`B01-B02`): a hyphenated row is read as a pair only when
it has exactly one hyphen and both halves are contacts of the same electrode in the file.

`cfg.channel_naming` normalises the names:

- `'grenoble'`, for Micromed montage names: the reference the amplifier appends is cut off, the name
  lower-cased, a prime electrode's apostrophe made `p`, and the contact number zero-padded to two
  digits (`o'1-G2` → `op01`);
- `'plain'`, for clean names: only the contact number is zero-padded (`PUL6` → `PUL06`).

Under either, a channel declared in `cfg.dict_chans` or `cfg.stim_chans` is not a contact and only
loses its reference (`MG-G2` → `MG`; `ECG1` stays `ECG1`). Another convention is a branch of
`normalise_channel_name` and its name in `NAMING_CONVENTIONS` (`library/seegma/naming.py`).

### Down-sampling

With `cfg.down_freq`, `scipy.signal.resample_poly` down-samples the signal after the invalid samples
are interpolated: a polyphase FIR low-pass (Kaiser window) filters and resamples in one pass, on
overlapping chunks whose overlaps are discarded, so only the very first and last samples of the copy
carry the filter's edge effect. Nothing above the new Nyquist frequency remains: at 512 Hz, trust the
signal up to about 200 Hz and the triggers to 2 ms.

### Triggers

Triggers are written into the EDF copy as annotations, read according to the format:

- a Micromed `.trc` or an `.edf` stores markers (a time and a text), all copied as they are, the code
  as text (`'1'`, `'2'`), without `original_mapping`;
- a BCI2000 `.dat` stores a state at every sample: step01 reads the state `event_code_dat`
  (`StimulusCode`, say), turns each rising edge into an event and names it through `original_mapping`
  (`'stim'`, `'resp'`).

A code absent from `original_mapping` is therefore dropped from a `.dat` copy but kept in a `.trc`
copy, and without `original_mapping` (no task) a `.dat` copy has no triggers. step02 reads both
kinds, by code or by name, against `original_mapping`.

## step02: triggers and behaviour (task)

### Events and trials

Events come from the EDF copy's annotations and, with `stim_chans`, from stimulus channels binarised
with hysteresis: a pulse starts above 60 % of the way from off to on and ends below 40 %
(`STIM_HYSTERESIS`), and a channel whose pulses stand less than 100 times above its noise yields none
(`STIM_MIN_CONTRAST`), both in `seegma/triggers.py`. A `stim_chans` channel is named as in the EDF
copy (`DC1` → `DC01`). When the levels are misjudged (a trigger line also carrying a sync wave), an
entry can set `'threshold'` (a pulse is where the channel is beyond it, in its unit), `'polarity'`
(`'positive'`: above, `'negative'`: below; required with a threshold) and `'min_pulse_s'` (the
shortest pulse kept, 0.01 s by default). Events from both sources are grouped into trials
and checked against `correct_sequence`; the first `nbTrials_train` trials are training. Every event
gets a trial (`behav_trial`, written `trial` in `events.tsv`) and a status (`trial_status`); none is
dropped.

**The trials.** With `correct_sequence`, a trial is a valid sequence of triggers. Every trial is
counted and paired with the behaviour through its epoching trigger (`trig_epochs`, plus the catch
triggers with `is_catch`), by the alignment below. Without `correct_sequence`, and for
stimulus-channel events (in no sequence), an event joins the last trial begun before it; a
stimulus-channel event, which can precede its annotation, first tries the nearest trial within
`min_inter_events`. An event more than `min_inter_bloc` after the last trial began belongs to none.

**The statuses.**

| `trial_status` | the event… | `behav_trial` |
|---|---|---|
| `good` | belongs to a trial the alignment paired with a behavioural row | that row's number (1 = first row) |
| `training` | belongs to one of the first `nbTrials_train` trigger sequences (only with `correct_sequence`) | 0 |
| `rejected` | is a task trigger (in `original_mapping`) in no valid sequence of `correct_sequence` | 0 |
| `unmatched` | belongs to a trial the alignment paired with no behavioural row (an extra trigger, triggers outside every block: a sound test, an aborted block) | 0 |
| `removed` | was taken out by a trigger correction (below) | 0 |
| `n/a` | belongs to no trial (a trigger outside the task, or more than `min_inter_bloc` after the last trial) | 0 |

`behav_trial` = 0 is written `n/a` in `events.tsv`. Only `good` events have behaviour, and step05_B
epochs only the epoching triggers of `good` trials. There are no other statuses; `training` and
`rejected` need `correct_sequence`, `removed` an accepted trigger correction, and `unmatched` a
behavioural file (without one, every trial is `good`).

### Pairing with the behaviour

`seegma.io.align.match_session` pairs the behavioural trials with the epoching triggers by dynamic
programming, in two stages.

**Blocks first.** The recorded triggers are cut into *groups* at gaps longer than `min_inter_bloc`: a
group may be a whole block, part of one (lost triggers) or none (a sound test, an aborted block).
Each behavioural trial's block comes from the `cfg.align_block` column or, without it, from cutting
the behavioural onsets at the same gaps. Blocks and groups are matched in time order: a block takes
one group, or several consecutive ones when lost triggers split it (at most `MAX_GROUPS_PER_BLOCK`,
3, in `seegma/io/align.py`), or none (no trigger recorded); a group may belong to no block.

**Then the trials of each block**, on two clock-free quantities: the onset-to-onset interval and,
when the behaviour holds it, the duration. A recorded trial lasts from its epoching trigger to the
last event of its `correct_sequence`; the behavioural duration column is the one with the smallest
median difference from these durations, if within `err` (otherwise durations are not used). A pair
scores from +1 (equal) to −1 (2 × `tol` apart or more, `tol` = 0.1 s), and an unpaired trial costs
`gap_penalty` (0.6), both arguments of `match_session`.

With clock-free quantities, a missing or extra trigger costs one trial wherever it is, instead of
shifting every later trial. Each block then gets its own offset and clock drift, split at its clock
steps, and `err` is checked on the residual. With `cmp_behav_ref` (a behavioural clock that restarts
at every trial) there is no onset to align on: trials are paired by position, and the fitted drift is
removed only up to `MAX_CLOCK_DRIFT_PPM` (200, in `functions/behavior.py`); beyond, it is a lost or
extra trial, not a clock.

`*_cmp_triggers_*_issues.txt`, written even without problems, gives the trial and trigger counts,
then one numbered problem per place, in time order, each explained: behavioural trials with no
trigger, pairs more than `err` apart, triggers with no behavioural trial (and how the numbering
shifts after them), and clock jumps. When every trial duration of the block agrees between recording
and behaviour within `DUR_TOL` (80 ms, `functions/trigger_alignment.py`), no trial was lost or added:
a clock jumped, most likely the behavioural wall clock, and the epochs are unaffected. Task triggers
in no `correct_sequence` follow as a warning, counted as a problem neither in the file nor in the
figure title.

### Trigger corrections

step02 proposes adding, from the behaviour, a trigger missing from the recording, and removing a
trigger with no behavioural trial: one row per correction in
`derivatives/beh/*_trigger_corrections.csv`, its `apply` column empty
([deciding](README.md#step02-triggers-and-behaviour-task)). An addition places the epoching trigger
where the behaviour puts it on the recording clock and, when `correct_sequence` ends the trial with
another trigger, that one too. A removal takes out the trigger and the rest of its trial. Corrections
stay visible: the `correction` column (`added`, `removed`) of the events file and `events.tsv`, the
`removed` status, and `trigger_added` in the step05_B epochs metadata
(`epochs[~epochs.metadata.trigger_added]` leaves those trials out).

### The intervals between triggers

The behaviour is aligned on the epoching trigger only, so another trigger late or early on every
trial (at Brno, the sound-end trigger 120 ms early) does not show there. Two ways to see it:

- `analyze_events_timings = True` compares every pair of triggers and plots their intervals
  (`stim_start` → `stim_end`, say, in `derivatives/ieeg/`), to compare with the task's expected
  values;
- `expected_intervals = {('stim_start', 'stim_end'): 2.0}` gives the expected value: each
  `stim_start` is paired with the next `stim_end`, and a median interval off by more than `err` is
  logged as a warning. `derivatives/ieeg/*_trigger_intervals.tsv` gives, per pair, the number of
  trials, the median, minimum and maximum interval, the offset (ms) and whether it is as expected.

## step03: channel quality

### Marking again

When runs of a session already have a bad-channels file, step03 asks once for the session whether to
mark them again; **No** keeps them, and a run that has its decision, table and spectra
(`run_is_checked`) is not read again. Without a window (a server, `MPLBACKEND=Agg`), they are marked
again. Each marking appends its decision to
`<dest_dir>/<study>_bids/derivatives/<pipeline>/sub-XX/ses-XX/ieeg/<run>_bad_channels.txt`; once the
session is checked, its decision is added as the last line, the one in force.

### Automatic marking

The thresholds are constants, the same for every study; their values and how they were chosen are in
[constants.md](constants.md#step03-channel-quality). The whole recording is judged in chunks
(`bad_chunk_sec`), each channel in each chunk. A contact is rejected when bad in more than
`bad_chunk_fraction` of the chunks, a scalp channel when bad over more than `scalp_bad_fraction` of
the recording. The `reason` column of `*_bad_channels.tsv` names the criterion met, `ied` for a
contact's IEDs ([below](#interictal-discharges-of-the-contacts)); in the tables of an older step03
that inspected each run, `visual` marks a channel marked by eye without being proposed.

**sEEG and ECoG contacts** are judged against the median of their type (`cfg.ecog_electrodes` types
a grid `ecog`, [below](#ecog-grids-and-the-common-average)): a grid and a depth lead differ in
amplitude, and one median would take the quieter type for dead or the louder for loud.

- `NaN`, `flat`: by pyprep;
- `hf noise`: pyprep's noisiness (high- over low-frequency amplitude), the line frequency and its
  harmonics notched first, at least `thresh_noise_ratio` times the median;
- `dead`: amplitude (RMS at 1-40 Hz, `AMPLITUDE_BAND` to `CONTACT_AMPLITUDE_LOWPASS` in
  `seegma/preprocess/data_quality.py`) below `thresh_dead_ratio` times the median;
- `loud`: that amplitude at least `thresh_loud_ratio` times the median, which the noise ratio misses
  for a contact loud at every frequency;
- `line noise`: line ratio (power at `line_freq` over the surrounding bands) at least
  `thresh_line_ratio` times the median: a floating or badly connected contact picks up far more mains
  than the others, which the notched noisiness no longer sees.

**Scalp EEG and EOG** (`reject_eeg`, `reject_eog`) are each judged alone, not against their type's
median: there are only a handful (three EEG, two EOG), so the median is one of them, a broken one
when two of three EEG are. The first criterion met is reported. An **EEG** is judged in 5-s windows
(`EEG_WINDOW_SEC`) on every criterion and rejected when more than `scalp_bad_fraction` of its windows
are bad: scalp defects come and go (loosening, rising impedance, saturation), and counting bad 5-min
chunks instead put two runs with as many bad windows on either side of the threshold. The 5-min
chunks then only bound memory. An **EOG** is judged chunk by chunk. Every scalp channel:

- `NaN`, `flat`: a NaN (for an EOG, a constant signal, by pyprep), or amplitude (1-40 Hz) below
  `thresh_flat`;
- `clipping`: more than `thresh_clip_scalp` of the samples held at one value for 50 ms or more
  (`STUCK_MIN_SEC`), as a saturated amplifier holds its limit;
- `dead`: amplitude below `thresh_dead_scalp` times the median amplitude of the scalp channels over
  the whole recording;
- `loud`: amplitude at least `thresh_loud_scalp_uv`, whatever the others.

Then an **EEG**, on measures independent of its reference: an EEG referenced to an intracranial
contact, as in Grenoble, carries that contact's large signal below 40 Hz, where a broken EEG then
looks healthy.

- `thick trace`: RMS at 45-200 Hz in the window, mains and harmonics included, above
  `thresh_thick_eeg` (uV; 1-s Welch segments): a badly attached electrode picks up mains and noise;
- `bursts`: standard deviation (1-40 Hz) at least `burst_ratio_eeg` times the median of the EEG in
  the same window, an electrode coming loose for a few seconds. Not judged with fewer than three EEG.

Each window's measures and verdict go to `<run>_scalp_windows.tsv` (`onset_sec` from the start of the
recording, `reason`, `amp_uv`, `ratio`, `thick_uv`, `held`), to try a threshold without reading the
signal again; in `*_bad_channels.tsv`, each chunk gives the commonest reason of its bad windows.

Then an **EOG**, by the rule EEG and EOG shared before (not recalibrated since): `loud` from
`thresh_loud_scalp` times the scalp median amplitude (the montage level), `slow amplitude` (RMS at
0.3-5 Hz above `thresh_slow_scalp`, uV), `hf noise` (pyprep's noisiness, line noise notched, above
`thresh_noise_scalp`). The two EOG are not judged as a pair: step05_A uses their difference when both
are kept, the remaining one otherwise (`yasa_eog`).

For each scalp channel, `*_bad_channels.tsv` gives the median over chunks of its amplitude
(`scalp_amp_uv`; `scalp_amp_x` against the scalp median), slow amplitude (`scalp_slow_uv`) and
noisiness (`scalp_noise`); for an EEG, the median thickness of its windows (`eeg_thick_uv`) and the
share with a burst (`eeg_burst`); and the chunk duration (`chunk_sec`).

**Over the session.** The runs of a session are analysed together, so a channel bad in one run is
left out of all; contacts, rarely bad over a stretch only, follow this rule. A scalp EEG or EOG is
instead judged over the session once all its runs are checked (`check_session_quality`), on the share
of the session it is bad over, runs pooled: its bad windows (EEG) or chunks (EOG), the whole of a run
where the visual inspection marked it unproposed, nothing in a run where the inspection kept it
though proposed. Above `scalp_bad_fraction` (the share that rejects it from a run) it is bad in every
run, otherwise kept in every run, even one where it was bad. This decision is added as the last line
of `*_bad_channels.txt` (method `session`, read by step04), under the run's own decision, which
step03 shows again when asking whether to mark the run again. `<session>_scalp_night.tsv` gives each
channel's share (`share`; `share_auto` by the measures alone, whatever the inspection), and
`<session>_scalp_bad_periods.tsv` the bad stretches, by the measures, of the channels kept (run,
onset and duration from the start of its signal or, for a task, of its blocks, reason, and the run's
decision: `auto`, `kept by eye`, `bad by eye`). If every EEG is bad for the night, none is kept for
the scoring. A table of a step03 older than `chunk_sec` gives its chunk duration by the chunk starts;
when a run has no table, or one chunk and no `chunk_sec`, the session's scalp channels are bad in all
runs when bad in one.

**Measures that reject nothing**, possibly removed in a later version, help check a contact
afterwards. All are in `*_bad_channels.tsv`: each contact's 1/f slope; its correlation with its shaft
neighbours (the higher of the two, 1-30 Hz: about 1 for a bridged pair, near 0 for a broken contact);
and, from its mean PSD over the recording (summed chunk by chunk: one spectrum per contact whatever
the duration), the distance of its shape from the contacts' median spectrum (dB, level removed), each
band's share of 1-40 Hz (delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-40 Hz), and the slope
and offset of its 1/f fit. No figure is drawn per run, since the decision is the session's;
`seegma.preprocess.data_quality.save_channel_metrics` draws these measures from a table.

### Interictal discharges of the contacts

With `detect_ied_chans` (default), step03 detects each contact's interictal discharges (IEDs) over
the whole run (the step01 EDF copy, a task's blocks included, as step06 sees them), after the
automatic marking. The detector sees the contacts not proposed for noise (a broken contact would
enter the reference in full) minus their common average, line noise notched, in 300-s chunks
(`IED_CHUNK_SEC` in `functions/ied_detection.py`), with 15 s on each side read and discarded
(`JANCA_MARGIN_SEC` in `seegma/preprocess/ied.py`). The chunks are the same on every machine, since
where the junctions fall can move a detection. Fewer than two contacts left is an error (no common
reference). Each contact's rate over the run goes to `*_bad_channels.tsv` (`ied_per_min`, empty for a
channel not examined). With `reject_ied_chans`, a contact at `ied_chans_rate` (20) IEDs per minute or
more is proposed bad, reason `ied`, only when the bad channels are marked again; the visual
inspection has the last word. No threshold is standard in the literature, and IEDs are more frequent
in deep sleep, so one rate rejects more contacts on a night than on a task done awake. Once the session is
checked, the contacts' rates over it, run after run on the recording clock, are drawn for every
contact examined (`<session>_ied-<tag>_contacts.png`) and without the session's bad channels
(`<session>_ied-<tag>_contacts_kept.png`).

AiED (Quon et al. 2022) is a network trained on discharges, thresholded on the probability of one
(`ied_aied_threshold`, 0.7); it needs `torch` and `torchvision`, in the seegma environment. It is the
detector of every study, so that IEDs compare across studies. Janca's detector (Janca et al. 2015),
kept in the library for the benchmarks, has no model of a discharge: any brief transient rich in high
frequencies passes it, artefacts, noisy contacts and, in sleep, the sharp part of K-complexes, vertex
waves and spindles. On sleep sEEG with expert-marked discharges, the two find as many IEDs for as
many false at their defaults (`benchmarks/README.md`): the threshold sets the balance. Choose it by
eye on a few recordings, then keep it for the study.

**What is read back.** Detections are written beside the bad-channels file:
`<run>_ied-<tag>_detections_contacts.tsv` (contact, time, AiED's `p_ied`), with a `.json` giving the
detector and its settings, montage, line frequency, contacts, signal length, EDF copy (size and time
of last change), clock time of its first sample and date; and `<run>_ied-<tag>_rates_contacts.tsv`.
A step03 asking again for the same detection on the same contacts of the same copy reads them back,
so another `ied_chans_rate` detects nothing again; other contacts (another noise rejection) or
another copy are detected again. AiED also writes every candidate of its template with its
probability, whatever the threshold (`<run>_ied-aied-car_candidates_contacts.tsv` and `.json`, no
threshold in the tag): another `ied_aied_threshold` on the same contacts and copy keeps those above it
without rerunning the classifier, minutes instead of hours for a night. step06 reads them the same
way when it takes over the detection.

**The montage.** The detector sees the good contacts minus their common average (`ied_montage =
'car'`, a constant), the montage AiED was trained on. The code also knows `'cmr'` (minus their
median) and `'bipolar'`, on which a discharge reaching both contacts of a pair would cancel and be
missed.

**Cores and memory.** AiED is slow: a night of 100 contacts takes hours on one core. It runs one
worker process per core of `cfg.n_jobs`, with the same detections on one core or several. With
`'nice'` (every core, the step at lower priority) or `None` (free cores minus two), the workers are
capped at what `WORKERS_MEMORY_FRACTION` (0.5) of the RAM then available holds at
`AIED_WORKER_BYTES` (512 MB) each (`seegma.io.ondisk.plan_cores`; one worker scoring 300 s at
2048 Hz measured 380-400 MB); the log gives the number and which limit held. A number is used as
given, with a warning when memory holds fewer.

### Visual inspection

With `visual_inspection`, `inspect_session` opens the browser on the whole session once its runs are
checked, reading the runs' EDF copies as it goes (`mne.concatenate_raws`; only the scalp channels are
loaded, to filter the EOG). With EOG, the scalp channels come first in a window of their own (with the
bipolar EOG when there are two), since the browser applies one filter to all it shows and the EOG
low-pass would hide the contacts' noise. A channel marked is bad in every run, one kept in none: the
session is inspected, not each run, because its decision is the one in force.

Under the signals, a panel (`add_quality_panel`, on the browser's time axis) shows one line per scalp
channel and per contact bad somewhere, red where the automatic rejection found it bad (5-s windows for
an EEG, chunks otherwise, the whole run for a contact proposed for its IEDs) and grey elsewhere; or,
for the contacts, how many are bad at each moment. It reads mne-qt-browser internals, as the step05_A
hypnogram does; another browser shows the window without it.

The decision goes to `<session>_bad_channels_session.txt` (the automatic decision, then the
inspection's as the last line, `visual (the inspection of the session)`, read by step05_B) and as the
last line of each run's bad-channels file (read by step04): the run's own channels the inspection
kept bad, plus those it added. When the runs are not marked again, the last inspection's decision is
pre-selected and stands when no window opens; when they are marked again, the automatic decision
does.

## step04: BIDS dataset

### What step04 writes

Each run is written to `<dest_dir>/<study>_bids/` in two passes: mne-bids (`write_raw_bids`) writes
it from the EDF copy, once step04 has typed and placed the channels, marked the bad ones and, for a
task, added the events; step04 then fills what mne-bids leaves empty or gets wrong and adds its own
columns (`seegma.bids`: `write_bids_run`, `complete_events_tsv`, `note_channel_status`,
`note_interpolated_channels`, `note_in_scans`, `write_dataset_info`).

In the tables, *BIDS* is the level the iEEG-BIDS specification sets (REQUIRED, RECOMMENDED,
OPTIONAL); *added* marks a column outside BIDS, allowed when the file's json sidecar describes it;
"mne-bids + step04" means step04 corrects or fills what mne-bids writes.

The signal, `ieeg.edf` (REQUIRED), is the step01 EDF copy, copied byte for byte by mne-bids, never
re-encoded. It keeps the source markers and no bad channels: `channels.tsv` and `events.tsv` are the
reference, applied by `mne_bids.read_raw_bids`.

#### `ieeg.json`: the recording

| Field | BIDS | Written by | Taken from |
|---|---|---|---|
| `TaskName` | REQUIRED | mne-bids | `cfg.task` |
| `SamplingFrequency` | REQUIRED | mne-bids | the EDF copy |
| `PowerLineFrequency` | REQUIRED | mne-bids | `cfg.line_freq` |
| `iEEGReference` | REQUIRED | step04 | the preproc table's `ieeg_reference` column, one value per patient (`n/a` and a warning when empty) |
| `SoftwareFilters` | REQUIRED | step04 (mne-bids writes `n/a`) | what step01 did, from what it left: the down-sampling (copy rate vs. source rate) and the interpolation of NaNs / extreme values (its reports in derivatives) |
| `RecordingDuration` | RECOMMENDED | mne-bids | the EDF copy |
| `SEEGChannelCount`, `EEGChannelCount`... (one field per channel type) | RECOMMENDED | mne-bids | the EDF copy, channels typed by `cfg.dict_chans` |
| `HardwareFilters` | RECOMMENDED | step04 | each filter from the source file when it states it (`.trc` header, `.edf` prefiltering field, `.vhdr` channel table, `Dsp` fields of the `.ncs` of a Neuralynx folder; no reader yet for `.fif` or a BCI2000 `.dat`: [upgrade.md](upgrade.md)), else `cfg.hardware_filters`. Applied: its cutoff; high-pass not engaged: cutoff 0 (no high-pass, as in `low_cutoff`); low-pass not engaged, or filter unknown: left out. Left out entirely when nothing is known |
| `TaskDescription` | RECOMMENDED | step04 | `cfg.task_description`; left out when empty |
| `Manufacturer` | RECOMMENDED | step04 | what the recording states (first word of `AcquisitionSystem` for a Neuralynx folder; a `.trc` names its amplifier by a code only), else `cfg.manufacturer`, the log noting when the two disagree; `n/a` when neither says |
| `ManufacturersModelName` | RECOMMENDED | step04 | the rest of `AcquisitionSystem` for a Neuralynx folder (`ATLAS`); left out otherwise |
| `SoftwareVersions` | RECOMMENDED | step04 | the `ApplicationName` of a Neuralynx folder (`Pegasus 2.3.1`); left out otherwise |
| `ElectrodeManufacturer` | RECOMMENDED | step04 | `cfg.electrode_manufacturer`; left out when empty |
| `Instructions` | RECOMMENDED | step04 | `cfg.instructions` (one text, or one per run); left out when empty |

#### `channels.tsv`: one row per channel

| Column | BIDS | Written by | Taken from |
|---|---|---|---|
| `name` | REQUIRED | mne-bids | the EDF copy |
| `type` | REQUIRED | mne-bids | `cfg.dict_chans` |
| `units` | REQUIRED | mne-bids | the EDF copy |
| `low_cutoff` | REQUIRED | mne-bids + step04 | the amplifier's high-pass (`HardwareFilters`, above); 0 when not engaged, `n/a` when unknown (the pipeline applies no high-pass) |
| `high_cutoff` | REQUIRED | mne-bids + step04 | the amplifier's low-pass (`HardwareFilters`, above), or the Nyquist frequency of the EDF copy (half its sampling rate, below the anti-aliasing of step01's down-sampling when there was one) when that is lower or the amplifier's is not engaged or unknown |
| `status` (good / bad) | OPTIONAL | mne-bids | step03's bad channels (last line of the bad-channels file) |
| `status_description` | OPTIONAL | step04 | why each channel is bad (`reason` in step03's `*_bad_channels.tsv`), and what step01 interpolated in it (its reports) |

#### `electrodes.tsv` + `coordsystem.json`: the contact positions

Both REQUIRED, each `electrodes.tsv` with its `coordsystem.json`; both names carry the coordinate
space, `space-<iEEGCoordinateSystem>` (`sub-01_ses-01_space-MNI152NLin2009cAsym_electrodes.tsv`).

**`electrodes.tsv`: one row per contact**

| Column | BIDS | Written by | Taken from |
|---|---|---|---|
| `name` | REQUIRED | mne-bids | the EDF copy |
| `x`, `y`, `z` (one column per axis, in mm) | REQUIRED | mne-bids + step04 (mne-bids writes metres) | the anatomy file's position column (`MNI` or `MRI`), which **must be in millimetres** (step04 stops on positions that look like metres). mne works in metres: step04 divides the positions by 1000 for mne, mne-bids writes them in metres, then step04 writes them back from the anatomy file's own values, in mm |
| `size` | REQUIRED | mne-bids | `n/a` (the pipeline does not know a contact's surface) |

**`coordsystem.json`: the space of the positions**

| Field | BIDS | Written by | Taken from |
|---|---|---|---|
| `iEEGCoordinateSystem` | REQUIRED | mne-bids + step04 (mne-bids always writes `fsaverage`, see the limitation below) | `cfg.coord_space`: the BIDS name of the template the positions were normalised to or, for positions in the patient's own T1 (column `MRI`), `ScanRAS`, `ACPC` or `Other` (checked against the column, see *When step04 stops*). Empty when the template is unknown: it defaults to `Other`, and `cfg.coord_desc` should then say what is known of the positions (below) |
| `iEEGCoordinateUnits` | REQUIRED | step04 | always `mm`, the unit required of the anatomy file (checked by step04) |
| `iEEGCoordinateSystemDescription` | RECOMMENDED (REQUIRED when the space is `Other`) | mne-bids + step04 (mne-bids writes the description of `fsaverage`, see the limitation below) | `cfg.coord_desc`. Empty: the official BIDS description of the space (`iEEGCoordinateSystem`) or, when the space is `Other`: "Unknown. The contact positions are in the coordinate frame declared, but the template they were normalised to was not declared (no coordinate space and no description were given)." |

**Limitation of mne-bids 0.19** (why step04 sets the space). mne knows coordinate frames, not BIDS
templates: step04 can only hand it the positions as MNI coordinates, in the frame `mni_tal`
(`cfg.coord_frame`), which thirteen BIDS templates share (MNI305, the MNI152 family,
`IXI549Space`…), and mne-bids always writes `fsaverage`, that is `MNI305`. Giving mne-bids the
template (`BIDSPath(space=...)`) does not help: mne-bids 0.19 then puts `space-` in the name of every
file of the run, `_ieeg.edf` and `_channels.tsv` included, which BIDS does not allow. step04 therefore
lets mne-bids write `fsaverage`, then renames the two files and writes the `cfg.coord_space` template,
with its description, in `iEEGCoordinateSystem`.

#### `events.tsv` + `events.json`: the events

OPTIONAL, written only when `cfg.has_task`, from step02's events file.

| Column | BIDS | Written by | Taken from |
|---|---|---|---|
| `onset` | REQUIRED | mne-bids | the event's sample in the EDF copy divided by that file's sampling rate: seconds from the start of the recording |
| `duration` | REQUIRED | step04 (mne-bids writes 0 everywhere) | `cfg.events_tsv['duration']`: a fixed value or a behavioural column; else the pulse measured on the stimulus channel; else `n/a` |
| `trial_type` | OPTIONAL | mne-bids | the trigger's name in `cfg.original_mapping` or, for a trigger detected on a stimulus channel, that channel's name in `cfg.stim_chans` |
| `value` | OPTIONAL | mne-bids | the trigger's code in `cfg.original_mapping`, or the event_value of its channel in `cfg.stim_chans` |
| `sample` | OPTIONAL | mne-bids | the event's sample in the EDF copy |
| `channel` | OPTIONAL | step04 | the stimulus channel the event was detected on |
| `trial` | added | step04 | the event's behavioural trial: its row, from 1, in step02's behavioural table |
| `trial_status` | added | step04 | the status of that trial (`good`, `training`, `rejected`...): see [step02, *The statuses*](#step02-triggers-and-behaviour-task) |
| `correction` | added | step04 | `added` / `removed` for a corrected trigger: see [step02, *Trigger corrections*](#step02-triggers-and-behaviour-task) |
| the behavioural columns | added | step04 | `cfg.events_tsv['columns']`: columns of step02's behavioural table, also listed in `cfg.columns_behav`. Include every trial variable of interest (conditions, responses, ratings…): step05_B copies them into the epochs metadata, so that the epochs file holds everything the analysis needs |

`events.json` describes every column step04 adds, as BIDS recommends. Without a task there is no
step02 events file, and the dataset holds the continuous signal only.

#### `scans.tsv`: one row per run of the session (OPTIONAL)

| Column | BIDS | Written by | Taken from |
|---|---|---|---|
| `filename` | REQUIRED | mne-bids | the run's EDF in the dataset |
| `acq_time` | OPTIONAL | mne-bids | the start date in the EDF copy's header |
| `run_label` | added | step04 | `cfg.run_labels`, only when set |

#### `dataset_description.json`: the dataset

REQUIRED, at the dataset root.

| Field | BIDS | Written by | Taken from |
|---|---|---|---|
| `Name` | REQUIRED | mne-bids + step04 (mne-bids writes `[Unspecified]`) | `cfg.study` |
| `BIDSVersion` | REQUIRED | mne-bids | the BIDS version mne-bids writes to |
| `Authors` | RECOMMENDED | mne-bids + step04 (mne-bids writes two placeholder authors) | `cfg.authors` |

#### `participants.tsv`: one row per subject

RECOMMENDED, at the dataset root.

| Column | BIDS | Written by | Taken from |
|---|---|---|---|
| `participant_id` | REQUIRED | mne-bids | `sub-` + the preproc table's `patient_number`, on two digits (`sub-02`) |
| `age` | RECOMMENDED | step04 (mne-bids writes `n/a`) | the preproc table's `age` column |
| `sex` | RECOMMENDED | step04 (mne-bids writes `n/a`) | the preproc table's `sex` column |
| `hand` | added by mne-bids (BIDS names it `handedness`) | step04 (mne-bids writes `n/a`) | the preproc table's `hand` column |
| `weight` | added by mne-bids | step04 (mne-bids writes `n/a`) | the preproc table's `weight` column |
| `height` | added by mne-bids | step04 (mne-bids writes `n/a`) | the preproc table's `height` column |

A subject has one preproc-table row per session; for each column, the first value filled in is taken.

### When step04 stops

step04 stops when:

- the EDF copy holds a channel step01 would no longer keep, because the anatomy file or `cfg.py`
  (`dict_chans`, `stim_chans`) changed since step01 wrote the copy (an electrode removed from the
  anatomy file, say). Delete the copy and run step01 again, then step03;
- an electrode name is left to decide (step01);
- the anatomy file does not exist, or its positions look like metres (they must be in millimetres);
- `cfg.coord_space` is not a BIDS coordinate space (the 40 names of
  `mne_bids.config.ALLOWED_SPACES['ieeg']`);
- `cfg.coord_space` contradicts the anatomy file's column (`seegma.bids.check_positions_space`):
  positions in the patient's own T1 (column `MRI`, `create_anatomy_file_from_vera.py`) under a
  template name, or without a `cfg.coord_desc`; positions normalised to a template (column `MNI`)
  under `ScanRAS` or `ACPC`;
- step03 has not run (no bad-channels file);
- `cfg.py` names triggers and step02 has not run (no events file);
- `cfg.py` has no task but the run's `events.tsv` was written for a task (it has a `trial_status`
  column), so rewriting the run would lose its events. This happens when a configuration without a
  task takes the continuous envelopes of a task recording, which runs step05_B only
  ([step05_B, *Continuous envelopes of a task recording*](README.md#step05_b-bipolar-montage-band-envelopes-and-epochs)).
  A night's markers, which mne-bids also writes to `events.tsv`, have no `trial_status` and do not
  stop it.

### BIDS validator

Once every run is written, step04 runs the BIDS validator on the whole dataset, when it is installed
(`deno install -ERWN -g -n bids-validator jsr:@bids/validator`, which needs [Deno](https://deno.com)).
Its output goes to `derivatives/<pipeline>/bids_validator.txt` and the verdict to the console; errors
are reported but do not stop the step. Without the validator nothing is written: the console says
how to install it, and the dataset folder can be checked in the browser at
https://bids-standard.github.io/bids-validator/ (the files are not uploaded).

## step05_A: sleep stages

### The two automatic methods

step05_A scores each 30 s epoch (`EPOCH_SEC` in `seegma/sleep/sleepseeg.py`) of a night with two
methods.

**SleepSEEG** (von Ellenrieder et al. 2022, v2.2, ported from MATLAB with its pretrained models,
`library/seegma/sleep/`) scores bipolar sEEG channels, each good contact minus the next on its
electrode. It uses the 'BEA' models (*blind to epileptic activity*), trained on every channel,
epileptic ones included, so no channel is left out for its epileptic activity (`Version`
`'2.2 (BEA)'` in the scoring json); the 'EEA' models (*excluding epileptic activity*) were trained
on channels with fewer than 1 IED a minute. Its features are normalised over the night, so the runs
of a session are scored together, with statistics over every run or over the runs
`cfg.sleep_night_runs` names. A channel bad in one run is left out of all runs, as in step05_B.

**YASA** (Vallat & Walker 2021) scores the scalp EEG in `cfg.yasa_eeg`, with the EOG
(`cfg.yasa_eog`: `True`, the difference of the two, or the one left when the other is bad; a name,
that EOG; `False`, none), the EMG (`cfg.yasa_emg`) and, when the preproc table gives both, age and
sex (sex from its first letter, M or F), which its classifier takes as features; without them, YASA
uses a classifier trained without them, slightly less accurate. YASA is part of the `seegma`
environment ([install.md](../install.md)); without it, SleepSEEG scores alone and
`sleep_scoring_method` `'both'` or `'yasa'` stops before anything is computed.

With `yasa_scope = 'night'` (default), the scalp signals of the runs, each cut into its own epochs,
are concatenated and scored in one call. YASA z-scores each feature over the recording it gets
(robust z after a 7.5 min smoothing) and uses the time since its start, so a run scored alone is
scaled on itself and restarts at zero. YASA ignores the gaps between runs and `sleep_night_runs`,
and uses the EOG or EMG only if every run has it. `yasa_scope = 'run'` scores the runs separately,
to reproduce an earlier scoring; the two have not been compared against an expert's scoring.
`YASA.Scope` in the json records the scope.

Every method is written, so `sleep_scoring_method` can change without scoring again.

### The sets of the sleep stages

Each run of step05_A writes a numbered set: `<session>-NN_sleepstages.tsv`, its `.json`, the tables
beside it and the figures `<session>-NN_*.png`. `<session>_sleepstages_sets.tsv` gives one row per
set: every setting it depends on, the code (`code_fingerprint`), the BIDS file of each run, the
date and commit. Running again with the same settings rewrites that set. Any other change makes the
next one, and the earlier sets are kept. Its row is written last, so a set left unfinished is never
read, and a new set that stops has its files removed. step05_B and step06 read
`sleep_scoring_set` (`None`: the last complete set; `seegma.io.epochs.find_sleep_stages`) and say
which set in their log; a task's set of epochs is tied to its table by `sleep_stages_input`. A night
scored before the sets is read as it is, and becomes set 01 at the next run of step05_A: its files
are renamed and its row is filled from its `.json` (`commit` `unknown`).

A set that scores SleepSEEG keeps `<session>-NN_sleepseeg.npz`. It holds SleepSEEG's columns, each
bipolar channel's own stage, the standard deviations of the sEEG windows (the sEEG stability of every
method is measured on them, within that method's stages), the sEEG spectra (`psd_chans`), and the
settings SleepSEEG depends on: the BIDS files, the channels left out, `channel_naming`, `line_freq`,
`sleep_epoch_start`, `sleep_night_runs`, `artefact_window` and `sleep_scoring_all_channels`. A later
set takes SleepSEEG from it instead of reading the sEEG again, so only the scalp EEG is read.
`sleepseeg_set` chooses where SleepSEEG comes from:

- `None` (default): the last set whose SleepSEEG has the same settings. When none has, SleepSEEG is
  scored again and the log says which setting differs.
- A number: that set's SleepSEEG. step05_A stops when its settings differ.
- `'new'`: SleepSEEG is scored again.

The code is not among these settings: a SleepSEEG scored by an older commit is reused, and each set
records its commit. The `sleepseeg_from` column of each row names the set whose SleepSEEG it holds;
`SleepSEEG.FromSet` in the `.json` says the same when it is another set. Sets made before
2026-11-23 keep no `.npz`, so their SleepSEEG cannot be reused.

### Comparison with an expert's scoring

`cfg.sleep_expert_file` names the file, with `{sub}` and `{ses}`: one per night, tab, comma or
semicolon separated, one row per epoch.

| column | |
|---|---|
| the stage | required: `W`, `N1`, `N2`, `N3`, `R` or `REM`; Rechtschaffen & Kales `S1`-`S4` (`S3`, `S4` read as `N3`); or the pipeline codes, 0 (wake) to 4 (REM). Empty, `n/a`, `?`, `-1`, `art` or `MT` (movement time): unscored |
| `onset` (s from the run's first sample) | needed only when the scoring starts later or skips epochs. Without it, epochs follow one another from 0 (0-30 s, 30-60 s…), and `cfg.sleep_epoch_start` must be 0 (with `automatic_scoring = True`) |
| `duration` (s) | 30 when absent. Only 30 s epochs can be compared with SleepSEEG and YASA; with `automatic_scoring = False`, any length (20 s, say), varying or not |
| `run` (`01`, `1`) | when the night has several runs |

A plain list of stages, one per line, header optional, is read as 30 s epochs from 0 (a one-run
night scored from its first sample). Overlapping epochs within a run are refused.
`cfg.sleep_expert_labels` maps other labels (`{'5': 'REM', 'X': None}`, `None`: unscored). A numeric
file is read as pipeline codes, so REM coded 5 needs `{'5': 'REM'}`, and a 4 that is Rechtschaffen &
Kales stage 4 needs `{'4': 'N3', '5': 'REM'}`. An unknown label stops the night, naming it.

With `automatic_scoring = True`, each pipeline epoch is matched with the expert epoch starting
within 10 ms of it (`cfg.sleep_epoch_start` aligns the grids); when none matches in a run, step05_A
stops the night, giving both first onsets (1.25 s against 0 s, say). The agreement with SleepSEEG
and YASA (share of the epochs both scored on which they agree, and Cohen's kappa) goes to the
tracking table (`s05a_agreement_expert_sleepseeg`, `s05a_kappa_expert_sleepseeg`, `_yasa`) and the
`.json` (`Expert`), the confusion matrices to `figures/<session>_confusion_expert.png` and
`_confusion_expert_yasa.png` (YASA, when it ran). With `automatic_scoring = False`, the expert's
epochs are used as given and `cfg.sleep_epoch_start` is not read.

### Signal and epochs

Each channel is demeaned, notched at `line_freq` and its first two harmonics (±2 Hz), and resampled
to 256 Hz. Each epoch is scored with a 1.25 s margin on either side (`MARGIN_SEC`). The first epoch
of each run starts:

| `sleep_epoch_start` | first epoch |
|---|---|
| `0` (default) | with the run: the grid of a scoring made on the recording (an expert's). Its margin before is the mirror image of the run start; only that epoch is affected, and the log says so |
| `'run'` | at 1.25 s; nothing is padded |
| `'sleepseeg'` | at the next :29 or :59 s of the recording clock: the grid of SleepSEEG and the MATLAB pipeline ("for compatibility with Stellate", says its code; the scoring of an epoch is unchanged) |
| a number | at that many seconds |

YASA's signal is cut to SleepSEEG's epochs, so both score the same epochs. On YASA's EEG, low-passed
at 40 Hz, each epoch gets an artefact index: the largest |z| among its 5 s windows, the log10
standard deviation of each window being z-scored over all windows of the epochs YASA put in the same
stage. Above `thresh_reject_eeg`, SleepSEEG's stage replaces YASA's (`stage_PSG_corrected`).

### Stability of the sEEG

`stability_SEEG_both`, `stability_SEEG_sleepseeg`, `stability_SEEG_yasa`, `stability_SEEG_expert`
(`seegma.sleep.hypnogram.stability_index`) give, in SD, how far the sEEG of an epoch is from its
usual level in the stage each method gives it: the same index on each SleepSEEG bipolar channel
(windows of `artefact_window`; a flat window counts as infinite), then the median over channels.
step05_B uses it to find the night's baseline ([below](#the-baseline-period-of-a-night)). It is also
computed with `automatic_scoring = False`.

### The controls of the scoring

None of these changes a stage (files: [README](README.md#step05_a-sleep-stages)).

**SleepSEEG's confidence.** Its first classifier gives, per bipolar channel, the posteriors of wake,
N2, N3 and REM (summing to 1). Their means over channels are `post_SEEG_wake`, `_N2`, `_N3`, `_REM`;
the highest gives the stage, and `probStage_SEEG` is its posterior (0 when no channel scored). A
two-class classifier of the stage found (wake, N2 or REM) against N1 then makes the epoch N1 when
the probability of that stage is below 0.5 (`seegma.sleep.sleepseeg._decide`); the table gives the
N1 probability (`post_SEEG_N1_vs_wake`, `_N1_vs_N2`, `_N1_vs_REM`). N3 is never tested, as in
SleepSEEG.m, whose `sa==4` is N2 once its codes are shifted. For an N1, `probStage_SEEG` is thus not
its confidence; `seegma.sleep.quality.stage_confidence` gives the probability of the deciding test,
drawn in `_probabilities.png`. YASA's stage probabilities are `post_PSG_<stage>`
(`yasa_stages(with_proba=True)`).

**Single channels.** SleepSEEG also scores the night from each bipolar channel alone, with the same
rule (`score_night(per_channel=True)`). `channel_agreement` gives each channel's share of its scored
epochs on which it gives the night's stage, overall and per stage (`_channel_agreement.png`,
`ieeg/<session>_channel_agreement.tsv`; the log names the good channels below 0.5). A channel that
disagrees all night is epileptic, noisy, or elsewhere. `sleep_scoring_all_channels` scores the night
again with the session's bad channels included (`stage_SEEG_allchans`; agreement with the night in
the sidecar, `AllChannels`, and the tracking table), to show what leaving them out changes; the
stages kept still exclude them.

**Through the night.** `hourly_stability` gives, per hour (epochs end to end), each method's median
confidence (SleepSEEG's from `stage_confidence`), the share of epochs both methods scored on which
they agree, and the mean share of bipolar channels giving the night's stage (`_stability.png`, with
the stacked posteriors and YASA's hypnodensity; `_stability.tsv`). A degrading scoring shows as a
slope.

**Spectra.** Epoch spectra (Welch, 2 s segments, 0.5-40 Hz, in dB, on the scoring signal: notched,
256 Hz) are averaged per stage of `sleep_scoring_method`, with their standard error
(`seegma.sleep.quality.stage_psd`), per good scalp EEG (`_psd_scalp.png`) and, with `psd_chans`, per
region of the anatomy file (column `psd_atlas`; the bipolar channels with both contacts in it:
`_psd_regions.png`); values in `ieeg/<session>_psd.tsv`. `_spectrogram.png` is YASA's spectrogram of
its EEG (`yasa.plot_spectrogram`), and `_spectrogram_seeg.png` (with `psd_chans`) the epoch spectra
averaged over the good bipolar channels. YASA's figures are skipped, with a log message, when yasa
cannot be imported or is older than 0.7.

**Statistics.** `ieeg/<session>_sleepstats.tsv` (`seegma.sleep.quality.sleep_statistics`) gives, per
method, the epochs, minutes and share of each stage, sleep onset as step05_B finds it
([below](#the-baseline-period-of-a-night)), and the latencies of the first N2 and first REM from it,
on the night clock; beside them, YASA's own statistics (`yasa.Hypnogram.sleep_statistics`), counted
from the start of the recording as the AASM defines them.

### Comparison with the MATLAB pipeline

On one night, the stages differ from the MATLAB pipeline's on under 1 % of the epochs, all
ambiguous; docs/PROVENANCE.md (sleep) says why. `python benchmarks/compare_sleep_scoring_matlab.py`
repeats the comparison for the sessions `cfg.py` selects, with `sleep_epoch_start = 'sleepseeg'` so
that the grids match.

## step05_B: bipolar montage, band envelopes and epochs

### The sleep stages of step05_A

Without a task, step05_B writes no stage: [step06](#step06-bad-epochs) reads those of
`sleep_scoring_method` in the step05_A table. The bipolar signal does not depend on the method, so
changing it needs no new 90 GB set; the envelopes do with a `'last_wake'` baseline
([below](#the-baseline-period-of-a-night)), and step05_B must then run again before step06. step05_B
shows the method's stages (annotations `stage/...`) in the baseline windows and logs the share of
each stage in the baseline period, with a warning when it is not all wake. With
`automatic_scoring = False`, the expert's stages are used whatever `sleep_scoring_method` says;
returning to an automatic method needs step05_A run again with `automatic_scoring = True`. A method
the table does not hold (YASA did not run, no expert, a table from an older step05_A) stops the
night, saying what to do.

### The stage of the epochs of a task recorded during sleep

With `sleep_task = True` (stimuli during the night, a nap with a task), step05_A runs first and
scores all runs of the session as one night, awake task runs included. step05_B cuts the epochs as
for any task and adds to their metadata the stage at trigger onset (`sample / sfreq` from the run
start, like the table's `onset`) for each method the table holds: `stage_both`, `stage_sleepseeg`,
`stage_yasa`, `stage_expert`. The stage is that of the 30 s epoch holding the trigger (on a
boundary, the second), copied as it is, `disagreement`, `artefact` and `unscored` included; a
trigger outside every scored epoch (run start or end) gets `None`. The baseline is the task's.

The method is not part of a set (step06 reads the `sleep_scoring_method` column), but the scoring
is: `<run>_epochs_<trig_epochs>_sets.tsv` holds the size and time of the step05_A table
(`sleep_stages_input`) and the methods written (`sleep_stages_methods`), and the metadata enter the
hash of the events, so a new step05_A run gives a new set. step06 warns when the table changed since
the last set.

### The sets of a night

A night's bipolar signal and band envelopes form a numbered set `SS`, shared by its runs
(`<run>_bipolar-SS_raw.fif`, `<run>_bipolar-SS_band-<low>-<high>Hz_db-baseline<NN>_raw.fif`).
`<session>_bipolar_sets.tsv` has one row per set with what its files depend on: the code (a hash of
the `.py` files of the library and of `preprocessing/functions/`, so commits to docs or tests do not
count; the git commit is recorded, not compared), the size and date of each run's BIDS file,
`channel_naming`, `line_freq`, the channels left out, `filter_order`, `envelope_down_freq` and the
sub-bands of each band. With all of these unchanged, step05_B writes into the same set, adding any
new band or baseline; any change, or a band with other sub-bands, starts a new set beside the
others. The row is written once every run is, and an unfinished new set is removed; step06 uses the
last set with a row, so the runs of a night are never judged on different sets.

### Without a task

A night is not epoched. Its envelopes are in dB relative to each reference in `baseline`, one file
per reference:

| `baseline` | reference |
|---|---|
| `'last_wake'` (default) | per channel and band, the mean over the last wake before sleep, found on the step05_A stages ([below](#the-baseline-period-of-a-night)), subtracted from the whole night: 0 dB is that period's level in every run. The preproc table's `baseline` column is not read; a night without step05_A stages is left out, with a message |
| `'period'` | the same, over the period given run by run in the `baseline` column of the [preproc table](README.md#preproc-table), and only there; a night without one is left out, with a message, and the others go on |
| `('sliding', s)` | the mean over `s` seconds centred on each sample (cut short at run ends). It removes what varies more slowly than the window, a drift but also part of a long sleep stage: for brief events (spindles, slow waves, responses), not to compare stages |

`'last_wake'` and `'period'` exclude each other; either can go with `('sliding', s)`. Each reference
has a number in `<session>_baselines.tsv` (one row per piece of a period: run, start, end, source,
date), and files ending in `_db-baseline<NN>_raw.fif` in the night's set. The same reference keeps
its number and its files are rewritten; a new one takes the next number, the others' files staying
for comparison.

The runs of a session form one night and are processed together:

1. **Channels.** A channel bad in any run (`channels.tsv` of step04) is left out of every run, so
   the night keeps the same channels, as the scoring needs. step03 writes the summary
   `<session>_bad_channels_session.txt` (each run's bad channels, then their union) once every run
   is checked; step05_B stops when its union differs from the runs' `channels.tsv` (run step04
   again), and writes it only when it is absent.
2. **Signal.** Notch and montage, as for a task ([below](#with-a-task)), saved continuous.
3. **First pass.** For each run and band of `freqs`: the Hilbert envelope of each sub-band (the
   filters of a task) in dB (20 log10), their mean saved in a temporary file, and its sum per
   channel over the period accumulated.
4. **Second pass.** For each run, band and baseline: the period mean, or the sliding mean,
   subtracted per channel (the `'db'` normalisation of a task). In dB this equals the mean of the
   sub-bands each minus its own mean, so every sub-band is filtered once, and this pass only reads,
   subtracts and writes.

### The baseline period of a night

step05_B finds the period before computing anything, from the step05_A table, without reading the
signal.

**`'last_wake'`** uses the stages and sEEG stability of `sleep_scoring_method`, with step05_B's own
settings (changing them needs no new step05_A run).

- Sleep onset is the first epoch of the first stretch of sleep (N1, N2, N3 or REM; an unscored
  epoch, an artefact or a disagreement is not sleep) in the night proper (the runs of
  `sleep_night_runs`, else every run) that starts after `start_night` and lasts
  `sleep_onset_min_sec` (1 h) on the clock, from its first epoch to the end of its last, with no
  interruption holding more than `sleep_onset_max_wake_sec` (2 min) of wake. Only wake interrupts:
  unscored epochs, artefacts, disagreements and gaps between runs neither break the stretch nor
  count as wake. `start_night` is the time of day the night starts (`'8pm'` by default, on the day
  nearest the recording start; `None`: from the start). `sleep_onset_min_sec = 0` takes the first
  epoch of sleep, however short.
- The baseline is the most stable `baseline_dur` (2 min by default: 4 epochs of 30 s, so 17
  candidate positions in 10 min) of consecutive wake within one run, in the
  `baseline_last_wake_search_sec` (10 min by default) before onset on the night clock: in the
  onset's run, or at the end of the previous run when sleep begins early in a run (from the epochs'
  datetime; without one, the runs end to end).
- A night without onset, or without `baseline_dur` of wake in the window, is left out with a message
  saying why and what to change; the others go on.

**`'period'`** reads the preproc table. For a night without a period, step05_B suggests
`baseline_dur` of wake in one run, anywhere in the night, by `sleep_scoring_method`, in its log and
in the message that leaves the night out; without such a stretch, a warning gives the longest one.
With `sleep_stages_display = 'annotations'` or `'hypnogram'` and a screen, step05_B first opens each
run of such a night in the mne browser, the suggestion shaded and the stages shown as annotations or
as a hypnogram (a cursor gives the stage under the mouse; a click moves the signal there), with time
in s from the run start, as the column expects. Nothing done in the window is kept. These windows
all open before anything is computed.

**`('sliding', s)` alone** needs no period.

Both rank stretches of consecutive wake epochs by:

1. with `both`, those where SleepSEEG and YASA both say wake (not YASA replaced by SleepSEEG on a
   scalp artefact; a warning when there is no other);
2. the lowest mean `stability_SEEG_<method>`;
3. the highest probability of wake;
4. for `'last_wake'`, nearness to sleep; with an expert's scoring alone and no stability, the
   `baseline_dur` just before sleep.

Stability is measured on the sEEG only; the scalp EEG enters through YASA's stages in step 1. The
source of a `'last_wake'`
baseline names the method, `step05_A_last_wake (<method>)`, in `<session>_baselines.tsv`, the band
files' sidecar and the tracking-table column `s05_baselines`, so another method gives a new
baseline.

#### Looking at the period first: `check_baseline`

With `check_baseline = True` and a screen, step05_B first shows each night's period in the mne
browser: the good contacts (20 at a time) above the hypnogram (search window in grey, step05_A
period in green, preproc-table period in blue), 2 min on either side of the period (for
`'last_wake'`, of its 10 min search window, up to onset); the title gives the period, its stability
and sleep onset. A `baseline` annotation drawn there (key `a`) replaces the period: it is saved in
`<session>_baseline_marked.tsv` and used again at later runs until deleted in the window. The source
column of the baselines file records what it replaced
(`window (last_wake (both): period run 01 600-720 s)`). All windows open first, then the nights are
computed unattended. `check_baseline = 'only'` opens the windows and computes nothing, to check on a
PC nights computed on a server (its BIDS dataset and `dest_dir` reachable); the next step05_B run
uses a period drawn there, wherever it runs and whatever `check_baseline` says. A new baseline adds
a `db-baseline<NN>` file to the set; step06 need not run again unless step05_B wrote a new set (a
setting, the code or a recording changed).

### Memory and disk: a whole night

Nothing is held whole in memory: a night in float64 (~20 GB for 9 h of 165 contacts at 512 Hz) would
not fit. The contacts are read once, in chunks of time. The bipolar signal and the bands are kept on
disk in float32 temporary files beside the outputs (`<run>_bipolar_*_tmp.npy`), and processed in
groups of channels over their whole duration, as many channels as half the available RAM holds at
about 8 float64 copies each (1 GB for 9 h at 512 Hz). Every computation is per channel, so the
outputs equal those of the whole recording in memory, to float32 rounding (below 0.01 dB). Temporary
files are removed when the run ends or fails, and those of a stopped run at the next step05_B run.

The log line `N channels of M samples processed K at a time` gives each group's possible working
memory (8 float64 copies per channel, about 8 times 2 the float32 signal size), an upper bound for
sizing the groups: the process's resident memory is about 40 GB for a 9 h night of 121 channels,
against 120 GB estimated. Reading a group can take minutes while the system flushes the bipolar
signal saved just before (`N channels read in S s` in the log).

**Cores.** `n_jobs` runs the notch filter, the envelopes and the baseline subtraction on that many
threads, in slices of 16 channels; the files are identical, bit for bit, to those of one core, and
memory is unchanged. `'nice'`, the default, takes every core at a lower priority; `None` the free
cores minus two when step05_B starts ([server](../server.md)). The log reports progress
(`Band 2/7: 13/121 channels, 12 s`) about every tenth of the channels.

**Disk.** step05_B checks the free space before computing and stops, giving the space needed, when
the output disk lacks it. For a night, every band of every run is kept until the second pass. With
*S* the size of the night's signal in float32 (contacts x samples x 4 bytes: ~1.1 GB per hour for
150 contacts at 512 Hz), it needs about:

| | |
|---|---|
| temporary files | *S* x (number of bands) / *d* + twice the largest run |
| outputs | *S* x (1 + bands x baselines / *d*): the bipolar signal, and one envelope per band and baseline |

with *d* the signal's rate over `envelope_down_freq` (4 for 128 Hz envelopes of a 512 Hz signal,
[below](#the-rate-of-the-envelopes)). A 9 h night with 4 bands and 2 baselines (*S* = 10 GB) needs
~30 GB of temporary files and ~30 GB of outputs, against ~60 and ~90 GB with envelopes at 512 Hz. A
run with other bands and otherwise the same settings adds them to the same set, so bands already
written can be moved to a server between runs; leave `<run>_bipolar-SS_raw.fif` in place (step06
reads it). One step05_B run reads the recording once for all its bands.

### Continuous envelopes of a task recording

For continuous envelopes of a task recording (a lagged FIR model, [fir.md](../analysis/fir.md)), a
second `cfg.py` without TASK sections and with its own `pipeline` runs only step05_B on the task's
BIDS dataset. The session takes the place of the night: its `baseline` is a period (a rest block,
say) or a sliding window, and a TASK `baseline` (around events) is refused. step04 refuses this
configuration on that dataset, as it would write the runs again without their events.

### With a task

step05_B reads from the BIDS dataset the `trig_epochs` events of good trials, with the behavioural
columns as metadata (filtered by `trials_meta`), and the good sEEG and ECoG contacts, a channel bad
in any run of the session being left out of all (`<session>_bad_channels_session.txt`). It notches
`line_freq` and harmonics and builds the montage: each contact minus the next on its electrode (or
the one after when that one is bad), placed halfway, or, for an ECoG type referenced to its common
average, each contact minus the mean of its type ([below](#ecog-grids-and-the-common-average)). For
each band of `freqs`, the Hilbert envelope of each sub-band (Butterworth of `filter_order`, zero
phase) is computed on the continuous signal, epoched, normalised by each `baseline_mode`, and
averaged over sub-bands.

### ECoG grids and the common average

Electrodes named in `cfg.ecog_electrodes` (`['ga', 'gb']`, as the anatomy file names them: `ga` for
`ga06`, in any case) are typed `ecog` instead of `seeg`. They
must be described by the anatomy file, and the BIDS dataset writes them `ECOG` in `channels.tsv`.
`dict_chans` can declare contacts the anatomy file does not describe, but not one it does. The type
sets how step03 judges the grid (against the grid median, [above](#step03-channel-quality)), puts
the good grid contacts in the step05_B montage, and takes its reference from `cfg.reference`.

`cfg.reference` is `{type: 'bipolar' or 'car'}`, sEEG bipolar unless named. An `ecog` type it does
not name stops step05_B: the reference of a grid is never guessed. `'bipolar'` pairs each contact
with the next on its electrode (the name without its number): a grid named `ga1..ga6`, `gb1..gb6` is
paired along each row, but one named `G1..G24` would be paired across rows, which is wrong; use
`'car'` for it. `'car'` subtracts from each contact the mean of its type's contacts; the channel
keeps the contact's name (`ga1`), type and position. The leads stay bipolar (`ia1-ia2`) in the same
file: with `reference = {'ecog': 'car'}`, it holds the grid's common-average channels and the leads'
bipolar channels, the types in recording order. The notch commutes with both montages and is applied
to the montage. The files keep the name `bipolar` (`<run>_bipolar-SS_raw.fif`).

`cfg.car_exclude` leaves contacts out of the mean (`['ga6', 'gd4', 'gd6']`, BIDS names), since a
contact discharging all night carries its discharges into every other one through the mean. They
stay channels, referenced to the mean of the others, and are kept or dropped by step03 like any
other; bad contacts are not in the mean either. A name that is not a good contact of a
common-average type is ignored in that recording, so one list can serve a whole study; the mean must
be over at least two contacts. The list is recorded in the step05_B log (the contacts in and out of
the mean), in the set (`reference` and the contacts left out are compared, so a change gives another
set) and in the tracking table (`s05_montage`, `s05_car_left_out`: the contacts actually left out;
`s05_reference`, `s05_car_exclude`: the settings).

In step06 (default `ied_montage = 'car'`), the IED detector sees the good sEEG and ECoG contacts
together minus their average, as AiED was trained, `cfg.car_exclude` not applying; an IED on a grid
contact marks that contact's channel, on a lead both pairs.

### The rate of the envelopes

The band-pass filters need the signal's rate (each sub-band below its Nyquist frequency); the
envelope does not: a sub-band's Hilbert amplitude varies no faster than the sub-band's width,
whatever its centre (~20 Hz for 70-90 Hz, ~40 Hz for 30-70 Hz). The envelopes are written at
`envelope_down_freq` (128 Hz by default; `None`: the signal's rate), while the montage signal
(`_raw.fif`, `_raw-epo.fif`) keeps its own.

The envelope is low-passed on the continuous signal (Chebyshev type I of order 8, 0.05 dB of ripple,
passband to 0.8 of the new Nyquist frequency, zero phase: the filter of `scipy.signal.decimate`, its
gain at 0 Hz set to 1), then one sample in *d* is kept. It is low-passed in the form it is
normalised in: in dB for night envelopes and `db`, `db_block` and `log` epochs, as an amplitude for
`ratio` and `pct`. Each normalisation being linear in that form, every file equals the full-rate
file low-passed, up to the edges of a baseline window, and the mean over a baseline period is exact.
Low-passing the amplitude before its log would fail: the ripple takes amplitudes near zero below
zero, in about one sample in 10^5 of a 30-70 Hz envelope, and their log to -760 dB.

In task epochs, the samples kept are a whole number of *d* from the event, so time zero is on it in
every trial, and the continuous signal is filtered, so epoch edges cause no transient. The low-pass
leaks into the end of the baseline like the band-pass ([below](#filter-leak-and-baseline)), by less
than 10 ms at 128 Hz, as at 64. The epochs keep the montage events, in its samples, as mne's
decimation does.

`envelope_down_freq` must divide the signal's rate, and 0.4 x `envelope_down_freq` must be at least
the widest sub-band of `freqs` (at 128 Hz: 51 Hz; the default 30-70 Hz band needs 100 Hz, the 20 Hz
sub-bands of high gamma 50 Hz); otherwise step05_B stops on that recording, and check_config.py says
so beforehand. Each sidecar (`downsampling`) gives the signal's rate, the file's rate and the
filter. A night decision's table gives each 30 s epoch's first `sample` in the montage signal; for
an envelope at another rate, use `int(round(onset * sfreq))` with the envelope's `sfreq`.

### Filter leak and baseline

A zero-phase filter smears a response backwards in time (about 40 ms in high gamma, hundreds of ms
at 1-6 Hz). The baseline therefore ends, per band, where that leak falls below `baseline_leak` (at
512 Hz, order 4: -0.18 s for 1-6 Hz, -0.04 s for 70-148 Hz). Onset latencies read on these envelopes
are early by about that much; peak latencies are right. Prefer `'db'` (Hayat et al. 2022); `'pct'`
is biased and kept to reproduce old results; `'db_block'` is for a pre-stimulus window that is not
neutral.

### Baseline around another trigger

`baseline` is relative to the epoched events. For response-locked epochs (a movement onset, a
click), the window before the event lies in the decision, after the stimulus, and depends on the
condition and the reaction time. `baseline_trig` names another trigger: each epoch stays locked to
`trig_epochs` and is normalised by the continuous-envelope window around the last `baseline_trig`
event before it in the same trial (`'db'`, `'pct'`: that trial's window; `'ratio'`: the mean over
trials; `'db_block'` ignores it). That window must lie in the recording, not necessarily in
`epoch_interval`. An event whose trial has no earlier `baseline_trig` event is left out and logged
(`s05_n_events_no_baseline` in the [tracking table](README.md#tracking-table)).

## step06: bad epochs

### Proposal for an artefact

Artefacts are judged on the step05_B bipolar signal (`*_raw-epo.fif`), never on an envelope. A
channel is out of bounds in an epoch when its peak absolute amplitude exceeds its median over the
epochs of every run of the session plus `bad_epochs_robust_sd` (6) robust SD
(`seegma.preprocess.stage_bounds`, `reject_trials`). An epoch is proposed when at least
`bad_epochs_artefact_share` of the voting channels are out of bounds. Channels do not vote when
their evoked response (the mean over the epochs of every run) is more than `bad_epochs_evoked_ratio`
(3) times larger in RMS after the stimulus than before (`evoked_responding`). An artefact (movement,
muscle, saturation) shows on many channels, a response only on the responding ones, so the size of a
response cannot propose its epoch.

The bounds are computed once per session, before any run is judged (`step06.night_session_bounds`,
`task_session_bounds`), from every run even with `--runs` (for a night, from its stored measures),
so an epoch is judged by the same rule whatever its run. Bounds per run would judge an epoch of a
night cut into runs (Grenoble) by the run it falls in, and would not judge a stage with fewer than
10 epochs in one run (REM at its end) though the night held enough of it. The runs must hold the
same channels (step01 and step05_B ensure it) and, for a night, be on the same step05_B set. A
decision's `.json` records the proposal (`Proposal`: the runs, the bounds per stage and channel in
µV, the thresholds, the responding channels), and its `.txt` line the runs the bounds came from
(`bounds over the runs ...`).

Judging the envelope instead (an epoch whose mean over the channels exceeds 1.3 times the mean of
all epochs, at any time) proposes the trials that respond most. On a simulated session with 5
responsive channels out of 12, it proposed two thirds of the clean trials, with high-gamma responses
of 22.7 µV on average against 9.7 µV for those kept. With evoked potentials up to 1 mV added, the
rule above proposed the six artefacts and no clean trial (`tests/test_step06_proposal.py`). A
response that is not phase-locked has no evoked response, so its channels keep their vote; the
viewer is there for what the proposal gets wrong. Subtracting each channel's evoked response and
letting every channel vote proposed 30 clean epochs out of 1140 on the same simulation, the
responses varying too much between trials.

### Proposal for an IED

AiED detects the interictal discharges (IEDs) on the run's contacts minus their common average, as
in step03 ([step03](#interictal-discharges-of-the-contacts): detector, threshold, montage, chunks,
reading back); an IED on a contact marks the two bipolar pairs holding it. step06 takes over
step03's detection by default (below). Where it cannot, or with `force_ied_epochs = True`, it
detects them itself on the contacts read again from the BIDS dataset, those step05_B kept, notched
as step05_B notches them. For a night, the continuous bipolar signal is step05_B's. For a task,
which step05_B writes only as epochs, step06 builds it again as step05_B does (and stops if the
session's bad channels changed since step05_B ran), in a temporary file the size of the signal in
float32 ([above](#memory-and-disk-a-whole-night)), removed once the IEDs are detected. The IEDs are
written with a `.json` and read back by any step06 run with the same detector, settings, montage and
channels.

An epoch is proposed when at least `bad_epochs_ied_share` (0.1 by default) of its channels hold an
IED in its window, widened by `bad_epochs_ied_margin` seconds (0);
[decisions](../analysis/decisions.md#a-task-with-trials) sets 0.2 for task epochs of about 3 s,
which at 0.1 are rejected twice as often as 1 s windows. A share of the channels is used because the
sporadic detections of a large montage would otherwise propose nearly every epoch.

The IEDs drawn in red in the viewer may not match a discharge on the bipolar signal: a contact's IED
may cancel out on one of its pairs, and activity spread from afar, which a bipolar montage removes,
stays in the common average. The figures use the bipolar signal, what the analysis keeps, whatever
the montage. Check the detections in the viewer and on `<run>_bipolar_ied-<tag>.png` (a night of
several runs: `<session>_bipolar-SS_ied-NN.png`).

**Taken over from step03.** With `detect_ied_chans`, step03 runs the same detector over the whole
run on the contacts its noise rejection did not propose, minus their common average. With
`force_ied_epochs = False` (default), step06 reuses that detection (hours saved on a night),
carrying the detections of the contacts it sees onto its pairs
(`seegma.preprocess.contacts_to_pairs`), the files tagged `-s03`. It does so when step03 used the
same detector, settings and line frequency, on the run at the same rate and length (to within a
second: the step04 BIDS copy may end a few samples apart, and detections past the end are dropped),
and covered every contact step06 sees. The only difference is the common average: step03's holds the
contacts the session rejects later (for their IEDs, by eye), step06's does not. Such a contact adds
its discharge, divided by the number of contacts (about 150), to all the others: a few µV, below the
background, unless many contacts discharge at once, and then on epochs that already hold a
discharge. This has not been measured; comparing the epochs proposed with `force_ied_epochs` False
and True on a night would tell.

### Review

The MNE viewer opens on the bipolar signal, with the proposed epochs already rejected and the
channels holding an IED in red ([README](README.md#step06-bad-epochs)). When no window can be shown
(a server, `MPLBACKEND=Agg`), the proposal is applied as it is, also on a rerun: it is made anew
from this run's bad channels and settings, and the last decision stays beside it under its own
number.

The decision is per epoch, while artefacts are often local: an epoch out of bounds on one channel
only is kept or rejected whole. MNE epochs cannot carry a mask per channel and epoch, so none is
kept; `seegma.preprocess.reject_trials` returns that mask, `(n_epochs, n_channels)`, True where the
cell is usable, for an analysis that drops cells rather than epochs.

### Decisions and their numbers

When a run already has a decision, step06 asks whether to mark the epochs again
([README](README.md#step06-bad-epochs)); the last decision is not reused if step05_B was run again
on other trials.

A decision's number `NN`, in its file names and shared by the runs of a session, stands for the
proposal settings and the scoring method: the same ones take it again, others the next number, even
when they reject the same epochs. A table is never overwritten: the same settings giving another
table (corrected by eye, other stages) also take the next number, and an identical table writes
nothing.

`<run>_epochs_<trig_epochs>-SS_bad_epochs.txt`, in the bad-channels file format, has one line per
step06 run that took a decision: its date, number, epochs removed (their index in the step05_B
files) and settings (those of the proposal and the IED detector, or the kept decision's table), e.g.
`date: 2026-10-13 14:03:12 	 file 02 	 epochs removed: [3, 17, 42] 	 settings: bad_epochs_artefact_share=0.25, ..., ied=aied (P(IED) > 0.7, montage car, taken from step03 where it can), bounds over the runs 01, 02, 03 of the night`
(for a night, the settings start with `scoring=<method>`). Decisions rejecting the same task epochs
share the large clean-epochs files of the first one, whose number the others' `.json`
(`CleanEpochs`) and line (`clean 03`) give. A decision kept unchanged writes no line; a restored one
(`--restore`) writes `restored: <table>`. The last line is the last decision.

`--decisions`, `--review N` and `--restore N` judge nothing (`functions/decisions.py`). They read a
session's decisions from each run's bad-epochs file, one per number (per rank in files written
before the numbers followed the settings). Reviewing shows one in the viewer, run after run, with
its own IED detection, and writes nothing. Restoring first checks that every run can take it (a
table, the scoring method of `cfg.py`, the same epochs), else writes nothing; then each run gets its
line `restored: <table>`, which makes it the last decision, the one `seegma.io.epochs.last_decision`
gives an analysis, with no table changed. The tracking table gets a new row whose step06 columns are
copied from that decision's row (`tracking.restored_values`), whatever `cfg.py` now says.

The table of a decision, `<...>_bad_epochs-NN.tsv`, has one row per epoch:

| column | task | night |
|---|---|---|
| `epoch` | index in the step05_B files | index in the scoring |
| `trial`, `event` | the epoch's trial and event | |
| `onset`, `duration`, `stage` | `stage` with `sleep_task` | s from the run start; the stage of `cfg.sleep_scoring_method` |
| `judged` | with `sleep_task` | False for a stage of too few epochs |
| `share_out` | share of the voting channels out of bounds | the same, in its worst 1 s window |
| `artefact_s` | | time of its bad windows |
| `ied_share` | share of the channels holding an IED | the same, in its worst window |
| `ied_s` | | time of its windows holding a discharge |
| `amplitude`, `delta_db`, `high_db` | | the control-plot measures |
| `proposed`, `reason`, `bad` | proposed or not; why (`artefact`, `ied`, both, or `visual` when rejected by eye); the decision | the same |

step06 also keeps what it measured, so that a change of threshold reads no signal again:

| file | |
|---|---|
| `<run>_bipolar_ied-<tag>_detections.tsv` and `.json` (night: `<run>_bipolar-SS_ied-<tag>_...`) | the IEDs of the bipolar channels (channel, time, AiED's `p_ied`), one set of files per detector setting, named by `<tag>` (`aied-p0.9-car`, ending in `-s03` when taken from step03). The `.json` gives the detector, its settings, the montage, the channels and the source (`Source`) |
| `<run>_bipolar_ied-<tag>_detections_contacts.tsv` | the IEDs of the contacts themselves (a pair takes the higher `p_ied` of its two contacts) |
| `<run>_bipolar_ied-aied-car_candidates.tsv` and `.json` | every AiED candidate, whatever the threshold: another `ied_aied_threshold` keeps those above it, without a new detection |
| `<run>_bipolar_ied-<tag>_rates.tsv`, `<run>_bipolar_ied-<tag>.png` (task, one-run night) | the IEDs per minute of each channel; the IEDs along the run |
| `<run>_bipolar-SS_epoch_measures.npz` and `.json` (night) | `peaks`, the peak absolute amplitude (V) of every channel in every 1 s window of each epoch; `samples`, each epoch's first sample; `amplitude`, `delta_db`, `high_db` per epoch. Read back on the same signal, so changing `bad_epochs_artefact_share`, `bad_epochs_min_artefact`, `bad_epochs_ied_share` or `bad_epochs_min_ied` reads no signal |

### Without a task: the 30 s epochs of a night

For a night, step05_B writes no epochs (some 12 GB per band), only the continuous bipolar signal, in
a numbered set; step06 uses the last set and names its decisions, measures and IEDs after it
(`<run>_bipolar-SS_bad_epochs-NN.tsv`...). The epochs and their stages are those of
`sleep_scoring_method` (the expert's with `automatic_scoring = False`) in the step05_A table;
without it, the night stops. Each run is judged against bounds over every run of the session
(`functions/night_quality.py`, `step06.night_session_bounds`). The method is written in each
decision's sidecar (`<...>_bad_epochs-NN.json`, `ScoringMethod`) and at the start of its `.txt` line
(`scoring=<method>`). The stages decide which epochs are compared, so a decision keeps its number
only with the same method, and a decision of another method is never offered for keeping: the epochs
are marked again ([when step05_B must run first](#the-sleep-stages-of-step05_a)).

Each epoch is cut into 1 s windows (`WINDOW` in `seegma/preprocess/night_epochs.py`), and each
channel's peak is read per window, epoch by epoch, since a night does not fit in memory. A channel
is out of bounds in a window when its peak exceeds its median over the windows of same-stage epochs
plus `bad_epochs_robust_sd` robust SD: N3 slow waves are larger than the signal of wakefulness, and
one reference for the whole night proposes deep sleep, or misses wake artefacts
(`tests/test_step06_night.py`). A window is bad when at least `bad_epochs_artefact_share` of the
channels are out of bounds, and an epoch is proposed when its bad windows last at least
`bad_epochs_min_artefact` seconds (1: a single window; `artefact_s` shows what a higher, less severe
value would propose). Every channel votes (`bad_epochs_evoked_ratio` is not read).

A stage with fewer than 10 epochs (`MIN_STAGE_EPOCHS` in `seegma/preprocess/epochs.py`) over the
session is not judged. As its own reference, a few epochs holding an artefact would set the median
and not be proposed; against the other stages or the whole night, N3 would dominate the reference.
Its epochs are kept unless rejected by eye, shown in grey in the viewer and on the figure, with
`judged` False in the table. The IED rule, which does not compare epochs, still applies to them.

IEDs are judged in the same 1 s windows, at the scale of a task epoch: a window holds a discharge
when at least `bad_epochs_ied_share` of the channels hold an IED in it (widened by
`bad_epochs_ied_margin`), and an epoch is proposed when those windows last at least
`bad_epochs_min_ied` seconds (1: a single window). Over the whole 30 s, the task rule proposes
nearly every epoch of a patient: on a night of 131 epochs, an epoch held IEDs on 38 % of its
channels in median, 16 % at least, all of them proposed at 0.1. Within one second, IEDs on a tenth
of the channels are a discharge spreading over the montage, as within a task epoch.

### A task recorded during sleep

With `sleep_task = True`, the task epochs are judged for artefacts per stage, as a night's are: each
epoch's stage (`stage_<method>` in its metadata, for `sleep_scoring_method`) selects the epochs a
channel's median and `bad_epochs_robust_sd` robust SD are taken over. A stage with fewer than 10
epochs (`MIN_STAGE_EPOCHS`), like an epoch with no stage, is not judged for artefacts: `judged`
False in the table, and counted in the tracking table (`s06_n_not_judged`; `s06_rejected_by_stage`,
the epochs rejected per stage). The channels with an evoked response still do not vote, found over
all epochs as a property of the channel. IEDs are judged as for any task, not per stage, unjudged
epochs included. The decision table has the columns `stage` and `judged`, its sidecar the
`ScoringMethod`, and a decision keeps its number only with the same method.

### Figures of step06

`<run>_epochs_<trig_epochs>-SS_bad_epochs-NN.png`: on the left, the response of each bipolar channel
(rows, electrode by electrode) over time, averaged over the epochs kept, in the band of `freqs`
reaching the highest frequency and the first normalisation of `baseline_mode`, in the file's unit
(dB for `'db'`, red above the baseline, blue below). It shows the response, and any channel off its
baseline throughout (a noisy contact step03 missed); it mixes all conditions, without statistics. On
the right, each epoch's share of voting channels out of bounds, against `bad_epochs_artefact_share`,
the proposed and rejected epochs marked.

For a night, `<run>_bipolar-SS_bad_epochs-NN.png` (one run) or
`<session>_bipolar-SS_bad_epochs-NN.png` (several runs) shows the hypnogram with the rejected epochs
in red, the proposed epochs kept in orange and the epochs of an unjudged stage in grey, the count
per stage in the title; below, the time of each epoch's bad windows against
`bad_epochs_min_artefact`, and of its windows holding a discharge against `bad_epochs_min_ied`.

`<run>_bipolar-SS_bad_epochs-NN_epochs.png` (several runs: `<session>_bipolar-SS_epochs-NN.png`)
holds the control plots, also shown beside the viewer, where a point can be clicked: one point per
epoch, coloured by stage, filled when kept, hollow when rejected, with an orange ring when proposed
and kept.

- Left, the proposal criterion: the epoch's amplitude (log10 of its peak in µV, median over
  channels) against the share of channels out of bounds in its worst 1 s window, with a dashed line
  at `bad_epochs_artefact_share`. A threshold in a gap between the clean epochs (bottom) and the
  artefacts (top) is a clear decision; one in the middle of a cloud is arbitrary, and the viewer
  decides. The epochs of an unjudged stage are not shown.
- Right, the spectral groups of the stages: the power in 1-4 Hz (delta) against 20-40 Hz (high
  frequencies, below the Nyquist frequency), in dB, median over channels, over the 30 s (Welch, 2
  s). N3 sits high in delta, wake in the high frequencies. An artefact stands out of its stage's
  group: a movement high in delta and amplitude, muscle in the high frequencies. A filled point far
  from its group is worth a look; a stage with no group of its own puts the step05_A scoring in
  question.

For a night whose decisions were taken on IEDs, `<session>_bipolar-SS_ied_stages-NN.png`
(`step06.night_ied_stages`, one run or more) gives the IEDs per minute in each stage over the night,
from the last decision of each run and its detection (read, not detected again), the runs summed
before dividing. Before the epochs rejected for IEDs are removed (every epoch except those rejected
for an artefact or by eye), it checks the detector, which should find more in N2 and N3 than in wake
and REM; after the decision, it shows the IEDs left in what is analysed. A night of several runs
also gets `<session>_bipolar-SS_ied-NN.png`, the IEDs per minute over the night on the recording
clock, each run on the detection of its decision.

When IEDs were looked for, `<run>_epochs_<trig_epochs>-SS_bad_epochs-NN_ied.png` shows where they
fall: every bipolar channel (rows, electrode by electrode) in every epoch (columns), red where it
holds one; on the right, each channel's share of epochs holding one; below, each epoch's share of
channels holding one, against `bad_epochs_ied_share`. The title gives how many electrodes hold 80 %
of them. When many epochs are proposed for their IEDs, it tells two causes apart: a few full rows on
a few electrodes are a focus of high epileptic activity (`bad_epochs_ied_share` then decides whether
its epochs go; a focus on 5 channels of 34 alone reaches 0.1 in nearly every epoch), and full
columns on every electrode at once are an artefact or a discharge on the reference. Either way, look
at the signal in the viewer before deciding.
