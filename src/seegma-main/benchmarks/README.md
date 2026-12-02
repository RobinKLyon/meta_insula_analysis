# Benchmarks

These scripts measure sEEGma's methods against an external reference, or check what the pipeline
wrote where there is none. They are not part of the pipeline or the test suite. Each says what it
needs and writes its results outside the repository; no data enters the repository.

## IED detection against expert annotations (Falach et al. 2024)

**Question.** How well do AiED, the IED detector of step03 and step06 (`ied_detector` in
`CONSTANTS`), and Janca's detector, kept in the library, find the interictal discharges experts
marked, and at which threshold? Does the published machine-learning detector of the same dataset do
better?

**Data.** *Annotated interictal epileptiform discharges in intracranial EEG (iEEG) sleep data*
([figshare](https://figshare.com/articles/dataset/_b_Annotated_b_b_interictal_epileptiform_discharges_in_b_b_intracranial_EEG_iEEG_sleep_data_b_/26131978?file=51412736),
doi [10.6084/m9.figshare.26131978](https://doi.org/10.6084/m9.figshare.26131978), CC-BY-NC):

- 25 patients from Tel Aviv and UCLA, with depth electrodes;
- one NREM extract per patient, 1 to 5 min long (3 min for most), at 1000 Hz, referenced to the scalp;
- 852 discharges, each with the contacts the expert saw it on.

> Falach R, Geva-Sagiv M, Eliashiv D, et al. Annotated interictal discharges in intracranial EEG
> sleep data and related machine learning detection scheme. *Sci Data* 11, 1354 (2024).
> https://doi.org/10.1038/s41597-024-04187-y

Download the dataset as `ieeg_ieds_bids/`, then run, in the `seegma` environment:

    python benchmarks/ied_falach_evaluate.py --bids <...>/ieeg_ieds_bids --out <results>

`ied_falach_evaluate.py` scores `janca` and `aied` as step06 runs them, on `car` and `bipolar`, at
several thresholds, per channel (one discharge per channel, as step06 counts them) and per event (a
discharge anywhere at that time). A detection within 0.15 s of an annotation on the same channel
counts as found; the experts marked the peak, and detections fall within ±30 ms of it.

To add the authors' detector to the comparison:

    pip install mne-features
    python benchmarks/ied_falach_model.py    --bids <...>/ieeg_ieds_bids --out <results>
    python benchmarks/ied_falach_evaluate.py --bids <...>/ieeg_ieds_bids --out <results> --detectors janca,aied,falach

`ied_falach_model.py` reproduces their model ([code](https://github.com/NirLab-TAU/iEEG_ied_detection)):
a LightGBM classifier of 250 ms windows with their 14 features, trained on balanced windows with one
patient left out at a time, then run on every window of that patient, as a detector meets a
recording. Their paper scores it on a balanced test set instead.

### Results (2026-10-14)

Channel level, montage `car`, pooled over the patients. Sensitivity is the share of annotations
found; precision is the share of detections that are an annotation.

| Detector | Setting | Sensitivity | Precision |
|---|---|---|---|
| `janca` | k1 3.65 (published) | 0.78 | 0.20 |
| `janca` | k1 4.5 | 0.70 | 0.29 |
| `janca` | **k1 5.5 (default)** | 0.61 | 0.39 |
| `janca` | k1 6.5 | 0.52 | 0.48 |
| `aied` | P 0.5 (published) | 0.65 | 0.35 |
| `aied` | **P 0.7 (default)** | 0.62 | 0.38 |
| `aied` | P 0.9 | 0.49 | 0.45 |
| Falach | P 0.5 (published) | 0.85 | 0.10 |
| Falach | P 0.95 | 0.70 | 0.28 |

Findings:

- The three detectors lie on one precision/sensitivity curve: the threshold, not the detector, sets
  the balance between missed and false discharges. At their published thresholds, `janca` and
  Falach's model find more discharges, but most of their detections are not annotated ones.
- The defaults (k1 5.5 and P 0.7) put `janca` and `aied` at the same point of that curve.
- `car` does slightly better than `bipolar` for both detectors: more discharges found for the same
  precision.
- Falach's published scores hold only on a balanced test set. On balanced windows the model reaches
  them (precision 0.93, sensitivity 0.87, specificity 0.93); on the continuous recording of the same
  channels, where discharges are about 1% of the windows, precision falls to 0.21, no better than
  `janca` or `aied`. It also localises a discharge only to its 250 ms window, and costs about 0.7 s
  of computation per channel and 3 min of signal. It was not added to step06.

Limits:

- The experts did not mark every discharge: some patients have 3 annotations on 70 contacts in
  5 min. Precision is therefore underestimated, and a detection on a contact never named may be a
  true discharge.
- These are NREM extracts rich in discharges, not whole nights with wake and artefacts. The absolute
  figures will differ on other recordings; the ranking of the detectors should hold.
- Patients vary widely: on two of them (sub-19, sub-22), every detector finds almost nothing.

## IED detection on the studies: waveforms and states of vigilance (no reference)

**Question.** Without annotations, do the IEDs the pipeline detected on our nights look like
discharges? Two checks: the mean waveform (far from that of random moments for repeated discharges
of one shape, flat for false detections), and the rate per stage (IEDs are more frequent in NREM
sleep, N2 and N3, than in wake, and rarest in REM).

**Data.** The derivatives of each study; nothing is detected again and the recordings are not
needed. Two sources (`--source`):

- `step03` (the default): step03's detection on each run's contacts minus their common average, as
  configured or at another AiED threshold (`--aied-threshold 0.7`, from the candidates step03
  wrote). Waveforms are drawn on the step01 EDF copy in the detector's montage, including the
  contacts step03 rejected for their IEDs (named in the title). Stages need the step05_A table
  (`_sleepstages.tsv`); without it, a session gets only its waveforms and contacts. Before / after:
  every contact detected / the contacts step03 kept.
- `step06`: for each run of each night, the last step06 decision on the last complete step05_B set,
  and the detection it was taken on, on the bipolar signal. Before / after: the epochs before and
  after those rejected for their IEDs.

      python benchmarks/ied_controls.py --config cfg_sleep_UAB.py --subjects sub-12 sub-13 --out <results>
      python benchmarks/ied_controls.py --config cfg_sleep_UAB.py --aied-threshold 0.7 --out <results>
      python benchmarks/ied_controls.py --source step06 --config cfg_sleep_Grenoble.py cfg_sleep_UAB.py --out <results>

| option | |
|---|---|
| `--subjects sub-07 sub-08` | these subjects only |
| `--night-set 01` | another set of step05_B (step06) |
| `--no-waveforms` | read no signal. The waveforms read the signal of the run with the most IEDs of each session: about a minute per session, longer on a network drive |

Per session, the script draws the waveforms and the rates per stage. Over all sessions, it writes:

| file | |
|---|---|
| `ied_stages.tsv` | one row per session and stage: minutes, IEDs, rate per channel, before and after |
| `ied_stages.png` | every session side by side, and each divided by its rate over the night |
| `ied_contacts.tsv` | step03: every contact of every run, its IEDs per minute, bad and why |
| `runs.tsv` | every run, what was read or why not |

### Results (2026-11-10, `--source step06`)

Five nights of Grenoble (3 patients), AiED P > 0.7 on `car`; UAB not processed yet. Rate per stage
divided by the session's rate over the night, median of the sessions, before the epochs rejected
for their IEDs:

| wake | N1 | N2 | N3 | REM |
|---|---|---|---|---|
| 0.69 | 1.06 | 1.20 | 1.45 | 0.62 |

- The expected gradient is there in every session: highest in N3, lowest in REM and wake.
- The levels differ widely between patients: from 0.7 to 13 IEDs per minute per channel. One night
  has 6 to 13 per minute per channel in every stage, and 92% of its epochs are rejected for their
  IEDs. Its waveforms are clear discharges on the channels with the most: a focus discharging nearly
  continuously, not false detections. `cfg.bad_epochs_ied_share` decides what is left of such a
  night.

## Sleep stages against the MATLAB pipeline

**Question.** Does step05_A score a night as the MATLAB pipeline it comes from (step03 and step04
of seeg_automaticsleepscoring) does, and where do the two differ?

**Data.** The same night scored by both: the `.csv` of step04 of the MATLAB pipeline and the
`_sleepstages.tsv` of step05_A, run with `sleep_epoch_start = 'sleepseeg'` so that the two grids
match.

    python benchmarks/compare_sleep_scoring_matlab.py [--config <cfg.py>] [--threshold 3]
    python benchmarks/compare_sleep_scoring_matlab.py --files <MATLAB .csv> <Python .tsv>

The script's docstring describes the four parts of its report;
[docs/PROVENANCE.md](../docs/PROVENANCE.md) (sleep) says where the differences come from.
