# Sleep: stages, spindles and slow waves

`seegma.sleep` scores the stage of every 30 s epoch of a night (run by step05_A, which writes one
stage table per session) and detects spindles and slow waves on arrays. Stages are coded 0 wake,
1 N1, 2 N2, 3 N3, 4 REM (`seegma.sleep.STAGES`), -1 without a stage. Times are in seconds from the
first sample of the run, signals in volts.

## Where the stages come from

step05_A scores each night with two methods, and reads an expert's scoring when there is one
([preprocessing](../preprocessing/README.md#step05_a-sleep-stages)).

| method | on | functions |
|---|---|---|
| SleepSEEG (von Ellenrieder et al. 2022), ported from MATLAB with its pretrained models | the bipolar sEEG channels, each contact minus the next one of its electrode | `sleepseeg_pairs`, `epoch_features`, `score_night` |
| YASA (Vallat & Walker 2021), in the environment (outside it: `pip install seegma[sleep]`) | one scalp EEG channel, with EOG and EMG when given | `yasa_stages` |

Both read the signal as `prepare_signal` returns it: demeaned, notched at the line frequency,
resampled to 256 Hz. Give `yasa_stages` a whole night, the runs end to end: YASA scales its features
over the recording it is given.
`combine_stages` makes the stage of method `both`; `confusion_matrix` and `cohen_kappa` measure the
agreement.

Against the MATLAB pipeline on one night (1440 epochs), the stages differed on 0.5 % of the epochs
for SleepSEEG, 0.7 % for YASA and 0.8 % for `both`, all ambiguous epochs
([PROVENANCE](../PROVENANCE.md), sleep). That comparison predates `yasa_scope = 'night'` and the
second-order-section filter of the scoring signal, and has not been repeated. The port has not been
compared with expert scoring: where one exists, prefer it.

![A hypnogram as `plot_hypnograms` draws it, here on a simulated night: one row per method, a baseline period shaded in green (step05_A draws its own without one)](img/hypnogram.png)

SleepSEEG never pairs across a missing contact (its trees were trained on neighbours):

```python
from seegma.sleep import sleepseeg_pairs

sleepseeg_pairs(["A1", "A2", "A3", "A5", "A6", "B1", "B2", "Cz"])
# (['A1', 'A2', 'A5', 'B1'], ['A2', 'A3', 'A6', 'B2'])
```

For a task recorded during sleep, step05_B's epoch metadata already hold the stage at each trigger
([details](../preprocessing/technical_details.md#the-stage-of-the-epochs-of-a-task-recorded-during-sleep));
for another time, use `stage_of`.

## The stage table

`<study>_bids/derivatives/sleep_scoring/sub-XX/ses-XX/ieeg/<session>-NN_sleepstages.tsv`, one per set
of step05_A (`seegma.io.epochs.find_sleep_stages(<ieeg folder>/<session>)` gives the last set, or another
one, and its number), has one row per epoch: `run`, `onset`, `duration`, and the stage of each method as text (`wake`, `N1`, `N2`,
`N3`, `REM`, or `disagreement`, `artefact`, `unscored`) and as codes:

| method (`sleep_scoring_method`) | text column | code column |
|---|---|---|
| `both`: where SleepSEEG and YASA agree | `stage_both` | `stage_final` |
| `sleepseeg` | `stage_sleepseeg` | `stage_SEEG` |
| `yasa`: YASA without its artefacts | `stage_yasa` | `stage_PSG_rej` |
| `expert`: an expert's scoring, brought in by step05_A (`sleep_expert_file`) | `stage_expert` | none: `stage_table` makes the codes |

The functions below take a table with `onset`, `duration` and `stage` (a code). `stage_table` makes
it for the method chosen in the study's plan; given the file's path, it reads one run at a time
(`stage_table(path, "both", run="01")`). The examples use 20 epochs with step05_A's columns:

```python
import numpy as np
import pandas as pd
from seegma.sleep import stage_intervals, stage_of, stage_table

table = pd.DataFrame({"run": "01", "onset": 1.25 + 30.0 * np.arange(20), "duration": 30.0,
                      "stage_both": ["wake"] * 4 + ["N2"] * 10 + ["disagreement"] * 2 + ["N3"] * 4,
                      "stage_SEEG": [0] * 4 + [2] * 10 + [2] * 2 + [3] * 4,
                      "stage_PSG_rej": [0] * 4 + [2] * 10 + [3] * 2 + [3] * 4,
                      "stage_final": [0] * 4 + [2] * 10 + [-1] * 2 + [3] * 4})
stages = stage_table(table, "both")                     # run, onset, duration, stage (codes)

stage_of([10.0, 200.0, 440.0, 700.0], stages).tolist()  # [0, 2, -1, -1]: wake, N2, disagreement, past the end
stage_intervals(stages, (2, 3)).tolist()                # [[121.25, 421.25], [481.25, 601.25]]
```

`stage_intervals` merges adjacent epochs of the stages given. The agreement of the two methods:

```python
from seegma.sleep import cohen_kappa, confusion_matrix

counts = confusion_matrix(table["stage_SEEG"], table["stage_PSG_rej"], [0, 1, 2, 3, 4])
round(cohen_kappa(counts), 2)                           # 0.83: 18 of the 20 epochs agree
```

## Spindles and slow waves

`detect_spindles` and `detect_slow_waves` call YASA's detectors on one signal and keep the events of
the stages given. Here a 13 Hz burst starts half a second after two stimuli in three, on ten
minutes of noise:

```python
from seegma.sleep import detect_spindles, event_density

sf = 256
t = np.arange(600 * sf) / sf
x = np.random.default_rng(0).normal(0, 10e-6, t.size)
onsets = np.arange(130.0, 590.0, 8.0)                   # 58 stimuli
for k, o in enumerate(onsets):
    if k % 3:
        w = (t >= o + 0.5) & (t < o + 1.5)
        x[w] += 40e-6 * np.sin(2 * np.pi * 13 * t[w]) * np.hanning(w.sum())

sp = detect_spindles(x, sf, table=stages, stages=(2, 3))
len(sp)                                                 # 33
sp[["Start", "peak", "End", "Duration", "Amplitude", "Frequency", "Stage"]].head(3).round(2)
```

```
    Start    peak     End  Duration  Amplitude  Frequency  Stage
0  138.56  138.94  139.47      0.91      85.52      12.95      2
1  146.55  147.02  147.46      0.91      87.00      12.86      2
2  162.55  163.02  163.44      0.89      81.27      12.97      2
```

The table has YASA's columns (amplitude in µV), plus `peak` in seconds and `Stage`. Bursts in the
two `disagreement` epochs, which have no stage, are not detected. Other keyword arguments go to YASA
(`freq_sp`, `duration`, `thresh`).

```python
event_density(sp, stages, stages=(0, 2, 3)).round(2).to_dict()   # {0: 0.0, 2: 4.8, 3: 4.5} per minute
```

`peak_locked(x, sf, sp["peak"], half=1.0)` returns the signal around each peak (`(33, 512)` here).

YASA's slow-wave amplitude limits are set for scalp EEG: intracranial slow waves often exceed its
`amp_neg` and `amp_ptp` maxima and are discarded. Pass `amp_neg`, `amp_pos` and `amp_ptp` to
`detect_slow_waves`, set from the recording. YASA does not tell a K-complex from another slow wave.

## Do the stimuli evoke them?

`evoked_events` compares the share of stimuli followed by an event with the share preceded by one
(exact McNemar test) and, with `sham`, with the share after random onsets in the same stages, away
from the stimuli (`sham_onsets`):

```python
from seegma.sleep import evoked_events, sham_onsets

n2n3 = np.isin(stage_of(onsets, stages), (2, 3))        # 51 of the 58 stimuli
sham = sham_onsets(stage_intervals(stages, (2, 3)), int(n2n3.sum()), n_sets=1000, avoid=onsets, seed=0)
r = evoked_events(sp["Start"].to_numpy(), onsets[n2n3], post=(0.3, 1.3), pre=(-1.3, -0.3), sham=sham)
```

| key | value | |
|---|---|---|
| `n` | 51 | stimuli tested |
| `post`, `pre` | 0.647, 0.0 | share with a spindle starting after, and before |
| `post_only`, `pre_only` | 33, 0 | stimuli with one after and none before, and the reverse |
| `p_mcnemar` | 2.3e-10 | post against pre |
| `sham` | 0.0 | mean share after the sham onsets |
| `p_sham` | 0.001 | (1 + sham sets reaching `post`) / (1 + 1000) |

The two windows of a stimulus must not reach the next stimulus, or the pre window holds the previous
response (a warning says so). `events_after(starts, onsets, window)` gives the same information
trial by trial, for instance to enter a following slow wave (a down-state suppresses high gamma) as
a covariate. These tests describe one patient; across patients, test each patient's post minus pre
share with a sign flip (`seegma.stats.signflip_p`; [decisions](decisions.md#stimuli-during-sleep)).

## A baseline period for the night

step05_B refers the continuous envelopes of a night to a period of stable wake
([preprocessing](../preprocessing/README.md#step05_b-bipolar-montage-band-envelopes-and-epochs)).
`last_wake_baseline` and `sleep_onset` find it (`baseline = 'last_wake'`); `suggest_baseline` and
`stable_wake` suggest one (`baseline = 'period'`). Both pick the wake epochs where the sEEG is most
stable (`stability_index`).

## Limits

Within one patient, a contrast between stages has no valid p-value in seegma: the epochs of a stage
are neighbours in time, and the stage is confounded with any slow drift
([decisions](decisions.md#spontaneous-sleep)).
