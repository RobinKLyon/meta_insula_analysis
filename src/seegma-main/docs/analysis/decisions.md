# Decisions: one path per kind of study

Each kind of study the lab runs has a default path; leave it only when a check says so, not by
preference. Write every choice in the study's [plan](#the-plan) before looking at the results: a choice made after
looking counts as one more test.

| study | example | goes to |
|---|---|---|
| a task with trials: a stimulus, a contrast or a regressor | detection near threshold, discrimination with confidence (perithr, meta_rdk, conscious_nap awake) | [Task with trials](#a-task-with-trials) |
| stimuli during sleep | sounds during a nap or a night (conscious_nap nights, perithr_hug_sleep) | [Stimuli during sleep](#stimuli-during-sleep) |
| sleep without stimuli | stages compared, spindles and slow waves | [Spontaneous sleep](#spontaneous-sleep) |
| a change of state | loss and recovery of consciousness under anaesthesia (anesth_uab) | [A change of state](#a-change-of-state) |

The methods are in [baselines](baselines.md), [inference](inference.md) and
[statistics](statistics.md).

## The correction scheme, the same for every study

The level of the claim decides between FWE and FDR, the same way in every study.

| claim | test | read |
|---|---|---|
| this patient has an effect in this region | cluster test, adjacency `shaft` | `p_fwe`, corrected over channels and time |
| these channels respond in this patient | cluster test per channel over time, `channel_adjacency(..., mode="none")` | `p_fdr = fdr_bh(res["p_fwe_time"])`, one per channel |
| an ROI responds, in one window chosen in advance (the default) | `group_signflip` on one number per channel | nothing is tested over time, so nothing is corrected over time |
| an ROI responds, when the timing is the question | `group_signflip_time` on each patient's mean time course of the ROI ([code](statistics.md#over-time)) | `p_fwe`, corrected over time; the period where `p_fwe_map` ≤ 0.05 |
| the 2 to 5 ROIs declared in the plan | `group_signflip(..., correction="fwe")`; for time courses, `fdr_bh` on the ROIs' `p_fwe` | `p_fwe` across the declared ROIs ([why not FDR](inference.md#where-seegma-is-stricter-or-looser-than-you-may-expect)) |
| exploratory ROIs, whole-brain maps | `fdr_bh` | `p_fdr`, reported as exploratory |
| an ROI with fewer than six patients | `prevalence_inference`, `permutation_cluster_nulls`, or a case series with each patient's own test | existence: no test of the population mean can reach 0.05 (five patients: 0.0625 at best) |

Read no latency from where significance starts: an ROI time course supports a period of effect,
not an onset. Several bands or contrasts on one ROI belong to its family: run them with the same
`seed` on the same observations, stack their nulls and take `maxstat_p`, or count each one in the
family across ROIs. Exploratory results propose the next study's declared ROIs; they are not this
study's findings. Report a null result with its bound (`injection_curve`, `detection_threshold`):
"not detected above X dB at this n".

## Choosing the channels

Three routes are valid, depending on the data you have. The route goes in the plan.

```mermaid
flowchart TD
    Q{"Is there a run or an experiment<br/>that is not the one tested,<br/>where the same channels respond?"}
    Q -- yes --> IND["Independent localiser<br/>select there, test here<br/>(perithr: experiment 1 selects,<br/>experiments 2 and 3 test)"]
    Q -- no --> C{"Is the test a contrast or a regressor<br/>(hit vs miss, intensity, confidence)?"}
    C -- yes --> LF["Label-free localiser on the same data<br/>responsive_channels(Y): the response<br/>pooled over all trials, blind to the labels,<br/>then permutation_cluster_glm on those channels"]
    C -- "no: the response itself<br/>(post vs pre), or a state" --> ALL["No selection<br/>every channel of the ROI goes to group_signflip,<br/>weights= for their precision"]
```

Never valid: selecting on the contrast or regressor that is then tested, on one condition's trials,
or on anything computed with the labels; and testing, on the selected channels, the response that
selected them.

## A task with trials

The lab's usual design: 200 to 300 trials over 45 to 60 minutes, in blocks of 5 to 7 minutes with
all conditions interleaved, sometimes with separate blocks of another kind (a localiser, a
no-report block); a contrast (seen against unseen) or a regressor (intensity, decision time,
confidence); a few patients; two to five declared ROIs.

```mermaid
flowchart TD
    A["Pipeline defaults: step03 marks the bad channels,<br/>step06 proposes the bad epochs on the bipolar signal<br/>(ied_aied_threshold and bad_epochs_ied_share fixed in the plan)"]
    A --> B{"The claim"}
    B -- "a channel responds<br/>(post vs pre)" --> R["baseline db<br/>permutation_cluster_1samp"]
    B -- "a contrast or a regressor" --> D{"How are the conditions arranged?"}
    D -- "interleaved within blocks<br/>(the usual design)" --> P{"Placebo test: does the condition<br/>predict the baseline level?<br/>(baseline_level_from_db as the outcome)"}
    P -- no --> LOG["mode log, covariate=baseline level,<br/>C(block) in the design<br/>(about twice the power of db)"]
    P -- yes --> DB2["baseline db, and report<br/>the baseline difference"]
    D -- "in different blocks<br/>(report vs no-report,<br/>localiser vs task)" --> BT{"Placebo test between<br/>the block types"}
    BT -- "no difference" --> DB["baseline db"]
    BT -- "a difference" --> NO["no baseline separates anticipation<br/>from the response: report both levels,<br/>claim no difference of response"]
    DB --> G
    DB2 --> G
    LOG --> G["permutation_cluster_glm, strata=block<br/>(and the levels of a correlated covariate,<br/>e.g. intensity for detection)"]
    R --> M
    G --> M["Within the patient: channel map<br/>(mode none, p_fwe_time, fdr_bh) or region (p_fwe)"]
    M --> H{"Group stage"}
    H -- "6 patients or more on the ROI" --> F["one window per ROI, chosen in advance<br/>channel_table(..., snr=...)<br/>group_signflip(formula='effect ~ 1 + snr', correction='fwe')"]
    H -- "fewer than 6" --> E["existence: prevalence_inference<br/>or permutation_cluster_nulls"]
```

| step | default | move off it only when |
|---|---|---|
| exclusion | step03 and step06 as configured; epileptic contacts kept unless step03 proposes them for their rate of discharges (`ied_chans_rate`, 20 a minute), the discharges of the others reject epochs (`bad_epochs_ied_share` 0.2 for epochs of about 3 s, [below](#interictal-discharges)) | the plan says otherwise, with the numbers it costs (channels, epochs) reported |
| baseline | `db`, window from `suggest_baseline_window` | conditions interleaved within blocks and a passed placebo test: `log`, the baseline level as a covariate, the block in the design |
| channels | the route of the plan ([above](#choosing-the-channels)) | |
| within the patient | `permutation_cluster_1samp` (response), `permutation_cluster_glm` (contrast, regressor) | |
| group window | one window per ROI, from independent data, the literature, or the timing of the pooled response | the timing is the question: the ROI time course ([above](#the-correction-scheme-the-same-for-every-study)) |
| group test | `group_signflip`, `snr` (or trial count) as a covariate, `correction="fwe"` across the declared ROIs | fewer than six patients: existence |
| decoding | `decode(..., groups=runs)`, its `p_perm`; across patients `permutation_cluster_nulls` or `prevalence_inference` | |

### Why the arrangement of the conditions decides the baseline

In a simulation of this design, with conditions interleaved within blocks, `log` + covariate kept
the error rate and about doubled the power of `db`, also under a strong drift (0.39 with `db`, 0.79
with `log` + covariate, 0.85 with the block added). Between block types, where the block's own
level is confounded with the condition, `log` failed (0.48 false positives at 0.05), and so did
`db` once one block type raised the pre-stimulus level (0.67), as preparing to report does
([technical details](technical_details.md#the-labs-block-design-simulations)).

Shuffle within blocks (`strata=block`), as the conditions were randomised. Keep `C(block)` in the
design even when the conditions are balanced within blocks: a contrast the participant produces
(hits, confidence, decision time) can follow the block level, as fatigue lowers both, and with no
effect `log` + covariate then rejected 0.12 to 0.39 of the time at 0.05, against 0.05 with
`C(block)`. A localiser block serves as the independent localiser of the
[channel selection](#choosing-the-channels).

### Interictal discharges

step06 proposes an epoch when at least `bad_epochs_ied_share` of its bipolar channels hold a
discharge. The default, 0.1, was set on 1-s windows of sleep recordings
([benchmarks](../../benchmarks/README.md)) and rejects about twice as much on 3-s task epochs. On
the 33 runs of conscious_nap and pink_absence (3-s epochs from −1 s, AiED at 0.7):

| share | epochs proposed, conscious_nap / pink_absence | runs losing more than half their epochs |
|---|---|---|
| 0.1, on a 1-s window | 8 % / 10 % | |
| 0.1 | 19 % / 23 % (median per run 15 % / 9 %) | 6 |
| 0.1, counted per second of the epoch | 17 % / 20 % | |
| 0.2 | 9.5 % / 11.6 % | 2 |

The rise comes from the number of seconds in which a discharge can fall, not from the number of
channels, so the share is not redefined with the epoch length. For epochs of about 3 s, write
`bad_epochs_ied_share = 0.2` in the plan and report the epochs rejected per patient; keep 0.1 for a
night (1-s windows). Since 0.2 is matched on the rejection rate, not on the results, run the
analysis again at 0.1 (and, if the plan declares it, with the IEDs not looked for,
`bad_epochs_ied_share = None`) and report the effects, their intervals and the epochs kept beside
the main result. Report a conclusion that depends on the share as such.

The share catches widespread events: at 0.2 the epochs of a focal discharge on a few channels stay
in, and so does what those channels carry. A discharge shifts its channel's 70-148 Hz response in
the epoch by 0.12 SD of its epochs (positive in 29 of 32 runs) and multiplies its extreme values by
ten (|z| > 4: 1.0 % of the epochs, against 0.1 %); a channel without one moves by 0.04 SD, with no
more extreme values, when 10 % of the others hold one.

### Trial-level regressors

Variables measured on each trial (decision time, confidence) are regressors of the model
(`design_matrix("detected * confidence", trials)`), centred when they interact
(`marginal_effect_centring`). A variable that drifts over the session (decision time with fatigue,
intensity with a staircase) gets the trial index or the block as a covariate.

At the group stage, test each channel's slope from the within-patient model with `group_signflip`.
A mixed model of all the trials (`group_lmm`, with a random slope per patient) may be reported
beside it on an ROI of seven patients or more. It replaces `group_signflip` only where
`calibrate_group_lmm`, run on that ROI's table, keeps the false positives at the nominal rate under
both of its nulls (at most 9 of 100 null data sets) and the fit gives `slope_sd > 0`. Write that
rule and its ROIs in the plan. A mixed model without the patient slope is never the group test
([mixed_models.md](mixed_models.md#which-one-when)).

## Stimuli during sleep

Trials as in a task, but the state changes slowly under them: the stage, and within it the slow
oscillation. Stages come in long blocks, so they behave like conditions in blocks.

```mermaid
flowchart TD
    S["Stage of every 30-s epoch: expert scoring, or step05_A<br/>(compared with MATLAB on one night);<br/>each trial takes the stage of its epoch"]
    S --> X["step06 as for a task;<br/>trials followed by an awakening left out (plan)"]
    X --> B["baseline db for every question:<br/>stages are blocks over a drifting signal,<br/>so no log + covariate"]
    B --> Q{"The claim"}
    Q -- "a response within one stage" --> W["permutation_cluster_1samp<br/>on the trials of that stage"]
    Q -- "the response differs between stages" --> T["one value per patient and stage,<br/>the difference tested across patients<br/>(group_signflip or signflip_p)"]
    Q -- "the stimulus evokes<br/>a spindle or a slow wave" --> K["sleep.detect_spindles / detect_slow_waves<br/>sleep.evoked_events (post vs pre,<br/>sham onsets in the same stages)"]
    K --> KG["across patients: each patient's<br/>post minus pre, signflip_p"]
    W --> C["covariate: an evoked slow wave<br/>(down-state) on the trial"]
```

- Test stage contrasts across patients only. Within a patient, trials of one stage are neighbours
  in time and a slow drift is confounded with the stage; seegma has no permutation that keeps that
  structure (blocks, circular shifts), so there is no valid p-value.
- Report the baseline level per stage (`baseline_level_from_db`) beside the `db` response: a smaller
  response in N3 can come from a different starting point.
- An evoked slow wave is a down-state and suppresses high gamma. Mark the trials where one starts
  after the stimulus (`events_after`) and enter it in the model, or test the trials with and without
  separately.
- On intracranial contacts, set YASA's `amp_neg`, `amp_pos` and `amp_ptp` from the recording: its
  defaults are for scalp EEG and miss large slow waves ([sleep](sleep.md)).

## Spontaneous sleep

No stimulus and no trial: the observations are consecutive 30-s epochs, grouped in stages.

```mermaid
flowchart TD
    S["Stages: expert scoring, or step05_A"]
    S --> Q{"The measure"}
    Q -- "band power, spectrum" --> P["welch_psd per epoch, in dB;<br/>spectral_parameters to tell a band from<br/>a change of the 1/f slope, which differs by stage"]
    Q -- "high-gamma envelope" --> H["step05_B continuous, baseline 'last_wake' or 'period'<br/>(stable wake: the last before sleep, or a period fixed in the plan)"]
    Q -- "spindles, slow waves" --> E["sleep.detect_spindles / detect_slow_waves,<br/>event_density per stage"]
    P --> G
    H --> G
    E --> G["one value per channel and stage,<br/>the stage difference tested across patients:<br/>channel_table + group_signflip(correction='fwe')"]
```

- Test stage contrasts across patients, as [above](#stimuli-during-sleep); describe each patient
  (effect sizes, densities).
- A difference in band power between stages is often a difference in 1/f slope. Report the aperiodic
  exponent and the periodic power separately (`spectral_parameters`) before naming an oscillation.
- The `('sliding', s)` baseline removes whatever varies more slowly than its window, part of a stage
  included: use it for brief events, and `'last_wake'` or `'period'` for stage comparisons.

## A change of state

Anaesthesia and any slow transition: awake, loss of consciousness, recovery. Each patient has one
or two transitions, so the patient is the unit.

```mermaid
flowchart TD
    S["States fixed in the plan, from the clinical log<br/>(awake before induction, after loss of responsiveness...),<br/>with margins around the transitions"]
    S --> Q{"The measure"}
    Q -- "power" --> P["welch_psd per epoch in each state, in dB;<br/>spectral_parameters: anaesthetics change the 1/f slope"]
    Q -- "high gamma" --> H["step05_B continuous, baseline 'period'<br/>= the awake period before induction"]
    Q -- "connectivity" --> C["spectral_connectivity per state;<br/>wpli or imcoh rather than coh<br/>(volume conduction between near contacts)"]
    P --> G
    H --> G["one value per channel (or pair) and state:<br/>the state difference"]
    C --> G
    G --> T{"patients on the ROI"}
    T -- "6 or more" --> F["channel_table (pairs as rows for connectivity,<br/>grouped by patient) + group_signflip(correction='fwe')"]
    T -- "fewer" --> K["case series: each patient's change,<br/>and how many go the same way;<br/>no population p-value"]
```

- Pairs are not independent observations. Build a table with one row per pair and the patient as
  the group, so that `group_signflip` flips each patient's pairs together.
- `connectivity_permutation` tests coupling within a state, against epochs shuffled between
  channels, not a change between states. Test the change across patients.
- State contrasts within a patient get no p-value: one transition, epochs correlated in time.
- When the effect-site concentration is logged, regress the measure on it per patient and test the
  slopes across patients.

## The plan

Write it before looking, in the study's repository, and keep it beside the results.

| item | what to write |
|---|---|
| claims | each claim, about one patient or the population; the 2 to 5 declared ROIs; the rest exploratory |
| contrast | the contrast or regressor, its coding, the covariates (snr, trial index, block, intensity) |
| windows | the window of the group stage for each ROI, and where it comes from; or "time course" |
| baseline | mode and window; for `log`, the placebo test and its result |
| exclusion | the step03 and step06 settings that differ from the defaults (`ied_aied_threshold`, `bad_epochs_ied_share`...), and the run again with `bad_epochs_ied_share` 0.1 that is reported beside the result |
| channels | the selection route |
| tests | the test at each level, the number of permutations, the seed; for a mixed model, its random effects and the calibration that admits it |
| correction | the scheme above, unchanged, or the reason it is changed |
| stages, states | how they are scored or defined, and the margins around transitions |

## Open questions

- step05_A staging (SleepSEEG, YASA) was compared with the MATLAB pipeline on one night (under 1 %
  of the epochs differ), not with expert scoring. Prefer expert scoring when it exists
  ([sleep](sleep.md)).
- The baseline as a covariate is validated on simulations and on one dataset (conscious_nap). The
  drift and block shifts in the simulations are guesses, to be measured on real recordings (the hit
  rate against the baseline level, block by block).
