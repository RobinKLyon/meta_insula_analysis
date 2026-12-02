# Analysis: technical details

The reasons for the analysis defaults, and the measurements the other [analysis pages](README.md)
summarise. The numbers come from the scripts next to these pages ([baselines.py](baselines.py),
[sensitivity.py](sensitivity.py), [inference.py](inference.py), [corrections.py](corrections.py),
[mixed_models.py](mixed_models.py); none needs data) or, where stated, from the lab's datasets.

## Why the defaults are what they are

Each of these cost a project time or a result.

- A rejection criterion must not see the response. Rejecting on the whole-epoch envelope removes
  the trials with the largest responses; rejecting on baseline stability turned a null response
  into a significant one. `preprocess.epochs` rejects on the broadband, or on the pre-stimulus
  window.
- Percent change against a per-trial baseline is biased: a noisy denominator inflates the mean, most
  in the low bands. Use `db` (Hayat et al. 2022); `pct` reproduces old numbers.
- Band power cannot tell an oscillation from a shift of the 1/f background, which moves with
  vigilance and anaesthesia; `spectral.spectral_parameters` separates them.
- An RDM that is not cross-validated is positively biased; `rsa.crossnobis_rdm` has a zero null,
  and negative distances are noise.
- Zero-phase filtering smears an onset backwards (~40 ms and ~2.3 % of the response at 512 Hz with
  20-Hz sub-bands). The default baseline ends 150 ms before onset; `suggest_baseline_window`
  measures where it may end for a given filter (−0.04 s for these sub-bands:
  [envelopes.md](envelopes.md#baseline-window)).
- Robust z fails when much of the montage is bad; the `max_bad_fraction` ceilings make the failure
  loud.
- Spike detectors use median/MAD throughout, never a standard deviation, which discharges inflate.
- `pinv` hides redundancy: `fir.vif` returns `inf` for a redundant column, and
  `fir.contrast_efficiency` 0 for an unidentifiable contrast.
- Benjamini-Hochberg is step-up: without the cumulative minimum it is not monotone.
- With few subjects, the subject is the exchangeable unit: `stats.group.signflip_p` flips whole
  subjects, and `group_signflip` reports the test's floor (`p_signflip_min`). With three subjects no
  p-value goes below 0.25.
- A mixed model of trials needs a random slope per patient for the tested effect; without it the
  effect is tested against the trials, not the patients (11 % and 44 % false positives on meta_rdk).
  `stats.group_lmm` always keeps that slope, even when its variance is estimated at zero, which is
  where selecting the structure from the data fails with few patients
  ([below](#the-false-positive-rate-on-meta_rdk)). `stats.calibrate_group_lmm` measures the result on
  your table.
- One optimiser is not enough for a mixed model: statsmodels' L-BFGS stopped short of the optimum on
  a third of the meta_rdk tables while reporting convergence. `group_lmm` keeps the best of four, and
  `reml_short` says how far the fit is from the optimum.
- Benjamini-Hochberg across few regions cannot reach 0.05 with few patients: it multiplies the
  smallest p by the number of regions. `group_signflip` therefore follows `p_fwe` by default, which
  keeps each region's own floor, and returns `p_fdr` beside it
  ([below](#corrections-across-regions-simulations)). Choose between them before looking
  ([inference](inference.md)).
- A cross-validated AUC is not centred on 0.5: test it against a permutation null, and across
  patients against each patient's own (`stats.permutation_cluster_nulls`).
- A sign flip is no null for a difference between trials: `stats.permutation_cluster_glm` permutes
  the regressor instead, within strata of a covariate it is correlated with.
- Overlap of two thresholded maps is not a test: `stats.group.correspondence` regresses one effect on
  the other.
- A null needs a bound: `stats.injection` gives the smallest effect recovered at 80 % power.
- Dim non-significant channels, do not hide them: coverage matters. A bilateral group has no
  centroid, so `viz.group_marker_specs` splits by hemisphere.
- Read a transform's convention off the data, not the file name; MNI is not precise enough to label
  with ([reference.md](../localisation/reference.md)).

Results that differ from an older pipeline usually come from one of these defaults.
[PROVENANCE.md](../PROVENANCE.md) gives each tool's sources, what was changed or left out, and
why.

## Envelopes: the filters

`band_envelope` band-pass filters with second-order sections (`butter(..., output="sos")` and
`sosfiltfilt`), not transfer-function coefficients with `filtfilt`. On 60 s of pink noise, the
relative error of an order-5 band-pass realised as `b, a` against `sos` is 3e-11 at 512 Hz, 5e-8 at
1024 Hz, 3e-5 at 2048 Hz and 1e-2 at 4096 Hz: hygiene below about 2 kHz, a real bug above it, at no
cost. The pipeline's own order is 4 (`filter_order`, [constants.md](../preprocessing/constants.md)).

The continuous recording is filtered before epoching, since filtering epochs puts an edge artefact
at both ends of each. The default sub-bands are 20 Hz wide on a 10-Hz hop; 10-Hz sub-bands nearly
double the acausal smear of an onset (71 ms against 40 ms at 512 Hz) and quadruple the leak into a
baseline ending at zero, for no gain in the envelope.

## Baselines: the covariate on real data and on simulations

The evidence for `mode="log"` with the baseline level as a covariate ([baselines.md](baselines.md)).

### Real data (conscious_nap)

In ten patients (1,468 channels, 111 to 132 trials each), the slope of the post-stimulus level (0 to
0.4 s) on the baseline level (−0.5 to −0.04 s) had a median of 0.10 (quartiles 0.02 and 0.19), where
subtraction assumes 1. Subtracting the baseline multiplied the residual variance by 1.6 to 1.8
(median per patient) and increased it in 98 % of channels.

To measure the cost, hit and miss labels were shuffled within each intensity level and a known
difference added to the pseudo-hits (real noise, known effect). The covariate was worth about 1.7
times as many trials as subtraction (median over patients; 1.45 to 2.29 across patients and effect
sizes); at 0.5 dB it detected the difference in 39 % of channel tests against 25 %, with false
positives at 5 % for both. The planted difference is a constant, so the absolute numbers are
optimistic; the comparison is not. Script: conscious_nap's `data_analysis/baseline_sensitivity.py`,
run on big-volta.

### Simulations

[sensitivity.py](sensitivity.py), section 1: 40 trials, a 1.5 dB difference between two conditions,
a baseline of 4 or 16 independent samples, with or without a slow channel drift (a random walk of
1 dB per trial). Power / false-positive rate at 0.05:

| conditions | baseline | drift | `db` | `log` + covariate | `log` alone |
|---|---|---|---|---|---|
| interleaved | 4 samples | none | 0.29 / 0.05 | 0.65 / 0.05 | 0.66 / 0.05 |
| interleaved | 4 samples | 1 dB/trial | 0.29 / 0.05 | 0.44 / 0.05 | 0.37 / 0.06 |
| interleaved | 16 samples | none | 0.48 / 0.06 | 0.63 / 0.05 | 0.65 / 0.05 |
| interleaved | 16 samples | 1 dB/trial | 0.49 / 0.05 | 0.51 / 0.04 | 0.33 / 0.05 |
| in blocks | 4 samples | none | 0.29 / 0.05 | 0.65 / 0.05 | 0.66 / 0.05 |
| in blocks | 4 samples | 1 dB/trial | 0.28 / 0.04 | 0.58 / **0.49** | 0.68 / **0.65** |
| in blocks | 16 samples | 1 dB/trial | 0.48 / 0.05 | 0.48 / **0.23** | 0.69 / **0.65** |

With interleaved conditions the covariate is never worse than subtraction and often much better,
in these simulations, where the contrast does not depend on the block. A contrast the participant
produces can depend on it ([below](#the-labs-block-design-simulations)); the block then goes in the
design and the permutation stays within blocks. With conditions in blocks (all hits in one half, as in report
against no-report blocks) and a drifting signal, drift is confounded with condition. Only per-trial
subtraction then keeps false positives at 5 %: the covariate removes only part of the drift, and
with no baseline two thirds of the tests are false positives.

### A smoothed baseline

A baseline blended with those of neighbouring trials is not offered. On conscious_nap it beat
subtraction (1.66 times the trials) but never the covariate. In simulations with conditions in
blocks it inflated false positives (0.08 to 0.22, even without drift): neighbouring trials share
their reference, so their errors are correlated within a condition, which no test assuming
independent trials allows for.

## The lab's block design: simulations

[sensitivity.py](sensitivity.py), sections 6 and 7, simulates the design most lab tasks use: 252
trials in six blocks, conditions interleaved within each block, separate block types, a 0.75 dB
effect, a slow drift and a level shift between blocks. Conclusions for the baseline and the design
matrix: [decisions.md](decisions.md#a-task-with-trials).

Power / false positives at 0.05, by how the conditions are arranged:

| contrast | `db` | `log` + covariate | `log` + covariate + block |
|---|---|---|---|
| conditions interleaved within blocks | 0.39 / 0.06 | 0.79 / 0.03 | 0.85 / 0.04 |
| the same, with a strong drift (0.3 dB per trial) | 0.40 / 0.05 | 0.66 / 0.03 | 0.79 / 0.04 |
| conditions alternating in runs of 10 trials, strong drift | 0.37 / 0.04 | 0.65 / 0.02 | 0.79 / 0.07 |
| between block types | 0.43 / 0.06 | 0.66 / 0.48 | (the block is the condition) |
| between block types, the pre-stimulus level 1 dB higher in one type | 0.11 / 0.67 | 0.59 / 0.50 | |

Within blocks, the covariate keeps the error rate and doubles the power. Between block types, the
block level is confounded with the condition: `log` always fails, and `db` fails as soon as one block
type raises the pre-stimulus level (preparing to report does). The permutation follows the
randomisation: conditions were shuffled within blocks, so `strata=block` shuffles them there.

Keep the block in the design even when the conditions are balanced within blocks: a contrast the
participant produces is not, since hits, errors, confidence and decision time can differ between
blocks. When the hit rate follows the block level (fatigue lowers both), the covariate removes only
part of that level (its slope on the baseline is small, 0.10 on conscious_nap) and the rest enters
the contrast. False positives at 0.05 with no effect:

| hit rate across blocks | `db` | `db` + block | `log` + covariate | `log` + covariate + block |
|---|---|---|---|---|
| constant | 0.051 | 0.058 | 0.061 | 0.053 |
| 0.5 ± 0.15, following the block level | 0.061 | 0.055 | 0.120 | 0.055 |
| 0.5 ± 0.3, following the block level | 0.050 | 0.040 | 0.387 | 0.045 |

`db` compares each trial with its own baseline, so the block level cancels trial by trial; with
`log`, `C(block)` in the design removes it, at a cost of five degrees of freedom in 250 trials. The
simulated drift and block shifts are guesses, to be measured on real recordings (hit rate against
baseline level, block by block).

## Corrections across regions: simulations

Why `group_signflip` follows `p_fwe` by default, and where Benjamini-Hochberg gains
([inference.md](inference.md#where-seegma-is-stricter-or-looser-than-you-may-expect);
[corrections.py](corrections.py)). With six patients, three to five regions and an effect in
one of them, `p_fwe` called that region in 25 to 30 % of the data sets and `p_fdr` in 0 to 4 %, at a
family-wise error of 5 % or less; with eight patients, 64 to 73 % against 53 to 68 %. Once the floor
is out of the way and several regions carry an effect, Benjamini-Hochberg gains: with eight
patients, five regions and an effect in three, `p_fdr` called 79 % of those regions and `p_fwe` 66 %;
with an effect in all five, 88 % and 68 %.

## Options for few trials and few patients: simulations

The simulations behind the gains listed in [sensitivity.md](sensitivity.md)
([sensitivity.py](sensitivity.py), several minutes).

### Existence from each patient's own null (section 2)

Five patients, each with a clear response; 100 simulations; rejection rate with the effect /
without:

```
   sign flip of patient means         0.00 / 0.00
   permutation_cluster_nulls          1.00 / 0.07
   prevalence_inference, gamma0 = 0   1.00 / 0.02
```

With 100 simulations, 0.07 is within the sampling error of 0.05 (± 0.04).

### Precision weights (section 3)

Eight patients, ten channels each per region, half well estimated (se 0.2) and half poorly
(se 1.0), a true effect of 0.15; power / false-positive rate, 1000 simulations:

```
   same true effect in every channel  unweighted 0.34 / 0.05;  1/se^2 0.96 / 0.04;  1/(se^2 + median se^2) 0.72 / 0.05
   true effects vary (SD 0.3)         unweighted 0.31 / 0.04;  1/se^2 0.61 / 0.05;  1/(se^2 + median se^2) 0.53 / 0.05
```

The variance differs 25-fold between channels here: large, but not rare when trial counts or noise
levels differ between contacts. Choosing the weights:
[sensitivity.md](sensitivity.md#3-precision-weights-in-the-group-stage).

### A regularised t (section 4)

Six patients, 10 channels × 30 time points, each point with its own noise level, a response on
3 channels × 10 time points; share of the 3 planted channels found / false-positive rate,
60 simulations:

```
   sigma 0: 0.07 / 0.00;  sigma 0.001: 0.09 / 0.02;  sigma 0.01: 0.28 / 0.00;  sigma 0.1: 0.49 / 0.00
```

MNE suggests 1e-3, which changed little here; 0.01 to 0.1 multiplied the power by four to seven.
When a larger `sigma` helps and when it costs:
[sensitivity.md](sensitivity.md#4-a-regularised-t-in-the-cluster-tests).

### A localiser (section 5)

One patient, 80 trials, 40 channels × 20 time points; 5 channels respond to every trial and 3 of them
respond more to hits; share of the 3 found / false-positive rate, 40 simulations:

```
   all 40 channels 0.33 / 0.00;  localiser-selected 0.71 / 0.05   (channels selected: median 5)
```

## Mixed models: calibration, simulations and checks

The measurements behind [mixed_models.md](mixed_models.md): simulated cohorts
([mixed_models.py](mixed_models.py), about twenty minutes) and the meta_rdk reanalysis in which the
question arose.

### The false-positive rate on meta_rdk

The rates in [mixed_models.md](mixed_models.md#the-slope-per-patient-is-the-whole-point) (52 region
tables, 100 null data sets per null, at 0.05) were measured with Gaussian models of log high gamma and
Satterthwaite tests. Under the population null (each patient's relation given a random sign), they
depend on the number of patients:

| random effects | 2-4 patients | 5-6 | 7-9 | 10 or more |
|---|---|---|---|---|
| intercepts only | 0.43 | 0.37 | 0.42 | 0.71 |
| patient slope, uncorrelated, always kept (`group_lmm`'s default) | 0.15 | 0.08 | 0.05 | 0.06 |
| patient slope with its correlation, always kept (lme4) | 0.09 | 0.07 | 0.02 | 0.04 |
| slope kept only if a likelihood-ratio test supports it (`random="parsimonious"`) | 0.27 | 0.16 | 0.12 | 0.04 |

Intercepts only also fail under the sharp null, in which nobody has any relation, because a
patient's channels share their trial-to-trial fluctuations while the model counts every channel of a
trial as a new observation. The simulated cohorts below show the same (0.09 to 0.13 with trial noise
shared between channels).

A slope variance estimated at exactly zero gives the intercepts-only fit and its degrees of freedom.
Between that and a well-estimated variance (about n − 1 degrees of freedom), a small, poorly
estimated variance gives fewer degrees of freedom than patients, and a conservative test. Over many
data sets the two errors partly cancel, so the overall rate is acceptable from about seven
patients.

A second calibration on meta_rdk measured the two regimes apart: 43 region tables with 5 to 11
patients, built from seegma's own epochs; block and baseline level removed within each channel, then
`y ~ 0 + x + (0 + x | patient)`; 1000 null data sets per table. Overall the model held its level: 4.4
to 5.0 % under the sharp null, and under the population null 3.1 %, 0.3 % and 5.4 % with 6, 7 and 11
patients (8.3 % with 5). But a third of the null fits had a slope variance of zero (`slope_sd == 0`,
`boundary`), and those rejected 13.0 % of the time, against 0.7 % for the others. Hence the rule in
[mixed_models.md](mixed_models.md): a p-value from such a fit is never reported alone.

### Simulated cohorts

Each cohort has trial-to-trial noise shared by a patient's channels, which no model is told about.
Share of cohorts with p ≤ 0.05, 200 cohorts per cell (a true 0.05 can read anywhere from 0.02 to
0.08):

| truth | patients | intercepts only | `group_lmm` | channels' slopes, Wald z (`fit_mixedlm`) | channels' slopes, sign flip (`group_signflip`) | `group_lmm`, sign flip when its slope variance is 0 |
|---|---|---|---|---|---|---|
| nobody has a relation | 6 | 0.110 | 0.070 | 0.105 | 0.030 | 0.030 |
| | 8 | 0.125 | 0.055 | 0.125 | 0.070 | 0.070 |
| | 12 | 0.090 | 0.030 | 0.055 | 0.050 | 0.040 |
| each patient has one (sd 0.10), none on average | 6 | 0.330 | 0.040 | 0.085 | 0.030 | 0.040 |
| | 8 | 0.350 | 0.060 | 0.110 | 0.065 | 0.060 |
| | 12 | 0.360 | 0.070 | 0.100 | 0.060 | 0.070 |
| a relation of 0.10 on average (sd 0.10) | 6 | 0.860 | 0.355 | 0.535 | 0.270 | 0.325 |
| | 8 | 0.875 | 0.490 | 0.610 | 0.475 | 0.485 |
| | 12 | 0.940 | 0.660 | 0.750 | 0.670 | 0.660 |

The first six rows are false positives, the last three power; the power of intercepts only there is
that of a test that does not hold its level. The sign flip is exact, and its 0.070 is within the
noise of 200 cohorts. The last column is the rule of [Which one, when](mixed_models.md#which-one-when):
the mixed model, and the sign flip when the slope variance is zero. Interpretation:
[mixed_models.md](mixed_models.md#what-the-simulations-show).

`group_lmm` split by what its fit said of the patients' slopes:

| truth | patients | fits with a slope variance of 0 | rejected among them | rejected among the others |
|---|---|---|---|---|
| nobody has a relation | 6 | 0.44 | 0.159 | 0.000 |
| | 8 | 0.34 | 0.119 | 0.023 |
| | 12 | 0.25 | 0.102 | 0.007 |
| each patient has one (sd 0.10), none on average | 6 | 0.06 | 0.250 | 0.027 |
| | 8 | 0.05 | 0.400 | 0.042 |
| | 12 | 0.02 | 0.667 | 0.061 |
| a relation of 0.10 on average (sd 0.10) | 6 | 0.07 | 1.000 | 0.310 |
| | 8 | 0.04 | 1.000 | 0.472 |
| | 12 | 0.01 | 1.000 | 0.657 |

The overall 5 % averages the fits with a zero slope variance and the others. When patients do
differ, the variance is rarely put at zero, but a fit that does so rejects one time in four or more:
its p-value says little either way.

### The calibration table

`calibrate_group_lmm` on the simulated cohort of 8 patients and 20 channels in
[mixed_models.md](mixed_models.md#using-it) (its two nulls, and what `calibrated` means:
[Calibrate on your own table](mixed_models.md#calibrate-on-your-own-table)):

```
   random       null   n  n_failed  n_rejected  false_positive_rate  p_inflated  calibrated  singular  not_converged  slope_zero  rate_slope_zero  rate_slope_positive
    slope      sharp 100         0           5                 0.05       0.564        True       0.4            0.0         0.4            0.125                 0.00
intercept      sharp 100         0          13                 0.13       0.001       False       0.0            0.0         0.0              NaN                  NaN
    slope population 100         0           3                 0.03       0.882        True       0.0            0.0         0.0              NaN                 0.03
intercept population 100         0          23                 0.23       0.000       False       0.0            0.0         0.0              NaN                  NaN
```

The last two columns split the slope model's rejections by what the fit said. Under the sharp null,
40 of the 100 fits put the slope variance at zero, and all five rejections are among them (12.5 %,
against none of the other 60): the same split as on meta_rdk.

### Residual checks

`mixed_residual_checks` on the same cohort, as simulated and with the response turned from log power
into power (what the function reports and how to read its two rows:
[Is the fit sound?](mixed_models.md#is-the-fit-sound)):

```
log power (as simulated)
                ks_d   ks_p  dispersion  dispersion_p  outliers  outliers_expected  x_rho  x_p_bins
conditional    0.016  0.737       0.988         0.744     0.007              0.008 -0.003     0.057
unconditional  0.030  0.059       0.540         0.000     0.006              0.008 -0.036     0.194
power (the same data, exponentiated)
conditional    0.064  0.000       0.988         0.752     0.015              0.008 -0.005     0.109
unconditional  0.089  0.000       0.565         0.000     0.010              0.008 -0.037     0.492
```

The conditional row is the one that detects the wrong family: `ks_d` goes from 0.016 to 0.064 and the
outliers double. In the unconditional row, with eight patients, the simulated cohorts spread far more
than the observed one, so every observation sits in the middle of its simulations and the dispersion
reads 0.54 for a model that is exactly right. On meta_rdk the same artefact made acceptable models
look grossly misfitting (0.12 against 1.02 conditionally).

On the meta_rdk tables, 1 to 2.3 % of observations fell outside all 250 simulations (0.8 %
expected) and uniformity was rejected in 26 of 43 tables, with the dispersion as modelled. The
model's level was measured on the same data, so this did not invalidate the test there; it is what a
conditional row usually looks like on recordings.

### What is not there

`group_lmm` has no argument for covariates that differ by channel, such as each channel's own block
effects and baseline-level slope in the within-patient model. Write them as fixed effects
(`C(channel_uid):C(block)`, with a channel identifier unique across patients), at a cost that grows
with the number of channels, or remove them from the response and the regressor within each channel
beforehand. The model is then `fit_mixedlm(df, "yr ~ 0 + xr", re_formula="0 + xr", best_of=BEST_OF)`
followed by `satterthwaite(m, "xr")`, since the removal leaves no levels to estimate. On meta_rdk the
two gave the same test (at most 0.08 standard errors apart), and the block mattered (the insular
confidence effect: p = 0.002 without it, 0.024 with it). Capping a singular fit's degrees of freedom
at the number of patients minus one was examined there after the results (4.7 % of false
positives at singular fits instead of 13 %); it is neither adopted nor implemented.

On meta_rdk the Gaussian model of log high gamma fitted as well as the Gamma model used in the
published analysis. Other limits of `group_lmm`: [mixed_models.md](mixed_models.md#what-is-not-there);
references: [mixed_models.md](mixed_models.md#references).

## Speed of the permutations

`n_jobs` runs the permutations on several cores (which functions take it, and the rule on a shared
server: [README](README.md#common-errors)). The draws are made first, in one process and in the same
order, so the result does not depend on `n_jobs`. With 12 patients, 40 channels, 200 samples and
200 permutations, the cluster test took 10.4 s on one core and 3.1 s on four; a decoding null of 200
permutations, 2.7 s and 1.3 s (on a laptop; the gain depends on the machine and the size).
