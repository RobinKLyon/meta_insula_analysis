# One number per channel, or one model of all the trials

Two routes lead from the trials of several patients to a claim about a region in the population.
The default summarises each channel by one number and tests those numbers by flipping the sign of
whole patients (`group_signflip`, over time `group_signflip_time`). The other fits one mixed model
to all the trials (`group_lmm`). The numbers come from [mixed_models.py](mixed_models.py), on
simulated cohorts (about twenty minutes, no data needed), and, where stated, from the meta_rdk
reanalysis.

## The tools, by name

| tool | what it is | the table it takes | what plays the role of chance | what its p-value supports |
|---|---|---|---|---|
| `group_signflip` | the sign-flip test of one number, region by region, with an estimate and the corrections across regions | one row per channel: its effect in a window chosen in advance, and its `roi` | the sign of each patient, all their channels together | the mean effect of a region is not zero in the population (`p_signflip`, then `p_fdr` or `p_fwe`) |
| `group_signflip_time` | the same test at every time point, corrected over time | one time course per patient (the mean of their channels of the region) | the sign of each patient | the population has an effect at some time in the region (`p_fwe`), and a period in which it is detected |
| `group_lmm` | a mixed model of all the trials, with a slope per patient and a Satterthwaite t test | one row per trial and channel | the spread of the patients' slopes, as the model estimates it | the average slope of a trial-level regressor is not zero in the population (`p_satterthwaite`) |
| `signflip_p` | the sign-flip test itself, for one region | one row per channel | the sign of each patient | what `group_signflip` reports per region as `p_signflip` |
| `permutation_cluster_1samp` | a sign-flip test of a whole channels × time map, corrected over the map | observations × channels × time | the sign of each observation | with the trials of one patient as observations: this patient has an effect somewhere in the map. With one map per patient it is `group_signflip_time` |
| `fit_mixedlm` | one fitted mixed model (statsmodels' `MixedLM`) and nothing else | any | nothing is shuffled: a Wald z from the model's own variances | by itself, nothing: it is the estimator `group_signflip` takes its `estimate` from, and its p (`p_wald`) is not to be read |

`group_signflip` and `group_signflip_time` are one test at two scales, built on `signflip_p` and
`permutation_cluster_1samp`. `fit_mixedlm` is a fit, not a test. Only `group_lmm` goes back to the
trials at the group level.

## Which one, when

The claim decides first, then the number of patients, then what the fit says.

```mermaid
flowchart TD
    Q{"The claim is about"}
    Q -- "one patient" --> W["permutation_cluster_1samp (a response)<br/>permutation_cluster_glm (a contrast, a regressor)<br/>on that patient's trials"]
    Q -- "the population" --> N{"Patients on the region"}
    N -- "fewer than 6" --> E["no test of the mean can reach 0.05:<br/>prevalence_inference, permutation_cluster_nulls,<br/>or a case series"]
    N -- "6 or more" --> K{"What is tested"}
    K -- "when the effect occurs" --> T["group_signflip_time<br/>(one time course per patient)"]
    K -- "a response or a contrast<br/>in a window (one number per channel)" --> F["group_signflip"]
    K -- "a regressor or contrast<br/>that varies over trials" --> S["group_signflip on each channel's slope<br/>(always computed, always reported)"]
    S --> C{"7 patients or more, and<br/>calibrate_group_lmm passes<br/>on this region's table?"}
    C -- no --> F2["group_signflip is the result"]
    C -- yes --> G["group_lmm"]
    G --> Z{"slope_sd > 0,<br/>reml_short below 0.01,<br/>residuals acceptable?"}
    Z -- yes --> R["report group_lmm<br/>beside group_signflip"]
    Z -- "no (singular fit)" --> F2
```

`group_signflip` is the default group test: it needs one number per channel and assumes almost
nothing. `group_lmm` applies only to a variable measured on every trial, as a second test of the
same claim, admitted region by region. `fit_mixedlm` and an intercepts-only model are never the
answer.

The mixed model is not more sensitive in general. It weights each patient by how well their slope
is known and takes trial-level covariates, but what matters is that it has no floor: with six or
seven patients the sign flip rejects only when nearly all patients agree in sign, and a correction
across regions multiplies a floor already close to 0.05.

When the variance of the patients' slopes is estimated at zero (`slope_sd == 0`), the fitted model is
the intercepts-only one, and the region's result is that of `group_signflip`. Write this fallback in
the plan before the results: choosing between two tests after seeing both is a third test. It keeps
the level and the power of the mixed model in the simulations ([below](#what-the-simulations-show)),
but `calibrate_group_lmm` does not measure it: a study that relies on it should simulate it on its
own design.

## Two stages, or one

For a regressor measured on every trial, such as decision time, the two-stage route estimates each
channel's slope within its patient (`ols_tvals` or `permutation_cluster_glm`, with trial-level
covariates such as block and baseline level) and tests the mean of the slopes with
`group_signflip`. The one-stage route, `group_lmm`, fits

```
y ~ x + (1 | patient) + (0 + x | patient) + (1 | patient:channel)
```

The random slope per patient makes this the same question as the two-stage one: the average slope
is tested against the spread of the patients' slopes, with about n − 1 degrees of freedom for n
patients. When every patient has the same trials the two routes meet exactly: the mixed model's
test is the one-sample t test of the patients' slopes (in the test suite, 7 patients: t = 8.4986
against 8.4982, 6.00 degrees of freedom), and the sign flip is its permutation counterpart. They
differ in what they assume and in how they treat unequal patients:

| | two stages: slopes, then `group_signflip` | one stage: `group_lmm` |
|---|---|---|
| the error of the average | the patients, by construction | the patients, only because the model holds a slope per patient |
| assumes | that under no effect a patient's effect is as likely positive as negative | Gaussian residuals with one variance, Gaussian patient and channel effects, and enough patients to estimate the variance of their slopes |
| weights | every patient equally, and every channel equally within a patient (`weights=` changes the second) | a patient with more trials or more channels counts more; noisy slopes are pulled towards the average |
| smallest p | 2/2ⁿ: 0.031 with six patients, and nothing below 0.05 with five | none |
| with few patients | cannot reject, and says so (`p_signflip_min`) | can reject, rightly or wrongly: measured from 7 patients on meta_rdk |
| covariates | trial-level ones in the first stage, channel-level ones in `group_signflip`'s formula | trial-level ones in the formula |
| returns | the mean, a p, its floor, and the corrections across regions | the slope, its standard error, degrees of freedom, a p, and the standard deviation of the patients' slopes |
| fails silently when | (it does not: the floor is reported) | the variance of the slopes is estimated at zero; an optimiser stops short; the residuals are not Gaussian |

## The slope per patient is the whole point

Without `(0 + x | patient)`, the model tests the average slope against the trial-to-trial noise, on
thousands of degrees of freedom: it asks whether there is a relation in these trials, pooled, not
in patients like these. In the figure, a simulated cohort in which every patient has a relation of
their own, and there is none on average, is tested both ways.

![Each patient's slope, and the average slope with its confidence interval under the two models](img/mixed_models_slopes.png)

With the trials as the error, the interval excludes zero (p = 0.006, on 2235 degrees of freedom).
With the patients as the error, it is nearly twice as wide and includes zero (p = 0.12, on 7): one
patient with a slope of 0.25 and seven near zero are not evidence about the population.

On meta_rdk the published models had intercepts only, and the patient slope moved their p-values by
up to nine orders of magnitude (insula, twelve patients: 7e-10 without, 0.26 with). The
false-positive rates at 0.05, measured on 52 region tables with 100 null data sets per null (the two
nulls are described [below](#calibrate-on-your-own-table)):

| random effects | regressor shuffled within patients | each patient's relation given a random sign |
|---|---|---|
| intercepts only | 0.11 | 0.44 |
| patient slope, uncorrelated, always kept (`group_lmm`'s default) | 0.07 | 0.12 |
| patient slope with its correlation, always kept (lme4) | 0.03 | 0.08 |
| slope kept only if a likelihood-ratio test supports it (`random="parsimonious"`) | 0.10 | 0.23 |

Intercepts only fail under both nulls: the channels of a patient share their trial-to-trial
fluctuations, and the model counts every channel of a trial as a new observation. The fourth row is
the standard advice for large samples (Matuschek et al., 2017): start from the fullest structure
and drop what the data do not support. With five to nine patients the data rarely support a slope
variance, and the rule ends on intercepts only. seegma therefore keeps the patient slope of the
tested term whatever the fit says.

Even so, when the patients' slopes are alike or too few, the slope variance is estimated at exactly
zero and the fit is the intercepts-only one (in the test suite, five patients whose slopes lie
between 0.20 and 0.39 give 376 degrees of freedom and p = 2e-9, here as in lmerTest). `group_lmm`
then reports `slope_sd` = 0 and warns: read `group_signflip` instead. On meta_rdk a third of the
null fits had a slope variance of zero, and those rejected 13.0 % of the time, against 0.7 % for the
others. Never report a p-value from such a fit alone. Rates by number of patients and a second
calibration: [technical details](technical_details.md#the-false-positive-rate-on-meta_rdk).

## Using it

```python
from seegma.stats import group_lmm

# df: one row per trial and channel of one region
#     subject, channel, trial, hga (dB or log power), rt, block, ...
out = group_lmm(df, "hga ~ rt + C(block)", term="rt", groups="subject", nested="channel")
out["structure"]            # '(1 | subject) + (0 + rt | subject) + (1 | subject:channel)'
out["estimate"], out["se"], out["df"], out["p_satterthwaite"]
out["slope_sd"]             # how much the patients' slopes differ; 0 is the warning sign
out["checks"]               # converged, singular, warnings of the optimiser
```

The tested term is a numeric column: code a contrast as 0/1 or −0.5/0.5. The response is modelled
as Gaussian, so give log power (dB epochs, or epochs of `mode="log"`). Channel labels may repeat
across patients. `p_satterthwaite` is one uncorrected test: across regions, correct it with `fdr_bh`
or Holm.

On a simulated cohort of 8 patients and 20 channels (a true average slope of 0.10 dB per standard
deviation of the regressor, patients differing by 0.10 around it), the routes give:

```
the patients' slopes (mean of their channels): [0.07, 0.28, 0.19, -0.06, 0.1, 0.05, 0.02, 0.12]
fit_mixedlm on the channels' slopes, effect ~ 1 + (1 | subject): estimate 0.096, Wald z p = 0.0063
group_signflip on the channels' slopes: estimate 0.097, p_signflip = 0.0312 (floor 0.0078), p_wald = 0.0063
group_lmm(random='slope'): (1 | subject) + (0 + x | subject) + (1 | subject:channel)
    estimate 0.087, se 0.027, df 2.6, p_satterthwaite = 0.057, sd of the patients' slopes 0.026
group_lmm(random='intercept'): (1 | subject) + (1 | subject:channel)
    estimate 0.086, se 0.025, df 1885.3, p_satterthwaite = 0.0006
```

The estimates agree; the p-values span two orders of magnitude. The two that are small for the
wrong reason are the Wald z on eight patients and the model without a patient slope. Here the slope
variance is small and poorly estimated (2.6 degrees of freedom for eight patients), so `group_lmm`
is the more cautious of the two valid tests; in other cohorts it is the reverse.

`random=` chooses the random effects:

| `random=` | random effects | use |
|---|---|---|
| `"slope"` (default) | the model above | the group test |
| `"slope_correlated"` | adds the correlation between a patient's level and slope | held its level from five patients on meta_rdk, fitted with lme4; with few patients the correlation is usually estimated at ±1, and seegma's degrees of freedom then differ from lmerTest's (neither is reliable there): calibrate it before use |
| `"parsimonious"` | the backward selection of the meta_rdk table's fourth row; its steps in `out["steps"]` | see that row |
| `"intercept"` | no patient slope | to reproduce published analyses and to be measured; warns every time |

## What the simulations show

The cohorts carry trial-to-trial noise shared by a patient's channels, which no model is told about;
200 cohorts per cell ([tables](technical_details.md#simulated-cohorts)). The data are Gaussian, as
the model assumes: on recordings, the calibration has to confirm what follows.

- Intercepts only reject about one null cohort in nine when nobody has a relation, and one in three
  when patients have relations of their own.
- The Wald z on the channels' slopes, which is what `p_wald` is, rejects about twice too often with
  six or eight patients.
- `group_lmm` and the sign flip both stay near 0.05 and detect a true relation equally often from
  eight patients. With six, the sign flip can reject only when all six patients agree in sign (its
  floor is 0.031), and the mixed model detects more (0.36 against 0.27).
- As on meta_rdk, the false positives of `group_lmm` sit in the fits whose slope variance is zero:
  10 to 16 % of them reject when nobody has a relation, against 0 to 2 % of the others.
- The rule of [Which one, when](#which-one-when), the mixed model and the sign flip where its slope
  variance is zero, keeps its level (0.03 to 0.07 over the six null situations, as each test alone)
  and the power of the mixed model (0.33, 0.49 and 0.66 with 6, 8 and 12 patients).

## Calibrate on your own table

Whether a mixed model keeps its level depends on the patients, their trials and what the model
leaves out. Measure it on your table:

```python
from seegma.stats import calibrate_group_lmm

cal = calibrate_group_lmm(df, "hga ~ rt + C(block)", term="rt", trial="trial",
                            random=["slope", "intercept"], n_null=100)
cal["rates"]
```

The procedure (structure selection, if any, then the test) is rerun on null data sets in which only
the tested regressor is replaced. The *sharp* null shuffles the regressor across each patient's
trials, the same shuffle for all the channels of a trial: nobody has a relation. The *population*
null reflects each patient's regressor about its mean with probability one half, which keeps the
size of every patient's relation and gives it a random sign: none on average. A model that ignores
how much patients differ passes the first more easily than the second. On the simulated cohort
above, the slope model is calibrated under both nulls (5 and 3 rejections in 100) and the
intercepts-only model is not (13 and 23; [table](technical_details.md#the-calibration-table)).

`calibrated` is True when the rejections are not significantly above `alpha` (exact binomial test,
`p_inflated` ≥ 0.05): at most 9 of 100, or 62 of 1000. Use a mixed model as a region's group test
only if it is calibrated under both nulls, state that rule in the plan before looking, and rerun the
calibration when the design changes (other windows, channels or patients). A hundred data sets tell
5 % from 12 %, not from 8 %; a thousand cost ten times the few minutes that a hundred take. Where the
model does not pass, `group_signflip` on the channels' slopes stays the group test, and with fewer
than six patients a case series ([decisions](decisions.md)). Where both apply, report both.

## Is the fit sound?

A fit can be wrong without saying so.

```python
from seegma.stats import fit_checks, mixed_residual_checks, refit_optimisers

out["checks"], out["reml_short"]         # filled by group_lmm
refit_optimisers(df, "hga ~ rt", vc_formula={"slope": "0 + rt", "channel": "0 + C(channel)"})
mixed_residual_checks(out["result"], {"rt": df["rt"]})
```

*Did the optimiser reach the optimum?* On meta_rdk, statsmodels' default optimiser stopped short of
lme4's optimum on about a third of the tables while reporting convergence, with other estimates and
degrees of freedom. `group_lmm` therefore fits with four optimisers and keeps the highest
log-likelihood; `reml_short`, what is left to gain, should be far below 0.01. `refit_optimisers`
shows the optimisers side by side, like lme4's `allFit`: when those with the highest log-likelihood
agree on the estimates, a warning from one of them, such as "The MLE may be on the boundary" when a
variance really is zero, is a false alarm.

*Is the structure identified?* `checks["singular"]` is lme4's `isSingular`: a variance at zero or a
correlation at ±1. About half of the mixed-model fits on meta_rdk's data were singular, among them
most random-slope fits of regions with two to five patients. For the default structure, a singular
fit usually means a slope variance of zero.

*Do the residuals look like the model's?* `mixed_residual_checks` places each observation among
responses simulated from the fitted model (the approach of the R package DHARMa); under a correct
model these scaled residuals are uniform. Read the sizes it reports (`ks_d`, the departure from
uniformity; `dispersion`, 1 when right; the share of outliers; trends against the fitted values and
the predictors you pass), not the p-values, which reject trivial departures with thousands of rows.

Read the *conditional* row, which keeps the patients' and channels' predicted effects and redraws
only the noise, for the family and the variance: it is the row that sees a wrong family (turning log
power into power doubles the outliers). The *unconditional* row, DHARMa's default, also redraws the
patients and channels; with few patients its dispersion reads about 0.5 for an exactly right model,
which is not a misfit. Real window means of log high gamma have heavier tails than a Gaussian; on
meta_rdk this did not invalidate the test, and it is one more reason to calibrate. Outputs:
[technical details](technical_details.md#residual-checks).

`residual_checks(observed, simulated, fitted)` works on any matrix of simulated responses, so a
model fitted elsewhere, in lme4 or as a Bayesian posterior predictive, can be checked the same way.

## What is not there

- Gaussian models only: statsmodels has no frequentist implementation of a Gamma or other
  generalised mixed model, and the Satterthwaite test does not apply to one. Give log power.
- No term for the trial: fluctuations shared by a patient's channels on a trial go unmodelled (the
  simulations include them for that reason).
- No argument for covariates that differ by channel, such as each channel's own block effects and
  baseline-level slope in the within-patient model: write them as fixed effects or remove them
  within each channel beforehand ([technical details](technical_details.md#what-is-not-there)).
- The correlated slope is offered but not validated at singular fits.
- One region per call: nothing is corrected across regions, and there is no family-wise correction
  comparable to `group_signflip`'s `p_fwe`.

The meta_rdk rates come from one data set and one family of designs, which is why the calibration is
a function and not a table.

## References

Barr, Levy, Scheepers and Tily (2013), Journal of Memory and Language 68: 255-278 (keep the random
effects the design justifies). Matuschek, Kliegl, Vasishth, Baayen and Bates (2017), Journal of
Memory and Language 94: 305-315 (the backward selection, section 2.4). Oberpriller et al. (2022),
Ecology and Evolution (Type I error of mixed models with few groups and singular fits).
Satterthwaite (1946) for the degrees of freedom, as implemented in R's lmerTest. The R package
DHARMa (Hartig) for simulation-based residuals. The first three references and their details are
as cited in meta_rdk's decisions log; they were not rechecked for this page.
