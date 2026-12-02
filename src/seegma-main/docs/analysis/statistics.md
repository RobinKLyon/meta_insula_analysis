# Statistics within a patient and across patients

The test functions: one model for every channel and time point, cluster tests within a patient,
and group tests with the patient as the unit. Which p-value supports which claim:
[inference.md](inference.md); the path for each kind of study: [decisions.md](decisions.md).

## One model for every channel and time point

```python
from seegma.stats import design_matrix, ols_tvals

X, names = design_matrix("detected * intensity_db", trials_df)    # patsy right-hand side
beta, t, p = ols_tvals(X, Y)       # Y: (n_trials, n_channels, n_times) -> each (n_predictors, n_channels, n_times)
```

The design is solved once for all channels and time points. Coefficients equal statsmodels'
`glm(..., family=Gaussian())` to 4e-15; p-values use the normal distribution, as that GLM does, or
with `use_t=True` the t distribution of `smf.ols`. A rank-deficient design or a missing value
raises an error. `covariate=` adds a regressor
that varies by channel as well as by trial, such as the baseline level ([baselines.md](baselines.md)).

In `y ~ a * m` the coefficient of `a` is its effect at `m` = 0. Centring `m`
(`marginal_effect_centring(df, "m")`) makes it the average marginal effect; centring on a
meaningful level (a threshold) gives the effect there ([figures.md](figures.md)).

## Neighbours

```python
from seegma.stats import channel_adjacency, describe_adjacency

adj = channel_adjacency(ch_names, mode="shaft")
describe_adjacency(adj, ch_names)       # edges, isolated channels, mean degree: always look
```

| `mode` | neighbours when | |
|---|---|---|
| `"shaft"` | same electrode, sharing a contact (`B1-B2`, `B2-B3`) | physical; never links two shafts |
| `"mni"` | midpoints within `max_mm` (10 mm) in MNI | joins trajectories that pass close, continuous tissue or not |
| `"both"` | either | |
| `"none"` | never | the time-only test |

A rejected channel leaves a hole; `max_gap=1` bridges one. A name that does not parse as bipolar
gets no neighbours. The prime is part of the name (`A'1-A'2` is not on shaft `A`).

## Cluster test within a patient

```python
from seegma.stats import permutation_cluster_1samp

res = permutation_cluster_1samp(data, adj, n_perms=1000)     # data: (n_observations, n_channels, n_times)
res["significant"], res["p_fwe"], res["p_fwe_time"]          # one value per channel
```

The null flips the sign of each observation: a trial of one patient (multiplied by ±1 by condition
for a contrast), or one subject's effect. Clusters form over the channel × time graph. The default
statistic is TFCE (no cluster-forming threshold); `t_crit` sets a classical threshold. `p_fwe` is
corrected over channels and time, `p_fwe_time` over time within each channel only. Down-sample the
envelope to about 64 Hz: it loses nothing and runs much faster.

A cluster supports a region of effect, not each of its channels: with the shaft adjacency, a
channel's `p_fwe_time` includes its neighbours' clusters. For a claim about named channels, use
`channel_adjacency(names, mode="none")` and correct `p_fwe_time` across channels with `fdr_bh`
([inference.md](inference.md#within-one-patient)).

`res["p_fwe_map"]` and `res["p_fwe_time_map"]` (n_channels × n_times) apply the same two
corrections to each point's own score (`res["score_map"]`); a channel's p is the smallest of its
points. With TFCE each point has its own p; with `t_crit` all points of a cluster share its p.
Report the span as a period: a point's score borrows from its neighbours, so the first and last
significant points are not a tested onset and offset. `permutation_cluster_glm` and
`permutation_cluster_nulls` return the same maps.

For a difference between trials (hits against misses) or a regressor, permute the regressor instead
of flipping signs:

```python
from seegma.stats import design_matrix, permutation_cluster_glm

X, names = design_matrix("detected + intensity", trials)        # one row per trial
res = permutation_cluster_glm(X, data, "detected", adj, names=names, strata=trials["intensity"])
```

The statistic is the OLS t of `detected`, the other columns acting as covariates, clustered as
above; the null shuffles `detected` across trials. When the regressor is correlated with a
covariate (detection rises with intensity), shuffle within levels or bins of that covariate
(`strata`): an unrestricted shuffle makes the permuted designs less collinear than the real one, and
the test conservative.

## Multiple comparisons

`fdr_bh(pvals)` returns Benjamini-Hochberg adjusted p-values (`p_fdr`), step-up enforced.
`maxstat_p(observed, null)` returns permutation p-values against the maximum of the null (`p_fwe`).
Use them across channels within one family of analyses; over time, use the cluster test, not FDR
on a smoothed envelope.

## Across patients

Test the channels' effects, not a count of significant channels, which discards their size and
sign:

```python
from seegma.stats import channel_table, group_signflip

tab = channel_table(effects, subjects, channels, roi=roi_labels, snr=per_channel_snr)
out = group_signflip(tab, formula="effect ~ 1", n_perms=5000)
```

`channel_table` builds one row per channel with globally unique identifiers (montage labels repeat
across patients). `group_signflip` returns, per region:

| column | |
|---|---|
| `estimate_signflip` | the mean of the subjects' means |
| `p_signflip` | sign-flip p, all of a subject's channels flipped together; uncorrected |
| `p_signflip_min` | its smallest possible value, 2/2ⁿ for *n* subjects (`signflip_floor(n)`) |
| `p_fdr` | `p_signflip` corrected across regions by Benjamini-Hochberg |
| `p_fwe` | corrected across regions: the same signs flipped in every region, the largest \|t\| of any region as the null |
| `significant` | follows `p_fwe`, or `p_fdr` with `correction="fdr"` |

Regions with fewer than five channels (`min_channels`) or three subjects (`min_subjects`) are
reported as not tested. What the floor rules out, and the warning for a region that cannot reach
`alpha`: [inference.md](inference.md#across-patients-the-mean-of-a-region).

![The sign-flip null of the tutorial's shaft A, six subjects](img/signflip_null.png)

Put a per-channel nuisance (signal-to-noise, responsiveness, trial count) in the formula, since
effects of all kinds are larger where the recording is better. `formula="effect ~ 1 + snr"` centres
`snr` within each region (on its mean of subject means), so `estimate_signflip` is the region's
effect at its average signal-to-noise. The residuals of the effect on `snr` are sign-flipped and
the fitted part added back unflipped (Freedman-Lane), so the variance `snr` explains is removed from
the null. Categorical covariates work too (`"effect ~ 1 + C(hemisphere)"`). Precision weights:
[sensitivity.md](sensitivity.md#3-precision-weights-in-the-group-stage).

### Over time

`group_signflip_time` runs the same test at every time point, on one time course per patient (the
mean of their channels in the region):

```python
import numpy as np
from seegma.stats import group_signflip_time

# effect[p]: (n_channels, n_times) of patient p (e.g. the beta of the contrast); roi[p]: its channels
Y = np.stack([effect[p][roi[p]].mean(axis=0) for p in patients])       # (n_patients, n_times)
res = group_signflip_time(Y)
res["p_fwe"], res["p_signflip_min"]      # corrected over time; and the floor of the test
res["p_fwe_map"] <= 0.05                 # the period in which the effect is detected
```

It is `permutation_cluster_1samp` with the patients as the observations; `p_fwe` is corrected over
time. With twelve patients or fewer (at its default 5000 permutations) every sign pattern is
enumerated and the p-value is exact; it cannot go below 2/2ⁿ (0.031 for six). On the tutorial's six
patients, shaft A gives `p_fwe` = 0.031, that floor, and shaft B 0.75.

## Mixed models

`group_signflip(..., wald=True)` also fits `effect ~ 1 + (1 | subject)` in each region and adds its
intercept (`estimate`) and Wald p (`p_wald`). It is off by default: the fit takes most of the time,
and `p_wald` assumes many subjects (2e-8 in the [tutorial](tutorial.md), where six subjects allow
no p below 0.031). `fit_mixedlm` is that model alone, one call to statsmodels' `MixedLM`, with
a `p_wald` that is not the one to read either; its default random effects (an intercept per subject) suit one row per channel, and on one row per
trial they test against the trials, not the patients. Both are fitted with Powell's method
(Nelder-Mead if it fails): L-BFGS stops at an intercept of exactly 0 in about half of such fits
with statsmodels 0.15, while reporting convergence.

For a regressor that varies over trials, the default is each channel's slope from `ols_tvals`,
tested with `group_signflip`. The alternative, `group_lmm`, fits all the trials of all the patients
with a random slope per patient and Satterthwaite's degrees of freedom; `calibrate_group_lmm`
measures its false-positive rate on null data made from your table. When it may be reported, and
how to check the fit: [mixed_models.md](mixed_models.md).

```python
from seegma.stats import calibrate_group_lmm, group_lmm

# df: one row per trial and channel of the region; hga in dB (log power), rt per trial
out = group_lmm(df, "hga ~ rt", groups="subject", nested="channel")
out["estimate"], out["df"], out["p_satterthwaite"], out["slope_sd"], out["checks"]
cal = calibrate_group_lmm(df, "hga ~ rt", trial="trial", n_null=100)    # before trusting the p
```

## Does one effect predict another?

`correspondence(tab, x="effect_a", y="effect_b", covariates=("snr",), strata="snr_decile")`
regresses one effect on the other across channels with a random intercept per subject, and permutes
`x` within each subject (and stratum), keeping topography and signal quality intact. Error in `x`
pulls the coefficient towards zero: a positive result is conservative, a null ambiguous.
`viz.effect_scatter` draws it.

## When the null is not centred on a known value

A cross-validated AUC, a representational-similarity beta, or any score biased under the null
cannot be tested by flipping signs around 0 or 0.5. Give each subject a permutation null of their
own (`decoding.time_resolved_auc_null`, `decoding.generalisation_matrix_null`, or your own loop) and
test the group with `permutation_cluster_nulls(observed, null)`: each draw of its null averages one
permutation per subject, so the null keeps its own centre and spread. Cluster a generalisation
matrix over both axes with `ch_adjacency=chain_adjacency(n_train)`
([decoding.md](decoding.md#testing-a-decoding-time-course-across-patients)).

## How many patients show it?

`prevalence_inference(observed, null, gamma0=0.5)` takes one statistic per patient with its
permutation null (the AUC and `null` of `decode`, or a cluster test's `observed` and `null` reduced
over a region), and tests whether the effect exists in anybody (`gamma0=0`) or in more than a given
share of the population (`gamma0=0.5`: most), with a lower confidence bound on that share
([inference.md](inference.md#existence-and-prevalence-a-different-claim)).

## More sensitivity

Options that make these tests more sensitive without making them less valid (`covariate=`,
`sigma=`, `weights=`, `responsive_channels`): [sensitivity.md](sensitivity.md).
