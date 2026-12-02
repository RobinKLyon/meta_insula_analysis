# More sensitivity with few trials and few patients

A typical sEEG study has a small effect, a few dozen trials per condition and five to twenty
patients. The five options below make the same claims as the default tests, with more sensitivity.

The test suite checks that each option computes what it says and keeps its false-positive rate at
the nominal level. The gains come from simulations ([sensitivity.py](sensitivity.py), several
minutes, no data needed;
[details](technical_details.md#options-for-few-trials-and-few-patients-simulations)) and, for the
baseline, from conscious_nap. They show that an option can help, not that it helps on your data:
inject a known effect into your own recordings ([injection.md](injection.md)), compare the variants
there, and choose before looking at the real effect.

| option | what it changes | gain in the simulations | must not be used when |
|---|---|---|---|
| baseline as a covariate (`mode="log"`) | the model estimates how much baseline to remove, instead of subtracting it all | power 0.29 → 0.65 with a short baseline; ×1.7 trials on conscious_nap | conditions come in blocks over a drifting signal; the test is post against pre; without `C(block)` in the design and `strata=block` (a contrast the participant produces follows the level of the block) |
| test existence from each patient's own null | the floor 2/2ⁿ of the sign flip disappears | 0 → 1.00 with 5 patients | the claim is about the population mean |
| precision weights (`group_signflip(..., weights=)`) | well-estimated channels count more in their patient's mean | power 0.34 → 0.96 (same effect everywhere), 0.31 → 0.61 (effects vary) | the weights come from the effects themselves |
| regularised t (`sigma=`) | a point with a variance small by chance cannot give a huge t | power 0.07 → 0.28 (σ = 0.01) and 0.49 (σ = 0.1) with 6 patients | σ is chosen after seeing the result |
| localiser (`responsive_channels`) | the contrast is tested only on the channels that respond | power 0.33 → 0.71 (5 of 40 channels respond) | the selection uses the labels, or the test is the localiser's own |

## 1. The baseline as a covariate

Subtracting each trial's baseline adds the noise of a short window to every trial. `mode="log"`
instead gives the model each trial's baseline level as a covariate, so the data decide how much to
remove. Code, conditions of use and the conscious_nap numbers: [baselines.md](baselines.md).
Sections 6 and 7 of the script simulate the lab's block design: conclusions in
[decisions.md](decisions.md#a-task-with-trials), tables in
[technical details](technical_details.md#the-labs-block-design-simulations).

## 2. Existence from each patient's own null

A sign flip of the patients' means cannot go below 2/2ⁿ: 2/32 = 0.0625 with five patients,
whatever the effect. `permutation_cluster_nulls` (a group cluster test) and
`prevalence_inference(..., gamma0=0)` build their null from permutations of every patient's trials
and have no such floor. They reject "no patient has the effect", not "the population mean is zero":
they show that the effect exists, not that it is typical or how large it is on average
([inference.md](inference.md#existence-and-prevalence-a-different-claim)).

## 3. Precision weights in the group stage

By default `group_signflip` gives every channel the same weight in its patient's mean, whether its
effect was estimated from 20 trials or 200. `weights=` (a column of the table, typically
`1 / se ** 2`) makes well-estimated channels count more. Patients keep equal weight and the null
still flips whole patients, so the test stays valid as long as the weights do not depend on the
sign of the effects (a standard error or a trial count does not).

```python
tab = channel_table(effects, subjects, channels, roi=rois, w=1 / se ** 2)
out = group_signflip(tab, weights="w")
```

The gain grows with the spread of precision between channels (a factor of 25 in variance in the
simulation). When the true effect differs between channels, pure precision weights let a few
precise channels dominate their patient's mean; a tempered weight (`1 / (se**2 + c)`, `c` a fixed
constant such as the median `se**2`) is a compromise, though `1/se**2` stayed the most powerful even
then. The mixed model's `estimate` and `p_wald` (`wald=True`) are not weighted.

## 4. A regularised t in the cluster tests

With six patients, each t's standard deviation comes from six numbers, and some points get a small
one by chance. Their t is large without any effect, the permutation null widens, and a real effect
stands out less. `sigma` adds `sigma` times the largest variance of the map to every variance (MNE's
"hat" adjustment), which caps those t values. The permutations use the same statistic, so the test
stays exact whatever `sigma` is.

```python
res = permutation_cluster_1samp(data, adj, sigma=0.01)
```

MNE suggests 1e-3, which changed little in the simulation. A larger `sigma` brings the statistic
closer to the plain mean: it helps when the noise level differs between points mostly by chance,
and costs when it differs for real (a noisy contact against a quiet one). With trials as the
observations (a few dozen within one patient) the variances are well estimated and the gain should
be small; this was not simulated.
Choose `sigma` before looking at the result, for example by injecting an effect into your own data
with each value.

## 5. A localiser that shrinks the family

Testing hits against misses on every channel spends the correction on channels that do not
respond. A localiser selects the responsive channels first, so the tested family is smaller.
`responsive_channels(Y)` selects on the response pooled over all trials, labels ignored;
`permutation_cluster_glm` then shuffles the regressor with the data in place, so every permutation
sees the same selection and the p-values on the selected channels are exact.

```python
mask, _ = responsive_channels(db_epochs, adj, n_perms=1000)        # 0 must mean "no response": db
names = [c for c, k in zip(ch_names, mask) if k]
res = permutation_cluster_glm(X, Y[:, mask], "detected", channel_adjacency(names, max_gap=1), names=design_names)
```

The gain is largest when few channels respond. What makes a selection circular is listed in
[decisions.md](decisions.md#choosing-the-channels). `select="fdr"` (the default) needs p-values
below `alpha / n_channels`, hence many permutations (1000 for 40 channels; with too few the function
warns and selects nothing). A channel that responds only in the smaller of two unequal conditions is
less likely to be selected: it is missed, although the test stays exact.

## What else would help

Nothing here replaces patients: their number sets the floor of a population-mean test and the
confidence in a prevalence. Shrinking the family (an a-priori window, a single primary region) costs
nothing and does more than any option above, if it is fixed before looking
([inference.md](inference.md)).
