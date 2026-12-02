# Which test, which p-value, which correction

This page says which test answers which question, which correction goes with it, and what each
p-value in seegma means. The numbers come from [inference.py](inference.py), run on the
synthetic cohort of the [tutorial](tutorial.md). How to call each function:
[statistics.md](statistics.md); the default path of each kind of study: [decisions.md](decisions.md).

## Three questions, in this order

*What is the claim, and about whom?* One channel in one patient, a region in the population your
patients sample, or most people: each needs its own test.

*What does the null shuffle?* Within a patient, the trials. Across patients, whole patients: the
channels of one patient share a brain, a reference and a montage, so the null flips the sign of all
of them together.

*What did you test many times?* The channels, time points, regions, bands and contrasts you look at
together form the *family*, and a correction accounts for its size. Fix it before you see the
results, and write it down.

## What the names mean

A bare `p`, or a name giving only the method (`p_perm`, `p_signflip`, `p_wald`, `p_surrogate`), is
uncorrected: one test. A suffix names the correction.

| name | where it comes from | corrected for | how to read it |
|---|---|---|---|
| `p` | `ols_tvals`, `fit_formula` | nothing | one channel and time point, from a normal (or t) distribution |
| `p_perm` | `decode`, `correspondence` | nothing | one permutation test: a decoder on one window, one effect map |
| `p_surrogate` | `connectivity_permutation` | nothing | one pair, one band, against shuffled epochs |
| `p_wald` | `group_signflip(wald=True)`, `fit_mixedlm` | nothing | the mixed model's own p; unreliable with few patients, do not use it |
| `p_signflip` | `group_signflip` | nothing | one region, by flipping the sign of whole patients |
| `p_satterthwaite` | `group_lmm` | nothing | one region, from a mixed model of all trials with a slope per patient; trust it only where calibrated |
| `p_fwe_time` | cluster tests | time points of that channel | one channel, as if the other channels had not been tested |
| `p_fwe` | cluster tests, `group_signflip`, `permutation_cluster_nulls`, `maxstat_p` | the whole family | chance of any false positive in the family |
| `p_fdr` | `fdr_bh`, `group_signflip` | the whole family, as a rate | Benjamini-Hochberg adjusted p, see below |

Every `significant` column follows one named p (`p_fwe` in the cluster tests, `p_fdr` or `p_fwe` in
`group_signflip`) and rejects at `p <= alpha`.

## Family-wise error and false discovery rate

Of 100 channels without an effect tested at 0.05, about five pass uncorrected. `p_fwe` (family-wise
error rate) keeps the chance of *any* false positive at or below 0.05; `p_fdr` (false discovery
rate) keeps the expected share of false positives among the channels called significant at or below
0.05. With no true effect the two coincide; with many, FDR finds more. Use FWE when each positive
must stand on its own (a region named in an abstract, a patient said to have the effect), FDR for a
map to explore in which you expect many true effects. Choose before you see the results.

## What do I want to say?

| I want to say | with | read | corrected over |
|---|---|---|---|
| this patient responds, somewhere in these channels and times | `permutation_cluster_1samp` or `_glm` | `p_fwe` | channels and time, by construction |
| this channel responds in this patient | the same, with `channel_adjacency(..., mode="none")` | `p_fwe_time`, then `fdr_bh` across channels for `p_fdr` | time within the channel, then channels |
| hit trials differ from missed trials | `permutation_cluster_glm` | `p_fwe` | channels and time |
| this region responds in the population (mean effect) | `group_signflip` | `p_signflip`, then `p_fwe` or `p_fdr` | regions |
| where the effect is in the population, without regions | `searchlight_signflip` (drawn by `viz.slice_figure`) | `p_fwe` of each centre | every channel as a centre, by construction |
| this region responds at some time, in the population | `group_signflip_time` on one time course per patient | `p_fwe`, and `p_fwe_map` for the period | time; then `fdr_bh` across regions |
| a trial-level regressor predicts the signal in the population, seven patients or more | `group_signflip` on the channels' slopes; beside it `group_lmm`, once `calibrate_group_lmm` passes | `p_signflip`; `p_satterthwaite` where `slope_sd` > 0 | regions (`fdr_bh` or Holm on `p_satterthwaite`) |
| the effect exists in at least one person | per-patient statistic and null, then `prevalence_inference(..., gamma0=0)` | `p_exist` (`p_exist_fwe` over several tests) | the tests you pass together |
| the effect is present in most people | `prevalence_inference(..., gamma0=0.5)` | `p_prev` (`p_prev_fwe`) and `prevalence_lower` | the tests you pass together |
| the channels together carry the information (one window) | `decode` | `p_perm`, then across regions or windows as above | regions or windows you tried |
| the information is there at some time in the epoch | `time_resolved_auc(_null)`, `permutation_cluster_nulls` | `p_fwe` | time (and training time) |
| two pairs of regions or bands are coupled | `connectivity_permutation` | `p_surrogate`, then `maxstat_p` or `fdr_bh` within one metric | pairs and bands of that metric |
| one effect map predicts another | `correspondence` | `p_perm` | nothing: one test |

## Within one patient

The cluster test is the default. Its null flips the sign of the trials (`permutation_cluster_1samp`)
or shuffles the regressor (`permutation_cluster_glm`), with no assumption on the shape of the noise,
and `p_fwe` compares the largest cluster of the channels × time map with that of every permuted map.
Neighbouring contacts and time points pool their evidence, so a weak, spread effect can be found
([statistics.md](statistics.md)). On the tutorial's first patient the test finds the three planted
channels (`A3-A4`, `A4-A5`, `A5-A6`) and nothing on the silent shaft; on shaft A alone,
`p_fwe = 0.005`, the smallest that 200 permutations allow (1/201).

`p_fwe` supports "an effect somewhere in this cluster", not one claim per channel: with the default
TFCE statistic, a weak channel next to a strong cluster can inherit its significance. Write "a
region of effect" in the paper. For claims per channel, run the test with
`channel_adjacency(names, mode="none")`: `p_fwe_time` is then a valid p-value per channel, corrected
over its time points, and `fdr_bh(res["p_fwe_time"])` gives `p_fdr` across channels (`p_fwe` is the
strict version), at the cost of the sensitivity the pooling bought.

With the shaft adjacency, a channel's `p_fwe_time` is the largest cluster mass touching it, its
neighbours' included: "an effect here or next to here". With an effect planted on one channel of a
shaft of eight (section 6 of [inference.py](inference.py), 200 simulations), the share of
simulations in which a channel passes `p_fwe_time` ≤ 0.05 (after Benjamini-Hochberg across the
eight in parentheses) is:

```
  adjacency   the channel   a neighbour (either)   a far channel (any of 3)
  shaft       1.000 (1.000)   0.315 (0.120)          0.115 (0.030)
  none        1.000 (1.000)   0.100 (0.040)          0.120 (0.025)
```

Without adjacency, a neighbour passes about as often as two tests at 0.05 would (0.0975); with the
shaft adjacency, three times as often, and Benjamini-Hochberg does not undo it.

A sign flip is the null of a one-sample contrast, such as post against pre. For a difference between
trials (hits against misses) or a regressor, use `permutation_cluster_glm`, which shuffles the
regressor, within levels of a covariate it is correlated with (`strata`).

## Across patients: the mean of a region

`group_signflip` takes each channel's effect, averaged over a window chosen in advance, and tests
each region's mean of the patients' means by flipping the sign of all of a patient's channels
together: `p_signflip`. Do not read the mixed model's `p_wald` (`wald=True`), which assumes many
patients ([statistics.md](statistics.md#across-patients)).

With *n* patients there are 2ⁿ sign patterns, so a two-sided p cannot go below 2/2ⁿ, however large
the effect:

| patients | smallest `p_signflip` | best `p_fdr` with 2 / 5 / 10 regions |
|---|---|---|
| 4 | 0.125 | 0.25 / 0.625 / 1 |
| 6 | 0.031 | 0.0625 / 0.156 / 0.3125 |
| 8 | 0.0078 | 0.0156 / 0.0391 / 0.0781 |
| 10 | 0.0020 | 0.0039 / 0.0098 / 0.0195 |

The last column is the floor times the number of regions: the `p_fdr` of a region at the floor when
the other regions are far from significant. `group_signflip` returns the floor as `p_signflip_min`
(`signflip_floor(n)`), enumerates every sign pattern when 2ⁿ is at most `n_perms` (`p_signflip` is
then exact), and warns for a region whose floor is above `alpha`: its `p_signflip` says that the
test cannot reject with that many patients, not that there is no effect. `p_fwe` flips the same
signs in every region and takes the largest |t| of any region as its statistic, so its floor stays
2/2ⁿ whatever the number of regions. On the tutorial cohort:

```
roi  p_signflip  p_fdr   p_fwe  significant_fdr  significant_fwe
  A     0.03125 0.0625 0.03125            False             True
  B     0.93750 0.9375 1.00000            False            False
```

Declare the correction in `group_signflip(..., correction="fdr" or "fwe")` and in your methods.
Count the patients before choosing how many regions to test: with five, nothing can reach 0.05
under any correction (the floor is 0.0625); with eight and ten regions, a region alone at the floor
cannot reach it under `p_fdr` (0.078).

When the floor rules out the mean, consider the weaker claim that the effect exists:
`permutation_cluster_nulls` and `prevalence_inference(..., gamma0=0)` test it from each patient's own
trials, with a floor set by the number of permutations, not by 2/2ⁿ. With five patients they can
reach 0.05 where the sign flip cannot ([sensitivity.md](sensitivity.md)). State that claim, not the
mean.

Put per-channel covariates such as signal-to-noise or trial count in the formula, so that "good
channels respond more" is not read as "this region responds" ([statistics.md](statistics.md)).

## Across patients: one model of all the trials

For a regressor measured on every trial, `group_lmm` fits one mixed model of all the patients'
trials, with a slope per patient, `(0 + x | subject)`; without that term it tests the pooled trials,
not the population. Its `p_satterthwaite` has no 2/2ⁿ floor. Admit it region by region once
`calibrate_group_lmm` passes on your own table, and never when `slope_sd == 0`; in every other case
`p_signflip` is the result ([mixed_models.md](mixed_models.md)).

## Existence and prevalence: a different claim

The mean of a region can be driven by two patients with a huge response, or fail when everyone has
a small one. For a statistic that cannot go below chance (an AUC, a cluster mass), a test of the
group mean is in effect a test that *nobody* has the effect: a significant result says the effect
exists in somebody, not that it is typical. `prevalence_inference` tests claims about individuals:
that the effect *exists* in at least one member of the population, or is *present in most*. It
implements the permutation-based method of Allefeld, Görgen and Haynes (NeuroImage 141: 378-392,
2016, doi:10.1016/j.neuroimage.2016.07.040).

Each patient brings a statistic computed on their own trials (a decoder's AUC, a region's largest
cluster mass) and its permutation null. The second level repeatedly draws one permutation per
patient and keeps the *smallest* statistic across patients. This gives a p-value for "at most a
share `gamma0` of the population has the effect" and, by inversion, a one-sided lower confidence
bound on the prevalence.

```python
from seegma.stats import permutation_cluster_1samp, prevalence_inference

obs, null = [], []
for contrast in contrasts_of_each_patient:            # (n_trials, n_channels_of_the_region, n_times)
    res = permutation_cluster_1samp(contrast, adjacency, n_perms=200)
    obs.append(res["observed"].max())                # the region's statistic in this patient
    null.append(res["null"].max(axis=1))              # and under each permutation
res = prevalence_inference(np.array(obs), np.array(null), gamma0=0.5, n_draws=10**6)
res["p_exist"], res["p_prev"], res["prevalence_lower"]
```

On the tutorial cohort, the six patients' shaft-A and shaft-B statistics give:

```
  shaft A, H0: prevalence <= 0.0: p = 0.0000, lower bound of the prevalence = 0.56 (at most 0.56 with this many draws)
  shaft A, H0: prevalence <= 0.5: p = 0.0277, lower bound of the prevalence = 0.56 (at most 0.56 with this many draws)
  shaft B, H0: prevalence <= 0.0: p = 0.2626, lower bound of the prevalence = 0.00 (at most 0.56 with this many draws)
  shaft B, H0: prevalence <= 0.5: p = 0.5319, lower bound of the prevalence = 0.00 (at most 0.56 with this many draws)
```

On shaft B, one patient's own test is significant (`p_fwe = 0.040`), which is what chance produces
among six (0.3 expected at 5 %), and the existence test agrees (`p = 0.26`). On shaft A every
patient's statistic exceeds all of their permutations: the prevalence is above one half
(`p = 0.028`) and at least 0.56 with 95 % confidence, the largest bound these draws allow. With six
patients even a perfect result cannot reject a prevalence above `0.05 ** (1 / 6)` (about 0.6),
however many the draws: few patients cap the claim.

The smallest p-value is 1/`n_draws`, and the reachable bound grows with it: eight patients cannot
reject a prevalence of 0.5 with 2000 draws (`prevalence_max` says so), and can with 10⁵. Use a
million draws when you can, a hundred permutations or more per patient, and a continuous statistic
(with an accuracy on few trials, ties count as "at least as large" and inflate the p-values). Pass
several tests (regions, bands, time points) at once, as columns: `p_exist_fwe` and `p_prev_fwe` then
correct for the maximum over the tests, and test the situation that matters in practice, an effect
confined to a few of them. The patients must be a random sample of the population you speak about,
independent of each other.

## Decoding

A decoder asks whether the channels *together* carry the information, which they can when no single
channel does: a different claim, with its own family. Do not combine its p-value with the univariate
ones, or read a null decoding as contradicting a significant channel (or the reverse).

`decode(X, y, groups=run_ids)` gives one patient's cross-validated AUC in one window and an
uncorrected `p_perm`, against a null that reruns the whole cross-validation on shuffled labels. With
few trials the null AUC is not 0.5 (here, with 100 trials, it is within 0.01 of it), so "AUC above
0.5" is not a test. Across patients, use `prevalence_inference` on each patient's AUC and the `null`
of `decode` (one window, chosen in advance), or `permutation_cluster_nulls` on time courses
([decoding.md](decoding.md#testing-a-decoding-time-course-across-patients)).

## The other tests

Correct the `p_surrogate` of `connectivity_permutation` within one metric, not across metrics
computed from the same cross-spectrum, which nearly duplicate each other. `correspondence` needs a
correction only when you test many pairs of maps. To turn a null result of any test into "nothing
above X dB", use [injection.md](injection.md).

## Where seegma is stricter or looser than you may expect

`group_signflip` defaults to `correction="fwe"`. With few patients and a few declared regions this
is the less strict correction, because of the floor (table above): with six patients and an effect
in one of three to five regions, `p_fwe` called it in 25 to 30 % of simulated data sets and `p_fdr`
in 0 to 4 %, at a family-wise error of 5 % or less. Once the floor is out of the way and
several regions carry an effect, Benjamini-Hochberg gains
([technical details](technical_details.md#corrections-across-regions-simulations) has both
simulations). Both columns are always computed; `correction="fdr"` makes `significant` follow
`p_fdr`.

The uncorrected p-values (`p`, `p_perm`, `p_surrogate`, `p_signflip`, `p_satterthwaite`, `p_wald`)
are never corrected for you. A cluster test's `significant` corrects over channels and time in that
patient and nothing else. Each shaft, band, contrast or baseline mode you try multiplies the family,
and so does each averaging window or band you try for a group test: fix them in advance, or count
each alternative as another test.

`prevalence_inference` rests on the minimum statistic, which is large only if the weakest patient's
is: an effect that many patients have and a few clearly lack is detected less easily than the share
of responders suggests. `permutation_cluster_nulls` needs about a hundred permutations per
patient to estimate the centre and spread of each null, and its p-value cannot go below
1/(`n_draws` + 1).

## More sensitivity with few trials and few patients

Four options make these tests more sensitive without making them less valid: the baseline as a
covariate (`mode="log"`, with the block in the design and permutations within blocks:
[baselines.md](baselines.md)), precision weights (`group_signflip(..., weights=)`), a regularised t
in the cluster tests (`sigma=`) and a label-free localiser (`responsive_channels`). They are tested
on simulations only, and each has situations in which it does not help or is not allowed:
[sensitivity.md](sensitivity.md).

## Before you report

For each claim, report the unit that was shuffled (trials of a patient, or patients), the family
corrected over, the correction (`p_fwe` or `p_fdr`) and when you chose it, and, for a null result,
the smallest effect the analysis could have found.
