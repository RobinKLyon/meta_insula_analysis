# Decoding and representational geometry

Decoding asks whether the channels jointly separate two conditions; representational similarity
asks how the conditions are arranged in the space the channels span.

## Decoding with few trials

| choice | why |
|---|---|
| shrinkage LDA (Ledoit-Wolf) | with more channels than trials, plain LDA overfits silently |
| AUC, not accuracy | classes are unbalanced; AUC does not depend on the base rate |
| one AUC on pooled out-of-fold scores | a per-fold AUC on a handful of trials is noisy, and undefined with one class |
| a permutation null, not 0.5 | with few trials, the cross-validated null is neither centred on 0.5 nor symmetric |

```python
from seegma.decoding import decode, window_features

X = window_features(epochs, times, window=(0.1, 0.4))     # (n_trials, n_channels)
res = decode(X, y, n_perms=200, groups=run_ids)           # y: two classes
res["auc"], res["p_perm"]      # p_perm: uncorrected, one patient, one window
```

Each permutation reruns the whole cross-validation. With `groups` (the run or block of each trial),
whole groups go to one fold (`StratifiedGroupKFold`, never more folds than groups) and labels are
permuted within groups. `y` holds exactly two classes, coded any way; the AUC is that of the second
class in sorted order against the first.

`time_resolved_auc(epochs, times, y, window_len=0.1)` gives an AUC at every time;
`generalisation_matrix(epochs, times, y)` trains at each time and tests at every other: a diagonal
means a sequence of transient codes, a square a sustained one. Both return AUCs only; test them as
in the next section.

![Early, the information moves to a new channel at every sample (diagonal); late, the same three channels carry it (square)](img/decoding.png)

A decoder trained in one state can be applied to another, where labels do not exist or one class is
nearly empty. Read out the correlation of its continuous output with a variable that should drive
it:

```python
from seegma.decoding import fit_frozen, transfer_correlation

clf = fit_frozen(X_awake, y_awake)
rho, p, scores = transfer_correlation(clf, X_sleep, stimulus_intensity)    # Spearman by default
```

## Testing a decoding time course across patients

An AUC at each of 100 time points is 100 tests, and its null is not centred on 0.5. Give each
patient its own null and cluster over time on the group:

```python
from seegma.decoding import time_resolved_auc, time_resolved_auc_null
from seegma.stats import permutation_cluster_nulls

obs = np.array([time_resolved_auc(ep, times, y, window_len=0.1)[0] for ep, y in patients])
null = np.array([time_resolved_auc_null(ep, times, y, n_perms=200, window_len=0.1) for ep, y in patients])
res = permutation_cluster_nulls(obs, null)                  # (n_patients, n_times), (n_patients, n_perms, n_times)
res["significant"], res["p_fwe"], res["zmap"]
```

`n_jobs` runs permutations in parallel (`decode`, `time_resolved_auc_null`,
`generalisation_matrix_null`). Pass the same `groups` to `time_resolved_auc` and its null. For a
generalisation matrix, use `generalisation_matrix_null` and
`permutation_cluster_nulls(obs, null, chain_adjacency(n_times))`, after averaging the time axis into
windows of 50-100 ms, since each permutation costs a whole matrix. `generalisation_matrix` and its
null take no `groups`.

![Five patients, each with a null of their own: the mean AUC leaves the null's band between 0.08 and 0.4 s](img/decoding_group.png)

On this simulated cohort (effect between 0.05 and 0.45 s), the test finds the effect and nothing
before it. The chance band of the mean AUC (one permutation per patient, 2000 draws) is about ±0.07
wide with five patients; a single point outside it, as at −0.1 s, is not a cluster. With 100
permutations per patient ([inference.py](inference.py)), the mean AUC rises to about 0.7 over the
effect, `p_fwe = 0.002`, and the null's centre stays at 0.49 to 0.50.

The test is two-sided. A cluster *below* the null is nearly always an artefact (the decoder learned
something that reverses in the held-out trials), not an effect.

## Crossnobis RDMs

The crossnobis distance multiplies the difference between two conditions in one half of the trials
by the same difference in the other half, so noise, which inflates plain distances between means,
averages to zero. It is whitened by a Ledoit-Wolf estimate of the within-condition noise
covariance.

```python
from seegma.rsa import categorical_rdm, crossnobis_rdm, graded_rdm, rdm_regression

D, conditions = crossnobis_rdm(X, labels)            # X: (n_trials, n_channels); D: (K, K)
models = {"graded": graded_rdm(intensities), "categorical": categorical_rdm(intensities >= threshold)}
fit = rdm_regression(D, models)                      # beta_<model>, r_<model>
```

Negative distances are expected under no difference: do not clip them. Every condition needs at
least two trials.

Pass `groups=run_ids` (also to `crossnobis_timecourse`) so that each split puts half of the runs on
each side, with the noise covariance taken within run and condition. Otherwise a pattern shared by
one condition's trials within a run (slow drift, a lasting state) adds to the distance: in a
simulation, about 8 without groups and about 0 with them (`tests/test_spectral_connectivity_rsa.py`).
Every condition must then appear in at least two runs.

`r_<model>` is the Spearman correlation of one model with the neural RDM; `beta_<model>` its
standardised partial coefficient with all models fitted jointly. A model can have a high `r` and a
near-zero beta by resembling a better one: report both.

`crossnobis_timecourse(X, labels, window=10, step=5, times=times)`, with X
`(n_trials, n_channels, n_times)`, computes an RDM in each sliding window, with the same random split
in every window; `rsa_timecourse(rdms, models, centres)` regresses each RDM on the models.
Neighbouring windows are not independent tests.

![Five intensities in a graded geometry: the categorical model correlates only by resembling the graded one; its partial beta stays at zero](img/rsa.png)

The module gives estimates, not p-values. Across patients, test the betas of a chosen window with
the subject-level sign-flip test ([statistics.md](statistics.md)). For a time course, build each
patient's null by permuting the condition labels and recomputing `crossnobis_timecourse` and
`rsa_timecourse`, then use `permutation_cluster_nulls`; seegma has no wrapper for this loop.
