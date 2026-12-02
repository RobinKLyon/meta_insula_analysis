# Analysis library

`seegma` (in `library/seegma/`) holds the analysis tools used after the preprocessing. Functions take
arrays, times and channel names, and return arrays or tables; they read no study path and no
configuration file. Most entry points have a runnable example in their docstring
(`help(band_power)`). [tutorial.md](tutorial.md) walks through a whole analysis on synthetic data,
in seconds and without data.

## Pages

Start with the [tutorial](tutorial.md) and the [decisions](decisions.md) for your kind of study.

| to | page |
|---|---|
| choose the baseline, selection, test and correction for my kind of study | [decisions](decisions.md) |
| follow one analysis from raw traces to a group result | [tutorial](tutorial.md) |
| go from the epochs of the preprocessing to a contrast across patients | [from_pipeline](from_pipeline.md) |
| match the behavioural log to the triggers of a Micromed file | [alignment](alignment.md) |
| find bad channels, bad trials, interictal discharges | [cleaning](cleaning.md) |
| extract high-gamma activity and express it against a baseline | [envelopes](envelopes.md) |
| choose between `db`, `db_block`, `ratio`, `pct` and `log` | [baselines](baselines.md) |
| compare spectra, separate oscillations from 1/f, measure coupling | [spectral](spectral.md) |
| test per channel, within a patient, then across patients | [statistics](statistics.md) |
| know which claim each test, p-value and correction supports | [inference](inference.md) |
| get more out of few trials and few patients | [sensitivity](sensitivity.md) |
| test a trial-level regressor across patients in one mixed model | [mixed_models](mixed_models.md) |
| say how large an effect could have been missed | [injection](injection.md) |
| decode from many contacts, compare representational geometries | [decoding](decoding.md) |
| separate responses to events close in time | [fir](fir.md) |
| count multi-unit crossings, judge sorted units | [spikes](spikes.md) |
| read the sleep stages, detect spindles and slow waves, test whether stimuli evoke them | [sleep](sleep.md) |
| draw time courses and brain maps | [figures](figures.md) |
| see the simulations and measurements behind the defaults | [technical details](technical_details.md) |

![How an evoked high-gamma analysis usually runs through the modules](img/library_flow.png)

The figures of these pages are drawn on synthetic data by `python docs/analysis/make_figures.py`;
run it again when the code a figure shows changes.

## Modules

| module | |
|---|---|
| `io.epochs` | the outputs of step05_B and step06: `load_epochs`, `find_epochs` (task), `load_night_epochs`, `find_night` (night) |
| `io.trc`, `io.behav`, `io.align` | Micromed TRC headers; behavioural logs concatenated across blocks; behaviour-to-trigger alignment |
| `preprocess.data_quality` | the automatic bad channels of step03, judged chunk by chunk |
| `preprocess.channels` | bad channels of arrays outside the pipeline, by robust z across the montage (not yet compared with step03) |
| `preprocess.epochs`, `preprocess.night_epochs` | trial and epoch rejection; the bad epochs step06 proposes |
| `preprocess.envelope` | multi-sub-band Hilbert envelopes |
| `preprocess.baseline` | baseline normalisations (`db`, `db_block`, `ratio`, `pct`, `log`) and the backward smear of a filter |
| `preprocess.referencing` | bipolar montage of sEEG, common average of ECoG |
| `preprocess.ied` | interictal discharges: AiED (Quon et al. 2022) or Janca et al. (2015) |
| `spectral` | Welch spectra, band power, Morlet time-frequency, `specparam` |
| `connectivity` | coherence, imaginary coherence, PLI, wPLI, dPLI, phase slope index, with an epoch-shuffled null |
| `rsa` | crossnobis RDMs over time, regression on model RDMs |
| `stats.ols` | OLS for every channel × time point at once |
| `stats.adjacency`, `stats.cluster` | channel adjacency (shaft or MNI); cluster and TFCE permutation tests |
| `stats.group` | the group test from one number per channel and patient (`group_signflip`, `group_signflip_time`) |
| `stats.lmm`, `stats.diagnostics` | mixed models of all patients' trials, and checks of their fit |
| `stats.injection` | the smallest effect the analysis would have found |
| `stats.multitest` | Benjamini-Hochberg, max-statistic permutation p-values |
| `stats.searchlight` | the group test without regions: a searchlight over channel positions, corrected over every channel |
| `stats.splits` | resampling trials within their groups (run, block): folds, permutations, split halves |
| `stats.prevalence` | prevalence inference across patients (Allefeld et al. 2016) |
| `decoding` | shrinkage LDA, cross-validated AUC, permutation nulls, temporal generalisation |
| `fir` | lagged encoding models and design diagnostics |
| `spikes.mua` | multi-unit threshold crossings and unit quality metrics (not a spike sorter) |
| `sleep` | sleep staging (SleepSEEG, YASA, an expert's scoring), spindles and slow waves, and whether stimuli evoke them |
| `viz`, `report` | time courses, channel × time images, brain maps, maps on a slice of the template; one HTML report per analysis |
| `localisation` | electrode localisation ([localisation](../localisation/README.md)) |
| `io` (edf, micromed, formats, export, tables), `naming`, `triggers`, `bids`, `chunking`, `log`, `dialogs` | used by the preprocessing steps ([preprocessing](../preprocessing/README.md)) |

## Quick start

An analysis starts from the epochs of step06: bipolar channels, one file per band and normalisation,
without the bad channels and the rejected epochs. `load_epochs` reads the last set of step05_B and
the last decision of step06 on it, unless given numbers, and says which it read (`found`: record it
with the result).

```python
from seegma.io import load_epochs
from seegma.stats import channel_adjacency, permutation_cluster_1samp
from seegma.viz import brain_values

# <dest_dir>/<study>_bids/derivatives/<pipeline>/sub-01/ses-01/ieeg/<run>_epochs_<trig_epochs>
stem = "sub-01_ses-01_task-x_run-01_epochs_stim_onset"
ep, found = load_epochs(stem, "band-70-148Hz_db")      # the last set, the last decision of step06 on it
print(found)                                           # EpochsFile(path=..., set='02', decision='01')
# load_epochs(stem, "band-70-148Hz_db", epochs_set=1, decision=2) reads another;
# clean=False reads the epochs of step05_B, none rejected
db, ch_names = ep.get_data(), ep.ch_names            # (n_epochs, n_channels, n_times), in dB
res = permutation_cluster_1samp(db, channel_adjacency(ch_names, mode="shaft"), n_perms=1000)
brain_values(mni_coords, res["tmap"].max(axis=1), significant=res["significant"], mode="2d")   # (n_channels, 3)
```

The channel positions (`mni_coords`) come from `electrodes.tsv` in the BIDS dataset, and the regions
from the anatomy file. [from_pipeline.md](from_pipeline.md) reads both, builds the trial table from
the epochs' metadata and loops over patients up to the group test. A set that step06 has not judged
has no clean epochs, and `load_epochs` says so. `find_epochs` and `epochs_sets` give paths and set
numbers without reading the epochs.

For a night, step05_B writes the continuous bipolar signal and step06 a table of the 30 s epochs
with their stage and decision. `load_night_epochs` reads both without loading the signal:

```python
from seegma.io import load_night_epochs

# <dest_dir>/<study>_bids/derivatives/<pipeline>/sub-01/ses-01/ieeg/<run>_bipolar
raw, table, found = load_night_epochs("sub-01_ses-01_task-sleep_acq-seeg_run-01_bipolar")
print(found)                    # NightFile(signal=..., decision_table=..., set='01', decision='02', method='sleepseeg')
n = int(round(30 * raw.info["sfreq"]))          # 30 s epochs; an expert's: the table's `duration`
for sample, stage in table.loc[~table["bad"], ["sample", "stage"]].itertuples(index=False):
    data = raw.get_data(start=sample, stop=sample + n)   # one epoch, (n_channels, n_times), in V
```

For a recording outside the pipeline, the same steps are functions on arrays ([cleaning](cleaning.md)
for the bad channels):

```python
from seegma.preprocess import HIGH_GAMMA, band_envelope, baseline_normalise, epoch_array
from seegma.preprocess.data_quality import ChunkRejectConfig, reject_channels_by_chunk

bad = reject_channels_by_chunk(raw, ChunkRejectConfig(line_freq=50, thresh_noise_ratio=3,
                                                      thresh_dead_ratio=0.1, thresh_loud_ratio=10,
                                                      thresh_line_ratio=1000, bad_chunk_fraction=0.2))
env = band_envelope(good_data, sfreq, sub_bands=HIGH_GAMMA)
ep, times, kept = epoch_array(env, sfreq, onset_samples, tmin=-1.0, tmax=2.0)
db = baseline_normalise(ep, times, baseline=(-0.5, -0.15), mode="db")
```

Functions that parse channel names (`stats.adjacency`, `viz`, `connectivity`) expect bipolar names
(`A01-A02`), as step05_B writes them. The IED detector is the exception: it takes the referential
contacts.

## Why the defaults are what they are

The reasons and measurements: [technical details](technical_details.md#why-the-defaults-are-what-they-are).
Where each tool comes from: [PROVENANCE.md](../PROVENANCE.md). Results that differ from an older
pipeline usually come from one of these:

- **A rejection criterion must not see the response**: `preprocess.epochs` rejects on the broadband
  signal or the pre-stimulus window, never on the envelope over the whole epoch.
- **Percent change is biased**: use `db`; `pct` only reproduces old numbers.
- **With few patients, the patient is the exchangeable unit**: the sign-flip tests flip whole
  patients, and with *n* patients no p-value goes below 2/2ⁿ.
- **A mixed model of trials needs a random slope per patient** for the effect it tests; without it,
  it rejects far too often.
- **A null needs a bound**: `stats.injection` gives the smallest effect the analysis would have
  found.

## Common errors

| message | fix |
|---|---|
| `NN% of channels flagged bad (…), above the 35% ceiling` | check the returned table, the montage and the units; do not just raise `max_bad_fraction` |
| `NN% of trial-by-channel cells would be dropped, above the 30% ceiling` | the same, for trials |
| `fmax=… Hz is above the Nyquist frequency`, `bands above the Nyquist frequency` | use bands below half the sampling rate |
| `band (lo, hi) is not inside (0, nyq) Hz` | drop the top sub-bands, e.g. `HIGH_GAMMA[:5]` |
| `baseline (…) selects N samples of the window […]` | the baseline lies outside the epoch: widen `tmin` or move the baseline |
| `design matrix is rank deficient` | a regressor is constant or collinear in the trials fitted, often after selecting a subset |
| `design matrix contains non-finite values` | a NaN in the trial table, usually from a join |
| `crossnobis needs >=2 trials per condition to split` | merge or drop that condition |
| `no split of the groups puts every condition on both sides` | a condition sits in one run only: drop `groups` for it, or merge runs |
| `expected two classes, got N` | the decoders are binary: select or code two classes |
| `amplitude_threshold needs autoreject` | `pip install autoreject` |
| `channels appear in both seed and target` | remove the channel from one list |
| `connectivity needs at least 2 epochs` | a longer segment or a shorter `epoch_dur` |
| `pairs name contacts not in ch_names` | the IED detector takes the referential contacts and their names |
| `3D brain plots need PyVista` | `pip install pyvista pyvistaqt pyqt6`, or `mode="2d"` |
| figures fail on a server | `env -u DISPLAY MPLBACKEND=Agg python …` |
| `ConvergenceWarning` from MixedLM | expected with few patients: read `p_signflip` |
| `the response of '…' must be 'effect'` | `group_signflip` formulas start with `effect ~` |
| `group_signflip: [...] have too few subjects for p_signflip to reach alpha` | those regions cannot come out significant: report them as untestable, not as null |
| `group_lmm: N subjects. On meta_rdk no mixed model held its false-positive rate with so few` | with fewer than seven patients, run `calibrate_group_lmm` or use `group_signflip` |
| `group_lmm: the variance of the subjects' slopes is estimated at zero` | the test falls back to intercepts only: read `group_signflip` |
| `group_lmm: no optimiser reached the optimum` | check `refit_optimisers`; simplify the fixed effects or rescale the regressor |
| `the tested term '…' must be a numeric column` | code a contrast as 0/1 or -0.5/0.5 |
| `no stratum holds two different values of the column tested` | use coarser strata in `permutation_cluster_glm` |

A permutation p-value is (1 + count) / (1 + n_perms), so it is never below 1 / (1 + n_perms): use
enough permutations for that floor to sit well below the corrected threshold. The patient-level
sign-flip test has a floor of 2/2ⁿ for *n* patients (`stats.signflip_floor`); with 2ⁿ ≤ `n_perms`,
every sign pattern is enumerated and the p-value is exact.

Permutations are the slow part. `n_jobs` runs them on several cores in
`permutation_cluster_1samp`, `permutation_cluster_glm`, `responsive_channels`,
`permutation_cluster_nulls`, `decode`, `time_resolved_auc_null` and `generalisation_matrix_null`,
with the same result for any value ([speed](technical_details.md#speed-of-the-permutations)). On a
shared server, give it the number of cores you decided to use, never `-1` ([server.md](../server.md)).
