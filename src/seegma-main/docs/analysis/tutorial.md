# Tutorial: from raw traces to a group result

A guided reading of `docs/analysis/tutorial.py`, which simulates a cohort with a known answer and
analyses it as a high-gamma study would. Its output, quoted below, is deterministic.

```bash
python docs/analysis/tutorial.py        # a few seconds, no data
```

## The simulated cohort

Six subjects, each with 16 bipolar channels on two shafts (`A1-A2` … `A8-A9`, `B1-B2` … `B8-B9`),
three minutes at 512 Hz and 100 trials, about half of them "detected". Detected trials get 1.5 dB of
extra high gamma on `A3-A4`, `A4-A5` and `A5-A6` between 50 and 450 ms; shaft B never responds.
`A8-A9` is dead and `B5-B6` noisy, two faults step03 rejects.

## 1. Measure the baseline window

```python
baseline_win = suggest_baseline_window(HIGH_GAMMA[:5], SFREQ, n_trials=300)
```

```
baseline window measured for this filter: (-0.39, -0.04)
```

Zero-phase filters smear the response backwards into a baseline ending at 0.
`suggest_baseline_window` returns the latest window this leak reaches by less than 5 % of the
response ([envelopes.md](envelopes.md#baseline-window)).

## 2. One subject at a time

The core of `analyse_subject`:

```python
raw = mne.io.RawArray(x, mne.create_info(CH_NAMES, SFREQ, "seeg"), verbose="error")
bad = reject_channels_by_chunk(raw, STEP03)        # what step03 runs, with its thresholds
good = [i for i, c in enumerate(CH_NAMES) if c not in bad]

env = band_envelope(x[good], SFREQ, sub_bands=HIGH_GAMMA[:5])          # 70-130 Hz
ep, times, kept = epoch_array(env, SFREQ, onsets, tmin=-0.6, tmax=0.8)
db = baseline_normalise(ep, times, baseline=baseline_win, mode="db")

broad, _, _ = epoch_array(x[good], SFREQ, onsets, tmin=-0.6, tmax=0.8)
keep, _ = reject_trials(broad)          # judged on the broadband, not on the envelope
usable = keep.all(axis=1)

md = pd.DataFrame({"detected": np.where(detected[kept], 0.5, -0.5)})[usable]
X, names = design_matrix("detected", md)
beta, tvals, pvals = ols_tvals(X, db[usable])
```

`reject_channels_by_chunk` is the automatic rejection of step03, with its thresholds in `STEP03`
(60-s chunks for these short recordings; [cleaning](cleaning.md#bad-channels)). It removes `A8-A9`
and `B5-B6`; in a study, step03 has done this already
([preprocessing](../preprocessing/README.md#step03-channel-quality)). Trials are rejected on the
broadband signal, so the criterion cannot select them by their response. Coding the condition ±0.5
makes the coefficient the detected-minus-missed difference.

![Subject 0, detected against missed trials, on a responding channel and a silent one](img/tutorial_timecourse.png)

## 3. Within one patient: cluster test over channels and time

```python
adj = channel_adjacency(s0["ch_names"], mode="shaft")
X0, design_names = design_matrix("detected", pd.DataFrame({"detected": s0["detected"]}))
res = permutation_cluster_glm(X0, s0["db"][:, :, ::8], "detected", adj, n_perms=200,
                              seed=0, names=design_names)
```

```
adjacency: {'n_channels': 14, 'n_edges': 11, 'isolated': [], 'mean_degree': 1.5714285714285714}
sub-0 significant channels (FWE over channels x time): ['A3-A4', 'A4-A5', 'A5-A6']
```

The null permutes the regressor: a sign flip is no null for a difference between trials
([inference.md](inference.md#within-one-patient)). Two bipolar channels are neighbours when they
share a contact on the same shaft. Check the adjacency summary before trusting the test: shaft A is
a row of 7 channels (6 edges), and the removed `B5-B6` splits shaft B into runs of four and three
(3 + 2 edges; `max_gap=1` would bridge the hole).

![The t-map the test ran on; planted channels in green, significant ones bold with an arrow](img/tutorial_tmap.png)

The test finds the three planted channels. Report a cluster as a region of effect, not each of its
channels ([statistics.md](statistics.md#cluster-test-within-a-patient)).

## 4. Channel by channel: a second run, without adjacency

```python
alone = permutation_cluster_glm(X0, s0["db"][:, :, ::8], "detected",
                                channel_adjacency(s0["ch_names"], mode="none"), n_perms=200,
                                seed=0, names=design_names)
rej, p_fdr = fdr_bh(alone["p_fwe_time"])
```

```
sub-0 channels surviving BH across channels:          ['A3-A4', 'A4-A5', 'A5-A6']
```

A claim about a named channel needs this second run. With the shaft adjacency, a channel's
`p_fwe_time` includes its neighbours' clusters, and a channel next to an effect passes it three
times too often ([inference.md](inference.md#within-one-patient)). Without adjacency, it is one
p-value per channel, corrected over time, so Benjamini-Hochberg across channels applies; it keeps
the same three channels. A channel's smallest uncorrected p over the window is not a p-value.

## 5. Across patients: one value per channel, the subject as the unit

```python
rows.append(channel_table(effects=s["beta"][:, w].mean(axis=1), subjects=..., channels=..., roi=...))
out = group_signflip(tab, n_perms=2000, seed=0, wald=True)
```

```
    roi  n_channels  n_subjects  tested  estimate       p_wald  estimate_signflip  p_signflip  p_signflip_min  t_signflip  p_fdr   p_fwe  significant
shaft-A          42           6    True  0.578452 1.763245e-08           0.578452     0.03125         0.03125   14.042782 0.0625 0.03125         True
shaft-B          42           6    True  0.007291 8.892237e-01           0.007291     0.93750         0.03125    0.139287 0.9375 1.00000        False
```

Each channel contributes its effect averaged over 50-450 ms. Read `p_signflip`, which flips all of
a subject's channels together: six subjects give 2⁶ = 64 sign patterns, all enumerated, and shaft A
reaches the floor, 2/64 ≈ 0.031 (`p_signflip_min`). `wald=True` adds the mixed model
`effect ~ 1 + (1 | subject)` for comparison only: in this balanced design its `estimate` equals
`estimate_signflip`, but its `p_wald` for shaft A, 2e-8, is far below what six patients allow
([statistics.md](statistics.md#across-patients)).

`significant` follows `p_fwe` (0.031) by default and calls shaft A; with `correction="fdr"` it would
follow `p_fdr` (0.0625) and call nothing. Which to declare, before looking:
[inference.md](inference.md#across-patients-the-mean-of-a-region).

![The sign-flip null of shaft A: a few dozen distinct values, the observed mean tied with the most extreme](img/signflip_null.png)

## 6. What would have been detected on the silent shaft?

```python
curve = injection_curve(s["db"], template, hits, quiet, test, amplitudes=[0.0, 0.1, 0.2, 0.4, 0.8], n_reps=20)
```

```
 amplitude  n_reps  detected  rate       se
       0.0      20         0  0.00 0.000000
       0.1      20         0  0.00 0.000000
       0.2      20         0  0.00 0.000000
       0.4      20        19  0.95 0.048734
       0.8      20        20  1.00 0.000000

smallest amplitude recovered at 80% power: 0.37 dB
```

Injection adds a response of known size to shaft B's real data on detected trials and reruns the
same test. The null on shaft B then reads "no effect larger than 0.37 dB"
([injection.md](injection.md)).

![Detection rate against injected amplitude, on a finer grid](img/injection_curve.png)

## Your own data

Replace `simulate_subject` with code returning the continuous bipolar recording
`(n_channels, n_times)`, the trial onsets in samples and each trial's condition (with MNE:
`raw.get_data()`, `raw.ch_names`, `raw.info["sfreq"]`, and the onsets of the BIDS `events.tsv` times
the sampling rate). Decide before looking which channels and regions to test. After the
preprocessing, start from the epochs step06 kept: [from_pipeline.md](from_pipeline.md).
