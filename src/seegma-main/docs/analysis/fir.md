# Overlapping responses: FIR encoding models

When responses to successive events overlap (a fast design, a stimulus reliably followed by a
response), the epoched average of one event contains part of the other. A lagged (FIR) model fits
all event families jointly against the continuous signal:

$$y(t) = \sum_f \sum_l \beta_{f,l}\, x_f(t - l) + \text{confounds}$$

with one kernel per event family *f*, in the units of the signal.

![Each stimulus followed 0.25-0.6 s later by a response: the epoched average (left) mixes them, the FIR model (right) recovers both](img/fir_overlap.png)

## Check identifiability first

Whether two families can be separated depends only on the event timings: check it before touching
the data. A response at a fixed delay after the stimulus makes the two kernels one column.

```python
from seegma.fir import build_design, contrast_efficiency, vif

events = {"stim": stim_samples, "resp": resp_samples}       # onsets in samples
X, names, col_family, col_lag = build_design(events, n_samples, sfreq, tmin=0.0, tmax=0.5)
vif(X, names)
c = (col_family == "stim") / (col_family == "stim").sum()   # mean of the stim kernel
contrast_efficiency(X, c)
```

150 stimuli over ten minutes at 64 Hz, kernels 0-0.5 s:

| response follows the stimulus | largest VIF | stim contrast efficiency |
|---|---|---|
| always 0.5 s later | `inf` | 0 (not estimable) |
| 0.25 to 1 s later, at random | 1.01 | positive |

`vif` returns a Series indexed by column name (`vif(X, names)["stim@+0.100"]`); the constant
intercept gets NaN and does not enter the others' VIF. A VIF above about 5 more than doubles a
coefficient's standard error; above 10 the column is barely identified. Contrast efficiency only
compares designs or contrasts on the same data.

## Fitting and summarising kernels

```python
from seegma.fir import fit_kernels, kernel_of, window_mean, window_slope

beta, resid_var = fit_kernels(X, envelope)                  # envelope: (n_channels, n_samples)
lags, k = kernel_of(beta, col_family, col_lag, "stim")      # k: (n_lags, n_channels)
window_mean(lags, k, (0.1, 0.3)), window_slope(lags, k, (0.1, 0.3))
```

The continuous envelope is what step05_B writes without a task
([preprocessing](../preprocessing/README.md#step05_b-bipolar-montage-band-envelopes-and-epochs)),
in dB against a baseline period or, with `baseline = ('sliding', s)`, a window centred on each
sample. For a task recording, run step05_B alone with a second `cfg.py`: the same without its TASK
sections, with its own `pipeline` and such a baseline. Take the event onsets from the BIDS
`events.tsv`.

Fit a down-sampled envelope (~64 Hz). A family can carry a weight per event (`(onsets, weights)`)
for a parametric regressor; slow confounds are appended unlagged with `confounds`. The slope over a
window separates a ramp from a step of the same mean. `sliding_windows(lo, hi, length, step)`
generates windows for a sweep.

Within-recording OLS standard errors overstate the evidence, the samples being autocorrelated:
summarise each kernel per channel and patient, and test the summaries across patients
([statistics.md](statistics.md)). Injection needs no refit ([injection.md](injection.md#fir-models)).
