# High-gamma envelopes and baselines

## The envelope

Band-pass into narrow sub-bands, take each one's Hilbert amplitude, normalise each sub-band, then
average.

```python
from seegma.preprocess import HIGH_GAMMA, band_envelope, epoch_array

env = band_envelope(data, sfreq, sub_bands=HIGH_GAMMA)           # (n_channels, n_times)
ep, times, kept = epoch_array(env, sfreq, onset_samples, tmin=-1.0, tmax=2.0)
```

`HIGH_GAMMA` is 70-150 Hz in seven 20-Hz sub-bands on a 10-Hz hop. `kept` says which events had a
full window inside the recording; the others are dropped, never zero-padded.

Each sub-band is normalised before averaging; otherwise the 1/f spectrum makes the lowest sub-band
dominate and "high gamma" is mostly its bottom edge. Filter the continuous recording, then epoch:
filtering short epochs puts a transient at every trial. The filters are second-order sections, which
stay exact at high sampling rates where `b, a` coefficients do not
([technical details](technical_details.md#envelopes-the-filters)).

Look at the power spectrum before trusting the top sub-bands: at 512 Hz sampling, the amplifier's
anti-aliasing filter may roll off well below 150 Hz. Drop them if needed (`HIGH_GAMMA[:5]` is
70-130 Hz).

`BANDS` gives sub-band lists for the classical bands in the same format. It is not interchangeable
with `spectral.SPECTRAL_BANDS` (one pair of edges per band, for integrating a spectrum), hence the
different names.

## Baseline estimator

`baseline_normalise(epochs, times, baseline=(-0.5, -0.15), mode="db")` expresses each epoch against
its baseline window. The default, `mode="db"`, converts the amplitude to dB sample by sample and
subtracts the mean of the trial's own baseline (Hayat et al. 2022, doi:10.1038/s41593-022-01107-4).
The other modes are `db_block` (against a block's median, when the pre-stimulus window is not
neutral), `ratio` and `pct` (to reproduce older pipelines; `pct` is biased) and `log` (nothing
subtracted, the baseline level given to the model as a covariate). The envelope is an amplitude, so
dB is 20 log₁₀. Which mode to choose, and the simulations behind each statement:
[baselines.md](baselines.md).

## Baseline window

Zero-phase filters are acausal: an onset at 0 shows before it happens, and a baseline ending at 0
contains part of the response, in proportion to it. With seven 20-Hz sub-bands at 512 Hz, the
response shows about 40 ms early and puts about 2.3 % of its amplitude into a baseline ending at 0.
Hence the default window ends at −0.15 s.

`suggest_baseline_window(sub_bands, sfreq)` simulates an onset through the same envelope and returns
a window ending at the last time the leak is below 5 % of the response. At 512 Hz:

| sub-bands | window (s) |
|---|---|
| 70-150 Hz, 20-Hz sub-bands (`HIGH_GAMMA`) | −0.39 to −0.04 |
| 70-150 Hz, 10-Hz sub-bands | −0.43 to −0.08 |
| beta (`BANDS["beta"]`) | −0.40 to −0.05 |
| alpha, 8-13 Hz | −0.50 to −0.15 |
| theta, 4-8 Hz | −0.54 to −0.19 |

![A step at time 0 through the envelope pipeline, as a percentage of its final size, per band](img/baseline_leak.png)

Only the end of the window depends on the filter. Where it may start depends on what the
pre-stimulus period contains; the returned start is the end minus `length` (0.35 s by default).
