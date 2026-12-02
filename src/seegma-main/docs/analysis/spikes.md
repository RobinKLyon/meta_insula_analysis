# Multi-unit activity

`seegma.spikes` covers what surrounds spike sorting: multi-unit threshold crossings, which need no
sorting, peri-stimulus histograms and rates, and quality metrics for units sorted elsewhere
(Kilosort, SpyKING CIRCUS, MountainSort, or Combinato for microwires).

## Threshold crossings

```python
from seegma.preprocess import epoch_array
from seegma.spikes import bandpass_mua, epoch_crossings, psth

mua = bandpass_mua(continuous, sfreq)                        # 300-3000 Hz, zero-phase
ep, times, kept = epoch_array(mua, sfreq, onset_samples, tmin=-0.5, tmax=1.0)
spike_times, thresholds = epoch_crossings(ep[:, ch, :], times, sfreq, k=5.0, scope="prestim")
rate, centres = psth(spike_times, times, bin_s=0.02)         # spikes/s, averaged over trials
```

Band-pass the continuous signal, then epoch. A crossing is a negative-going excursion beyond `k`
robust SD (`sign=+1` for positive), with a 1-ms refractory period. The robust SD is
median(|x|)/0.6745; the sample SD is inflated by the spikes.

What the threshold is relative to is the baseline problem again:

| `scope` | one threshold | problem |
|---|---|---|
| `"global"` | per channel | when noise drifts (a night, anaesthetic depth) the rate change is the drift |
| `"epoch"` | per epoch | a large response raises the threshold used to detect it |
| `"prestim"` (default) | per epoch, from its pre-stimulus window (−0.5 to −0.05 s) | follows the drift without the response setting its own threshold |

![Noise growing over 30 trials, extra spikes 50-300 ms after onset: crossings with the prestim scope](img/mua_raster.png)

`firing_rate(spike_times, window)` gives each trial's rate in a window; `psth(..., smooth_s=0.05)`
smooths for display.

## Sorted units

These take spike times (s) or waveforms from any sorter.

| function | question |
|---|---|
| `isi_violations(spike_times, refractory_s=0.002)` | one unit? Above a few percent of intervals shorter than the refractory period (every interval below `refractory_s` counts), it is multi-unit |
| `waveform_metrics(waveforms, sfreq)` | peak-to-trough duration, half-width (of the trough, between the samples back above half its depth on each side), ratio: putative interneuron or pyramidal cell, and whether the "same" unit is the same later |
| `stability(spike_times, duration_s, n_bins=10)` | there throughout? Rate per bin, its coefficient of variation, share of empty bins |
