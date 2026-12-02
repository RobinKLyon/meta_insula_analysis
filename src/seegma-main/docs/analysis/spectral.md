# Spectra and connectivity

## Spectra and band power

```python
from seegma.spectral import band_power, welch_psd

psd, freqs = welch_psd(data, sfreq, fmin=0.5, fmax=80)      # linear units, (n_channels, n_freqs)
power = band_power(data, sfreq)                             # {band: (n_channels,)} in dB
```

Welch segments last two seconds (0.5 Hz resolution). `band_power` gives one dB value per channel
and band of `SPECTRAL_BANDS` (delta 1-4, theta 4-8, alpha 8-13, beta 13-30, low gamma 30-50, high
gamma 70-150 Hz) or of your own `{name: (low, high)}`, averaged in dB over the band's bins (a
geometric mean, which weights a narrow peak less than linear power). A band the spectrum cannot
cover raises an error: at 256 Hz sampling, pass bands without the default high gamma.

## Oscillations versus the 1/f background

The aperiodic background (slope and offset) shifts with vigilance and anaesthetic depth and moves
the power in every band without any oscillation; baseline normalisation does not remove it.

```python
from seegma.spectral import spectral_parameters

par = spectral_parameters(data_of_one_region, sfreq, bands={"alpha": (8.0, 13.0), "beta": (13.0, 30.0)})
```

`spectral_parameters` fits specparam to the channel-averaged spectrum (so pass one region) and
returns the aperiodic exponent and offset, the goodness of fit, and `periodic_<band>`, the summed
power of the fitted peaks centred in the band.

![1/f² background plus a 10 Hz rhythm: the aperiodic fit (dashed) and the alpha peak above it](img/spectral_parameters.png)

Check `fit_ok` and `r_squared`: a failed fit returns NaNs, with the reason in `error`; a missing or
incompatible specparam raises an error.

## Time-frequency

`power, keep = morlet_tfr(data, sfreq, freqs, n_cycles=7.0, output="db", pad_s=0.0)` returns the
power, `(n_channels, n_freqs, n_times)`, and `keep`, the slice without `pad_s` seconds at each end,
where the wavelets run off the data. Pass about a second as `pad_s` (0 by default). Smooth first,
then apply `keep`: smoothing after trimming pulls the edge artefacts back in.

## Connectivity

```python
from seegma.connectivity import connectivity_permutation, spectral_connectivity

table = spectral_connectivity(data, sfreq, seed=["A1-A2"], target=["B1-B2", "C1-C2"],
                              metrics=("wpli",), ch_names=ch_names)
```

Every seed is paired with every target (a channel in both raises an error); a continuous recording
is cut into 3-s epochs (`epoch_dur`). The result is a long table (`metric, band, seed, target,
value`) ready for a group model. At 300 Hz sampling or less, pass `bands` without the default high
gamma, which is above the Nyquist frequency.

| metric | measures |
|---|---|
| `coh` | coherence; responds to zero-lag coupling, which volume conduction and a shared reference also produce |
| `imcoh`, `pli`, `wpli`, `wpli2_debiased` | discard the zero-lag component: the conservative choices |
| `dpli` | directed phase lag index |
| `psi` | phase slope index, signed: positive when the seed leads |

Two independent signals have a positive coherence that depends on the number of epochs.
`connectivity_permutation` builds a null by shuffling the target epochs against the seed's: each
channel keeps its spectrum, only the epoch pairing is broken.

```python
table, null = connectivity_permutation(data, sfreq, seed=["A1-A2"], target=["B1-B2", "C1-C2"],
                                       metrics=("wpli",), ch_names=ch_names, n_perms=200)
# adds null_mean, null_sd, z and p_surrogate (uncorrected)
```

A perfectly stationary shared component (mains, a pure tone) survives the shuffle and comes out
non-significant: right for an artefact, a false negative for a truly stationary oscillator. To
detect stationary coupling, compare a pair across conditions instead.

![Two channels driven by a shared alpha signal of wandering phase, and an independent third](img/connectivity_null.png)

Correct the p-values within one metric (`seegma.stats.maxstat_p(observed, null)` or
`fdr_bh(table["p_surrogate"])`), not across metrics computed from the same cross-spectrum. Expect
minutes on a long recording: every permutation recomputes the cross-spectrum.
