"""
Multi-unit activity: threshold crossings, rates and unit-quality metrics.

Scope, stated plainly: this is **not** a spike sorter. Sorting single units from
a Utah array or a microwire bundle is a solved problem with dedicated software
(Kilosort, SpyKING CIRCUS, MountainSort, Combinato for microwires) and
reimplementing it here would be worse than any of them. What this module does is
everything around that:

* detect multi-unit threshold crossings, which is what most analyses actually
  use and which needs no sorting at all;
* compute the quality metrics you need to decide whether a sorted unit is worth
  keeping, and whether it is the *same* unit across a long recording;
* build PSTHs and firing-rate summaries from either source.

The one decision that matters for crossings is **what the threshold is relative
to**, and it is the direct analogue of the baseline problem in the envelope
analyses. Three scopes, and they do not agree:

``"global"``
    one robust SD for the whole channel. Stable, but a recording whose noise
    level drifts — across a night, across anaesthesia depth — gets a threshold
    that is too strict early and too lax late, and the apparent rate change is
    the drift.

``"epoch"``
    one robust SD per epoch. Follows the drift, but a large response inside the
    epoch raises the threshold that is used to detect it, which suppresses the
    very effect being measured.

``"prestim"`` (default)
    robust SD from each epoch's own **pre-stimulus** window. Follows the drift
    without letting the response set its own threshold. This is the scope to
    use unless you have a reason not to.

The robust SD is ``median(|x|) / 0.6745``, the standard estimator for spike
thresholds, rather than the sample standard deviation, which the spikes
themselves inflate.

Provenance: ``perithr_hug_sleep`` Utah-array scripts (``s09d``, ``s30``, ``s31``):
5x the robust SD of each trial's own pre-stimulus window, 1 ms refractory.
"""

from __future__ import annotations

import numpy as np

#: Conventional MUA band. Below ~300 Hz is LFP; above ~3 kHz is mostly noise.
MUA_BAND = (300.0, 3000.0)


def bandpass_mua(data, sfreq, band=MUA_BAND, order=4):
    """Band-pass a continuous trace into the MUA band (zero-phase).

    >>> import numpy as np
    >>> from seegma.spikes import bandpass_mua
    >>> sfreq = 10000.0
    >>> t = np.arange(10000) / sfreq
    >>> slow, fast = np.sin(2 * np.pi * 20 * t), np.sin(2 * np.pi * 1000 * t)
    >>> out = bandpass_mua(np.vstack([slow, fast]), sfreq)                 # 300-3000 Hz by default
    >>> np.round(out[:, 2000:8000].std(axis=1), 2).tolist()                # the 20 Hz is removed, the 1 kHz kept
    [0.0, 0.71]
    """
    from scipy.signal import butter, sosfiltfilt

    lo, hi = band
    hi = min(hi, 0.45 * sfreq)
    if lo >= hi:
        raise ValueError(f"MUA band {band} is not representable at {sfreq} Hz")
    sos = butter(order, [lo, hi], btype="band", fs=sfreq, output="sos")
    return sosfiltfilt(sos, np.asarray(data, float), axis=-1)


def robust_sd(x, axis=-1):
    """``median(|x|) / 0.6745`` — the noise scale spikes do not inflate.

    >>> import numpy as np
    >>> from seegma.spikes import robust_sd
    >>> x = np.random.default_rng(0).normal(0, 2.0, 100000)
    >>> x[::1000] -= 80.0                                       # a hundred spikes
    >>> round(float(x.std()), 2), round(float(robust_sd(x)), 2)   # the SD inflated, the robust SD not
    (3.22, 2.0)
    """
    return np.median(np.abs(np.asarray(x, float)), axis=axis) / 0.6745


def detect_crossings(x, sfreq, threshold, sign=-1, refractory_s=0.001):
    """Threshold crossings with a refractory period, as sample indices.

    `sign` is -1 for negative-going spikes (the usual convention for extracellular
    recordings) or +1 for positive-going. `threshold` is a positive number in the
    units of `x`.

    >>> import numpy as np
    >>> from seegma.spikes import detect_crossings
    >>> x = np.zeros(1000)
    >>> x[[100, 101, 102, 400, 405, 800]] = -6.0                # samples 100-102: one spike; 405: within the refractory period of 400
    >>> detect_crossings(x, 1000.0, threshold=5.0, refractory_s=0.01).tolist()
    [100, 400, 800]
    """
    x = np.asarray(x, float)
    over = (x <= -abs(threshold)) if sign < 0 else (x >= abs(threshold))
    idx = np.flatnonzero(over & ~np.r_[False, over[:-1]])      # rising edges only
    if idx.size == 0:
        return idx
    refrac = max(int(round(refractory_s * sfreq)), 1)
    keep, last = [], -np.inf
    for c in idx:
        if c - last > refrac:
            keep.append(c)
            last = c
    return np.asarray(keep, int)


def epoch_crossings(epochs, times, sfreq, k=5.0, scope="prestim",
                    prestim=(-0.5, -0.05), sign=-1, refractory_s=0.001):
    """Detect crossings in every epoch of one channel.

    Parameters
    ----------
    epochs : ``(n_epochs, n_times)`` MUA-band signal for one channel.
    times : ``(n_times,)`` seconds.
    k : threshold in units of the robust SD.
    scope : ``"prestim"``, ``"epoch"`` or ``"global"`` — see the module docstring.
    prestim : window for the ``"prestim"`` scope.

    Notes
    -----
    Returns ``(spike_times, thresholds)``: a list of arrays of spike times in
    seconds, one per epoch, and the threshold actually used for each epoch.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.spikes import epoch_crossings, firing_rate, psth
    >>> sfreq = 1000.0
    >>> times = np.arange(-500, 500) / sfreq
    >>> epochs = np.random.default_rng(0).normal(0, 1.0, (20, 1000))  # 20 trials of one channel, MUA band
    >>> epochs[:, [600, 650, 700]] -= 12.0                           # three spikes after the stimulus, in every trial
    >>> spike_times, thresholds = epoch_crossings(epochs, times, sfreq, k=5.0)
    >>> len(spike_times), spike_times[0].tolist(), bool((thresholds > 4).all())   # the threshold: 5 robust SD of the pre-stimulus
    (20, [0.1, 0.15, 0.2], True)
    """
    x = np.asarray(epochs, float)
    times = np.asarray(times, float)
    if x.ndim != 2:
        raise ValueError(f"expected (n_epochs, n_times), got {x.shape}")

    if scope == "global":
        thr = np.full(x.shape[0], k * robust_sd(x.ravel(), axis=0))
    elif scope == "epoch":
        thr = k * robust_sd(x, axis=1)
    elif scope == "prestim":
        m = (times >= prestim[0]) & (times <= prestim[1])
        if m.sum() < 10:
            raise ValueError(f"prestim window {prestim} selects {m.sum()} samples")
        thr = k * robust_sd(x[:, m], axis=1)
    else:
        raise ValueError(f"unknown scope {scope!r}")

    out = [times[detect_crossings(x[i], sfreq, thr[i], sign=sign,
                                  refractory_s=refractory_s)]
           for i in range(x.shape[0])]
    return out, thr


def psth(spike_times, times, bin_s=0.02, smooth_s=None):
    """Peri-stimulus time histogram in spikes/s.

    `spike_times` is a list of arrays (one per trial). Returns
    ``(rate, centres)`` with `rate` averaged over trials.

    >>> import numpy as np
    >>> from seegma.spikes import epoch_crossings, firing_rate, psth
    >>> sfreq = 1000.0
    >>> times = np.arange(-500, 500) / sfreq
    >>> epochs = np.random.default_rng(0).normal(0, 1.0, (20, 1000))  # 20 trials of one channel, MUA band
    >>> epochs[:, [600, 650, 700]] -= 12.0                           # three spikes after the stimulus, in every trial
    >>> spike_times, thresholds = epoch_crossings(epochs, times, sfreq, k=5.0)
    >>> rate, centres = psth(spike_times, times, bin_s=0.05)
    >>> rate.shape, round(float(centres[12]), 3), float(rate[12]), float(rate[:10].max())   # 20 spikes/s in the bin of 0.1 s, none before
    ((20,), 0.125, 20.0, 0.0)
    """
    # as many bins as the epoch spans, the last one reaching past times[-1] when the span is not a
    # multiple of bin_s (np.arange with a float step gives one bin too many now and then)
    n_bins = max(1, int(np.ceil((times[-1] - times[0]) / bin_s - 1e-9)))
    edges = times[0] + np.arange(n_bins + 1) * bin_s
    counts = np.zeros((len(spike_times), edges.size - 1))
    for i, st in enumerate(spike_times):
        counts[i], _ = np.histogram(st, bins=edges)
    rate = counts.mean(axis=0) / bin_s
    centres = edges[:-1] + bin_s / 2
    if smooth_s:
        w = max(int(round(smooth_s / bin_s)), 1)
        kern = np.ones(w) / w
        rate = np.convolve(rate, kern, mode="same")
    return rate, centres


def firing_rate(spike_times, window):
    """Per-trial firing rate in spikes/s over a window.

    >>> import numpy as np
    >>> from seegma.spikes import epoch_crossings, firing_rate, psth
    >>> sfreq = 1000.0
    >>> times = np.arange(-500, 500) / sfreq
    >>> epochs = np.random.default_rng(0).normal(0, 1.0, (20, 1000))  # 20 trials of one channel, MUA band
    >>> epochs[:, [600, 650, 700]] -= 12.0                           # three spikes after the stimulus, in every trial
    >>> spike_times, thresholds = epoch_crossings(epochs, times, sfreq, k=5.0)
    >>> firing_rate(spike_times, (0.0, 0.3))[:3].tolist(), firing_rate(spike_times, (-0.5, 0.0))[:3].tolist()   # spikes/s, per trial
    ([10.0, 10.0, 10.0], [0.0, 0.0, 0.0])
    """
    dur = window[1] - window[0]
    return np.array([np.sum((st >= window[0]) & (st <= window[1])) / dur
                     for st in spike_times])


def isi_violations(spike_times_s, refractory_s=0.002):
    """Fraction of inter-spike intervals below the refractory period.

    The standard contamination metric for a sorted unit: a true single unit
    cannot fire twice within its refractory period, so violations measure how
    much of another unit has been merged in. Above a few percent the unit is
    multi-unit whatever the sorter called it.

    Every interval shorter than `refractory_s` counts. (Until 2026-11-10 the bound was
    ``refractory_s - censored_s``, 1.5 ms by default: a second unit firing 1.5 to 2 ms after the
    first was not counted. `censored_s` is gone: the dead time of a detector belongs to the
    estimate of a contamination *rate*, not to this share.)

    >>> import numpy as np
    >>> from seegma.spikes import isi_violations
    >>> clean = np.arange(0.0, 10.0, 0.05)                      # one unit, a spike every 50 ms
    >>> merged = np.sort(np.r_[clean, clean[::4] + 0.001])      # a second unit merged in, 1 ms after one spike in four
    >>> isi_violations(clean), round(isi_violations(merged), 2)
    (0.0, 0.2)
    >>> late = np.sort(np.r_[clean, clean[::4] + 0.0018])       # 1.8 ms after: still within the 2 ms
    >>> round(isi_violations(late), 2)
    0.2
    """
    st = np.sort(np.asarray(spike_times_s, float))
    if st.size < 2:
        return 0.0
    isi = np.diff(st)
    return float(np.mean(isi < refractory_s))


def waveform_metrics(waveforms, sfreq):
    """Peak-to-trough duration, half-width and peak-to-trough ratio.

    `waveforms` is ``(n_spikes, n_samples)`` aligned on the trough. These are the
    features that separate putative fast-spiking interneurons from pyramidal
    cells, and — more practically — that tell you whether the "same" unit early
    and late in a long recording really is the same one.

    >>> import numpy as np
    >>> from seegma.spikes import waveform_metrics
    >>> t = np.arange(-30, 61) / 30000.0                        # 3 ms at 30 kHz, the trough at 0
    >>> wave = -100 * np.exp(-0.5 * (t / 1.5e-4) ** 2) + 40 * np.exp(-0.5 * ((t - 5e-4) / 2.5e-4) ** 2)
    >>> m = waveform_metrics(np.tile(wave, (50, 1)), 30000.0)
    >>> round(m['peak_to_trough_s'] * 1e3, 2), round(m['half_width_s'] * 1e3, 2), round(m['peak_trough_ratio'], 2), m['n_spikes']   # ms, ms
    (0.5, 0.43, 0.42, 50)
    """
    w = np.asarray(waveforms, float)
    mean = w.mean(axis=0)
    trough = int(np.argmin(mean))
    after = mean[trough:]
    peak = trough + int(np.argmax(after)) if after.size > 1 else trough
    amp = mean[peak] - mean[trough]
    half = mean[trough] + amp / 2.0
    # the width at half the trough: between the last sample before the trough and the first after it
    # that are back above the half level - not the first and last crossing of the whole waveform,
    # which a second lobe or a noisy tail would widen
    above = mean >= half
    left, right = np.flatnonzero(above[:trough]), np.flatnonzero(above[trough:])
    half_width = ((right[0] + trough - 1) - left[-1]) / sfreq if left.size and right.size else np.nan
    return {"peak_to_trough_s": (peak - trough) / sfreq,
            "half_width_s": float(half_width),
            "peak_trough_ratio": float(abs(mean[peak] / mean[trough]))
            if mean[trough] != 0 else np.nan,
            "amplitude": float(amp),
            "n_spikes": int(w.shape[0])}


def stability(spike_times_s, duration_s, n_bins=10):
    """Is a unit present throughout, or only for part of the recording?

    Returns the per-bin rate, its coefficient of variation, and the fraction of
    bins with no spikes. A unit that vanishes for a third of a night is either
    drifting off the electrode or is two units; either way a stage comparison
    across that recording is confounded with presence.

    >>> import numpy as np
    >>> from seegma.spikes import stability
    >>> rng = np.random.default_rng(0)
    >>> whole = np.sort(rng.uniform(0, 3600, 7200))               # 2 spikes/s for an hour
    >>> s = stability(whole, 3600)
    >>> round(s['cv'], 2), s['empty_bin_fraction']
    (0.04, 0.0)
    >>> lost = stability(whole[whole < 2400], 3600)              # the unit gone after 40 minutes
    >>> round(lost['cv'], 2), lost['empty_bin_fraction']
    (0.68, 0.3)
    """
    st = np.asarray(spike_times_s, float)
    edges = np.linspace(0, duration_s, n_bins + 1)
    counts, _ = np.histogram(st, bins=edges)
    rate = counts / np.diff(edges)
    return {"rate_per_bin": rate,
            "cv": float(rate.std() / rate.mean()) if rate.mean() > 0 else np.inf,
            "empty_bin_fraction": float(np.mean(counts == 0))}
