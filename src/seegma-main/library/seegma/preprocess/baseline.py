"""
Baseline normalisation for band-envelope epochs.

Four estimators, because the choice is consequential and the projects this was
extracted from have each been bitten by a different one, and a fifth that subtracts nothing:

``pct``
    Percent change against each trial's own baseline mean. **Biased** — the
    denominator is a mean over a handful of independent samples of a noisy
    envelope, and a noisy quantity in a denominator inflates the mean of the
    ratio. The bias scales as 1/f, so it manufactures the largest spurious
    responses in the lowest bands. Provided only to reproduce old results.

``ratio``
    Divide by the baseline mean taken *across all trials*, per channel. The
    denominator is stable, so the 1/f inflation does not arise, but no
    trial-level drift is removed and the output is a linear ratio: skewed,
    heteroscedastic, and dominated by single large samples.

``db``
    Hayat et al. (2022, *Nature Neuroscience*, doi:10.1038/s41593-022-01107-4):
    convert the sub-band-averaged Hilbert *amplitude* to dB per sample
    (``20*log10`` — amplitude, not power), then subtract the mean of that
    trial's own already-converted baseline. The log makes the channel's 1/f
    offset additive so subtraction removes it, and the per-trial reference
    removes each trial's own offset. Multiplicative gain changes become
    additive, which is what the linear models downstream assume.

``db_block``
    As ``db``, but the reference is a per-channel median over a *block* rather
    than each trial's pre-stimulus window. Use it when the pre-stimulus window
    is not neutral — e.g. when inter-trial intervals are short enough that the
    baseline sits inside the previous trial, or when the participant is
    responding during it. In the project this came from, the pre-stimulus window
    was 11 % higher in report than in no-report blocks for the *same* physical
    stimulus; a per-trial reference subtracts that difference from the response.
    The block median does not use the window, but it is taken over the whole epoch,
    so a raised level confined to the window before the stimulus still enters it:
    in a simulation (docs/analysis/baselines.py) it removed about 64 % of the
    artefact when a third of the epoch lay before onset and about 21 % when 71 %
    did. A multiplicative change of level that lasts through the whole block it removes
    entirely (a median shifts with the data). Zero is the
    block's median level, not the baseline, so values are not comparable with
    ``db``.

``log``
    The envelope in dB (``20*log10``), nothing subtracted. Every per-trial
    baseline subtracts the noise of a short window from every sample of the
    trial; with few trials that noise can cost more than the drift it removes.
    ``log`` lets the baseline enter the model as a covariate instead
    (:func:`baseline_level` gives it, ``covariate=`` of
    :func:`seegma.stats.ols_tvals` and :func:`seegma.stats.permutation_cluster_glm`
    takes it), so the data decide how much of it to remove: subtraction forces
    a slope of 1, the covariate estimates it. Tested on simulations only: see
    docs/analysis/baselines.md for when it helps, and for the design in which
    only a per-trial subtraction is valid (conditions in blocks over a drifting
    signal).

Provenance: ``db``/``db_block``/``ratio`` follow
``pink_absence/analysis/preprocessing/step03_epochs.py``; the reasoning behind
preferring ``db`` over ``pct`` was established in ``perithr_hug_sleep`` (where
``pct`` had to be retracted) and in ``conscious_nap``.

A note on the baseline *window*, which matters once a per-trial reference is
used. Band-pass filtering with ``filtfilt`` is zero-phase and therefore acausal,
so a sharp onset is smeared backwards in time. Measured on simulated data at
512 Hz with seven 20-Hz sub-bands, the response is visible ~40 ms before true
onset and contributes ~2.3 % of its own amplitude to a baseline ending at zero;
with 10-Hz sub-bands and a 300 ms baseline it is ~8 %. Because the leak scales
with the response it is condition-dependent. Ending the baseline 100-150 ms
before onset removes it at no cost. See :func:`suggest_baseline_window`, and
:func:`baseline_window`, which applies it to one band.

baseline_window and check_baseline_modes come from preprocessing/functions/epochs.py (step05;
Flore Boscher), without log_path, their cfg fields arguments of the same names.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_TINY = 1e-20
BASELINE_MODES = ("pct", "ratio", "db", "db_block", "log")

# What each normalisation (BASELINE_MODES) gives, in words: the pipeline writes it in the epochs' description
BASELINE_DESCRIPTIONS = {
    'ratio': 'divided by the baseline mean over all the trials, per channel (ratio, 1 = baseline)',
    'db': 'in dB (20 log10 of the amplitude) minus the mean of each trial\'s own baseline (0 = baseline)',
    'db_block': 'in dB (20 log10 of the amplitude) minus the median of its block of trials, per channel',
    'pct': 'percent change from the mean of each trial\'s own baseline',
    'log': 'in dB (20 log10 of the amplitude), no baseline subtracted (enter the baseline level as a '
           'covariate: seegma.preprocess.baseline_level)',
}
assert set(BASELINE_DESCRIPTIONS) == set(BASELINE_MODES)


def to_db(env: np.ndarray) -> np.ndarray:
    """Amplitude envelope -> dB. ``20*log10`` because this is an amplitude.

    A power ratio uses 10, an amplitude ratio 20. It makes no difference to any
    test that is invariant to a fixed positive rescaling of the outcome, only to
    whether a reported effect size in dB matches another paper's number.

    >>> import numpy as np
    >>> from seegma.preprocess import to_db
    >>> to_db(np.array([1.0, 2.0, 10.0])).round(2).tolist()       # doubling an amplitude: + 6.02 dB
    [0.0, 6.02, 20.0]
    """
    return 20.0 * np.log10(np.maximum(np.asarray(env, float), _TINY))


def baseline_normalise(epochs, times, baseline=(-0.5, -0.15), mode="db",
                       block_ids=None, reference=None):
    """Normalise band-envelope epochs.

    Parameters
    ----------
    epochs : (n_epochs, n_channels, n_times) array of sub-band-averaged
        amplitude envelope, strictly positive.
    times : (n_times,) array of times in seconds, zero at stimulus onset.
    baseline : (tmin, tmax) in seconds. Ignored by ``db_block``.
    mode : one of :data:`BASELINE_MODES`.
    block_ids : (n_epochs,) block label per epoch. Required by ``db_block``;
        without it the whole recording is treated as one block.
    reference : (n_epochs, n_channels, n_ref_times) amplitude envelope of each
        trial's baseline window, taken elsewhere than in the epoch - before the
        stimulus of a trial whose epoch is locked to the response. Replaces
        `baseline` for ``pct``, ``ratio`` and ``db``; ignored by ``db_block``.

    Returns
    -------
    (n_epochs, n_channels, n_times) array in the units of `mode`: dB for ``db``,
    ``db_block`` and ``log``, a dimensionless ratio for ``ratio``, percent for
    ``pct``. ``log`` subtracts nothing (`baseline` is only checked, so that the
    window exists for :func:`baseline_level`).

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.preprocess import baseline_normalise
    >>> times = np.linspace(-1.0, 2.0, 300)
    >>> ep = np.ones((10, 2, 300))
    >>> ep[:, :, times > 0] = 10.0                 # a tenfold response
    >>> db = baseline_normalise(ep, times, baseline=(-0.5, -0.15), mode="db")
    >>> float(np.round(db[:, :, times > 0.5].mean(), 1))
    20.0

    The input is an *amplitude* envelope, so a tenfold amplitude increase is a
    hundredfold in power, i.e. 20 dB and not 10. The baseline ends 150 ms before onset
    rather than at zero, because zero-phase filtering leaks the response
    backwards into a baseline that touches it. ``mode="pct"`` exists only to
    reproduce old numbers; it is biased with a noisy per-trial denominator.
    """
    epochs = np.asarray(epochs, float)
    times = np.asarray(times, float)
    if epochs.ndim != 3:
        raise ValueError(f"expected (n_epochs, n_channels, n_times), got {epochs.shape}")
    if epochs.shape[2] != times.size:
        raise ValueError(f"{epochs.shape[2]} samples but {times.size} times")
    if mode not in BASELINE_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {BASELINE_MODES}")

    if reference is None:
        mask = (times >= baseline[0]) & (times <= baseline[1])
        if mode != "db_block" and mask.sum() < 2:
            raise ValueError(f"baseline {baseline} selects {mask.sum()} samples "
                             f"of the window [{times[0]:.3f}, {times[-1]:.3f}]")
        reference = epochs[:, :, mask]
    else:
        reference = np.asarray(reference, float)
        if reference.ndim != 3 or reference.shape[:2] != epochs.shape[:2]:
            raise ValueError(f"reference {reference.shape} does not match the epochs "
                             f"{epochs.shape[:2]} (n_epochs, n_channels)")
        if mode != "db_block" and reference.shape[2] < 2:
            raise ValueError(f"reference windows of {reference.shape[2]} sample(s)")

    if mode == "pct":
        base = reference.mean(axis=2, keepdims=True)
        return 100.0 * (epochs - base) / np.where(base == 0, np.nan, base)

    if mode == "ratio":
        div = reference.mean(axis=(0, 2))
        return epochs / np.where(div == 0, np.nan, div)[None, :, None]

    db = to_db(epochs)

    if mode == "log":
        return db

    if mode == "db":
        return db - np.nanmean(to_db(reference), axis=2, keepdims=True)

    # db_block
    if block_ids is None:
        return db - np.nanmedian(db, axis=(0, 2))[None, :, None]
    block_ids = np.asarray(block_ids)
    if block_ids.size != epochs.shape[0]:
        raise ValueError(f"{block_ids.size} block ids for {epochs.shape[0]} epochs")
    out = np.empty_like(db)
    for b in np.unique(block_ids):
        sel = block_ids == b
        out[sel] = db[sel] - np.nanmedian(db[sel], axis=(0, 2))[None, :, None]
    return out


def baseline_level(epochs, times, baseline=(-0.5, -0.15)):
    """The level of each trial's baseline window in dB: ``(n_epochs, n_channels)``.

    The covariate that goes with ``mode="log"``: the mean over the `baseline` window of each
    epoch and channel. `epochs` is the amplitude envelope (converted to dB here); for epochs already
    in dB (``mode="log"``, the ``log`` files of step05) use :func:`baseline_level_from_db`. Enter it in
    the model rather than subtracting it
    (``ols_tvals(X, Y, covariate=level)``): subtraction is the special case of a slope fixed at 1.

    >>> import numpy as np
    >>> from seegma.preprocess import baseline_level
    >>> times = np.linspace(-1.0, 1.0, 201)
    >>> env = np.full((3, 2, 201), 10.0)                 # 10 = 20 dB
    >>> baseline_level(env, times).round(6).tolist()
    [[20.0, 20.0], [20.0, 20.0], [20.0, 20.0]]
    """
    return baseline_level_from_db(to_db(epochs), times, baseline)


def baseline_level_from_db(epochs_db, times, baseline=(-0.5, -0.15)):
    """As :func:`baseline_level`, for epochs already in dB (the ``log`` epochs of step05).

    >>> import numpy as np
    >>> from seegma.preprocess import baseline_level_from_db
    >>> times = np.linspace(-1.0, 1.0, 201)
    >>> epochs_db = np.zeros((4, 2, 201))                       # trials x channels x times, already in dB ('log' epochs)
    >>> epochs_db[1] += 3.0                                     # trial 1 starts 3 dB higher
    >>> level = baseline_level_from_db(epochs_db, times, baseline=(-0.5, -0.15))
    >>> level.shape, level[:, 0].tolist()                       # one level per trial and channel: the covariate
    ((4, 2), [0.0, 3.0, 0.0, 0.0])
    """
    epochs_db = np.asarray(epochs_db, float)
    times = np.asarray(times, float)
    mask = (times >= baseline[0]) & (times <= baseline[1])
    if mask.sum() < 2:
        raise ValueError(f"baseline {baseline} selects {mask.sum()} samples "
                         f"of the window [{times[0]:.3f}, {times[-1]:.3f}]")
    return np.nanmean(epochs_db[:, :, mask], axis=2)


def suggest_baseline_window(sub_bands, sfreq, onset=0.0, length=0.35,
                            order=4, n_trials=2000, seed=0, threshold=0.05, decim=1):
    """Measure how far a zero-phase band-pass smears an onset backwards, and
    return a baseline window that ends before the leak.

    Simulates a step increase in broadband noise at `onset`, runs it through the
    same envelope pipeline the data will see, and finds the last time before
    onset at which the response is still below `threshold` (5 % by default) of
    its full size. Returns ``(start, end)`` with ``end`` at that time, rounded
    down to 10 ms, and ``start = end - length``.

    This is a measurement, not a rule of thumb: the answer depends on the
    sub-band width and the filter order, and narrower bands smear further. Only
    the END of the window is the filter's business; where it may START depends
    on the task (what the pre-stimulus period holds), which no simulation knows.

    With `decim`, the envelopes are down-sampled as the data's will be: each is
    low-passed by :func:`seegma.preprocess.envelope.anti_alias`, a zero-phase
    filter that smears the onset a little further back, and the leak is
    measured after it.

    The simulation is as long as the narrowest sub-band needs: its levels before
    and after the step are read where neither the step nor the edges of the
    simulated signal reach - an envelope of a 5-Hz-wide band takes seconds to
    settle, and a reference taken within a second of the onset would already
    hold part of the leak it is meant to measure.

    >>> from seegma.preprocess import HIGH_GAMMA, suggest_baseline_window
    >>> start, end = suggest_baseline_window(HIGH_GAMMA, 512.0, n_trials=200)     # 70-150 Hz in 20 Hz sub-bands
    >>> bool(-0.2 < end < 0), round(end - start, 2)               # the window ends before the onset, where the leak is under 5 %
    (True, 0.35)
    """
    from scipy.signal import butter, hilbert, sosfiltfilt

    from .envelope import anti_alias

    rng = np.random.default_rng(seed)
    width = min(hi - lo for lo, hi in sub_bands)
    settle = max(1.0, 10.0 / width)           # s for the filter and the envelope to settle
    dur = 5.0 * settle
    n = int(dur * sfreq)
    t = np.arange(n) / sfreq - dur / 2.0      # relative to the onset
    sos = [butter(order, [lo, hi], btype="band", fs=sfreq, output="sos") for lo, hi in sub_bands]

    env = np.zeros(n)
    block = 200                               # trials simulated at once, to bound the memory
    for start in range(0, n_trials, block):
        x = rng.standard_normal((min(block, n_trials - start), n))
        x[:, t >= 0] *= 4.0
        env += np.mean([anti_alias(np.abs(hilbert(sosfiltfilt(s, x, axis=-1), axis=-1)), decim)
                        for s in sos], axis=0).sum(0)
    env /= n_trials

    pre = (t >= -dur / 2 + settle) & (t < -settle)
    post = (t > settle) & (t <= dur / 2 - settle)
    base, peak = env[pre].mean(), env[post].mean()
    frac = (env - base) / (peak - base)
    below = np.flatnonzero((t < 0) & (frac < threshold))
    end = float(np.floor(t[below[-1]] * 100) / 100) if below.size else -0.15
    return (round(onset + end - length, 3), round(onset + end, 3))


def baseline_window(sub_bands, sfreq, baseline, epoch_interval, baseline_min, filter_order=4,
                    baseline_leak=0.05, decim=1):
    """The baseline window (start, end), in s, of ONE band: its (low, high) Hz `sub_bands`.

    The start is baseline[0]. The end is baseline[1] when it is a number, and otherwise the last time
    before the onset where the leak of this band's filters (Butterworth of `filter_order`, at `sfreq`)
    is still below `baseline_leak` of the response (suggest_baseline_window; with the anti-alias
    filter of an envelope down-sampled by `decim`, which leaks too). An end given by hand
    inside the leak is used, with a warning. The window must last `baseline_min` (s) at least, and lie
    inside `epoch_interval` - unless that is None: a baseline taken around another event than the one
    epoched (cfg.baseline_trig) need not lie in the epoch, only in the recording, which the caller
    checks trial by trial. The arguments are named after the pipeline's cfg fields.

    >>> from seegma.preprocess import HIGH_GAMMA, baseline_window
    >>> window = baseline_window(HIGH_GAMMA, 512.0, baseline=(-0.5, None), epoch_interval=(-1, 2), baseline_min=0.2)
    >>> window[0], bool(-0.2 < window[1] < 0)                  # the start asked for; the end measured from the filters
    (-0.5, True)
    >>> baseline_window(HIGH_GAMMA, 512.0, baseline=(-0.5, -0.1), epoch_interval=(-1, 2), baseline_min=0.2)    # an end given by hand is kept
    (-0.5, -0.1)
    """
    start, end = baseline
    safe_end = suggest_baseline_window(sub_bands, sfreq, order=filter_order,
                                       threshold=baseline_leak, decim=decim)[1]
    label = f"{min(sb[0] for sb in sub_bands):g}-{max(sb[1] for sb in sub_bands):g} Hz"
    if end is None:
        end = safe_end
        logger.info(f'{label}: baseline ends at {end:g} s, where the filter leak falls below '
                    f'{100 * baseline_leak:g} % of the response')
    elif end > safe_end:
        logger.warning(f'{label}: baseline ends at {end:g} s, inside the filter leak (over '
                       f'{100 * baseline_leak:g} % of the response after {safe_end:g} s), so part of the '
                       f'response enters it. Set the end of cfg.baseline to None to have it computed.')
    if epoch_interval is not None and start < epoch_interval[0]:
        logger.error(f'{label}: baseline starts at {start:g} s, before the epoch')
        raise ValueError(f'baseline starts at {start:g} s, before epoch_interval '
                         f'{epoch_interval}: start the epochs earlier.')
    if end - start < baseline_min:
        logger.error(f'{label}: baseline ({start:g}, {end:g}) s shorter than baseline_min')
        raise ValueError(f'{label}: ending at {end:g} s to keep the filter leak below '
                         f'{100 * baseline_leak:g} %, the baseline lasts {end - start:.2f} s from '
                         f'{start:g} s, less than cfg.baseline_min = {baseline_min} s. Start it earlier '
                         f'(cfg.baseline, and cfg.epoch_interval if needed).')
    return float(start), float(end)


def sliding_mean(data, n):
    """The mean of `data` (..., n_times) over a window of `n` samples CENTRED on each sample: the
    local reference of a continuous envelope, as opposed to one value over a fixed period. Near the
    ends the window is cut short rather than padded, so the first and last samples are compared
    with what exists. Computed one row at a time (cumulative sums in float64): a whole night of one
    channel at a time, never its sums for every channel at once.

    Subtracting it is a high-pass filter of the envelope: what varies more slowly than the window -
    a drift, but also a sleep stage that lasts longer - is removed.

    >>> import numpy as np
    >>> from seegma.preprocess.baseline import sliding_mean
    >>> sliding_mean(np.arange(6.0), 3)
    array([0.5, 1. , 2. , 3. , 4. , 4.5])
    """
    data = np.asarray(data)
    n = int(n)
    if n < 1:
        raise ValueError(f'a sliding window of {n} samples')
    flat = data.reshape(-1, data.shape[-1])
    n_times = flat.shape[1]
    i = np.arange(n_times)
    lo = np.clip(i - (n - 1) // 2, 0, n_times)
    hi = np.clip(i + n // 2 + 1, 0, n_times)
    out = np.empty(flat.shape, dtype=np.result_type(data.dtype, np.float32))
    for row in range(flat.shape[0]):
        total = np.concatenate([[0.0], np.cumsum(flat[row], dtype=np.float64)])
        out[row] = (total[hi] - total[lo]) / (hi - lo)
    return out.reshape(data.shape)


def check_baseline_modes(baseline_mode):
    """`baseline_mode` (baseline_mode in the pipeline) as a list of normalisations, checked: a
    name or a list of names, duplicates dropped.

    >>> from seegma.preprocess.baseline import check_baseline_modes
    >>> check_baseline_modes('db'), check_baseline_modes(['db', 'ratio', 'db'])
    (['db'], ['db', 'ratio'])
    """
    modes = baseline_mode
    modes = [modes] if isinstance(modes, str) else list(modes or [])
    unknown = [m for m in modes if m not in BASELINE_DESCRIPTIONS]
    if not modes or unknown:
        logger.error(f'baseline_mode = {baseline_mode!r}')
        raise ValueError(f'baseline_mode = {baseline_mode!r}: expected one of '
                         f'{list(BASELINE_DESCRIPTIONS)}, or a list of them (one epochs file each).')
    if len(set(modes)) < len(modes):
        modes = list(dict.fromkeys(modes))
    logger.info(f'Baseline normalisation(s): {modes}')
    return modes


# The mean of a night over its baseline period, run by run (step05_B without a task)

def add_to_night_sums(sums, key, values, ch_names):
    """Add one run's (n_channels, n_times) `values` to the running sums of the night under `key`:
    per channel, the sum over the samples and the number of samples (two pd.Series)."""
    total = pd.Series(values.sum(axis=-1, dtype=np.float64), index=ch_names)
    samples = pd.Series(float(values.shape[-1]), index=ch_names)
    if key in sums:
        total = sums[key][0].add(total, fill_value=0)
        samples = sums[key][1].add(samples, fill_value=0)
    sums[key] = (total, samples)
    return sums


def add_segments_to_night_sums(sums, key, raw, segments):
    """add_to_night_sums for the samples of `raw` (an mne Raw, loaded or not) in `segments`
    ([(start, stop)] samples), read in chunks of time (seegma.chunking.chunk_bounds): a long baseline
    period of a long night is never read at once."""
    from ..chunking import chunk_bounds
    for start, stop in segments:
        for chunk in chunk_bounds(stop - start, raw.info['sfreq'], chunk_sec=None,
                                  n_channels=len(raw.ch_names)):
            add_to_night_sums(sums, key, raw.get_data(start=start + chunk.start, stop=start + chunk.stop),
                              raw.ch_names)
    return sums


def night_means(sums):
    """{key: pd.Series}: the mean over the night, per channel, of what add_to_night_sums added."""
    return {key: total / samples for key, (total, samples) in sums.items()}


def subtract_night_mean(raw, mean):
    """`raw` (preloaded) minus `mean` (pd.Series, one value per channel), in place."""
    offsets = mean.reindex(raw.ch_names).to_numpy(np.float64)[:, None]
    return raw.apply_function(lambda x: x - offsets, channel_wise=False)
