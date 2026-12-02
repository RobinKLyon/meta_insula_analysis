"""
Multi-sub-band Hilbert envelope extraction.

The standard recipe for high-gamma activity: band-pass into several narrow
sub-bands, take the Hilbert amplitude of each, normalise each sub-band, then
average. The per-sub-band normalisation is not optional — without it the 1/f
spectrum makes the lowest sub-band dominate the average, so what is reported as
"high gamma" is mostly its bottom edge.

Three choices here are deliberate and differ from what several of the source
projects did:

*Second-order sections.* ``butter(..., output="sos")`` with ``sosfiltfilt``
rather than transfer-function coefficients with ``filtfilt``. Measured relative
error of the ``b, a`` realisation against ``sos`` on 60 s of pink noise for an
order-5 band-pass: 3e-11 at 512 Hz, 5e-8 at 1024, 3e-5 at 2048, 1e-2 at 4096. So
it is hygiene below ~2 kHz and a real bug above it, and it costs nothing.

*Filter the continuous recording, epoch afterwards.* Filtering epoched data
introduces edge artefacts at both ends of every epoch.

*Down-sample the envelope, not the signal.* The band-pass needs the rate of the recording (its
top sub-band below Nyquist); the amplitude envelope it gives varies no faster than the width of
its sub-band, whatever its centre. So the envelope is low-passed (anti_alias) and kept one sample
in `decim`: the envelope of 70-90 Hz needs ~20 Hz of bandwidth, not 512 Hz of rate. It is
low-passed as it is normalised - in dB for the dB normalisations, as an amplitude for 'ratio' and
'pct' -, so that each output is the one at the rate of the recording, low-passed: the normalisations
are linear there, and the mean of a baseline is kept. Low-passing the amplitude before its log would
not do: the filter's ripple takes an amplitude near zero below it, ~1 sample in 10^5, and its log to
-760 dB. Epochs keep the samples at a whole number of `decim` from their event, so their zero stays
on it (epoch_array).

*Band width.* 20-Hz sub-bands on a 10-Hz hop are a good default. Narrowing to
10 Hz nearly doubles the acausal smear of an onset (71 ms against 40 ms at
512 Hz) and quadruples the leak into a baseline ending at zero, for no gain in
practice. See :mod:`seegma.preprocess.baseline`.

Provenance: consensus of ``pink_absence/analysis/preprocessing/step03_epochs.py``,
``perithr_hug_sleep/analysis_final/06_evoked_bands_by_stage.py`` and the
``seeg_scripts`` lineage (``conscious_nap``, ``metachange``). band_epochs (with
_continuous_envelope) comes from preprocessing/functions/epochs.py (step05_B; Flore Boscher),
without log_path, cfg.epoch_interval and cfg.filter_order as arguments.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

#: 70-150 Hz in 20-Hz sub-bands on a 10-Hz hop. Trim the top to stay clear of
#: the recording's anti-alias corner: at 512 Hz sampling, Nyquist is 256 Hz and
#: the amplifier may roll off well before 150 Hz — check the PSD before trusting
#: anything above ~120 Hz.
HIGH_GAMMA = [(70, 90), (80, 100), (90, 110), (100, 120),
              (110, 130), (120, 140), (130, 150)]

BANDS = {
    "delta": [(1, 4)],
    "theta": [(4, 8)],
    "alpha": [(8, 13)],
    "beta": [(13, 30), (20, 37)],
    "lowGamma": [(30, 50), (40, 60)],
    "highGamma": HIGH_GAMMA,
}


#: The anti-alias low-pass of a down-sampled envelope passes up to this fraction of the new Nyquist
#: frequency (that of scipy.signal.decimate: Chebyshev type I of order 8, 0.05 dB of ripple)
ANTI_ALIAS_PASSBAND = 0.8


def anti_alias(data, decim):
    """`data` (..., n_times) low-passed before one sample in `decim` is kept: Chebyshev type I of
    order 8, 0.05 dB of ripple, passband to ANTI_ALIAS_PASSBAND of the new Nyquist frequency - the
    filter of scipy.signal.decimate -, applied forward and backward (zero phase) along the last axis.
    The samples are NOT dropped here, so that the caller chooses which ones it keeps (those of an
    epoch, aligned on its event). `decim` 1: `data` as it is.

    >>> import numpy as np
    >>> from seegma.preprocess.envelope import anti_alias
    >>> t = np.arange(5120) / 512.0
    >>> x = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 100 * t)    # 100 Hz: above 128 Hz / 2 x 0.8
    >>> y = anti_alias(x, 4)
    >>> bool(np.abs(y - np.sin(2 * np.pi * 5 * t))[512:-512].max() < 0.02)    # 5 Hz kept (0.1 dB of ripple), 100 Hz gone
    True
    """
    if decim == 1:
        return data
    from scipy.signal import cheby1, sosfiltfilt

    sos = cheby1(8, 0.05, ANTI_ALIAS_PASSBAND / decim, output='sos')
    # an even order passes 0 Hz at the bottom of its ripple (-0.05 dB, twice): a level in dB would be
    # scaled by 0.989. Its gain at 0 Hz set to 1, the mean of what it filters is kept exactly
    sos[0, :3] /= np.prod(sos[:, :3].sum(axis=1) / sos[:, 3:].sum(axis=1))
    return sosfiltfilt(sos, data, axis=-1)


def downsampling_record(sfreq, decim):
    """How an envelope of a signal at `sfreq` was down-sampled by `decim`, as data for the JSON beside
    its file; None when it was not (`decim` 1).

    >>> from seegma.preprocess.envelope import downsampling_record
    >>> downsampling_record(512.0, 4)['to_hz']
    128.0
    """
    if decim == 1:
        return None
    return {'from_hz': float(sfreq), 'to_hz': float(sfreq / decim), 'factor': int(decim),
            'anti_alias': f'Chebyshev type I, order 8, 0.05 dB ripple, passband to '
                          f'{ANTI_ALIAS_PASSBAND * sfreq / decim / 2:g} Hz, zero phase, on the envelope as '
                          f'it is normalised: in dB (db, db_block, log, and the continuous envelopes), '
                          f'as an amplitude (ratio, pct)',
            'samples': 'one in factor; in epochs, those a whole number of factor from their event '
                       '(time zero on it)'}


def envelope_decimation(sfreq, down_freq, bands):
    """The number of samples of `sfreq` per sample of an envelope down-sampled to `down_freq` Hz
    (None: 1, not down-sampled). ValueError when `down_freq` does not divide `sfreq` - the samples of
    the envelope would no longer fall on those of the signal -, exceeds it, or is too slow for the
    widest sub-band of `bands` (a list of bands, each a list of (low, high) Hz): the envelope of a
    sub-band varies as fast as its width, and the anti-alias filter passes up to ANTI_ALIAS_PASSBAND of
    down_freq / 2.

    >>> from seegma.preprocess.envelope import envelope_decimation
    >>> envelope_decimation(512.0, 128, [[(1, 4)], [(30, 70)], [(70, 90), (80, 100)]])
    4
    >>> envelope_decimation(512.0, None, [[(30, 70)]])
    1
    >>> envelope_decimation(512.0, 64, [[(30, 70)]])
    Traceback (most recent call last):
    ...
    ValueError: envelope_down_freq = 64 Hz is too slow for the sub-band (30, 70) Hz: its envelope varies up to 40 Hz, and the anti-alias filter passes up to 25.6 Hz (0.8 x 64 / 2). Take at least 100 Hz (a divisor of 512 Hz: 128 Hz), or narrower sub-bands.
    """
    if down_freq is None:
        return 1
    widths = [(hi - lo, (lo, hi)) for band in bands for lo, hi in band]
    ratio = sfreq / down_freq
    if down_freq > sfreq or abs(ratio - round(ratio)) > 1e-9:
        divisors = [sfreq / q for q in range(1, int(sfreq) + 1) if (sfreq / q) == int(sfreq / q)]
        raise ValueError(f'envelope_down_freq = {down_freq:g} Hz does not divide the rate of the signal, '
                         f'{sfreq:g} Hz, so envelope samples would fall between signal samples. Use a '
                         f'divisor, e.g. {[f"{d:g}" for d in divisors[1:5]]} Hz.')
    width, sub_band = max(widths)
    passband = ANTI_ALIAS_PASSBAND * down_freq / 2
    if width > passband:
        needed = width / (ANTI_ALIAS_PASSBAND / 2)
        fitting = [sfreq / q for q in range(int(sfreq / needed), 0, -1) if (sfreq / q) == int(sfreq / q)]
        hint = f' (a divisor of {sfreq:g} Hz: {fitting[0]:g} Hz)' if fitting else ''
        raise ValueError(f'envelope_down_freq = {down_freq:g} Hz is too slow for the sub-band '
                         f'({sub_band[0]:g}, {sub_band[1]:g}) Hz: its envelope varies up to {width:g} Hz, '
                         f'and the anti-alias filter passes up to {passband:g} Hz '
                         f'({ANTI_ALIAS_PASSBAND:g} x {down_freq:g} / 2). Take at least {needed:g} Hz'
                         f'{hint}, or narrower sub-bands.')
    return int(round(ratio))


def sub_band_envelope(data, sfreq, lo, hi, order=4):
    """Hilbert amplitude envelope of one band-pass sub-band.

    `data` is (..., n_times); filtering is along the last axis.

    >>> import numpy as np
    >>> from seegma.preprocess import sub_band_envelope
    >>> t = np.arange(2000) / 1000.0
    >>> x = 3.0 * np.sin(2 * np.pi * 80 * t) + np.sin(2 * np.pi * 10 * t)      # 80 Hz of amplitude 3, and a slow wave
    >>> env = sub_band_envelope(x, 1000.0, 70, 90)
    >>> env.shape, round(float(env[500:1500].mean()), 1)             # the amplitude of what is in 70-90 Hz
    ((2000,), 3.0)
    """
    from scipy.signal import butter, hilbert, sosfiltfilt

    data = np.asarray(data, float)
    nyq = sfreq / 2.0
    if not 0 < lo < hi < nyq:
        raise ValueError(f"band ({lo}, {hi}) is not inside (0, {nyq}) Hz")
    sos = butter(order, [lo, hi], btype="band", fs=sfreq, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, data, axis=-1), axis=-1))


def band_envelope(data, sfreq, sub_bands=HIGH_GAMMA, order=4,
                  normalise_sub_bands=True):
    """Average the Hilbert envelopes of several sub-bands.

    Parameters
    ----------
    data : (n_channels, n_times) continuous recording, already re-referenced.
    sfreq : sampling rate in Hz.
    sub_bands : list of ``(low, high)`` in Hz.
    order : Butterworth order of the band-pass *prototype*.
    normalise_sub_bands : divide each sub-band by its own temporal mean, per
        channel, before averaging. Equalises the 1/f weighting. Leave it on
        unless you are reproducing a pipeline that did not do it.

    Returns
    -------
    (n_channels, n_times) amplitude envelope, strictly positive.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.preprocess import HIGH_GAMMA, band_envelope
    >>> rng = np.random.default_rng(0)
    >>> sfreq = 512.0                       # must exceed 2x the top sub-band
    >>> data = rng.normal(size=(3, int(10 * sfreq)))
    >>> env = band_envelope(data, sfreq, sub_bands=HIGH_GAMMA)
    >>> env.shape, bool((env > 0).all())
    ((3, 5120), True)

    The envelope is filtered on the continuous recording and epoched afterwards,
    never the other way round: filtering short epochs puts a transient at every
    trial onset.
    """
    data = np.asarray(data, float)
    if data.ndim != 2:
        raise ValueError(f"expected (n_channels, n_times), got {data.shape}")

    acc = None
    for lo, hi in sub_bands:
        env = sub_band_envelope(data, sfreq, lo, hi, order=order)
        if normalise_sub_bands:
            m = env.mean(axis=-1, keepdims=True)
            env = env / np.where(m == 0, np.nan, m)
        acc = env if acc is None else acc + env
    return acc / len(sub_bands)


def epoch_array(cont, sfreq, onset_samples, tmin, tmax, decim=1):
    """Cut a continuous array into fixed-length epochs around sample indices.

    Returns ``(epochs, times, kept)``: epochs of shape (n_kept, n_channels,
    n_times), the times of their samples (both edges inclusive), and a boolean
    per event. Events whose window falls outside the recording are dropped;
    `kept` says which survived.

    With `decim`, one sample in `decim` is kept: those a whole number of `decim`
    samples from the event, so that time zero stays on it whatever the event's
    sample. `cont` must be low-passed first (anti_alias).

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.preprocess import epoch_array
    >>> sfreq = 256.0
    >>> cont = np.zeros((2, int(60 * sfreq)))
    >>> onsets = np.array([5, 20, 40]) * int(sfreq)
    >>> ep, times, kept = epoch_array(cont, sfreq, onsets, tmin=-1.0, tmax=2.0)
    >>> ep.shape, kept.all()
    ((3, 2, 769), np.True_)
    >>> float(times[0]), float(times[-1])       # both edges inclusive
    (-1.0, 2.0)

    A trial too close to either edge is dropped rather than zero-padded:

    >>> _, _, kept = epoch_array(cont, sfreq, np.array([0]), tmin=-1.0, tmax=2.0)
    >>> bool(kept[0])
    False

    One sample in 4, time zero on the event even when its sample is not a multiple of 4:

    >>> ep, times, kept = epoch_array(cont, sfreq, np.array([1283]), tmin=-0.1, tmax=0.1, decim=4)
    >>> ep.shape, float(times[0] * sfreq), bool(0.0 in times)
    ((1, 2, 13), -24.0, True)
    """
    cont = np.asarray(cont)
    onset_samples = np.asarray(onset_samples, int)
    a, b = int(round(tmin * sfreq)), int(round(tmax * sfreq))
    a = -((-a) // decim) * decim          # the first multiple of decim from the event, inside the window
    offsets = np.arange(a, b + 1, decim)
    times = offsets / sfreq
    lo, hi = onset_samples + offsets[0], onset_samples + offsets[-1]
    kept = (lo >= 0) & (hi < cont.shape[-1])
    out = np.stack([cont[:, s + offsets[0]:s + offsets[-1] + 1:decim] for s in onset_samples[kept]], axis=0) \
        if kept.any() else np.empty((0, cont.shape[0], times.size))
    return out, times, kept


# Channels whose envelope is computed at once: a sub-band of a whole recording holds the signal, its
# filtered copy and its complex analytic signal, so it is done a few channels at a time
ENVELOPE_CHANNEL_BLOCK = 16


def _continuous_envelope(data, sfreq, lo, hi, order):
    """Hilbert envelope of one sub-band of the whole recording, a few channels at a time."""
    out = np.empty(data.shape, dtype=np.float32)
    for start in range(0, data.shape[0], ENVELOPE_CHANNEL_BLOCK):
        block = slice(start, start + ENVELOPE_CHANNEL_BLOCK)
        out[block] = sub_band_envelope(data[block], sfreq, lo, hi, order=order)
    return out


# The normalisations taken in dB (seegma.preprocess.baseline), whose envelope is low-passed in dB;
# the others ('ratio', 'pct') take the amplitude, low-passed as it is
DB_MODES = ('db', 'db_block', 'log')


def _low_passed(envelope, decim, in_db):
    """The amplitude `envelope` (n_channels, n_times) low-passed for one sample in `decim`
    (anti_alias), every sample still there, a few channels at a time: in dB (`in_db`; returned as
    the amplitude of that dB, which baseline_normalise takes back to it exactly), or as it is, then
    kept above 0 (the ripple of the filter can take an amplitude near zero just below it)."""
    from .baseline import to_db
    tiny = np.finfo(np.float32).tiny
    out = np.empty(envelope.shape, dtype=np.float32)
    for start in range(0, envelope.shape[0], ENVELOPE_CHANNEL_BLOCK):
        block = slice(start, start + ENVELOPE_CHANNEL_BLOCK)
        if in_db:
            out[block] = 10.0 ** (anti_alias(to_db(envelope[block]), decim) / 20.0)
        else:
            out[block] = np.maximum(anti_alias(envelope[block], decim), tiny)
    return out


def continuous_band_db(data, sfreq, sub_bands, order=4, decim=1):
    """ONE band (its (low, high) Hz `sub_bands`) on a whole continuous recording, NOT yet normalised:
    (n_channels, n_times) float32, the mean over its sub-bands of 20 log10 of their Hilbert envelope
    (sub_band_envelope, Butterworth of `order`, zero phase). With `decim`, the band in dB is low-passed
    (anti_alias) and one sample in `decim` kept, from the first: (n_channels, ceil(n_times / decim)),
    at sfreq / decim - the band at the rate of the recording, low-passed, its mean over any period
    the same.

    Normalising in dB is subtracting, per channel, the mean of each sub-band over a reference period;
    the mean of the sub-bands minus the mean of their means is the mean of the normalised sub-bands. So
    the band is computed once, here, and normalised afterwards by ONE value per channel - its own mean
    over the reference (the pipeline's step05_B takes the whole night) - without filtering anything
    again.

    Computed a few channels at a time (ENVELOPE_CHANNEL_BLOCK), every sub-band of a block before the
    next block: no sub-band of the whole recording is ever held in memory, only the band.

    Provenance: preprocessing/functions/epochs.py (step05_B, recording without a task; Flore Boscher,
    2026-10), cfg.filter_order the `order` argument.

    >>> import numpy as np
    >>> from seegma.preprocess.envelope import continuous_band_db
    >>> data = np.random.default_rng(0).standard_normal((2, 5000))
    >>> band = continuous_band_db(data, 500.0, [(70, 90), (90, 110)])
    >>> band.shape, band.dtype.name
    ((2, 5000), 'float32')
    >>> continuous_band_db(data, 500.0, [(70, 90), (90, 110)], decim=4).shape     # at 125 Hz
    (2, 1250)
    """
    tiny = np.finfo(np.float32).tiny
    band = np.empty((data.shape[0], -(-data.shape[1] // decim)), dtype=np.float32)
    for start in range(0, data.shape[0], ENVELOPE_CHANNEL_BLOCK):
        block = slice(start, start + ENVELOPE_CHANNEL_BLOCK)
        total = None
        for lo, hi in sub_bands:
            envelope = sub_band_envelope(data[block], sfreq, lo, hi, order=order)
            np.maximum(envelope, tiny, out=envelope)     # a flat stretch: no log of 0
            np.log10(envelope, out=envelope)
            total = envelope if total is None else np.add(total, envelope, out=total)
        total *= 20 / len(sub_bands)
        band[block] = anti_alias(total, decim)[:, ::decim] if decim > 1 else total
    logger.info(f'{min(sb[0] for sb in sub_bands):g}-{max(sb[1] for sb in sub_bands):g} Hz: mean of '
                f'{len(sub_bands)} sub-band(s) {sub_bands}, in dB'
                + (f', at {sfreq / decim:g} Hz' if decim > 1 else ''))
    return band


def band_epochs(data, sfreq, onsets, sub_bands, modes, baseline, tmin, tmax, order=4, block_ids=None,
                baseline_onsets=None, decim=1):
    """Epochs of ONE band (its (low, high) Hz `sub_bands`), for each normalisation of `modes`
    (seegma.preprocess.baseline): ({mode: (n_events, n_channels, n_times) array}, times).

    Each sub-band in turn: the Hilbert envelope of the continuous recording `data` (Butterworth of
    `order`, see sub_band_envelope), epoched around `onsets` (samples) from `tmin` to `tmax` s, then
    normalised by its `baseline` window, once per mode. The band is the mean of its normalised
    sub-bands - a band of one sub-band is that sub-band. Each sub-band is
    normalised by its baseline BEFORE the mean, so the 1/f spectrum cannot let the lowest dominate.
    `block_ids` (one per event, see seegma.io.align.block_labels) is what 'db_block' takes its
    reference over. Every onset must have a complete epoch (step05_B leaves the others out before).

    `baseline` is relative to `onsets`, unless `baseline_onsets` (samples, one per event, aligned with
    `onsets`) gives each trial another event to take it around - the stimulus of a trial whose epoch
    is locked to the response, at a delay that varies from trial to trial. Each trial's baseline is
    then its window of the continuous envelope around its own baseline onset, and need not lie in the
    epoch; every such window must lie inside the recording. 'ratio' takes the mean of these windows
    over the trials, 'db_block' ignores them as it ignores `baseline`.

    With `decim`, each sub-band's envelope is low-passed on the continuous recording (anti_alias: no
    edge of an epoch to filter) - in dB for the modes of DB_MODES, as an amplitude for the others -
    and its epochs keep one sample in `decim`, those a whole number of `decim` from their event
    (epoch_array): the epochs are at sfreq / decim, time zero on the event, and the baseline is taken
    on these samples. Each is then the epochs at the rate of the recording, low-passed, to the edges
    of the baseline window.

    >>> import numpy as np
    >>> from seegma.preprocess.envelope import band_epochs
    >>> data = np.random.default_rng(0).standard_normal((2, 5000))
    >>> by_mode, times = band_epochs(data, 500.0, [1000, 2500, 4000], [(70, 90), (90, 110)], ['db'],
    ...                              baseline=(-0.4, -0.15), tmin=-0.5, tmax=0.5)
    >>> by_mode['db'].shape, round(float(times[0]), 2)
    ((3, 2, 501), -0.5)

    Locked to a response that follows its stimulus by 0.2 to 0.6 s, the baseline before the stimulus:

    >>> by_mode, times = band_epochs(data, 500.0, [1100, 2700, 4200], [(70, 90)], ['db'],
    ...                              baseline=(-0.4, -0.15), tmin=-0.2, tmax=0.5,
    ...                              baseline_onsets=[1000, 2500, 3900])
    >>> by_mode['db'].shape
    (3, 2, 351)

    At 125 Hz, one sample in 4:

    >>> by_mode, times = band_epochs(data, 500.0, [1001, 2502, 4003], [(70, 90)], ['db'],
    ...                              baseline=(-0.4, -0.15), tmin=-0.5, tmax=0.5, decim=4)
    >>> by_mode['db'].shape, round(float(times[1] - times[0]), 3), bool(0.0 in times)
    ((3, 2, 125), 0.008, True)
    """
    from .baseline import baseline_normalise
    if baseline_onsets is not None:
        baseline_onsets = np.asarray(baseline_onsets, int)
        if baseline_onsets.shape != np.shape(onsets):
            raise ValueError(f'{baseline_onsets.size} baseline onsets for {np.size(onsets)} events')
    totals = {}
    for lo, hi in sub_bands:
        envelope = _continuous_envelope(data, sfreq, lo, hi, order)
        # the envelope each mode is normalised from: low-passed in dB or as an amplitude (DB_MODES)
        families = {mode in DB_MODES for mode in modes}
        sources = ({in_db: _low_passed(envelope, decim, in_db) for in_db in families} if decim > 1
                   else {in_db: envelope for in_db in families})
        del envelope
        cut = {}
        for in_db, source in sources.items():
            epochs, times, _kept = epoch_array(source, sfreq, onsets, tmin, tmax, decim)
            reference = None
            if baseline_onsets is not None:
                reference, _, inside = epoch_array(source, sfreq, baseline_onsets, *baseline, decim)
                if not inside.all():
                    raise ValueError(f'{int((~inside).sum())} baseline window(s) {baseline} s around '
                                     f'baseline_onsets fall outside the recording')
            cut[in_db] = (epochs, reference)
        del sources
        for mode in modes:
            epochs, reference = cut[mode in DB_MODES]
            normalised = baseline_normalise(epochs, times, baseline=baseline, mode=mode,
                                            block_ids=block_ids,
                                            reference=reference).astype(np.float32)
            totals[mode] = normalised if mode not in totals else totals[mode] + normalised
        logger.info(f'Sub-band {lo:g}-{hi:g} Hz: envelope epoched and normalised ({modes})',
                    extra={'to_console': False})
    logger.info(f'{min(sb[0] for sb in sub_bands):g}-{max(sb[1] for sb in sub_bands):g} Hz: mean of '
                f'{len(sub_bands)} sub-band(s) {sub_bands}', extra={'to_console': False})
    return {mode: total / len(sub_bands) for mode, total in totals.items()}, times


def band_epochs_by_group(raw, onsets, sub_bands, modes, baseline, tmin, tmax, order=4, block_ids=None,
                         baseline_onsets=None, decim=1):
    """band_epochs on the channels of `raw` (an mne Raw, loaded or not: a RawOnDisk of
    seegma.io.ondisk), a group of channels at a time over the whole recording
    (seegma.io.ondisk.channel_groups_for): the same epochs as band_epochs(raw.get_data(), ...),
    without holding every channel of the continuous recording at once. Every normalisation is a
    function of each channel alone, so the groups change nothing. Only the epochs are held whole."""
    from ..io.ondisk import channel_groups_for
    sfreq = raw.info['sfreq']
    out, times = {}, None
    for group in channel_groups_for(len(raw.ch_names), raw.n_times):
        names = [raw.ch_names[i] for i in group]
        by_mode, times = band_epochs(raw.get_data(picks=names), sfreq, onsets, sub_bands, modes,
                                     baseline, tmin, tmax, order=order, block_ids=block_ids,
                                     baseline_onsets=baseline_onsets, decim=decim)
        for mode, values in by_mode.items():
            if mode not in out:
                out[mode] = np.empty((values.shape[0], len(raw.ch_names), values.shape[2]),
                                     dtype=values.dtype)
            out[mode][:, group] = values
        del by_mode
    return out, times
