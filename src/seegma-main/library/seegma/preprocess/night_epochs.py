"""The 30 s epochs of a sleep night that step06 proposes as bad (preprocessing/step06_check_epochs_quality.py):
the night is never loaded whole, the signal read epoch by epoch.

    night_epochs            the epochs of the sleep scoring of a run (the table of step05_A), as a table
    measure_night_epochs    the peak of every channel in every window of 1 s of each epoch, and the
                            measures of the figures of control (amplitude, delta and high power)
    propose_night_epochs    the windows out of bounds against the epochs of their stage, an epoch
                            proposed when they last long enough
    night_ied               the windows holding an IED on a share of the channels, an epoch proposed
                            when they last long enough

Moved from the pipeline (preprocessing/functions/night_quality.py), without its log_path: they log
through this module's logger, which the pipeline routes into the run's log. The files, the viewer
and the figures stay there.
"""
import logging

import numpy as np
import pandas as pd
from scipy.signal import welch

from .epochs import MIN_STAGE_EPOCHS, ied_windows, log_not_judged, stage_bounds

logger = logging.getLogger(__name__)

__all__ = ["night_epochs", "measure_night_epochs", "propose_night_epochs", "night_ied", "WINDOW",
           "MIN_STAGE_EPOCHS", "DELTA_BAND", "HIGH_BAND"]

# The windows (s) an epoch is cut into to judge its artefacts: an artefact is located to this
WINDOW = 1.0

# The bands (Hz) of the figures of control: slow waves, and the high frequencies where muscle shows.
# The high band stops below the Nyquist frequency (HIGH_BAND_NYQUIST of it)
DELTA_BAND = (1.0, 4.0)
HIGH_BAND = (20.0, 40.0)
HIGH_BAND_NYQUIST = 0.9


def night_epochs(raw, stages):
    """The epochs of the sleep scoring of one run, on `raw` (its continuous bipolar signal, from
    step05_B), as a table: epoch (its index), onset (s from the first sample of the run, as in the
    table of step05_A), duration, stage, sample (first sample, from the first sample of `raw`).

    `stages`: the stages of the run, a table with the columns onset (s from its first sample),
    duration and stage - those of one method in the table of step05_A (stage_table, or the pipeline's
    read_sleep_stages), the epochs of that run only. Epochs of several durations all take the median one. An
    epoch reaching beyond the end of the signal is left out. ValueError when there is none."""
    sfreq = raw.info['sfreq']
    if not len(stages):
        raise ValueError('No sleep epoch for this run in the table of step05_A: run step05_A on this night')
    all_durations = np.asarray(stages['duration'], float)
    samples = np.round(np.asarray(stages['onset'], float) * sfreq).astype(int)
    labels = np.asarray(stages['stage']).astype(str)
    durations = np.unique(np.round(all_durations, 6))
    duration = float(np.median(all_durations))
    if len(durations) > 1:
        logger.warning(f'Sleep epochs of several durations {durations.tolist()}: {duration:g} s taken for all')
    inside = (samples >= 0) & (samples + int(round(duration * sfreq)) <= raw.n_times)
    if not inside.all():
        logger.warning(f'{int((~inside).sum())} sleep epoch(s) reaching beyond the signal: left out')
    table = pd.DataFrame({'onset': samples[inside] / sfreq, 'duration': duration,
                          'stage': labels[inside], 'sample': samples[inside]})
    table.insert(0, 'epoch', np.arange(len(table)))
    counts = ', '.join(f'{s} {n}' for s, n in table['stage'].value_counts().items())
    logger.info(f'{len(table)} epochs of {duration:g} s from the sleep stages: {counts}')
    return table


def _band_db(freqs, psd, band):
    """The mean power of `psd` (n_channels, n_freqs) in `band`, in dB, median over the channels; NaN
    when the band holds no frequency."""
    inside = (freqs >= band[0]) & (freqs <= band[1])
    if not inside.any():
        return np.nan
    return float(np.median(10 * np.log10(np.maximum(psd[:, inside].mean(axis=1), np.finfo(float).tiny))))


def measure_night_epochs(raw, table, window=WINDOW):
    """(peaks, measures), read from the file epoch by epoch - the night is never loaded whole.

    `peaks` (n_epochs, n_windows, n_channels): the peak absolute amplitude of every channel of `raw`
    in every window of `window` s of each epoch of `table` (night_epochs), what the proposal judges.
    `measures`, one row per epoch, for the figures of control: amplitude (log10 of the peak of the
    epoch in uV, median of the channels), delta_db and high_db (the power in DELTA_BAND and
    HIGH_BAND, Welch over 2 s, in dB, median of the channels; high_db NaN when the sampling
    frequency is too low for the band)."""
    sfreq = raw.info['sfreq']
    n_samples = int(round(float(table['duration'].iloc[0]) * sfreq)) if len(table) else 0
    n_windows = max(1, int(round(n_samples / sfreq / window)))
    edges = np.linspace(0, n_samples, n_windows + 1).astype(int)[:-1]
    high = (HIGH_BAND[0], min(HIGH_BAND[1], HIGH_BAND_NYQUIST * sfreq / 2))
    peaks = np.empty((len(table), n_windows, len(raw.ch_names)))
    delta_db, high_db = np.full(len(table), np.nan), np.full(len(table), np.nan)
    for i, start in enumerate(table['sample'].to_numpy(int)):
        peaks[i], data = _peaks_of_epoch(raw, start, n_samples, edges)
        freqs, psd = welch(data, sfreq, nperseg=min(n_samples, int(round(2 * sfreq))))
        delta_db[i] = _band_db(freqs, psd, DELTA_BAND)
        high_db[i] = _band_db(freqs, psd, high) if high[1] > high[0] else np.nan
    amplitude = np.log10(np.maximum(np.median(peaks.max(axis=1), axis=1) * 1e6, np.finfo(float).tiny))
    measures = pd.DataFrame({'amplitude': amplitude, 'delta_db': delta_db, 'high_db': high_db})
    logger.info(f'Peak amplitude of {len(raw.ch_names)} channels in {n_windows} windows of '
                f'{n_samples / sfreq / n_windows:g} s of each of the {len(table)} epochs; power in '
                f'{DELTA_BAND} and {tuple(round(f, 1) for f in high)} Hz')
    return peaks, measures


def _peaks_of_epoch(raw, start, n_samples, edges):
    """The peak absolute amplitude of every channel of `raw` in every window of the epoch starting at
    sample `start`: (n_windows, n_channels)."""
    data = raw.get_data(start=start, stop=start + n_samples)
    return np.maximum.reduceat(np.abs(data), edges, axis=1).T, data


def propose_night_epochs(peaks, stages, share, robust_sd=6.0, min_artefact=1.0,
                         window=WINDOW, bounds=None):
    """(proposed, share_out, artefact_s, judged), one per epoch.

    A channel is out of bounds in a window when its peak (`peaks`, measure_night_epochs) exceeds its
    median over the windows of the epochs of the same stage (`stages`) plus `robust_sd` robust SD
    (cfg.bad_epochs_robust_sd; seegma.preprocess.reject_trials). Those medians and SD are `bounds`
    (epochs.stage_bounds) when given - step06 computes them on every run of the night, so that an
    epoch is judged by the same rule whichever run it falls in; computed on these epochs alone
    otherwise. A window is bad when at least
    `share` (cfg.bad_epochs_artefact_share) of the channels are out of bounds; `artefact_s` is the time of
    the bad windows of each epoch, and an epoch is proposed when it lasts at least `min_artefact` s
    (cfg.bad_epochs_min_artefact; 1: a single bad window). `share_out` is the share of the channels
    out of bounds in the worst window of each epoch. `share` None proposes none.

    A stage with fewer than MIN_STAGE_EPOCHS epochs (in the epochs the bounds come from) is not
    judged: `judged` False, share_out and
    artefact_s NaN, never proposed for an artefact - to be judged by eye.

    >>> import numpy as np
    >>> peaks = np.random.default_rng(0).uniform(1, 2, (43, 30, 8))
    >>> peaks[20:40] *= 10                                  # a stage of larger waves: not proposed
    >>> peaks[5, 3:5] = 100                                 # 2 s of artefact on every channel
    >>> stages = ['wake'] * 20 + ['N3'] * 20 + ['N1'] * 3   # N1: too few epochs to judge them
    >>> proposed, share_out, artefact_s, judged = propose_night_epochs(peaks, stages, 0.25)
    >>> np.flatnonzero(proposed).tolist(), float(artefact_s[5]), np.flatnonzero(~judged).tolist()
    ([5], 2.0, [40, 41, 42])
    >>> bool(propose_night_epochs(peaks, stages, 0.25, min_artefact=3)[0].any())
    False
    """
    n_epochs, n_windows, n_channels = peaks.shape
    given = bounds is not None
    if not given:
        bounds = stage_bounds(peaks, stages, robust_sd)
    stages = bounds.labels(stages, n_epochs)
    judged = bounds.judged(stages, n_epochs)
    out = bounds.out_of_bounds(peaks, stages)
    log_not_judged(bounds, stages, given)
    robust_sd = bounds.robust_sd
    counts = pd.Series(stages, dtype=object).value_counts()
    few = [s for s in counts.index if not judged[stages == s].any()]
    window_share = out.mean(axis=2)
    share_out = np.where(judged, window_share.max(axis=1), np.nan)
    if share is None:
        logger.info('cfg.bad_epochs_artefact_share = None: no epoch proposed for an artefact')
        return np.zeros(n_epochs, bool), share_out, np.where(judged, 0.0, np.nan), judged
    if not 0 < share <= 1:
        raise ValueError(f'cfg.bad_epochs_artefact_share = {share!r}: expected a share of the channels, '
                         f'above 0 and at most 1 (0.25: a quarter of them), or None')
    if not min_artefact > 0:
        raise ValueError(f'cfg.bad_epochs_min_artefact = {min_artefact!r}: expected seconds, above 0 '
                         f'(1: a single bad window of {window:g} s)')
    artefact_s = np.where(judged, (window_share >= share).sum(axis=1) * window, np.nan)
    proposed = judged & (np.nan_to_num(artefact_s) >= min_artefact)
    by_stage = ', '.join(f'{s} {int(proposed[stages == s].sum())}/{int((stages == s).sum())}'
                         for s in counts.index if s not in few)
    over = f' over {bounds.scope}' if given and bounds.scope else ''
    logger.info(f'Out of bounds (bipolar signal, peak in a window of {window:g} s '
                f'above the median of its stage{over} + {robust_sd:g} robust SD of the channel), on at least '
                f'{share:.0%} of the channels: {int((np.nan_to_num(artefact_s) > 0).sum())} epochs hold '
                f'such a window; {int(proposed.sum())} of {int(judged.sum())} judged for at least '
                f'{min_artefact:g} s, proposed as bad ({by_stage})')
    return proposed, share_out, artefact_s, judged


def night_ied(ch_names, table, ieds, share, margin=0.0, min_ied=1.0, window=WINDOW):
    """(proposed, touched, ied_share, ied_s), one per epoch of `table` (night_epochs).

    Each epoch is cut into windows of `window` s, judged as the epochs of a task are
    (epochs_quality.ied_windows): a window holds a discharge when at least `share`
    (cfg.bad_epochs_ied_share) of the channels `ch_names` hold an IED in it (`ieds`: {channel: times},
    ied_detection.bipolar_ieds), widened by
    `margin` s (cfg.bad_epochs_ied_margin). `ied_s` is the time of those windows in each epoch, and an
    epoch is proposed when it lasts at least `min_ied` s (cfg.bad_epochs_min_ied; 1: a single one).
    `ied_share` is the share of the channels holding one in the worst window of each epoch, `touched`
    (n_epochs, n_channels) whether a channel holds one anywhere in the epoch (plot_ied_epochs).
    Nothing proposed, ied_share and ied_s NaN, when `share` is None or `ieds` is None."""
    n_epochs, n_channels = len(table), len(ch_names)
    durations = table['duration'].to_numpy(float)
    n_windows = max(1, int(round(float(durations[0]) / window))) if n_epochs else 1
    step = float(durations[0]) / n_windows if n_epochs else window
    starts = (table['onset'].to_numpy(float)[:, None] + step * np.arange(n_windows)[None, :]).ravel()
    flagged, touched, share_win = ied_windows(ch_names, starts, starts + step, ieds, share,
                                              margin, quiet=True)
    if np.isnan(share_win).all():   # share None, or no IED detected: said by ied_windows
        return (np.zeros(n_epochs, bool), np.zeros((n_epochs, n_channels), bool),
                np.full(n_epochs, np.nan), np.full(n_epochs, np.nan))
    if not min_ied > 0:
        raise ValueError(f'cfg.bad_epochs_min_ied = {min_ied!r}: expected seconds, above 0 '
                         f'(1: a single window of {window:g} s)')
    flagged = flagged.reshape(n_epochs, n_windows)
    ied_s = flagged.sum(axis=1) * step
    ied_share = share_win.reshape(n_epochs, n_windows).max(axis=1)
    touched = touched.reshape(n_epochs, n_windows, n_channels).any(axis=1)
    proposed = ied_s >= min_ied
    stages = table['stage'].astype(str).to_numpy()
    by_stage = ', '.join(f'{s} {flagged[stages == s].mean():.1%} of the windows, '
                         f'{int(proposed[stages == s].sum())}/{int((stages == s).sum())} epochs'
                         for s in pd.unique(stages))
    widened = f' +/- {margin:g} s' if margin else ''
    logger.info(f'IEDs in windows of {step:g} s{widened}: {flagged.mean():.1%} of the windows '
                f'hold one on at least {share:.0%} of the channels; {int((ied_s > 0).sum())} of '
                f'{n_epochs} epochs hold such a window, {int(proposed.sum())} for at least '
                f'{min_ied:g} s, proposed as bad. Per stage: {by_stage}')
    if proposed.mean() > 0.5:
        logger.warning(f'{proposed.mean():.0%} of the epochs proposed as bad for their IEDs: high '
                       f'epileptic activity, or thresholds too low for this patient. Check the share per '
                       f'stage above, and cfg.bad_epochs_ied_share / cfg.bad_epochs_min_ied (the table\'s '
                       f'ied_s column shows what another duration would propose).')
    return proposed, touched, ied_share, ied_s
