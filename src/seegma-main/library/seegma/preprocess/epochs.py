"""
Automatic bad-epoch and bad-trial rejection.

Replaces the click-to-drop stage. Thresholds are estimated per recording rather
than fixed, because the fraction a human removes is strongly subject-dependent
(one project reports 6.6 +- 7.3 % of trials, which is the argument against a
hard-coded number).

Two granularities, because the projects this came from need different things:

*Per trial x channel* (:func:`reject_trials`) — a trial survives on the channels
where it is clean and is dropped only on the contaminated ones. Right when the
analysis is per channel, which is most of the time, and the only way to salvage
a borderline contact instead of discarding it whole.

*Per epoch* (:func:`reject_epochs`) — one verdict for the whole epoch, needed
when the analysis is multivariate or when the file format cannot express a
per-channel mask.

**The criterion must not be computed on the response.** This is the trap the
source projects fell into, in two different ways, and it is why the defaults
here are what they are. One pipeline highlighted epochs whose *baseline-
normalised envelope* exceeded 1.3x the grand mean at any time point, response
window included: the criterion is then crossed by exactly the trials with the
largest responses. Another rejected trials whose *baseline* envelope was
unstable, while the signal entering the statistics was expressed relative to
that same baseline: measured, the rejected trial-by-channel cells averaged
-0.67 dB in an early window against +0.08 dB for those that survived, and the
guard turned a null late response into a significant one in three vigilance
states. It was removed.

So: reject on the **broadband, pre-envelope** signal wherever possible, and if
you must use the envelope, use a window that is not the one you will test. The
defaults do both.

Provenance: ``pink_absence/analysis/preprocessing/autoreject_epochs.py`` for the
cross-validated amplitude threshold and the ceilings;
``perithr_hug_sleep/analysis_final/06_evoked_bands_by_stage.py`` for the
per-contact ``median + k*MAD`` bound and the fixed floor; the baseline-window
default is this package's own correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import logging

import numpy as np
import pandas as pd

from ..naming import electrode_of
from .channels import robust_z

logger = logging.getLogger(__name__)


@dataclass
class EpochRejectConfig:
    """Thresholds for epoch/trial rejection.

    >>> import numpy as np
    >>> from seegma.preprocess import EpochRejectConfig, reject_trials
    >>> x = np.random.default_rng(0).normal(0, 20.0, (40, 2, 200))
    >>> x[5, 0, 50] = 110.0                                     # one large sample in trial 5 of channel 0
    >>> keep6, _ = reject_trials(x)                             # the default: the peak above the median + 6 robust SD
    >>> keep12, _ = reject_trials(x, EpochRejectConfig(mad_k=12.0))
    >>> bool(keep6[5, 0]), bool(keep12[5, 0])
    (False, True)
    >>> EpochRejectConfig()
    EpochRejectConfig(floor_uv=None, mad_k=6.0, z_thresh=5.0, max_bad_fraction=0.3)
    """

    floor_uv: float | None = None   #: fixed absmax floor in data units; None to skip
    mad_k: float = 6.0              #: contact-adaptive bound, median + k*MAD
    z_thresh: float = 5.0           #: robust z for the envelope criterion
    max_bad_fraction: float = 0.30  #: raise above this rather than proceed


def amplitude_threshold(epochs_raw, seed=42):
    """Cross-validated peak-to-peak rejection threshold for raw epochs.

    Thin wrapper on ``autoreject.get_rejection_threshold``, which fits the
    threshold by cross-validation so it adapts to each recording's scale. No
    interpolation is performed or implied — for bipolar depth contacts there are
    no meaningful neighbours to interpolate from. Returns an MNE-style reject
    dict, e.g. ``{'seeg': 0.00016}`` (Volts, peak to peak).

    Needs autoreject, which the seegma environment leaves out:
    ``pip install autoreject`` (or the ``epochs`` extra). Its absence, or a
    failure of the fit, raises rather than returning nothing.

    `epochs_raw`: an ``mne.Epochs`` of the broadband signal. Not run by the test suite, which has no
    autoreject:

    >>> from seegma.preprocess import amplitude_threshold
    >>> reject = amplitude_threshold(epochs_raw)                # doctest: +SKIP
    >>> reject                                                  # doctest: +SKIP
    {'seeg': 0.00016}
    >>> epochs_raw.drop_bad(reject=reject)                      # doctest: +SKIP
    """
    try:
        from autoreject import get_rejection_threshold
    except ImportError as e:
        raise ImportError("amplitude_threshold needs autoreject: pip install autoreject") from e
    return get_rejection_threshold(epochs_raw, random_state=seed,
                                   ch_types=["seeg", "ecog", "eeg"], verbose=False)


def reject_trials(broadband, config=None):
    """Per trial x channel rejection on the **broadband** (pre-envelope) epochs.

    A cell is kept only if its absolute maximum is below *both* the fixed floor
    (when given) and a contact-adaptive ``median + k*MAD`` computed across that
    contact's own trials. The adaptive bound is what actually removes
    spike-contaminated trials; a lax fixed floor alone is close to inert after
    re-referencing.

    Parameters
    ----------
    broadband : (n_epochs, n_channels, n_times) raw-amplitude epochs.
    config : :class:`EpochRejectConfig`.

    Returns
    -------
    keep : (n_epochs, n_channels) boolean mask, True where the cell is usable.
    table : per-channel summary with the bound applied and the rejection rate.

    Forty trials on three channels, an artefact on trial 7 of the second channel only: that
    cell is dropped, and the trial stays usable on the other two channels.

    >>> import numpy as np
    >>> from seegma.preprocess import reject_trials
    >>> broadband = np.random.default_rng(0).normal(0, 20e-6, (40, 3, 256))
    >>> broadband[7, 1, 100:110] += 2e-3
    >>> keep, table = reject_trials(broadband)
    >>> keep.shape, np.argwhere(~keep).tolist()
    ((40, 3), [[7, 1]])
    """
    import pandas as pd

    config = config or EpochRejectConfig()
    x = np.asarray(broadband, float)
    if x.ndim != 3:
        raise ValueError(f"expected (n_epochs, n_channels, n_times), got {x.shape}")

    absmax = np.nanmax(np.abs(x), axis=2)                      # (n_ep, n_ch)
    med = np.nanmedian(absmax, axis=0)
    mad = np.nanmedian(np.abs(absmax - med), axis=0)
    bound = med + config.mad_k * 1.4826 * mad
    keep = absmax <= bound[None, :]
    if config.floor_uv is not None:
        keep &= absmax <= config.floor_uv

    frac = 1.0 - keep.mean()
    if frac > config.max_bad_fraction:
        raise ValueError(f"{frac:.0%} of trial-by-channel cells would be dropped, "
                         f"above the {config.max_bad_fraction:.0%} ceiling.")

    table = pd.DataFrame({
        "channel": np.arange(x.shape[1]),
        "bound": bound,
        "rejected_frac": 1.0 - keep.mean(axis=0),
    })
    return keep, table


def envelope_outliers(env, times, window=None, config=None):
    """Per-epoch outlier test on a band envelope, **off the response by default**.

    Computes, per epoch, the channel-averaged mean and peak of `env` inside
    `window`, then a robust z across epochs of each. One-sided: baseline-divided
    or dB envelopes have a floor, so unusually low epochs are not artefacts in
    the same sense.

    `window` defaults to everything strictly before zero, i.e. the pre-stimulus
    period, so that the criterion cannot select on response magnitude. Pass an
    explicit window only if you understand what that costs — see the module
    docstring.

    >>> from seegma.preprocess import envelope_outliers
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.5, 1.0, 151)
    >>> env = np.abs(rng.normal(1.0, 0.1, (50, 4, 151)))        # trials x channels x times
    >>> env[7][:, times < 0] *= 30                              # trial 7: an unstable baseline
    >>> env[3][:, times > 0.2] *= 30                            # trial 3: a large response
    >>> bad, table = envelope_outliers(env, times)
    >>> bad.tolist(), list(table.columns)                        # judged before 0: the response of trial 3 is no reason
    ([7], ['epoch', 'mean', 'peak', 'z_mean', 'z_peak', 'bad', 'reason'])
    """
    import pandas as pd

    config = config or EpochRejectConfig()
    env = np.asarray(env, float)
    times = np.asarray(times, float)
    if window is None:
        mask = times < 0
        if mask.sum() < 2:
            raise ValueError("no pre-stimulus samples; pass an explicit window")
    else:
        mask = (times >= window[0]) & (times <= window[1])

    per_epoch = np.nanmean(env[:, :, mask], axis=1)
    mean_amp = np.nanmean(per_epoch, axis=1)
    peak_amp = np.nanmax(np.abs(per_epoch), axis=1)
    z_mean, z_peak = robust_z(mean_amp), robust_z(peak_amp)
    bad = (z_mean > config.z_thresh) | (z_peak > config.z_thresh)

    tbl = pd.DataFrame({"epoch": np.arange(env.shape[0]),
                        "mean": mean_amp, "peak": peak_amp,
                        "z_mean": z_mean, "z_peak": z_peak, "bad": bad})
    tbl["reason"] = [
        "; ".join(([f"mean(z={a:.1f})"] if a > config.z_thresh else [])
                  + ([f"peak(z={b:.1f})"] if b > config.z_thresh else []))
        for a, b in zip(z_mean, z_peak)]
    return np.flatnonzero(bad), tbl


def reject_epochs(broadband=None, env=None, times=None, window=None, config=None):
    """One verdict per epoch, from whichever criteria you supply.

    Criteria are OR'd, and both are computed across channels so that a single
    noisy contact cannot condemn an epoch — that is the bad-*channel* detector's
    job. Supply `broadband` for the amplitude criterion, `env` plus `times` for
    the envelope criterion, or both.

    Returns ``(bad_indices, table)``.

    >>> from seegma.preprocess import reject_epochs
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.5, 1.0, 151)
    >>> env = np.abs(rng.normal(1.0, 0.1, (50, 4, 151)))        # trials x channels x times
    >>> env[7][:, times < 0] *= 30                              # trial 7: an unstable baseline
    >>> env[3][:, times > 0.2] *= 30                            # trial 3: a large response
    >>> broadband = rng.normal(0, 20.0, (50, 4, 151))
    >>> broadband[11] += 4000.0 * (rng.random((4, 151)) > 0.97)  # trial 11: an artefact on every channel
    >>> bad, table = reject_epochs(broadband=broadband, env=env, times=times)
    >>> bad.tolist(), table.loc[[7, 11], "reason"].str.split("(").str[0].tolist()
    ([7, 11], ['mean', 'amplitude'])
    """
    import pandas as pd

    config = config or EpochRejectConfig()
    if broadband is None and env is None:
        raise ValueError("supply broadband epochs, an envelope, or both")

    n = (broadband if broadband is not None else env).shape[0]
    tbl = pd.DataFrame({"epoch": np.arange(n)})
    reasons = [[] for _ in range(n)]

    if broadband is not None:
        keep, _ = reject_trials(broadband, config)
        # an epoch is bad when it is unusable on an outlying number of channels
        frac_bad = 1.0 - keep.mean(axis=1)
        z = robust_z(frac_bad)
        tbl["frac_channels_rejected"] = frac_bad
        for i in np.flatnonzero(z > config.z_thresh):
            reasons[i].append(f"amplitude({frac_bad[i]:.0%} of channels)")

    if env is not None:
        if times is None:
            raise ValueError("times is required with env")
        bad_env, etbl = envelope_outliers(env, times, window=window, config=config)
        tbl = tbl.merge(etbl.drop(columns=["bad", "reason"]), on="epoch", how="left")
        for i in bad_env:
            reasons[i].append(etbl.loc[i, "reason"])

    tbl["reason"] = ["; ".join(r) for r in reasons]
    tbl["bad"] = tbl["reason"].astype(bool)
    bad = np.flatnonzero(tbl["bad"].to_numpy())

    frac = len(bad) / max(n, 1)
    if frac > config.max_bad_fraction:
        raise ValueError(f"{frac:.0%} of epochs would be dropped ({len(bad)}/{n}), "
                         f"above the {config.max_bad_fraction:.0%} ceiling.")
    return bad, tbl


# ======================================================================
# The epochs step06 proposes as bad (preprocessing/step06_check_epochs_quality.py): out of bounds on
# the bipolar signal, or holding an IED, on a share of their channels
# ======================================================================

# A channel whose evoked response is this many times larger (RMS) after the stimulus than before
# responds, and does not vote on which epochs are proposed (propose_bad_epochs)
EVOKED_RATIO = 3.0

# A stage with fewer epochs than this in the epochs its bounds come from (step06: every run of the
# session, stage_bounds) is not judged for its artefacts: as their own reference,
# a few epochs holding an artefact would not be proposed, and against the other stages they would be
# judged by another rule than the rest (propose_bad_epochs with stages, night_epochs.propose_night_epochs)
MIN_STAGE_EPOCHS = 10

# The name of the one group of epochs judged together when they have no stage (a task not recorded
# during sleep): all of them
ALL_EPOCHS = 'all'


def _stage_labels(stages, n):
    """The stage of each of `n` epochs as text, None for an epoch with no stage (None or NaN)."""
    labels = np.asarray([None if pd.isna(s) else str(s) for s in stages], dtype=object)
    if len(labels) != n:
        raise ValueError(f'{len(labels)} stages for {n} epochs')
    return labels


@dataclass(frozen=True)
class StageBounds:
    """The bounds of the peaks of each channel, per stage, computed on a set of epochs (stage_bounds):
    in step06, those of every run of the session, so that an epoch is judged by the same rule whichever
    run it falls in - the cut of a night into runs is the recording's, not the sleep's.

    `median` and `mad` {stage: one value per channel}: the median of the peaks of the channel over the
    epochs of that stage (over their windows of 1 s, for a night) and their median absolute deviation.
    A peak is out of bounds above median + `robust_sd` x 1.4826 MAD - the bound of reject_trials.
    `counts` {stage: its number of epochs}; `few` the stages with fewer than MIN_STAGE_EPOCHS of them,
    not judged (no bound); `staged` False when the epochs had no stage: one group, ALL_EPOCHS, always
    judged. `scope`: what the epochs were, for the log ('runs 01, 02, 03'; '' when not said)."""
    robust_sd: float
    median: dict
    mad: dict
    counts: dict
    few: tuple = ()
    staged: bool = True
    scope: str = ''

    def bound(self, stage):
        """The bound of each channel for the epochs of `stage`."""
        return self.median[stage] + self.robust_sd * 1.4826 * self.mad[stage]

    def labels(self, stages, n):
        """The group of each of `n` epochs: its stage (None: none), or ALL_EPOCHS without stages."""
        if not self.staged:
            return np.full(n, ALL_EPOCHS, dtype=object)
        if stages is None:
            raise ValueError('These bounds are per stage: the stage of each epoch is needed')
        return _stage_labels(stages, n)

    def judged(self, stages, n):
        """Boolean, one per epoch: its stage has bounds (not one of `few`, not None, not unknown)."""
        return np.array([s in self.median for s in self.labels(stages, n)], bool)

    def out_of_bounds(self, peaks, stages=None):
        """Boolean, the shape of `peaks` (n_epochs, ..., n_channels): the peak above the bound of its
        channel for the stage of its epoch; False everywhere in an epoch not judged."""
        peaks = np.asarray(peaks, float)
        labels = self.labels(stages, len(peaks))
        out = np.zeros(peaks.shape, bool)
        for stage in self.median:
            mask = labels == stage
            if mask.any():
                out[mask] = ~(peaks[mask] <= self.bound(stage))   # as reject_trials: NaN is out
        return out

    def excess(self, peaks, stages=None):
        """How far each peak of `peaks` (n_epochs, ..., n_channels) stands above the median of its
        channel for the stage of its epoch, in robust SD (1.4826 MAD): above `robust_sd`, it is out of
        bounds (out_of_bounds). NaN in an epoch not judged; a channel of MAD 0 gives +inf above its
        median, 0 at it.

        >>> import numpy as np
        >>> peaks = np.random.default_rng(0).normal(10, 1, (30, 3)); peaks[4, 1] = 40
        >>> bounds = stage_bounds(peaks, robust_sd=6)
        >>> excess = bounds.excess(peaks)
        >>> bool(np.array_equal(excess > 6, bounds.out_of_bounds(peaks))), bool(excess[4, 1] > 6)
        (True, True)
        """
        peaks = np.asarray(peaks, float)
        labels = self.labels(stages, len(peaks))
        out = np.full(peaks.shape, np.nan)
        for stage in self.median:
            mask = labels == stage
            if mask.any():
                above = peaks[mask] - self.median[stage]
                sd = 1.4826 * self.mad[stage]
                with np.errstate(divide='ignore', invalid='ignore'):
                    out[mask] = np.where(sd > 0, above / np.where(sd > 0, sd, 1.0),
                                         np.where(above > 0, np.inf, 0.0))
        return out

    def describe(self, ch_names=None, scale=1e6, unit='uV'):
        """What a decision records of the bounds it was proposed with (step06: its .json): per stage,
        its epochs, whether it was judged, and the median and robust SD (1.4826 MAD) of each channel,
        in `unit` (the peaks multiplied by `scale`: V to uV)."""
        def values(array):
            return [round(float(v) * scale, 3) for v in array]
        out = {'RobustSD': self.robust_sd, 'Scope': self.scope, 'Unit': unit,
               'MinStageEpochs': MIN_STAGE_EPOCHS if self.staged else None}
        if ch_names is not None:
            out['Channels'] = list(ch_names)
        out['Stages'] = {stage: {'Epochs': n, 'Judged': stage in self.median,
                                 **({'Median': values(self.median[stage]),
                                     'RobustSDOfPeaks': values(1.4826 * self.mad[stage])}
                                    if stage in self.median else {})}
                         for stage, n in self.counts.items()}
        return out


def stage_bounds(peaks, stages=None, robust_sd=6.0, scope=''):
    """StageBounds: the bounds of each channel per stage, from `peaks` (n_epochs, ..., n_channels) - the
    peak absolute amplitude of each channel in each epoch (a task: (n_epochs, n_channels)) or in each
    of its windows (a night: (n_epochs, n_windows, n_channels), night_epochs.measure_night_epochs) -,
    `stages` one per epoch (None: no stage, all the epochs one group). Give the peaks of every run of a
    session, concatenated, for bounds that do not depend on its cut into runs. A stage with fewer than
    MIN_STAGE_EPOCHS epochs gets none: not judged.

    Split or whole, the same epochs give the same bounds:

    >>> import numpy as np
    >>> peaks = np.random.default_rng(0).uniform(1, 2, (40, 30, 4))
    >>> stages = ['N2'] * 25 + ['REM'] * 15
    >>> night = stage_bounds(peaks, stages)
    >>> first_run = stage_bounds(peaks[:30], stages[:30])         # 5 REM epochs only in it: not judged
    >>> first_run.few, night.few
    (('REM',), ())
    >>> bool(np.allclose(night.bound('N2'), stage_bounds(peaks[:25], stages[:25]).bound('N2')))
    True
    """
    peaks = np.asarray(peaks, float)
    n_channels = peaks.shape[-1]
    staged = stages is not None
    labels = _stage_labels(stages, len(peaks)) if staged else np.full(len(peaks), ALL_EPOCHS, dtype=object)
    counts = pd.Series(labels[[s is not None for s in labels]], dtype=object).value_counts()
    few = tuple(s for s, n in counts.items() if staged and n < MIN_STAGE_EPOCHS)
    median, mad = {}, {}
    for stage in counts.index:
        if stage not in few:
            cells = peaks[labels == stage].reshape(-1, n_channels)
            median[stage] = np.nanmedian(cells, axis=0)
            mad[stage] = np.nanmedian(np.abs(cells - median[stage]), axis=0)
    return StageBounds(float(robust_sd), median, mad, {str(s): int(n) for s, n in counts.items()}, few,
                       staged, scope)


def log_not_judged(bounds, labels, given):
    """Warn of the stages of these epochs (`labels`) that the bounds do not judge: fewer than
    MIN_STAGE_EPOCHS epochs in the epochs they come from (`given`: computed on other epochs too -
    every run of a session -, else on these only)."""
    here = pd.Series(labels[[s is not None for s in labels]], dtype=object).value_counts()
    few = [s for s in here.index if s in bounds.few]
    unknown = [s for s in here.index if s not in bounds.counts]
    where = f'over {bounds.scope or "the epochs the bounds come from"}' if given else 'in this run'
    if few:
        logger.warning(f'Stages with fewer than {MIN_STAGE_EPOCHS} epochs {where}, NOT judged for their '
                       f'artefacts (too few to be their own reference, and another stage would judge them '
                       f'by another rule): '
                       + ', '.join(f'{s} ({bounds.counts[s]}' + (f', {here[s]} here' if given else '') + ')'
                                   for s in few)
                       + '. In grey in the viewer: judge them by eye')
    if unknown:
        logger.warning(f'Stages absent from the epochs the bounds come from, NOT judged: {unknown}')


def evoked_responding(evoked, times, ratio=EVOKED_RATIO):
    """responding_channels from the evoked response itself (n_channels, n_times) - in step06, the mean
    of the epochs of every run of the session, so that a channel votes or not in all of them."""
    evoked = np.asarray(evoked, float)
    times = np.asarray(times, float)
    before = times < 0
    if before.sum() < 2 or (~before).sum() < 2:
        return np.zeros(evoked.shape[0], bool)
    rms_before = np.sqrt((evoked[:, before] ** 2).mean(axis=1))
    rms_after = np.sqrt((evoked[:, ~before] ** 2).mean(axis=1))
    return rms_after > ratio * np.maximum(rms_before, np.finfo(float).tiny)


def responding_channels(data, times, ratio=EVOKED_RATIO):
    """Boolean, one per channel of `data` (n_epochs, n_channels, n_times): its evoked response (mean
    over the epochs) is more than `ratio` times larger, in RMS, after time 0 than before. None of
    them when the epochs hold no time before 0."""
    return evoked_responding(np.asarray(data).mean(axis=0), times, ratio)


def propose_bad_epochs(broadband, share, robust_sd=6.0, evoked_ratio=EVOKED_RATIO, stages=None,
                       bounds=None, responding=None):
    """(proposed, share_out): the epochs of `broadband` - the bipolar epochs of step05_B, before any
    envelope - out of bounds on at least `share` (cfg.bad_epochs_artefact_share) of the channels that do not
    respond (responding_channels, `evoked_ratio`: cfg.bad_epochs_evoked_ratio). A channel is out of
    bounds in an epoch when its peak absolute amplitude exceeds its median over the epochs plus
    `robust_sd` robust SD (cfg.bad_epochs_robust_sd; seegma.preprocess.reject_trials).
    `proposed` is a boolean array, one per epoch; `share_out` the share of those channels out of
    bounds in each. `share` None proposes none.

    With `stages` (one per epoch, text; None or NaN: no stage), the median and the SD of a channel are
    those of the epochs of THE SAME STAGE - the slow waves of N3 are larger than wake -, and (proposed,
    share_out, judged) is returned: a stage with fewer than MIN_STAGE_EPOCHS epochs, and an epoch with
    no stage, are NOT judged (`judged` False, share_out NaN, never proposed), to be judged by eye - the
    rule of the epochs of a night (night_epochs.propose_night_epochs).

    `bounds` (stage_bounds; None: computed on these epochs, with `robust_sd`) and `responding` (one
    per channel; None: found on these epochs) can come from more epochs than these: step06 computes
    both on every run of the session (stage_bounds, evoked_responding), so that an epoch is judged by
    the same rule, and a channel votes or not, whichever run it is in - both are properties of the
    channel, not of the run.

    >>> import mne, numpy as np
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(0, 1, (45, 6, 40)); data[20:40] *= 10      # N3: larger waves
    >>> data[5, :, 10] = 200                                         # an artefact of wake, on every channel
    >>> epochs = mne.EpochsArray(data, mne.create_info(6, 100.0, 'eeg'), tmin=0.0, verbose='error')
    >>> stages = ['wake'] * 20 + ['N3'] * 20 + ['N1'] * 3 + [None] * 2
    >>> proposed, share_out, judged = propose_bad_epochs(epochs, 0.25, stages=stages)
    >>> np.flatnonzero(proposed).tolist(), np.flatnonzero(~judged).tolist()
    ([5], [40, 41, 42, 43, 44])
    """
    data = broadband.get_data(copy=False)
    given = bounds is not None
    if given and bounds.staged != (stages is not None):
        raise ValueError('The bounds were computed ' + ('per stage, and these epochs have no stage' if bounds.staged
                                                        else 'without stages, and these epochs have stages'))
    absmax = np.nanmax(np.abs(data), axis=2)                     # (n_epochs, n_channels)
    if not given:
        bounds = stage_bounds(absmax, stages, robust_sd)
    keep = ~bounds.out_of_bounds(absmax, stages)
    judged = bounds.judged(stages, len(data))
    if stages is not None:
        stages = bounds.labels(stages, len(data))
        log_not_judged(bounds, stages, given)
        if (stages == None).any():  # noqa: E711 - an elementwise test on an object array
            logger.warning(f'{int((stages == None).sum())} epoch(s) with no stage (outside every epoch '  # noqa: E711
                           f'scored): NOT judged for their artefacts')
    if responding is None:
        responding = responding_channels(data, broadband.times, evoked_ratio)
    else:
        responding = np.array(responding, bool)
        if len(responding) != data.shape[1]:
            raise ValueError(f'{len(responding)} channels said to respond or not, for {data.shape[1]} channels')
    if responding.all():
        logger.warning('Every channel has an evoked response: all of them vote, the epochs that respond '
                       'most may be proposed - check them in the viewer')
        responding[:] = False
    elif responding.any():
        logger.info(f'{int(responding.sum())} channels with an evoked response (RMS after the stimulus '
                    f'> {evoked_ratio} x before' + (f', over {bounds.scope}' if given and bounds.scope else '')
                    + f') do not vote, so that the size of a response cannot propose its epoch: '
                    f'{[ch for ch, r in zip(broadband.ch_names, responding) if r]}')
    share_out = 1.0 - keep[:, ~responding].mean(axis=1)
    if stages is not None:
        share_out = np.where(judged, share_out, np.nan)
    result = (lambda proposed: (proposed, share_out)) if stages is None else \
        (lambda proposed: (proposed, share_out, judged))
    if share is None:
        logger.info('cfg.bad_epochs_artefact_share = None: no epoch proposed as bad')
        return result(np.zeros(len(broadband), bool))
    if not 0 < share <= 1:
        raise ValueError(f'cfg.bad_epochs_artefact_share = {share!r}: expected a share of the channels, '
                         f'above 0 and at most 1 (0.25: a quarter of them), or None')
    proposed = judged & (np.nan_to_num(share_out) >= share)
    by_stage = '' if stages is None else '; per stage ' + ', '.join(
        f'{s} {int(proposed[stages == s].sum())}/{int((stages == s).sum())}'
        for s in pd.unique(stages[judged]))
    logger.info('Out of bounds (bipolar signal, peak above the median'
                + (' of its stage' if stages is not None else '')
                + (f' over {bounds.scope}' if given and bounds.scope else '')
                + f' + {bounds.robust_sd:g} robust SD of the channel): '
                f'{int((np.nan_to_num(share_out) > 0).sum())} epochs on at least one channel; {int(proposed.sum())} of '
                f'{int(judged.sum())}' + (' judged' if stages is not None else '') + f' on at least {share:.0%} of '
                f'the channels voting, proposed as bad {np.flatnonzero(proposed).tolist()}{by_stage}')
    return result(proposed)


def ied_epochs(epochs, ieds, share, margin=0.0):
    """(proposed, touched, ied_share): the epochs holding an IED on at least `share`
    (cfg.bad_epochs_ied_share) of their channels.

    The IEDs are those of the bipolar channels of `epochs` (`ieds`: {channel: times},
    ied_detection.bipolar_ieds), detected on the continuous bipolar signal of the run. A channel
    holds one in an epoch when it falls between the start and the end of the epoch, widened by
    `margin` seconds on each side (cfg.bad_epochs_ied_margin). The times of the IEDs and of the
    epochs are both counted from the start of the recording.

    `touched` is a boolean (n_epochs, n_channels), `ied_share` the share of the channels touched in
    each epoch. Nothing is proposed when `share` is None, or `ieds` is None (not detected; ied_share
    NaN then).
    """
    sfreq = epochs.info['sfreq']
    return ied_windows(epochs.ch_names, epochs.events[:, 0] / sfreq + epochs.tmin,
                       epochs.events[:, 0] / sfreq + epochs.tmax, ieds, share, margin)


def ied_windows(ch_names, starts, stops, ieds, share, margin=0.0, quiet=False):
    """ied_epochs for any windows: the bipolar channels `ch_names`, the IEDs of each (`ieds`), and
    the start and stop of each window in s from the start of the recording - the epochs of a task,
    or the windows of 1 s of the 30 s epochs of a night (night_quality.night_ied). `quiet`: the
    windows found not logged (night_ied sums them up per epoch)."""
    starts, stops = np.asarray(starts, float), np.asarray(stops, float)
    n, n_ch = len(starts), len(ch_names)
    nothing = (np.zeros(n, bool), np.zeros((n, n_ch), bool), np.full(n, np.nan))
    if share is None:
        logger.info('cfg.bad_epochs_ied_share = None: no epoch proposed for its IEDs')
        return nothing
    if not 0 < share <= 1:
        raise ValueError(f'cfg.bad_epochs_ied_share = {share!r}: expected a share of the channels, '
                         f'above 0 and at most 1 (0.1: a tenth of them), or None')
    if margin < 0:
        raise ValueError(f'cfg.bad_epochs_ied_margin = {margin!r}: expected seconds, 0 or more')
    if ieds is None:
        logger.warning('No IED detected for this run: no epoch proposed for its IEDs')
        return nothing
    starts, stops = starts - margin, stops + margin
    touched = np.zeros((n, n_ch), bool)
    for j, ch in enumerate(ch_names):
        times = ieds.get(ch)
        if times is not None:
            touched[:, j] = (np.searchsorted(times, stops, 'right')
                             > np.searchsorted(times, starts, 'left'))
    ied_share = touched.mean(axis=1)
    proposed = ied_share >= share
    if quiet:
        return proposed, touched, ied_share
    widened = f' +/- {margin:g} s' if margin else ''
    logger.info(f'IEDs (in the window of the epoch{widened}): '
                f'{int(touched.any(axis=1).sum())} of {n} epochs hold one on at least one channel; '
                f'{int(proposed.sum())} on at least {share:.0%} of the channels, proposed as bad '
                f'{np.flatnonzero(proposed).tolist()}')
    return proposed, touched, ied_share


def proposal_reasons(artefact, ied):
    """Why each epoch was proposed: 'artefact', 'ied', 'artefact + ied', or ''."""
    return np.array([' + '.join(why for why, flag in (('artefact', a), ('ied', i)) if flag)
                     for a, i in zip(artefact, ied)], dtype=object)


def _channel_electrode(ch_name):
    """The electrode of a bipolar channel, that of its first contact: A01-A02 -> A."""
    return electrode_of(str(ch_name).split('-')[0])


def ied_concentration(ch_names, touched, part=0.8):
    """How few electrodes hold `part` of the IEDs found in the epochs: (electrodes, n_electrodes),
    the electrodes from the most touched down, until together they hold `part` of the
    (epoch, channel) pairs holding an IED (ied_epochs' `touched`); ([], n_electrodes) when none.

    Few electrodes for most of them: a focus, discharging on its own shafts. Nearly every electrode
    at once: rather an artefact, or a discharge on the reference that the detector counts everywhere.

    >>> import numpy as np
    >>> touched = np.zeros((4, 3), bool); touched[:, 0] = True; touched[0, 2] = True
    >>> ied_concentration(['A01-A02', 'A02-A03', 'B01-B02'], touched)
    (['A'], 2)
    """
    electrodes = [_channel_electrode(ch) for ch in ch_names]
    names = list(dict.fromkeys(electrodes))
    counts = pd.Series(touched.sum(axis=0), index=electrodes).groupby(level=0).sum()
    total = counts.sum()
    if total == 0:
        return [], len(names)
    counts = counts.sort_values(ascending=False)
    n = int(np.searchsorted(np.cumsum(counts.to_numpy()), part * total) + 1)
    return list(counts.index[:n]), len(names)
