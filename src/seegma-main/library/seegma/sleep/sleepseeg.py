"""
SleepSEEG: the sleep stage of each 30 s epoch of a night, from the intracranial contacts.

    sleepseeg_pairs     the bipolar channels SleepSEEG forms: each contact with the next one of its
                        electrode, numbers n-1 and n - never across a missing contact
    epoch_start         where the first epoch starts, by the rule asked: a number of seconds into the
                        recording (0, the default: its first sample, the grid of a scoring made on
                        the recording itself), 1.25 s in ('run'), or SleepSEEG's (first_epoch,
                        'sleepseeg')
    first_epoch         SleepSEEG's own rule, opt-in: at the next :29 or :59 s of the clock
                        (for compatibility with Stellate)
    count_epochs        how many whole epochs a recording holds from there
    epoch_features      the 24 features of every epoch of every bipolar channel of one recording
    score_night         the stage and confidence of every epoch, from the features of the whole
                        night: normalised per channel, each channel assigned to a cluster, scored
                        by its trees, the channels averaged

The night may come in several recordings: epoch_features is called on each, and score_night on all
their epochs at once - the features are normalised over the night, so one recording of it is not
enough. The stages are coded as the pipeline's tables write them (STAGES): 0 wake, 1 N1, 2 N2, 3 N3,
4 REM; SleepSEEG itself counts 1-5 for R, W, N1, N2, N3 (SLEEPSEEG_CODES).

What SleepSEEG does to a recording, kept here sample for sample (SleepSEEG_EDFHeader.m, v2.2):

    - the first epoch starts at the next :29 or :59 s of the recording's clock - for compatibility
      with Stellate -, so that the epochs of several recordings fall on one grid; every epoch lasts
      30 s, and a recording ends with its last whole one (plus 1.25 s);
    - an epoch is scored on 32 s around it, from 1 s before to 1 s after, brought to 256 Hz,
      demeaned: 8192 samples (compute_features);
    - the features of each channel are cleaned of their outliers (2.5 interquartile ranges from the
      quartiles, after their 10-epoch moving mean is removed), smoothed (3 epochs), z-scored over the
      night; each channel is assigned to the nearest of 20 clusters, whose trees score its epochs;
      the posteriors of the channels are averaged, epoch by epoch.

The pipeline keeps that grid only when asked (epoch_start 'sleepseeg', to compare with the MATLAB
pipeline or with a scoring made on it); by default its first epoch starts with the recording (0), the
first window being padded with the mirror of the 1.25 s of signal it lacks before it ('run' starts
1.25 s in instead, where the window has it). The grid changes nothing to how a later epoch is scored.

What it does NOT do here: read the EDF itself, or ask which bipolar channels to use. The pipeline
gives the signal (its good contacts, already cleaned), and every pair formable from them is used -
the default of version 'BEA', blind to epileptic activity, which needs no channel to be left out.

Provenance: seeg_automaticsleepscoring/pythonScripts/scoring/sleepseeg/sleepseeg.py, port of
SleepSEEG v2.2 (N. von Ellenrieder, McGill, 2025): the reading of the EDF records replaced by arrays;
the montage over electrode names read by seegma.naming when a naming convention is given; the
normalisation skipped, as in MATLAB, for a feature with no non-zero value (any() ignores NaN).

Licence: adapted from SleepSEEG v2.2, (c) Nicolás von Ellenrieder, McGill University, 2025
(https://doi.org/10.5281/zenodo.15065944), distributed under CC BY 4.0. This file stays under that
licence, not the MIT licence of seegma (licenses/sleepseeg-CC-BY-4.0.txt).
"""
import logging
import warnings

import numpy as np

from .features import SUPPORTED_RATES, change_sampling_rate, compute_features
from .model import SleepSEEGModel

__all__ = ["STAGES", "SLEEPSEEG_CODES", "EPOCH_SEC", "N_FEATURES", "MARGIN_SEC", "EPOCH_STARTS",
           "sleepseeg_pairs", "epoch_start", "is_epoch_offset", "first_epoch", "count_epochs", "epoch_features",
           "score_night"]

logger = logging.getLogger(__name__)

EPOCH_SEC = 30
# The signal an epoch needs before and after it: its window starts 1.25 s before it (epoch_features)
MARGIN_SEC = 1.25
# The named rules the first epoch of a recording can start by (epoch_start); a number of seconds is one too
EPOCH_STARTS = ("run", "sleepseeg")
N_FEATURES = 24
# The stages as the tables of the pipeline code them
STAGES = {0: "wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
# SleepSEEG's own codes (1-5: R, W, N1, N2, N3) -> STAGES
SLEEPSEEG_CODES = {1: 4, 2: 0, 3: 1, 4: 2, 5: 3}


# ======================================================================
# The bipolar channels
# ======================================================================

def _contact(name):
    """(electrode, number) as SleepSEEG reads a channel name: the part after its first space, its
    last one or two digits the number - (name, None) without one."""
    name = str(name).strip()
    if " " in name:
        name = name[name.index(" ") + 1:]
    if not name or not name[-1].isdigit():
        return name, None
    if len(name) > 1 and name[-2].isdigit():
        return name[:-2], int(name[-2:])
    return name[:-1], int(name[-1])


def sleepseeg_pairs(ch_names, convention=None):
    """(anodes, cathodes): the bipolar channels SleepSEEG forms from the contacts `ch_names` - each
    contact n-1 with the contact n of the SAME electrode, electrode by electrode in their order of
    appearance. A missing contact (a bad one, left out) is never bridged: SleepSEEG's trees were
    trained on neighbouring contacts only.

    `convention`: the naming of seegma.naming (cfg.channel_naming) the electrode and number are read
    with, so that op01 / o'1 are one electrode; None, SleepSEEG's own reading (the last one or two
    digits).

    >>> from seegma.sleep.sleepseeg import sleepseeg_pairs
    >>> sleepseeg_pairs(['A1', 'A2', 'A3', 'A5', 'A6', 'B1', 'B2', 'Cz'])
    (['A1', 'A2', 'A5', 'B1'], ['A2', 'A3', 'A6', 'B2'])
    """
    if convention is None:
        keys = [_contact(name) for name in ch_names]
    else:
        from ..naming import electrode_key
        keys = [electrode_key(name, convention) or (name, None) for name in ch_names]
    by_contact = {}
    electrodes = []
    for name, (electrode, number) in zip(ch_names, keys):
        if number is None:
            continue
        if electrode not in electrodes:
            electrodes.append(electrode)
        by_contact.setdefault((electrode, number), name)   # the first, as MATLAB's find(..., 1)
    anodes, cathodes = [], []
    for electrode in electrodes:
        numbers = sorted(n for e, n in by_contact if e == electrode)
        for number in numbers:
            if (electrode, number + 1) in by_contact:
                anodes.append(by_contact[(electrode, number)])
                cathodes.append(by_contact[(electrode, number + 1)])
    return anodes, cathodes


# ======================================================================
# The epochs of a recording
# ======================================================================

def epoch_start(start_second, sfreq, rule=0):
    """The sample the first epoch of a recording starts at, from its first one.

    rule 0 (default)  the first sample: the epochs follow the recording, not the clock, and fall on
                      the grid of a scoring made on the recording itself, as an expert's
         'run'        MARGIN_SEC (1.25 s) in: the first moment SleepSEEG's window has the signal it
                      needs before the epoch. The epochs follow the recording, not the clock
         'sleepseeg'  SleepSEEG's own rule (first_epoch): the next :29 or :59 s of the clock, at
                      least 1.25 s in - the grid of the MATLAB pipeline
         a number     that many seconds in (0 or more). Before MARGIN_SEC, the window of the first
                      epoch lacks signal: epoch_features pads it (pad=True)
    `start_second`: the second of the minute the recording starts at (with its fraction); only
    'sleepseeg' reads it.

    >>> from seegma.sleep.sleepseeg import epoch_start
    >>> epoch_start(10, 256), epoch_start(10, 256, 'sleepseeg'), epoch_start(10, 256, 'run')
    (0, 4864, 320)
    """
    if rule == "run":
        return int(np.ceil(MARGIN_SEC * sfreq))
    if rule == "sleepseeg":
        return first_epoch(start_second, sfreq)[0]
    if is_epoch_offset(rule):
        return int(round(float(rule) * sfreq))
    raise ValueError(f"epoch start {rule!r}: expected one of {EPOCH_STARTS} or a number of seconds (0 or more)")


def is_epoch_offset(rule):
    """Whether `rule` is a number of seconds epoch_start takes: a finite number, 0 or more (a bool is not one).

    >>> from seegma.sleep.sleepseeg import is_epoch_offset
    >>> is_epoch_offset(0), is_epoch_offset(1.25), is_epoch_offset(-1), is_epoch_offset(True), is_epoch_offset('0')
    (True, True, False, False, False)
    """
    return (isinstance(rule, (int, float, np.integer, np.floating)) and not isinstance(rule, (bool, np.bool_))
            and bool(np.isfinite(rule)) and rule >= 0)


def first_epoch(start_second, sfreq):
    """(sample, second): where the first epoch of a recording starts by SleepSEEG's rule, in samples
    from its first one, and the second of the minute it starts at (29 or 59). `start_second`: the
    second of the minute the recording starts at (with its fraction).

    SleepSEEG starts it at the next :29 or :59 at least 1.25 s away - the margin of its first
    window. Its code gives one reason, "compatibility with Stellate": Stellate Harmonie, EEG software
    used where SleepSEEG was developed (Montreal), cuts the night in 30 s epochs on the clock, and
    the grid presumably makes the epochs comparable one by one with the scorings made in it.
    It changes nothing to how an epoch is scored, and costs up to 31.25 s at the start of each
    recording (epoch_start 0 or 'run' does without it).

    >>> from seegma.sleep.sleepseeg import first_epoch
    >>> first_epoch(10, 256), first_epoch(28, 256), first_epoch(58, 256)
    ((4864, 29), (7936, 59), (7936, 29))
    """
    if start_second < 27.75:
        sample, second = sfreq * (29 - start_second), 29
    elif start_second < 57.75:
        sample, second = sfreq * (59 - start_second), 59
    else:
        sample, second = sfreq * (60 - start_second + 29), 29
    return int(round(sample)), second


def count_epochs(n_times, start, sfreq):
    """How many epochs of EPOCH_SEC SleepSEEG scores in `n_times` samples from sample `start`: the
    whole ones, the last only when 1.25 s are left after it (the margin of its window).

    >>> from seegma.sleep.sleepseeg import count_epochs
    >>> count_epochs(256 * 3600, 256 * 29, 256), count_epochs(256 * 3602, 256 * 29, 256)
    (118, 119)
    """
    ne = (n_times - start) / sfreq / EPOCH_SEC
    if ne % 1 < 1.25 / EPOCH_SEC:
        ne -= 0.05
    return max(int(np.floor(ne)), 0)


def epoch_features(bipolar, sfreq, start, n_epochs, pad=False):
    """The features of every epoch: (n_channels, n_epochs, 24).

    `bipolar` (n_channels, n_times): the bipolar channels of one recording (sleepseeg_pairs), in µV,
    sampled at `sfreq` (one of SUPPORTED_RATES: 256 needs no conversion); `start` and `n_epochs`
    from first_epoch and count_epochs. Epoch i is scored on the 32.5 s from 1.25 s before its start,
    brought to 256 Hz, its first 64 samples dropped, 8192 kept, demeaned - 1 s before to 31 s after.

    A first epoch starting less than 1.25 s in has no signal before it: with `pad` the recording is
    extended there by its own reflection (the first 1.25 s - `start`, mirrored about its first sample),
    for the first epoch's window only; without `pad`, that is an error. Every other epoch is scored
    on the signal around it, as ever.

    >>> import numpy as np
    >>> from seegma.sleep import count_epochs, epoch_features, epoch_start, score_night
    >>> sfreq = 256
    >>> bipolar = np.random.default_rng(0).normal(0, 30.0, (3, 10 * 60 * sfreq))    # 3 bipolar channels, 10 minutes, in µV
    >>> start = epoch_start(0, sfreq)                           # the first epoch, with the recording
    >>> n_epochs = count_epochs(bipolar.shape[1], start, sfreq)
    >>> features = epoch_features(bipolar, sfreq, start, n_epochs, pad=True)
    >>> start, n_epochs, features.shape                        # channels x epochs of 30 s x 24 features
    (0, 19, (3, 19, 24))
    >>> n_zero = count_epochs(bipolar.shape[1], 0, sfreq)       # a grid from sample 0: the first window is padded
    >>> n_zero, epoch_features(bipolar, sfreq, 0, n_zero, pad=True).shape
    (19, (3, 19, 24))
    """
    sfreq = int(round(sfreq))
    if sfreq not in SUPPORTED_RATES:
        raise ValueError(f"SleepSEEG takes {SUPPORTED_RATES} Hz, not {sfreq} Hz: resample first")
    bipolar = np.asarray(bipolar, dtype=np.float64)
    n_channels, n_times = bipolar.shape
    pre, length = int(round(1.25 * sfreq)), int(round(32.5 * sfreq))
    if start < pre:
        if not pad:
            raise ValueError(f"the first epoch starts {start} samples in: SleepSEEG needs {pre} before it "
                             f"(pad=True mirrors the start of the recording to give it)")
        bipolar = np.pad(bipolar, ((0, 0), (pre - start, 0)), mode="reflect")
        start = pre
    features = np.empty((n_channels, n_epochs, N_FEATURES))
    for i in range(n_epochs):
        a = start - pre + EPOCH_SEC * sfreq * i
        window = bipolar[:, a:a + length].T
        if window.shape[0] < length:
            raise ValueError(f"epoch {i + 1} of {n_epochs} ends after the recording ({n_times} samples)")
        window = change_sampling_rate(window, sfreq)[64:][:8192]
        window = window - window.mean(axis=0, keepdims=True)
        for c in range(n_channels):
            features[c, i] = compute_features(window[:, c])
    return features


# ======================================================================
# Scoring the night
# ======================================================================

def _movmean(a, k):
    """MATLAB's movmean(a, k), endpoints shrunk: (k-1)/2 on each side for an odd k, k/2 before and
    k/2 - 1 after for an even one."""
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    if n == 0:
        return a.copy()
    before, after = ((k - 1) // 2, (k - 1) // 2) if k % 2 else (k // 2, k // 2 - 1)
    cs = np.concatenate([[0.0], np.cumsum(a)])
    lo = np.maximum(np.arange(n) - before, 0)
    hi = np.minimum(np.arange(n) + after + 1, n)
    return (cs[hi] - cs[lo]) / (hi - lo)


def _round_half_away(x):
    return int(np.sign(x) * np.floor(np.abs(x) + 0.5))


def normalise_features(feature, night):
    """The features cleaned, smoothed and z-scored over the night, in place, and the coordinates of
    each channel among the clusters (n_channels, 24): the norm of its features' 10-epoch moving mean
    over their own norm. `feature` (n_channels, n_epochs, 24), `night` (n_epochs,) bool: the epochs
    of the night - the others (naps) are normalised by the night's statistics."""
    n_channels, _, n_feat = feature.shape
    feature[np.any(~np.isfinite(feature), axis=2), :] = np.nan
    featfeat = np.zeros((n_channels, n_feat))
    for c in range(n_channels):
        for k in range(n_feat):
            values = feature[c, :, k]
            missing = np.isnan(values)
            kept = values[~missing]
            outlier = missing.copy()
            if kept.size:
                kept = kept - _movmean(kept, 10)
                ordered = np.sort(kept)
                q1 = ordered[_round_half_away(0.25 * ordered.size) - 1]
                q3 = ordered[_round_half_away(0.75 * ordered.size) - 1]
                spread = q3 - q1
                outlier[~missing] = (kept < q1 - 2.5 * spread) | (kept > q3 + 2.5 * spread) | np.isnan(kept)
            values = feature[c, :, k].copy()
            values[outlier] = np.nan
            valid = ~np.isnan(values)
            values[valid] = _movmean(values[valid], 3)
            if np.any(values[valid] != 0):          # MATLAB's any(): NaN ignored
                on_night = values[night]
                values = (values - np.nanmean(on_night)) / np.nanstd(on_night, ddof=1)
            feature[c, :, k] = values
            on_night = values[night]
            on_night = on_night[~np.isnan(on_night)]
            if on_night.size:
                norm = np.linalg.norm(on_night)
                if norm:
                    featfeat[c, k] = np.linalg.norm(_movmean(on_night, 10)) / norm
    return featfeat


def _posteriors(feature, featfeat, model, per_channel=False):
    """(n_epochs, 7): per epoch, the posteriors averaged over the channels - the 4 classes of the
    first tree (R, W, N2, N3) normalised to sum 1, then the first column of each two-class tree.
    With `per_channel`, (mean, posterior): those of each channel too, (n_channels, n_epochs, 7)."""
    n_channels, n_epochs, n_feat = feature.shape
    clusters = model.assign_cluster(featfeat)
    posterior = np.full((n_channels, n_epochs, 7), np.nan)
    for g in range(model.n_clusters):
        members = np.flatnonzero(clusters == g)
        if not members.size:
            continue
        fe = feature[members].reshape(members.size * n_epochs, n_feat, order="F")
        scored = np.sum(np.isnan(fe), axis=1) != n_feat
        prob = np.full((fe.shape[0], 7), np.nan)
        if scored.any():
            rows = fe[scored]
            trees = model.models[g]
            prob[scored, 0:4] = trees[0].predict(rows)
            prob[scored, 4] = trees[1].predict(rows)[:, 0]
            prob[scored, 5] = trees[2].predict(rows)[:, 0]
            prob[scored, 6] = trees[3].predict(rows)[:, 0]
        posterior[members] = prob.reshape(members.size, n_epochs, 7, order="F")
    with warnings.catch_warnings():     # an epoch no channel scores (all NaN) is expected
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(posterior, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean[:, 0:4] = mean[:, 0:4] / mean[:, 0:4].sum(axis=1, keepdims=True)
    if per_channel:
        return mean, posterior
    return mean


def _decide(posterior):
    """SleepSEEG's stage (1-5) and confidence of each epoch from its posteriors (n_epochs, 7): the
    most probable of R, W, N2, N3 - W with confidence 0 when none is scored -, N1 instead when the
    two-class tree of that stage says so (R: 5th column, W: 6th, N2: 7th, below 0.5 - SleepSEEG.m tests
    sa==4 once the codes are shifted, N2; an epoch found N3 is never tested)."""
    four = posterior[:, 0:4]
    unscored = np.all(np.isnan(four), axis=1)
    stage = np.argmax(np.where(np.isnan(four), -np.inf, four), axis=1) + 1
    confidence = np.max(np.where(np.isnan(four), -np.inf, four), axis=1)
    stage[unscored] = 2
    confidence[unscored] = 0
    stage[stage > 2] += 1
    stage[(stage == 1) & (posterior[:, 4] < 0.5)] = 3
    stage[(stage == 2) & (posterior[:, 5] < 0.5)] = 3
    stage[(stage == 4) & (posterior[:, 6] < 0.5)] = 3
    return stage, confidence


def score_night(features, night=None, version="BEA", models_path=None, per_channel=False):
    """(stage, confidence, posterior) of every epoch of a night; with `per_channel`, a fourth: the
    stage each bipolar channel gives on its own (n_channels, n_epochs; NaN where it scored nothing),
    decided as the night is, from its own posteriors - what the average of the channels hides.

    `features` (n_channels, n_epochs, 24): those of every recording of the night (epoch_features),
    concatenated along the epochs - the same bipolar channels in every one. `night` (n_epochs,)
    bool: the epochs of the night, those the features are normalised over (None: all). `version`:
    'BEA' (blind to epileptic activity, all channels) or 'EEA' (to use when the channels with more
    than 1 IED a minute were left out). `models_path`: the exported models (None: those of seegma).

    stage: STAGES codes (0 wake, 1 N1, 2 N2, 3 N3, 4 REM); confidence: the posterior of the stage
    found among R, W, N2, N3 (above 0.5: confident; 0 when no channel scored the epoch); posterior
    (n_epochs, 7): what it was decided from (see _decide).

    >>> import numpy as np
    >>> from seegma.sleep import count_epochs, epoch_features, epoch_start, score_night
    >>> sfreq = 256
    >>> bipolar = np.random.default_rng(0).normal(0, 30.0, (3, 10 * 60 * sfreq))    # 3 bipolar channels, 10 minutes, in µV
    >>> start = epoch_start(0, sfreq)                           # the first epoch, with the recording
    >>> n_epochs = count_epochs(bipolar.shape[1], start, sfreq)
    >>> features = epoch_features(bipolar, sfreq, start, n_epochs, pad=True)
    >>> stage, confidence, posterior = score_night(features)
    >>> stage.shape, confidence.shape, posterior.shape
    ((19,), (19,), (19, 7))
    >>> bool(set(stage.tolist()) <= {0, 1, 2, 3, 4}), bool(((confidence >= 0) & (confidence <= 1)).all())   # noise in, some stage out: only the shapes mean something here
    (True, True)
    >>> score_night(features, per_channel=True)[3].shape    # the stage of each channel on its own
    (3, 19)
    """
    feature = np.array(features, dtype=np.float64)
    if feature.ndim != 3 or feature.shape[2] != N_FEATURES:
        raise ValueError(f"features of shape {feature.shape}: expected (n_channels, n_epochs, {N_FEATURES})")
    n_epochs = feature.shape[1]
    night = np.ones(n_epochs, bool) if night is None else np.asarray(night, bool)
    featfeat = normalise_features(feature, night)
    model = SleepSEEGModel.load(models_path, version)
    posterior, channels = _posteriors(feature, featfeat, model, per_channel=True)
    stage, confidence = _decide(posterior)
    codes = np.array([SLEEPSEEG_CODES[int(s)] for s in stage], dtype=int)
    logger.info(f"SleepSEEG ({version}): {n_epochs} epochs scored on {feature.shape[0]} bipolar "
                f"channels, {np.bincount(codes, minlength=5).tolist()} wake/N1/N2/N3/REM")
    if not per_channel:
        return codes, confidence, posterior
    own = np.full(channels.shape[:2], np.nan)
    for c, post in enumerate(channels):
        post = post.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            post[:, 0:4] = post[:, 0:4] / post[:, 0:4].sum(axis=1, keepdims=True)
        found, sure = _decide(post)
        scored = ~np.all(np.isnan(post[:, 0:4]), axis=1)
        own[c, scored] = [SLEEPSEEG_CODES[int(s)] for s in found[scored]]
    return codes, confidence, posterior, own
