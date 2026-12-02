"""
From the two scorings to one hypnogram: the artefacts of the scalp EEG, the agreement of the two
methods, the stage kept.

    window_std          the standard deviation of the scalp EEG in each window of each epoch
    artefact_index      per epoch, how far its noisiest window is from the windows of its stage
    combine_stages             the columns of step04 of the MATLAB pipeline: YASA without its artefacts,
                        corrected by SleepSEEG, the stages both agree on (N2 and N3 apart or together)
    final_stage         the stage kept, by the method chosen: 'both', 'sleepseeg', 'yasa' or 'expert'
    confusion_matrix, cohen_kappa   the agreement of two scorings
    epoch_window_std    the same for many channels at once, the epochs one after the other
    epochs_window_std   the same for epochs of any length, anywhere (an expert's)
    stability_index     per epoch, how far the sEEG is from its usual level in that stage (the median
                        over the channels)
    stable_wake          the most stable stretch of wake of a night: a baseline period to suggest

The artefact index (step03 of the MATLAB pipeline): the EEG YASA scores, low-passed at 40 Hz, is cut
into non-overlapping windows (5 s) in each epoch; log10 of the standard deviation of each window is
z-scored over the windows of the epochs YASA put in the same stage, and an epoch's index is its
largest |z|. Above a threshold (3), YASA's stage of that epoch is not trusted.

The stability index of the sEEG, the same on each bipolar channel of SleepSEEG - its windows z-scored
within the stage kept, channel by channel -, an epoch's index the MEDIAN over the channels of its
largest |z|: what moves many channels at once (a movement, the muscles) raises it, not one epileptic
or noisy contact. The most stable wake, the baseline period suggested, is where it is lowest.

Stages are coded as seegma.sleep.sleepseeg.STAGES (0 wake, 1 N1, 2 N2, 3 N3, 4 REM); -1 is an epoch
with no stage - an artefact, or no agreement -, NaN an epoch a method did not score.

Provenance: seeg_automaticsleepscoring/matlabScripts/step03_automatic_scoring.m (artefacts) and
step04_plot_sleepStages.m (J.-B. Eichenlaub, F. Boscher). An epoch with a flat window (standard
deviation 0) gets an infinite index - an artefact - where MATLAB's mean would have been -Inf.
"""
import numpy as np

from .sleepseeg import EPOCH_SEC, STAGES

__all__ = ["SCORING_METHODS", "UNSCORED_LABELS", "window_std", "artefact_index", "combine_stages", "final_stage", "confusion_matrix",
           "cohen_kappa", "epoch_window_std", "epochs_window_std", "stability_index", "stable_wake"]

# The scorings the hypnogram may keep
SCORING_METHODS = ("both", "sleepseeg", "yasa", "expert")
# final_stage's labels for an epoch without a stage
UNSCORED_LABELS = {"disagreement": "the two methods disagree", "artefact": "the scalp EEG is too noisy for YASA",
          "unscored": "no method scored it"}


def window_std(signal, sfreq, starts, window_sec=5.0):
    """(n_epochs, n_windows): the standard deviation (n - 1) of `signal` in each non-overlapping
    window of `window_sec` of each epoch of EPOCH_SEC starting at the samples `starts`; NaN for an
    epoch past the end of the signal. EPOCH_SEC must hold a whole number of windows.

    >>> import numpy as np
    >>> from seegma.sleep.hypnogram import window_std
    >>> window_std(np.arange(600.), 10, [0, 300, 550]).shape
    (3, 6)
    """
    n_windows = EPOCH_SEC / window_sec
    if n_windows != int(n_windows):
        raise ValueError(f"windows of {window_sec} s: {EPOCH_SEC} s must hold a whole number of them")
    n_windows, epoch, window = int(n_windows), int(round(EPOCH_SEC * sfreq)), int(round(window_sec * sfreq))
    out = np.full((len(starts), n_windows), np.nan)
    for i, start in enumerate(starts):
        segment = signal[int(start):int(start) + epoch]
        if segment.shape[0] == epoch:
            out[i] = segment[:n_windows * window].reshape(n_windows, window).std(axis=1, ddof=1)
    return out


def artefact_index(stds, stages):
    """Per epoch, the largest |z| of its windows, log10 of their standard deviation (`stds`, from
    window_std) z-scored over the windows of every epoch of the same stage of `stages` (YASA's);
    NaN for an epoch without a stage or a standard deviation, inf for one with a flat window.

    >>> import numpy as np
    >>> from seegma.sleep import artefact_index
    >>> stds = np.exp(np.random.default_rng(0).normal(0, 0.1, (20, 6)))   # 20 epochs, the SD of their six windows of 5 s
    >>> stds[7, 2] *= 20                                        # one window of epoch 7 twenty times louder
    >>> index = artefact_index(stds, [2] * 20)                   # every epoch in N2
    >>> int(np.argmax(index)), bool(index[7] > 3), bool(np.delete(index, 7).max() < 3)
    (7, True, True)
    """
    stds = np.asarray(stds, dtype=float)
    stages = np.asarray(stages, dtype=float)
    out = np.full(stds.shape[0], np.nan)
    with np.errstate(divide="ignore"):
        logs = np.log10(stds)
    for stage in STAGES:
        rows = np.flatnonzero(stages == stage)
        if not rows.size:
            continue
        values = logs[rows]
        finite = values[np.isfinite(values)]
        if finite.size < 2:
            continue
        z = (values - finite.mean()) / finite.std(ddof=1)
        with np.errstate(invalid="ignore"):
            out[rows] = np.max(np.abs(z), axis=1)
        out[rows[np.any(np.isneginf(values), axis=1)]] = np.inf
    return out


def combine_stages(stage_seeg, stage_psg, index, threshold):
    """The columns step04 of the MATLAB pipeline adds, as a dict of arrays:

        stage_PSG_rej        YASA's stage, -1 where the scalp EEG is an artefact (index > threshold)
        stage_PSG_corrected  YASA's stage, SleepSEEG's where the scalp EEG is an artefact
        stage_final          the stage both give (YASA corrected), -1 where they differ
        stage_final_N2N3     the same, N2 and N3 counted as one (2)

    `stage_seeg`, `stage_psg`: the stages of SleepSEEG and YASA; `index`: artefact_index. An epoch
    YASA did not score (NaN: no scalp EEG, or past the end of its epochs) stays NaN in every column -
    unscored, where MATLAB's step04 wrote -1, no agreement.

    >>> from seegma.sleep.hypnogram import combine_stages
    >>> c = combine_stages([0, 2, 3, 4], [0, 3, 3, 1], [0.5, 0.5, 0.5, 4.0], 3)
    >>> c['stage_PSG_rej'].tolist(), c['stage_final'].tolist(), c['stage_final_N2N3'].tolist()
    ([0.0, 3.0, 3.0, -1.0], [0.0, -1.0, 3.0, 4.0], [0.0, 2.0, 2.0, 4.0])
    """
    seeg = np.asarray(stage_seeg, dtype=float)
    psg = np.asarray(stage_psg, dtype=float)
    with np.errstate(invalid="ignore"):
        artefact = np.asarray(index, dtype=float) > threshold
    rejected = np.where(artefact, -1.0, psg)
    corrected = np.where(artefact, seeg, psg)
    unscored = np.isnan(seeg) | np.isnan(corrected)
    final = np.where(unscored, np.nan, np.where(seeg == corrected, seeg, -1.0))
    seeg23, corrected23 = np.where(seeg == 3, 2.0, seeg), np.where(corrected == 3, 2.0, corrected)
    final23 = np.where(unscored, np.nan, np.where(seeg23 == corrected23, seeg23, -1.0))
    return {"stage_PSG_rej": rejected, "stage_PSG_corrected": corrected, "stage_final": final,
            "stage_final_N2N3": final23}


def final_stage(method, stage_seeg, stage_psg_rej=None, stage_final=None, stage_expert=None):
    """The stage kept for each epoch, by `method` (SCORING_METHODS), as text: wake, N1, N2, N3, REM - or,
    for an epoch without one, 'disagreement' ('both': the methods differ), 'artefact' ('yasa': the
    scalp EEG too noisy) or 'unscored'. 'both' reads stage_final, 'sleepseeg' stage_seeg, 'yasa'
    stage_psg_rej (combine_stages), 'expert' stage_expert (an expert's scoring, seegma.sleep.read_expert: -1
    or NaN, an epoch it did not score).

    >>> from seegma.sleep.hypnogram import final_stage
    >>> final_stage('both', [0, 2, 3], stage_final=[0, -1, 3]).tolist()
    ['wake', 'disagreement', 'N3']
    """
    if method not in SCORING_METHODS:
        raise ValueError(f"scoring method {method!r}: expected one of {SCORING_METHODS}")
    source = {"both": stage_final, "sleepseeg": stage_seeg, "yasa": stage_psg_rej, "expert": stage_expert}[method]
    if source is None:
        raise ValueError(f"method {method!r}: its stages were not given")
    none = {"both": "disagreement", "yasa": "artefact", "sleepseeg": "unscored", "expert": "unscored"}[method]
    labels = []
    for value in np.asarray(source, dtype=float):
        if np.isnan(value):
            labels.append("unscored")
        elif value < 0:
            labels.append(none)
        else:
            labels.append(STAGES[int(value)])
    return np.array(labels, dtype=object)


def confusion_matrix(rows, columns, order):
    """(len(order), len(order)) counts of the epochs with label order[i] in `rows` and order[j] in
    `columns`; the labels outside `order` left out.

    >>> from seegma.sleep import confusion_matrix
    >>> seeg = [0, 0, 2, 2, 2, 3, 4, -1]
    >>> yasa = [0, 1, 2, 2, 3, 3, 4, 2]
    >>> confusion_matrix(seeg, yasa, [0, 1, 2, 3, 4]).tolist()  # rows: the first scoring; the epoch without a stage (-1) is left out
    [[1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 2, 1, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]
    """
    index = {label: i for i, label in enumerate(order)}
    out = np.zeros((len(order), len(order)), dtype=int)
    for a, b in zip(rows, columns):
        if a in index and b in index:
            out[index[a], index[b]] += 1
    return out


def cohen_kappa(counts):
    """Cohen's kappa of a confusion matrix (confusion_matrix): the agreement beyond chance; NaN when empty.

    >>> import numpy as np
    >>> from seegma.sleep.hypnogram import cohen_kappa
    >>> round(cohen_kappa(np.array([[20, 5], [10, 15]])), 2)
    0.4
    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if not total:
        return float("nan")
    observed = np.trace(counts) / total
    expected = np.sum(counts.sum(axis=0) * counts.sum(axis=1)) / total ** 2
    return float((observed - expected) / (1 - expected)) if expected < 1 else float("nan")


def epoch_window_std(signals, sfreq, start, n_epochs, window_sec=5.0):
    """(n_channels, n_epochs, n_windows): the standard deviation (n - 1) of each non-overlapping
    window of `window_sec` of each epoch of EPOCH_SEC of `signals` (n_channels, n_times), the epochs
    one after the other from the sample `start`; NaN for an epoch past the end of the signals.

    >>> import numpy as np
    >>> from seegma.sleep.hypnogram import epoch_window_std
    >>> epoch_window_std(np.ones((3, 1000)), 10, 0, 4).shape
    (3, 4, 6)
    """
    n_windows = EPOCH_SEC / window_sec
    if n_windows != int(n_windows):
        raise ValueError(f"windows of {window_sec} s: {EPOCH_SEC} s must hold a whole number of them")
    n_windows, epoch, window = int(n_windows), int(round(EPOCH_SEC * sfreq)), int(round(window_sec * sfreq))
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    out = np.full((signals.shape[0], int(n_epochs), n_windows), np.nan)
    whole = max(0, min(int(n_epochs), (signals.shape[1] - int(start)) // epoch))
    if whole:
        cut = signals[:, int(start):int(start) + whole * epoch].reshape(signals.shape[0], whole, epoch)
        cut = cut[:, :, :n_windows * window].reshape(signals.shape[0], whole, n_windows, window)
        out[:, :whole] = cut.std(axis=-1, ddof=1)
    return out


def epochs_window_std(signals, sfreq, starts, lengths, window_sec=5.0):
    """(n_channels, n_epochs, n_windows): epoch_window_std for epochs of any length, anywhere - an
    expert's: the epoch i from the sample `starts[i]`, `lengths[i]` s long, holding as many whole
    windows of `window_sec` as fit (n_windows those of the longest epoch, NaN beyond an epoch's own);
    NaN for an epoch past the end of the signals.

    >>> import numpy as np
    >>> from seegma.sleep.hypnogram import epochs_window_std
    >>> stds = epochs_window_std(np.random.default_rng(0).standard_normal((2, 1000)), 10, [0, 300, 990], [30, 20, 30])
    >>> stds.shape, int(np.isfinite(stds[0, 1]).sum()), bool(np.isnan(stds[0, 2]).all())
    ((2, 3, 6), 4, True)
    """
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    window = int(round(window_sec * sfreq))
    counts = [int(float(length) // window_sec + 1e-9) for length in lengths]
    out = np.full((signals.shape[0], len(counts), max(counts, default=0)), np.nan)
    for i, (start, n_windows) in enumerate(zip(starts, counts)):
        start = int(start)
        if n_windows < 1 or start < 0 or start + n_windows * window > signals.shape[1]:
            continue
        cut = signals[:, start:start + n_windows * window].reshape(signals.shape[0], n_windows, window)
        out[:, i, :n_windows] = cut.std(axis=-1, ddof=1)
    return out


def stability_index(stds, stages):
    """Per epoch, how far the sEEG is from its usual level in its stage: on each channel, log10 of
    the standard deviation of each window (`stds`, (n_channels, n_epochs, n_windows), from
    epoch_window_std) z-scored over the windows of the epochs of the same stage (`stages`, one label
    or code per epoch), the largest |z| of the epoch; then the median over the channels. A flat
    window counts as infinite on its channel; NaN where no channel gives a value.

    >>> import numpy as np
    >>> from seegma.sleep.hypnogram import stability_index
    >>> stds = np.exp(np.random.default_rng(0).standard_normal((5, 20, 6)) * .1)
    >>> stds[:, 3] *= 10                      # every channel moves at once
    >>> index = stability_index(stds, ['wake'] * 20)
    >>> int(np.argmax(index)), bool(index[3] > 3 > np.median(index))
    (3, True)
    """
    import warnings

    stds = np.asarray(stds, dtype=float)
    stages = np.asarray(stages, dtype=object)
    with np.errstate(divide="ignore"):
        logs = np.log10(stds)
    per_channel = np.full(stds.shape[:2], np.nan)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for stage in {s for s in stages if not (s is None or (isinstance(s, float) and np.isnan(s)))}:
            rows = np.flatnonzero(stages == stage)
            values = logs[:, rows]
            finite = np.where(np.isfinite(values), values, np.nan)
            mean = np.nanmean(finite, axis=(1, 2))[:, None, None]
            sd = np.nanstd(finite, axis=(1, 2), ddof=1)[:, None, None]
            z = np.abs((values - mean) / sd)
            z[np.isneginf(values)] = np.inf
            per_channel[:, rows] = np.nanmax(z, axis=2)
        per_channel[~np.isfinite(per_channel) & ~np.isposinf(per_channel)] = np.nan
        return np.nanmedian(per_channel, axis=0)


def stable_wake(is_wake, run, onset, index, prob, n_epochs=None, sure=None, duration=None, seconds=None,
                latest=False):
    """(first, last): the rows of the most stable `n_epochs` consecutive epochs of wake, or None when the
    night has no such stretch. A stretch is in one run, each epoch starting where the one before ends
    (`run`, `onset` in s, `duration` in s per epoch - EPOCH_SEC when not given), every epoch wake
    (`is_wake`); with `seconds` instead of `n_epochs`, the fewest epochs from the first that last that
    long (an expert's epochs, of any length). The most stable: the fewest epochs not `sure` (when given:
    wake beyond doubt - both methods saying so), then the lowest mean `index` (stability_index), then
    the highest mean `prob` (the probability of wake); NaNs are left out of the means. Of stretches
    equal on all of these, the first - the last with `latest` (the closest to what follows: the
    stretch just before sleep, when no stability tells them apart).

    >>> from seegma.sleep.hypnogram import stable_wake
    >>> wake = [True] * 6
    >>> stable_wake(wake, ['01'] * 6, [0, 30, 60, 90, 120, 150], [2, 2, 1, .5, .5, 3.5], [.9] * 6, 2)
    (3, 4)
    >>> stable_wake(wake, ['01'] * 6, [0, 30, 60, 90, 120, 150], [2, 2, 1, .5, .5, 3.5], [.9] * 6, 2,
    ...            sure=[True, True, True, False, True, True])
    (1, 2)
    >>> stable_wake(wake, ['01'] * 6, [0, 20, 40, 60, 80, 100], [2, 2, 1, .5, .5, 3.5], [.9] * 6,
    ...            duration=[20] * 6, seconds=40)
    (3, 4)
    >>> stable_wake(wake, ['01'] * 6, [0, 30, 60, 90, 120, 150], [float('nan')] * 6, [float('nan')] * 6, 2,
    ...            latest=True)
    (4, 5)
    """
    is_wake = np.asarray(is_wake, dtype=bool)
    run, onset = np.asarray(run), np.asarray(onset, dtype=float)
    index, prob = np.asarray(index, dtype=float), np.asarray(prob, dtype=float)
    doubtful = np.zeros(len(is_wake), int) if sure is None else (~np.asarray(sure, dtype=bool)).astype(int)
    duration = np.full(len(is_wake), float(EPOCH_SEC)) if duration is None else np.asarray(duration, dtype=float)
    seconds = float(seconds) if seconds is not None else int(n_epochs) * float(EPOCH_SEC)
    if seconds <= 0 or not len(is_wake):
        return None
    follows = (run[1:] == run[:-1]) & np.isclose(onset[1:], onset[:-1] + duration[:-1])

    def mean(values, empty):
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else empty

    best, best_key = None, None
    for first in range(len(is_wake)):
        last, total = first, duration[first]
        while total < seconds - 1e-6 and last + 1 < len(is_wake) and follows[last]:
            last += 1
            total += duration[last]
        if total < seconds - 1e-6 or not is_wake[first:last + 1].all():
            continue
        key = (int(doubtful[first:last + 1].sum()), mean(index[first:last + 1], np.inf),
               -mean(prob[first:last + 1], 0.0))
        if best_key is None or key < best_key or (latest and key == best_key):
            best, best_key = (first, last), key
    return best
