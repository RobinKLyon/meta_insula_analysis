"""
Sleep graphoelements: spindles and slow waves (K-complexes among them), and whether stimuli evoke them.

    detect_spindles     YASA's spindle detector on one signal, restricted to some stages
    detect_slow_waves   YASA's slow-wave detector (a K-complex is a large isolated slow wave; YASA does
                        not tell them apart)
    stage_table         the table of step05_A for one scoring method (and one run): onset, duration and
                        the stage as a code, what the functions below read
    stage_of            the stage of each time, from the table of 30 s epochs of a run (step05_A)
    stage_intervals     the (start, end) of the epochs of some stages, merged
    event_density       events per minute of each stage
    peak_locked         the signal around each event's peak, for the average waveform
    events_after        for each onset, whether an event starts in a window relative to it
    sham_onsets         random onsets drawn inside allowed intervals (e.g. N2/N3), away from the real ones
    evoked_events       do the onsets evoke events? post against a matched pre-stimulus window (exact
                        McNemar), and against sham onsets drawn in the same stages

Times are in seconds from the first sample of the run, as in the stage table of step05_A
(`<session>_sleepstages.tsv`), which holds the stage of every scoring method as text: stage_table
turns the one you choose into the columns these functions read (onset, duration, stage). Stages are
coded as seegma.sleep.STAGES: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM; -1 unscored. Signals are in volts, as mne returns them.

The detectors are YASA's (part of the seegma environment). Their amplitude limits
are YASA's, set for scalp EEG in microvolts: on intracranial contacts, slow waves are often larger than
YASA's `amp_neg` / `amp_ptp` maxima and are then discarded. Pass the limits as keyword arguments, set
from the amplitudes of your own recordings, rather than relying on the defaults.

One patient, one test: `evoked_events` treats the stimuli of one recording as the observations. Across
patients, the patient is the unit: take each patient's post minus pre rate and test it with a sign
flip (seegma.stats.signflip_p).

Provenance: perithr_hug_sleep/analysis_final/06j_evoked_kc_spindles.py (event rate after stimuli, post vs
pre and sham) and 06m_graphoelement_supp.py (density per stage, peak-locked waveforms). Changed: sham
onsets are drawn inside the allowed stages (the source drew them uniformly between the first and last
onset, wake and REM included), away from the real onsets, and many sham sets give a permutation p
rather than one binomial test against a single sham rate; the channel choice (grid mean, a central
contact) is left to the caller.
"""
import logging
import warnings

import numpy as np
import pandas as pd

__all__ = ["stage_table", "detect_spindles", "detect_slow_waves", "stage_of", "stage_intervals", "event_density",
           "peak_locked", "events_after", "sham_onsets", "evoked_events"]

logger = logging.getLogger(__name__)


def stage_table(table, method="both", run=None):
    """The stages of one scoring method, as the functions of this module read them: a table with
    the columns run, onset, duration (s) and stage, the stage as a code of seegma.sleep.STAGES
    (0 wake, 1 N1, 2 N2, 3 N3, 4 REM) and -1 for an epoch without one.

    `table`: the table step05_A wrote (`<session>_sleepstages.tsv`), as a DataFrame or as its path.
    It holds the stage of every method as text (`stage_both`, `stage_sleepseeg`, `stage_yasa`, `stage_expert`:
    wake, N1, N2, N3, REM, or disagreement, artefact, unscored). `method`: 'both' (where SleepSEEG
    and YASA agree), 'sleepseeg', 'yasa' or 'expert' (the scoring of an expert given to step05_A) - choose
    it once, in the plan of the study. `run`: keep
    the epochs of that run only ('01', or 1), since onset is relative to the run; None keeps the
    night, to be split by run before any function taking times.

    >>> import pandas as pd
    >>> from seegma.sleep import stage_table
    >>> night = pd.DataFrame({'run': ['01', '01', '02', '02'], 'onset': [1.25, 31.25, 1.25, 31.25],
    ...                       'duration': 30.0, 'stage_both': ['wake', 'N2', 'disagreement', 'N3'],
    ...                       'stage_sleepseeg': ['wake', 'N2', 'N2', 'N3']})
    >>> stage_table(night)['stage'].tolist(), stage_table(night, 'sleepseeg', run=2)['stage'].tolist()
    ([0, 2, -1, 3], [2, 3])
    """
    from .hypnogram import SCORING_METHODS
    from .sleepseeg import STAGES

    if method not in SCORING_METHODS:
        raise ValueError(f"scoring method {method!r}: expected one of {SCORING_METHODS}")
    if not isinstance(table, pd.DataFrame):
        table = pd.read_csv(table, sep="\t", na_values=["n/a"], keep_default_na=False, dtype={"run": str})
    column = f"stage_{method}"
    if column not in table and "stage_sleepseeg" in table:
        raise ValueError(f"the table has no {column} column: it was written before step05_A knew that method. "
                         f"Score the night again (with cfg.sleep_expert_file for 'expert')")
    if column not in table:
        raise ValueError(f"the table has no {column} column: it holds {sorted(c for c in table if c.startswith('stage_'))}. "
                         f"A table written by step05_A before 2026-10-12 kept one method only: score the night again")
    if table[column].isna().all():
        raise ValueError(f"{column} is empty: step05_A did not score this night with that method (YASA did not "
                         f"run for 'both' and 'yasa', no expert's scoring was given for 'expert'). Choose "
                         f"method='sleepseeg', or run step05_A again with YASA or the expert's scoring")
    codes = {name: code for code, name in STAGES.items()}
    out = pd.DataFrame({"run": table["run"].astype(str).str.zfill(2) if "run" in table else "01",
                        "onset": table["onset"].to_numpy(float), "duration": table["duration"].to_numpy(float),
                        "stage": table[column].map(codes).fillna(-1).astype(int).to_numpy()})
    if run is not None:
        out = out[out["run"] == str(run).zfill(2)]
        if out.empty:
            raise ValueError(f"no epoch of run {str(run).zfill(2)!r}: the table holds {sorted(set(table['run'].astype(str)))}")
    return out.reset_index(drop=True)


def stage_of(times, table):
    """The stage of each time (s), from a table of epochs with columns onset, duration and stage; -1
    outside every epoch.

    >>> import pandas as pd
    >>> from seegma.sleep.events import stage_of
    >>> table = pd.DataFrame({'onset': [0.0, 30.0, 60.0], 'duration': 30.0, 'stage': [0, 2, 3]})
    >>> stage_of([5.0, 31.0, 89.9, 95.0], table).tolist()
    [0, 2, 3, -1]
    """
    times = np.asarray(times, float)
    onset = table["onset"].to_numpy(float)
    end = onset + table["duration"].to_numpy(float)
    stage = table["stage"].to_numpy(int)
    order = np.argsort(onset)
    onset, end, stage = onset[order], end[order], stage[order]
    i = np.searchsorted(onset, times, side="right") - 1
    out = np.full(times.shape, -1, int)
    ok = (i >= 0) & (times < end[np.clip(i, 0, None)])
    out[ok] = stage[i[ok]]
    return out


def stage_intervals(table, stages=(2, 3)):
    """(n, 2) array of the (start, end) of the epochs whose stage is in `stages`, adjacent epochs merged.

    >>> import pandas as pd
    >>> from seegma.sleep.events import stage_intervals
    >>> table = pd.DataFrame({'onset': [0.0, 30.0, 60.0, 90.0], 'duration': 30.0, 'stage': [2, 3, 4, 2]})
    >>> stage_intervals(table).tolist()
    [[0.0, 60.0], [90.0, 120.0]]
    """
    keep = table[table["stage"].isin(stages)].sort_values("onset")
    out = []
    for onset, duration in zip(keep["onset"].to_numpy(float), keep["duration"].to_numpy(float)):
        if out and onset <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], onset + duration)
        else:
            out.append([onset, onset + duration])
    return np.array(out, float).reshape(-1, 2)


def _hypnogram(n_samples, sfreq, table):
    if table is None:
        return None
    hyp = stage_of(np.arange(n_samples) / sfreq, table)
    hyp[hyp < 0] = -2                                          # YASA: -2 unscored
    return hyp


def _detect(kind, signal, sfreq, table, stages, **kwargs):
    try:
        import yasa
    except ImportError as err:                                 # pragma: no cover - depends on the env
        raise ImportError("the spindle and slow-wave detectors need YASA, part of the seegma environment") from err
    x = np.asarray(signal, float)
    if x.ndim != 1:
        raise ValueError(f"one signal at a time: got shape {x.shape} (average contacts beforehand)")
    hyp = _hypnogram(x.size, sfreq, table)
    detector = yasa.spindles_detect if kind == "spindle" else yasa.sw_detect
    if hyp is not None:
        kwargs.update(hypno=hyp, include=tuple(stages))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = detector(x * 1e6, sfreq, verbose=False, **kwargs)        # YASA works in uV
    peak = "Peak" if kind == "spindle" else "NegPeak"
    if found is None:
        logger.info(f"no {kind} detected")
        return pd.DataFrame(columns=["Start", "peak", "End", "Duration", "Stage"])
    events = found.summary().drop(columns=["Channel", "IdxChannel"], errors="ignore")
    events.insert(1, "peak", events[peak].to_numpy(float))
    if "Stage" not in events:
        events["Stage"] = -1
    logger.info(f"{len(events)} {kind}s detected")
    return events.reset_index(drop=True)


def detect_spindles(signal, sfreq, table=None, stages=(2, 3), **kwargs):
    """Spindles in one signal (V), by YASA's detector: a table with YASA's columns (Start, Peak, End,
    Duration, Amplitude in uV, Frequency...), `peak` (s) and the Stage of each.

    `table`: the stage table of the run (onset, duration, stage), to detect only in `stages`; None
    detects everywhere. `kwargs` go to ``yasa.spindles_detect`` (freq_sp, duration, thresh...).

    >>> import numpy as np
    >>> from seegma.sleep.events import detect_spindles
    >>> sf = 256; t = np.arange(120 * sf) / sf
    >>> x = np.random.default_rng(0).normal(0, 10e-6, t.size)
    >>> for s in range(10, 110, 20):                           # five 1-s bursts at 13 Hz
    ...     w = (t >= s) & (t < s + 1); x[w] += 40e-6 * np.sin(2 * np.pi * 13 * t[w]) * np.hanning(w.sum())
    >>> len(detect_spindles(x, sf))                            # doctest: +SKIP
    5
    """
    return _detect("spindle", signal, sfreq, table, stages, **kwargs)


def detect_slow_waves(signal, sfreq, table=None, stages=(2, 3), **kwargs):
    """Slow waves, K-complexes among them, in one signal (V), by YASA's detector: a table with YASA's
    columns (Start, NegPeak, End, PTP in uV, Frequency...), `peak` (the negative peak, s) and the Stage.

    YASA's amplitude limits are for scalp EEG (amp_neg up to 200 uV, amp_ptp up to 350 uV): pass
    `amp_neg`, `amp_pos` and `amp_ptp` set from your recording, or large intracranial slow waves are
    discarded. `table`, `stages`: as in detect_spindles.

    >>> import numpy as np
    >>> from seegma.sleep.events import detect_slow_waves
    >>> sf = 256; t = np.arange(120 * sf) / sf
    >>> x = np.random.default_rng(0).normal(0, 10e-6, t.size)
    >>> for s in range(10, 110, 20):                           # five slow waves, -120 uV
    ...     w = (t >= s) & (t < s + 1.25); x[w] -= 120e-6 * np.sin(2 * np.pi * 0.8 * (t[w] - s))
    >>> len(detect_slow_waves(x, sf))                          # doctest: +SKIP
    5
    """
    return _detect("slow wave", signal, sfreq, table, stages, **kwargs)


def event_density(events, table, stages=(0, 1, 2, 3, 4)):
    """Events per minute of each stage: the events whose `peak` falls in an epoch of that stage,
    divided by the minutes of that stage. A Series indexed by stage (NaN for a stage absent).

    >>> import pandas as pd
    >>> from seegma.sleep.events import event_density
    >>> table = pd.DataFrame({'onset': [0.0, 30.0, 60.0], 'duration': 30.0, 'stage': [0, 2, 2]})
    >>> events = pd.DataFrame({'peak': [40.0, 50.0, 70.0]})
    >>> event_density(events, table, stages=(0, 2)).tolist()
    [0.0, 3.0]
    """
    at = stage_of(events["peak"].to_numpy(float), table)
    out = {}
    for s in stages:
        minutes = table.loc[table["stage"] == s, "duration"].sum() / 60
        out[s] = np.sum(at == s) / minutes if minutes > 0 else np.nan
    return pd.Series(out, name="events_per_min")


def peak_locked(signal, sfreq, peaks, half=1.0):
    """(n_events, 2 * half * sfreq) the signal from `half` s before to `half` s after each peak, each
    minus its own mean; events too close to an edge are left out.

    >>> import numpy as np
    >>> from seegma.sleep.events import peak_locked
    >>> peak_locked(np.arange(100.0), 10, [1.0, 5.0, 9.8], half=0.5).shape    # 9.8 s: too close to the end
    (2, 10)
    """
    x = np.asarray(signal, float)
    n = int(round(half * sfreq))
    centre = np.round(np.asarray(peaks, float) * sfreq).astype(int)
    centre = centre[(centre - n >= 0) & (centre + n <= x.size)]
    if centre.size == 0:
        return np.empty((0, 2 * n))
    w = np.stack([x[c - n:c + n] for c in centre])
    return w - w.mean(axis=1, keepdims=True)


def events_after(starts, onsets, window):
    """For each onset, whether at least one event starts in [onset + window[0], onset + window[1]).

    >>> from seegma.sleep.events import events_after
    >>> events_after([10.5, 30.2], [10.0, 20.0, 30.0], (0.3, 1.3)).tolist()
    [True, False, False]
    """
    starts = np.sort(np.asarray(starts, float))
    onsets = np.asarray(onsets, float)
    if starts.size == 0:
        return np.zeros(onsets.shape, bool)
    lo = np.searchsorted(starts, onsets + window[0], side="left")
    hi = np.searchsorted(starts, onsets + window[1], side="left")
    return (hi - lo) > 0


def sham_onsets(allowed, n_onsets, n_sets=1000, avoid=None, margin=2.0, window=(-1.3, 1.3), seed=0):
    """(n_sets, n_onsets) random onsets, uniform over the `allowed` intervals ((n, 2) array of (start,
    end) in s, e.g. stage_intervals(table, (2, 3))), with the whole `window` around each inside the
    interval, and at least `margin` s from every onset of `avoid` (the real stimuli), so that a sham
    window holds no evoked response.

    >>> import numpy as np
    >>> from seegma.sleep.events import sham_onsets
    >>> sham = sham_onsets(np.array([[0.0, 100.0], [200.0, 300.0]]), 50, n_sets=20, avoid=[50.0])
    >>> sham.shape, bool(np.all(np.abs(sham - 50.0) >= 2.0))
    ((20, 50), True)
    >>> bool(np.all((sham <= 100 - 1.3) | (sham >= 200 + 1.3)))
    True
    """
    rng = np.random.default_rng(seed)
    allowed = np.asarray(allowed, float).reshape(-1, 2)
    lo, hi = allowed[:, 0] - window[0], allowed[:, 1] - window[1]
    ok = hi > lo
    lo, hi = lo[ok], hi[ok]
    if lo.size == 0:
        raise ValueError("no allowed interval is long enough for the window")
    length = hi - lo
    avoid = np.sort(np.asarray([] if avoid is None else avoid, float))
    out = np.empty((n_sets, n_onsets))
    for k in range(n_sets):
        got = []
        tries = 0
        while len(got) < n_onsets:
            need = n_onsets - len(got)
            pick = rng.choice(lo.size, size=4 * need, p=length / length.sum())
            cand = lo[pick] + rng.random(4 * need) * length[pick]
            if avoid.size:
                j = np.searchsorted(avoid, cand)
                near = np.minimum(np.abs(cand - avoid[np.clip(j - 1, 0, avoid.size - 1)]),
                                  np.abs(cand - avoid[np.clip(j, 0, avoid.size - 1)]))
                cand = cand[near >= margin]
            got.extend(cand[:need].tolist())
            tries += 1
            if tries > 1000:
                raise ValueError("cannot place the sham onsets: too little time far enough from the stimuli")
        out[k] = np.sort(got)
    return out


def evoked_events(starts, onsets, post=(0.3, 1.3), pre=(-1.3, -0.3), sham=None):
    """Do the `onsets` evoke events? `starts`: the start (s) of every event detected in the run.

    Returns a dict:
        n            onsets tested
        post, pre    share of onsets with an event starting in the post / the matched pre window
        post_only    onsets with an event after and none before (b), pre_only the reverse (c)
        p_mcnemar    exact two-sided McNemar test of post against pre (binomial on b and c)
        sham         (with `sham`, from sham_onsets) the mean share over the sham sets, after them
        p_sham       share of sham sets whose share is at least `post`, (1 + count) / (1 + n_sets)

    The windows of one onset must not reach the next one: with onsets closer than the span of the
    windows, the pre window of a stimulus holds the response to the previous one, and a warning says
    so. The onsets of one recording are the observations; across patients, test each patient's post
    minus pre with a sign flip (seegma.stats.signflip_p).

    >>> import numpy as np
    >>> from seegma.sleep.events import evoked_events
    >>> onsets = np.arange(10.0, 400.0, 10.0)                        # 39 stimuli
    >>> starts = np.r_[onsets[::2] + 0.5, onsets[1::5] - 0.8]        # events after half of them
    >>> r = evoked_events(starts, onsets)
    >>> round(r['post'], 2), round(r['pre'], 2), r['post_only'], r['pre_only'], round(r['p_mcnemar'], 3)
    (0.51, 0.21, 16, 4, 0.012)
    """
    from scipy.stats import binomtest

    onsets = np.sort(np.asarray(onsets, float))
    span = post[1] - pre[0]
    if onsets.size > 1 and np.min(np.diff(onsets)) < span:
        warnings.warn(f"onsets {np.min(np.diff(onsets)):.2f} s apart, closer than the windows' span "
                      f"({span:.2f} s): the pre window of a stimulus can hold the response to the previous one")
    after = events_after(starts, onsets, post)
    before = events_after(starts, onsets, pre)
    b, c = int(np.sum(after & ~before)), int(np.sum(before & ~after))
    out = {"n": int(onsets.size), "post": float(after.mean()), "pre": float(before.mean()),
           "post_only": b, "pre_only": c,
           "p_mcnemar": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}
    if sham is not None:
        sham = np.atleast_2d(np.asarray(sham, float))
        share = np.array([events_after(starts, s, post).mean() for s in sham])
        out["sham"] = float(share.mean())
        out["p_sham"] = float((1 + np.sum(share >= out["post"])) / (1 + share.size))
    return out
