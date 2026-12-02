"""The table of the stages of a night, as step05_A writes it (preprocessing/functions/sleep_scoring.py):
one row per 30 s epoch, the stage of each method of SCORING_METHODS as text in stage_<method>, the
stability of the sEEG in stability_SEEG_<method>, and the codes of SleepSEEG and YASA.

    stage_column, stability_column  the columns of the stage and of the stability of a method
    kept_stages             the table with the stage of one method as 'stage' (and its stability as
                            'stability_SEEG')
    suggest_baseline        the most stable stretch of wake of the night: a baseline period to suggest
    night_epochs            the epochs of the night proper (the 'night' column: cfg.sleep_night_runs)
    clock_minutes           a time of day ('20:00', '8pm') as minutes after midnight
    night_start             the moment the night starts, from a time of day (cfg.start_night)
    sleep_onset             the first epoch of the first stretch of sleep of the night proper long
                            enough (min_sleep), its interruptions short enough (max_wake)
    night_clock             the start of each epoch on the clock of the night, across its runs
    last_wake_baseline      the most stable stretch of the wake just before that first epoch of sleep
    longest_wake            the longest stretch of wake in one run (s)
    expert_stage_codes, expert_codes_of    the stage of the expert's scoring as codes
    agreement               the share of agreement of two scorings, and Cohen's kappa
    stage_annotations       the stages of a run as mne annotations ('stage/N2'...)
    add_annotations         annotations timed from the first sample added to those of a recording
    period_stages           the share of each stage in a baseline period

Moved from the pipeline (preprocessing/functions/sleep_scoring.py), unchanged but for the names of
three helpers made public: longest_wake, agreement, expert_stage_codes.
"""
import numpy as np
import pandas as pd

from .hypnogram import cohen_kappa, confusion_matrix, stable_wake
from .sleepseeg import EPOCH_SEC, STAGES

__all__ = ["stage_column", "stability_column", "kept_stages", "suggest_baseline", "longest_wake",
           "SLEEP_STAGES", "night_epochs", "clock_minutes", "night_start", "sleep_onset", "night_clock", "last_wake_baseline",
           "expert_stage_codes", "expert_codes_of", "agreement", "stage_annotations", "add_annotations",
           "period_stages"]


def stage_column(method):
    """The column of the table holding the stage of `method` (SCORING_METHODS): stage_both..."""
    return f'stage_{method}'


def stability_column(method):
    """The column of the table holding the stability of the sEEG within the stages of `method`."""
    return f'stability_SEEG_{method}'


def _seconds(value):
    """A time in s as the baseline column of the preproc table takes it: 3601.25, 120."""
    return f'{round(float(value), 3):.3f}'.rstrip('0').rstrip('.')


def _column(table, name):
    """A column as floats, NaN for what is missing - all NaN when the table has no such column (the
    codes of SleepSEEG and YASA in a table of the expert's scoring alone)."""
    if name not in table:
        return np.full(len(table), np.nan)
    return table[name].to_numpy(dtype=float, na_value=np.nan)


def _durations(table):
    """The length of each epoch (s): the duration column, EPOCH_SEC without one."""
    return _column(table, 'duration') if 'duration' in table else np.full(len(table), float(EPOCH_SEC))


def kept_stages(table, method):
    """`table` (score_session, read_sleep_stages) with the stage of `method` as 'stage' and the
    stability of the sEEG within it as 'stability_SEEG': what suggest_baseline, stage_annotations
    and period_stages read."""
    out = table.copy()
    out['stage'] = table[stage_column(method)]
    out['stability_SEEG'] = table[stability_column(method)]
    return out


def suggest_baseline(table, seconds=300.0, method='both'):
    """The baseline period to suggest for the night of `table` (kept_stages: 'stage' and
    'stability_SEEG' those of `method`): `seconds` of wake in one run, from the start of an epoch, over
    consecutive epochs - each starting where the one before ends, of any length (the duration column)
    - every one wake by the stage kept (seegma.sleep.stable_wake). Of those, with `method` 'both', the fewest epochs where SleepSEEG and
    YASA do not both say wake (YASA replaced by SleepSEEG, its scalp EEG an artefact); then the lowest
    mean stability_SEEG, the most stable sEEG; then the highest probability of wake (that of each
    method which says wake). None when the night has no such stretch.

    A dict: run, start, end (s from the start of the run), text ('01: 3601.25-3901.25', the format of
    the baseline column of the preproc table), rows (first, last of the table), n_doubtful (epochs
    where the two methods do not both say wake; 0 but with 'both'), mean_stability, mean_prob."""
    prob, sure = _wake_prob(table), _sure(table, method)
    index = _column(table, 'stability_SEEG')
    found = stable_wake((table['stage'] == 'wake').to_numpy(), table['run'].astype(str).to_numpy(),
                        _column(table, 'onset'), index, prob, sure=sure, duration=_durations(table),
                        seconds=seconds)
    if found is None:
        return None
    return _stretch(table, found, seconds, index, prob, sure)


def _wake_prob(table):
    """The probability of wake of each epoch: the mean of that of each method which says wake (NaN
    when none does)."""
    probs = np.vstack([np.where(_column(table, stage) == 0, _column(table, prob), np.nan)
                       for stage, prob in (('stage_SEEG', 'probStage_SEEG'), ('stage_PSG', 'probStage_PSG'))])
    known = np.isfinite(probs)
    return np.where(known.any(axis=0), np.nansum(probs, axis=0) / np.maximum(known.sum(axis=0), 1), np.nan)


def _sure(table, method):
    """With `method` 'both', the epochs SleepSEEG and YASA both say wake (YASA not replaced by
    SleepSEEG where its scalp EEG is an artefact); None with any other method."""
    if method != 'both':
        return None
    return (_column(table, 'stage_SEEG') == 0) & (_column(table, 'stage_PSG_rej') == 0)


def _stretch(table, found, seconds, index, prob, sure):
    """The dict of suggest_baseline for the rows `found` (first, last) of `table`."""
    first, last = found

    def mean(values):
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else None

    runs, onsets = table['run'].astype(str).to_numpy(), _column(table, 'onset')
    run, start = runs[first].zfill(2), float(onsets[first])
    end = start + float(seconds)
    return {'run': run, 'start': start, 'end': end, 'text': f'{run}: {_seconds(start)}-{_seconds(end)}',
            'rows': (int(first), int(last)),
            'n_doubtful': 0 if sure is None else int((~sure[first:last + 1]).sum()),
            'mean_stability': mean(index[first:last + 1]), 'mean_prob': mean(prob[first:last + 1])}


def longest_wake(table):
    """The longest stretch of wake in one run (s): what the night has, when no period could be
    suggested."""
    wake = (table['stage'] == 'wake').to_numpy()
    runs, onsets, durations = table['run'].astype(str).to_numpy(), _column(table, 'onset'), _durations(table)
    longest = current = 0.0
    for i, ok in enumerate(wake):
        follows = i > 0 and runs[i] == runs[i - 1] and np.isclose(onsets[i], onsets[i - 1] + durations[i - 1])
        current = ((current if follows else 0.0) + durations[i]) if ok else 0.0
        longest = max(longest, current)
    return longest


# the stages that are sleep: the first epoch scored one of them is the onset of sleep (unscored,
# artefacts and disagreements are not)
SLEEP_STAGES = ('N1', 'N2', 'N3', 'REM')


def night_epochs(table):
    """Whether each epoch of `table` is of the night proper (its 'night' column: the runs SleepSEEG
    normalised its features over, cfg.sleep_night_runs of step05_A); every epoch is when the table has
    no such column (written before it, or every run of the night)."""
    if 'night' not in table:
        return np.ones(len(table), bool)
    values = table['night'].to_numpy()
    if values.dtype != bool:            # text, or n/a: only False (or 0) is outside the night
        values = np.array([str(v).strip().lower() not in ('false', '0', '0.0') for v in values], bool)
    return values


def clock_minutes(value):
    """A time of day as minutes after midnight: '20:00', '20h', '20h30', '8pm', '8:30 pm', 20 (an hour).
    ValueError for anything else.

    >>> clock_minutes('20:00'), clock_minutes('20h30'), clock_minutes('8pm'), clock_minutes('12am'), clock_minutes(21)
    (1200, 1230, 1200, 0, 1260)
    """
    import re
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and 0 <= value < 24:
        return int(value) * 60
    text = str(value).strip().lower().replace(' ', '') if isinstance(value, str) else ''
    match = re.fullmatch(r'(\d{1,2})(?:[:h](\d{2})?)?(am|pm)?', text)
    if not match or (match.group(2) is None and ':' in text):
        raise ValueError(f"{value!r}: expected a time of day, '20:00', '20h', '20h30' or '8pm'")
    hour, minute, half = int(match.group(1)), int(match.group(2) or 0), match.group(3)
    if half:
        if not 1 <= hour <= 12:
            raise ValueError(f"{value!r}: an hour from 1 to 12 before am / pm")
        hour = hour % 12 + (12 if half == 'pm' else 0)
    if hour > 23 or minute > 59:
        raise ValueError(f"{value!r}: expected a time of day, '20:00', '20h', '20h30' or '8pm'")
    return hour * 60 + minute


def night_start(table, start_night):
    """The moment the night starts (pd.Timestamp), `start_night` a time of day (clock_minutes): that
    time on the day nearest to the first epoch of `table` - within 12 h of it -, so that a recording
    started at 14:00 starts its night at 20:00 the same day, one started at 01:00 at 20:00 the day
    before (every epoch of it after). None when `start_night` is None or an epoch has no datetime.

    >>> import pandas as pd
    >>> t = pd.DataFrame({'datetime': pd.to_datetime(['2026-01-01 14:00', '2026-01-02 01:00'])})
    >>> str(night_start(t, '20:00')), str(night_start(t.iloc[1:], '20:00'))
    ('2026-01-01 20:00:00', '2026-01-01 20:00:00')
    """
    if start_night is None or 'datetime' not in table or table['datetime'].isna().any() or not len(table):
        return None
    first = pd.Timestamp(pd.to_datetime(table['datetime']).iloc[0])
    start = first.normalize() + pd.Timedelta(minutes=clock_minutes(start_night))
    if start - first > pd.Timedelta(hours=12):
        start -= pd.Timedelta(days=1)
    elif first - start > pd.Timedelta(hours=12):
        start += pd.Timedelta(days=1)
    return start


def sleep_onset(table, start_night=None, min_sleep=0.0, max_wake=0.0):
    """The row of the onset of sleep of the night (`table` in the order of time, kept_stages: 'stage'):
    the first epoch scored N1, N2, N3 or REM of the first stretch of sleep that lasts at least
    `min_sleep` seconds on the clock of the night (night_clock), from the start of its first epoch to
    the end of its last, no interruption of it holding more than `max_wake` seconds of WAKE; None when
    the night has none. Only wake interrupts: an epoch unscored, an artefact, a disagreement of
    'both', the gap between two runs neither break the stretch nor count as wake (they count in its
    length on the clock).
    Its epochs of sleep among those of the night proper only (night_epochs: a doze in the wake of the
    evening before them is not the onset), and from `start_night` (a time of day, night_start: the
    epochs before it left out; not read when an epoch has no datetime).
    min_sleep 0: the first epoch of sleep, however short its stretch.

    >>> import pandas as pd
    >>> t = pd.DataFrame({'stage': ['wake', 'N2', 'wake', 'wake', 'N2'], 'night': [False, False, True, True, True]})
    >>> sleep_onset(t), sleep_onset(t.drop(columns='night'))
    (4, 1)
    >>> t = pd.DataFrame({'stage': ['N1', 'wake', 'wake', 'wake', 'N2', 'N2', 'wake', 'N2', 'N3'], 'run': '01',
    ...                   'onset': [30.0 * i for i in range(9)], 'duration': 30.0})
    >>> sleep_onset(t, min_sleep=150, max_wake=30), sleep_onset(t, min_sleep=180, max_wake=30)   # a 30 s wake bridged
    (4, None)
    >>> t['stage'] = ['N1', 'unscored', 'unscored', 'unscored', 'N2', 'N2', 'wake', 'N2', 'N3']
    >>> sleep_onset(t, min_sleep=270, max_wake=30)                      # unscored epochs do not interrupt
    0
    """
    asleep = table['stage'].astype(str).isin(SLEEP_STAGES).to_numpy() & night_epochs(table)
    start = night_start(table, start_night)
    if start is not None:
        asleep &= (pd.to_datetime(table['datetime']) >= start).to_numpy()
    rows = np.flatnonzero(asleep)
    if not rows.size:
        return None
    if float(min_sleep) <= 0:
        return int(rows[0])
    clock, durations = night_clock(table), _durations(table)
    # the wake before each epoch, summed from the start of the night: the wake between two epochs of
    # sleep is the difference of the sums
    wake = np.where(table['stage'].astype(str).to_numpy() == 'wake', durations, 0.0)
    wake_before = np.concatenate([[0.0], np.cumsum(wake)])
    first = rows[0]
    for previous, row in zip(np.append(rows[:1], rows[:-1]), rows):
        if wake_before[row] - wake_before[previous + 1] > float(max_wake) + 1e-6:
            first = row                 # more than max_wake of wake since the last epoch of sleep: a new stretch
        if clock[row] + durations[row] - clock[first] >= float(min_sleep) - 1e-6:
            return int(first)
    return None


def night_clock(table):
    """The start of each epoch of `table` (in the order of time) on the clock of the night, in s from
    the first: from its datetime column when every epoch has one, else the runs put end to end (each
    starting where the epochs of the one before end)."""
    if 'datetime' in table and table['datetime'].notna().all():
        times = pd.to_datetime(table['datetime'])
        return ((times - times.iloc[0]).dt.total_seconds()).to_numpy(float)
    runs, onsets, durations = table['run'].astype(str).to_numpy(), _column(table, 'onset'), _durations(table)
    clock, offset, start, end = np.empty(len(table)), 0.0, {}, 0.0
    for i, run in enumerate(runs):
        if run not in start:            # a new run: after the end of the one before
            offset += end
            start[run], end = offset, 0.0
        clock[i] = start[run] + onsets[i]
        end = max(end, onsets[i] + durations[i])
    return clock


def last_wake_baseline(table, seconds=120.0, search=600.0, method='both', start_night=None, min_sleep=0.0,
                       max_wake=0.0):
    """The baseline of a night taken in the last wake before sleep: the onset of sleep is the first
    epoch of the first stretch of sleep of the night proper, from `start_night`, lasting `min_sleep` s
    with no interruption longer than `max_wake` s (sleep_onset; `table` kept_stages, in the order
    of time; by default the first epoch scored N1, N2, N3 or REM); of the
    epochs that lie within the `search` seconds before it on the clock of the night (night_clock),
    in its run or in the runs before, the most stable `seconds` of consecutive wake in one run
    (stable_wake: with `method` 'both', the fewest epochs where SleepSEEG and YASA do not both say
    wake, then the lowest mean stability_SEEG, then the highest probability of wake; equal on all of
    these, the closest to sleep - without a stability, the `seconds` just before it).

    None when the night has no such onset of sleep. Else a dict: onset {row, run, start (s from the
    start of its run), stage, time (its datetime, None without one)}; search, the search window as pieces [(run, start, end)] in s from the start of each
    run (the epochs within it, to the onset of sleep in its run); search_sec; longest (the longest
    stretch of wake in the search window, s); and the keys of suggest_baseline (run, start, end, text,
    rows, n_doubtful, mean_stability, mean_prob) - text '' and the others None when the search window
    holds no such stretch."""
    row = sleep_onset(table, start_night, min_sleep, max_wake)
    if row is None:
        return None
    runs, onsets, durations = table['run'].astype(str).to_numpy(), _column(table, 'onset'), _durations(table)
    run, sleep_start = runs[row], float(onsets[row])
    clock = night_clock(table)
    inside = ((np.arange(len(table)) < row) & (clock >= clock[row] - float(search) - 1e-6)
              & (clock + durations <= clock[row] + 1e-6))
    pieces = {}
    for i in np.flatnonzero(inside):
        a, b = pieces.get(runs[i], (onsets[i], onsets[i] + durations[i]))
        pieces[runs[i]] = (min(a, onsets[i]), max(b, onsets[i] + durations[i]))
    if run in pieces:                   # in the run of sleep, the window ends with its onset
        pieces[run] = (pieces[run][0], sleep_start)
    out = {'onset': {'row': row, 'run': run.zfill(2), 'start': sleep_start,
                     'stage': str(table['stage'].iloc[row]),
                     'time': (pd.Timestamp(table['datetime'].iloc[row]) if 'datetime' in table
                              and pd.notna(table['datetime'].iloc[row]) else None)},
           'search': [(r.zfill(2), float(a), float(b)) for r, (a, b) in pieces.items()],
           'search_sec': float(search),
           'longest': longest_wake(table[inside]) if inside.any() else 0.0}
    prob, sure = _wake_prob(table), _sure(table, method)
    index = _column(table, 'stability_SEEG')
    found = stable_wake((table['stage'] == 'wake').to_numpy() & inside, runs, onsets, index, prob, sure=sure,
                        duration=durations, seconds=seconds, latest=True)
    if found is None:
        return {**out, 'run': None, 'start': None, 'end': None, 'text': '', 'rows': None, 'n_doubtful': None,
                'mean_stability': None, 'mean_prob': None}
    return {**out, **_stretch(table, found, seconds, index, prob, sure)}


def expert_stage_codes(table):
    """The stage of the expert's scoring as codes: NaN for an epoch it did not score (and everywhere
    without one)."""
    names = {name: code for code, name in STAGES.items()}
    return table[stage_column('expert')].map(names).astype('Float64').to_numpy(float, na_value=np.nan)


def expert_codes_of(table):
    """The expert's stage as codes, -1 for an epoch it did not score: what the figures draw."""
    return pd.Series(np.nan_to_num(expert_stage_codes(table), nan=-1.0), index=table.index)


def agreement(table, first='stage_SEEG', second='stage_PSG_rej'):
    """(share of the epochs both scorings scored on which they agree, Cohen's kappa), the scorings
    two columns of codes of `table` ('expert' for the expert's, from its stage as text); NaNs when no
    epoch is scored by both: without YASA, or without an expert."""
    columns = [expert_stage_codes(table) if c == 'expert' else table[c].to_numpy(float, na_value=np.nan)
               for c in (first, second)]
    both = np.isfinite(columns[0]) & np.isfinite(columns[1]) & (columns[0] >= 0) & (columns[1] >= 0)
    if not both.any():
        return float('nan'), float('nan')
    counts = confusion_matrix(columns[0][both].astype(int), columns[1][both].astype(int), list(STAGES))
    return float(np.trace(counts) / counts.sum()), cohen_kappa(counts)


def stage_annotations(table, run, prefix='stage/'):
    """The stages of one run as mne.Annotations, one per epoch: onset (s from the first sample of the
    run), 30 s, '<prefix><stage>' ('stage/N2', 'stage/disagreement'...)."""
    rows = table[table['run'] == str(run).zfill(2)]
    import mne
    return mne.Annotations(rows['onset'].to_numpy(float), rows['duration'].to_numpy(float),
                           [f'{prefix}{s}' for s in rows['stage']])


def add_annotations(raw, annotations):
    """Add `annotations` (mne.Annotations, onsets in s from the first sample of `raw`: those of
    stage_annotations) to those `raw` holds already, in place. Those are timed from its measurement
    date when it has one, and mne adds only annotations of the same origin; set again, without a
    date, they would be moved by its first sample once more: the new ones are appended, timed as
    those already there (from the first sample of the recording, raw.first_time before it)."""
    raw.annotations.append(annotations.onset + raw.first_time, annotations.duration, annotations.description)


def period_stages(table, pieces):
    """{stage: share} of the time of a period `pieces` [(run, start, end)] (s from the start of each
    run) covered by the epochs of each stage; 'unscored' for its time outside every epoch."""
    totals, length = {}, 0.0
    for run, start, end in pieces:
        length += end - start
        rows = table[table['run'] == str(run).zfill(2)]
        for onset, duration, stage in zip(rows['onset'], rows['duration'], rows['stage']):
            overlap = min(end, onset + duration) - max(start, onset)
            if overlap > 0:
                totals[stage] = totals.get(stage, 0.0) + overlap
    covered = sum(totals.values())
    if length > covered:
        totals['unscored'] = totals.get('unscored', 0.0) + length - covered
    return {stage: t / length for stage, t in sorted(totals.items(), key=lambda kv: -kv[1])} if length else {}
