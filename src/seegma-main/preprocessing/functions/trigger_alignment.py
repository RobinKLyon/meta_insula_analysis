"""step02: the behavioural trials paired with the triggers, and the corrections of the triggers.

What step02 does after reading the triggers (see step02_get_and_analyze_triggers.py):

    apply_corrections         the trigger corrections decided so far (cfg.trigger_corrections), applied
                              to the events found: a trigger missing in the recording added from the
                              behaviour, a trigger with no behavioural trial removed
    events_table              every event, with its source, its trigger sequence and its correction
    compare_behavior_aligned  the behavioural file, read, filtered and saved, then paired with the
                              epoching triggers by seegma.io.align.match_session - the blocks first
                              (trigger stream cut at cfg.min_inter_bloc), then the trials of each
                              block on their onset-to-onset interval, and on their duration whenever
                              the behaviour holds it. A missing or extra trigger costs one trial,
                              wherever it is, instead of shifting every trial after it. Writes the
                              comparison table, its figure and the issues file, and proposes the
                              corrections the problems call for
    merge_corrections         the proposals added to the corrections table, undecided
    ask_corrections           cfg.trigger_corrections = 'interactive': the window deciding them
    assign_trials_aligned     the behavioural trial each event belongs to - the row match_session
                              paired its trial with - and its status

The functions read no configuration: the task settings travel together as a TaskDesign
(triggers.py), which step02 builds once from its cfg and passes on. One of them is optional,
read with getattr so that an existing cfg runs unchanged:
    align_block    : column of columns_behav holding the block number of each trial. None: the
                     blocks are recovered from the behavioural onsets, cut at cfg.min_inter_bloc
                     like the triggers.

The trial durations are used whenever possible, with no cfg field: the duration of a trial in the
recording runs from its epoching trigger to the last event of its trial (cfg.correct_sequence), and
the behavioural column holding it is found by comparing each column with those durations. Unlike the
onsets, they depend on neither clock, which is what tells a clock jump from a lost or extra trial.

When cfg.cmp_behav_ref is set the behavioural clock restarts at every trial: there is no onset to
align, so compare_behavior_aligned falls back on behavior.compare_behav_ephy and on a positional
pairing (trial k with the k-th trigger, the last ones of the longer side left out).

Provenance: step02_get_and_analyze_triggers.py (Flore Boscher, 2026-10), its functions moved here
unchanged but for the names of what they call in seegma.
"""
import csv
import warnings
from ._common import *  # shared imports (os, np, pd, plt, matplotlib, setup_logger, HEADLESS...)
from matplotlib.widgets import Button
from seegma.io import UNMATCHED, match_qc, match_session, match_verdict, segment_blocks
from seegma.io.formats import measure_source_clock_drift
from seegma.io.tables import load_table
from .behavior import check_cmp_config, select_trials, save_behavior, compare_behav_ephy
from .triggers import get_trig_epoch_id, select_epoching_events, extract_good_trials, assign_trials
from seegma.version import stamp

__all__ = ['DUR_TOL', 'CORRECTION_COLUMNS', 'corrections_path', 'correction_key', 'read_corrections',
           'write_corrections', 'apply_corrections', 'merge_corrections', 'can_ask', 'ask_corrections',
           'compare_behavior_aligned', 'events_table', 'assign_trials_aligned']

# Tolerance on the trial durations, the one seegma.io.align.match_verdict applies
DUR_TOL = 0.080

def _behav_blocks(log_path, behav_data, onsets, design):
    """The block of each behavioural trial: cfg.align_block when it names one, else the onsets cut
    at cfg.min_inter_bloc - the same cut match_session applies to the triggers."""
    logger = setup_logger('functions - behav_blocks', log_path)
    column = design.align_block
    if column:
        if column not in behav_data:
            raise ValueError(f'cfg.align_block = {column!r} is not a column of columns_behav: '
                             f'{list(behav_data.columns)}')
        logger.info(f'Behavioural blocks read from column {column!r}')
        return behav_data[column].to_numpy()
    blocks = np.zeros(len(onsets), dtype=int)
    for b, (start, stop) in enumerate(segment_blocks(onsets, min_gap=design.min_inter_bloc)):
        blocks[start:stop] = b + 1
    logger.info(f'{blocks.max()} behavioural block(s) recovered from the onsets '
                f'(gaps > cfg.min_inter_bloc = {design.min_inter_bloc} s)')
    return blocks


def _ephys_durations(log_path, ev_df, anchors, design):
    """The duration of each trial in the recording: from its epoching trigger to the last event of
    the same trigger sequence (cfg.correct_sequence). NaN without one - a trial has no end then."""
    logger = setup_logger('functions - durations', log_path)
    if not design.correct_sequence:
        return np.full(len(anchors), np.nan)
    good = ev_df[ev_df['good_trial'] == True]   # noqa: E712
    trial_end = good.groupby('trial')['time_s'].max()
    e_dur = (anchors['trial'].map(trial_end) - anchors['time_s']).to_numpy(float)
    logger.info('Trial durations in the recording: from the epoching trigger to the last event of '
                'its trial (cfg.correct_sequence)', extra={'to_console': False})
    return e_dur


def _duration_column(log_path, behav_data, e_dur, m, design):
    """The behavioural column holding the trial durations, found by comparing every numeric column
    with the durations of the recording over the trials paired so far: (column, values, reason).

    A column is taken when its median difference with the recording is within cfg.err; column None
    (and NaN values) otherwise, with the reason why. The onset columns save_behavior adds are left
    out: they are times, not durations.
    """
    logger = setup_logger('functions - duration_column', log_path)
    nan = np.full(len(behav_data), np.nan)
    if not np.isfinite(e_dur).any():
        return None, nan, 'no cfg.correct_sequence, so a trial has no end in the recording'
    ok = np.flatnonzero(m != UNMATCHED)
    best, best_err = None, np.inf
    for column in behav_data.columns:
        if column in ('cmp_ephy', 'diff', 'cmp_ref'):
            continue
        values = pd.to_numeric(behav_data[column], errors='coerce').to_numpy(float)
        d = np.abs(e_dur[m[ok]] - values[ok])
        if np.isfinite(d).sum() >= max(3, len(ok) // 2) and np.nanmedian(d) < best_err:
            best, best_err = column, np.nanmedian(d)
    if best is None or best_err > design.err:
        closest = f' (closest: {best!r}, {best_err * 1000:.0f} ms off)' if best else ''
        reason = f'no behavioural column matches the trial durations of the recording{closest}'
        logger.info(f'Trial durations not used: {reason}')
        return None, nan, reason
    logger.info(f'Trial durations: behavioural column {best!r} matches the recording '
                f'(median difference {best_err * 1000:.0f} ms)')
    return best, pd.to_numeric(behav_data[best], errors='coerce').to_numpy(float), ''


def _clock(t):
    """A recording time as min:sec, the form the issues file gives every time in."""
    if not np.isfinite(t):
        return '?'
    return f'{int(t // 60)}:{t % 60:04.1f}'


def _flat_names(value):
    """The trigger names of a cfg field that may be a name, a list, or a list of lists."""
    if isinstance(value, (list, tuple)):
        return [name for item in value for name in _flat_names(item)]
    return [str(value)] if value else []


def _runs(indices):
    """Consecutive indices grouped: [[3], [7, 8, 9]] for [3, 7, 8, 9]."""
    indices = np.asarray(indices, int)
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1) if len(indices) else []


# --------------------------------------------------------------------------------------------------
# Corrections: a trigger missing in the recording added from the behaviour, a trigger in excess
# removed - proposed by the step, decided by the user (cfg.trigger_corrections)
# --------------------------------------------------------------------------------------------------

CORRECTION_COLUMNS = ['action', 'behav', 'ephys', 'trigger', 'time_s', 'end_trigger', 'time_end',
                      'note', 'apply']
_NO_PROPOSAL = pd.DataFrame(columns=CORRECTION_COLUMNS[:-1])


def corrections_path(paths):
    """<behav derivative stem>_trigger_corrections.csv, in derivatives/beh with the comparison."""
    return paths['behav_output'].replace('.csv', '_trigger_corrections.csv')


def correction_key(row):
    """What identifies a correction from one run to the next: the behavioural row a trigger is added
    for, the time of the first trigger removed (the recording does not change)."""
    if row['action'] == 'add':
        return 'add', str(row['behav'])
    return 'remove', _time_key(float(row['time_s']))


def _time_key(t):
    """A time as the corrections table keys it: written to 0.1 ms, compared to the ms."""
    return f"{float(f'{t:.4f}'):.3f}"


def read_corrections(path):
    """The corrections table, decisions included; an empty table when there is none yet."""
    if not os.path.isfile(path):
        return pd.DataFrame(columns=CORRECTION_COLUMNS)
    try:
        text = open(path, encoding='utf-8-sig').read()
    except UnicodeDecodeError:      # saved by Excel in Windows' own encoding
        text = open(path, encoding='cp1252').read()
    lines = [line for line in text.splitlines() if line.strip()]
    # written with ',', saved back with ';' by an Excel whose list separator it is (French, Spanish)
    sep = ';' if lines and lines[0].count(';') > lines[0].count(',') else ','
    rows = []
    for row in csv.reader(lines, delimiter=sep):
        # That same Excel, opening the ','-separated file, shows each row in ONE cell and saves it
        # back quoted: such a row is read again as the row it was
        if len([cell for cell in row if cell.strip()]) == 1 and ',' in row[0]:
            row = next(csv.reader([row[0]]))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=CORRECTION_COLUMNS)
    header, rows = rows[0], rows[1:]
    table = pd.DataFrame([(r + [''] * len(header))[:len(header)] for r in rows], columns=header)
    missing = [c for c in CORRECTION_COLUMNS if c not in table]
    if missing:
        raise ValueError(f'{path}: column(s) {missing} missing - delete the file to have it written '
                         f'again by step02')
    table = table[CORRECTION_COLUMNS].copy()
    table['apply'] = table['apply'].str.strip().str.lower()
    wrong = table[~table['apply'].isin(['yes', 'no', ''])]
    if len(wrong):
        raise ValueError(f'{path}: apply must be yes, no or empty, not {wrong["apply"].tolist()} '
                         f'(row(s) {(wrong.index + 2).tolist()} of the file)')
    for column in ('time_s', 'time_end'):   # a French Excel writes 773,712
        table[column] = table[column].str.strip().str.replace(',', '.')
    return table


def write_corrections(path, table):
    table[CORRECTION_COLUMNS].to_csv(path, index=False)


def apply_corrections(log_path, events, sfreq, table, design):
    """The events with the accepted corrections: (events, removed, added).

    `events` loses the task events of every accepted removal - the epoching trigger and the rest of
    its trial, from time_s to time_end -, returned apart in `removed` so that the events file keeps
    them, marked; it gains, for every accepted addition, the epoching trigger and the end of its
    trial when time_end gives one. `added` holds the (sample, code) of the events added. An addition
    already in the events (same code within two samples) is not added twice.
    """
    logger = setup_logger('functions - apply_corrections', log_path)
    accepted = table[table['apply'] == 'yes']
    if accepted.empty:
        return events, events[:0], set()
    code_of = {name: code for code, name in design.original_mapping.items()}
    tol = 2 / sfreq + 5e-4    # the events file rounds the times to 0.1 ms
    times = events[:, 0] / sfreq
    task = np.isin(events[:, 2], list(design.original_mapping))
    drop = np.zeros(len(events), bool)
    new = []
    for _, row in accepted.iterrows():
        if row['trigger'] not in code_of or (row['end_trigger'] and row['end_trigger'] not in code_of):
            raise ValueError(f"Trigger correction {dict(row)}: {row['trigger']!r} / "
                             f"{row['end_trigger']!r} is not a trigger of cfg.original_mapping")
        t0 = float(row['time_s'])
        if row['action'] == 'remove':
            t1 = float(row['time_end']) if row['time_end'] else t0
            drop |= task & (times >= t0 - tol) & (times <= t1 + tol)
            continue
        for name, t in ((row['trigger'], t0),
                        (row['end_trigger'], float(row['time_end']) if row['time_end'] else None)):
            if not name or t is None:
                continue
            code = code_of[name]
            if not np.any((events[:, 2] == code) & (np.abs(times - t) <= tol)):
                new.append([int(round(t * sfreq)), 0, code])
    removed = events[drop]
    events = events[~drop]
    if new:
        events = np.vstack([events, np.array(new, dtype=events.dtype)])
        events = events[np.argsort(events[:, 0], kind='stable')]
    logger.info(f'Trigger corrections applied: {len(new)} event(s) added from the behaviour, '
                f'{len(removed)} removed')
    return events, removed, {(int(s), int(c)) for s, _p, c in new}


def _propose_corrections(log_path, behav, e_on, e_dur, m, est, dur_col, anchors, ev_df, pairing,
                         design):
    """The corrections the problems call for, as rows of the corrections table (apply left out).

    add    : a behavioural trial with no trigger, in a block where others have one: its epoching
             trigger at the time it is expected in the recording (its onset through the offset and
             drift of its block) and, when cfg.correct_sequence ends the trial with another trigger
             and none is there, that one at the expected time plus the trial's duration (the
             behavioural duration column) - otherwise the trial would stay invalid.
    remove : a run of triggers with no behavioural trial, with the rest of their trials.
    Neither is proposed when an unpaired trigger lies where an unpaired behavioural trial is
    expected: that is one trial mistimed, not one missing and one in excess.
    """
    logger = setup_logger('functions - propose_corrections', log_path)
    ok = m != UNMATCHED
    runs = behav['run'].to_numpy()
    b_dur = behav['duration'].to_numpy(float)
    rows_of = {int(k): r for r, k in enumerate(m) if k != UNMATCHED}
    paired_rows = np.flatnonzero(ok)
    block_of_group = {g: p['block'] for _, p in pairing.iterrows() for g in p['trigger_groups']}
    empty = {p['block'] for _, p in pairing.iterrows() if p['n_matched'] == 0}
    proposals = []

    # a trigger and a trial both unpaired at the same place: one trial, mistimed
    lonely = [r for r in np.flatnonzero(~ok) if runs[r] not in empty]
    mistimed_rows, mistimed_k = set(), set()
    for r in lonely:
        prev, nxt = paired_rows[paired_rows < r], paired_rows[paired_rows > r]
        lo = m[prev[-1]] + 1 if len(prev) else 0
        hi = m[nxt[0]] if len(nxt) else len(e_on)
        near = [k for k in range(lo, hi) if k not in rows_of]
        if near:
            mistimed_rows.add(r)
            mistimed_k.update(near)

    # Additions: one epoching trigger (and the end of its trial) per behavioural trial
    epoch_ids = get_trig_epoch_id(log_path, design.trig_epochs, design.original_mapping,
                                  design.stim_chans)
    end_code, why_not = None, ''
    if len(epoch_ids) != 1:
        why_not = f'{len(epoch_ids)} epoching triggers (cfg.trig_epochs): which one to add is unknown'
    elif design.correct_sequence:
        code = next(iter(epoch_ids.values()))
        ends = {seq[-1] for seq in design.correct_sequence if len(seq) == 2 and seq[0] == code}
        if len(ends) != 1 or any(len(seq) > 2 for seq in design.correct_sequence):
            why_not = (f'cfg.correct_sequence = {design.correct_sequence}: only a trial of two '
                       f'triggers, the epoching one first, can be rebuilt')
        else:
            end_code = ends.pop()
    if why_not and lonely:
        logger.info(f'No trigger addition proposed: {why_not}')
    if not why_not:
        name, code = next(iter(epoch_ids.items()))
        end_name = design.original_mapping.get(end_code, '') if end_code is not None else ''
        bias = float(np.nanmedian(e_dur[m[paired_rows]] - b_dur[paired_rows])) \
            if dur_col is not None else 0.0
        orphans = ev_df[(ev_df['code'] == end_code) & (ev_df['trial'] == 0)
                        & (ev_df['correction'] != 'removed')] if end_code is not None else None
        for r in lonely:
            if r in mistimed_rows or not np.isfinite(est[r]):
                continue
            t0 = est[r]
            same = paired_rows[runs[paired_rows] == runs[r]]
            res = e_on[m[same]] - est[same]
            note = (f'behav #{r + 1}: its onset on the recording clock (offset and drift of block '
                    f'{runs[r]}, fitted on {len(same)} trials, residual sd {np.std(res) * 1000:.0f} ms)')
            time_end = ''
            if end_code is not None:
                window = (t0, t0 + (b_dur[r] if np.isfinite(b_dur[r]) else np.nanmax(e_dur)) + 0.5)
                found = orphans[(orphans['time_s'] > window[0]) & (orphans['time_s'] <= window[1])]
                if len(found):
                    note += f'; the {end_name} already at t = {found["time_s"].iloc[0]:.3f} s ends it'
                elif np.isfinite(b_dur[r]):
                    # the behavioural duration, less its usual difference with the recording's
                    dur = b_dur[r] + bias
                    time_end = f'{t0 + dur:.4f}'
                    note += (f'; {end_name} at + {dur:.3f} s ({dur_col} {b_dur[r]:.3f} s, '
                             f'{bias * 1000:+.0f} ms: its median difference with the recording)')
                else:
                    continue    # the trial could not be completed: it would stay invalid
            proposals.append(dict(action='add', behav=str(r + 1), ephys='', trigger=name,
                                  time_s=f'{t0:.4f}', end_trigger=end_name if time_end else '',
                                  time_end=time_end, note=note))

    # Removals: a run of triggers with no behavioural trial, with the rest of their trials
    good = ev_df[ev_df['good_trial'] == True]   # noqa: E712
    trial_ids = anchors['trial'].to_numpy()
    for g, (start, stop) in enumerate(segment_blocks(e_on, min_gap=design.min_inter_bloc)):
        alone = [k for k in range(start, stop) if k not in rows_of and k not in mistimed_k]
        if g in block_of_group:
            pieces, where = _runs(alone), f'inside block {block_of_group[g]}'
        elif alone:
            pieces, where = [np.array(alone)], 'in a group no behavioural block matches'
        else:
            continue
        for run in pieces:
            a, b = run[0], run[-1]
            ids = [t for t in trial_ids[a:b + 1] if t > 0]
            t1 = max(e_on[b], good[good['trial'].isin(ids)]['time_s'].max() if ids else e_on[b])
            proposals.append(dict(
                action='remove', behav='', ephys=str(a + 1) if a == b else f'{a + 1}-{b + 1}',
                trigger=anchors['name'].iloc[a], time_s=f'{e_on[a]:.4f}', end_trigger='',
                time_end=f'{t1:.4f}',
                note=f'{len(run)} trigger(s) with no behavioural trial, {where}, with the rest of '
                     f'their trial(s)'))
    return pd.DataFrame(proposals, columns=CORRECTION_COLUMNS[:-1])


def merge_corrections(table, proposals):
    """The table with the proposals not in it yet appended, undecided; (table, keys proposed now)."""
    known = {correction_key(row) for _, row in table.iterrows()}
    keys = [correction_key(row) for _, row in proposals.iterrows()]
    fresh = proposals[[k not in known for k in keys]].assign(apply='')
    if len(fresh):
        table = pd.concat([table, fresh[CORRECTION_COLUMNS]], ignore_index=True)
    return table, set(keys)


def can_ask():
    """A window can be shown (_common.can_show_windows)."""
    return can_show_windows()


def ask_corrections(log_path, table, pending, ctx, title):
    """One window, a panel per undecided correction - REFUSED to begin with, click to accept it -,
    then Done. Returns {row index of `table`: 'yes' / 'no'}, empty when closed without Done."""
    logger = setup_logger('functions - ask_corrections', log_path)
    e_on, m, est = ctx['e_on'], ctx['m'], ctx['est']
    ok = m != UNMATCHED
    paired_k = np.zeros(len(e_on), bool)
    paired_k[m[ok]] = True
    indices = list(pending)
    n_cols = min(3, len(indices))
    n_rows = int(np.ceil(len(indices) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 2.6 * n_rows + 1.2),
                             squeeze=False)
    state = {i: 'no' for i in indices}
    panels = {}
    for ax, i in zip(axes.flat, indices):
        row = table.loc[i]
        t0 = float(row['time_s'])
        t1 = float(row['time_end']) if row['time_end'] else t0
        lo, hi = t0 - 15, t1 + 15
        sel = (e_on >= lo) & (e_on <= hi)
        ax.plot(e_on[sel & paired_k], np.ones((sel & paired_k).sum()), '|', color='0.4', ms=14)
        ax.plot(e_on[sel & ~paired_k], np.ones((sel & ~paired_k).sum()), 'x', color='C3', ms=9)
        sb = np.isfinite(est) & (est >= lo) & (est <= hi)
        ax.plot(est[sb & ok], np.zeros((sb & ok).sum()), '|', color='0.4', ms=14)
        ax.plot(est[sb & ~ok], np.zeros((sb & ~ok).sum()), 'x', color='C3', ms=9)
        if row['action'] == 'add':
            for t in (t0, float(row['time_end']) if row['time_end'] else None):
                if t is not None:
                    ax.axvline(t, ymin=0.55, ymax=0.95, color='C2', linestyle='--', linewidth=2)
            what = f"ADD {row['trigger']} for behav #{row['behav']}"
        else:
            ax.axvspan(t0 - 0.3, t1 + 0.3, color='C3', alpha=0.15)
            what = f"REMOVE ephys #{row['ephys']} ({row['trigger']})"
        ax.set_yticks([0, 1], ['behaviour', 'recording'], fontsize=8)
        ax.set_ylim(-0.7, 1.7)
        ax.set_xlim(lo, hi)
        ax.tick_params(axis='x', labelsize=7)
        ax.set_xlabel('time in the recording (s)', fontsize=7)
        ax._correction_index = i
        panels[i] = (ax, what, _clock(t0))
    for ax in list(axes.flat)[len(indices):]:
        ax.set_visible(False)

    def draw(i):
        ax, what, when = panels[i]
        accepted = state[i] == 'yes'
        ax.set_title(f"{what}, t = {when}\n{'ACCEPTED' if accepted else 'refused - click to accept'}",
                     fontsize=9, color='C2' if accepted else 'C3',
                     fontweight='bold' if accepted else 'normal')
        ax.set_facecolor('#eaf5ea' if accepted else 'white')

    def on_click(event):
        i = getattr(event.inaxes, '_correction_index', None)
        if i is None:
            return
        state[i] = 'no' if state[i] == 'yes' else 'yes'
        draw(i)
        fig.canvas.draw_idle()

    for i in indices:
        draw(i)
    fig.suptitle(title, fontweight='bold')
    fig.text(0.01, 0.015, 'Corrections are REFUSED (red): click one to ACCEPT it (green), then press '
             'Done. Green dashes: trigger added; red band: triggers removed; x: unpaired. Closing the '
             'window without Done decides nothing.', fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    confirmed = {}
    done = Button(fig.add_axes([0.88, 0.005, 0.1, 0.045]), 'Done')
    done.on_clicked(lambda _event: (confirmed.setdefault('yes', True), plt.close(fig)))
    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.show(block=True)
    if not confirmed:
        logger.info('Window closed without pressing Done: no trigger correction decided')
        return {}
    n_yes = sum(v == 'yes' for v in state.values())
    logger.info(f'Trigger corrections decided in the window: {n_yes} accepted, '
                f'{len(state) - n_yes} refused')
    return state


def _trigger_issues(behav, e_on, e_dur, m, pairing, cmp, est, steps, ev_df, dur_col, dur_reason,
                    states, design):
    """The issues file: a short header, then one numbered problem per place, in time order, then
    the warnings (task triggers in no valid sequence), which are not counted as problems.

    Trials and triggers are numbered from 1 in time order, so that #k of the behaviour goes with #k of
    the recording until a trigger is missing or extra; from there on both numbers are given, and the
    problem says how the numbering shifts. `states` says, for each correction proposed (key of
    correction_key), whether it is undecided, refused or accepted.
    """
    ok = m != UNMATCHED
    b_on = behav['onset'].to_numpy(float)
    b_dur = behav['duration'].to_numpy(float)
    runs = behav['run'].to_numpy()
    rows_of = {int(k): r for r, k in enumerate(m) if k != UNMATCHED}    # trigger -> behavioural row
    block_of_group = {g: p['block'] for _, p in pairing.iterrows() for g in p['trigger_groups']}
    paired_rows = np.flatnonzero(ok)
    paired_k = np.sort(m[ok])
    problems = []   # (time in the recording, lines)

    def lab(r):
        return f'#{r + 1} (behav = ephys)' if m[r] == r else f'behav #{r + 1} = ephys #{m[r] + 1}'

    def shift_after_row(r):
        nxt = paired_rows[paired_rows > r]
        return shift_line(nxt[0]) if len(nxt) else []

    def shift_after_trigger(k):
        nxt = paired_k[paired_k > k]
        return shift_line(rows_of[nxt[0]]) if len(nxt) else []

    def correction_line(keys):
        found = [states[k] for k in keys if k in states]
        if not found:
            return []
        if 'accepted' in found:
            return ['   -> correction accepted in *_trigger_corrections.csv, but the problem remains']
        if 'undecided' in found:
            return ['   -> correction proposed in *_trigger_corrections.csv: apply = yes to apply it']
        return ['   -> correction refused in *_trigger_corrections.csv']

    def shift_line(r):
        d = m[r] - r
        if d == 0:
            return [f'   -> from #{r + 1} on, the numbers agree again (behav #k = ephys #k)']
        return [f'   -> behav #{r + 1} paired with ephys #{m[r] + 1}, and so on '
                f'(behav #k = ephys #k{d:+d})']

    # Behavioural blocks with no trigger at all
    empty = {p['block'] for _, p in pairing.iterrows() if p['n_matched'] == 0}
    for block in empty:
        rows = np.flatnonzero(runs == block)
        before = paired_rows[paired_rows < rows[0]]
        t = e_on[m[before[-1]]] if len(before) else 0.0
        problems.append((t, [f'behav #{rows[0] + 1}-#{rows[-1] + 1} (a whole block, {len(rows)} '
                             f'trials) have no trigger in the recording'] + shift_after_row(rows[-1])))

    # Behavioural trials with no trigger: a trigger missing in the recording, or an extra row
    for run in _runs([r for r in np.flatnonzero(~ok) if runs[r] not in empty]):
        a, b = run[0], run[-1]
        what = (f'behav #{a + 1} has no trigger in the recording (expected at t = {_clock(est[a])})'
                if len(run) == 1 else
                f'behav #{a + 1}-#{b + 1} ({len(run)} trials) have no trigger in the recording '
                f'(expected at t = {_clock(est[a])} to {_clock(est[b])})')
        lines = [what]
        prev, nxt = paired_rows[paired_rows < a], paired_rows[paired_rows > b]
        lo = m[prev[-1]] + 1 if len(prev) else 0
        hi = m[nxt[0]] if len(nxt) else len(e_on)
        for k in [k for k in range(lo, hi) if k not in rows_of]:
            lines.append(f'   ephys #{k + 1} (t = {_clock(e_on[k])}) is unpaired there too: possibly '
                         f'the same trial, {e_on[k] - est[a]:+.2f} s off')
        problems.append((est[a], lines + shift_after_row(b)
                         + correction_line([('add', str(r + 1)) for r in run])))

    # Triggers with no behavioural trial: an extra trigger in the recording, or a missing row
    groups = segment_blocks(e_on, min_gap=design.min_inter_bloc)
    for g, (start, stop) in enumerate(groups):
        alone = [k for k in range(start, stop) if k not in rows_of]
        if not alone:
            continue
        if g in block_of_group:
            for run in _runs(alone):
                a, b = run[0], run[-1]
                what = (f'ephys #{a + 1} (t = {_clock(e_on[a])}) has no behavioural trial'
                        if len(run) == 1 else
                        f'ephys #{a + 1}-#{b + 1} ({len(run)} triggers, t = {_clock(e_on[a])} to '
                        f'{_clock(e_on[b])}) have no behavioural trial')
                problems.append((e_on[a], [what] + shift_after_trigger(b)
                                 + correction_line([('remove', _time_key(e_on[a]))])))
            continue
        if not len(paired_k) or start > paired_k[-1]:
            place = 'after the session (sound test, other session, aborted block?)'
        elif stop - 1 < paired_k[0]:
            place = 'before the session (sound test, other session, aborted block?)'
        else:
            prev = block_of_group[max(h for h in block_of_group if h < g)]
            nxt = block_of_group[min(h for h in block_of_group if h > g)]
            place = f'between blocks {prev} and {nxt}, matching no behavioural block - UNEXPLAINED'
        problems.append((e_on[start], [f'ephys #{start + 1}-#{stop} ({stop - start} triggers, t = '
                                       f'{_clock(e_on[start])} to {_clock(e_on[stop - 1])}): {place}']
                         + shift_after_trigger(stop - 1)
                         + correction_line([('remove', _time_key(e_on[start]))])))

    # Clock steps: explained by what does not depend on either clock
    dd = np.abs(e_dur[m[paired_rows]] - b_dur[paired_rows]) if len(paired_rows) else np.array([])
    step_rows = {b for _a, b, _j in steps}
    for a, b, jump in steps:
        ib, ie = b_on[b] - b_on[a], e_on[m[b]] - e_on[m[a]]
        same = paired_rows[(runs[paired_rows] == runs[b])]
        pairs = [(r, s) for r, s in zip(same[:-1], same[1:])
                 if s not in step_rows and s == r + 1 and m[s] == m[r] + 1]
        other = np.array([abs((b_on[s] - b_on[r]) - (e_on[m[s]] - e_on[m[r]])) for r, s in pairs])
        if m[a] == a and m[b] == b:
            between = f'#{a + 1} and #{b + 1}'
            interval = (f'interval #{a + 1} -> #{b + 1}: {ib:.2f} s in the behaviour, {ie:.2f} s in '
                        f'the recording')
        else:
            between = f'behav #{a + 1} and #{b + 1} (ephys #{m[a] + 1} and #{m[b] + 1})'
            interval = (f'interval behav #{a + 1} -> #{b + 1}: {ib:.2f} s, ephys #{m[a] + 1} -> '
                        f'#{m[b] + 1}: {ie:.2f} s')
        lines = [f'{lab(b)}, t = {_clock(e_on[m[b]])}: timing jumps by {jump:+.2f} s from here on',
                 f'   {interval}']
        intervals_agree = len(other) and other.max() <= design.err
        if len(other):
            lines.append(f'   the {len(other)} other intervals of the block agree within '
                         f'{other.max() * 1000:.0f} ms')
        block_dd = np.abs(e_dur[m[same]] - b_dur[same])
        if dur_col is None:
            lines.append(f'   trial durations not checked: {dur_reason}')
            verdict_line = ('   -> NOT EXPLAINED without the durations: one clock probably jumped, '
                            'check')
        elif np.nanmax(block_dd) <= DUR_TOL and intervals_agree:
            lines.append(f'   every trial duration (recording vs {dur_col!r}) agrees within '
                         f'{np.nanmax(block_dd) * 1000:.0f} ms: same trials on both sides, none '
                         f'lost or added')
            verdict_line = (f'   -> one clock jumped between {between}: the behavioural '
                            f'wall clock (most likely) or a gap in the recording. Epochs on the '
                            f'triggers are not affected.')
        else:
            lines.append(f'   trial durations (recording vs {dur_col!r}) differ by up to '
                         f'{np.nanmax(block_dd) * 1000:.0f} ms in this block')
            verdict_line = '   -> UNEXPLAINED, check'
        problems.append((e_on[m[b]], lines + [verdict_line]))

    # Pairs too far apart once the offset and drift of their piece of block are removed
    for run in _runs(np.flatnonzero(cmp > design.err)):
        a, b = run[0], run[-1]
        what = (f'{lab(a)}, t = {_clock(e_on[m[a]])}: {cmp[a] * 1000:.0f} ms off'
                if len(run) == 1 else
                f'{lab(a)} to {lab(b)}, t = {_clock(e_on[m[a]])} to {_clock(e_on[m[b]])}: '
                f'{len(run)} trials up to {np.nanmax(cmp[run]) * 1000:.0f} ms off')
        problems.append((e_on[m[a]], [what + f' (cfg.err = {design.err * 1000:.0f} ms)']))

    # Task triggers in no valid sequence: not epoched, so in none of the problems above - a warning,
    # not a problem (an incomplete trial at a block's end is common, and the pairing is not affected)
    warn = []
    if design.correct_sequence:
        rejected = ev_df[ev_df['code'].isin(list(design.original_mapping)) & (ev_df['trial'] == 0)
                         & (ev_df['correction'] != 'removed')]
        if len(rejected):
            times = ', '.join(_clock(t) for t in rejected['time_s'].to_numpy(float)[:8])
            warn.append(f'{len(rejected)} task trigger(s) in no valid sequence '
                        f'(cfg.correct_sequence), status rejected: t = {times}'
                        + (', ...' if len(rejected) > 8 else ''))

    problems.sort(key=lambda p: p[0] if np.isfinite(p[0]) else np.inf)
    durations = (f'checked, behavioural column {dur_col!r}: agree within '
                 f'{np.nanmax(dd) * 1000:.0f} ms over {np.isfinite(dd).sum()} trials'
                 if dur_col is not None else f'not checked: {dur_reason}')
    # cfg.trig_epochs may be a name, a list, or a list of lists ([['stim']]): flattened to its names
    names = _flat_names(design.trig_epochs)
    epoching = ev_df['name'].isin(names)
    n_added = int(((ev_df['correction'] == 'added') & epoching).sum())
    n_removed = int(((ev_df['correction'] == 'removed') & epoching).sum())
    applied = ([f'Corrections applied: {n_added} trigger(s) added from the behaviour, {n_removed} '
                f'removed (*_trigger_corrections.csv)'] if n_added or n_removed else [])
    header = [f'Trigger check - step02 ({", ".join(map(str, names))})',
              f'Behaviour: {len(m)} trials  |  Recording: {len(e_on)} triggers',
              f'Unpaired: {int((~ok).sum())} behavioural trial(s), {len(e_on) - int(ok.sum())} '
              f'trigger(s)',
              f'Trial durations: {durations}',
              *applied,
              '#: trials and triggers counted from 1 in time order; t: time in the recording (min:s)',
              '']
    warn = [''] + [f'Warning: {w}' for w in warn] if warn else []
    if not problems:
        return header + ['No problem.'] + warn, 0
    body = [f'{len(problems)} problem(s):']
    for i, (_t, lines) in enumerate(problems, 1):
        body += ['', f'{i}. {lines[0]}'] + lines[1:]
    return header + body + warn, len(problems)


def _clock_steps(offsets, err):
    """Where the offset between the two clocks jumps by more than `err` (cfg.err) and stays there:
    the positions i (in `offsets`) where the step lies between i-1 and i. A single late trigger
    moves one offset and not the median of the three that follow it, so it is not taken for a
    step."""
    steps = []
    for i in range(1, len(offsets)):
        before = np.median(offsets[max(0, i - 3):i])
        after = np.median(offsets[i:i + 3])
        if abs(offsets[i] - offsets[i - 1]) > err and abs(after - before) > err:
            steps.append(i)
    return steps


def _expected_times(behav, e_on, m, design):
    """Where each behavioural trial falls on the recording's clock, and the clock steps.

    Each block is cut at its clock steps (_clock_steps) and each piece gets its own offset and drift,
    fitted on its trials paired with a trigger - so that a step (a wall-clock correction on the
    stimulation PC, or an onset logged wrong) is reported where it is rather than spread over the
    whole block by a single fit. Returns (est, steps): est NaN in a block with no trial paired,
    steps a list of (last row before, first row after, jump in s).
    """
    ok = m != UNMATCHED
    b_on = behav['onset'].to_numpy(float)
    runs = behav['run'].to_numpy()
    est = np.full(len(m), np.nan)
    steps = []
    for block in pd.unique(runs):
        rows = np.flatnonzero(runs == block)
        paired = rows[ok[rows]]
        if not len(paired):
            continue
        offsets = e_on[m[paired]] - b_on[paired]
        cuts = _clock_steps(offsets, design.err)
        steps += [(paired[i - 1], paired[i], offsets[i] - offsets[i - 1]) for i in cuts]
        # the rows of each piece: from the row after the previous step up to the next one
        bounds = [rows[0]] + [paired[i] for i in cuts] + [rows[-1] + 1]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            piece = rows[(rows >= lo) & (rows < hi)]
            fit = piece[ok[piece]]
            x0 = b_on[fit[0]]   # onsets taken from the piece's first: they may be epoch timestamps
            if len(fit) >= 3:
                # fitted again without the pairs far off the line: a single trial paired with its
                # neighbour's trigger is seconds off, and would otherwise tilt the line enough to put
                # every other pair of the piece past cfg.err
                x, y = b_on[fit] - x0, e_on[m[fit]]
                slope, offset = np.polyfit(x, y, 1)
                for _ in range(2):
                    res = np.abs(y - (slope * x + offset))
                    inliers = res <= max(design.err, 3 * np.median(res))
                    if inliers.sum() < 3 or inliers.all():
                        break
                    slope, offset = np.polyfit(x[inliers], y[inliers], 1)
                est[piece] = slope * (b_on[piece] - x0) + offset
            else:
                est[piece] = b_on[piece] + np.median(e_on[m[fit]] - b_on[fit])
    return est, steps


def _save_comparison(log_path, behav, e_on, e_dur, m, est, steps, per_block, pairing, ev_df,
                     dur_col, dur_reason, states, output_path, design):
    """The comparison table and figure, at the paths step02 writes them to, and the issues file.

    One row per behavioural trial. behav_diff / ephy_diff / cmp_raw are what step02 writes (times
    against the first matched trial, and their absolute difference); cmp is the difference once the
    offset and clock drift of its BLOCK are removed - a straight line fitted per block, and per piece
    of block between its clock steps (_expected_times), so that a wall-clock step does not show on
    every trial after it. cfg.err is checked on cmp.

    The issues file (<cmp_triggers>_issues.txt, _trigger_issues) says where each problem is, and
    what it means: the figure only counts them, and points to it.
    """
    logger = setup_logger('functions - save_comparison', log_path)
    ok = m != UNMATCHED
    b_on = behav['onset'].to_numpy(float)
    ephy = np.full(len(m), np.nan)
    ephy[ok] = e_on[m[ok]]
    first = np.flatnonzero(ok)[0]
    behav_diff = b_on - b_on[first]
    ephy_diff = ephy - ephy[first]
    cmp_raw = np.abs(ephy_diff - behav_diff)
    cmp = np.abs(ephy - est)

    tab = pd.DataFrame({
        'block': behav['run'].to_numpy(),
        'behav_onset': b_on,
        'ephy_onset': ephy,
        'trigger_index': np.where(ok, m, -1),
        'behav_diff': behav_diff,
        'ephy_diff': ephy_diff,
        'cmp_raw': cmp_raw,     # |ephys - behav| against the first matched trial, drift included
        'cmp': cmp,             # the same, offset and drift of the block removed: what cfg.err is checked on
    })
    tab.to_csv(output_path, sep=',', index=False)
    blocks_path = output_path.replace('.csv', '_blocks.csv')
    blocks = pairing.merge(per_block, on='block', how='left') if len(per_block) else pairing
    blocks.to_csv(blocks_path, sep=',', index=False)
    logger.info(f'Comparison saved in {output_path}, per block in {blocks_path}', extra={'to_console': False})

    # The issues file: always written, so that one saying 'No problem.' says the check ran
    issues_path = output_path.replace('.csv', '_issues.txt')
    lines, n_problems = _trigger_issues(behav, e_on, e_dur, m, pairing, cmp, est, steps, ev_df,
                                        dur_col, dur_reason, states, design)
    with open(issues_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    if n_problems:
        logger.warning(f'{n_problems} trigger problem(s), listed in {issues_path}')
    else:
        logger.info(f'No trigger problem ({issues_path})')

    fig, (ax, ax_t) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={'height_ratios': [2, 1]})
    rows = np.arange(1, len(m) + 1)
    ax.plot(rows, cmp_raw, color='0.6', label='raw difference')
    ax.plot(rows, cmp, color='C0', label='offset and drift of the block removed')
    late = np.flatnonzero(cmp > design.err)
    ax.plot(rows[late], cmp[late], 'ro', label='> cfg.err' if len(late) else None)
    for r in np.flatnonzero(~ok):
        ax.axvline(r + 1, color='C3', alpha=0.5, linewidth=1)
    for _a, b, _jump in steps:
        ax.axvline(b + 0.5, color='C1', linestyle='--', linewidth=1)
    ax.axhline(design.err, color='r', linestyle=':', linewidth=1)
    ax.set_xlabel('behavioural row (from 1) - red line: no trigger, orange dashes: clock step')
    ax.set_ylabel('|ephys - behav| (s)')
    ax.legend(fontsize=8)
    title = (f'{len(m)} behavioural trials, {len(e_on)} triggers, {int(ok.sum())} paired\n'
             + (f'{n_problems} PROBLEM(S), see *_issues.txt' if n_problems else 'no trigger problem'))
    ax.set_title(title, fontsize=9, color='C3' if n_problems else 'black')

    # Timeline: the triggers of the recording, and the behavioural trials put on its clock
    paired_k = np.zeros(len(e_on), bool)
    paired_k[m[ok]] = True
    ax_t.plot(e_on[paired_k] / 60, np.ones(paired_k.sum()), '|', color='0.5', markersize=12)
    ax_t.plot(e_on[~paired_k] / 60, np.ones((~paired_k).sum()), 'x', color='C3', markersize=8)
    ax_t.plot(est[ok] / 60, np.zeros(ok.sum()), '|', color='0.5', markersize=12)
    ax_t.plot(est[~ok] / 60, np.zeros((~ok).sum()), 'x', color='C3', markersize=8)
    if (~paired_k).sum() + (~ok).sum() <= 10:   # labelled when few enough to stay readable
        for k in np.flatnonzero(~paired_k):
            ax_t.annotate(f'#{k + 1}', (e_on[k] / 60, 1), xytext=(0, 6),
                          textcoords='offset points', fontsize=7, color='C3', ha='center')
        for r in np.flatnonzero(~ok):
            ax_t.annotate(f'row {r + 1}', (est[r] / 60, 0), xytext=(0, -12),
                          textcoords='offset points', fontsize=7, color='C3', ha='center')
    ax_t.set_yticks([0, 1], ['behaviour\n(on the recording clock)', 'triggers'], fontsize=8)
    ax_t.set_ylim(-0.6, 1.6)
    ax_t.set_xlabel('time in the recording (min) - red x: unpaired')
    fig.tight_layout()
    stamp(fig)
    fig.savefig(output_path.replace('.csv', '.png'))
    plt.close(fig)
    logger.info(f'Figure saved in {output_path.replace(".csv", ".png")}')


def compare_behavior_aligned(log_path, ev_df, paths, behav_file, table, design):
    """Read the behavioural file, and pair its trials with the epoching triggers.

    Returns (behav_data, m, proposals, ctx): behav_data as behavior.save_behavior wrote it; m, for
    each of its rows, the index of its trigger among select_epoching_events(ev_df), or UNMATCHED; the
    corrections the problems call for (_propose_corrections), whose decisions so far are read in
    `table` (the corrections table); and what the window of ask_corrections draws. behav_data and m
    are None when the recording has no behavioural file.
    """
    logger = setup_logger('functions - compare_behavior_aligned', log_path)
    if not behav_file or not os.path.isfile(paths['behav']):
        named = behav_file or 'the preproc table leaves that cell empty'
        logger.info(f'No behavioural file for this recording ({named}): nothing to compare the '
                    f'trigger timings against')
        return None, None, _NO_PROPOSAL, None

    check_cmp_config(log_path, design)
    behav_raw = load_table(paths['behav'])
    logger.info(f'Behav file is of shape {np.shape(behav_raw)}', extra={'to_console': False})
    behav_raw = select_trials(log_path, behav_raw, design.correct_trials_behav,
                                   'correct_trials_behav', 'behav_raw')
    behav_data = save_behavior(log_path, behav_raw, paths['behav_output'], design)
    anchors = select_epoching_events(log_path, ev_df, design)

    if design.cmp_behav_ref:
        # The behavioural clock restarts at every trial: no onset to align on. The comparison of
        # behavior.compare_behav_ephy, and a positional pairing (the last trials of the longer side
        # left out)
        logger.warning('cfg.cmp_behav_ref is set: the behavioural times are within-trial, '
                       'match_session cannot align them. Falling back on a positional pairing')
        compare_behav_ephy(log_path, behav_data, ev_df, paths['cmp_triggers'], design,
                           measured_drift_ppm=measure_source_clock_drift(paths['data_file']))
        m = np.full(len(behav_data), UNMATCHED)
        n = min(len(behav_data), len(anchors))
        m[:n] = np.arange(n)
        return behav_data, m, _NO_PROPOSAL, None

    onsets = behav_data['cmp_ephy'].to_numpy(float)
    behav = pd.DataFrame({'run': _behav_blocks(log_path, behav_data, onsets, design),
                          'onset': onsets, 'duration': np.nan})
    e_on = anchors['time_s'].to_numpy(float)
    e_dur = _ephys_durations(log_path, ev_df, anchors, design)
    logger.info(f'Aligning {len(behav)} behavioural trials with {len(e_on)} epoching triggers '
                f'(match_session, min_gap = cfg.min_inter_bloc = {design.min_inter_bloc} s)', extra={'to_console': False})
    # A first pairing on the intervals alone finds the behavioural column holding the trial
    # durations, if there is one; the pairing is then redone with the durations too
    m, pairing, unused = match_session(behav, e_on, np.full(len(e_on), np.nan),
                                       min_gap=design.min_inter_bloc)
    dur_col, b_dur, dur_reason = _duration_column(log_path, behav_data, e_dur, m, design)
    if dur_col is not None:
        behav['duration'] = b_dur
        m, pairing, unused = match_session(behav, e_on, e_dur, min_gap=design.min_inter_bloc)
    for _, p in pairing.iterrows():
        logger.info(f"Block {p['block']}: {p['n_matched']} of {p['n_behav']} trials matched, on "
                    f"trigger group(s) {p['trigger_groups']} ({p['n_triggers']} triggers)")
    unmatched_rows = np.flatnonzero(m == UNMATCHED)
    if len(unmatched_rows):
        logger.warning(f'{len(unmatched_rows)} behavioural trial(s) with no trigger: rows '
                       f'{(unmatched_rows + 1).tolist()} (from 1)')
    if (m != UNMATCHED).sum() == 0:
        logger.error('No behavioural trial could be paired with a trigger')
        return behav_data, m, _NO_PROPOSAL, None

    with warnings.catch_warnings():
        # without a duration column the durations are all NaN, and so are their statistics
        warnings.simplefilter('ignore', RuntimeWarning)
        summary, per_block = match_qc(behav, e_on, e_dur, m)
    logger.info(f'Alignment quality: {summary}', extra={'to_console': False})
    if len(per_block):
        logger.info(f'Per block:\n{per_block.to_string(index=False)}', extra={'to_console': False})
    fatal, notes = match_verdict(summary, per_block, unused)
    for f in fatal:
        logger.warning(f'Alignment: {f}')
    for n in notes:
        logger.info(f'Alignment: {n}')
    if not fatal:
        logger.info('Alignment: correspondence established')
    est, steps = _expected_times(behav, e_on, m, design)
    proposals = _propose_corrections(log_path, behav, e_on, e_dur, m, est, dur_col, anchors, ev_df,
                                     pairing, design)
    decided = {correction_key(row): row['apply'] for _, row in table.iterrows()}
    words = {'': 'undecided', 'no': 'refused', 'yes': 'accepted'}
    states = {key: words[decided.get(key, '')]
              for key in (correction_key(row) for _, row in proposals.iterrows())}
    _save_comparison(log_path, behav, e_on, e_dur, m, est, steps, per_block, pairing, ev_df,
                     dur_col, dur_reason, states, paths['cmp_triggers'], design)
    return behav_data, m, proposals, dict(e_on=e_on, m=m, est=est)


def events_table(log_path, events, removed, added, event_desc, event_source, stim_details, sfreq,
                 design):
    """Every event, with where it came from and which trigger sequence it belongs to.

    The trigger sequences are validated on `events`, the corrected events (apply_corrections); the
    `removed` ones are kept, in no trial, and say so in the column `correction` - as the added ones
    do, whose source is then the behaviour. A stimulus-channel event also says which channel it was
    read on, and how long its pulse lasted.
    """
    trial, good = extract_good_trials(log_path, events, design)
    every = np.vstack([events, removed])
    trial = np.r_[trial, np.zeros(len(removed), int)]
    good = np.r_[good, np.zeros(len(removed), bool)]
    correction = ['added' if (int(s), int(c)) in added else '' for s, c in events[:, [0, 2]]] \
        + ['removed'] * len(removed)
    order = np.argsort(every[:, 0], kind='stable')
    every, trial, good = every[order], trial[order], good[order]
    correction = [correction[i] for i in order]
    details = [stim_details.get((int(s), int(c)), (None, None)) for s, c in every[:, [0, 2]]]
    return pd.DataFrame({
        'sample': every[:, 0].astype(int),
        'time_s': np.round(every[:, 0] / sfreq, 4),
        'prev': every[:, 1].astype(int),
        'code': every[:, 2].astype(int),
        'name': [event_desc.get(int(c), str(int(c))) for c in every[:, 2]],
        'source': ['behaviour' if fix == 'added' else event_source.get(int(c), '')
                   for c, fix in zip(every[:, 2], correction)],
        'channel': [ch for ch, _d in details],
        'pulse_duration_s': [d for _ch, d in details],
        'trial': trial,
        'good_trial': good,
        'correction': correction,
    })


def assign_trials_aligned(log_path, ev_df, m, design):
    """assign_trials, with behav_trial taken from the pairing m instead of the trial order.

    assign_trials numbers the trial events in time order and attaches the other events of each trial
    to it; with no behaviour (n_behav=None) that number is simply the trial's rank among the
    epoching triggers - the index match_session pairs, plus one. It is translated here into the row
    of the behaviour paired with it: an epoching trigger paired with none is 'unmatched'.
    """
    logger = setup_logger('functions - assign_trials_aligned', log_path)
    ev = assign_trials(log_path, ev_df, design)
    if m is None:
        return ev.assign(trial_status=np.where(ev['correction'] == 'removed', 'removed',
                                               ev['trial_status']))
    n_anchors = len(select_epoching_events(log_path, ev_df, design))
    lookup = np.zeros(n_anchors + 1, dtype=int)     # trigger rank (from 1) -> behavioural row (from 1)
    for row, k in enumerate(m):
        if k != UNMATCHED:
            lookup[k + 1] = row + 1
    found = ev['behav_trial'].to_numpy(int)
    behav_trial = lookup[found]
    status = ev['trial_status'].to_numpy(object).copy()
    status[behav_trial > 0] = 'good'
    status[(found > 0) & (behav_trial == 0)] = 'unmatched'
    removed = (ev['correction'] == 'removed').to_numpy()
    status[removed] = 'removed'
    behav_trial[removed] = 0
    logger.info(f'{int((lookup > 0).sum())} trials paired with the behaviour ({n_anchors} trial '
                f'events found, {len(m)} behavioural trials); events by status: '
                f'{pd.Series(status).value_counts().to_dict()}')
    return ev.assign(behav_trial=behav_trial, trial_status=status)
