"""One HTML page per recording, and an index of the study: what the steps found, on one page.

    <derivatives>/sub-XX/ses-XX/sub-XX_ses-XX_task-<task>_report.html   a session of the task, its runs
    <derivatives>/report_<task>.html                                     the index: one row per run

Everything is read from what the steps wrote - the tracking table (functions/tracking.py), the files
of each run and the step logs -, nothing computed again: the page of a recording processed before
it existed is written all the same (report.py, `seegma-preproc report`). Each step writes the pages of
the sessions it processed, and the index, at its end (Runs.summary). A page that cannot be written
never stops a step: the console says so.

The pages name a subject by its number: the tracking table and the logs are written through
redaction (redaction.py), the files are named after their BIDS run.
"""
import glob
import re

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from redaction import redact
from seegma.report import Report
from .paths import get_bids_paths
from .tracking import STEPS, _read, prefix, table_path

__all__ = ['write_reports', 'report_path', 'index_path', 'current_rows', 'log_warnings']

# A record of a log file: '2026-11-19 12:15:58 - main - step03 - WARNING - message'
_RECORD = re.compile(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d - .*? - (DEBUG|INFO|WARNING|ERROR|CRITICAL) - (.*)$')
# The header each step writes for a run (logger_config.initialise_logger_step): its first line
_HEADER = re.compile(r' - INFO - _{20,}$')
# A figure's title, by its name (the first that matches)
_TITLES = [(re.compile(r'_cmp_triggers_.*_blocks'), 'Triggers against the behaviour, by block'),
           (re.compile(r'_cmp_triggers_'), 'Triggers against the behaviour'),
           (re.compile(r'_PSD_session'), 'Spectra of the session, good channels'),
           (re.compile(r'_electrode_names\.png$'), 'Electrode names, recording against anatomy'),
           (re.compile(r'_contacts_kept\.png$'), 'IEDs per minute, contacts kept'),
           (re.compile(r'_contacts\.png$'), 'IEDs per minute, every contact'),
           (re.compile(r'_bad_epochs-\d+_ied\.png$'), 'IEDs in the epochs'),
           (re.compile(r'_bad_epochs-\d+\.png$'), 'Epochs rejected, figure'),
           (re.compile(r'_bipolar_ied-'), 'IEDs detected, bipolar channels')]
# Where a figure goes on the page, by its name
_FIGURES = [('Triggers and behaviour', re.compile(r'_cmp_triggers_')),
            ('Channels', re.compile(r'_PSD_session|_contacts(_kept)?\.png$|_electrode_names\.png$')),
            ('Rejection', re.compile(r'_bad_epochs|_bipolar_ied-'))]


def report_path(layout, subject, session):
    """The page of a session of the task: <derivatives>/sub-XX/ses-XX/sub-XX_ses-XX_task-<task>_report.html."""
    folder = layout.bids_root / 'derivatives' / layout.pipeline / subject / f'ses-{session}'
    return str(folder / f'{subject}_ses-{session}_task-{layout.task}_report.html')


def index_path(layout):
    """The index of the study's recordings of the task: <derivatives>/report_<task>.html."""
    return str(layout.bids_root / 'derivatives' / layout.pipeline / f'report_{layout.task}.html')


def current_rows(layout):
    """The last row of each run of this study and task in the tracking table - the current version
    of its preprocessing -, sorted by subject, session and run."""
    table = _read(table_path(layout))
    if table.empty or 'task' not in table:
        return table
    table = table[(table['study'] == layout.study) & (table['task'] == layout.task)]
    table = table.groupby(['subject', 'session', 'run'], sort=False).tail(1)
    return table.sort_values(['subject', 'session', 'run']).reset_index(drop=True)


def _run_paths(layout, row):
    """The BIDS paths of the run of a tracking row, its base name, the session's base name, the
    folder of its logs."""
    number, ses = row['subject'].replace('sub-', '', 1), row['session']
    run = get_bids_paths(number, ses, row['run'], layout)
    session = get_bids_paths(number, ses, None, layout)
    logs = os.path.join(str(run['deriv_root']), row['subject'], f'ses-{ses}')
    return run, run['bids'].basename, session['bids'].basename, logs


def log_warnings(log_path):
    """[(level, message)] of the WARNING and ERROR records of the last time a step ran on this run
    (after the last header in its log), a traceback cut to its first line."""
    if not os.path.isfile(log_path):
        return []
    with open(log_path, encoding='utf-8', errors='replace') as f:
        lines = f.read().split('\n')
    starts = [i for i, line in enumerate(lines) if _HEADER.search(line)]
    out, current = [], None
    for line in lines[starts[-1] if starts else 0:]:
        match = _RECORD.match(line)
        if match:
            current = None
            if match.group(1) in ('WARNING', 'ERROR', 'CRITICAL'):
                current = [match.group(1), match.group(2)]
                out.append(current)
        elif current is not None and line.startswith('Traceback'):
            current[1] += ' (traceback in the log)'
            current = None                          # the traceback itself stays in the log
        elif current is not None and line.strip():
            current[1] += '\n' + line                # a message of several lines
    seen, unique = set(), []
    for level, message in out:
        if (level, message) not in seen:
            seen.add((level, message))
            unique.append((level, redact(message)))
    return unique


def _value(row, column):
    value = row.get(column, '')
    return '' if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _number(row, column):
    try:
        return float(_value(row, column))
    except ValueError:
        return np.nan


def _true(table, column):
    """The rows of `table` whose `column` says True (False everywhere when it has no such column)."""
    if column not in table:
        return pd.Series(False, index=table.index)
    return table[column].astype(str).str.lower() == 'true'


def _ran(row, step):
    return bool(_value(row, f'{prefix(step)}_date'))


def _decision_counts(path):
    """{reason: number of epochs rejected for it} of a step06 decision table."""
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    bad = table[table['bad'].str.lower() == 'true'] if 'bad' in table else table.iloc[0:0]
    reasons = bad['reason'].replace('', 'by eye') if 'reason' in bad else pd.Series(dtype=str)
    return reasons.value_counts().to_dict()


def _recording_page(layout, subject, session, rows, run_label=None):
    """The Report of one session of the task: `rows`, the current tracking rows of its runs."""
    page = Report(f'{subject} · session {session} · {layout.task}', interactive=False)
    runs = [_run_paths(layout, row) for _, row in rows.iterrows()]
    multi = len(rows) > 1

    def title(text, run):
        return f'{text}, run {run}' if multi else text

    # --- the recording: its runs, the steps that ran, with which code and configuration
    table = pd.DataFrame([{'run': r['run'], 'label': run_label(r['run']) if run_label else '',
                           **{step: _value(r, f'{prefix(step)}_date')[:16] or '-' for step in STEPS}}
                          for _, r in rows.iterrows()])
    page.add_table(table.loc[:, (table != '').any()], 'Steps run', section='Recording')
    used = sorted({(_value(r, f'{prefix(s)}_code'), _value(r, f'{prefix(s)}_cfg')) for _, r in rows.iterrows()
                   for s in STEPS if _ran(r, s)})
    page.add_table(pd.DataFrame(used, columns=['code', 'configuration (derivatives/<pipeline>/configs/)']),
                   'Code and configuration', section='Recording')

    # --- the warnings and errors of the last run of each step
    found = []
    for (_, row), (_, base, _, logs) in zip(rows.iterrows(), runs):
        for step in STEPS:
            for level, message in log_warnings(os.path.join(logs, f'{base}_{step}.log')):
                found.append({'run': row['run'], 'step': step, 'level': level, 'message': message})
    if found:
        page.add_table(pd.DataFrame(found).drop(columns=[] if multi else ['run']), 'Warnings and errors',
                       caption='From the step logs, the last time each step ran.', wrap=True)
    else:
        page.add_text('None in the step logs.', 'Warnings and errors')

    # --- step02: triggers and behaviour
    task_rows = [(row, paths) for (_, row), paths in zip(rows.iterrows(), runs) if _ran(row, 'step02')]
    if task_rows:
        section = 'Triggers and behaviour'
        page.add_table(pd.DataFrame([{
            'run': row['run'], 'events': _value(row, 's02_n_events'),
            'trials kept': _value(row, 's02_n_good_trials'), 'unmatched': _value(row, 's02_n_unmatched'),
            'triggers added': _value(row, 's02_triggers_added'), 'triggers removed': _value(row, 's02_triggers_removed'),
            'corrections to decide': _value(row, 's02_corrections_pending'),
            'intervals': _value(row, 's02_intervals')} for row, _ in task_rows]), 'Trials', section=section)
        for row, (paths, base, _, _) in task_rows:
            for issues in sorted(glob.glob(os.path.join(str(paths['beh_deriv']), f'{base}_*_issues.txt'))):
                with open(issues, encoding='utf-8', errors='replace') as f:
                    page.add_pre(redact(f.read().strip()), title('Trigger check', row['run']), section=section)

    # --- step01 and step03: the channels
    if any(_ran(r, 'step01') or _ran(r, 'step03') for _, r in rows.iterrows()):
        section = 'Channels'
        page.add_table(pd.DataFrame([{
            'run': r['run'], 'bad (session)': _value(r, 's03_bad_channels'),
            'decided by': _value(r, 's03_method'), 'proposed, with reasons': _value(r, 's03_auto_reasons'),
            'dropped at step01': _value(r, 's01_channels_dropped'),
            'samples interpolated': _value(r, 's01_extreme_samples'),
            'on': _value(r, 's01_extreme_channels')} for _, r in rows.iterrows()]), 'Bad channels', section=section,
            caption='A channel bad in one run is bad in every run of the session. Samples interpolated: '
                    'above cfg.thresh_extremes (step01).')
        for (_, row), (paths, base, _, _) in zip(rows.iterrows(), runs):
            tsv = os.path.join(str(paths['ieeg_deriv']), f'{base}_bad_channels.tsv')
            if os.path.isfile(tsv):
                table = pd.read_csv(tsv, sep='\t', dtype=str, keep_default_na=False)
                flagged = table[_true(table, 'proposed') | _true(table, 'bad')]
                if len(flagged):
                    keep = [c for c in ('channel', 'type', 'reason', 'bad_fraction', 'proposed', 'bad') if c in flagged]
                    page.add_table(flagged[keep], title('Channels proposed or bad', row['run']), section=section,
                                   caption=f'{os.path.basename(tsv)} holds every measure of every channel.')

    # --- step05_B: the epochs
    epoch_rows = [r for _, r in rows.iterrows() if _ran(r, 'step05_B')]
    if epoch_rows:
        page.add_table(pd.DataFrame([{
            'run': r['run'], 'set': _value(r, 's05_epochs_set'), 'montage': _value(r, 's05_montage'),
            'bands': _value(r, 's05_bands'), 'epochs': _value(r, 's05_n_epochs'),
            'events at the edges': _value(r, 's05_n_events_at_edges'), 'baselines': _value(r, 's05_baselines'),
            'channels left out': _value(r, 's05_channels_excluded')} for r in epoch_rows]),
            'Epochs', section='Epochs')

    # --- step06: the epochs rejected
    judged = [(row, paths) for (_, row), paths in zip(rows.iterrows(), runs) if _ran(row, 'step06')]
    if judged:
        table = []
        for row, (paths, base, _, _) in judged:
            n, rejected = _number(row, 's06_n_epochs'), _number(row, 's06_n_rejected')
            decision = _value(row, 's06_decision')
            tables = glob.glob(os.path.join(str(paths['ieeg_deriv']), f'{base}_*_bad_epochs-{decision}.tsv'))
            reasons = _decision_counts(tables[0]) if decision and tables else {}
            table.append({'run': row['run'], 'decision': decision, 'epochs': _value(row, 's06_n_epochs'),
                          'proposed': _value(row, 's06_n_proposed'), 'rejected': _value(row, 's06_n_rejected'),
                          'rejected %': round(100 * rejected / n, 1) if n else np.nan,
                          'by reason': ', '.join(f'{k}: {v}' for k, v in sorted(reasons.items()))})
        page.add_table(pd.DataFrame(table), 'Epochs rejected', section='Rejection')

    # --- the figures the steps drew for these runs and this session
    decisions = {r['run']: (_value(r, 's05_epochs_set'), _value(r, 's06_decision')) for _, r in rows.iterrows()}
    folders = {str(p['ieeg_deriv']) for p, _, _, _ in runs} | {str(p['beh_deriv']) for p, _, _, _ in runs}
    names_figure = os.path.join(str(runs[0][0]['deriv_root']), subject, f'{subject}_electrode_names.png')
    figures = sorted({path for f in folders for path in glob.glob(os.path.join(f, '*.png'))})
    figures = [p for p in figures if any(os.path.basename(p).startswith(b) for _, b, _, _ in runs)
               or any(os.path.basename(p).startswith(s + '_') for _, _, s, _ in runs)]
    if os.path.isfile(names_figure):
        figures.append(names_figure)
    for path in figures:
        name = os.path.basename(path)
        bad_epochs = re.search(r'_run-(\w+?)_.*-(\d+)_bad_epochs-(\d+)', name)
        current = decisions.get(bad_epochs.group(1)) if bad_epochs else None
        if current and all(current) and current != (bad_epochs.group(2), bad_epochs.group(3)):
            continue        # a figure of an earlier set or decision: in the files below, not on the page
        section = next((s for s, pattern in _FIGURES if pattern.search(name)), 'Other figures')
        label = next((t for pattern, t in _TITLES if pattern.search(name)), os.path.splitext(name)[0])
        run = re.search(r'_run-(\w+?)_', name)
        page.add_image(path, title(label, run.group(1)) if run else label, section=section, caption=name)

    # --- where the files are
    root = str(runs[0][0]['deriv_root'])
    files = sorted({os.path.relpath(p, root) for _, b, s, logs in runs
                    for folder in folders | {logs} for p in glob.glob(os.path.join(folder, '*'))
                    if os.path.isfile(p) and (os.path.basename(p).startswith(b) or os.path.basename(p).startswith(s + '_'))})
    page.add_pre('\n'.join(files), 'Files', section='Files')
    return page


def write_reports(layout, sessions=None, run_label=None, logger=None):
    """Write the page of each session of the task in `sessions` ({(subject 'sub-XX', session 'XX')};
    None: every session of the tracking table), then the index. Returns the paths written; a page
    that fails is said through `logger` (or the console) and left out, never raised."""
    logger = logger or setup_logger('functions - recording_report')
    written = []
    try:
        rows = current_rows(layout)
    except Exception as error:
        logger.warning(f'Reports not written: the tracking table could not be read ({type(error).__name__}: {error})')
        return written
    if rows.empty:
        return written
    keys = sorted(set(zip(rows['subject'], rows['session'])))
    for subject, session in keys if sessions is None else sorted(set(sessions) & set(keys)):
        try:
            page = _recording_page(layout, subject, session,
                                   rows[(rows['subject'] == subject) & (rows['session'] == session)], run_label)
            written.append(page.save(report_path(layout, subject, session)))
        except Exception as error:
            logger.warning(f'Report of {subject} ses-{session} not written ({type(error).__name__}: {error})')
    try:
        written.append(_index(layout, rows).save(index_path(layout)))
    except Exception as error:
        logger.warning(f'Index of the reports not written ({type(error).__name__}: {error})')
    return written


def _index(layout, rows):
    """The Report holding one row per run of the task, linked to the page of its session."""
    page = Report(f'{layout.study} · {layout.task}: recordings', interactive=False)
    index_dir = os.path.dirname(index_path(layout))
    table = []
    for _, row in rows.iterrows():
        _, base, _, logs = _run_paths(layout, row)
        n, rejected = _number(row, 's06_n_epochs'), _number(row, 's06_n_rejected')
        dates = [_value(row, f'{prefix(s)}_date') for s in STEPS if _ran(row, s)]
        last = max(zip(dates, [s for s in STEPS if _ran(row, s)]))[1] if dates else ''
        page_path = report_path(layout, row['subject'], row['session'])
        table.append({
            'subject': row['subject'], 'session': row['session'], 'run': row['run'], 'last step': last,
            'bad channels': _number(row, 's03_n_bad'), 'trials kept': _number(row, 's02_n_good_trials'),
            'unmatched': _number(row, 's02_n_unmatched'), 'epochs': n, 'rejected': rejected,
            'rejected %': round(100 * rejected / n, 1) if n else np.nan,
            'warnings': sum(len(log_warnings(os.path.join(logs, f'{base}_{s}.log'))) for s in STEPS),
            'page': os.path.relpath(page_path, index_dir) if os.path.isfile(page_path) else ''})
    table = pd.DataFrame(table)
    table = table.loc[:, [c for c in table if c in ('subject', 'session', 'run', 'page') or table[c].notna().any()]]
    page.add_table(table, 'Recordings', links={'subject': 'page'}, sortable=True, digits=6,
                   caption='The current preprocessing of each run (the last row of the tracking table). '
                           'Click a column to sort by it, a subject to open its page.')
    return page
