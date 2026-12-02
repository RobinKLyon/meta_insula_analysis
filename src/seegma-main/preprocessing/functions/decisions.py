"""step06: the decisions already taken on a session, listed, shown again, or made the last one again.

    session_entries     what a session was judged with: one entry per number of decision, or, for the
                        decisions written before numbers stood for settings, per rank in the bad
                        epochs file of each run
    entries_text        those entries in words, for the terminal
    review_entry        an entry shown in the viewer, run after run: nothing written
    restore_entry       an entry made the last decision of its runs again: one line per run in the
                        bad epochs file, what analyses read by (seegma.io.epochs.last_decision)
    manage_decisions    what `--decisions`, `--review N` and `--restore N` run (config.requested_decisions)

A line of the bad epochs file is one run of step06. An entry leaves out the lines that took no
decision: a decision kept as it was, one restored.
"""
from dataclasses import dataclass, field

from ._common import *  # shared imports (os, np, pd, mne, setup_logger, re, ...)
from ._common import can_show_windows
from .config import parse_runs
from .epochs_quality import (_sidecar, bad_epochs_path, decision_log, detector_words, log_bad_epochs,
                             number_of_decision)
from .paths import get_sub_session_paths, sessions_of
from .step06 import night_summary, restorable_run, review_night_run, review_task_run, session_decisions
from .step06 import night_ied_stages, night_summary_path
from .tracking import step06_results
from seegma.io.epochs import decision_clean

__all__ = ['Entry', 'session_entries', 'entries_text', 'review_entry', 'restore_entry', 'manage_decisions']

# What a line says of the settings, and how the list says it
_WORDS = (('bad_epochs_ied_share', 'IED share'), ('bad_epochs_min_ied', 'min IED'),
          ('bad_epochs_ied_margin', 'IED margin'), ('bad_epochs_artefact_share', 'artefact share'),
          ('bad_epochs_min_artefact', 'min artefact'), ('bad_epochs_robust_sd', 'robust SD'))


@dataclass
class Entry:
    """What a session was judged with once. `index`: its place in the list, what the user names;
    `runs` {run: the number of its decision}, `date` its first line, `settings` what that line says,
    `words` {run: the detector its line names}, `rewritten` the runs whose table was written again by
    a later run of the step: its epochs rejected are the same, its other columns those of that later
    run; `current` the runs for which it is the last decision."""
    index: int
    runs: dict
    date: str
    settings: str
    words: dict = field(default_factory=dict)
    rewritten: list = field(default_factory=list)
    current: list = field(default_factory=list)

    def number(self):
        """The number of its decision, when its runs share one."""
        numbers = set(self.runs.values())
        return numbers.pop() if len(numbers) == 1 else None


def _took_a_decision(line):
    """Whether a line of the bad epochs file is a decision: not a decision kept as it was, nor restored."""
    settings = line['settings']
    return not settings.startswith('restored:') and \
        not (settings.startswith('kept:') and 'changed in the viewer' not in settings)


def _numbered_by_settings(paths, number):
    """Whether a decision was written since a number stands for settings: its .json says all of them."""
    return 'RobustSd' in (_sidecar(bad_epochs_path(paths, number)).get('Proposal') or {})


def session_entries(run_decisions):
    """(entries, aligned): the Entry of a session, oldest first, from the bad epochs file of each of its
    runs (`run_decisions` [(run, paths of its decisions)]). A decision numbered by its settings is its
    entry, the same number in every run. An older one goes by rank: the n-th decision of each run,
    `aligned` False when the runs do not hold as many of them, the ranks meaning nothing then."""
    found, ranks = {}, set()
    logs = {}
    for run, paths in run_decisions:
        lines = logs[run] = decision_log(paths)
        rank = 0
        for k, line in enumerate(lines):
            if not _took_a_decision(line):
                continue
            if _numbered_by_settings(paths, line['file']):
                key = (1, int(line['file']))
            else:
                rank += 1
                key = (0, rank)
            entry = found.setdefault(key, Entry(0, {}, line['date'], line['settings']))
            entry.runs[run] = line['file']
            entry.date = min(entry.date, line['date'])
            entry.words[run] = detector_words(line['settings'])
            later = [other for other in lines[k + 1:] if _took_a_decision(other)]
            if key[0] == 0 and any(other['file'] == line['file'] for other in later):
                entry.rewritten.append(run)
        ranks.add(rank)
    entries = sorted(found.values(), key=lambda entry: entry.date)
    for index, entry in enumerate(entries, start=1):
        entry.index = index
    for run, lines in logs.items():
        if lines:
            _mark_current(entries, run, lines[-1])
    return entries, len(ranks) < 2


def _mark_current(entries, run, line):
    """Say which entry is the last decision of `run`: the one a restored line names, else the latest
    with its number."""
    named = re.search(r'\(entry (\d+)\)', line['settings'])
    holding = [entry for entry in entries if entry.runs.get(run) == line['file']]
    if named:
        holding = [entry for entry in holding if entry.index == int(named.group(1))] or holding
    if holding:
        holding[-1].current.append(run)


def _span(runs):
    """'01-12', or '01, 03' when they do not follow each other."""
    numbers = sorted(int(run) for run in runs)
    if len(numbers) > 1 and numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f'{numbers[0]:02d}-{numbers[-1]:02d}'
    return ', '.join(f'{n:02d}' for n in numbers)


def _settings_words(entry):
    """The settings of an entry in a line: its detector, then the thresholds its line gives."""
    words = sorted({w for w in entry.words.values() if w})
    parts = list(words)
    for name, word in _WORDS:
        found = re.search(rf'\b{name}=([^,]+)', entry.settings)
        if found:
            parts.append(f'{word} {found.group(1)}')
    return ', '.join(parts) or entry.settings


def entries_text(entries, aligned, n_runs):
    """The entries of a session, a line each, the number the user names first."""
    lines = []
    for entry in entries:
        number = entry.number()
        label = f'decision {number}' if number else 'decisions ' + '/'.join(sorted(set(entry.runs.values()), key=int))
        current = ''
        if entry.current:
            current = '   <- last' + ('' if len(entry.current) == n_runs else f' (runs {_span(entry.current)})')
        lines.append(f'  {entry.index:>2}  {entry.date[:16]}  runs {_span(entry.runs)}  {label}: '
                     f'{_settings_words(entry)}{current}')
    if not aligned:
        lines.append('  The runs do not hold as many earlier decisions: check the runs and the settings of each '
                     'before choosing one')
    return '\n'.join(lines)


def _table(paths_of, run, entry):
    return bad_epochs_path(paths_of[run], entry.runs[run])


def _detection(paths_of, run, entry):
    """(tag, words) of the detection of an entry on a run: its .json, else the words of its own line.
    Not decision_detection: a table written again by a later run of the step says that one's."""
    record = (_sidecar(_table(paths_of, run, entry)).get('Proposal') or {}).get('Detection')
    if record and run not in entry.rewritten:
        return record.get('Tag'), record.get('Description')
    return None, entry.words.get(run)


def review_entry(logger, s, entry, chosen, paths_of):
    """The viewer on the decision of `entry` of each run of `chosen` [(run, paths)], one after the
    other: nothing written."""
    review = review_task_run if s.has_task else review_night_run
    for run, paths in chosen:
        review(logger, s, paths, run, _table(paths_of, run, entry), *_detection(paths_of, run, entry))


def restore_entry(logger, s, entry, checked, paths_of):
    """The decision of `entry` made the last one of each run of `checked` [(run, paths)]: a line in
    its bad epochs file, the table left as it is. The decisions are read by that line."""
    for run, _ in checked:
        tsv = _table(paths_of, run, entry)
        rejected = pd.read_csv(tsv, sep='\t')['bad'].to_numpy(bool)
        log_bad_epochs(None, paths_of[run], number_of_decision(tsv), rejected,
                       f'restored: {os.path.basename(tsv)} (entry {entry.index})', decision_clean(tsv))
        logger.info(f'run-{run}: {os.path.basename(tsv)} is its last decision again')


def _chosen_entry(entries, number):
    for entry in entries:
        if entry.index == number:
            return entry
    raise SystemExit(f'No decision {number} in this session: 1 to {len(entries)}, listed above')


def _ask_number(ask, question, choices):
    answer = ask(question).strip()
    if not answer.isdigit() or int(answer) not in choices:
        raise SystemExit(f'{answer!r}: not one of {sorted(choices)}')
    return int(answer)


def _ask_runs(ask, entry):
    """The runs of `entry` the menu is asked to look at or restore: those given (01,03), every one
    with Enter or 'all' - None then."""
    runs = parse_runs(ask(f'Runs (01,03...; Enter: all, {_span(entry.runs)})? '))
    return runs or None


def _runs_with_sets(s, run_paths):
    """The runs of `run_paths` [(run, paths)] holding a complete set of step05_B, and the paths of
    their decisions (session_decisions): a run without one has no decision to look at or restore, it
    is left out and said."""
    kept, decisions = [], []
    for run, paths in run_paths:
        try:
            decision, = session_decisions(s, [(run, paths)])
        except FileNotFoundError as error:
            print(f'Run {run} left out: {error}')
            continue
        kept.append((run, paths))
        decisions.append(decision)
    return kept, decisions


def _sessions_asked(patients_info, asked):
    """[(sub, session)] of the selection of cfg.py, those of `--session` only."""
    found = [(sub, session) for sub in np.unique(patients_info['CHU_ID'])
             for session in sessions_of(patients_info, sub)]
    if asked is not None:
        found = [(sub, session) for sub, session in found if str(session).zfill(2) == asked]
        if not found:
            raise SystemExit(f'--session {asked}: no such session in the selection of cfg.py')
    return found


def manage_decisions(asked, s, runs, patients_info, layout, only_runs=None, ask=input):
    """What `--decisions`, `--review N` and `--restore N` do (config.requested_decisions, `asked`): on
    one session, the decisions listed, one chosen, shown in the viewer or made the last one again, on
    the runs of `only_runs` (`--runs`) or all those holding it - the menu, without `--runs`, asks which
    when it holds several. `ask`: how the terminal is asked."""
    sessions = _sessions_asked(patients_info, asked['session'])
    if not sessions:
        raise SystemExit('No session in the selection of cfg.py')
    if len(sessions) > 1 and asked['action'] != 'menu':
        raise SystemExit(f'{len(sessions)} sessions in the selection of cfg.py: say which with --session 01')
    if len(sessions) > 1:
        for k, (sub, session) in enumerate(sessions, start=1):
            print(f'  {k}  {sub} session {str(session).zfill(2)}')
        sub, session = sessions[_ask_number(ask, 'Session? ', range(1, len(sessions) + 1)) - 1]
    else:
        sub, session = sessions[0]

    session_runs = list(runs.of_session(patients_info, sub, session))
    if not session_runs:
        raise SystemExit(f'{sub} session {session}: no run found')
    if only_runs:  # the others are not read: they may not be on this disk
        session_runs = [(data_file, run) for data_file, run in session_runs if str(run).zfill(2) in only_runs]
        if not session_runs:
            raise SystemExit(f'{sub} session {session}: none of the runs {only_runs} (--runs)')
    files = {str(run).zfill(2): data_file for data_file, run in session_runs}
    subject_ids = {}
    run_paths = []
    for data_file, run in session_runs:
        subject_id, paths, _ = get_sub_session_paths(patients_info, sub, session, run, data_file, layout)
        run_paths.append((str(run).zfill(2), paths))
        subject_ids[str(run).zfill(2)] = subject_id
    run_paths, decisions = _runs_with_sets(s, run_paths)
    if not run_paths:
        raise SystemExit(f'{sub} session {session}: no run has an output of step05_B')
    paths_of = {run: decision for (run, _), decision in zip(run_paths, decisions)}
    entries, aligned = session_entries(list(paths_of.items()))
    if not entries:
        raise SystemExit(f'{sub} session {session}: no decision yet, run step06 first')
    print(f'\n{sub}, session {str(session).zfill(2)}: the decisions taken, oldest first\n'
          + entries_text(entries, aligned, len(run_paths)))

    action = asked['action']
    number = asked['number']
    if number is None:
        number = _ask_number(ask, 'Which one? ', {entry.index for entry in entries})
    entry = _chosen_entry(entries, number)
    if action == 'menu':
        answer = ask('Look at it (l) or restore it (r)? ').strip().lower()
        if answer not in ('l', 'r'):
            raise SystemExit(f'{answer!r}: l or r')
        action = 'review' if answer == 'l' else 'restore'
        if only_runs is None and len(entry.runs) > 1:
            only_runs = _ask_runs(ask, entry)

    chosen = [(run, paths) for run, paths in run_paths
              if run in entry.runs and (not only_runs or run in only_runs)]
    if not chosen:
        raise SystemExit(f'Decision {number} holds none of the runs asked for ({_span(entry.runs)})')
    first_run, first_paths = chosen[0]
    logger = runs.start(sub, subject_ids[first_run], session, first_run, first_paths['log6'])
    if action == 'review':
        if not can_show_windows():
            raise SystemExit('No window can be shown here: a decision is looked at on a computer with a screen')
        for run, paths in chosen:
            with runs.recording(sub, session, run, files[run]):
                logger = runs.start(sub, subject_ids[run], session, run, paths['log6'])
                review_entry(logger, s, entry, [(run, paths)], paths_of)
        return

    # --- restored: every run checked first, nothing written if one cannot be
    results, problems = {}, []
    for run, paths in chosen:
        problem, epochs, proposed, rejected = restorable_run(logger, s, paths, run, _table(paths_of, run, entry))
        if problem:
            problems.append(f'  run-{run}: {problem}')
        results[run] = (epochs, proposed, rejected)
    if problems:
        print('Nothing restored:\n' + '\n'.join(problems))
        return
    print(f'\nDecision {number} would become the last one of these runs:')
    for run, _ in chosen:
        print(f'  run-{run}: {os.path.basename(_table(paths_of, run, entry))}, '
              f'{int(results[run][2].sum())} of {len(results[run][2])} epochs rejected')
    left = sorted(set(paths_of) - {run for run, _ in chosen})
    if left:
        print(f'  The runs {_span(left)} stay as they are')
    if entry.rewritten:
        print(f'  The epochs rejected are those of that run of step06, but the tables of the runs '
              f'{_span(entry.rewritten)} were written again by a later one: their other columns and figures '
              f'are that one\'s')
    if not asked['yes'] and ask('Restore it (yes / no)? ').strip().lower() != 'yes':
        print('Nothing restored')
        return
    restore_entry(logger, s, entry, chosen, paths_of)
    for run, paths in chosen:
        with runs.recording(sub, session, run, files[run]):
            runs.resume(paths['log6'])
            runs.track(sub, subject_ids[run], session, run, files[run], step06_results, *results[run],
                       entry.runs[run], restored=entry.settings)
    if not s.has_task:
        label = entry.number() or str(entry.index).zfill(2)
        if len(run_paths) > 1 and not os.path.isfile(night_summary_path(run_paths, label)):
            with runs.recording(sub, session, count=False):
                runs.resume(first_paths['log6'])
                night_summary(first_paths['log6'], s, run_paths, label)
        with runs.recording(sub, session, count=False):     # the decisions restored: their IEDs per stage
            runs.resume(first_paths['log6'])
            night_ied_stages(first_paths['log6'], run_paths, label)
