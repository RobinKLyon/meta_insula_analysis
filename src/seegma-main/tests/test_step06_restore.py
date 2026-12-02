"""step06: the decisions of a session listed, looked at, restored (functions/decisions.py). Looking
writes nothing; restoring adds a line, which is what analyses read the last decision by, and only
when every run can take it."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")
os.environ.setdefault("MPLBACKEND", "Agg")

from functions import decisions  # noqa: E402
from functions.config import requested_decisions  # noqa: E402
from functions.decisions import entries_text, manage_decisions, session_entries  # noqa: E402
from functions.epochs_quality import (bad_epochs_log_path, bad_epochs_path, decision_log,  # noqa: E402
                                      last_decision_path, log_bad_epochs)

N_EPOCHS = 6
OLD = ('scoring=sleepseeg, bad_epochs_artefact_share=0.25, bad_epochs_robust_sd=6.0, bad_epochs_min_artefact=1, '
       'bad_epochs_ied_share={share}, bad_epochs_ied_margin=0.0, bad_epochs_min_ied=5, '
       'ied=aied (P(IED) > {p}, montage car)')


def _decision(paths, number, epochs, settings='', proposal=None, write=True):
    rejected = np.isin(np.arange(N_EPOCHS), epochs)
    if write:
        pd.DataFrame({'epoch': np.arange(N_EPOCHS), 'onset': 30.0 * np.arange(N_EPOCHS), 'duration': 30.0,
                      'stage': 'N2', 'judged': True, 'proposed': rejected, 'reason': '', 'bad': rejected}
                     ).to_csv(bad_epochs_path(paths, number), sep='\t', index=False)
        with open(bad_epochs_path(paths, number).replace('.tsv', '.json'), 'w', encoding='utf-8') as f:
            json.dump({'ScoringMethod': 'sleepseeg', **({'Proposal': proposal} if proposal else {})}, f)
    log_bad_epochs(None, paths, number, rejected, settings)


def _session(tmp_path):
    """Two runs judged three times before numbers stood for settings: the third run of step06 rejected
    the epochs of the first on run 02, and wrote its table again."""
    one = {'epochs': str(tmp_path / 'run-01_bipolar-01')}
    two = {'epochs': str(tmp_path / 'run-02_bipolar-01')}
    _decision(one, '01', [1], OLD.format(share=0.1, p=0.7))
    _decision(one, '02', [1, 2], OLD.format(share=0.3, p=0.7))
    _decision(one, '03', [1, 2, 3], OLD.format(share=0.1, p=0.9))
    _decision(two, '01', [4], OLD.format(share=0.1, p=0.7))
    _decision(two, '02', [4, 5], OLD.format(share=0.3, p=0.7))
    _decision(two, '01', [4], OLD.format(share=0.1, p=0.9), write=False)
    return one, two


def test_older_decisions_go_by_rank_and_say_which_table_was_written_again(tmp_path):
    one, two = _session(tmp_path)
    entries, aligned = session_entries([('01', one), ('02', two)])
    assert aligned and [entry.index for entry in entries] == [1, 2, 3]
    assert entries[0].runs == {'01': '01', '02': '01'} and entries[2].runs == {'01': '03', '02': '01'}
    assert entries[0].number() == '01' and entries[2].number() is None
    assert entries[0].rewritten == ['02'] and not entries[1].rewritten and not entries[2].rewritten
    assert entries[2].current == ['01', '02'] and not entries[0].current
    text = entries_text(entries, aligned, 2)
    assert 'aied (P(IED) > 0.9, montage car), IED share 0.1, min IED 5' in text
    assert 'runs 01-02  decision 02' in text and text.splitlines()[2].endswith('<- last')


def test_a_decision_numbered_by_its_settings_is_one_entry_kept_lines_are_none(tmp_path):
    one, two = _session(tmp_path)
    proposal = {'RobustSd': 6.0, 'ArtefactShare': 0.25}
    _decision(one, '04', [2], OLD.format(share=0.2, p=0.9), proposal)
    _decision(two, '04', [3], OLD.format(share=0.2, p=0.9), proposal)
    _decision(two, '04', [3], 'kept: run_bad_epochs-04.tsv', write=False)
    _decision(one, '05', [3], OLD.format(share=0.5, p=0.9), {**proposal, 'IedShare': 0.5})   # --runs 01
    entries, aligned = session_entries([('01', one), ('02', two)])
    assert aligned and len(entries) == 5
    assert entries[3].runs == {'01': '04', '02': '04'} and entries[4].runs == {'01': '05'}
    text = entries_text(entries, aligned, 2)
    assert 'runs 01  decision 05' in text
    assert text.splitlines()[3].endswith('<- last (runs 02)') and text.splitlines()[4].endswith('<- last (runs 01)')


def test_runs_not_holding_as_many_older_decisions_are_said(tmp_path):
    one, two = _session(tmp_path)
    _decision(one, '04', [5], OLD.format(share=0.2, p=0.9))
    entries, aligned = session_entries([('01', one), ('02', two)])
    assert not aligned and 'do not hold as many' in entries_text(entries, aligned, 2)


class _Runs:
    def __init__(self, session_runs):
        self.session_runs, self.tracked = session_runs, []

    def of_session(self, *args):
        return self.session_runs

    def start(self, *args):
        return decisions.setup_logger('test')

    resume = start

    def recording(self, *args, **kwargs):
        from contextlib import nullcontext
        return nullcontext()

    def track(self, *args, restored=None):
        assert restored
        self.tracked.append(args)


def _manage(tmp_path, monkeypatch, asked, answers=(), problem=None, without_set=(), unreadable=(), only_runs=None):
    """manage_decisions on the session of _session, with the steps of a run replaced; the runs of
    `without_set` have no output of step05_B, those of `unreadable` must not be read at all."""
    one, two = _session(tmp_path)
    by_run = {'01': one, '02': two}
    monkeypatch.setattr(decisions, 'get_sub_session_paths',
                        lambda info, sub, session, run, data, layout: ('sub-01', {**by_run[run], 'log6': None}, None))
    monkeypatch.setattr(decisions, 'sessions_of', lambda info, sub: [1])

    def session_decisions(s, run_paths):
        assert not any(run in unreadable for run, _ in run_paths), 'a run not asked for was read'
        if any(run in without_set for run, _ in run_paths):
            raise FileNotFoundError('No output of step05_B: run step05_B first.')
        return [by_run[run] for run, _ in run_paths]

    monkeypatch.setattr(decisions, 'session_decisions', session_decisions)
    monkeypatch.setattr(decisions, 'can_show_windows', lambda: True)
    monkeypatch.setattr(decisions, 'night_summary_path', lambda run_paths, label: str(tmp_path / f'figure-{label}.png'))
    drawn, seen = [], []
    monkeypatch.setattr(decisions, 'night_summary', lambda log, s, run_paths, label: drawn.append(label))
    monkeypatch.setattr(decisions, 'night_ied_stages', lambda log, run_paths, label: None)
    monkeypatch.setattr(decisions, 'review_night_run', lambda logger, s, paths, run, tsv, tag, words:
                        seen.append((run, os.path.basename(tsv), tag, words)))

    def restorable(logger, s, paths, run, tsv):
        rejected = pd.read_csv(tsv, sep='\t')['bad'].to_numpy(bool)
        return (problem if run == '02' else None), None, rejected, rejected

    monkeypatch.setattr(decisions, 'restorable_run', restorable)
    answers = iter(answers)
    runs = _Runs([('a', '01'), ('b', '02')])
    manage_decisions({'number': None, 'session': None, 'yes': False, **asked}, SimpleNamespace(has_task=False), runs,
                     pd.DataFrame({'CHU_ID': ['A']}), None, only_runs, ask=lambda question: next(answers))
    return one, two, runs, seen, drawn


def test_looking_at_a_decision_writes_nothing_and_names_its_own_detection(tmp_path, monkeypatch):
    one, two, runs, seen, drawn = _manage(tmp_path, monkeypatch, {'action': 'menu'}, ['1', 'l', ''])
    assert seen == [('01', 'run-01_bipolar-01_bad_epochs-01.tsv', None, 'aied (P(IED) > 0.7, montage car)'),
                    ('02', 'run-02_bipolar-01_bad_epochs-01.tsv', None, 'aied (P(IED) > 0.7, montage car)')]
    assert last_decision_path(one) == bad_epochs_path(one, '03')
    assert len(decision_log(one)) == 3 and not runs.tracked and not drawn


def test_the_menu_asks_which_runs(tmp_path, monkeypatch):
    looked, restored = tmp_path / 'looked', tmp_path / 'restored'
    looked.mkdir(), restored.mkdir()
    _, _, _, seen, _ = _manage(looked, monkeypatch, {'action': 'menu'}, ['1', 'l', '2'])
    assert [run for run, *_ in seen] == ['02']
    one, two, runs, _, _ = _manage(restored, monkeypatch, {'action': 'menu'}, ['2', 'r', '01', 'yes'])
    assert last_decision_path(one) == bad_epochs_path(one, '02')
    assert len(decision_log(two)) == 3                                # left as it was
    assert [args[3] for args in runs.tracked] == ['01']
    with pytest.raises(SystemExit, match='as numbers'):
        _manage(tmp_path, monkeypatch, {'action': 'menu'}, ['1', 'l', 'run 2'])


def test_the_runs_asked_are_the_only_ones_read(tmp_path, monkeypatch):
    one, _, runs, seen, _ = _manage(tmp_path, monkeypatch, {'action': 'menu'}, ['1', 'l'],
                                    unreadable=('02',), only_runs=['01'])
    assert [run for run, *_ in seen] == ['01']
    with pytest.raises(SystemExit, match='none of the runs'):
        (tmp_path / 'other').mkdir()
        _manage(tmp_path / 'other', monkeypatch, {'action': 'menu'}, only_runs=['05'])


def test_a_run_without_its_set_is_left_out_of_the_menu(tmp_path, monkeypatch, capsys):
    _, _, _, seen, _ = _manage(tmp_path, monkeypatch, {'action': 'menu'}, ['1', 'l'], without_set=('02',))
    assert [run for run, *_ in seen] == ['01']
    assert 'Run 02 left out: No output of step05_B' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='no run has an output of step05_B'):
        (tmp_path / 'none').mkdir()
        _manage(tmp_path / 'none', monkeypatch, {'action': 'menu'}, without_set=('01', '02'))


def test_looking_at_a_night_opens_the_signals_alone(tmp_path, monkeypatch):
    import functions.step06 as step06
    tsv = tmp_path / 'run_bad_epochs-01.tsv'
    pd.DataFrame({'epoch': [0, 1], 'stage': 'N2', 'judged': True, 'proposed': [True, False], 'bad': [True, False],
                  'amplitude': 1.0, 'delta_db': 1.0, 'high_db': 1.0, 'share_out': 0.1}).to_csv(tsv, sep='\t', index=False)
    paths = {'log6': None, 'continuous': 'run'}
    monkeypatch.setattr(step06, '_night_run', lambda *args: (paths, None, pd.DataFrame({'epoch': [0, 1]})))
    monkeypatch.setattr(step06, 'read_bad_epochs', lambda *args, **kwargs: np.array([True, False]))
    monkeypatch.setattr(step06, '_kept_proposal', lambda *args: {'IedShare': None, 'ArtefactShare': 0.25})
    shown = []
    monkeypatch.setattr(step06, 'inspect_night', lambda *args: shown.append(args))
    step06.review_night_run(decisions.setup_logger('test'), None, paths, '01', str(tsv))
    assert len(shown) == 1 and shown[0][6] is None          # no measures: no figures of control
    assert shown[0][-1].tolist() == [True, False]


def test_restoring_adds_a_line_and_the_decision_is_the_last_again(tmp_path, monkeypatch):
    one, two, runs, _, drawn = _manage(tmp_path, monkeypatch, {'action': 'restore', 'number': 2}, ['yes'])
    assert last_decision_path(one) == bad_epochs_path(one, '02')
    assert last_decision_path(two) == bad_epochs_path(two, '02')
    line = decision_log(one)[-1]
    assert line['settings'] == 'restored: run-01_bipolar-01_bad_epochs-02.tsv (entry 2)' and line['removed'] == 2
    assert [args[3] for args in runs.tracked] == ['01', '02'] and drawn == ['02']
    # restoring is not a decision: the list does not change, and says which one is the last
    entries, _ = session_entries([('01', one), ('02', two)])
    assert len(entries) == 3 and entries[1].current == ['01', '02'] and not entries[2].current


def test_restoring_says_which_entry_when_a_table_serves_several(tmp_path, monkeypatch):
    one, two, _, _, _ = _manage(tmp_path, monkeypatch, {'action': 'restore', 'number': 1}, ['yes'])
    entries, _ = session_entries([('01', one), ('02', two)])
    assert entries[0].current == ['01', '02'] and not entries[2].current


def test_nothing_is_restored_unless_confirmed_or_when_a_run_cannot_take_it(tmp_path, monkeypatch, capsys):
    one, two, runs, _, _ = _manage(tmp_path, monkeypatch, {'action': 'restore', 'number': 2}, ['no'])
    assert len(decision_log(one)) == 3 and not runs.tracked
    for name in os.listdir(tmp_path):
        os.remove(tmp_path / name)
    one, two, runs, _, _ = _manage(tmp_path, monkeypatch, {'action': 'restore', 'number': 2},
                                   problem='another scoring method')
    assert len(decision_log(one)) == 3 and len(decision_log(two)) == 3 and not runs.tracked
    assert 'run-02: another scoring method' in capsys.readouterr().out


def test_a_table_written_again_is_said_before_restoring(tmp_path, monkeypatch, capsys):
    _manage(tmp_path, monkeypatch, {'action': 'restore', 'number': 1, 'yes': True})
    out = capsys.readouterr().out
    assert 'written again by a later one' in out and 'runs 02' in out


def test_a_decision_not_in_the_list_stops(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match='No decision 9'):
        _manage(tmp_path, monkeypatch, {'action': 'review', 'number': 9})


def test_the_options_of_the_decisions():
    assert requested_decisions(['s.py', '--review=3', '--session=02', '--yes'], {}) == {
        'action': 'review', 'number': 3, 'session': '02', 'yes': True}
    with pytest.raises(SystemExit, match='one at a time'):
        requested_decisions(['s.py', '--review', '1', '--restore', '2'], {})
    with pytest.raises(SystemExit, match='the number the list'):
        requested_decisions(['s.py', '--restore', 'last'], {})
    assert bad_epochs_log_path({'epochs': 'x'}) == 'x_bad_epochs.txt'
