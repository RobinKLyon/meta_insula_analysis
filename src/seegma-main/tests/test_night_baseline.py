"""The baseline of a night (step05_B without a task): cfg.baseline, the period of the preproc table, the
numbered baselines of a session, and the sliding mean."""

import numpy as np
import pandas as pd
import pytest

from support import require

from seegma.preprocess.baseline import sliding_mean

require("mne", "mne_bids", "psutil")

from functions._cfg_defaults import check_night_baselines, check_task_baseline  # noqa: E402
from functions.night_baseline import (FROM_LAST_WAKE, FROM_TABLE, FROM_WINDOW, _check_spans,  # noqa: E402
                                      night_period, parse_period_cell, read_marked, read_registry, register,
                                      suggested_pieces, table_period, write_marked)


# --------------------------------------------------------------------------- the sliding mean

def test_sliding_mean_is_the_mean_of_the_centred_window_cut_short_at_the_ends():
    x = np.random.default_rng(0).standard_normal((3, 200))
    for n in (1, 4, 25):
        expected = np.stack([[row[max(0, i - (n - 1) // 2):i + n // 2 + 1].mean() for i in range(row.size)]
                             for row in x])
        np.testing.assert_allclose(sliding_mean(x, n), expected, atol=1e-12)


def test_subtracting_the_sliding_mean_removes_a_slow_drift():
    t = np.arange(20000) / 100.0
    drift = 5 * t / t[-1]
    x = drift + np.sin(2 * np.pi * 2 * t)
    local = x - sliding_mean(x, 1000)
    inner = slice(1000, -1000)
    assert abs(local[inner].mean()) < 0.05 and np.ptp(local[inner]) < 2.2


# --------------------------------------------------------------------------- cfg.baseline

def test_cfg_baseline_takes_the_form_of_its_recording():
    assert check_night_baselines(['period', ('sliding', 300), 'period']) == ['period', ('sliding', 300.0)]
    assert check_night_baselines(['last_wake', ('sliding', 300)]) == ['last_wake', ('sliding', 300.0)]
    with pytest.raises(ValueError, match="keep one"):
        check_night_baselines(['last_wake', 'period'])
    assert check_task_baseline((-0.5, None)) == (-0.5, None)
    with pytest.raises(ValueError, match="has no task"):
        check_night_baselines((-0.5, None))
    with pytest.raises(ValueError, match="has no task"):
        check_night_baselines(('sliding', 0))
    with pytest.raises(ValueError, match="has a task"):
        check_task_baseline('period')
    with pytest.raises(ValueError, match="has a task"):
        check_task_baseline(('sliding', 300))


# --------------------------------------------------------------------------- the preproc table

def test_a_cell_holds_pieces_each_in_its_run():
    assert parse_period_cell(' 120-420 ;run-2: 3600-3900.5;') == [(None, 120.0, 420.0), ('02', 3600.0, 3900.5)]
    for bad in ('120', '420-120', 'awake: 1-2'):
        with pytest.raises(ValueError):
            parse_period_cell(bad)


def _rows(*cells):
    return pd.DataFrame({'ieeg_file': [f'f{i}.trc' for i in range(len(cells))], 'baseline': list(cells)})


def test_a_piece_without_a_run_is_in_the_row_s_own_run():
    # one row per run: each row's own
    assert table_period(_rows('10-20', '5-8'), [('f0.trc', '01'), ('f1.trc', '02')]) == \
        (('01', 10.0, 20.0), ('02', 5.0, 8.0))
    # one row for a night of two files: the run must be said
    rows = _rows('2: 10-20; 1: 0-5')
    assert table_period(rows, [('a.trc', '01'), ('b.trc', '02')]) == (('01', 0.0, 5.0), ('02', 10.0, 20.0))
    with pytest.raises(ValueError, match="say which run"):
        table_period(_rows('10-20'), [('a.trc', '01'), ('b.trc', '02')])
    with pytest.raises(ValueError, match="not a run of this session"):
        table_period(_rows('3: 10-20'), [('a.trc', '01'), ('b.trc', '02')])
    assert table_period(_rows(float('nan')), [('a.trc', '01')]) == ()
    assert table_period(pd.DataFrame({'ieeg_file': ['a.trc']}), [('a.trc', '01')]) == ()


# --------------------------------------------------------------------------- the numbered baselines

def test_the_same_baseline_keeps_its_number_and_a_new_one_takes_the_next(tmp_path):
    path = str(tmp_path / 'ses_baselines.tsv')
    period = (('01', 10.0, 20.0), ('02', 5.0, 8.0))
    assert register(None, path, 'period', period, FROM_TABLE) == '01'
    assert register(None, path, ('sliding', 300.0)) == '02'
    assert register(None, path, 'period', period[::-1], FROM_WINDOW) == '01'      # the same pieces
    assert register(None, path, 'period', period[:1], FROM_TABLE) == '03'
    assert register(None, path, ('sliding', 300.0)) == '02'
    table = pd.read_csv(path, sep='\t', dtype=str)
    assert table['baseline'].tolist() == ['01', '01', '02', '03']


def test_the_period_of_a_night_comes_from_the_preproc_table_only(tmp_path):
    registry = str(tmp_path / 'ses_baselines.tsv')
    runs = [('a.trc', '01')]
    never = lambda: pytest.fail('no window should open')     # noqa: E731
    shown = []
    # the preproc table: no window
    assert night_period(None, _rows('3-4'), runs, registry, 'hypnogram', False, never) == (('01', 3.0, 4.0),)
    # nothing in it: the night is left out, saying where to give the period
    with pytest.raises(ValueError, match=r"baseline \(optional\)' column.*sleep_stages_display"):
        night_period(None, _rows(''), runs, registry, False, False, never)
    with pytest.raises(ValueError, match="With a screen"):
        night_period(None, _rows(''), runs, registry, 'annotations', True, never)
    # a window: the runs shown first, to choose it - and still left out
    with pytest.raises(ValueError, match="then run step05_B again"):
        night_period(None, _rows(''), runs, registry, 'annotations', False, lambda: shown.append(1))
    assert shown == [1]
    # a period marked in a window before is no longer used, only recalled
    register(None, registry, 'period', (('01', 1.0, 2.0),), FROM_WINDOW)
    with pytest.raises(ValueError, match="marked in a window before: period run 01 1-2 s"):
        night_period(None, _rows(''), runs, registry, False, False, never)


def test_the_period_step05_A_suggests_is_shown_on_its_own_run_only():
    assert suggested_pieces("01: 3601.25-3901.25", "1") == [(3601.25, 3901.25)]
    assert suggested_pieces("01: 3601.25-3901.25", "02") == [] and suggested_pieces("", "01") == []


# --------------------------------------------------------------------------- cfg.baseline = 'last_wake'

def test_a_night_takes_the_last_wake_by_default_and_the_old_name_of_its_length_is_read():
    from types import SimpleNamespace
    from functions._cfg_defaults import fill_defaults
    night = fill_defaults(SimpleNamespace())
    assert night.baseline == 'last_wake' and night.baseline_dur == 120
    assert night.baseline_last_wake_search_sec == 600 and night.check_baseline is False
    assert fill_defaults(SimpleNamespace(baseline_suggestion_sec=300)).baseline_dur == 300
    assert fill_defaults(SimpleNamespace(baseline_suggestion_sec=300, baseline_dur=60)).baseline_dur == 60


def test_the_period_marked_in_the_window_is_kept_until_deleted(tmp_path):
    registry = str(tmp_path / 'sub-01_ses-01_baselines.tsv')
    assert read_marked(registry) == ()
    write_marked(None, registry, (('2', 120.5, 240.0), ('01', 10.0, 20.0)), 'last_wake: period run 01 0-120 s')
    assert (tmp_path / 'sub-01_ses-01_baseline_marked.tsv').is_file()
    assert read_marked(registry) == (('01', 10.0, 20.0), ('02', 120.5, 240.0))
    write_marked(None, registry, ())
    assert read_marked(registry) == ()


def test_the_check_shows_the_search_window_and_2_min_on_either_side():
    last_wake = {'onset': {'run': '01', 'start': 900.0, 'stage': 'N1'}, 'search': [('01', 300.0, 900.0)]}
    taken = (('01', 480.0, 600.0),)
    assert _check_spans(taken, taken, last_wake) == {'01': (180.0, 1020.0)}
    # a period marked elsewhere: its run too; cut at the start of the run
    assert _check_spans((('02', 60.0, 100.0),), taken, last_wake) == {'01': (180.0, 1020.0), '02': (0.0, 220.0)}
    assert _check_spans((('01', 3600.0, 3700.0),), (), None) == {'01': (3480.0, 3820.0)}
    # sleep at 30 s into run 02: the end of run 01 and the start of run 02, each with its margins
    early = {'onset': {'run': '02', 'start': 30.0, 'stage': 'N1'},
             'search': [('01', 3030.0, 3600.0), ('02', 0.0, 30.0)]}
    assert _check_spans((('01', 3400.0, 3520.0),), (('01', 3400.0, 3520.0),), early) ==         {'01': (2910.0, 3720.0), '02': (0.0, 150.0)}


def _night_of(tmp_path):
    paths = {'baselines_session': str(tmp_path / 'ses_baselines.tsv'),
             'sleep_stages': str(tmp_path / 'ses_sleepstages.tsv'), 'log5b': None, 'ieeg': None}
    return [('a.trc', '01', 'sub', paths)]


def _stages():
    """The stages of step05_B's method: 30 min of wake, the most stable 2 min of the 10 before sleep at
    480-600 s, N1 at 900 s."""
    stability = np.ones(40)
    stability[16:20] = .3
    return pd.DataFrame({'run': '01', 'onset': np.arange(40) * 30.0, 'duration': 30.0,
                         'stage': ['wake'] * 30 + ['N1'] + ['N2'] * 9, 'stability_SEEG': stability})


def _settings(**values):
    from functions.step05_B import Step05BSettings
    values.setdefault('min_sleep', 0.0)     # the onset of sleep: the first epoch of sleep (5 min of it here)
    return Step05BSettings(channel_naming='plain', line_freq=50, freqs=[], filter_order=4, n_jobs=1,
                           envelope_down_freq=None, reference={}, car_exclude=[], scoring_method='sleepseeg',
                           automatic_scoring=True, **values)


def test_step05_B_takes_the_last_wake_of_step05_A_or_the_period_marked_instead(tmp_path):
    import logging
    from functions.step05_B import night_baseline_period
    logger = logging.getLogger('test')
    night = _night_of(tmp_path)
    s = _settings(night_baselines=['last_wake'])
    stages = _stages()
    # the last wake, found here on the stages; the preproc table not read
    assert night_baseline_period(logger, s, night, [('a.trc', '01')], _rows('3-4'), stages) ==         ((('01', 480.0, 600.0),), f'{FROM_LAST_WAKE} ({s.scoring_method})')
    # with its own settings: a longer baseline, the same night
    longer = _settings(night_baselines=['last_wake'], baseline_dur=240.0)
    assert night_baseline_period(logger, longer, night, [('a.trc', '01')], _rows(''), stages)[0] !=         (('01', 480.0, 600.0),)
    # without the stages of step05_A, or without a last wake: refused
    with pytest.raises(ValueError, match='run step05_A first'):
        night_baseline_period(logger, s, night, [('a.trc', '01')], _rows(''), None)
    with pytest.raises(ValueError, match='no onset of sleep'):
        night_baseline_period(logger, s, night, [('a.trc', '01')], _rows(''), stages.assign(stage='wake'))
    # a period marked in the window before: taken instead, saying what it replaced
    write_marked(None, night[0][3]['baselines_session'], (('01', 30.0, 150.0),))
    pieces, source = night_baseline_period(logger, s, night, [('a.trc', '01')], _rows(''), stages)
    assert pieces == (('01', 30.0, 150.0),)
    assert source == f'{FROM_WINDOW} (last_wake (sleepseeg): period run 01 480-600 s)'
    # in the baselines file under that source, and recalled as marked in a window
    register(None, night[0][3]['baselines_session'], 'period', pieces, source)
    assert read_registry(night[0][3]['baselines_session'])['source'].tolist() == [source]


def test_with_period_the_table_gives_the_period_and_the_marked_one_replaces_it(tmp_path):
    import logging
    from functions.step05_B import night_baseline_period
    night = _night_of(tmp_path)
    s = _settings(night_baselines=['period', ('sliding', 300.0)])
    logger = logging.getLogger('test')
    assert night_baseline_period(logger, s, night, [('a.trc', '01')], _rows('3-4'), None) ==         ((('01', 3.0, 4.0),), FROM_TABLE)
    write_marked(None, night[0][3]['baselines_session'], (('01', 30.0, 150.0),))
    assert night_baseline_period(logger, s, night, [('a.trc', '01')], _rows(''), None)[0] == (('01', 30.0, 150.0),)
