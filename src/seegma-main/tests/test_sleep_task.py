"""A task recorded during sleep (cfg.sleep_task): the stage of each epoch at its trigger
(functions/sleep_scoring.epoch_stages), the set of epochs that depends on the scoring it took them
from, not on the method step06 judges by (functions/epochs.py), and the settings it makes step06
and step05_A record (functions/tracking.py)."""
import os

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")
os.environ.setdefault("MPLBACKEND", "Agg")

from functions._cfg_defaults import complete_cfg  # noqa: E402
from functions.epochs import (check_sleep_stages_unchanged, epochs_set_for, file_fingerprint,  # noqa: E402
                              log_epochs_set)
from functions.sleep_scoring import epoch_stages  # noqa: E402


def _table():
    return pd.DataFrame({'run': ['01'] * 3 + ['02'] * 2, 'onset': [0.0, 30.0, 60.0, 0.0, 30.0], 'duration': 30.0,
                         'stage_both': ['wake', 'N2', 'unscored', 'N3', 'disagreement'],
                         'stage_sleepseeg': ['wake', 'N2', 'N3', 'N3', 'N2'],
                         'stage_yasa': np.nan, 'stage_expert': np.nan})


def test_the_stage_of_an_epoch_is_that_at_its_trigger():
    stages = epoch_stages(_table(), 1, [0.0, 29.9, 30.0, 75.0, 89.99, 90.0, 500.0])
    assert stages['stage_sleepseeg'].tolist() == ['wake', 'wake', 'N2', 'N3', 'N3', None, None]
    # a time on the boundary of two epochs belongs to the second; an epoch the method left unscored
    # says so, only a time outside every epoch has no stage
    assert stages['stage_both'].tolist() == ['wake', 'wake', 'N2', 'unscored', 'unscored', None, None]
    # a method no epoch of which has a stage (YASA did not run, no expert) is left out
    assert set(stages) == {'stage_both', 'stage_sleepseeg'}


def test_the_times_are_counted_from_the_start_of_the_run_asked():
    assert epoch_stages(_table(), '02', [10.0, 40.0])['stage_both'].tolist() == ['N3', 'disagreement']
    with pytest.raises(ValueError, match='run 03'):
        epoch_stages(_table(), 3, [10.0])


def _settings(**changed):
    return {'code': 'seegma 0.1.0', 'input': 'a', 'trig_epochs': [['stim']], 'sleep_stages_input': '10 bytes, t1',
            'sleep_stages_methods': ['stage_sleepseeg'], **changed}


def test_the_set_depends_on_the_scoring_it_took_its_stages_from_not_on_the_method_kept(tmp_path):
    paths = {'epochs': str(tmp_path / 'sub-01_run-01_epochs_stim')}
    number, same = epochs_set_for(str(tmp_path / 'x.log'), paths, _settings())
    assert (number, same) == ('01', False)
    open(f"{paths['epochs']}-01_raw-epo.fif", 'w').close()
    log_epochs_set(str(tmp_path / 'x.log'), paths, '01', _settings())
    assert epochs_set_for(str(tmp_path / 'x.log'), paths, _settings()) == ('01', True)
    # step05_A run again: another table, another set. A change of cfg.sleep_scoring_method is not here
    assert epochs_set_for(str(tmp_path / 'x.log'), paths, _settings(sleep_stages_input='12 bytes, t2')) == ('02', False)


def test_a_table_of_step05_A_written_again_is_said_by_step06(tmp_path, caplog):
    table = tmp_path / 'ses_sleepstages.tsv'
    table.write_text('run\tonset\n01\t0\n')
    paths = {'epochs': str(tmp_path / 'run-01_epochs_stim'), 'sleep_stages': str(table)}
    open(f"{paths['epochs']}-01_raw-epo.fif", 'w').close()
    log = str(tmp_path / 'x.log')
    log_epochs_set(log, paths, '01', _settings(sleep_stages_input=file_fingerprint(str(table))))
    assert check_sleep_stages_unchanged(log, paths, '01') is False
    table.write_text('run\tonset\n01\t0\n01\t30\n')
    assert check_sleep_stages_unchanged(log, paths, '01') is True
    # a set without the setting (a task not recorded during sleep) has nothing to compare
    log_epochs_set(log, paths, '02', {k: v for k, v in _settings().items() if not k.startswith('sleep_stages')})
    assert check_sleep_stages_unchanged(log, paths, '02') is False


def test_a_task_is_also_a_sleep_recording_only_when_cfg_says_so(tmp_path):
    from functions.config import read_config
    from pipeline_data import make_study

    for task, extra, has_sleep in ((False, '', True), (True, '', False), (True, 'sleep_task = True', True),
                                   (False, 'sleep_task = True', True)):
        cfg_dir = make_study(str(tmp_path / f'{task}{bool(extra)}'), task=task)
        path = os.path.join(cfg_dir, 'cfg.py')
        with open(path, 'a') as f:
            f.write(f'\n{extra}\n')
        cfg = read_config(path)
        complete_cfg(cfg)
        assert cfg.has_task is task and cfg.has_sleep is has_sleep
    with open(path, 'a') as f:
        f.write("\nsleep_task = 'yes'\n")
    with pytest.raises(ValueError, match='sleep_task'):
        complete_cfg(read_config(path))


def test_the_experts_file_is_required_only_when_the_stages_are_read(tmp_path):
    # a task without sleep never scores its stages: sleep_scoring_method = 'expert' without a file
    # is not refused there, while a night (or a task during sleep) needs the file
    from functions.config import read_config
    from pipeline_data import make_study

    for task, extra, refused in ((True, '', False), (False, '', True), (True, 'sleep_task = True', True)):
        cfg_dir = make_study(str(tmp_path / f'{task}{bool(extra)}'), task=task)
        path = os.path.join(cfg_dir, 'cfg.py')
        with open(path, 'a') as f:
            f.write(f"\n{extra}\nsleep_scoring_method = 'expert'\nsleep_expert_file = None\n")
        if refused:
            with pytest.raises(ValueError, match='sleep_expert_file'):
                complete_cfg(read_config(path))
        else:
            cfg = read_config(path)
            complete_cfg(cfg)
            assert cfg.has_sleep is False
        # the form of the settings is checked whatever the recording
        with open(path, 'a') as f:
            f.write("\nsleep_scoring_method = 'guess'\n")
        with pytest.raises(ValueError, match='sleep_scoring_method'):
            complete_cfg(read_config(path))
