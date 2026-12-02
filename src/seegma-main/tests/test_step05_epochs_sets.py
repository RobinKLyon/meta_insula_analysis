"""step05_B writes numbered sets of epochs (a task) or of signals (a night); <epochs>_sets.tsv and
<session>_bipolar_sets.tsv say what each set was made with, and a run with all the settings of a set
on disk writes that set again, any other a new one; step06 works on the last set
(functions/epochs.py: epochs_set_for, new_epochs_set, log_epochs_set, last_epochs_set;
functions/night_baseline.py: night_set_for, log_night_set, last_night_set)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")
os.environ.setdefault("MPLBACKEND", "Agg")

import mne  # noqa: E402


from functions.epochs import (epochs_set_for, epochs_set_stem, epochs_sets_log_path, events_fingerprint,  # noqa: E402
                              file_fingerprint, last_epochs_set, log_epochs_set, new_epochs_set,
                              remove_set_files)
from functions.epochs_quality import bad_epochs_path  # noqa: E402
from functions.night_baseline import last_night_set, log_night_set, night_set_for, night_set_stem  # noqa: E402

SFREQ = 200.0


def _write_set(paths, number, interval=(-1.0, 2.0)):
    """The bipolar epochs of a set, as step05_B leaves them."""
    n_times = int(round((interval[1] - interval[0]) * SFREQ)) + 1
    info = mne.create_info(['A01-A02', 'A02-A03'], SFREQ, 'seeg')
    epochs = mne.EpochsArray(np.zeros((3, 2, n_times)), info, tmin=interval[0], verbose='error')
    epochs.save(f"{epochs_set_stem(paths, number)}_raw-epo.fif", verbose='error')


def test_each_run_writes_the_next_set_and_step06_takes_the_last(tmp_path):
    paths = {'epochs': str(tmp_path / 'sub-01_task-x_run-01_epochs_stim')}
    with pytest.raises(FileNotFoundError, match='run step05_B first'):
        last_epochs_set(paths)
    assert new_epochs_set(paths) == '01'
    _write_set(paths, '01')
    log_epochs_set(None, paths, '01', {'epoch_interval': (-1, 2)})
    assert new_epochs_set(paths) == '02'
    _write_set(paths, '02', interval=(-1.5, 3.0))
    log_epochs_set(None, paths, '02', {'epoch_interval': (-1.5, 3)})
    assert last_epochs_set(paths) == '02'
    assert os.path.isfile(f"{paths['epochs']}-01_raw-epo.fif"), 'an earlier set is never replaced'


def test_step06_never_takes_a_set_step05_B_left_unfinished(tmp_path):
    paths = {'epochs': str(tmp_path / 'run_epochs_stim')}
    _write_set(paths, '01')
    with pytest.raises(FileNotFoundError, match='not complete'):
        last_epochs_set(paths)
    log_epochs_set(None, paths, '01', {'epoch_interval': (-1, 2)})
    _write_set(paths, '02')                                     # stopped before its row
    assert last_epochs_set(paths) == '01'
    # removed when it stops: the files of that set only, not those of set 01 nor of a set 020
    open(f"{epochs_set_stem(paths, '02')}_band-70-148Hz_db-epo.fif", 'w').close()
    open(f"{epochs_set_stem(paths, '020')}_raw-epo.fif", 'w').close()
    remove_set_files(None, [epochs_set_stem(paths, '02')])
    assert sorted(os.listdir(tmp_path)) == ['run_epochs_stim-01_raw-epo.fif', 'run_epochs_stim-020_raw-epo.fif',
                                            'run_epochs_stim_sets.tsv']


def test_the_settings_of_each_set_are_listed(tmp_path):
    paths = {'epochs': str(tmp_path / 'run_epochs_stim')}
    log_epochs_set(None, paths, '01', {'epoch_interval': (-1, 2), 'baselines': {'band-70-148Hz': (-0.5, -0.04)},
                                       'trials_meta': None, 'n_epochs': 40})
    log_epochs_set(None, paths, '02', {'epoch_interval': (-1.5, 3), 'baseline_trig': 'stim_onset'})
    table = pd.read_csv(epochs_sets_log_path(paths), sep='\t', dtype=str, keep_default_na=False)
    assert list(table['set']) == ['01', '02'] and list(table['epoch_interval']) == ['[-1, 2]', '[-1.5, 3]']
    assert json.loads(table['baselines'][0]) == {'band-70-148Hz': [-0.5, -0.04]}
    assert table['trials_meta'][0] == 'n/a' and table['n_epochs'][0] == '40'
    assert table['baseline_trig'][0] == 'n/a' and table['baseline_trig'][1] == 'stim_onset', \
        'a setting the earlier rows lack is a new column'
    assert table['commit'][0].startswith('seegma '), 'the commit is written beside the settings'
    # the commit is not compared: only the settings given, among them the content of the code
    _write_set(paths, '02')
    assert epochs_set_for(None, paths, {'epoch_interval': (-1.5, 3), 'baseline_trig': 'stim_onset'}) == ('02', True)


SETTINGS = {'code': 'seegma 0.1.0 @ abc1234', 'line_freq': 50, 'epoch_interval': (-1, 2),
            'baselines': {'band-70-148Hz': (-0.5, -0.04)}, 'trials_meta': None, 'baseline_min': 0.2,
            'freqs': [[(70, 90), (80, 100)]], 'channels_excluded': ['A01-A02']}


def test_a_set_made_with_all_the_same_settings_is_written_again(tmp_path):
    paths = {'epochs': str(tmp_path / 'run_epochs_stim')}
    assert epochs_set_for(None, paths, SETTINGS) == ('01', False)
    _write_set(paths, '01')
    log_epochs_set(None, paths, '01', SETTINGS)
    assert epochs_set_for(None, paths, dict(SETTINGS)) == ('01', True), 'read back from the table, the same'
    log_epochs_set(None, paths, '01', SETTINGS)
    assert len(pd.read_csv(epochs_sets_log_path(paths), sep='\t')) == 1, 'its row replaced, not added'


@pytest.mark.parametrize('name, value', [('line_freq', 60), ('epoch_interval', (-1, 3)), ('trials_meta', 'x == 1'),
                                         ('code', 'seegma 0.1.0 @ def5678'), ('freqs', [[(70, 90)]]),
                                         ('channels_excluded', [])])
def test_any_setting_changed_gives_a_new_set(tmp_path, name, value):
    paths = {'epochs': str(tmp_path / 'run_epochs_stim')}
    _write_set(paths, '01')
    log_epochs_set(None, paths, '01', SETTINGS)
    assert epochs_set_for(None, paths, {**SETTINGS, name: value}) == ('02', False)


def test_a_setting_the_set_did_not_record_gives_a_new_set(tmp_path):
    paths = {'epochs': str(tmp_path / 'run_epochs_stim')}
    _write_set(paths, '01')
    log_epochs_set(None, paths, '01', SETTINGS)
    assert epochs_set_for(None, paths, {**SETTINGS, 'baseline_leak': 0.05}) == ('02', False)


def test_a_set_without_its_row_or_its_files_is_not_taken(tmp_path):
    paths = {'epochs': str(tmp_path / 'run_epochs_stim')}
    _write_set(paths, '01')        # made before the table: what it was made with is not known
    assert epochs_set_for(None, paths, SETTINGS) == ('02', False)
    log_epochs_set(None, paths, '03', SETTINGS)     # its files deleted by the user
    assert epochs_set_for(None, paths, SETTINGS) == ('02', False)


def test_the_fingerprints_of_the_input_and_the_events(tmp_path):
    path = tmp_path / 'run_ieeg.edf'
    path.write_bytes(b'0' * 10)
    assert file_fingerprint(str(path)).startswith('10 bytes, ')
    events = np.array([[100, 0, 1], [300, 0, 2]])
    metadata = pd.DataFrame({'trial': [1, 2], 'response': ['yes', 'no']})
    same = events_fingerprint(events.copy(), metadata.copy())
    assert events_fingerprint(events, metadata) == same
    assert events_fingerprint(events[:1], metadata[:1]) != same
    assert events_fingerprint(events, metadata.assign(response=['yes', 'yes'])) != same


def _night_paths(tmp_path, runs=('01', '02')):
    return [{'continuous': str(tmp_path / f'sub-01_ses-01_run-{run}_bipolar'),
             'bipolar_sets_session': str(tmp_path / 'sub-01_ses-01_bipolar_sets.tsv')} for run in runs]


def _write_night_set(night_paths, number):
    for paths in night_paths:
        open(f"{night_set_stem(paths, number)}_raw.fif", 'w').close()


NIGHT = {'code': 'seegma 0.1.0 @ abc1234', 'input': {'01': '10 bytes, 2026-10-16 10:00:00'}, 'line_freq': 50,
         'channels_excluded': ['A01-A02'], 'filter_order': 4}
HIGH_GAMMA = [(70, 90), (80, 100)]


def test_a_night_keeps_its_set_when_all_is_the_same_a_band_added_to_it(tmp_path):
    night = _night_paths(tmp_path)
    assert night_set_for(None, night, NIGHT, [HIGH_GAMMA]) == ('01', False)
    _write_night_set(night, '01')
    log_night_set(None, night, '01', NIGHT, [HIGH_GAMMA])
    assert night_set_for(None, night, dict(NIGHT), [HIGH_GAMMA]) == ('01', True)
    # another band, the rest the same: added to the set, the bands written kept in its row
    assert night_set_for(None, night, NIGHT, [[(1, 4)]]) == ('01', True)
    log_night_set(None, night, '01', NIGHT, [[(1, 4)]])
    row = pd.read_csv(night[0]['bipolar_sets_session'], sep='\t', dtype=str).iloc[0]
    assert json.loads(row['freqs']) == {'band-70-100Hz': [[70, 90], [80, 100]], 'band-1-4Hz': [[1, 4]]}
    assert last_night_set(night[0]) == '01'


@pytest.mark.parametrize('change', [{'line_freq': 60}, {'filter_order': 2}, {'channels_excluded': []},
                                    {'input': {'01': '10 bytes, 2026-10-17 09:00:00'}},
                                    {'code': 'seegma 0.1.0 @ def5678'}])
def test_any_setting_of_a_night_changed_gives_a_new_set(tmp_path, change):
    night = _night_paths(tmp_path)
    _write_night_set(night, '01')
    log_night_set(None, night, '01', NIGHT, [HIGH_GAMMA])
    assert night_set_for(None, night, {**NIGHT, **change}, [HIGH_GAMMA]) == ('02', False)


def test_a_band_of_other_sub_bands_gives_a_new_set_of_the_night(tmp_path):
    night = _night_paths(tmp_path)
    _write_night_set(night, '01')
    log_night_set(None, night, '01', NIGHT, [HIGH_GAMMA])
    assert night_set_for(None, night, NIGHT, [[(70, 100)]]) == ('02', False)      # band-70-100Hz too


def test_a_set_of_the_night_missing_in_one_run_is_not_taken(tmp_path):
    night = _night_paths(tmp_path)
    _write_night_set(night[:1], '01')                          # run 02 deleted
    log_night_set(None, night, '01', NIGHT, [HIGH_GAMMA])
    assert night_set_for(None, night, NIGHT, [HIGH_GAMMA]) == ('02', False)


def test_step06_never_takes_a_set_of_the_night_left_unfinished(tmp_path):
    night = _night_paths(tmp_path)
    _write_night_set(night, '01')
    log_night_set(None, night, '01', NIGHT, [HIGH_GAMMA])
    _write_night_set(night[:1], '02')         # stopped after run 01: no row
    assert [last_night_set(paths) for paths in night] == ['01', '01']


def test_a_night_without_a_set_says_to_run_step05_B(tmp_path):
    paths = _night_paths(tmp_path, ('01',))[0]
    with pytest.raises(FileNotFoundError, match='run step05_B first'):
        last_night_set(paths)


def test_the_decisions_of_step06_are_named_after_their_set(tmp_path):
    paths = {'epochs': str(tmp_path / 'run_epochs_stim')}
    on_set = {**paths, 'epochs': epochs_set_stem(paths, '02')}
    assert os.path.basename(bad_epochs_path(on_set, '01')) == 'run_epochs_stim-02_bad_epochs-01.tsv'
