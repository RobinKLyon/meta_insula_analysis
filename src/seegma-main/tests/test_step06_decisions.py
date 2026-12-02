"""step06's decisions, numbered: a number stands for the settings of a proposal and is shared by the
runs of a session, a table is never written over, and the bad epochs file says what each run removed
(functions/epochs_quality.py)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")
os.environ.setdefault("MPLBACKEND", "Agg")

from functions.epochs_quality import (bad_epochs_log_path, bad_epochs_path, clean_number, clean_path,  # noqa: E402
                                      decision_detection, decision_log, decision_note, last_decision_path,
                                      log_bad_epochs, next_number, session_number, settle_changed_decision,
                                      settle_decision, write_decision_sidecar)

TRIALS = np.arange(1, 9)
SETTINGS = {'ArtefactShare': 0.25, 'IedShare': 0.1}
OTHER = {'ArtefactShare': 0.25, 'IedShare': 0.3}


class _Epochs:
    """What the decisions read of the epochs of step05_B: their number and trials."""
    metadata = pd.DataFrame({'trial': TRIALS})

    def __len__(self):
        return TRIALS.size


def _rejecting(*epochs):
    return np.isin(np.arange(TRIALS.size), epochs)


def _write(rejected):
    def write(path):
        pd.DataFrame({'epoch': np.arange(TRIALS.size), 'trial': TRIALS, 'bad': rejected}).to_csv(
            path, sep='\t', index=False)
    return write


def _decide(paths, session, rejected, settings=SETTINGS, method=None):
    """What step06 does with a decision: its number, its table, its .json, its line."""
    wanted = session_number(None, session, method, settings)
    number, new = settle_decision(None, paths, wanted, session, _write(rejected))
    if new:
        write_decision_sidecar(bad_epochs_path(paths, number), method, settings)
    log_bad_epochs(None, paths, number, rejected)
    return number, new


def _session(tmp_path, n=2):
    return [{'epochs': str(tmp_path / f'sub-01_run-0{k + 1}_epochs_stim')} for k in range(n)]


def test_a_number_stands_for_settings_and_the_runs_of_a_session_share_it(tmp_path):
    session = _session(tmp_path)
    one, two = session
    assert last_decision_path(one) is None
    assert next_number(session) == '01'
    assert _decide(one, session, _rejecting(2, 5)) == ('01', True)
    assert _decide(two, session, _rejecting(1)) == ('01', True)      # other epochs, the same settings
    # other settings: the next number, even when they reject the same epochs
    assert _decide(one, session, _rejecting(2, 5), OTHER) == ('02', True)
    assert _decide(two, session, _rejecting(1, 3), OTHER) == ('02', True)
    assert os.path.isfile(bad_epochs_path(one, '01')) and os.path.isfile(bad_epochs_path(one, '02'))
    # the first settings again, the same table: its number, nothing written, and the last decision
    # is the last line, not the highest number
    table = bad_epochs_path(one, '01')
    written = os.path.getmtime(table)
    assert _decide(one, session, _rejecting(2, 5)) == ('01', False)
    assert os.path.getmtime(table) == written
    assert last_decision_path(one) == table
    lines = open(bad_epochs_log_path(one), encoding='utf-8').read().splitlines()
    assert [line.split('\t')[1:] for line in lines] == [
        [' file 01 ', ' epochs removed: [2, 5]'], [' file 02 ', ' epochs removed: [2, 5]'],
        [' file 01 ', ' epochs removed: [2, 5]']]
    assert all(line.startswith('date: ') for line in lines)


def test_one_run_alone_takes_the_number_of_the_session(tmp_path):
    session = _session(tmp_path, 3)
    for paths in session:
        _decide(paths, session, _rejecting(1))
    assert _decide(session[1], session, _rejecting(1), OTHER) == ('02', True)   # --runs 02, new settings
    assert not os.path.isfile(bad_epochs_path(session[0], '02'))
    # the whole session on those settings then: the number of the run tried alone
    assert _decide(session[0], session, _rejecting(1), OTHER) == ('02', True)
    # and new settings after it: above every run
    assert _decide(session[0], session, _rejecting(1), {'ArtefactShare': 0.5}) == ('03', True)


def test_the_same_settings_giving_another_table_never_write_over_it(tmp_path):
    session = _session(tmp_path)
    one = session[0]
    _decide(one, session, _rejecting(2))
    table = bad_epochs_path(one, '01')
    first = open(table, encoding='utf-8').read()
    # corrected by eye, or stages scored again: the same settings, another table
    assert _decide(one, session, _rejecting(2, 7)) == ('02', True)
    assert open(table, encoding='utf-8').read() == first
    assert not os.path.isfile(f'{table}.new')
    with open(bad_epochs_path(one, '02').replace('.tsv', '.json'), encoding='utf-8') as f:
        assert json.load(f)['Proposal'] == SETTINGS


def test_another_scoring_method_is_another_number(tmp_path):
    session = _session(tmp_path)
    _decide(session[0], session, _rejecting(2), method='sleepseeg')
    assert session_number(None, session, 'sleepseeg', SETTINGS) == '01'
    assert session_number(None, session, 'yasa', SETTINGS) == '02'


def test_a_decision_older_than_the_settings_in_its_json_is_left_with_its_number(tmp_path):
    session = _session(tmp_path)
    _write(_rejecting(2))(bad_epochs_path(session[0], '03'))
    assert session_number(None, session, None, SETTINGS) == '04'


def test_a_decision_changed_by_eye_takes_the_next_number_or_that_of_the_same_table(tmp_path):
    session = _session(tmp_path)
    one, two = session
    _decide(one, session, _rejecting(2))
    _decide(two, session, _rejecting(2), OTHER)
    kept = bad_epochs_path(one, '01')
    pd.read_csv(kept, sep='\t').assign(proposed=False, reason='').to_csv(kept, sep='\t', index=False)
    number, new = settle_changed_decision(None, one, kept, _rejecting(2, 3), None, session)
    assert (number, new) == ('03', True)                # above the 02 of the other run
    assert settle_changed_decision(None, one, kept, _rejecting(2, 3), None, session) == ('03', False)
    assert not os.path.isfile(f'{kept}.new')


def test_clean_files_carry_the_number_of_their_decision():
    assert clean_path('/d/run_epochs_stim_band-70-148Hz_db-epo.fif', '03') == \
        '/d/run_epochs_stim_band-70-148Hz_db_clean-03-epo.fif'


def test_the_clean_epochs_of_the_same_rejection_are_written_once(tmp_path, monkeypatch):
    import functions.epochs_quality as quality
    session = _session(tmp_path, 1)
    paths = session[0]
    files = {'raw': str(tmp_path / 'run_raw-epo.fif')}
    assert clean_number(None, paths, files, _Epochs(), _rejecting(2)) is None      # no decision yet
    _decide(paths, session, _rejecting(2))
    assert clean_number(None, paths, files, _Epochs(), _rejecting(2)) is None      # its files not written
    open(clean_path(files['raw'], '01'), 'wb').close()
    monkeypatch.setattr(quality.mne, 'read_epochs', lambda *a, **k: list(range(TRIALS.size - 1)))
    assert clean_number(None, paths, files, _Epochs(), _rejecting(2)) == '01'
    assert clean_number(None, paths, files, _Epochs(), _rejecting(3, 4)) is None
    # a file that does not hold the epochs left is not reused
    monkeypatch.setattr(quality.mne, 'read_epochs', lambda *a, **k: list(range(TRIALS.size)))
    assert clean_number(None, paths, files, _Epochs(), _rejecting(2)) is None


def test_a_decision_on_the_clean_epochs_of_another_says_so(tmp_path):
    paths = _session(tmp_path, 1)[0]
    _write(_rejecting(2))(bad_epochs_path(paths, '02'))
    write_decision_sidecar(bad_epochs_path(paths, '02'), None, SETTINGS, clean='01')
    log_bad_epochs(None, paths, '02', _rejecting(2), 'restored: x', clean='01')
    log_bad_epochs(None, paths, '02', _rejecting(2), clean='02')
    with open(bad_epochs_path(paths, '02').replace('.tsv', '.json'), encoding='utf-8') as f:
        assert json.load(f)['CleanEpochs'] == '01'
    assert open(bad_epochs_log_path(paths), encoding='utf-8').read().splitlines()[0].split('\t')[2] == ' clean 01 '
    first, second = decision_log(paths)
    assert (first['file'], first['clean'], first['removed'], first['settings']) == ('02', '01', 1, 'restored: x')
    assert (second['clean'], second['settings']) == ('02', '')
    assert last_decision_path(paths) == bad_epochs_path(paths, '02')


def test_the_detection_of_a_decision_from_its_json_or_the_words_of_its_line(tmp_path):
    paths = _session(tmp_path, 1)[0]
    table = bad_epochs_path(paths, '01')
    log_bad_epochs(None, paths, '01', _rejecting(2), 'scoring=sleepseeg, bad_epochs_min_ied=5, '
                   'ied=aied (P(IED) > 0.7, montage car), bounds over the runs 01, 02 of the night')
    log_bad_epochs(None, paths, '01', _rejecting(2), 'kept: run_bad_epochs-01.tsv')
    assert decision_detection(paths, table) == (None, 'aied (P(IED) > 0.7, montage car)')
    assert decision_detection(paths, bad_epochs_path(paths, '02')) == (None, None)
    write_decision_sidecar(table, None, {'Detection': {'Tag': 'aied-p0.9-car', 'Description': 'words'}})
    assert decision_detection(paths, table) == ('aied-p0.9-car', 'words')


def test_the_settings_of_a_decision_in_a_line():
    assert decision_note({}) == ''
    assert decision_note({'ArtefactShare': 0.25, 'MinArtefact': 1, 'RobustSd': 6.0, 'IedShare': 0.1, 'MinIed': 5,
                          'IedMargin': None, 'Detection': {'Description': 'aied (P(IED) > 0.9, montage car)'}}) == \
        'aied (P(IED) > 0.9, montage car), artefact share 0.25, min artefact 1, robust SD 6, IED share 0.1, min IED 5'


def test_without_a_window_the_epochs_are_proposed_again(tmp_path, monkeypatch):
    # a server: a run of step06 again applies its settings anew (bad_epochs_ied_share changed...),
    # instead of keeping the last decision - which stays, under its own number
    import functions.epochs_quality as quality

    session = _session(tmp_path, 1)
    paths = session[0]
    assert _decide(paths, session, _rejecting(2, 5))[0] == '01'
    monkeypatch.setattr(quality, 'can_show_windows', lambda: False)
    assert quality.previous_bad_epochs(None, last_decision_path(paths), _Epochs()) is None
    assert _decide(paths, session, _rejecting(2, 5, 7), OTHER)[0] == '02'
    assert os.path.isfile(bad_epochs_path(paths, '01'))


@pytest.mark.parametrize('settings', ['kept: run_bad_epochs-01.tsv', ''])
def test_a_line_that_names_no_detector(settings):
    from functions.epochs_quality import detector_words
    assert detector_words(settings) is None
