"""step06: a decision kept. Whether to keep it is asked before anything is computed, and it is read
back from its table: no bounds, no measure, no IED detected, whatever cfg.py says now; unchanged, no
thing is written; changed in the viewer, a new decision made from its table, its proposal the one
it was taken on."""
import json
import logging
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")
os.environ.setdefault("MPLBACKEND", "Agg")

import mne  # noqa: E402

from functions import epochs_quality, step06  # noqa: E402
from functions.epochs_quality import (bad_epochs_log_path, bad_epochs_path, last_decision_path,  # noqa: E402
                                      log_bad_epochs, number_of_decision, write_changed_decision)
from functions.ied_detection import bipolar_ied_paths, read_kept_ieds  # noqa: E402

SFREQ = 64.0
CHANNELS = ['A01-A02', 'A02-A03', 'B01-B02']
STAGES = ['N2'] * 6 + ['REM'] * 2
LOGGER = logging.getLogger('test_step06_kept')
# the proposal of the decision, other than the settings of cfg.py (SETTINGS): it is the one that counts
PROPOSAL = {'ArtefactShare': 0.5, 'MinArtefact': 3.0, 'IedShare': 0.4, 'IedMargin': 0.25, 'MinIed': 2.0,
            'Runs': ['01', '02']}
SETTINGS = SimpleNamespace(
    proposal=SimpleNamespace(share=0.25, min_artefact=1.0, ied_share=0.1, ied_margin=0.0, min_ied=1.0),
    detection=None, scoring_method='sleepseeg', automatic_scoring=True, visual_inspection=False, has_sleep=False,
    freqs=[], baseline_mode=['db'])


def _fail(*args, **kwargs):
    pytest.fail('computed for a decision kept')


def _no_computation(monkeypatch):
    for name in ('night_measures', 'propose_night_epochs', 'bipolar_ieds', 'read_ieds',
                 'propose_bad_epochs', 'task_bipolar_signal'):
        monkeypatch.setattr(step06, name, _fail)


def _night(tmp_path, monkeypatch):
    """A run of a night on set 01, decided once (decision 01: epochs 1 and 2 rejected, 2 proposed by
    nobody), its detections on disk."""
    stem = str(tmp_path / 'sub-01_ses-01_run-01_bipolar')
    paths = {'continuous': stem, 'sleep_stages': str(tmp_path / 'stages.tsv'), 'log6': None}
    n = int((30 * len(STAGES) + 1) * SFREQ)
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 20e-6, (len(CHANNELS), n)),
                          mne.create_info(CHANNELS, SFREQ, 'seeg'), verbose='error')
    raw.save(f'{stem}-01_raw.fif', verbose='error')
    stages = pd.DataFrame({'run': '01', 'onset': 30.0 * np.arange(len(STAGES)), 'duration': 30.0, 'stage': STAGES})
    monkeypatch.setattr(step06, 'last_night_set', lambda paths: '01')
    monkeypatch.setattr(step06, 'read_sleep_stages', lambda path, method=None: stages)
    set_paths = step06.night_decision_paths({**paths, 'continuous': f'{stem}-01'})
    tsv = bad_epochs_path(set_paths, '01')
    proposed = np.isin(np.arange(len(STAGES)), [1, 4])
    bad = np.isin(np.arange(len(STAGES)), [1, 2])
    pd.DataFrame({'epoch': np.arange(len(STAGES)), 'onset': stages['onset'], 'duration': 30.0, 'stage': STAGES,
                  'judged': [s != 'REM' for s in STAGES],
                  'share_out': [0.1, 0.9, 0.1, 0.1, 0.9, 0.1, np.nan, np.nan], 'artefact_s': 1.0 * proposed,
                  'ied_share': 0.5 * proposed, 'ied_s': 2.0 * proposed, 'amplitude': 1.5, 'delta_db': 0.5,
                  'high_db': -0.5, 'proposed': proposed,
                  'reason': np.where(proposed, 'artefact', np.where(bad, 'visual', '')),
                  'bad': bad}).to_csv(tsv, sep='\t', index=False, na_rep='n/a')
    with open(tsv[:-4] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'ScoringMethod': 'sleepseeg', 'Proposal': PROPOSAL}, f)
    log_bad_epochs(None, set_paths, '01', bad)
    out = bipolar_ied_paths(set_paths)
    pd.DataFrame({'channel': ['A01-A02', 'B01-B02'], 'time_s': [40.0, 41.0]}).to_csv(
        out['detections'], sep='\t', index=False)
    with open(out['sidecar'], 'w', encoding='utf-8') as f:
        json.dump({'Detector': 'aied', 'Montage': 'car', 'Date': '2026-11-03'}, f)
    return paths, set_paths, tsv


def _files(folder):
    return {name: os.path.getmtime(os.path.join(folder, name)) for name in sorted(os.listdir(folder))}


def test_the_question_comes_first_and_only_on_a_decision_there_is(tmp_path, monkeypatch):
    paths, _, tsv = _night(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    monkeypatch.setattr(epochs_quality, 'can_show_windows', lambda: True)
    monkeypatch.setattr(epochs_quality, 'ask_yes_no', lambda *a, **k: False)        # No: kept
    assert step06.kept_night_decision(LOGGER, SETTINGS, paths, '01') == tsv
    monkeypatch.setattr(epochs_quality, 'ask_yes_no', lambda *a, **k: True)         # Yes: marked again
    assert step06.kept_night_decision(LOGGER, SETTINGS, paths, '01') is None
    # no screen: proposed again, and with the stages of another method: never offered
    monkeypatch.setattr(epochs_quality, 'ask_yes_no', lambda *a, **k: pytest.fail('asked'))
    other = SimpleNamespace(**{**vars(SETTINGS), 'scoring_method': 'yasa'})
    assert step06.kept_night_decision(LOGGER, other, paths, '01') is None
    monkeypatch.setattr(epochs_quality, 'can_show_windows', lambda: False)
    assert step06.kept_night_decision(LOGGER, SETTINGS, paths, '01') is None
    os.remove(bad_epochs_log_path({'epochs': tsv.split('_bad_epochs')[0]}))
    os.remove(tsv)
    assert step06.kept_night_decision(LOGGER, SETTINGS, paths, '01') is None


def test_a_decision_kept_writes_nothing(tmp_path, monkeypatch):
    paths, set_paths, tsv = _night(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    monkeypatch.setattr(step06, 'inspect_night', _fail)         # no cfg.visual_inspection: no viewer
    monkeypatch.setattr(step06, 'read_kept_ieds', _fail)
    before = _files(tmp_path)
    with open(tsv, encoding='utf-8') as f:
        table = f.read()
    epochs, proposed, rejected, number = step06.keep_night_run(LOGGER, SETTINGS, paths, '01', tsv)
    assert number == '01' and len(epochs) == len(STAGES)
    assert np.flatnonzero(rejected).tolist() == [1, 2] and np.flatnonzero(proposed).tolist() == [1, 4]
    assert _files(tmp_path) == before                           # not even a line: no decision was taken
    with open(tsv, encoding='utf-8') as f:
        assert f.read() == table
    assert last_decision_path(set_paths) == tsv


def test_the_viewer_opens_on_the_decision_and_its_ieds_whatever_cfg_says_now(tmp_path, monkeypatch):
    paths, _, tsv = _night(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    seen = {}

    def viewer(log_path, raw_path, table, proposed, run, judged, measures, threshold, ieds, rejected):
        seen.update(proposed=np.flatnonzero(proposed).tolist(), rejected=np.flatnonzero(rejected).tolist(),
                    judged=int(judged.sum()), threshold=threshold, ieds=sorted(ieds),
                    share=measures['share_out'].iloc[1])
        return rejected.copy()

    monkeypatch.setattr(step06, 'inspect_night', viewer)
    review = SimpleNamespace(**{**vars(SETTINGS), 'visual_inspection': True})
    before = _files(tmp_path)
    assert step06.keep_night_run(LOGGER, review, paths, '01', tsv)[3] == '01'
    assert seen == {'proposed': [1, 4], 'rejected': [1, 2], 'judged': 6, 'threshold': 0.5,
                    'ieds': ['A01-A02', 'B01-B02'], 'share': 0.9}
    assert _files(tmp_path) == before                           # closed unchanged: nothing written


def test_changed_in_the_viewer_a_new_decision_made_from_the_kept_one(tmp_path, monkeypatch):
    paths, set_paths, tsv = _night(tmp_path, monkeypatch)
    _no_computation(monkeypatch)

    def viewer(log_path, raw_path, table, proposed, run, judged, measures, threshold, ieds, rejected):
        changed = rejected.copy()
        changed[[1, 2, 5]] = [False, False, True]               # back: 1 proposed, 2 by eye; 5 by eye
        return changed

    monkeypatch.setattr(step06, 'inspect_night', viewer)
    review = SimpleNamespace(**{**vars(SETTINGS), 'visual_inspection': True})
    with open(tsv, encoding='utf-8') as f:
        first = f.read()
    epochs, proposed, rejected, number = step06.keep_night_run(LOGGER, review, paths, '01', tsv)
    assert number == '02' and np.flatnonzero(rejected).tolist() == [5]
    new = bad_epochs_path(set_paths, '02')
    with open(tsv, encoding='utf-8') as f:
        assert f.read() == first                                # the decision kept stays
    old_table, table = pd.read_csv(tsv, sep='\t'), pd.read_csv(new, sep='\t')
    assert table.columns.tolist() == old_table.columns.tolist()
    others = [c for c in table if c not in ('bad', 'reason')]
    pd.testing.assert_frame_equal(table[others], old_table[others])
    assert table['reason'].fillna('').tolist() == ['', 'artefact', '', '', 'artefact', 'visual', '', '']
    with open(new[:-4] + '.json', encoding='utf-8') as f:
        assert json.load(f) == {'ScoringMethod': 'sleepseeg', 'Proposal': PROPOSAL}
    for suffix in ('.png', '_epochs.png', '_ied.png'):
        assert os.path.getsize(new.replace('.tsv', suffix)) > 0
    assert last_decision_path(set_paths) == new
    with open(bad_epochs_log_path(set_paths), encoding='utf-8') as f:
        assert f'kept: {os.path.basename(tsv)}, changed in the viewer' in f.read().splitlines()[-1]


def test_changed_back_to_an_earlier_decision_takes_its_number_and_leaves_its_files(tmp_path, monkeypatch):
    paths, set_paths, tsv = _night(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    second = bad_epochs_path(set_paths, '02')
    write_changed_decision(None, tsv, second, np.isin(np.arange(len(STAGES)), [5]))
    step06.write_decision_sidecar(second, 'sleepseeg', PROPOSAL)
    log_bad_epochs(None, set_paths, '02', np.isin(np.arange(len(STAGES)), [5]))
    assert last_decision_path(set_paths) == second
    monkeypatch.setattr(step06, 'inspect_night', lambda *a: np.isin(np.arange(len(STAGES)), [1, 2]))
    review = SimpleNamespace(**{**vars(SETTINGS), 'visual_inspection': True})
    before = _files(tmp_path)
    assert step06.keep_night_run(LOGGER, review, paths, '01', second)[3] == '01'
    log = os.path.basename(bad_epochs_log_path(set_paths))
    assert {k: v for k, v in _files(tmp_path).items() if k != log} == {k: v for k, v in before.items() if k != log}
    assert last_decision_path(set_paths) == tsv                 # its line makes it the last again


def test_the_ieds_of_a_decision_kept_gone_a_warning_and_no_detection(tmp_path, monkeypatch):
    paths, set_paths, tsv = _night(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    os.remove(bipolar_ied_paths(set_paths)['detections'])
    assert read_kept_ieds(None, set_paths) is None
    seen = {}

    def viewer(log_path, raw_path, table, proposed, run, judged, measures, threshold, ieds, rejected):
        seen['ieds'] = ieds
        return np.zeros_like(rejected)

    monkeypatch.setattr(step06, 'inspect_night', viewer)
    review = SimpleNamespace(**{**vars(SETTINGS), 'visual_inspection': True})
    assert step06.keep_night_run(LOGGER, review, paths, '01', tsv)[3] == '02'
    new = bad_epochs_path(set_paths, '02')
    assert seen['ieds'] is None and not os.path.isfile(new.replace('.tsv', '_ied.png'))
    assert os.path.isfile(new.replace('.tsv', '.png'))


def test_an_older_decision_without_measures_or_proposal_is_kept_all_the_same(tmp_path, monkeypatch):
    paths, set_paths, tsv = _night(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    pd.read_csv(tsv, sep='\t').drop(columns=['amplitude', 'delta_db', 'high_db']).to_csv(
        tsv, sep='\t', index=False, na_rep='n/a')
    with open(tsv[:-4] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'ScoringMethod': 'sleepseeg'}, f)
    seen = {}

    def viewer(log_path, raw_path, table, proposed, run, judged, measures, threshold, ieds, rejected):
        seen.update(measures=measures, threshold=threshold)
        return np.ones_like(rejected)

    monkeypatch.setattr(step06, 'inspect_night', viewer)
    review = SimpleNamespace(**{**vars(SETTINGS), 'visual_inspection': True})
    assert step06.keep_night_run(LOGGER, review, paths, '01', tsv)[3] == '02'
    assert seen['measures'] is None and seen['threshold'] == 0.25           # that of cfg.py
    new = bad_epochs_path(set_paths, '02')
    assert os.path.isfile(new.replace('.tsv', '.png'))
    assert not os.path.isfile(new.replace('.tsv', '_epochs.png'))


def test_number_of_a_decision():
    assert number_of_decision('/d/sub-01_run-01_bipolar-02_bad_epochs-13.tsv') == '13'


def _task(tmp_path, monkeypatch):
    """A run of a task, decided once: 6 epochs, 2 rejected, its IEDs on disk."""
    stem = str(tmp_path / 'run_epochs_stim-01')
    n_epochs = 6
    events = np.column_stack([np.arange(n_epochs) * 64 + 64, np.zeros(n_epochs, int), np.ones(n_epochs, int)])
    epochs = mne.EpochsArray(np.random.default_rng(1).normal(0, 1e-5, (n_epochs, len(CHANNELS), 64)),
                             mne.create_info(CHANNELS, SFREQ, 'seeg'), events=events, tmin=-0.25,
                             metadata=pd.DataFrame({'trial': np.arange(n_epochs) + 10}), verbose='error')
    files = {'raw': f'{stem}_raw-epo.fif'}
    epochs.save(files['raw'], verbose='error')
    paths = {'epochs': stem, 'continuous': str(tmp_path / 'run_bipolar'), 'log6': None}
    monkeypatch.setattr(step06, '_task_run', lambda logger, s, p: (paths, files))
    monkeypatch.setattr(step06, 'inspected_file', lambda log_path, f: ('raw', 'db'))
    tsv = bad_epochs_path(paths, '01')
    proposed, bad = np.isin(np.arange(n_epochs), [1]), np.isin(np.arange(n_epochs), [1, 2])
    pd.DataFrame({'epoch': np.arange(n_epochs), 'trial': np.arange(n_epochs) + 10, 'event': 'stim', 'share_out': 0.1,
                  'ied_share': 0.5 * proposed, 'proposed': proposed,
                  'reason': np.where(proposed, 'ied', np.where(bad, 'visual', '')),
                  'bad': bad}).to_csv(tsv, sep='\t', index=False)
    with open(tsv[:-4] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'Proposal': PROPOSAL}, f)
    log_bad_epochs(None, paths, '01', bad)
    out = bipolar_ied_paths(paths)
    pd.DataFrame({'channel': ['A01-A02'], 'time_s': [2.0]}).to_csv(out['detections'], sep='\t', index=False)
    return paths, tsv


def test_a_task_kept_reads_neither_the_session_nor_the_continuous_signal(tmp_path, monkeypatch):
    paths, tsv = _task(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    monkeypatch.setattr(step06, 'continuous_tmp', _fail)
    monkeypatch.setattr(step06, 'inspect_epochs', _fail)
    monkeypatch.setattr(step06, 'write_clean_epochs', _fail)
    monkeypatch.setattr(epochs_quality, 'can_show_windows', lambda: True)
    monkeypatch.setattr(epochs_quality, 'ask_yes_no', lambda *a, **k: False)
    assert step06.kept_task_decision(LOGGER, SETTINGS, paths, '01') == tsv
    before = _files(tmp_path)
    metadata, proposed, rejected, number = step06.keep_task_run(LOGGER, SETTINGS, paths, '01', tsv)
    assert number == '01' and metadata['trial'].tolist() == [10, 11, 12, 13, 14, 15]
    assert np.flatnonzero(rejected).tolist() == [1, 2]
    assert _files(tmp_path) == before


def test_a_task_changed_in_the_viewer_writes_its_clean_epochs(tmp_path, monkeypatch):
    paths, tsv = _task(tmp_path, monkeypatch)
    _no_computation(monkeypatch)
    seen = {}

    def viewer(log_path, epochs, proposed, touched, rejected):
        seen['touched'] = np.flatnonzero(touched.any(axis=1)).tolist()      # 2 s: margin of the decision
        changed = rejected.copy()
        changed[3] = True
        return changed

    monkeypatch.setattr(step06, 'inspect_epochs', viewer)
    monkeypatch.setattr(step06, 'write_clean_epochs', lambda log, files, rejected, number: seen.update(
        clean=(np.flatnonzero(rejected).tolist(), number)))
    review = SimpleNamespace(**{**vars(SETTINGS), 'visual_inspection': True})
    assert step06.keep_task_run(LOGGER, review, paths, '01', tsv)[3] == '02'
    assert seen['clean'] == ([1, 2, 3], '02') and seen['touched']
    new = bad_epochs_path(paths, '02')
    table = pd.read_csv(new, sep='\t')
    assert np.flatnonzero(table['bad']).tolist() == [1, 2, 3] and table.loc[3, 'reason'] == 'visual'
    assert table.loc[1, 'reason'] == 'ied'
    for suffix in ('.png', '_ied.png'):
        assert os.path.getsize(new.replace('.tsv', suffix)) > 0
    with open(new[:-4] + '.json', encoding='utf-8') as f:
        assert json.load(f)['Proposal'] == PROPOSAL
