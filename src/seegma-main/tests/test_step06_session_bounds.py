"""step06: the bounds of the artefacts computed on every run of a session (stage_bounds), so that an
epoch is judged by the same rule whichever run it falls in - a night cut into runs is judged as the
whole night, a stage too short in one run to be judged alone is judged with the rest of the night -,
the channels of a task that respond found over every run, what a decision records of its proposal,
and the figure of the whole night."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")
os.environ.setdefault("MPLBACKEND", "Agg")

import mne  # noqa: E402

from seegma.preprocess.epochs import evoked_responding, propose_bad_epochs, stage_bounds  # noqa: E402
from seegma.preprocess.night_epochs import propose_night_epochs  # noqa: E402

# a night of 4 runs: REM in two short stretches of 6 epochs, in runs 2 and 4
STAGES = ['wake'] * 12 + ['N2'] * 20 + ['REM'] * 6 + ['N3'] * 20 + ['N2'] * 14 + ['REM'] * 6
RUNS = [(0, 32), (32, 38), (38, 72), (72, 78)]       # the epochs of each run, [start, stop)


def _peaks(artefacts=()):
    """The peak of 6 channels in the 30 windows of each epoch: N3 ten times larger, REM larger than
    wake; `artefacts`: (epoch, first window, n windows) on every channel."""
    rng = np.random.default_rng(1)
    peaks = rng.uniform(40e-6, 60e-6, (len(STAGES), 30, 6))
    scale = {'N3': 10.0, 'REM': 1.5}
    for i, stage in enumerate(STAGES):
        peaks[i] *= scale.get(stage, 1.0)
    for epoch, window, n in artefacts:
        peaks[epoch, window:window + n] = 5e-3
    return peaks


def test_a_night_cut_into_runs_is_judged_as_the_whole_night():
    peaks = _peaks(artefacts=[(3, 10, 2), (35, 4, 3), (60, 0, 1), (75, 20, 2)])
    whole = propose_night_epochs(peaks, STAGES, 0.25)
    bounds = stage_bounds(peaks, STAGES, 6.0, scope='the runs 01, 02, 03, 04 of the night')
    cut = [propose_night_epochs(peaks[a:b], STAGES[a:b], 0.25, bounds=bounds) for a, b in RUNS]
    for k in range(4):                         # proposed, share_out, artefact_s, judged
        np.testing.assert_array_equal(np.concatenate([c[k] for c in cut]), whole[k])
    assert np.flatnonzero(whole[0]).tolist() == [3, 35, 60, 75]
    # judged run by run, the 6 epochs of REM of runs 2 and 4 are too few: not judged, their artefacts
    # left to the eye; over the night, 12, and judged
    alone = [propose_night_epochs(peaks[a:b], STAGES[a:b], 0.25) for a, b in RUNS]
    assert not alone[1][3].any() and not alone[1][0].any()
    assert whole[3].all()


def test_the_bounds_of_a_stage_do_not_depend_on_the_run():
    """What made the cut matter: the bounds of N2 in one run, from its own epochs only, are not
    those of N2 in another; over the night there is one bound per channel and stage."""
    peaks = _peaks()
    peaks[RUNS[2][0]:RUNS[2][1]] *= np.where(np.asarray(STAGES[RUNS[2][0]:RUNS[2][1]]) == 'N2', 1.6, 1.0)[:, None, None]
    first = stage_bounds(peaks[:32], STAGES[:32]).bound('N2')
    third = stage_bounds(peaks[38:72], STAGES[38:72]).bound('N2')
    assert (third > 1.3 * first).all()
    night = stage_bounds(peaks, STAGES)
    assert night.counts == {'N2': 34, 'N3': 20, 'wake': 12, 'REM': 12}
    assert night.few == () and stage_bounds(peaks[:38], STAGES[:38]).few == ('REM',)


def _task(n=60, respond=(0, 1), artefact=(7, 33), stages=None):
    """Epochs of a task: 8 channels, `respond` with a large response after 0, an artefact on every
    channel in each epoch of `artefact`."""
    rng = np.random.default_rng(2)
    times = np.linspace(-0.2, 0.6, 81)
    data = rng.normal(0, 20e-6, (n, 8, len(times)))
    for ch in respond:
        data[:, ch, times > 0.05] += 300e-6 * np.sin(np.pi * times[times > 0.05] / 0.55)
    for e in artefact:
        data[e, :, 10] = 3e-3                  # before 0: not an evoked response
    info = mne.create_info([f"A{i:02d}-A{i + 1:02d}" for i in range(1, 9)], 100.0, "seeg")
    return mne.EpochsArray(data, info, tmin=-0.2, verbose="error"), stages


def test_the_epochs_of_a_task_are_judged_by_the_bounds_and_responses_of_every_run():
    epochs, _ = _task()
    stages = ['N2'] * 30 + ['N3'] * 30
    whole = propose_bad_epochs(epochs, 0.25, stages=stages)
    data = epochs.get_data()
    peaks = np.abs(data).max(axis=2)
    bounds = stage_bounds(peaks, stages)
    responding = evoked_responding(data.mean(axis=0), epochs.times)
    assert np.flatnonzero(responding).tolist() == [0, 1]
    runs = [(0, 20), (20, 45), (45, 60)]
    cut = [propose_bad_epochs(epochs[a:b], 0.25, stages=stages[a:b], bounds=bounds, responding=responding)
           for a, b in runs]
    for k in range(3):
        np.testing.assert_array_equal(np.concatenate([c[k] for c in cut]), whole[k])
    assert np.flatnonzero(whole[0]).tolist() == [7, 33]
    # a task not recorded during sleep: one group, the same
    plain = propose_bad_epochs(epochs, 0.25)
    flat = stage_bounds(peaks)
    cut = [propose_bad_epochs(epochs[a:b], 0.25, bounds=flat, responding=responding) for a, b in runs]
    np.testing.assert_array_equal(np.concatenate([c[0] for c in cut]), plain[0])
    with pytest.raises(ValueError, match='per stage'):
        propose_bad_epochs(epochs, 0.25, bounds=bounds)


def test_a_channel_responds_or_not_in_every_run():
    """Found run by run, a channel with a weak response votes in one run and not in another; over
    the session, the same answer for all."""
    epochs, _ = _task(respond=(), artefact=())
    data = epochs.get_data().copy()
    data[:30, 2, epochs.times > 0.05] += 150e-6                     # responds in the first half only
    per_run = [evoked_responding(data[a:b].mean(axis=0), epochs.times)[2] for a, b in ((0, 30), (30, 60))]
    assert per_run == [True, False]
    assert evoked_responding(data.mean(axis=0), epochs.times)[2]


def test_a_decision_records_its_bounds_and_a_decision_kept_keeps_them(tmp_path):
    from functions.epochs_quality import write_decision_sidecar
    from seegma.io.epochs import decision_method
    tsv = str(tmp_path / "run_bipolar-01_bad_epochs-01.tsv")
    peaks = _peaks()
    bounds = stage_bounds(peaks, STAGES, scope='the runs 01, 02 of the night')
    described = bounds.describe([f'ch{i}' for i in range(6)])
    assert described['Stages']['REM']['Judged'] and len(described['Stages']['N2']['Median']) == 6
    assert 40 < described['Stages']['wake']['Median'][0] < 60                # uV
    write_decision_sidecar(tsv, 'sleepseeg', {'Bounds': described, 'Runs': ['01', '02']})
    write_decision_sidecar(tsv, 'sleepseeg', None)                 # kept as it was: its proposal stays
    with open(tsv[:-4] + '.json', encoding='utf-8') as f:
        content = json.load(f)
    assert decision_method(tsv) == 'sleepseeg' and content['Proposal']['Runs'] == ['01', '02']
    assert content['Proposal']['Bounds']['Scope'] == 'the runs 01, 02 of the night'
    # a task not recorded during sleep: no scoring method, a .json for its proposal all the same
    task = str(tmp_path / "run_epochs-01_bad_epochs-01.tsv")
    write_decision_sidecar(task, None, {'Runs': ['01']})
    assert decision_method(task) is None and os.path.isfile(task[:-4] + '.json')
    write_decision_sidecar(str(tmp_path / "none_bad_epochs-01.tsv"), None, None)
    assert not os.path.isfile(str(tmp_path / "none_bad_epochs-01.json"))


def _decision(path, a, b, proposal):
    peaks = _peaks(artefacts=[(3, 10, 2), (60, 0, 1)])
    bounds = stage_bounds(peaks, STAGES)
    proposed, share_out, artefact_s, judged = propose_night_epochs(peaks[a:b], STAGES[a:b], 0.25, bounds=bounds)
    pd.DataFrame({'epoch': np.arange(b - a), 'onset': 30.0 * np.arange(b - a), 'duration': 30.0,
                  'stage': STAGES[a:b], 'judged': judged, 'share_out': share_out, 'artefact_s': artefact_s,
                  'ied_share': np.nan, 'ied_s': np.nan, 'amplitude': np.log10(peaks[a:b].max(axis=(1, 2)) * 1e6),
                  'delta_db': np.linspace(-5, 5, b - a), 'high_db': np.linspace(5, -5, b - a),
                  'proposed': proposed, 'reason': '',
                  'bad': proposed}).to_csv(path, sep='\t', index=False, na_rep='n/a')
    with open(path[:-4] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'ScoringMethod': 'sleepseeg', 'Proposal': proposal}, f)


@pytest.mark.parametrize('clock', [True, False])
def test_the_figure_of_the_whole_night_puts_the_runs_end_to_end(tmp_path, clock):
    from functions.night_quality import plot_night_summary, plot_night_summary_scatter
    start = pd.Timestamp('2026-03-02 22:00:00')
    runs = []
    for k, (a, b) in enumerate(RUNS):
        run = f'{k + 1:02d}'
        tsv = str(tmp_path / f'sub-01_ses-01_run-{run}_bipolar-01_bad_epochs-0{1 + k % 2}.tsv')
        if run != '03':                                            # run 03 never judged: a gap
            _decision(tsv, a, b, {'ArtefactShare': 0.25, 'MinArtefact': 1.0 if run != '04' else 2.0,
                                  'MinIed': None})
        runs.append({'run': run, 'table': tsv if run != '03' else None, 'end': 30.0 * (b - a),
                     'start': start + pd.Timedelta(seconds=30 * a + 120 * k) if clock else None})
    path = str(tmp_path / 'sub-01_ses-01_bipolar-01_bad_epochs.png')
    plot_night_summary(None, runs, path)
    assert os.path.getsize(path) > 0
    # the figures of control of the whole night: the epochs of every run judged on them
    path = str(tmp_path / 'sub-01_ses-01_bipolar-01_epochs.png')
    plot_night_summary_scatter(None, runs, path)
    assert os.path.getsize(path) > 0


def test_the_figures_of_control_of_the_night_leave_out_a_decision_without_measures(tmp_path):
    """A decision written before the measures were recorded: left out, the figure made of the others,
    and none when no run is left."""
    from functions.night_quality import plot_night_summary_scatter
    old = str(tmp_path / 'sub-01_ses-01_run-01_bipolar-01_bad_epochs-01.tsv')
    new = str(tmp_path / 'sub-01_ses-01_run-02_bipolar-01_bad_epochs-01.tsv')
    _decision(old, *RUNS[0], {})
    pd.read_csv(old, sep='\t').drop(columns=['amplitude', 'delta_db', 'high_db']).to_csv(old, sep='\t', index=False)
    _decision(new, *RUNS[1], {})
    path = str(tmp_path / 'night_epochs.png')
    plot_night_summary_scatter(None, [{'run': '01', 'table': old, 'start': None, 'end': None},
                                      {'run': '02', 'table': None, 'start': None, 'end': None}], path)
    assert not os.path.isfile(path)
    plot_night_summary_scatter(None, [{'run': '01', 'table': old, 'start': None, 'end': None},
                                      {'run': '02', 'table': new, 'start': None, 'end': None}], path)
    assert os.path.getsize(path) > 0


def test_no_figure_of_the_night_before_a_run_is_judged(tmp_path):
    from functions.night_quality import plot_night_summary
    path = str(tmp_path / 'night.png')
    plot_night_summary(None, [{'run': '01', 'table': None, 'start': None, 'end': 60.0},
                              {'run': '02', 'table': None, 'start': None, 'end': 60.0}], path)
    assert not os.path.isfile(path)


def test_the_ieds_per_stage_add_up_the_runs_and_leave_out_the_epochs_rejected(tmp_path, monkeypatch):
    """night_ied_stages: the last decision of each run and the detection it was taken on, the runs
    added up before dividing; before = every epoch but those rejected for an artefact, after = those
    kept. A run without a decision is left out."""
    import functions.step06 as step06
    channels = ['A01-A02', 'B01-B02']
    tables, files = {}, {}
    for run, (stages, bad, reason) in {'01': (['N2', 'N2', 'wake'], [False, True, True], ['', 'ied', 'artefact']),
                                       '02': (['N2', 'REM'], [False, False], ['', ''])}.items():
        table = pd.DataFrame({'epoch': range(len(stages)), 'onset': 30.0 * np.arange(len(stages)), 'duration': 30.0,
                              'stage': stages, 'reason': reason, 'bad': bad})
        tables[run] = str(tmp_path / f'run-{run}_bad_epochs-01.tsv')
        table.to_csv(tables[run], sep='\t', index=False, na_rep='n/a')
        spikes = pd.DataFrame({'channel': ['A01-A02'] * len(stages), 'time_s': 30.0 * np.arange(len(stages)) + 5})
        files[run] = {'detections': str(tmp_path / f'run-{run}_ied.tsv'), 'sidecar': str(tmp_path / f'run-{run}_ied.json')}
        spikes.to_csv(files[run]['detections'], sep='\t', index=False)
        with open(files[run]['sidecar'], 'w', encoding='utf-8') as f:
            json.dump({'Description': 'aied (P(IED) > 0.7, montage car)', 'Channels': channels}, f)
    run_paths = [('01', {'run': '01'}), ('02', {'run': '02'}), ('03', {'run': '03'})]
    monkeypatch.setattr(step06, 'last_night_set', lambda paths: '01')
    monkeypatch.setattr(step06, 'night_set_stem', lambda paths, night_set: paths['run'])
    monkeypatch.setattr(step06, 'last_decision_path', lambda decisions: tables.get(decisions['continuous']))
    monkeypatch.setattr(step06, 'decision_detection', lambda decisions, tsv: ('aied-p0.7-car', None))
    monkeypatch.setattr(step06, 'decision_detection_paths', lambda log, decisions, tag, d: files[decisions['continuous']])
    monkeypatch.setattr(step06, '_session_stem', lambda paths, night_set: str(tmp_path / 'ses'))
    drawn = {}
    monkeypatch.setattr(step06, 'plot_ied_stage_rates', lambda before, after, title, path: drawn.update(
        before=before, after=after, title=title))
    path = step06.night_ied_stages(None, run_paths, '04')
    assert path == str(tmp_path / 'ses_ied_stages-04.png')
    (before, minutes_before), (after, minutes_after) = drawn['before'], drawn['after']
    # before: run-01's two N2 epochs (one rejected for its IEDs only) and run-02's N2; wake rejected
    # for an artefact; after: the epochs kept
    assert before.loc['A01-A02', 'N2'] == 3 and before.loc['A01-A02', 'wake'] == 0
    assert minutes_before['N2'] == 1.5 and minutes_before['wake'] == 0 and minutes_before['REM'] == 0.5
    assert after.loc['A01-A02', 'N2'] == 2 and minutes_after['N2'] == 1.0
    assert before.loc['B01-B02'].sum() == 0
    assert 'run-01 01' in drawn['title'] and 'run-03' not in drawn['title']


def test_no_figure_of_the_ieds_per_stage_without_a_decision_taken_on_them(tmp_path, monkeypatch):
    import functions.step06 as step06
    monkeypatch.setattr(step06, 'last_night_set', lambda paths: '01')
    monkeypatch.setattr(step06, 'night_set_stem', lambda paths, night_set: 'x')
    monkeypatch.setattr(step06, 'last_decision_path', lambda decisions: str(tmp_path / 'x_bad_epochs-01.tsv'))
    monkeypatch.setattr(step06, 'decision_detection', lambda decisions, tsv: (None, None))
    assert step06.night_ied_stages(None, [('01', {})], '01') is None


def test_the_figure_of_the_ieds_per_stage_is_drawn(tmp_path):
    from seegma.preprocess.ied import ied_stage_counts
    from seegma.viz.ied import plot_ied_stage_rates
    epochs = pd.DataFrame({'onset': 30.0 * np.arange(12), 'duration': 30.0,
                           'stage': ['wake'] * 2 + ['N2'] * 6 + ['N3'] * 3 + ['REM']})
    spikes = pd.DataFrame({'channel': ['A01-A02', 'B01-B02'] * 10, 'time_s': np.linspace(1, 340, 20)})
    channels = ['A01-A02', 'A02-A03', 'B01-B02']
    keep = np.arange(12) != 4
    path = tmp_path / 'stages.png'
    plot_ied_stage_rates(ied_stage_counts(spikes, epochs, channels),
                         ied_stage_counts(spikes, epochs, channels, keep=keep), 'aied', str(path))
    assert path.stat().st_size > 0
