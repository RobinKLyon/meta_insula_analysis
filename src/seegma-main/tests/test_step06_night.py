"""step06 without a task (functions/night_quality.py): the 30 s epochs of a night, from the table of
step05_A (those of one scoring method), on its continuous bipolar signal of step05_B, judged in
windows of 1 s against the epochs of their stage - a stage of too few epochs not judged -, the
decisions numbered and named after the set of the signal, another scoring method another decision,
the figures of control, and the viewers of a night and of a task."""
import os

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil")
os.environ.setdefault("MPLBACKEND", "Agg")

import mne  # noqa: E402


from seegma.preprocess.epochs import ied_windows, proposal_reasons  # noqa: E402
from seegma.preprocess.night_epochs import (measure_night_epochs, night_epochs, night_ied,  # noqa: E402
                                            propose_night_epochs)
from seegma.io.epochs import decision_method  # noqa: E402
from functions.epochs_quality import (bad_epochs_path, read_bad_epochs, session_number,  # noqa: E402
                                      last_decision_path, log_bad_epochs, previous_bad_epochs, write_decision_method,
                                      write_decision_sidecar)
from functions.night_quality import (night_decision_paths, plot_night_bad_epochs,  # noqa: E402
                                     plot_night_epochs_scatter, write_night_bad_epochs)
from functions.tracking import step06_results  # noqa: E402

SFREQ = 64.0
CONTACTS = [f"A{i:02d}" for i in range(1, 10)]                   # 9 contacts, 8 bipolar channels
STAGES = ['wake'] * 15 + ['N2'] * 15 + ['N3'] * 15 + ['REM'] * 3   # REM: too few epochs, not judged
FIRST = 1.25                                                      # where the first epoch starts
# the stages of the run in the table of step05_A, those of one method (read_sleep_stages)
STAGE_TABLE = pd.DataFrame({'run': '01', 'onset': FIRST + 30.0 * np.arange(len(STAGES)), 'duration': 30.0,
                            'stage': STAGES})

_QT_APP = None


def _offscreen_qt():
    """Qt without a screen, for the viewers. QT_QPA_PLATFORM=offscreen is not enough on Linux: mne
    opens its browser only on a valid X or Wayland display (mne/viz/backends/_utils.py, "Cannot
    connect to a valid display"), unless a QApplication exists already, which it then uses. Made
    here, offscreen, the tests run with no display at all (CI, ssh without X forwarding)."""
    pytest.importorskip("mne_qt_browser")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from qtpy.QtWidgets import QApplication
    global _QT_APP                                     # kept: an unreferenced QApplication is destroyed
    _QT_APP = QApplication.instance() or QApplication([])


def _night(tmp_path, artefacts=()):
    """A run of a night as step05_B writes it: the continuous bipolar signal of set 01. N3 has waves ten times larger
    than wake; `artefacts`: (epoch, second in it, length s) on every channel."""
    rng = np.random.default_rng(0)
    names = [f"{a}-{b}" for a, b in zip(CONTACTS[:-1], CONTACTS[1:])]
    n = int((FIRST + 30 * len(STAGES) + 2) * SFREQ)
    data = rng.normal(0, 20e-6, (len(names), n))
    for i, stage in enumerate(STAGES):
        if stage == 'N3':
            a = int((FIRST + 30 * i) * SFREQ)
            data[:, a:a + int(30 * SFREQ)] *= 10
    for epoch, second, length in artefacts:
        a = int((FIRST + 30 * epoch + second) * SFREQ)
        data[:, a:a + int(length * SFREQ)] += 5e-3
    raw = mne.io.RawArray(data, mne.create_info(names, SFREQ, "seeg"), verbose="error")
    path = str(tmp_path / "sub-01_ses-01_run-01_bipolar-01_raw.fif")
    raw.save(path, verbose="error")
    return path


def _propose(path, min_artefact=1.0):
    raw = mne.io.read_raw_fif(path, preload=False, verbose="error")
    table = night_epochs(raw, STAGE_TABLE)
    peaks, measures = measure_night_epochs(raw, table)
    proposal = propose_night_epochs(peaks, table['stage'], 0.25, 6.0, min_artefact)
    measures['share_out'] = proposal[1]
    return raw, table, peaks, measures, proposal


def test_the_epochs_are_those_of_the_table_of_step05_A(tmp_path):
    raw, table, peaks, measures, _ = _propose(_night(tmp_path))
    assert table['stage'].tolist() == STAGES
    np.testing.assert_allclose(table['onset'], FIRST + 30.0 * np.arange(len(STAGES)), atol=1 / SFREQ)
    assert (table['duration'] == 30.0).all()
    assert peaks.shape == (len(STAGES), 30, len(raw.ch_names))
    assert measures.columns.tolist() == ['amplitude', 'delta_db', 'high_db', 'share_out']
    # 20 uV of noise: a peak of some 60 uV; N3, ten times larger, 20 dB more in every band
    assert 1.5 < measures['amplitude'][0] < 2.2
    n3, wake = np.asarray(STAGES) == 'N3', np.asarray(STAGES) == 'wake'
    assert measures['delta_db'][n3].mean() - measures['delta_db'][wake].mean() == pytest.approx(20, abs=1)


def test_no_stage_says_to_run_step05_A(tmp_path):
    raw = mne.io.RawArray(np.zeros((2, 1000)), mne.create_info(["A01-A02", "A02-A03"], SFREQ, "seeg"),
                          verbose="error")
    with pytest.raises(ValueError, match="step05_A"):
        night_epochs(raw, STAGE_TABLE.iloc[:0])


def test_deep_sleep_is_not_an_artefact_and_an_artefact_of_wake_is_found(tmp_path):
    path = _night(tmp_path, artefacts=[(3, 10, 2), (20, 5, 0.5), (46, 4, 1)])
    _, table, _, _, (proposed, share_out, artefact_s, judged) = _propose(path)
    # the artefacts of wake and N2, not the large waves of N3; REM, 3 epochs, not judged: its
    # artefact is left to the eye, never judged against itself nor against another stage
    assert np.flatnonzero(proposed).tolist() == [3, 20]
    assert np.flatnonzero(~judged).tolist() == [45, 46, 47] and np.isnan(artefact_s[46])
    assert artefact_s[3] == pytest.approx(2.0, abs=1.0) and share_out[3] == 1.0
    # less severe: only the artefact lasting more than 1.5 s
    _, _, _, _, (proposed, _, _, _) = _propose(path, min_artefact=1.5)
    assert np.flatnonzero(proposed).tolist() == [3]


def test_the_measures_of_a_night_are_kept_and_read_back_on_the_same_signal(tmp_path, monkeypatch):
    """night_measures: the peaks the artefacts are judged on, written beside the signal, read back
    by a step06 run again - whatever its settings - and measured anew when the signal changed."""
    from functions import night_quality
    path = _night(tmp_path, artefacts=[(3, 10, 2)])
    paths = {'continuous': path[:-len('_raw.fif')]}
    raw = mne.io.read_raw_fif(path, preload=False, verbose="error")
    table = night_epochs(raw, STAGE_TABLE)
    peaks, measures = night_quality.night_measures(None, raw, table, paths)
    out = night_quality.night_measures_paths(paths)
    assert os.path.isfile(out['measures']) and os.path.isfile(out['sidecar'])
    calls = []
    monkeypatch.setattr(night_quality, 'measure_night_epochs',
                        lambda *a, **k: calls.append(1) or measure_night_epochs(*a, **k))
    again, measures_again = night_quality.night_measures(None, raw, table, paths)
    assert not calls                                      # read back, not measured
    np.testing.assert_array_equal(again, peaks)
    pd.testing.assert_frame_equal(measures_again, measures)
    # the same channels and length, another signal (step05_B run again with other filters)
    changed = raw.copy().load_data().apply_function(lambda x: 2 * x)
    changed.save(path, overwrite=True, verbose="error")
    raw = mne.io.read_raw_fif(path, preload=False, verbose="error")
    again, _ = night_quality.night_measures(None, raw, table, paths)
    assert calls == [1]
    np.testing.assert_allclose(again, 2 * peaks)


def test_one_reference_for_the_whole_night_would_propose_deep_sleep(tmp_path):
    """Why the reference is the stage: the same windows judged all together propose N3."""
    _, table, peaks, _, _ = _propose(_night(tmp_path))
    proposed, _, _, _ = propose_night_epochs(peaks, ['all'] * len(table), 0.25)
    assert proposed[np.asarray(STAGES) == 'N3'].all()


def test_the_ieds_are_judged_in_windows_of_1_s(tmp_path):
    """The rule of a task at its scale: a discharge is IEDs on enough channels within the same
    second, not anywhere in the 30 s - which nearly every epoch of a patient holds."""
    on = FIRST + 30.0 * np.arange(len(STAGES))
    ieds = {"A02-A03": np.sort([on[7] + 12.2, on[9] + 5.5, on[11] + 3.2, on[11] + 8.2]),
            "A04-A05": np.sort([on[7] + 12.6, on[9] + 20.5, on[11] + 3.4, on[11] + 8.4])}
    names = [f"{a}-{b}" for a, b in zip(CONTACTS[:-1], CONTACTS[1:])]
    table = pd.DataFrame({'epoch': np.arange(len(STAGES)), 'onset': on, 'duration': 30.0, 'stage': STAGES})
    # on the whole 30 s, epoch 9 would hold IEDs on 2 of 8 channels, as epoch 7
    whole, _, share = ied_windows(names, on, on + 30, ieds, 0.2)
    assert np.flatnonzero(whole).tolist() == [7, 9, 11] and share[9] == 0.25
    proposed, touched, ied_share, ied_s = night_ied(names, table, ieds, 0.2)
    assert np.flatnonzero(proposed).tolist() == [7, 11]     # epoch 9: 15 s apart, never together
    assert ied_s[[7, 9, 11]].tolist() == [1.0, 0.0, 2.0] and ied_share[9] == 0.125
    assert touched[9].sum() == 2                              # where they fall, for the figure
    # less severe: at least 2 s of discharges
    assert np.flatnonzero(night_ied(names, table, ieds, 0.2, min_ied=2)[0]).tolist() == [11]
    # no rule, or no IED detected: nothing, the measures n/a
    for share_rule, found in ((None, ieds), (0.2, None)):
        proposed, _, ied_share, ied_s = night_ied(names, table, found, share_rule)
        assert not proposed.any() and np.isnan(ied_s).all()


def test_the_decisions_of_a_night_are_named_after_its_signal_and_matched_by_onset(tmp_path, monkeypatch):
    path = _night(tmp_path, artefacts=[(3, 10, 2)])
    _, table, _, measures, (proposed, share_out, artefact_s, judged) = _propose(path)
    paths = night_decision_paths({'continuous': path[:-len('_raw.fif')], 'epochs': 'unused'})
    rejected = proposed.copy()
    rejected[20] = True                                     # an epoch of N2, by eye
    settings = {'ArtefactShare': 0.25}
    number = session_number(None, [paths], 'sleepseeg', settings)
    tsv = bad_epochs_path(paths, number)
    assert number == '01' and tsv.endswith('run-01_bipolar-01_bad_epochs-01.tsv')
    ied_share = np.full(len(table), np.nan)
    write_night_bad_epochs(None, tsv, table, proposed, rejected, share_out, artefact_s, ied_share, ied_share,
                           proposal_reasons(proposed, np.zeros_like(proposed)), judged, measures)
    write_decision_sidecar(tsv, 'sleepseeg', settings)
    log_bad_epochs(None, paths, number, rejected)
    assert decision_method(tsv) == 'sleepseeg'
    written = pd.read_csv(tsv, sep='\t')
    assert written.columns.tolist() == ['epoch', 'onset', 'duration', 'stage', 'judged', 'share_out',
                                        'artefact_s', 'ied_share', 'ied_s', 'amplitude', 'delta_db', 'high_db',
                                        'proposed', 'reason', 'bad']
    assert written['share_out'].isna().tolist() == (~judged).tolist()      # REM: n/a
    assert np.flatnonzero(written['bad']).tolist() == [3, 20]
    assert written.loc[3, 'reason'] == 'artefact'
    # the same settings with the same scoring method: the same number; with the stages of another
    # method, another decision, and the earlier one is not offered to keep - even with a screen
    assert session_number(None, [paths], 'sleepseeg', settings) == '01'
    assert session_number(None, [paths], 'yasa', settings) == '02'
    assert last_decision_path(paths) == tsv
    import functions.epochs_quality as epochs_quality
    monkeypatch.setattr(epochs_quality, 'can_show_windows', lambda: True)
    monkeypatch.setattr(epochs_quality, 'ask_yes_no', lambda *a, **k: pytest.fail('asked'))
    assert previous_bad_epochs(None, tsv, table, method='yasa') is None
    # no screen: proposed again rather than kept
    monkeypatch.setattr(epochs_quality, 'can_show_windows', lambda: False)
    assert previous_bad_epochs(None, tsv, table, method='sleepseeg') is None
    # the stages scored again on other epochs: the table does not match any more
    shifted = table.assign(onset=table['onset'] + 30)
    assert read_bad_epochs(None, tsv, shifted, quiet=True) is None
    plot_night_bad_epochs(None, table, proposed, rejected, artefact_s, 0.0, tsv.replace('.tsv', '.png'),
                          ied_share, 0.0, judged)
    plot_night_epochs_scatter(None, table, measures, proposed, rejected, tsv.replace('.tsv', '_epochs.png'),
                              0.25)
    assert os.path.isfile(tsv.replace('.tsv', '.png')) and os.path.isfile(tsv.replace('.tsv', '_epochs.png'))
    results = step06_results(table.assign(judged=judged), proposed, rejected, number)
    assert results['s06_rejected_by_stage'] == ['wake 1/15', 'N2 1/15', 'N3 0/15', 'REM 0/3']
    assert results['s06_n_not_judged'] == 3


def test_the_viewer_of_a_night_toggles_the_epochs_and_jumps_to_the_proposed_ones(tmp_path):
    _offscreen_qt()
    from functions.night_quality import _NightReview
    path = _night(tmp_path, artefacts=[(3, 10, 2), (20, 5, 0.5)])
    _, table, _, measures, (proposed, _, _, judged) = _propose(path)
    raw = mne.io.read_raw_fif(path, preload=False, verbose="error")
    raw.set_annotations(None)
    with mne.viz.use_browser_backend("qt"):
        browser = raw.plot(duration=30, n_channels=8, block=False, show=False)
        ied_at = table['onset'][0] + 10.0                 # an IED of step03 on A02-A03, 10 s in
        review = _NightReview(browser, table, proposed, "01", judged, measures, 0.25,
                              {'A02-A03': np.array([ied_at])})
        # its channel drawn in red 0.1 s on each side of it, nowhere else; 'i' hides it
        trace = next(t for t in browser.mne.traces if t.ch_name == 'A02-A03')
        x, y = review.ied_curves[trace].getData()
        red = x[np.isfinite(y)]
        assert len(red) and red.min() >= ied_at - 0.1 - 1e-9 and red.max() <= ied_at + 0.1 + 1e-9
        other = next(t for t in browser.mne.traces if t.ch_name == 'A01-A02')
        assert not np.isfinite(review.ied_curves[other].getData()[1]).any()
        review.toggle_ied()
        assert not np.isfinite(review.ied_curves[trace].getData()[1]).any()
        review.toggle_ied()
        # drawn at the scale of its trace, also after the scale changes ('-'): mne scales a trace by
        # its transform, its data staying in volts once the signal is loaded
        browser.scale_all(step=0.5)
        assert trace.transform().m22() != 1.0
        assert review.ied_curves[trace].transform().m22() == pytest.approx(trace.transform().m22())
        assert review.ied_curves[trace].pos() == trace.pos()
        assert (review.rejected == proposed).all()        # the proposed epochs start bad
        review.toggle(table['onset'][3] + 1)              # kept: a proposed epoch, good
        review.toggle(table['onset'][5] + 1)              # rejected: another one
        assert np.flatnonzero(review.rejected).tolist() == [5, 20]
        review.toggle(table['onset'][5] + 1)              # twice: back to good
        assert np.flatnonzero(review.rejected).tolist() == [20]
        review.next()                                     # from the first epoch: to epoch 3, proposed
        assert review.signals.viewRange()[0][0] == pytest.approx(table['onset'][3])
        review.next()
        assert review.signals.viewRange()[0][0] == pytest.approx(table['onset'][20])
        review.previous()
        assert review.signals.viewRange()[0][0] == pytest.approx(table['onset'][3])
        review.show_epoch(30)
        review.next()                                     # the epochs of a stage not judged too
        assert review.signals.viewRange()[0][0] == pytest.approx(table['onset'][45])
        assert {'r', 'n'} <= set(browser.mne.keyboard_shortcuts)
        # the figures of control: the mouse over a point names its epoch, a click toggles it
        assert review._tip(20).startswith('epoch 20 - N2 - ') and review._tip(20).endswith('bad')
        assert review._tip(46).endswith('not judged')

        # clicks on a point of the window of the figures of control: the left button toggles its
        # epoch and shows it, the right one only shows it; the mouse over it names it
        from matplotlib.backend_bases import MouseEvent
        fig = review.scatter_fig
        fig.canvas.draw()
        ax = fig.axes[1]
        x, y, *_ = review.scatter_panels[ax]

        def mouse(kind, epoch, button=None):
            px, py = ax.transData.transform((x[epoch], y[epoch]))
            event = MouseEvent(kind, fig.canvas, px, py, button=button)
            fig.canvas.callbacks.process(kind, event)

        mouse('motion_notify_event', 3)
        label = review.scatter_panels[ax][-1]
        assert label.get_visible() and label.get_text().startswith('epoch 3 - wake - ')
        mouse('button_press_event', 3, 1)                 # the artefacts: points apart from the rest
        assert np.flatnonzero(review.rejected).tolist() == [3, 20]
        assert review.signals.viewRange()[0][0] == pytest.approx(table['onset'][3])
        mouse('button_press_event', 20, 3)
        assert np.flatnonzero(review.rejected).tolist() == [3, 20]
        assert review.signals.viewRange()[0][0] == pytest.approx(table['onset'][20])
        _, _, shown, bad, _, _ = review.scatter_panels[ax]
        assert len(bad.get_offsets()) == 2                # the rings follow the decision
        # a bad epoch hollow, its ring in the colour of its stage; a kept one filled
        faces = review.scatter_good[ax].get_facecolors()
        assert [faces[list(shown).index(i), 3] for i in (3, 20, 5)] == [0.0, 0.0, pytest.approx(0.8)]
        assert np.allclose(bad.get_edgecolors()[:, :3], review.scatter_colors[[3, 20], :3])
        review.close()
        browser.close()


def test_the_viewer_of_a_night_opens_on_a_decision_kept(tmp_path):
    """cfg.visual_inspection: a decision kept - taken on a server, say - opens bad in the viewer, the
    proposed epochs it does not reject in orange, and the step logs it as kept, changed or not."""
    _offscreen_qt()
    from functions.night_quality import _NightReview
    from functions.epochs_quality import decision_settings
    path = _night(tmp_path, artefacts=[(3, 10, 2), (20, 5, 0.5)])
    _, table, _, measures, (proposed, _, _, judged) = _propose(path)
    kept = np.zeros(len(table), bool)
    kept[[3, 7]] = True                                   # 20 proposed, but not rejected then
    raw = mne.io.read_raw_fif(path, preload=False, verbose="error")
    raw.set_annotations(None)
    with mne.viz.use_browser_backend("qt"):
        browser = raw.plot(duration=30, n_channels=8, block=False, show=False)
        review = _NightReview(browser, table, proposed, "01", judged, None, 0.25, None, kept)
        assert np.flatnonzero(review.rejected).tolist() == [3, 7]
        assert review._tip(20).endswith('proposed, kept')
        review.toggle(table['onset'][20] + 1)
        assert np.flatnonzero(review.rejected).tolist() == [3, 7, 20]
        assert not kept[20]                               # the decision read is left as it is
        browser.close()
    assert decision_settings(None, kept='x/run_bad_epochs-01.tsv') == 'kept: run_bad_epochs-01.tsv'
    assert decision_settings(None, kept='run_bad_epochs-01.tsv', changed=True) == \
        'kept: run_bad_epochs-01.tsv, changed in the viewer'


def test_the_viewer_of_a_task_opens_with_the_proposed_epochs_rejected():
    """The same way of working for a task (epochs_quality.inspect_epochs): the proposed epochs are
    marked bad when the viewer opens, dropped when it is closed unless clicked."""
    _offscreen_qt()
    from functions.epochs_quality import _mark_bad_epochs
    events = np.column_stack([np.arange(6) * 200 + 100, np.zeros(6, int), np.ones(6, int)])
    epochs = mne.EpochsArray(np.random.default_rng(0).normal(0, 1e-5, (6, 3, 64)),
                             mne.create_info(["A01-A02", "A02-A03", "A03-A04"], SFREQ, "seeg"),
                             events=events, verbose="error")
    with mne.viz.use_browser_backend("qt"):
        browser = epochs.plot(block=False, show=False)
        _mark_bad_epochs(browser, [1, 4])
        assert browser.mne.bad_epochs == [1, 4]
        browser.close()
    assert epochs.selection.tolist() == [0, 2, 3, 5]
