"""
The visual inspection of step03, split from data_quality.py: the channels in mne's browser, to mark
the bad ones by hand (inspect_channels; the mne-qt browser where Qt runs: pip install seegma[gui]).
Imported from seegma.preprocess.data_quality as before.
"""
import logging

import numpy as np

import mne

from ..viz.browser import DISPLAY_HIGHPASS, estimate_display_scalings
from .data_quality import SCALP_REJECT_TYPES

logger = logging.getLogger('seegma.preprocess.data_quality')

__all__ = ["inspect_channels", "add_quality_panel"]


# ======================================================================
# By eye
# ======================================================================

# The bipolar EOG keeps the slow eye movements of drowsiness and sleep (a few tenths of a Hz), well
# below DISPLAY_HIGHPASS; this only takes the drift away
EOG_BIPOLAR_HIGHPASS = 0.1  # Hz


def inspect_channels(raw, LFfilt_eog=None, LFfilt_eog_bipolar=None, panel=None):
    """Show the channels of `raw` in mne's browser to mark the bad ones by hand: raw.info['bads'] holds
    them on return (the marks already there are pre-selected). Returns `raw`.

    When EOG channels are shown (cfg.reject_eog in the pipeline), they come with the EEG in a FIRST window of their
    own, the contacts in a second one. The EOG is read low-passed at `LFfilt_eog` (Hz), and the browser
    applies a single filter to every channel it shows: on the contacts it would hide the high-frequency
    noise they are inspected for. The scalp channels, a handful, are therefore loaded and filtered here
    (a whole night of them fits in memory, under 1 GB), while the contacts stay read from disk. They are
    drawn in the colour of the contacts, so that both windows read the same. Without EOG nothing needs
    filtering: the EEG is shown with the contacts, in a single window.

    With exactly two EOG, the scalp window also shows their difference, the bipolar EOG, low-passed at
    `LFfilt_eog_bipolar` (Hz): the two deflect in opposite directions at every conjugate eye movement, so
    the difference doubles the eyes and cancels what both pick up alike (the frontal EEG, the
    reference). It is where the eye movements read best. Its own band reaches down to
    EOG_BIPOLAR_HIGHPASS, below DISPLAY_HIGHPASS, to keep the slow eye movements: the scalp window is
    therefore filtered here, channel by channel, and the browser filters nothing more. It is a derived
    channel, for the display only: marking it bad marks nothing. It is shown greyed when one of the two
    EOG is marked bad - filtered, it can look clean (the line noise is gone) while one of them is not.

    `panel`, when given, is called with each window of the mne-qt browser and the names of the
    channels it shows, before the window waits to be closed: to add a panel under its signals
    (add_quality_panel). Not called with another browser (matplotlib), which shows the window alone.
    """
    types = raw.get_channel_types()
    scalp = ([ch for ch, t in zip(raw.ch_names, types) if t in SCALP_REJECT_TYPES]
             if 'eog' in types else [])
    others = [ch for ch in raw.ch_names if ch not in scalp]
    windows = []
    bipolar = None
    if scalp:
        raw_scalp = raw.copy().pick(scalp).load_data(verbose='ERROR')
        eog = [ch for ch, t in zip(raw_scalp.ch_names, raw_scalp.get_channel_types()) if t == 'eog']
        if len(eog) == 2:
            bipolar = f'{eog[0]}-{eog[1]}'
            raw_bipolar = mne.io.RawArray(
                raw_scalp.get_data(picks=eog[:1]) - raw_scalp.get_data(picks=eog[1:]),
                mne.create_info([bipolar], raw_scalp.info['sfreq'], 'misc'),
                first_samp=raw_scalp.first_samp, verbose='ERROR')
            raw_bipolar.set_meas_date(raw_scalp.info['meas_date'])
            raw_bipolar.filter(EOG_BIPOLAR_HIGHPASS, LFfilt_eog_bipolar, picks='all',
                               verbose='ERROR')
        raw_scalp.filter(DISPLAY_HIGHPASS, None, picks='all', verbose='ERROR')
        raw_scalp.filter(None, LFfilt_eog, picks='eog', verbose='ERROR')
        filters = f'EOG low-passed at {LFfilt_eog} Hz'
        if bipolar:
            raw_scalp.add_channels([raw_bipolar], force_update_info=True)
            filters += f'; {bipolar}: bipolar EOG, {EOG_BIPOLAR_HIGHPASS}-{LFfilt_eog_bipolar} Hz'
            # greyed as soon as one of the two EOG is: their difference is no better than either -
            # however clean it looks once filtered
            if set(eog) & set(raw_scalp.info['bads']):
                raw_scalp.info['bads'] = raw_scalp.info['bads'] + [bipolar]
        logger.info(f'{filters}, for the display only')
        seeg_colour = mne.defaults.DEFAULTS['color']['seeg']
        windows.append((raw_scalp, f'EEG / EOG ({filters})',
                        {t: seeg_colour for t in SCALP_REJECT_TYPES}, None))
    if others:
        windows.append((raw.copy().pick(others), 'Contacts' if scalp else 'Channels', None,
                        DISPLAY_HIGHPASS))

    bad_channels = []
    for raw_win, title, colours, highpass in windows:
        # Per-channel-type display scaling so that seeg, eeg and eog are each shown at a sensible
        # amplitude, on the signal as displayed. Bounded in memory.
        scalings = estimate_display_scalings(raw_win, l_freq=highpass)
        # the contacts are kept non-preloaded: the mne-qt-browser lazy-loads only the visible window,
        # so the plot is memory-safe even for very long recordings
        qt = panel is not None and mne.viz.get_browser_backend() == 'qt'
        browser = raw_win.plot(duration=30, scalings=scalings, n_channels=20, block=not qt,
                               highpass=highpass, title=title, color=colours)
        if qt:
            try:
                panel(browser, list(raw_win.ch_names))
            except Exception as e:     # a panel is a help: the window stays without it
                logger.warning(f'No panel under the window ({type(e).__name__}: {e})')
            _wait_closed(browser)
        if bipolar in raw_win.info['bads'] and not set(eog) & set(raw_win.info['bads']):
            logger.warning(f'{bipolar} marked as bad: it is the bipolar EOG, shown for the display only '
                           f'- ignored. Mark {eog[0]} or {eog[1]} instead.')
        bad_channels += [str(ch) for ch in raw_win.info['bads'] if ch != bipolar]
    raw.info['bads'] = bad_channels
    logger.info(f'The following channels have been marked as bad: {bad_channels}')
    return raw


def _wait_closed(browser):
    """Wait until `browser` (mne-qt-browser) is closed, keeping it interactive - as raw.plot(block=True)
    does, which would not let a panel be added first."""
    from qtpy.QtCore import QEventLoop
    loop = QEventLoop()
    browser.gotClosed.connect(loop.quit)
    if browser.isVisible():
        loop.exec_()


# The colours of the quality panel: a channel good, bad, and the runs
_GOOD, _BAD, _RUN = (175, 175, 175), (215, 40, 40), (40, 90, 200)
PANEL_MAX_LABELS = 16   # beyond, one channel name in every few on the left of the panel


def add_quality_panel(browser, rows, boundaries=(), counts=None, title='Quality'):
    """Add a panel under the signals of `browser`, a window of mne-qt-browser, on the same time axis:
    one line per channel, grey where it is good and red where it is bad, the runs marked by vertical
    lines; a click on it brings the browser there, the span the browser shows shaded in blue, and the
    mouse over it says which channel is bad there and why.

    `rows`: [(channel, [(start, end, reason), ...]), ...] from top to bottom, in s on the axis of the
    browser. `boundaries`: [(time, label)] (a run's start). `counts`: (times, values), a step curve the
    panel can show instead of the lines (the number of channels bad at each moment: a check box above
    it). Reads the inside of mne-qt-browser (browser.mne: plt, xmax, overview_bar), not its API: an
    AttributeError when they are not there. Returns the dock."""
    import pyqtgraph as pg
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QCheckBox, QDockWidget, QVBoxLayout, QWidget
    signals, xmax = browser.mne.plt, browser.mne.xmax
    widget = pg.PlotWidget(background='w')
    plot = widget.getPlotItem()
    plot.hideButtons()
    n = max(1, len(rows))
    for k, (_, spans) in enumerate(rows):
        y = -k
        plot.plot([0, xmax], [y, y], pen=pg.mkPen(_GOOD, width=1))
        if spans:
            x = np.ravel([[a, b, b] for a, b, _ in spans])
            ys = np.ravel([[y, y, np.nan] for _ in spans])
            plot.plot(x, ys, pen=pg.mkPen(_BAD, width=5), connect='finite')
    step = max(1, int(np.ceil(len(rows) / PANEL_MAX_LABELS)))
    plot.getAxis('left').setTicks([[(-k, ch) for k, (ch, _) in enumerate(rows) if k % step == 0]])
    plot.setYRange(-n + 0.5, 0.5, padding=0)
    curve = None
    if counts is not None and len(counts[0]):
        times, values = counts
        curve = pg.PlotWidget(background='w')
        curve.getPlotItem().hideButtons()
        curve.getPlotItem().plot(np.append(times, xmax), values, stepMode='center',
                                 pen=pg.mkPen(_BAD, width=2))
        curve.getPlotItem().setLabel('left', 'channels bad')
        curve.setVisible(False)
    plots = [plot] + ([curve.getPlotItem()] if curve is not None else [])
    shown = []
    for p in plots:
        p.setLabel('bottom', 'Time (s)')
        p.setXRange(0, xmax, padding=0)
        p.setLimits(xMin=0, xMax=xmax)
        p.setMouseEnabled(x=True, y=False)
        for t, label in boundaries:
            p.addItem(pg.InfiniteLine(pos=t, angle=90, pen=pg.mkPen(_RUN, width=1),
                                      label=label, labelOpts={'position': 0.95, 'color': _RUN}))
        region = pg.LinearRegionItem(values=signals.viewRange()[0], movable=False,
                                     brush=pg.mkBrush(0, 120, 255, 50))
        p.addItem(region)
        shown.append(region)
    signals.sigXRangeChanged.connect(lambda _, span: [r.setRegion(span) for r in shown])
    for t, label in boundaries:     # the runs on the signals too
        signals.addItem(pg.InfiniteLine(pos=t, angle=90, pen=pg.mkPen(_RUN, width=1), label=label,
                                        labelOpts={'position': 0.98, 'color': _RUN}), ignoreBounds=True)
    plot.setTitle('click to go there', size='9pt')

    def bad_at(t, k):
        if 0 <= k < len(rows):
            for a, b, reason in rows[k][1]:
                if a <= t < b:
                    return f'{rows[k][0]}: {reason}'
            return f'{rows[k][0]}: good'
        return ''

    def on_move(pos):
        if plot.sceneBoundingRect().contains(pos):
            point = plot.vb.mapSceneToView(pos)
            plot.setTitle(f't = {point.x():.0f} s   {bad_at(point.x(), int(round(-point.y())))}', size='9pt')

    def go_to(event):       # the browser centred on the time clicked, its width kept
        if event.button() != Qt.LeftButton:
            return
        for p in plots:
            if p.sceneBoundingRect().contains(event.scenePos()):
                t = p.vb.mapSceneToView(event.scenePos()).x()
                start, end = signals.viewRange()[0]
                width = end - start
                start = min(max(t - width / 2, 0), max(xmax - width, 0))
                signals.setXRange(start, start + width, padding=0)
                return

    widget.scene().sigMouseMoved.connect(on_move)
    widget.scene().sigMouseClicked.connect(go_to)
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    if curve is not None:
        box = QCheckBox('show the number of channels bad instead')
        box.toggled.connect(lambda on: (widget.setVisible(not on), curve.setVisible(on)))
        curve.scene().sigMouseClicked.connect(go_to)
        layout.addWidget(box)
        layout.addWidget(curve)
    layout.addWidget(widget)
    dock = QDockWidget(title, browser)
    dock.setWidget(container)
    dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
    browser.addDockWidget(Qt.BottomDockWidgetArea, dock)
    browser.resizeDocks([dock], [min(260, 70 + 12 * n)], Qt.Vertical)   # the signals keep most of it
    browser.mne.overview_bar.setVisible(False)   # the panel replaces it to move in time
    return dock
