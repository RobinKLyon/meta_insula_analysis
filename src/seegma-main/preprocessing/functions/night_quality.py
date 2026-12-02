"""Step06 without a task: rejection of the bad 30 s epochs of a night.

step05_B writes no epochs file for a night (some 12 GB per band): it writes the continuous bipolar
signal, in a numbered set of the night. step06 judges the epochs of the sleep scoring of step05_A on
it - those of the scoring method of cfg, in the table of step05_A -, and writes which are bad in a
table, with their stage; the signals stay continuous and untouched, an analysis epochs them by that
table and leaves out the bad ones. What step06 does for a night, in the order it does it:

    night_epochs            the epochs of the run and their stages, from the table of step05_A
    measure_night_epochs    the peak absolute amplitude of every channel in every window of WINDOW s
                            of each epoch, and the measures of the figures of control (amplitude,
                            delta and high-frequency power), read epoch by epoch - a night does not
                            fit in memory
    propose_night_epochs    a window is out of bounds on a channel when its peak exceeds the median
                            of that channel over the windows OF THE SAME STAGE, over every run of
                            the night (step06.night_session_bounds), plus
                            cfg.bad_epochs_robust_sd robust SD - deep sleep has larger waves than
                            wakefulness, one reference for all would propose N3 or miss the artefacts
                            of wake -, and bad when at least cfg.bad_epochs_artefact_share of the channels are;
                            an epoch is proposed when its bad windows last at least
                            cfg.bad_epochs_min_artefact s (1: a single one). A stage with fewer than
                            MIN_STAGE_EPOCHS epochs in the night is NOT judged: too few epochs to be
                            their own reference, and another stage's would judge them by another rule
    night_ied               a window of 1 s holds a discharge when at least cfg.bad_epochs_ied_share
                            of the channels hold an IED in it - detected by step06 on the bipolar
                            channels (ied_detection.bipolar_ieds) -, the rule of the epochs of a
                            task, at their scale: on 30 s, nearly every epoch holds IEDs on a tenth of
                            its channels -, and an epoch is proposed when those windows last at least
                            cfg.bad_epochs_min_ied s (1: one). Those not judged too: the rule does not
                            compare the epochs
    inspect_night           the viewer of the continuous signal, the hypnogram under it, the epochs
                            as points beside it, the IEDs in red on the signals ('i'): the
                            proposed epochs already bad, those not judged in grey, 'r' or a right click toggles the epoch under the mouse, a click on
                            a point toggles its epoch, 'n' / Shift+'n' goes to the next / previous
                            epoch proposed, bad or not judged

The decisions are numbered as for a task (epochs_quality) - a decision with the stages of another
scoring method is another one -, and named after the set SS of the continuous signal:
<run>_bipolar-SS_bad_epochs-NN.tsv, its .json (the scoring method, the bounds it was proposed with),
<run>_bipolar-SS_bad_epochs.txt (night_decision_paths). plot_night_summary draws the figure of the
whole night, the last decision of each run end to end.
"""
from ._common import *  # shared imports (os, np, pd, mne, setup_logger, re, ...)
from .epochs_quality import EYE_COLOR, PROPOSED_COLOR, IED_COLOR
from seegma.preprocess.night_epochs import DELTA_BAND, HIGH_BAND, WINDOW, _peaks_of_epoch, measure_night_epochs
from .night_baseline import _LEVELS, _OTHER, _wait_closed, hypnogram_panel
from seegma.version import stamp

__all__ = ['HOVER_PIXELS', 'BAD_COLOR', 'NOT_JUDGED_COLOR', 'STAGE_COLORS', 'OTHER_STAGE_COLOR',
           'EPOCH_LINES_SPAN', 'HYPNOGRAM_HEIGHT', 'IED_HALF_WIDTH', 'SCATTER_PANELS', 'night_decision_paths',
           'night_measures_paths', 'night_measures', 'stage_color', 'inspect_night', 'write_night_bad_epochs',
           'plot_night_bad_epochs', 'plot_night_summary', 'plot_night_summary_scatter', 'plot_night_epochs_scatter']


# How near (pixels) the mouse must be to a point of the figures of control to name it or click it
HOVER_PIXELS = 6

# Colour of a rejected epoch on the hypnogram and the signals; a proposed epoch kept is in
# PROPOSED_COLOR, an epoch of a stage not judged (and not marked bad) in NOT_JUDGED_COLOR
BAD_COLOR = '#D62728'
NOT_JUDGED_COLOR = '#7F7F7F'

# Colour of each stage on the figures of control; any other label (disagreement...) in grey
STAGE_COLORS = {'wake': '#DDAA33', 'N1': '#88CCEE', 'N2': '#4477AA', 'N3': '#332288', 'REM': '#009988'}
OTHER_STAGE_COLOR = '#AAAAAA'

# Above this span (s) shown, the hypnogram does not draw the limits of the epochs: unreadable
EPOCH_LINES_SPAN = 1800

# Height (pixels) of the hypnogram under the signals of the viewer; its edge can be dragged
HYPNOGRAM_HEIGHT = 130

# On the signals of the viewer, the trace of a channel is drawn in IED_COLOR this many seconds on each
# side of each IED on it ('i' shows or hides them)
IED_HALF_WIDTH = 0.1

# The panels of the figures of control: (x, y) columns of the measures, their labels
SCATTER_PANELS = (('amplitude', 'share_out', 'log10 peak amplitude (uV, median of the channels)',
                   'share of the channels out of bounds (worst 1 s)'),
                  ('delta_db', 'high_db', 'delta power (dB, median of the channels)',
                   'high-frequency power (dB, median of the channels)'))


def night_decision_paths(paths):
    """The paths of a run with its decisions named after its continuous signal of step05_B,
    paths['continuous'] - the stem of its set, night_baseline.night_set_stem
    (<run>_bipolar-SS_bad_epochs-NN.tsv...): the functions of the decisions (epochs_quality) name them
    after paths['epochs'], the epochs of a task."""
    return {**paths, 'epochs': paths['continuous']}


def night_measures_paths(paths):
    """Where the measures of the epochs of a night are kept, beside its signal of step05_B:
    <run>_bipolar-SS_epoch_measures.npz (the peaks and the measures, measure_night_epochs) and its .json
    (the signal they were measured on)."""
    stem = f"{paths['continuous']}_epoch_measures"
    return {'measures': f'{stem}.npz', 'sidecar': f'{stem}.json'}


def night_measures(log_path, raw, table, paths, window=WINDOW):
    """measure_night_epochs, kept: the measures depend on the signal only, no setting of step06 - the
    IED detections are kept the same way (ied_detection.bipolar_ieds). Written to
    night_measures_paths(paths) with a .json naming the signal - its channels, length, sampling
    frequency, the epochs and the windows -, and read back when the signal is the same: same
    description, same onsets, and the peaks of its first and last epochs read again equal to the kept
    ones (step05_B run again on the same channels, with other filters, measures them anew)."""
    logger = setup_logger('functions - night_measures', log_path)
    out = night_measures_paths(paths)
    sfreq = raw.info['sfreq']
    duration = float(table['duration'].iloc[0]) if len(table) else 0.0
    wanted = {'Signal': os.path.basename(raw.filenames[0]) if raw.filenames and raw.filenames[0] else None,
              'Channels': list(raw.ch_names), 'NTimes': int(raw.n_times),
              'SamplingFrequency': float(sfreq), 'EpochDuration': duration, 'NEpochs': int(len(table)),
              'Window': float(window)}
    onsets = table['sample'].to_numpy(int)
    if os.path.isfile(out['sidecar']) and os.path.isfile(out['measures']):
        with open(out['sidecar'], encoding='utf-8') as f:
            sidecar = json.load(f)
        same = all(sidecar.get(key) == value for key, value in wanted.items() if key != 'Signal')
        if same:
            with np.load(out['measures']) as kept:
                peaks, kept_onsets = kept['peaks'], kept['samples']
                measures = pd.DataFrame({k: kept[k] for k in ('amplitude', 'delta_db', 'high_db')})
            same = np.array_equal(kept_onsets, onsets)
            if same and len(table):
                n_samples = int(round(duration * sfreq))
                edges = np.linspace(0, n_samples, peaks.shape[1] + 1).astype(int)[:-1]
                same = all(np.allclose(_peaks_of_epoch(raw, onsets[i], n_samples, edges)[0], peaks[i],
                                       rtol=1e-6, atol=0) for i in {0, len(table) - 1})
        if same:
            logger.info(f"Measures of the epochs read from {out['measures']} (measured on "
                        f"{sidecar.get('Date')}): {peaks.shape[0]} epochs, {peaks.shape[1]} windows, "
                        f"{peaks.shape[2]} channels")
            return peaks, measures
        logger.info(f"Measures of {out['measures']} taken on another signal (step05_B run again): "
                    f"measured again")

    peaks, measures = measure_night_epochs(raw, table, window)
    os.makedirs(os.path.dirname(out['measures']) or '.', exist_ok=True)
    np.savez_compressed(out['measures'], peaks=peaks, samples=onsets,
                        **{k: measures[k].to_numpy(float) for k in measures.columns})
    with open(out['sidecar'], 'w', encoding='utf-8') as f:
        json.dump({'Description': f'peak absolute amplitude (V) of every channel in every window of '
                                  f'{window:g} s of each 30 s epoch (peaks: epochs x windows x channels), '
                                  f'the first sample of each epoch (samples), and per epoch the log10 '
                                  f'peak amplitude in uV, delta {DELTA_BAND} and high {HIGH_BAND} Hz '
                                  f'power in dB, medians of the channels',
                   **wanted, 'Date': datetime.now().isoformat(timespec='seconds')}, f, indent=2)
    logger.info(f"Measures of the epochs written to {out['measures']}")
    return peaks, measures


def _set_bars(item, starts, ends):
    """Show the spans [starts, ends) in `item` (a pyqtgraph BarGraphItem), hidden when there is none."""
    if len(starts):
        item.setOpts(x0=np.asarray(starts, float), x1=np.asarray(ends, float))
    item.setVisible(bool(len(starts)))


def stage_color(stage):
    """The colour of a stage on the figures of control (STAGE_COLORS)."""
    return STAGE_COLORS.get(str(stage), OTHER_STAGE_COLOR)


class _NightReview:
    """What the viewer of a night adds to the browser of mne-qt-browser: the hypnogram under the
    signals (night_baseline.hypnogram_panel), the limits of the epochs, the bad ones in red, the
    proposed ones kept in orange and those not judged in grey on both, the epochs as points on the
    figures of control in a window of their own (with `measures`), and the keys and clicks that
    change them.
    `rejected` is the decision, updated as the user goes: the proposal to begin with, or `rejected`
    when given (an earlier decision, kept and reviewed).

    Reads the inside of mne-qt-browser (browser.mne: plt, viewbox, view, ch_order,
    keyboard_shortcuts), not its API: an AttributeError when they are not there - another version."""

    def __init__(self, browser, table, proposed, run, judged=None, measures=None, threshold=None,
                 ied=None, rejected=None):
        import pyqtgraph as pg
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QLabel
        self.browser, self.state = browser, browser.mne
        self.onsets = table['onset'].to_numpy(float)
        self.ends = self.onsets + table['duration'].to_numpy(float)
        self.stages = table['stage'].astype(str).to_numpy()
        self.proposed = np.asarray(proposed, bool)
        self.judged = np.ones(len(self.proposed), bool) if judged is None else np.asarray(judged, bool)
        self.rejected = (self.proposed if rejected is None else np.asarray(rejected, bool)).copy()
        self.t = None                   # the time under the mouse
        self.listeners = []             # called after each change of `rejected`
        stages = pd.DataFrame({'run': str(run).zfill(2), 'onset': self.onsets,
                               'duration': self.ends - self.onsets, 'stage': self.stages})
        dock = hypnogram_panel(browser, stages, run)
        dock.widget().setMinimumHeight(HYPNOGRAM_HEIGHT)    # the signals keep the room
        browser.resizeDocks([dock], [HYPNOGRAM_HEIGHT], Qt.Vertical)
        self.hypnogram = dock.widget().getPlotItem()
        self.hypnogram.setMenuEnabled(False)       # its right click toggles an epoch
        self.signals = self.state.plt

        # the limits of the epochs: on the signals, and on the hypnogram when zoomed in
        limits = np.unique(np.r_[self.onsets, self.ends])
        y_signals = (-1.0, len(self.state.ch_order) + 2.0)
        y_hypnogram = (-3.5, 2.5)
        pen = pg.mkPen((140, 140, 140), width=1, style=Qt.DotLine)

        def epoch_lines(plot, y0, y1):
            lines = pg.PlotDataItem(np.repeat(limits, 2), np.tile([y0, y1], len(limits)),
                                    connect='pairs', pen=pen)
            plot.addItem(lines, ignoreBounds=True)
            return lines

        epoch_lines(self.signals, *y_signals)
        hypnogram_lines = epoch_lines(self.hypnogram, *y_hypnogram)
        self.hypnogram.sigXRangeChanged.connect(
            lambda _, span: hypnogram_lines.setVisible(bool(span[1] - span[0] <= EPOCH_LINES_SPAN)))
        hypnogram_lines.setVisible(bool(np.diff(self.hypnogram.viewRange()[0])[0] <= EPOCH_LINES_SPAN))

        # the bad epochs in red, the proposed ones kept in orange, those not judged in grey, under
        # the traces
        self.bars = []
        for plot, (y0, y1), alpha in ((self.signals, y_signals, 45), (self.hypnogram, y_hypnogram, 110)):
            for color in (BAD_COLOR, PROPOSED_COLOR, NOT_JUDGED_COLOR):
                c = pg.mkColor(color)
                bar = pg.BarGraphItem(x0=[0.0], x1=[0.0], y0=y0, y1=y1, pen=pg.mkPen(None),
                                      brush=pg.mkBrush(c.red(), c.green(), c.blue(), alpha))
                bar.setZValue(-100)
                plot.addItem(bar, ignoreBounds=True)
                self.bars.append(bar)
        self.count = QLabel()
        browser.statusBar().addPermanentWidget(self.count)
        if measures is not None:
            self._scatter_window(measures, threshold)
        self.ied = ied or {}            # {bipolar channel: times of its IEDs}, drawn in red
        self.ied_shown = bool(self.ied)
        self.ied_curves = {}            # {trace of mne: its curve in red}
        self.redraw()

        # the time under the mouse, on the signals or the hypnogram; a right click on either toggles
        viewbox = self.state.viewbox

        def on_signals(pos):
            if self.signals.sceneBoundingRect().contains(pos):
                self.t = viewbox.mapSceneToView(pos).x()

        def on_hypnogram(pos):
            if self.hypnogram.sceneBoundingRect().contains(pos):
                self.t = self.hypnogram.vb.mapSceneToView(pos).x()

        def on_click(event, plot, box):
            if (event.button() == Qt.RightButton and not self.state.annotation_mode
                    and plot.sceneBoundingRect().contains(event.scenePos())):
                self.toggle(box.mapSceneToView(event.scenePos()).x())

        self.state.view.sigSceneMouseMoved.connect(on_signals)
        self.state.view.scene().sigMouseClicked.connect(lambda e: on_click(e, self.signals, viewbox))
        scene = dock.widget().scene()
        scene.sigMouseMoved.connect(on_hypnogram)
        scene.sigMouseClicked.connect(lambda e: on_click(e, self.hypnogram, self.hypnogram.vb))

        # keys, listed in the help of the browser ('?'): 'b' is its butterfly view
        self.state.keyboard_shortcuts['r'] = {
            'qt_key': Qt.Key_R, 'slot': [self.toggle_here],
            'description': ['Bad / good: the 30 s epoch under the mouse (or right click)']}
        self.state.keyboard_shortcuts['n'] = {
            'qt_key': Qt.Key_N, 'modifier': [None, 'Shift'], 'slot': [self.next, self.previous],
            'description': ['Next epoch proposed, bad or not judged',
                            'Previous epoch proposed, bad or not judged']}
        if self.ied:
            self.state.keyboard_shortcuts['i'] = {
                'qt_key': Qt.Key_I, 'slot': [self.toggle_ied],
                'description': ['Show / hide the IEDs (in red on the signals)']}
            self.state.viewbox.sigRangeChanged.connect(lambda *_: self._refresh_ied())
            self._refresh_ied()
        if len(self.onsets):        # the first epoch, the window as wide as one
            self.show_epoch(0)

    def _scatter_window(self, measures, threshold):
        """The figures of control (SCATTER_PANELS) in a window of their own, open beside the viewer
        as the figures of step03 are: one circle per epoch in the colour of its stage, filled when the
        epoch is kept, hollow when it is bad (_epoch_legend), an orange ring around the proposed ones
        kept. The mouse over a point names its epoch; a
        left click toggles it bad <-> good and brings the signals to it, a right click brings the
        signals to it only. The zoom and pan of the toolbar still work, and no click marks anything
        while one is on. Closed with the viewer."""
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
        from matplotlib.colors import to_rgba_array
        self.scatter_fig, self.scatter_panels, self.scatter_good = fig, {}, {}
        self.scatter_colors = to_rgba_array([stage_color(s) for s in self.stages])
        for ax, (x_col, y_col, x_label, y_label) in zip(axes, SCATTER_PANELS):
            x, y = measures[x_col].to_numpy(float), measures[y_col].to_numpy(float)
            shown = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
            # every epoch filled; the bad ones emptied by _redraw_scatter, their ring drawn by `bad`
            self.scatter_good[ax] = ax.scatter(x[shown], y[shown], s=14, c=self.scatter_colors[shown], lw=0)
            if y_col == 'share_out' and threshold is not None:
                ax.axhline(threshold, color=BAD_COLOR, ls='--', lw=1)
            bad = ax.scatter(np.empty(0), np.empty(0), marker='o', s=30, facecolors='none',
                             edgecolors='k', lw=1.2, zorder=4)
            kept = ax.scatter(np.empty(0), np.empty(0), marker='o', s=80, facecolors='none',
                              edgecolors=PROPOSED_COLOR, lw=1.5, zorder=4)
            label = ax.annotate('', xy=(0, 0), xytext=(8, 8), textcoords='offset points', fontsize='small',
                                visible=False, zorder=6, bbox={'boxstyle': 'round', 'fc': 'white', 'alpha': 0.9})
            ax.set(xlabel=x_label, ylabel=y_label)
            self.scatter_panels[ax] = (x, y, shown, bad, kept, label)
        axes[0].set_title('The criterion of the proposal', fontsize=10)
        axes[1].set_title('Spectral groups of the stages', fontsize=10)
        handles = _epoch_legend({s: s for s in pd.unique(self.stages)}, 'bad', 'proposed, kept', threshold)
        fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize='small', frameon=False)
        fig.suptitle('Hover a point to name its epoch - click: bad <-> good - right click: show it',
                     y=0.91, fontsize=9, color='0.3')
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        try:
            fig.canvas.manager.set_window_title('Epochs of the night')
        except AttributeError:
            pass
        fig.canvas.mpl_connect('motion_notify_event', self._on_scatter_move)
        fig.canvas.mpl_connect('button_press_event', self._on_scatter_click)
        self.listeners.append(self._redraw_scatter)
        if can_show_windows():          # not under Agg (tests), where there is nothing to show
            plt.show(block=False)
            self.browser.raise_()       # opened last, these figures would hide the signals
            self.browser.activateWindow()

    def _under(self, event):
        """The epoch of the point under the mouse in a panel of the figures of control, None when
        there is none within HOVER_PIXELS."""
        if event.inaxes not in self.scatter_panels:
            return None
        x, y, shown, *_ = self.scatter_panels[event.inaxes]
        if not len(shown):
            return None
        pixels = event.inaxes.transData.transform(np.column_stack([x[shown], y[shown]]))
        distance = np.hypot(pixels[:, 0] - event.x, pixels[:, 1] - event.y)
        k = int(np.argmin(distance))
        return int(shown[k]) if distance[k] <= HOVER_PIXELS else None

    def _tip(self, i):
        state = ('bad' if self.rejected[i] else 'proposed, kept' if self.proposed[i]
                 else 'not judged' if not self.judged[i] else 'good')
        return f'epoch {i} - {self.stages[i]} - {self.onsets[i] / 60:.1f} min ({self.onsets[i]:.0f} s) - {state}'

    def _on_scatter_move(self, event):
        i = self._under(event)
        for ax, (x, y, *_, label) in self.scatter_panels.items():
            label.set_visible(ax is event.inaxes and i is not None)
            if ax is event.inaxes and i is not None:
                label.set_text(self._tip(i))
                label.xy = (x[i], y[i])
        self.scatter_fig.canvas.draw_idle()

    def _on_scatter_click(self, event):
        # the zoom and pan of the toolbar hold the canvas' widget lock: no mark while one is on
        if event.button not in (1, 3) or self.scatter_fig.canvas.widgetlock.locked():
            return
        i = self._under(event)
        if i is None:
            return
        if event.button == 1:
            self.toggle(self.onsets[i] + 1e-3)
        self.show_epoch(i)
        self._on_scatter_move(event)

    def _redraw_scatter(self):
        kept = self.proposed & ~self.rejected
        for ax, (x, y, shown, bad, kept_marks, _) in self.scatter_panels.items():
            on = np.zeros(len(x), bool)
            on[shown] = True
            faces = self.scatter_colors[shown].copy()
            faces[:, 3] = np.where(self.rejected[shown], 0.0, 0.8)     # a bad epoch: hollow
            self.scatter_good[ax].set_facecolors(faces)
            for marks, mask in ((bad, self.rejected & on), (kept_marks, kept & on)):
                marks.set_offsets(np.column_stack([x[mask], y[mask]]) if mask.any() else np.empty((0, 2)))
            if (self.rejected & on).any():                              # the ring in the colour of its stage
                bad.set_edgecolors(self.scatter_colors[self.rejected & on])
        self.scatter_fig.canvas.draw_idle()

    def close(self):
        """Close the window of the figures of control, if any."""
        import matplotlib.pyplot as plt
        if getattr(self, 'scatter_fig', None) is not None:
            plt.close(self.scatter_fig)
            self.scatter_fig = None

    def show_epoch(self, i):
        """The signals on epoch `i`, the width of the window kept."""
        start, end = self.signals.viewRange()[0]
        width = end - start if end > start else self.ends[i] - self.onsets[i]
        self.signals.setXRange(self.onsets[i], self.onsets[i] + width, padding=0)

    def _ied_curve(self, trace):
        """Draw in red the parts of `trace` (a trace of mne-qt-browser) within IED_HALF_WIDTH of
        an IED of its channel - the same data, NaN elsewhere -, after mne has drawn it."""
        import pyqtgraph as pg
        curve = self.ied_curves.get(trace)
        if curve is None:
            curve = pg.PlotCurveItem(pen=pg.mkPen(IED_COLOR, width=2), connect='finite')
            curve.setZValue(2)                      # over the traces (1)
            self.signals.addItem(curve, ignoreBounds=True)
            self.ied_curves[trace] = curve
            # redrawn with its trace: scroll, channels, and scale (update_scale changes only the
            # transform of the trace when nothing is clipped)
            for name in ('update_data', 'update_scale'):
                original = getattr(trace, name)

                def redrawn(*args, _original=original, **kwargs):
                    _original(*args, **kwargs)
                    self._ied_curve(trace)

                setattr(trace, name, redrawn)
        times = self.ied.get(trace.ch_name)
        x, y = trace.getData()
        if not self.ied_shown or times is None or x is None or not len(x):
            curve.setData([], [])
            return
        k = np.searchsorted(times, x)              # the IEDs either side of each sample
        before, after = times[np.clip(k - 1, 0, len(times) - 1)], times[np.clip(k, 0, len(times) - 1)]
        nearest = np.minimum(np.abs(x - before), np.abs(x - after))
        y = np.where(nearest <= IED_HALF_WIDTH, y, np.nan)
        curve.setData(x, y, connect='finite')
        # where and at which scale mne draws the trace: its data are in volts once the browser has
        # loaded the whole signal, its height then set by the transform of the trace
        curve.setTransform(trace.transform())
        curve.setPos(trace.pos())

    def _refresh_ied(self):
        """The red parts of every trace shown; the curves of the traces mne removed, removed."""
        for trace in [t for t in self.ied_curves if t not in self.state.traces]:
            self.signals.removeItem(self.ied_curves.pop(trace))
        for trace in self.state.traces:
            self._ied_curve(trace)

    def toggle_ied(self):
        self.ied_shown = not self.ied_shown
        self._refresh_ied()
        self.browser.statusBar().showMessage(f"IEDs {'shown' if self.ied_shown else 'hidden'}", 3000)

    def epoch_at(self, t):
        """The index of the epoch holding time `t`, None between them."""
        if t is None:
            return None
        i = int(np.searchsorted(self.onsets, t, side='right')) - 1
        return i if i >= 0 and t < self.ends[i] else None

    def toggle(self, t):
        i = self.epoch_at(t)
        if i is None:
            return
        self.rejected[i] = not self.rejected[i]
        self.redraw()
        self.browser.statusBar().showMessage(
            f"epoch {i} ({self.stages[i]}, {self.onsets[i]:.1f} s): "
            f"{'bad' if self.rejected[i] else 'good'}", 4000)

    def toggle_here(self):
        start, end = self.signals.viewRange()[0]
        self.toggle(self.t if self.t is not None else (start + end) / 2)

    def _go(self, forward):
        start = self.signals.viewRange()[0][0]
        marked = np.flatnonzero(self.rejected | self.proposed | ~self.judged)
        found = marked[self.onsets[marked] > start + 1e-6] if forward else \
            marked[self.onsets[marked] < start - 1e-6]
        if len(found):
            self.show_epoch(found[0] if forward else found[-1])

    def next(self):
        self._go(True)

    def previous(self):
        self._go(False)

    def redraw(self):
        kept = self.proposed & ~self.rejected
        unjudged = ~self.judged & ~self.rejected
        for k, bar in enumerate(self.bars):
            mask = (self.rejected, kept, unjudged)[k % 3]
            _set_bars(bar, self.onsets[mask], self.ends[mask])
        self.count.setText(f'{int(self.rejected.sum())} of {len(self.rejected)} epochs bad '
                           f'({int(kept.sum())} proposed kept'
                           + (f', {int(unjudged.sum())} not judged, in grey' if unjudged.any() else '')
                           + ')   r / right click: bad <-> good   n / Shift+n: next / previous'
                           + ('   i: IEDs in red' if self.ied else ''))
        for listener in self.listeners:
            listener()


def inspect_night(log_path, raw_path, table, proposed, run, judged=None, measures=None, threshold=None,
                  ied=None, rejected=None):
    """The viewer of the continuous bipolar signal `raw_path` of a run, the hypnogram under it and,
    with `measures` (measure_night_epochs, with the share_out of the proposal), the figures of
    control beside it (_NightReview): the proposed epochs already bad, in red, those of a stage not
    `judged` in grey; 'r' or a right click toggles the epoch under the mouse between bad and good -
    a proposed epoch kept is in orange -, a click on a point toggles its epoch, 'n' / Shift+'n'
    goes to the next / previous epoch proposed, bad or not judged. `threshold`: cfg.bad_epochs_artefact_share,
    drawn on the figure of control. `ied` ({bipolar channel: times}, epochs_quality.ied_times): the
    IEDs, the trace of their channel in red around each, 'i' to show / hide them. `rejected`: the
    epochs bad when it opens instead of the proposal - an earlier decision kept, to review it
    (cfg.visual_inspection); the proposed ones it does not reject in orange. Returns a boolean array,
    True for each epoch of `table` (night_epochs) rejected when the window is closed.

    The proposal is returned as it is when the browser is not that of mne-qt-browser, or the panel
    cannot be built. A left click on a trace would mark the whole channel bad: it is ignored here, a
    bad contact is marked in step03."""
    logger = setup_logger('functions - inspect_night', log_path)
    proposed = np.asarray(proposed, bool)
    start = proposed if rejected is None else np.asarray(rejected, bool)
    what = 'the proposed epochs are' if rejected is None else 'the epochs of the decision kept are'
    if mne.viz.get_browser_backend() != 'qt':
        logger.warning(f'The viewer of a night needs the browser of mne-qt-browser, not '
                       f'{mne.viz.get_browser_backend()!r}: {what} rejected as they are')
        return start.copy()
    raw = mne.io.read_raw_fif(raw_path, preload=False, verbose='error')
    raw.set_annotations(None)       # the stages are on the hypnogram
    duration = float(table['duration'].iloc[0]) if len(table) else 30.0
    browser = raw.plot(duration=duration, n_channels=20, block=False,
                       title=f'Bad epochs of the night - run {run}')
    try:
        review = _NightReview(browser, table, proposed, run, judged, measures, threshold, ied, start)
    except Exception as error:      # the inside of mne-qt-browser changed
        logger.warning(f'The viewer of the night could not be built ({error!r}): {what} rejected as '
                       f'they are')
        browser.close()
        plt.close('all')
        return start.copy()
    logger.info('Viewer open on the bipolar signal, the hypnogram under it, and the epochs as points '
                'in a window of their own.\n'
                f'{what[0].upper() + what[1:]} already bad (red), those not judged in grey. In the windows:\n'
                '  r or right click: the epoch under the mouse bad <-> good (orange: proposed, kept)\n'
                '  n / Shift+n: next / previous epoch proposed, bad or not judged\n'
                '  click a point: its epoch bad <-> good\n'
                '  right-click a point: the signals there\n'
                '  close the viewer when done')
    _wait_closed(browser)
    review.close()
    rejected = review.rejected.copy()
    if browser.mne.info['bads']:
        logger.warning(f'Channels clicked in the viewer ignored ({browser.mne.info["bads"]}): a bipolar '
                       f'channel is not rejected at this step - mark the faulty contact in step03')
    logger.info(f'{int(rejected.sum())} epochs rejected in the viewer: {np.flatnonzero(rejected).tolist()}'
                f'; proposed but kept: {np.flatnonzero(proposed & ~rejected).tolist()}')
    return rejected


def write_night_bad_epochs(log_path, path, table, proposed, rejected, share_out, artefact_s,
                           ied_share, ied_s, reason, judged, measures):
    """One row per 30 s epoch of the run: its index, onset (s from the first sample of the run),
    duration, stage, whether its stage was judged, the share of the channels out of bounds in its
    worst window and the time of its bad windows (propose_night_epochs; NaN when not judged), the
    share of the channels holding an IED in its worst window and the time of its windows holding a
    discharge (night_ied), the measures of the figures of control
    (measure_night_epochs), whether it was proposed and why (proposal_reasons; 'visual' for an epoch
    rejected by eye without being proposed), whether it is rejected."""
    logger = setup_logger('functions - write_night_bad_epochs', log_path)
    proposed, rejected = np.asarray(proposed, bool), np.asarray(rejected, bool)
    out = pd.DataFrame({
        'epoch': table['epoch'].to_numpy(), 'onset': np.round(table['onset'].to_numpy(float), 4),
        'duration': table['duration'].to_numpy(float), 'stage': table['stage'].to_numpy(),
        'judged': np.asarray(judged, bool),
        'share_out': np.round(share_out, 3), 'artefact_s': np.round(artefact_s, 3),
        'ied_share': np.round(ied_share, 3), 'ied_s': np.round(ied_s, 3),
        'amplitude': np.round(measures['amplitude'].to_numpy(float), 3),
        'delta_db': np.round(measures['delta_db'].to_numpy(float), 2),
        'high_db': np.round(measures['high_db'].to_numpy(float), 2),
        'proposed': proposed, 'reason': np.where(rejected & ~proposed, 'visual', reason),
        'bad': rejected})
    out.to_csv(path, sep='\t', index=False, na_rep='n/a')
    logger.info(f'Bad epochs written in {path}')


def _threshold_line(ax, value, spans, name):
    """The threshold `value` of cfg.`name` across the figure (spans None), or one per run: `spans`
    [(x0, x1, value)], a value that changes between runs drawn on each run's own span."""
    if spans is None:
        if value is not None:
            ax.axhline(value, color='red', ls='--', lw=1, label=f'{name} = {value:g} s (proposed from it)')
        return
    values = {v for _, _, v in spans if v is not None}
    for k, (x0, x1, v) in enumerate(spans):
        if v is not None:
            ax.hlines(v, x0, x1, color='red', ls='--', lw=1,
                      label=(f'{name} = {v:g} s (proposed from it)' if len(values) == 1
                             else f'{name} (per run)') if k == 0 else None)


def _bad_epochs_panels(onsets, width, stages, proposed, rejected, artefact_s, ied_s, judged, min_artefact,
                       min_ied, artefact_spans=None, ied_spans=None):
    """The figure of plot_night_bad_epochs, its x the start of each epoch in min (`onsets`, `width`):
    (fig, axes). `artefact_spans`, `ied_spans`: the thresholds per run (_threshold_line)."""
    rejected = np.asarray(rejected, bool)
    judged = np.ones(len(stages), bool) if judged is None else np.asarray(judged, bool)
    levels = np.array([_LEVELS.get(s, _OTHER) for s in stages], float)
    with_ied = ied_s is not None and np.isfinite(ied_s).any()
    fig, axes = plt.subplots(3 if with_ied else 2, 1, figsize=(14, 7 if with_ied else 5.5), sharex=True,
                             gridspec_kw={'height_ratios': [2, 1, 1] if with_ied else [2, 1]})
    ax = axes[0]
    proposed = np.asarray(proposed, bool)
    kept = proposed & ~rejected
    # rejected by eye (not proposed) in green, as on the figures of a task (epochs_quality._mark_epochs)
    for mask, color, label in ((rejected & proposed, BAD_COLOR, 'proposed, rejected'),
                               (rejected & ~proposed, EYE_COLOR, 'rejected by eye'),
                               (kept, PROPOSED_COLOR, 'proposed, kept'),
                               (~judged & ~rejected, NOT_JUDGED_COLOR, 'stage not judged, kept')):
        if mask.any():
            ax.bar(onsets[mask], 6, width=width[mask], bottom=-3.5, align='edge', color=color, alpha=0.45,
                   lw=0, label=label)
    if len(onsets):
        # one line per stretch of consecutive epochs: no line drawn across the gap between two runs
        ends = onsets + width
        breaks = np.flatnonzero(~np.isclose(onsets[1:], ends[:-1], atol=1e-6)) + 1
        for piece in np.split(np.arange(len(onsets)), breaks):
            ax.step(np.append(onsets[piece], ends[piece[-1]]), np.append(levels[piece], levels[piece[-1]]),
                    where='post', color='0.2', lw=0.8)
    ax.set_yticks([-3, -2, -1, 0, 1, _OTHER], ['N3', 'N2', 'N1', 'REM', 'Wake', 'other'])
    ax.set_ylim(-3.5, 2.5)
    counts = ', '.join(f'{s} {int(rejected[stages == s].sum())}/{int((stages == s).sum())}'
                       + ('' if judged[stages == s].all() else ' not judged')
                       for s in pd.Series(stages).value_counts().index)
    ax.set_title(f'{int(rejected.sum())} of {len(stages)} epochs rejected ({counts})')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper right', fontsize=8)

    def top(values, threshold, spans):
        """Room above the bars and the thresholds, for the legend in the upper right."""
        lines = [threshold] if spans is None else [v for _, _, v in spans]
        highest = max([float(np.nanmax(values, initial=0))] + [v for v in lines if v is not None])
        return max(1.0, highest) * 1.35

    ax = axes[1]
    ax.bar(onsets, np.nan_to_num(artefact_s), width=width, align='edge', color='0.4', lw=0)
    _threshold_line(ax, min_artefact, artefact_spans, 'bad_epochs_min_artefact')
    ax.set(ylabel='bad windows (s)', ylim=(0, top(artefact_s, min_artefact, artefact_spans)))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper right', fontsize=8)
    if with_ied:
        ax = axes[2]
        ax.bar(onsets, np.nan_to_num(ied_s), width=width, align='edge', color=IED_COLOR, lw=0)
        _threshold_line(ax, min_ied, ied_spans, 'bad_epochs_min_ied')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper right', fontsize=8)
        ax.set(ylabel='windows holding\na discharge (s)', ylim=(0, top(ied_s, min_ied, ied_spans)))
    return fig, axes


def plot_night_bad_epochs(log_path, table, proposed, rejected, artefact_s, min_artefact, path,
                          ied_s=None, min_ied=None, judged=None, note=''):
    """Top: the hypnogram of the run, the epochs proposed and rejected in red, those rejected by eye
    without being proposed in green, the proposed ones kept in orange, those of a stage not judged in
    grey. Middle: the time of the bad windows of each epoch
    (propose_night_epochs) against cfg.bad_epochs_min_artefact. Bottom, when IEDs were looked for:
    the time of the windows of each epoch holding a discharge (night_ied) against
    cfg.bad_epochs_min_ied. The title counts the epochs rejected per stage."""
    logger = setup_logger('functions - plot_night_bad_epochs', log_path)
    fig, axes = _bad_epochs_panels(table['onset'].to_numpy(float) / 60, table['duration'].to_numpy(float) / 60,
                                   table['stage'].astype(str).to_numpy(), proposed, rejected, artefact_s, ied_s,
                                   judged, min_artefact, min_ied)
    axes[-1].set_xlabel('time from the start of the run (min)')
    if note:
        fig.suptitle(note, fontsize=8)
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    logger.info(f'Figure saved: {path}')


def _decision_proposal(table_path):
    """The Proposal the .json of a decision records, {} when it records none."""
    sidecar = re.sub(r'\.tsv$', '', table_path) + '.json'
    if not os.path.isfile(sidecar):
        return {}
    with open(sidecar, encoding='utf-8') as f:
        return json.load(f).get('Proposal') or {}


def _decision_thresholds(table_path):
    """(min_artefact, min_ied) the .json of a decision records (its Proposal); None for each it does not."""
    proposal = _decision_proposal(table_path)
    return proposal.get('MinArtefact'), proposal.get('MinIed')


def plot_night_summary_scatter(log_path, runs, path, note=''):
    """The figures of control of plot_night_epochs_scatter for the whole night: the epochs of the
    last decision of each run (`runs` as for plot_night_summary, a run never judged left out), read
    from their tables - nothing computed. The bounds of the artefacts being those of the whole
    session, the points of every run were judged by the same rule. The dashed threshold is drawn
    when every decision records the same bad_epochs_artefact_share."""
    logger = setup_logger('functions - plot_night_summary_scatter', log_path)
    tables, shares, judged_runs = [], set(), []
    for r in runs:
        if not r['table']:
            continue
        table = pd.read_csv(r['table'], sep='\t')
        missing = [c for c in ('stage', 'proposed', 'bad') + tuple(c for p in SCATTER_PANELS for c in p[:2])
                   if c not in table]
        if missing:
            logger.warning(f"run-{r['run']}: its decision table has no {', '.join(missing)} column: left out "
                           f"of the night's control figures")
            continue
        tables.append(table)
        judged_runs.append(r['run'])
        shares.add(_decision_proposal(r['table']).get('ArtefactShare'))
    if not tables:
        logger.info(f'No run of this night judged yet: no figures of control of the night ({path})')
        return
    night = pd.concat(tables, ignore_index=True)
    threshold = shares.pop() if len(shares) == 1 else None
    if len(shares):
        logger.info('The decisions of the runs record different bad_epochs_artefact_share: no threshold drawn')
    plot_night_epochs_scatter(log_path, night, night, night['proposed'].to_numpy(bool), night['bad'].to_numpy(bool),
                              path, threshold, title=f"Whole night (runs {', '.join(judged_runs)})", note=note)


def plot_night_summary(log_path, runs, path, note=''):
    """The figure of plot_night_bad_epochs for the whole night: the last decision of each run end to
    end - `runs` [{'run': '01', 'table': its table (None: never judged), 'start': its first sample on
    the clock of the recording (None: unknown), 'end': its last epoch's end, s from its start}] -, on
    the clock of the recording (the gaps between runs left blank) or, when a start is unknown, the
    runs one after the other. A dashed line where each run begins, named; the thresholds those each
    decision records. The title says which decision of each run is shown."""
    logger = setup_logger('functions - plot_night_summary', log_path)
    clock = all(r['start'] is not None for r in runs)
    origin = min(r['start'] for r in runs) if clock else None
    offset = 0.0
    onsets, widths, stages, proposed, rejected, artefact_s, ied_s, judged = ([] for _ in range(8))
    artefact_spans, ied_spans, starts, shown = [], [], [], []
    for r in runs:
        begin = (r['start'] - origin).total_seconds() / 60 if clock else offset
        table = pd.read_csv(r['table'], sep='\t') if r['table'] else None
        length = r['end'] / 60 if r['end'] is not None else (
            float((table['onset'] + table['duration']).max()) / 60 if table is not None and len(table) else 0.0)
        starts.append((begin, r['run']))
        offset = begin + length
        if table is None:
            shown.append(f"run-{r['run']}: never judged")
            continue
        shown.append(f"run-{r['run']}: {os.path.basename(r['table']).rsplit('_bad_epochs-', 1)[-1][:-4]}")
        onsets.append(begin + table['onset'].to_numpy(float) / 60)
        widths.append(table['duration'].to_numpy(float) / 60)
        stages.append(table['stage'].astype(str).to_numpy())
        proposed.append(table['proposed'].to_numpy(bool))
        rejected.append(table['bad'].to_numpy(bool))
        artefact_s.append(table['artefact_s'].to_numpy(float) if 'artefact_s' in table else np.full(len(table), np.nan))
        ied_s.append(table['ied_s'].to_numpy(float) if 'ied_s' in table else np.full(len(table), np.nan))
        judged.append(table['judged'].to_numpy(bool) if 'judged' in table else np.ones(len(table), bool))
        min_artefact, min_ied = _decision_thresholds(r['table'])
        artefact_spans.append((begin, begin + length, min_artefact))
        ied_spans.append((begin, begin + length, min_ied))
    if not onsets:
        logger.info(f'No run of this night judged yet: no figure of the night ({path})')
        return
    join = np.concatenate
    fig, axes = _bad_epochs_panels(join(onsets), join(widths), join(stages), join(proposed), join(rejected),
                                   join(artefact_s), join(ied_s), join(judged), None, None,
                                   artefact_spans, ied_spans)
    for ax in axes:
        for k, (begin, _) in enumerate(starts):
            if k:
                ax.axvline(begin, color='0.3', ls=':', lw=1.2)
    for begin, run in starts:
        axes[0].text(begin, 2.45, f' run-{run}', fontsize=8, color='0.3', ha='left', va='top')
    axes[0].set_title(f"Whole night - {axes[0].get_title()}\nlast decision of each run: {', '.join(shown)}"
                      + (f'\n{note}' if note else ''), fontsize=10)
    if clock:
        from matplotlib.ticker import FuncFormatter
        axes[-1].xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: (origin + pd.Timedelta(minutes=x)).strftime('%H:%M')))
        axes[-1].set_xlabel('time on the clock of the recording')
    else:
        axes[-1].set_xlabel('time from the start of the first run, the runs end to end (min)')
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    logger.info(f'Figure of the whole night saved: {path}')


def _epoch_legend(stage_labels, bad_label, kept_label, threshold=None):
    """The handles of the legend of the figures of control: a filled circle per stage
    (`stage_labels` {stage: its label}), then the marks - a grey circle filled for a kept epoch,
    hollow for a bad one, the orange ring of a proposed one kept - and the dashed threshold."""
    import matplotlib.pyplot as plt
    handles = [plt.Line2D([], [], ls='', marker='o', color=stage_color(s), label=label)
               for s, label in stage_labels.items()]
    handles += [plt.Line2D([], [], ls='', marker='o', color='0.45', label='kept'),
                plt.Line2D([], [], ls='', marker='o', mfc='none', mec='0.45', mew=1.2, label=bad_label),
                plt.Line2D([], [], ls='', marker='o', ms=9, mfc='none', mec=PROPOSED_COLOR, mew=1.2,
                           label=kept_label)]
    if threshold is not None:
        handles.append(plt.Line2D([], [], color=BAD_COLOR, ls='--', label=f'bad_epochs_artefact_share = {threshold:g}'))
    return handles


def plot_night_epochs_scatter(log_path, table, measures, proposed, rejected, path, threshold=None, title=None,
                              note=''):
    """The figures of control, one circle per 30 s epoch in the colour of its stage: filled when the
    epoch is kept, hollow when it is rejected - the stage of an artefact stays readable -, an orange
    ring around the proposed ones kept. `title`: put before the title of each panel (the figure of
    the whole night, plot_night_summary_scatter). Left: the criterion of the proposal -
    the amplitude of the epoch against the share of the channels out of bounds in its worst window
    (`threshold`: cfg.bad_epochs_artefact_share) -, to see whether the threshold falls in a gap between the
    clean epochs and the artefacts or in the middle of a cloud. Right: delta against high-frequency
    power: the stages form groups (N3 high in delta, wake in the high frequencies), an artefact
    stands out of the group of its stage (a movement in delta, muscle in the high frequencies), and
    a point far from its group and kept is worth a look; a stage without a group questions the
    scoring. The epochs of a stage not judged have no share_out: right panel only."""
    logger = setup_logger('functions - plot_night_epochs_scatter', log_path)
    stages = table['stage'].astype(str).to_numpy()
    rejected = np.asarray(rejected, bool)
    kept = np.asarray(proposed, bool) & ~rejected
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, (x_col, y_col, x_label, y_label) in zip(axes, SCATTER_PANELS):
        x, y = measures[x_col].to_numpy(float), measures[y_col].to_numpy(float)
        for stage in pd.unique(stages):             # the kept epochs, filled
            good = (stages == stage) & ~rejected
            ax.scatter(x[good], y[good], s=12, color=stage_color(stage), alpha=0.7, lw=0)
        for stage in pd.unique(stages):             # the rejected ones over them, hollow
            bad = (stages == stage) & rejected
            if bad.any():
                ax.scatter(x[bad], y[bad], s=30, facecolors='none', edgecolors=stage_color(stage), lw=1.2,
                           zorder=3)
        if kept.any():
            ax.scatter(x[kept], y[kept], marker='o', s=70, facecolors='none', edgecolors=PROPOSED_COLOR,
                       lw=1.2, zorder=4)
        if y_col == 'share_out' and threshold is not None:
            ax.axhline(threshold, color=BAD_COLOR, ls='--', lw=1)
        ax.set(xlabel=x_label, ylabel=y_label)
    handles = _epoch_legend({s: f'{s} ({int((stages == s).sum())})' for s in pd.unique(stages)},
                            f'rejected ({int(rejected.sum())})', f'proposed, kept ({int(kept.sum())})', threshold)
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize='small', frameon=False)
    prefix = f'{title} - ' if title else ''
    axes[0].set_title(f'{prefix}The criterion of the proposal', fontsize=10)
    axes[1].set_title(f'{prefix}Spectral groups of the stages', fontsize=10)
    if note:
        fig.text(0.5, 0.005, note, ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.02 if note else 0, 1, 0.92))
    stamp(fig)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    logger.info(f'Figure saved: {path}')
