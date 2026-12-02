"""Step05 without a task: the baseline of a night, and the files that keep track of it.

The envelopes of a night are in dB relative to a reference of each channel, one file per reference
cfg.baseline names:

    'last_wake'         the mean over a PERIOD of the night, one value per channel and band,
                        subtracted from the whole night (the default): the most stable
                        cfg.baseline_dur (2 min) of the cfg.baseline_last_wake_search_sec (10 min) of
                        wake before the first epoch of sleep, found in the stages and the
                        stability of the sEEG of step05_A (sleep_scoring.last_wake_period) - the
                        baseline column of the preproc table is not read
    'period'            the same, the period given run by run, in seconds from the start of the run
                        as in the BIDS dataset (after the crop of step01), in the baseline column of
                        the preproc table
    ('sliding', s)      the mean over a window of s seconds CENTRED on each sample
                        (seegma.preprocess.baseline.sliding_mean): a local reference, which removes
                        what varies more slowly than the window - a drift, but also part of a sleep
                        stage lasting longer

The period is given in the baseline column of the preproc table only (table_period): a night without
it is left out, saying to fill the column - and the other nights go on. To choose it, unless
cfg.sleep_stages_display is False, and with a screen, step05_B first opens each run of such a night in
a window (show_night), the sleep stages of step05_A shown as annotations or as a hypnogram under the
signals ('annotations', 'hypnogram'): a window to LOOK at the night only - nothing done in it is kept. Read the
start and end of the period on its time axis (s from the start of the run, as the column wants), fill
the column, and run step05_B again.

With cfg.check_baseline, step05_B opens the period of each night first (check_baseline: every good
contact, the hypnogram under the signals, the period of step05_A or of the table shaded on it; for
'last_wake', the 10 min of the search and 2 min on either side). An annotation 'baseline' drawn there
REPLACES the period: kept in <session>_baseline_marked.tsv (read_marked), and taken again at the next
run of step05_B - shown as that annotation in the window, to be changed, or deleted to go back to the
period of step05_A or of the table. The baselines file says, in its source column, which period
it replaced.

Each reference gets a NUMBER, kept in the baselines file of the session
(<session>_baselines.tsv, one row per piece of a period): its files are
<run>_bipolar-SS_band-<low>-<high>Hz_db-baseline<NN>_raw.fif in the set SS of the night (below),
each with a <...>_raw.json beside it. The same reference given again keeps its number, and its
files are written again; a new one takes the next number, and the files of the others stay, to be
compared.
"""
from ._common import *  # shared imports (os, np, pd, mne, setup_logger, re, ...)
from seegma.naming import CONTACT_TYPES
from seegma.io.epochs import last_night_set as io_last_night_set, night_sets, read_sets

__all__ = ['REGISTRY_COLUMNS', 'FROM_TABLE', 'FROM_WINDOW', 'FROM_LAST_WAKE', 'parse_period_cell', 'table_period',
           'marked_path', 'read_marked', 'write_marked', 'check_baseline', 'MANUAL',
           'read_registry', 'register', 'last_marked', 'describe', 'night_set_stem', 'night_sets_path',
           'night_set_numbers', 'new_night_set', 'last_night_set', 'night_set_for', 'log_night_set',
           'SUGGESTED', 'suggested_pieces', 'hypnogram_panel', 'HOW_TO_GIVE', 'show_night', 'night_period',
           'continuous_sidecar_path', 'write_continuous_sidecar']

REGISTRY_COLUMNS = ['baseline', 'type', 'run', 'start_s', 'end_s', 'window_s', 'source', 'defined_on']

# Where a period comes from, in the baselines file: the preproc table, the last wake before sleep
# (on the stages of step05_A), or marked in a window ('window (<the period it replaced>)': cfg.check_baseline)
FROM_TABLE, FROM_WINDOW, FROM_LAST_WAKE = 'preproc_table', 'window', 'step05_A_last_wake'

_PIECE = re.compile(r'^\s*(?:(?:run-?)?(\d+)\s*:)?\s*(\d+(?:\.\d*)?)\s*-\s*(\d+(?:\.\d*)?)\s*$',
                    re.IGNORECASE)


# ======================================================================
# The period of the preproc table
# ======================================================================

def parse_period_cell(text):
    """The pieces of a baseline cell of the preproc table, [(run or None, start, end)] in s: pieces
    separated by ';', each 'start-end', or 'run: start-end' for a run other than the row's own.

    >>> from functions.night_baseline import parse_period_cell
    >>> parse_period_cell('120-420; 2: 3600-3900.5')
    [(None, 120.0, 420.0), ('02', 3600.0, 3900.5)]
    """
    pieces = []
    for part in str(text).split(';'):
        if not part.strip():
            continue
        match = _PIECE.match(part)
        if not match:
            raise ValueError(f"baseline {text!r}: {part.strip()!r} is not 'start-end' or "
                             f"'run: start-end' (seconds from the start of the run)")
        run, start, end = match.groups()
        if float(end) <= float(start):
            raise ValueError(f'baseline {text!r}: {part.strip()!r} ends before it starts')
        pieces.append((None if run is None else str(int(run)).zfill(2), float(start), float(end)))
    return pieces


def table_period(rows, runs):
    """The period the baseline column of the preproc table gives for one session, as sorted
    (run, start, end) pieces; () when the column is absent or empty. `rows`: the rows of the session,
    `runs`: its (data_file, run) (paths.get_session_runs), in the order of the rows when the session
    takes one row per run.

    A piece without a run is in the row's own run: that of its recording when the session takes one
    row per run, the only one when it has a single run. A session of several runs on ONE row (its
    recordings found in the session folder) names the run of each piece."""
    if 'baseline' not in rows.columns:
        return ()
    names = [run for _, run in runs]
    own = (names if len(rows) == len(names) else
           [names[0] if len(names) == 1 else None] * len(rows))
    pieces = []
    for (_, row), row_run in zip(rows.iterrows(), own):
        text = str(row['baseline']).strip()
        if text.lower() in ('', 'nan', 'none', 'n/a'):
            continue
        for run, start, end in parse_period_cell(text):
            run = run or row_run
            if run is None:
                raise ValueError(f'baseline {text!r}: this session has {len(names)} runs on one row - '
                                 f"say which run each piece is in, 'run: start-end' (runs {names})")
            if run not in names:
                raise ValueError(f'baseline {text!r}: run {run} is not a run of this session '
                                 f'({names})')
            pieces.append((run, start, end))
    return tuple(sorted(pieces))


# ======================================================================
# The baselines file of a session: one number per reference
# ======================================================================

def read_registry(path):
    """The baselines file of a session (empty when there is none), one row per piece of a period."""
    if not os.path.isfile(path):
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)


def _pieces(rows):
    return tuple(sorted((r['run'], float(r['start_s']), float(r['end_s'])) for _, r in rows.iterrows()))


def register(log_path, path, spec, pieces=(), source=''):
    """The number ('01') of the reference `spec` ('period' with its `pieces`, or ('sliding', s)) in
    the baselines file `path`: the number it already has when the same reference is there, else the
    next one, written with today's date."""
    logger = setup_logger('functions - register_baseline', log_path)
    table = read_registry(path)
    for number, rows in table.groupby('baseline', sort=False):
        kind = rows['type'].iloc[0]
        if spec == 'period' and kind == 'period' and _pieces(rows) == tuple(sorted(pieces)):
            return number
        if spec != 'period' and kind == 'sliding' and float(rows['window_s'].iloc[0]) == spec[1]:
            return number
    number = str(max([int(n) for n in table['baseline']] or [0]) + 1).zfill(2)
    today = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    if spec == 'period':
        new = [{'baseline': number, 'type': 'period', 'run': run, 'start_s': f'{start:g}',
                'end_s': f'{end:g}', 'window_s': '', 'source': source, 'defined_on': today}
               for run, start, end in sorted(pieces)]
    else:
        new = [{'baseline': number, 'type': 'sliding', 'run': '', 'start_s': '', 'end_s': '',
                'window_s': f'{spec[1]:g}', 'source': 'cfg', 'defined_on': today}]
    pd.concat([table, pd.DataFrame(new, columns=REGISTRY_COLUMNS)], ignore_index=True).to_csv(
        path, sep='\t', index=False)
    logger.info(f'Baseline {number} ({describe(spec, pieces)}) added to {path}')
    return number


def last_marked(path):
    """The pieces of the last period marked in a window for this session (before the period was
    given in the preproc table only), () when none was: recalled where the table gives none."""
    table = read_registry(path)
    marked = table[(table['type'] == 'period') & table['source'].str.startswith(FROM_WINDOW)]
    if marked.empty:
        return ()
    last = max(marked['baseline'], key=int)
    return _pieces(marked[marked['baseline'] == last])


def describe(spec, pieces=()):
    """A reference in words: 'period run 01 120-420 s' or 'sliding 300 s'."""
    if spec == 'period':
        return 'period ' + ', '.join(f'run {run} {start:g}-{end:g} s' for run, start, end in pieces)
    return f'sliding {spec[1]:g} s'


# ======================================================================
# The period marked in the window of cfg.check_baseline
# ======================================================================

# what the period marked in the window is called on the signal (an annotation): drawn, it replaces
# the period of step05_A or of the preproc table
MANUAL = 'baseline'


def marked_path(registry):
    """Where the period marked in the window of cfg.check_baseline is kept for a session, beside its
    baselines file `registry`: <session>_baseline_marked.tsv."""
    return re.sub(r'_baselines\.tsv$', '', registry) + '_baseline_marked.tsv'


def read_marked(registry):
    """The pieces (run, start, end) of the period marked in the window of cfg.check_baseline for the
    session of the baselines file `registry`, () when none is."""
    path = marked_path(registry)
    if not os.path.isfile(path):
        return ()
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    return tuple(sorted((str(int(r['run'])).zfill(2), float(r['start_s']), float(r['end_s']))
                        for _, r in table.iterrows()))


def write_marked(log_path, registry, pieces, replaced=''):
    """Keep the period `pieces` marked in the window for the session of `registry` - () removes the
    one kept: the period of step05_A or of the table is taken again. `replaced`: the period it
    replaces, in words, written beside it."""
    logger = setup_logger('functions - write_marked', log_path)
    path = marked_path(registry)
    if not pieces:
        if os.path.isfile(path):
            os.remove(path)
            logger.info(f'The period marked in the window is deleted ({path}): back to {replaced or "the period"}')
        return
    today = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    pd.DataFrame([{'run': run, 'start_s': f'{start:g}', 'end_s': f'{end:g}', 'replaces': replaced,
                   'marked_on': today} for run, start, end in sorted(pieces)]).to_csv(path, sep='\t', index=False)
    logger.info(f"The period marked in the window, {describe('period', pieces)}, kept in {path}: taken "
                f"instead of {replaced or 'the period'} until its annotation is deleted in the window")


# ======================================================================
# The numbered sets of the signals of a night
# ======================================================================
# The bipolar signal and the band envelopes of a night are a numbered SET, SS (01, 02...), the same
# for every run of the night: <run>_bipolar-SS_raw.fif and <run>_bipolar-SS_band-<low>-<high>Hz_db-
# baseline<NN>_raw.fif. <session>_bipolar_sets.tsv says what each set was made with - the code, the
# input of each run, the channels left out, the line frequency, the filters, the sub-bands of each
# band written. step05_B run with all the same settings writes that set again (a band added to it, a
# baseline added beside the others); any setting changed, or a band written with other sub-bands,
# gives a new set, the others staying on disk. The sleep stages are not in these files: step06 reads
# them in the table of step05_A.

def night_set_stem(paths, number):
    """The stem of set `number` ('02') of the signals of a night for one run: <run>_bipolar-02."""
    return f"{paths['continuous']}-{number}"


def night_sets_path(paths):
    """What each set of the signals of a night was made with, one row per set:
    <session>_bipolar_sets.tsv."""
    return paths['bipolar_sets_session']


def _run_set_numbers(paths):
    """The numbers of the sets of the signals of a night on disk for one run, in order."""
    return night_sets(paths['continuous'])


def night_set_numbers(night_paths):
    """The numbers of the sets on disk for EVERY run of the night (`night_paths`), in order."""
    on_disk = [set(_run_set_numbers(paths)) for paths in night_paths]
    return sorted(set.intersection(*on_disk), key=int) if on_disk else []


def new_night_set(night_paths):
    """The number a new set of the night takes: the one after the last of any of its runs."""
    numbers = set().union(*(_run_set_numbers(paths) for paths in night_paths))
    return str(max((int(n) for n in numbers), default=0) + 1).zfill(2)


def last_night_set(paths):
    """The number of the last COMPLETE set of the signals of a night for this run (what step06 works
    on): on disk, and described in <session>_bipolar_sets.tsv - its row is written once every run of
    the night is, so a set step05_B left half written is never taken, one run judged on it and the
    next on another. FileNotFoundError when step05_B wrote none. The rule is
    seegma.io.epochs.last_night_set, the one an analysis reads the night by."""
    return io_last_night_set(paths['continuous'], night_sets_path(paths))


def _bands_written(bands):
    """{band label: its sub-bands} as the table of the sets holds them (JSON, read back)."""
    from .paths import band_label
    return json.loads(json.dumps({band_label(sub_bands): [[lo, hi] for lo, hi in sub_bands] for sub_bands in bands}))


def _kept_bands(row):
    return json.loads(row['freqs']) if 'freqs' in row.index and row['freqs'] else {}


def night_set_for(log_path, night_paths, settings, bands):
    """(number, same): the set of the night on disk for every run made with exactly `settings`
    (matching_set: the code, the inputs, the channels, the filters...) whose bands written have the
    sub-bands of `bands` (cfg.freqs) - a band it does not hold yet is added to it - and True; else a new
    number and False."""
    from .epochs import matching_set
    wanted = _bands_written(bands)

    def fits(row):
        kept = _kept_bands(row)
        return all(kept.get(label, sub_bands) == sub_bands for label, sub_bands in wanted.items())

    return matching_set(log_path, night_sets_path(night_paths[0]), set(night_set_numbers(night_paths)),
                        settings, new_night_set(night_paths), fits, 'set of the night')


def log_night_set(log_path, night_paths, number, settings, bands):
    """Write the row of set `number` of the night (write_set_row): `settings`, and in 'freqs' the
    sub-bands of every band written in it, those of `bands` added to those it held."""
    from .epochs import write_set_row
    registry = night_sets_path(night_paths[0])
    table = read_sets(registry)
    rows = table[table['set'] == number]
    kept = _kept_bands(rows.iloc[0]) if len(rows) else {}
    kept.update(_bands_written(bands))
    write_set_row(log_path, registry, number, {**settings, 'freqs': kept}, 'set of the night')


# ======================================================================
# Looking at a night to choose the period
# ======================================================================

# the height of each stage on the hypnogram, deep sleep at the bottom; any other label
# (disagreement, artefact, unscored) above wake, as seegma.sleep.plots draws it
_LEVELS = {'N3': -3, 'N2': -2, 'N1': -1, 'REM': 0, 'wake': 1}
_OTHER = 2


# what the baseline period suggested (sleep_scoring.suggest_period) is called on the signal (an annotation)
SUGGESTED = 'suggested_baseline'


def suggested_pieces(suggested, run):
    """The pieces [(start, end)] in `run` of the period suggested (`suggested`,
    '01: 3601.25-3901.25'; '' for none)."""
    if not suggested:
        return []
    return [(start, end) for piece_run, start, end in parse_period_cell(suggested)
            if piece_run == str(run).zfill(2)]


def hypnogram_panel(browser, table, run, suggested='', regions=(), span=None):
    """Add the hypnogram of `run` (sleep_scoring.read_sleep_stages) under the signals of `browser`,
    a window of mne-qt-browser, on the same time axis (s from the first sample of the run): the
    span shown in the browser shaded on it in blue, the period suggested (`suggested`) in
    green, a click on it brings the browser there, and a vertical
    cursor follows the mouse on both, the time and stage under it written above the hypnogram. The
    overview bar of the browser is hidden, for the signals to keep their height. `regions`: other
    periods shaded on it, each (start, end, label, (r, g, b, alpha)); `span` (start, end): the time
    the hypnogram shows first (None: the whole run; it can still be zoomed out).

    Reads the inside of mne-qt-browser (browser.mne: plt, viewbox, view, xmax), not its API: an
    AttributeError when they are not there - another browser, or another version."""
    import pyqtgraph as pg
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QDockWidget
    signals, viewbox, view, xmax = (browser.mne.plt, browser.mne.viewbox, browser.mne.view,
                                    browser.mne.xmax)
    rows = table[table['run'] == str(run).zfill(2)]
    onsets = rows['onset'].to_numpy(float)
    ends = onsets + rows['duration'].to_numpy(float)
    stages = rows['stage'].astype(str).to_numpy()
    levels = np.array([_LEVELS.get(stage, _OTHER) for stage in stages], dtype=float)

    widget = pg.PlotWidget(background='w')
    widget.setMinimumHeight(150)
    hypnogram = widget.getPlotItem()
    hypnogram.hideButtons()
    if len(onsets):
        hypnogram.plot(np.append(onsets, ends[-1]), levels, stepMode='center',
                       pen=pg.mkPen((50, 50, 50), width=1))
        rem = levels == _LEVELS['REM']      # REM in red, each epoch a segment
        hypnogram.plot(np.ravel(np.c_[onsets[rem], ends[rem], ends[rem]]),
                       np.ravel(np.c_[levels[rem], levels[rem], np.full(rem.sum(), np.nan)]),
                       pen=pg.mkPen((230, 50, 50), width=3), connect='finite')
    hypnogram.getAxis('left').setTicks([[(level, name) for name, level in
                                         [('N3', -3), ('N2', -2), ('N1', -1), ('REM', 0), ('Wake', 1),
                                          ('other', _OTHER)]]])
    hypnogram.setLabel('bottom', 'Time from the start of the run (s)')
    hypnogram.setXRange(*(span or (0, xmax)), padding=0)
    hypnogram.setYRange(-3.5, 2.5, padding=0)
    hypnogram.setLimits(xMin=0, xMax=xmax)
    hypnogram.setMouseEnabled(x=True, y=False)      # zoom on time only
    hypnogram.setTitle('move the mouse over the signals or here; click here to go there', size='10pt')

    # the period suggested, when it is in this run
    for start, end in suggested_pieces(suggested, run):
        hypnogram.addItem(pg.LinearRegionItem(values=(start, end), movable=False,
                                              brush=pg.mkBrush(50, 180, 75, 80)))
        label = pg.TextItem('suggested baseline', color=(25, 115, 50), anchor=(0, 0))
        label.setPos(start, 2.5)
        hypnogram.addItem(label)
    for k, (start, end, text, color) in enumerate(regions):
        hypnogram.addItem(pg.LinearRegionItem(values=(start, end), movable=False, brush=pg.mkBrush(*color)))
        label = pg.TextItem(text, color=tuple(int(c * .6) for c in color[:3]), anchor=(0, 0))
        label.setPos(start, 2.5 - 0.6 * k)       # one under the other where they overlap
        hypnogram.addItem(label)

    # the span the browser shows
    shown = pg.LinearRegionItem(values=signals.viewRange()[0], movable=False,
                                brush=pg.mkBrush(0, 120, 255, 50))
    hypnogram.addItem(shown)
    signals.sigXRangeChanged.connect(lambda _, span: shown.setRegion(span))

    # a cursor on both, following the mouse
    pen = pg.mkPen((220, 0, 0), width=1, style=Qt.DashLine)
    cursors = [pg.InfiniteLine(angle=90, pen=pen, movable=False) for _ in range(2)]
    signals.addItem(cursors[0], ignoreBounds=True)
    hypnogram.addItem(cursors[1], ignoreBounds=True)
    dock = QDockWidget('Sleep stages', browser)

    def stage_at(t):
        i = np.searchsorted(onsets, t, side='right') - 1
        return stages[i] if i >= 0 and t < ends[i] else 'unscored'

    def follow(t):
        if 0 <= t <= xmax:
            for cursor in cursors:
                cursor.setPos(t)
            hypnogram.setTitle(f't = {t:.1f} s: {stage_at(t)}', size='10pt')

    def on_signals(pos):
        if signals.sceneBoundingRect().contains(pos):
            follow(viewbox.mapSceneToView(pos).x())

    def on_hypnogram(pos):
        if hypnogram.sceneBoundingRect().contains(pos):
            follow(hypnogram.vb.mapSceneToView(pos).x())

    def go_to(event):       # the browser centred on the time clicked, its width kept
        if event.button() != Qt.LeftButton or not hypnogram.sceneBoundingRect().contains(event.scenePos()):
            return
        t = hypnogram.vb.mapSceneToView(event.scenePos()).x()
        start, end = signals.viewRange()[0]
        width = end - start
        start = min(max(t - width / 2, 0), max(xmax - width, 0))
        signals.setXRange(start, start + width, padding=0)

    view.sigSceneMouseMoved.connect(on_signals)
    widget.scene().sigMouseMoved.connect(on_hypnogram)
    widget.scene().sigMouseClicked.connect(go_to)

    dock.setWidget(widget)
    dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
    browser.addDockWidget(Qt.BottomDockWidgetArea, dock)
    browser.resizeDocks([dock], [200], Qt.Vertical)     # the signals keep most of the window
    # the overview bar, which the hypnogram replaces to move in time: its widget hidden, not
    # overview_mode='hidden', which mne-qt-browser would save for every window of the pipeline after
    browser.mne.overview_bar.setVisible(False)
    return dock


def _wait_closed(browser):
    """Wait until `browser` (mne-qt-browser) is closed, keeping it interactive - as raw.plot(block=True)
    does, which would not let a panel be added first."""
    from qtpy.QtCore import QEventLoop
    loop = QEventLoop()
    browser.gotClosed.connect(loop.quit)
    if browser.isVisible():
        loop.exec_()


# how to give the period, in the messages: the 'baseline (optional)' column of the preproc table
HOW_TO_GIVE = ("in seconds from the start of each run as in the BIDS dataset (the time axis of the "
               "window): 'start-end' (e.g. '120-420'), several pieces separated by ';', 'run: start-end' "
               "for a piece in another run than the row's (e.g. '2: 3600-3900'; needed when one row "
               "holds several runs)")


def show_night(log_path, night, display_chans=None, stages=None, display='annotations', table_path='',
               suggested=''):
    """Each run of `night` ([(run, BIDSPath of its recording)]) in turn in the mne browser, to choose
    the baseline period: nothing done in the window is kept - the period is then given in the
    baseline column of the preproc table `table_path` (cfg.preproc_table), which a message says
    first, with how, and the period suggested (`suggested`, sleep_scoring.suggest_period; '' for none).

    The channels shown are those `display_chans` (cfg.crop_display_chans) names or starts, else
    every good sEEG contact. `stages`: the sleep stages of step05_A (sleep_scoring.read_sleep_stages),
    shown - the baseline is taken in wakefulness - by `display`: 'annotations' ('stage/wake'... on
    the signal), 'hypnogram' (a panel under the signals, hypnogram_panel; as annotations when the
    browser is not that of mne-qt-browser, or the panel cannot be built); None: none shown. The
    period suggested is an annotation 'suggested_baseline' on the signal of its run, and shaded in
    green on the hypnogram."""
    from mne_bids import read_raw_bids
    from seegma.sleep.table import add_annotations, stage_annotations
    logger = setup_logger('functions - show_night', log_path)
    if stages is not None and display == 'hypnogram' and mne.viz.get_browser_backend() != 'qt':
        logger.warning(f'The hypnogram panel needs the browser of mne-qt-browser, not '
                       f'{mne.viz.get_browser_backend()!r}: the sleep stages are shown as annotations')
        display = 'annotations'
    logger.info(f"Baseline period of this night (runs {[r for r, _ in night]}): look for it in the "
                f"window(s), then write it in the 'baseline (optional)' column of the preproc table"
                + (f' ({table_path})' if table_path else '') + f', on the row of the run (or of the night, on one row), '
                f'{HOW_TO_GIVE}, and run step05_B again'
                + (f". Suggested: '{suggested}', the most stable wake of the night"
                   if suggested else '') + '.')
    for i, (run, bids_path) in enumerate(night):
        raw = read_raw_bids(bids_path, verbose='error')
        wanted = [str(w).lower() for w in ([display_chans] if isinstance(display_chans, str)
                                           else display_chans or [])]
        picks = [ch for ch in raw.ch_names if any(ch.lower().startswith(w) for w in wanted)]
        if not picks:
            picks = [ch for ch, kind in zip(raw.ch_names, raw.get_channel_types())
                     if kind in CONTACT_TYPES and ch not in raw.info['bads']]
        raw.pick(picks)
        pieces = suggested_pieces(suggested, run)
        if pieces:
            add_annotations(raw, mne.Annotations([s for s, _ in pieces], [e - s for s, e in pieces], SUGGESTED))
        logger.info(f'Run {run} ({i + 1}/{len(night)}): look for the baseline period. In the window:\n'
                    '  read its start and end on the time axis (s from the start of the run)'
                    + ({'annotations': '\n  take it in wakefulness: the sleep stages of step05_A are the '
                                       'annotations stage/...',
                        'hypnogram': '\n  take it in wakefulness: the sleep stages of step05_A are in the '
                                     'hypnogram under the signals\n'
                                     '  click the hypnogram: the signals go to that time'}[display]
                       if stages is not None else '')
                    + (f"\n  suggested period: {', '.join(f'{a:g}-{b:g} s' for a, b in pieces)}, the "
                       f"annotation '{SUGGESTED}'"
                       + (' and green on the hypnogram' if stages is not None and display == 'hypnogram' else '')
                       if pieces else '')
                    + '\n  close the window: nothing done in it is kept\n'
                    "Then write the period in the 'baseline (optional)' column of the preproc table (see above):\n"
                    f"  'start-end', or '{int(run)}: start-end' on a row of another run")
        title = f'Baseline period - run {run}'
        if stages is not None and display == 'hypnogram':
            browser = raw.plot(duration=30, n_channels=20, block=False, title=title)
            try:
                hypnogram_panel(browser, stages, run, suggested)
            except Exception as error:      # the inside of mne-qt-browser changed
                logger.warning(f'The hypnogram panel could not be built ({error!r}): the sleep '
                               f'stages are shown as annotations')
                browser.close()
            else:
                _wait_closed(browser)
                continue
        if stages is not None:
            add_annotations(raw, stage_annotations(stages, run))
        raw.plot(duration=30, n_channels=20, block=True, title=title)


# the margin shown on either side of what is checked (s), and the channels shown at once (the others
# by scrolling)
CHECK_MARGIN_SEC, CHECK_CHANNELS = 120.0, 20
# the colours on the hypnogram of the window of cfg.check_baseline
_SEARCH_COLOR, _LAST_WAKE_COLOR, _TABLE_COLOR = (150, 150, 150, 60), (50, 180, 75, 110), (50, 100, 220, 90)


def _check_spans(pieces, auto, last_wake):
    """{run: (start, end)}: what the window of each run shows - each piece of the period taken and of
    the period of step05_A or of the table (`auto`), and for the last wake before sleep (`last_wake`,
    sleep_scoring.last_wake_period) its search window - in one run or two - to the onset of sleep,
    CHECK_MARGIN_SEC on either side, all in one span per run (cut at the start of the run, not at its
    end: the browser does)."""
    spans = {}

    def add(run, start, end):
        start, end = max(start - CHECK_MARGIN_SEC, 0.0), end + CHECK_MARGIN_SEC
        old = spans.get(run)
        spans[run] = (start, end) if old is None else (min(old[0], start), max(old[1], end))

    for run, start, end in (*pieces, *auto):
        add(run, start, end)
    if last_wake:
        for run, start, end in last_wake['search']:
            add(run, start, end)
        add(last_wake['onset']['run'], last_wake['onset']['start'], last_wake['onset']['start'])
    return dict(sorted(spans.items()))


def _check_title(run, pieces, auto, last_wake, source):
    """The title of the window of cfg.check_baseline for `run`: the period taken, and what it is."""
    if last_wake:
        stability = ('' if last_wake['mean_stability'] is None else
                     f", mean stability {last_wake['mean_stability']:.3g}")
        what = (f"last wake {last_wake['text']}{stability}; sleep onset {last_wake['onset']['stage']} at "
                f"{last_wake['onset']['start']:g} s in run {last_wake['onset']['run']}")
    else:
        what = f"preproc table {describe('period', auto)}" if auto else 'no period'
    marked = (f" - TAKEN: marked in a window, {describe('period', pieces)}"
              if source.startswith(FROM_WINDOW) else '')
    return f'Baseline check - run {run}: {what}{marked}'


def _marked_pieces(raw, run):
    """The pieces (run, start, end) of the annotations MANUAL of `raw` after the window, in s from its
    first sample (as add_annotations times them), to the ms."""
    out = []
    for onset, duration, text in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        if str(text).strip().lower() == MANUAL and duration > 0:
            start = round(float(onset) - raw.first_time, 3)
            out.append((str(run).zfill(2), start, round(start + float(duration), 3)))
    return out


def check_baseline(log_path, night, pieces, auto, last_wake, stages, source):
    """Open the baseline period of a night in the mne browser, to check it (cfg.check_baseline): one
    window per run it is in, every good contact, CHECK_MARGIN_SEC on either side of the period - for
    the last wake before sleep (`last_wake`, sleep_scoring.last_wake_period), the whole search window
    to the onset of sleep -, with the hypnogram under the signals (the stages of step05_A, `stages`,
    hypnogram_panel), the search window shaded in grey, the period of step05_A in green, that of the
    preproc table in blue (`auto`: the pieces of either). `pieces`: the period taken, `source`: where
    it comes from - marked in a window before, it is the annotation MANUAL on the signal.

    Returns the pieces of the annotations MANUAL when the windows are closed: the period to take
    instead (() when there are none - that of step05_A or of the table). `night`: [(run, BIDSPath of
    its recording)]."""
    from mne_bids import read_raw_bids
    from seegma.sleep.table import add_annotations, stage_annotations
    logger = setup_logger('functions - check_baseline', log_path)
    qt = mne.viz.get_browser_backend() == 'qt'
    if stages is not None and not qt:
        logger.warning(f'The hypnogram panel needs the browser of mne-qt-browser, not '
                       f'{mne.viz.get_browser_backend()!r}: the sleep stages are shown as annotations')
    recordings = dict(night)
    spans = _check_spans(pieces, auto, last_wake)
    logger.info(f"Check of the baseline period (cfg.check_baseline): {len(spans)} window(s), run(s) "
                f"{list(spans)}. In each window:\n"
                "  take another period: press 'a' (annotations), choose or add the description "
                f"'{MANUAL}', drag on the signal\n"
                f"  go back to the period of {'step05_A' if last_wake else 'the preproc table'}: "
                f"right-click the '{MANUAL}' annotations to delete them\n"
                "  close the window when done")
    marked = []
    for run, (start, end) in spans.items():
        raw = read_raw_bids(recordings[run], verbose='error')
        picks = [ch for ch, kind in zip(raw.ch_names, raw.get_channel_types())
                 if kind in CONTACT_TYPES and ch not in raw.info['bads']]
        raw.pick(picks)
        end = min(end, raw.times[-1])
        taken = [(a, b) for r, a, b in pieces if r == run]
        if source.startswith(FROM_WINDOW) and taken:
            add_annotations(raw, mne.Annotations([a for a, _ in taken], [b - a for a, b in taken], MANUAL))
        regions = []
        if last_wake:
            regions += [(a, b, 'search window', _SEARCH_COLOR) for r, a, b in last_wake['search'] if r == run]
        regions += [(a, b, 'last wake' if last_wake else 'preproc table',
                     _LAST_WAKE_COLOR if last_wake else _TABLE_COLOR) for r, a, b in auto if r == run]
        title = _check_title(run, pieces, auto, last_wake, source)
        logger.info(f'{title}: {start:g}-{end:g} s shown')
        browser = None
        if stages is not None and qt:
            browser = raw.plot(start=start, duration=end - start, n_channels=min(len(picks), CHECK_CHANNELS),
                               block=False, title=title)
            try:
                hypnogram_panel(browser, stages, run, regions=regions, span=(start, end))
            except Exception as error:      # the inside of mne-qt-browser changed
                logger.warning(f'The hypnogram panel could not be built ({error!r}): the sleep '
                               f'stages are shown as annotations')
                browser.close()
                browser = None
        if browser is None:
            if stages is not None:
                add_annotations(raw, stage_annotations(stages, run))
            # no hypnogram to shade them on: the periods as annotations
            for a, b, text, _ in regions:
                add_annotations(raw, mne.Annotations([a], [b - a], text.replace(' ', '_')))
            browser = raw.plot(start=start, duration=end - start, n_channels=min(len(picks), CHECK_CHANNELS),
                               block=False, title=title)
        try:        # MANUAL offered among the descriptions of the annotations
            if MANUAL not in browser.mne.new_annotation_labels:
                browser.mne.fig_annotation._add_description(MANUAL)
        except Exception:
            pass
        _wait_closed(browser)
        marked += _marked_pieces(raw, run)
    return tuple(sorted(marked))


def night_period(log_path, rows, runs, registry, display, headless, show, suggested=''):
    """The pieces of the baseline period of a night, from the baseline column of the preproc table
    (table_period). ValueError when it gives none: the night is left out, the others go on - after
    `show` (show_night, bound, called with no argument) has opened its runs to choose the period,
    unless `display` (cfg.sleep_stages_display) is False or there is no screen. `suggested`: the
    period suggested (sleep_scoring.suggest_period), quoted in the message."""
    from_table = table_period(rows, runs)
    if from_table:
        return from_table
    if display and not headless:
        show()
    marked = last_marked(registry)
    raise ValueError(
        "No baseline period for this night: give it in the preproc table's 'baseline (optional)' "
        f"column, {HOW_TO_GIVE}, then run step05_B again"
        + (f" (the period marked in a window before: {describe('period', marked)})" if marked else '')
        + (f". Suggested: '{suggested}', the night's most stable wake" if suggested else '')
        + ('.' if display and not headless else
           ". With a screen, step05_B first opens the night's runs to choose it." if display else
           ". With cfg.sleep_stages_display = 'annotations' or 'hypnogram', step05_B first opens the "
           "night's runs to choose it."))


# ======================================================================
# What a file was made with
# ======================================================================

def continuous_sidecar_path(raw_path):
    """The JSON next to a continuous band file of step05_B: <...>_raw.fif -> <...>_raw.json."""
    return re.sub(r'\.fif$', '', raw_path) + '.json'


def write_continuous_sidecar(raw_path, sub_bands, number, spec, pieces, filter_order, sfreq, downsampling=None,
                             source=''):
    """Write what a continuous band file was made with: its sub-bands, its baseline (number, type,
    pieces of the period or width of the window), the filters and the rate of the file, with how the
    envelope was down-sampled to it (`downsampling`, seegma.preprocess.envelope.downsampling_record;
    None: at the rate of the signal). `source`: where the period comes from (the baselines file)."""
    baseline = {'number': number, 'type': 'period' if spec == 'period' else 'sliding'}
    if spec == 'period':
        baseline['period_s'] = [{'run': run, 'start': start, 'end': end} for run, start, end in pieces]
        baseline['source'] = source or None
    else:
        baseline['window_s'] = spec[1]
    info = {'sub_bands_hz': [[float(lo), float(hi)] for lo, hi in sub_bands],
            'normalisation': 'dB (20 log10 of the amplitude), each sub-band minus its baseline, per '
                             'channel',
            'baseline': baseline,
            'filter': {'type': 'butterworth', 'order': int(filter_order), 'phase': 'zero',
                       'envelope': 'hilbert amplitude, sub-bands normalised then averaged'},
            'sfreq_hz': float(sfreq),
            'downsampling': downsampling}
    with open(continuous_sidecar_path(raw_path), 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
