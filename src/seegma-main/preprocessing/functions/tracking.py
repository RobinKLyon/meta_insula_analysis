"""What was done to each run: the preprocessing tracking table.

One table per BIDS dataset, <dest_dir>/<study>_bids/derivatives/<pipeline>/preproc_tracking.tsv, one
row per VERSION of the preprocessing of a run (study, task, subject, session, run). Each step writes
its own columns, prefixed with its number (s03_thresh_noise_ratio, s03_bad_channels...; s05a_ for
step05_A, s05_ for step05_B): the
settings of cfg.py that change its results (STEP_PARAMS), what it found or decided (bad channels,
triggers added or removed, epochs rejected...), when it ran (sNN_date) and with which code
(sNN_code: the seegma version and the git commit, +dirty when the code had uncommitted changes),
and with which configuration (sNN_cfg: a file of derivatives/<pipeline>/configs/, below).

The configuration itself is saved beside the table, whole (config_snapshot): every setting the step
ran with, those cfg.py wrote and the defaults it left out, as Python - readable, and runnable again
(copied to preprocessing/cfg.py, or with --config). Its name is its fingerprint, cfg_<8 characters>.py:
a code computed from its content, the same for the same settings and another as soon as one changes.
So one file per configuration, whatever the number of runs and steps that used it. The CHU_IDs it
names (cfg.include, cfg.sleep_night_runs...) are written as the subjects' numbers (redaction.py), and
so is every text of the table: to run it again, write the CHU_IDs back.

When a step has run on a run, it looks at the LAST row of that run:
    - its own columns empty     filled in that row (the steps of one preprocessing, one by one)
    - the same values           only its date and code updated: nothing new to keep
    - different values          a NEW row: the columns of the steps before it copied (still valid),
                                its own written, those of the steps after it left empty - their
                                results were computed on what this step has just changed, and are
                                filled again when those steps run again
so that every row describes one consistent preprocessing, and no row is ever overwritten by another
attempt.

A decision of step06 restored (functions/decisions.py) computes nothing: its columns are copied from
the row of that decision, the settings, code and configuration it was taken with, whatever cfg.py says
now, and s06_date says when it was restored. Left empty when no row can be told to be its own
(decision_row): the number and the epochs rejected are written, the settings stay in its files.

The table is bookkeeping: it never stops a step. Open in Excel while a step writes (Windows locks
the file), or unreadable, it is left as it is, and the log says so.
"""
import hashlib
import types

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from ._cfg_defaults import DEFAULTS
from redaction import redact

TABLE_NAME = 'preproc_tracking.tsv'
STEPS = ('step01', 'step02', 'step03', 'step04', 'step05_A', 'step05_B', 'step06')
# The prefix of a step's columns, when it is not 's' + its number: step05_B keeps the s05_ of the
# step05 it was until 2026-10-08, so that the rows written before stay its own
PREFIXES = {'step05_A': 's05a', 'step05_B': 's05'}
# The subject by its number (sub-12), never its CHU_ID; nor the name of the recording, which may hold
# it or the date (redaction.py). A table written before 2026-11 had a CHU_ID and a data_file column:
# functions/anonymity.py takes them out
KEY = ['study', 'task', 'subject', 'session', 'run']
COMMON = list(KEY)

# The settings of cfg.py each step's results depend on: what it reads to decide, not where it reads
# or writes (paths), nor what only changes a display
STEP_PARAMS = {
    'step01': ['channel_naming', 'dict_chans', 'ecog_electrodes', 'stim_chans', 'thresh_extremes', 'down_freq',
               'crop_manually'],
    'step02': ['original_mapping', 'trig_epochs', 'correct_sequence', 'extra_trigger_key',
               'nbTrig_trial', 'nbTrials_train', 'correct_trials_behav', 'columns_behav', 'is_catch',
               'min_inter_bloc', 'min_inter_events', 'err', 'cmp_behav', 'cmp_behav_ref',
               'cmp_ephy_ref', 'align_block', 'expected_intervals'],
    'step03': ['visual_inspection', 'ecog_electrodes', 'thresh_noise_ratio', 'thresh_dead_ratio', 'thresh_loud_ratio', 'thresh_line_ratio',
               'bad_chunk_fraction', 'bad_chunk_sec', 'reject_eeg', 'reject_eog', 'LFfilt_eog',
               'thresh_flat', 'thresh_clip_scalp', 'thresh_dead_scalp', 'thresh_loud_scalp', 'thresh_loud_scalp_uv',
               'thresh_slow_scalp', 'thresh_noise_scalp', 'thresh_thick_eeg', 'burst_ratio_eeg',
               'scalp_bad_fraction', 'detect_ied_chans', 'reject_ied_chans', 'ied_chans_rate', 'ied_detector',
               'ied_aied_threshold', 'ied_montage'],
    'step04': ['line_freq', 'events_tsv', 'coord_frame', 'coord_space', 'ecog_electrodes'],
    'step05_A': ['line_freq', 'channel_naming', 'automatic_scoring', 'yasa_eeg', 'yasa_eog', 'yasa_emg', 'yasa_scope',
                 'thresh_reject_eeg',
                 'artefact_window', 'sleep_epoch_start', 'sleep_expert_file', 'sleep_expert_labels',
                 'sleep_night_runs', 'sleep_scoring_all_channels',
                 'psd_chans', 'psd_atlas', 'start_night', 'sleep_onset_min_sec', 'sleep_onset_max_wake_sec',
                 'sleepseeg_set'],
    'step05_B': ['line_freq', 'channel_naming', 'trig_epochs', 'trials_meta', 'freqs', 'epoch_interval',
               'baseline', 'baseline_trig', 'baseline_min', 'baseline_leak', 'baseline_mode', 'filter_order',
               'min_inter_bloc', 'reference', 'car_exclude', 'envelope_down_freq', 'baseline_dur',
               'baseline_last_wake_search_sec', 'start_night', 'sleep_onset_min_sec', 'sleep_onset_max_wake_sec',
               'check_baseline', 'sleep_scoring_set'],
    # the stages step06 judges the epochs of a night by: those of the method of cfg (step05_A wrote them all)
    'step06': ['bad_epochs_artefact_share', 'bad_epochs_robust_sd', 'bad_epochs_evoked_ratio',
               'bad_epochs_ied_share', 'bad_epochs_ied_margin', 'bad_epochs_min_artefact',
               'bad_epochs_min_ied', 'ied_detector', 'ied_montage', 'ied_janca_k1', 'ied_janca_band',
               'ied_aied_threshold', 'force_ied_epochs', 'automatic_scoring', 'sleep_scoring_method',
               'sleep_scoring_set'],
}
# A setting only a recording with a task reads: not written for a sleep night
TASK_ONLY = {'trig_epochs', 'trials_meta', 'epoch_interval', 'baseline_trig', 'baseline_min',
             'baseline_leak', 'baseline_mode', 'min_inter_bloc'}
# A setting only a recording with sleep (a night, or a task recorded during sleep: cfg.has_sleep) reads:
# not written for a task without sleep. step05_A writes the stages of every method; the one kept is
# step06's (the expert's without automatic_scoring)
NIGHT_ONLY = {'automatic_scoring', 'sleep_scoring_method', 'baseline_dur', 'baseline_last_wake_search_sec',
              'start_night', 'sleep_onset_min_sec', 'sleep_onset_max_wake_sec',
              'check_baseline', 'sleep_night_runs', 'sleep_scoring_set', 'sleepseeg_set'}

_code_hash = None   # code_fingerprint, once computed

# The folder of the configurations, beside the table
CONFIGS_DIR = 'configs'
# What complete_cfg derives from the settings, every time it runs: not settings, so not saved
DERIVED = {'has_task', 'has_sleep', 'night_baselines', 'nbTrig_train', 'datatype'}


def table_path(layout):
    """Where the tracking table of the study is: next to the derivatives it describes."""
    return str(layout.bids_root / 'derivatives' / layout.pipeline / TABLE_NAME)


def configs_dir(layout):
    """Where the configurations of the study are saved: derivatives/<pipeline>/configs/."""
    return str(layout.bids_root / 'derivatives' / layout.pipeline / CONFIGS_DIR)


def _settings(cfg):
    """The settings of a loaded configuration, in the order of the file: (written, defaults), each
    [(name, value)]. `written`: those the file sets; `defaults`: those complete_cfg added. Modules,
    functions and classes it imports are no settings, nor what complete_cfg derives (DERIVED)."""
    written = getattr(cfg, '_seegma_written', None)
    names = [n for n, v in vars(cfg).items()
             if not n.startswith('_') and n not in DERIVED
             and not isinstance(v, (types.ModuleType, types.FunctionType, type))]
    if written is None:                      # not loaded by load_config: all as written
        return [(n, getattr(cfg, n)) for n in names], []
    return ([(n, getattr(cfg, n)) for n in names if n in written],
            [(n, getattr(cfg, n)) for n in names if n not in written and n in DEFAULTS])


def _assignment(name, value):
    """`name = value` as Python reads it back; commented out, said so, when it cannot be (an object
    with no literal form, a Path...)."""
    text_value = repr(value)
    try:
        same = ast.literal_eval(text_value) == value
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        same = False
    if same:
        return f'{name} = {text_value}'
    return f'# {name} = {text_value}   # not a Python literal: to write again by hand'


def config_text(cfg):
    """The settings of `cfg`, as the body of a configuration file (no header): those the file wrote,
    then the defaults it left out."""
    written, defaults = _settings(cfg)
    lines = ['# --- the settings of the configuration file'] + [_assignment(n, v) for n, v in written]
    if defaults:
        lines += ['', '# --- left out of it: the defaults of this version of the pipeline '
                      '(functions/_cfg_defaults.py)']
        lines += [_assignment(n, v) for n, v in defaults]
    return '\n'.join(lines) + '\n'


def config_snapshot(cfg, directory):
    """Save the configuration `cfg` runs with in `directory` (configs_dir), once: its name,
    cfg_<fingerprint>.py, the first 8 characters of the SHA-256 of its settings (config_text). An
    existing file of that name holds the same settings, and is left as it is - its header says when
    it was first used. Returns the name. The CHU_IDs are written as the subjects' numbers
    (redaction.redact), in the settings and the path it was loaded from."""
    body = redact(config_text(cfg))
    name = f"cfg_{hashlib.sha256(body.encode('utf-8')).hexdigest()[:8]}.py"
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        header = (f"# The configuration of a run of the preprocessing, saved by seegma "
                  f"(functions/tracking.py).\n"
                  f"# To run again with it: copy it to preprocessing/cfg.py, or run the steps with "
                  f"--config {name}.\n"
                  f"# Loaded from: {redact(str(getattr(cfg, '__file__', '?')))}\n"
                  f"# First used: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, by {code_version()}\n\n")
        os.makedirs(directory, exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as file:
            file.write(header + body)
        os.replace(tmp, path)
    return name


def prefix(step):
    """'s03' for 'step03': the prefix of the columns of that step ('s05a' for step05_A, 's05' for
    step05_B: PREFIXES)."""
    return PREFIXES.get(step, 's' + step[len('step'):])


def code_version():
    """The code that ran: 'seegma 0.1.0 @ 704175a', '+dirty' when it had uncommitted changes, the
    commit left out when the pipeline is not in a git repository (`seegma.version.code_version`; the
    pipeline and the library are one checkout)."""
    from seegma.version import code_version as library_code_version
    return library_code_version()


def code_fingerprint():
    """A short hash of the Python code the outputs of a step are computed with - every .py of the
    seegma library and of preprocessing/functions/, their content, whatever the line endings -: what
    a set of step05_B compares, so that it is written again unless that code changed. A commit of the
    docs or the tests, or an uncommitted change outside the code, leaves it as it is, where
    code_version (the commit, +dirty) would change; a change of a comment in a .py changes it.

    >>> code_fingerprint() == code_fingerprint() and len(code_fingerprint()) == 12
    True
    """
    global _code_hash
    if _code_hash is None:
        import hashlib
        import seegma
        digest = hashlib.sha1()
        for root in (os.path.dirname(os.path.abspath(seegma.__file__)), os.path.dirname(os.path.abspath(__file__))):
            files = sorted(os.path.relpath(os.path.join(folder, name), root)
                           for folder, _, names in os.walk(root) for name in names if name.endswith('.py'))
            for relative in files:
                digest.update(relative.replace(os.sep, '/').encode('utf-8') + b'\0')
                with open(os.path.join(root, relative), 'rb') as f:
                    digest.update(f.read().replace(b'\r\n', b'\n') + b'\0')
        _code_hash = digest.hexdigest()[:12]
    return _code_hash


def text(value):
    """A value as the table writes it: a list of names or numbers joined by ';' ('a01;a02', 'none'
    when empty), anything else as Python writes it ((-1, 2), [[(1, 6)]], {'eog': ['*eog*']}), a text
    as it is."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        return value
    if isinstance(value, (list, set)) and all(isinstance(v, (str, int, np.integer))
                                                    and not isinstance(v, bool) for v in value):
        items = sorted(value) if isinstance(value, set) else value
        return ';'.join(str(v) for v in items) if items else 'none'
    return repr(value)


def step_params(cfg, step):
    """The settings of cfg.py `step` depends on, as {column: text}. A setting the cfg does not hold
    is written as None; one only a task reads is left out for a recording without a task, one only
    a sleep recording reads for a task not recorded during sleep (cfg.has_sleep)."""
    names = [n for n in STEP_PARAMS[step]
             if n not in (TASK_ONLY if not cfg.has_task else NIGHT_ONLY if not cfg.has_sleep else ())]
    return {f'{prefix(step)}_{n}': repr(getattr(cfg, n, None)) for n in names}


def _read(path):
    if not os.path.isfile(path):
        return pd.DataFrame(columns=COMMON)
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)


def _columns_order(columns):
    """The common columns first, then those of each step in the order of the steps (date and code
    first in each), the others last."""
    def rank(col):
        if col in COMMON:
            return (0, COMMON.index(col), '')
        for i, step in enumerate(STEPS):
            p = prefix(step) + '_'
            if col.startswith(p):
                sub = {'date': 0, 'code': 1, 'cfg': 2}.get(col[len(p):], 3)
                return (i + 1, sub, '')
        return (len(STEPS) + 1, 0, col)
    return sorted(columns, key=rank)


def update_table(table, key, common, step, values, date, code, config=''):
    """The table with what `step` did on the run `key` ({column: text} for KEY), per the rule of the
    module docstring. `common`: the other columns of COMMON. `values`: {column: text}, every column
    of the step but its date, code and configuration. Those three are a stamp: updated when the rest
    is the same, never a reason for a new row - a setting that changes no result (a path, a display)
    changes the configuration file, not the preprocessing. Returns (table, what was done: 'new',
    'filled', 'same' or 'version')."""
    p = prefix(step) + '_'
    stamp = {p + 'date': date, p + 'code': code, p + 'cfg': config}
    for col in list(values) + list(stamp) + list(common) + list(key):
        if col not in table.columns:
            table[col] = ''
    match = np.ones(len(table), bool)
    for col, value in key.items():
        match &= (table[col] == value).to_numpy()
    rows = table.index[match]
    if not len(rows):
        row = {**key, **common, **values, **stamp}
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True).fillna('')
        return table, 'new'
    last = rows[-1]
    own = [c for c in table.columns if c.startswith(p) and c not in stamp]
    if table.at[last, p + 'date'] == '':
        what = 'filled'
    elif all(table.at[last, c] == values.get(c, '') for c in own):
        for col, value in {**common, **stamp}.items():
            table.at[last, col] = value
        return table, 'same'
    else:
        what = 'version'
    if what == 'version':
        later = tuple(prefix(s) + '_' for s in STEPS[STEPS.index(step):])
        row = {c: ('' if c.startswith(later) else table.at[last, c]) for c in table.columns}
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True).fillna('')
        last = table.index[-1]
    for col in own:
        table.at[last, col] = ''                # a column the step no longer writes
    for col, value in {**common, **values, **stamp}.items():
        table.at[last, col] = value
    return table, what


def _said_by(settings):
    """{column: value} of the settings of step06 a line of the bad epochs file says."""
    said = {f's06_{name}': value for name, value in re.findall(r'\b(bad_epochs_\w+)=([^,\s]+)', settings)}
    for column, pattern in (('s06_ied_detector', r'\bied=(\w+)'), ('s06_ied_aied_threshold', r'P\(IED\) > ([\d.]+)'),
                            ('s06_ied_janca_k1', r'\(k1 ([\d.]+)'), ('s06_ied_montage', r'montage (\w+)')):
        found = re.search(pattern, settings)
        if found:
            said[column] = found.group(1)
    return said


def _same_setting(one, other):
    """Whether two settings are the same, one as the table writes it, the other as a line does: 0.5 and
    0.50, 'car' and car."""
    one, other = str(one).strip('\'"'), str(other).strip('\'"')
    try:
        return float(one) == float(other)
    except ValueError:
        return one == other


def decision_row(table, key, values, settings):
    """The last row of the run `key` of a decision of step06: its number and epochs rejected (`values`),
    no setting its line of the bad epochs file (`settings`) says otherwise. None when there is none, or
    rows that differ: a number could stand for several settings before 2026-11, and nothing is better
    than the settings of another decision."""
    columns = ('s06_decision', 's06_n_rejected', 's06_code')
    if not set(columns) | set(key) <= set(table.columns):
        return None
    rows = table[table['s06_code'] != '']
    for column, value in {**key, **{c: values[c] for c in columns[:2]}}.items():
        rows = rows[rows[column] == value]
    for column, value in _said_by(settings).items():
        if column in rows:
            rows = rows[rows[column].map(lambda v: _same_setting(v, value))]
    own = [c for c in rows.columns if c.startswith('s06_') and c not in ('s06_date', 's06_code', 's06_cfg')]
    if rows.empty or len(rows[own].drop_duplicates()) > 1:
        return None
    return rows.iloc[-1]


def restored_values(table, key, values, settings):
    """(values, code, configuration) of a decision of step06 restored, as update_table takes them: those
    of its row (decision_row), what its table says now (`values`) over them; `values` alone, no code nor
    configuration, when it has none."""
    row = decision_row(table, key, values, settings)
    if row is None:
        return values, '', ''
    stamp = ('s06_date', 's06_code', 's06_cfg')
    copied = {c: row[c] for c in row.index if c.startswith('s06_') and c not in stamp}
    return {**copied, **values}, row['s06_code'], row.get('s06_cfg', '')


def track_run(log_path, path, step, key, common, values, config='', restored=None):
    """Record in the table at `path` what `step` did on one run, and log it - `config`: the name of
    the configuration it ran with (config_snapshot). `restored`: the line of the bad epochs file of a
    decision of step06 restored, whose row is copied (restored_values), not `config`. Never raises: a
    table that cannot be read or written is reported in the log, and the step goes on."""
    logger = setup_logger('functions - track_run', log_path)
    # every text through redaction: a file name read from the preproc table (s02_behav_file) may hold
    # the CHU_ID
    key = {c: redact(text(v)) for c, v in key.items()}
    common = {c: redact(text(v)) for c, v in common.items()}
    values = {c: redact(text(v)) for c, v in values.items()}
    try:
        table = _read(path)
        code = code_version()
        if restored is not None:
            values, code, config = restored_values(table, key, values, restored)
            if not code:
                logger.warning(f"Tracking table: no row can be told to be that of decision {values['s06_decision']}: "
                               f'its settings left empty, they are in its files')
        table, what = update_table(table, key, common, step, values,
                                   datetime.now().strftime('%Y-%m-%d %H:%M:%S'), code, config)
        table = table[_columns_order(table.columns)]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + '.tmp'
        table.to_csv(tmp, sep='\t', index=False)
        os.replace(tmp, path)       # never a half-written table
    except Exception as error:      # bookkeeping: never the reason a step fails
        if os.path.isfile(path + '.tmp'):
            os.remove(path + '.tmp')
        logger.warning(f'Tracking table {path} not updated ({type(error).__name__}: {error}) - '
                       f'is it open in Excel? What {step} did is in this log only')
        return
    logger.info({'new': f'Tracking table: first row of this run in {path}',
                 'filled': f'Tracking table: {step} added to the current row of this run in {path}',
                 'same': f'Tracking table: {step} identical to its last row, date updated in {path}',
                 'version': f'Tracking table: {step} differs from the last row of this run - new '
                            f'row in {path} (the steps after it to run again)'}[what], extra={'to_console': what == 'version'})


# ======================================================================
# What each step found or decided, read from the files it wrote
# ======================================================================

def _nonempty(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


def step01_results(paths, dropped):
    """The EDF copy, the channels left out, the period kept, the samples repaired."""
    out = {'s01_edf': os.path.basename(paths['edf']), 's01_channels_dropped': list(dropped)}
    if os.path.isfile(paths['crop']):
        crop = pd.read_csv(paths['crop']).iloc[0]
        out['s01_crop'] = ('whole' if crop['mode'] != 'period' else
                           f"{float(crop['onset']):.2f}-{float(crop['onset']) + float(crop['duration']):.2f} s")
    else:
        out['s01_crop'] = 'whole'
    for name, key in (('nans', 'nan'), ('extremes', 'extreme')):
        report = pd.read_csv(paths[name]) if _nonempty(paths[name]) else pd.DataFrame()
        if len(report) and 'n_samples' in report:
            out[f's01_{key}_samples'] = int(report['n_samples'].sum())
            out[f's01_{key}_channels'] = sorted(report['Channel'].astype(str).unique())
        else:
            out[f's01_{key}_samples'] = 0
            out[f's01_{key}_channels'] = []
    return out


def step02_results(paths, events, n_pending):
    """The triggers found, the trials kept, the corrections applied (name@time) and left to decide."""
    def at(rows):
        return [f'{n}@{t:.3f}s' for n, t in zip(rows['name'], rows['time_s'].astype(float))]
    status = events['trial_status'] if 'trial_status' in events else pd.Series(dtype=str)
    trials = events.loc[events.get('behav_trial', pd.Series(0, index=events.index)) > 0, 'behav_trial'] \
        if 'behav_trial' in events else pd.Series(dtype=int)
    return {
        's02_behav_file': os.path.basename(paths['behav']),
        's02_n_events': len(events),
        's02_n_good_trials': int(pd.Series(trials).nunique()),
        's02_n_unmatched': int((status == 'unmatched').sum()),
        's02_triggers_added': at(events[events['correction'] == 'added']),
        's02_triggers_removed': at(events[events['correction'] == 'removed']),
        's02_corrections_pending': int(n_pending),
        's02_intervals': _intervals(paths.get('trigger_intervals')),
    }


def _intervals(path):
    """The intervals step02 checked (cfg.expected_intervals), as 'stim_start->stim_end 1.881 s
    (2 expected)'; 'none' when none was."""
    if not path or not _nonempty(path):
        return []
    table = pd.read_csv(path, sep='\t')
    return [f"{r['first']}->{r['second']} "
            + (f"{r['median_s']:.3f} s ({r['expected_s']:g} expected)" if r['n_pairs'] else 'not found')
            for _, r in table.iterrows()]


def _bad_lines(path):
    """The (method, channels) of each line of a bad-channels file of step03."""
    lines = []
    if os.path.isfile(path):
        with open(path) as file:
            for line in file:
                if 'channels removed: ' not in line:
                    continue
                method = re.search(r'method: (\S+)', line)
                try:
                    chans = ast.literal_eval(line.split('channels removed: ')[1].strip())
                except (ValueError, SyntaxError):
                    continue
                lines.append((method.group(1) if method else '', list(chans)))
    return lines


def step03_results(paths):
    """The bad channels: those kept in the end and how they were decided, those the automatic
    rejection proposed, with why."""
    lines = _bad_lines(paths['bad_channels'])
    method, bads = lines[-1] if lines else ('', [])
    auto = [chans for m, chans in lines if m == 'auto']
    out = {'s03_method': method, 's03_n_bad': len(bads), 's03_bad_channels': bads,
           's03_auto_bad_channels': auto[-1] if auto else []}
    if os.path.isfile(paths['bad_channels_tsv']):
        table = pd.read_csv(paths['bad_channels_tsv'], sep='\t', keep_default_na=False)
        auto = table[table['proposed'].astype(str) == 'True']
        out['s03_auto_reasons'] = [f'{c} ({r})' for c, r in zip(auto['channel'], auto['reason'])]
    return out


def step04_results(paths):
    """The BIDS run written, and the channels it marks bad."""
    tsv = paths['ieeg'].copy().update(suffix='channels', extension='.tsv').fpath
    out = {'s04_bids_file': paths['ieeg'].basename}
    if os.path.isfile(tsv):
        channels = pd.read_csv(tsv, sep='\t')
        out['s04_bad_channels'] = sorted(channels.loc[channels['status'] == 'bad', 'name'])
    return out


def step05_A_results(summary):
    """What the scoring of the night found (functions/sleep_scoring.score_session): the set written
    (s05a_set) and the one its SleepSEEG comes from (s05a_sleepseeg_from: itself when scored), the bipolar
    channels SleepSEEG used, the channels YASA read, the methods scored and the epochs of each stage
    by each (s05a_stages_<method>), the artefacts of the scalp EEG, the agreement of the two methods."""
    return {f's05a_{name}': value for name, value in summary.items()}


def step05_B_results(excluded, bands, n_epochs=None, events_id=None, baselines=None, n_edge=0,
                   n_no_baseline=None, night_baselines=None, epochs_set=None, night_set=None, stages=None,
                   montage=None):
    """The channels left out for the session, the bands, and for a task the epochs and the baseline
    of each band as resolved; with cfg.baseline_trig, the events left out for want of its event in
    their trial (`n_no_baseline`). Without a task, `night_baselines` ['01: period run 01 120-420 s',
    ...]: the baselines of the night, numbered as in their files, and `night_set`: the number of the
    set of the night written. With a task, `epochs_set`: the number of the set of epochs written.
    `montage` (seegma.preprocess.referencing.Montage): the reference of each type of contact, and the
    contacts left out of the mean of a common average (cfg.car_exclude, as applied: only those that
    are good contacts of the recording)."""
    out = {'s05_channels_excluded': list(excluded), 's05_bands': list(bands)}
    if montage is not None:
        out['s05_montage'] = ';'.join(f'{kind} {mode}' for kind, mode in montage.modes.items()) or 'none'
        out['s05_car_left_out'] = [ch for left in montage.left_out.values() for ch in left]
    if epochs_set is not None:
        out['s05_epochs_set'] = epochs_set
    if stages is not None:
        out['s05_stages'] = list(stages)
    if night_set is not None:
        out['s05_night_set'] = night_set
    if night_baselines is not None:
        out['s05_baselines'] = list(night_baselines)
    if n_epochs is not None:
        out.update({'s05_n_epochs': n_epochs, 's05_events': events_id,
                    's05_n_events_at_edges': int(n_edge),
                    's05_baselines': [f'{b}: {w}' for b, w in (baselines or {}).items()]})
    if n_no_baseline is not None:
        out['s05_n_events_no_baseline'] = int(n_no_baseline)
    return out


def step06_results(metadata, proposed, rejected, number=None):
    """The epochs proposed and rejected, the trials rejected (their index among the epochs when
    the `metadata` of the epochs has no trial), and the number of the decision (its files). For a
    night, `metadata` is the table of its 30 s epochs (night_quality.night_epochs): the epochs
    rejected per stage too ('N2 12/350'), and how many were of a stage not judged."""
    rejected = np.asarray(rejected, bool)
    trials = (metadata['trial'].to_numpy() if metadata is not None and 'trial' in metadata
              else np.arange(len(rejected)))
    out = {'s06_decision': number, 's06_n_epochs': len(rejected), 's06_n_proposed': int(np.sum(proposed)),
           's06_n_rejected': int(np.sum(rejected)),
           's06_rejected_trials': [int(t) for t in np.asarray(trials)[rejected]]}
    if metadata is not None and 'stage' in metadata:
        stages = metadata['stage'].astype(str).to_numpy()
        out['s06_rejected_by_stage'] = [f'{s} {int(rejected[stages == s].sum())}/{int((stages == s).sum())}'
                                        for s in pd.unique(stages)]
    if metadata is not None and 'judged' in metadata:
        out['s06_n_not_judged'] = int((~metadata['judged'].to_numpy(bool)).sum())
    return out
