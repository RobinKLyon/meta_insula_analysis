"""Where everything of a run is: the preproc table, the sessions and runs it lists, the paths of
the source, of the EDF copy, of the BIDS dataset and of the derivatives - and the names derived from
the settings (the trigger tag, the band label) that go into them.

Pipeline bookkeeping: nothing here belongs in the library. The functions read no configuration: the
settings every path depends on travel together as a Layout, which the step script builds once from
its cfg (`layout = func.Layout.from_cfg(cfg)`) and passes on.
"""
from dataclasses import dataclass

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from seegma.io.tables import read_edited_csv
from seegma.io.epochs import find_sleep_stages
from seegma.io.formats import source_recordings, supported_formats
from ._cfg_defaults import run_key
from .electrode_matching import names_table_path

__all__ = ['Layout', 'subject_number', 'subject_label', 'recording_key', 'table_columns', 'load_patient_info', 'selected_sessions', 'sessions_of', 'table_runs',
           'get_session_runs', 'folder_recordings', 'session_folder_recordings', 'OVERLAP_TOLERANCE_SEC',
           'SESSION_RUNS_COLUMNS', 'recording_span',
           'time_ordered_runs', 'session_runs_path', 'read_session_runs', 'write_session_runs', 'natural_key',
           'get_bids_paths', 'create_bids_folders', 'BEHAV_BLOCKS_DIR', 'concatenated_behav_name',
           'get_behaviour_paths', 'get_sub_session_paths', 'SLEEP_PIPELINE', 'sleep_scoring_paths', 'sleep_set_paths',
           'anat_log_path', 'get_anat_paths', 'band_label']


@dataclass(frozen=True)
class Layout:
    """Where a study's files are and how its runs are named: the settings of cfg.py that every path
    of a run depends on.

    data_path    the recordings, one folder per subject (<data_path>/<CHU_ID>/ses-XX/): only read,
                 never written to (a read-only drive, a folder other studies read too)
    dest_dir     everything the steps write: <dest_dir>/sub-XX/ (subject_dir: the EDF copies of
                 step01, one folder per session, and the electrode names decided), and
                 <dest_dir>/<study>_bids/ with its derivatives/<pipeline>/ - the subject named by
                 its number (subject_label), never by its CHU_ID (redaction.py)
    study        the name of the BIDS dataset, shared by the tasks of a study (each its own cfg.py)
    task, acq, datatype   the BIDS entities of every file name
    pipeline     the name of the derivatives folder
    trig_epochs  the triggers epoched on, whose tag goes into the events and epochs file names
    preproc_table  the preproc table: every CHU_ID it holds is registered for redaction once a step
                 lists runs (functions/anonymity.py), the subjects it does not process included
    sleep_scoring_set  cfg.sleep_scoring_set: the set of the sleep stages of step05_A that step05_B and
                 step06 read ('02'), None the last complete one (sleep_scoring_paths)
    """
    data_path: str
    dest_dir: str
    task: str
    acq: str
    datatype: str
    pipeline: str
    study: str
    trig_epochs: object = ()
    preproc_table: str = ''
    sleep_scoring_set: object = None

    @property
    def bids_root(self):
        """The BIDS dataset of the study: <dest_dir>/<study>_bids."""
        return Path(self.dest_dir) / f'{self.study}_bids'

    def subject_dir(self, label):
        """What step01 writes for a subject before the BIDS dataset: <dest_dir>/sub-XX/ (`label`:
        subject_label)."""
        return os.path.join(self.dest_dir, label)

    def copies_dir(self, label, ses):
        """The EDF copies of a session, written by step01: <dest_dir>/sub-XX/ses-XX/."""
        return os.path.join(self.subject_dir(label), f'ses-{str(int(ses)).zfill(2)}')

    @classmethod
    def from_cfg(cls, cfg):
        """The layout of the configuration a step loaded (func.load_config)."""
        return cls(data_path=cfg.data_path, dest_dir=cfg.dest_dir, task=cfg.task, acq=cfg.acq,
                   datatype=cfg.datatype, pipeline=cfg.pipeline, study=cfg.study,
                   trig_epochs=cfg.trig_epochs, preproc_table=getattr(cfg, 'preproc_table', '') or '',
                   sleep_scoring_set=getattr(cfg, 'sleep_scoring_set', None))


def subject_number(patients_info, sub):
    """The number of the subject `sub` (its CHU_ID) in the BIDS dataset, '12': the patient_number of
    the preproc table, on two digits."""
    return str(patients_info['patient_number'].loc[patients_info['CHU_ID'] == sub].to_numpy()[0]).zfill(2)


def subject_label(patients_info, sub):
    """'sub-12': how every output names the subject `sub` (its CHU_ID) - its number, never its CHU_ID."""
    return f'sub-{subject_number(patients_info, sub)}'


def table_columns(table):
    """The preproc table with its column names as the steps read them: a header marked optional in
    the template ('run (optional)') named without the mark ('run')."""
    return table.rename(columns=lambda c: re.sub(r'\s*\(optional\)\s*$', '', str(c)).strip())


def selected_sessions(sessions):
    """The sessions a value of cfg.include / cfg.exclude names, as a list: one session (1), several
    ([1, 2]), or every session of the subject (None, [] - an empty list here).

    >>> selected_sessions(1), selected_sessions([1, 2]), selected_sessions(None), selected_sessions([])
    ([1], [1, 2], [], [])
    """
    if sessions is None or (not isinstance(sessions, (str, int, float)) and len(sessions) == 0):
        return []
    return [sessions] if isinstance(sessions, (str, int, float)) else list(sessions)


def _selection_mask(patients_info, mapping):
    """The rows of the preproc table `mapping` (cfg.include or cfg.exclude) names: a subject with
    every session, or with the sessions listed (selected_sessions)."""
    masks = []
    for key, ses in mapping.items():
        cond = patients_info['CHU_ID'] == key
        sessions = selected_sessions(ses)
        if sessions:
            cond = cond & patients_info['session'].isin(sessions)
        masks.append(cond)
    return pd.concat(masks, axis=1).any(axis=1)


def load_patient_info(preproc_table, include=None, exclude=None):
    """Read the preproc table and keep the subjects / sessions `include` selects, or those `exclude`
    does not (cfg.preproc_table, cfg.include, cfg.exclude). Both map CHU_ID -> sessions, an empty
    value meaning every session of that subject; `include` wins when both are given.

    Logs to the CONSOLE only: this runs once, before any subject is known, so there is no run log to
    write to yet - and writing a file here is what used to leave a stray .log next to the scripts.
    """
    logger = setup_logger('main - load_patient_info.py')
    try:
        patients_info = table_columns(read_edited_csv(preproc_table, header=0))  # ',' - or ';' once saved by Excel
        logger.info(f'File {preproc_table} loaded successfully', extra={'to_console': False})
    except Exception as e:
        logger.error(f'Failed to open file {preproc_table}: {e}')
        raise ValueError(f'Failed to open file {preproc_table}: {e}')
    if include:
        logger.info(f'Selecting subjects / sessions {include} according to cfg.py')
        final_mask = _selection_mask(patients_info, include)
    elif exclude:
        logger.info(f'Excluding subjects / sessions {exclude} according to cfg.py')
        final_mask = ~_selection_mask(patients_info, exclude)

    else:
        logger.info(f'Including all subjects and sessions from {preproc_table}')
        final_mask = pd.Series(True, index=patients_info.index)

    return patients_info.loc[final_mask]


def _trig_tag(trig_epochs):
    """Filename-safe tag built from cfg.trig_epochs (which may be a str, a list, or a list of lists).

    >>> _trig_tag([['stim', 'resp'], 'cue']), _trig_tag([])
    ('stim-resp-cue', 'all')
    """
    flat = []
    def _flatten(x):
        if isinstance(x, (list, tuple)):
            for i in x:
                _flatten(i)
        elif x:
            flat.append(str(x))
    _flatten(trig_epochs)
    return '-'.join(flat) if flat else 'all'


def sessions_of(patients_info, sub):
    """The sessions of a subject in the preproc table, each once, in the order of the table - a
    session may take several rows, one per run (table_runs)."""
    return list(pd.unique(patients_info.loc[patients_info['CHU_ID'] == sub, 'session']))


def _cell(value):
    """A cell of the preproc table as a string, '' when empty."""
    text = str(value).strip()
    return '' if text.lower() in ('', 'nan', 'none') else text


def table_runs(rows):
    """The (data_file, run) the rows of ONE session of the preproc table name; [] when they leave the
    recordings to be found in the session folder (one row, ieeg_file empty).

    One row     its ieeg_file, run = its `run` cell, else 01.
    Several     one run per row - each in a recording of its own, with a behavioural file of its own
    rows        (behav_file): every row names its ieeg_file, run = its `run` cell, else its rank
                among the rows (01, 02...). The run column may be absent, or filled on every row.

    Raises ValueError for several rows one of which has no ieeg_file, a run column filled on some of
    them only, a run that is not a whole number, or one run given twice.
    """
    files = [_cell(v) for v in rows['ieeg_file']]
    given = [_cell(v) for v in rows['run']] if 'run' in rows.columns else [''] * len(files)
    if len(files) == 1:
        return [(files[0], run_key(given[0] or 1))] if files[0] else []
    if not all(files):
        raise ValueError(f'{len(files)} rows for this session, and some with no ieeg_file: when a '
                         f'session takes several rows (one per run), each names its recording')
    if any(given) and not all(given):
        raise ValueError('the run column is filled on some rows of this session only: fill it on every '
                         'row, or on none to number the runs in row order')
    runs = [run_key(g) for g in given] if all(given) else [str(i + 1).zfill(2) for i in range(len(files))]
    doubled = sorted({r for r in runs if runs.count(r) > 1})
    if doubled:
        raise ValueError(f'run(s) {doubled} given to several rows of this session')
    return list(zip(files, runs))


def _session_rows(patients_info, sub, session):
    return patients_info[(patients_info['CHU_ID'] == sub) & (patients_info['session'] == session)]


def get_session_runs(patients_info, sub, session, layout):
    """Return the list of (data_file, run) to process for this (sub, session), in the order of time.

    Decided from the preproc table, not from the acquisition site:
    - SEVERAL ROWS          : one run per row, each its own recording (ieeg_file) and behavioural
                              file (behav_file) - the runs of one task (a psychometric while awake,
                              then a nap); run = the run column, else the rank of the row
                              (table_runs);
    - 'ieeg_file' FILLED IN : that single recording, run = the run column, else 01;
    - 'ieeg_file' EMPTY     : every recording of a format this pipeline reads, found in the session
                              folder (folder_recordings), run = its rank in the ORDER OF TIME - the
                              start date of each, read from its header. A sleep night is recorded as
                              several files, and listing them one by one in the table would be
                              busywork - so the table leaves the cell empty and they are enumerated
                              here, each becoming its own BIDS run.

    The runs of a session are scored, and analysed, as one sequence: run 02 must come after run 01.
    The table's numbering is therefore only CHECKED against the start of the recordings, and refused
    when it does not follow it (time_ordered_runs); the folder's is made from it. Once numbered, the
    runs of a session are written down (session_runs_path, <session>_runs.tsv), and read back by the
    steps after: a recording added to the folder later, which would renumber the others - and so
    mix up the files every step names after the run - stops the session instead.

    The CHU_ID of the subject and the names of the recordings of the session are registered for
    redaction (functions/anonymity.py), and the outputs an earlier version of the pipeline named
    after them are renamed, once.

    Steps iterate over this list and call get_sub_session_paths() once per run.
    """
    from .anonymity import before_session, after_session   # here: anonymity reads this module
    before_session(patients_info, sub, session, layout)
    runs = _session_runs(patients_info, sub, session, layout)
    after_session(patients_info, sub, session, runs, layout)
    return runs


def recording_key(data_file):
    """What <session>_runs.tsv writes of a recording in place of its name, which may hold the CHU_ID
    or the date: 12 characters of the SHA-1 of the name, the same for the same name.

    >>> recording_key('night_1.TRC')
    '262b4ebd9795'
    """
    import hashlib
    return hashlib.sha1(str(data_file).encode('utf-8')).hexdigest()[:12]


def _session_runs(patients_info, sub, session, layout):
    """The runs of get_session_runs, numbered and checked."""
    logger = setup_logger('main - get_session_runs')
    ses = str(int(session)).zfill(2)
    rows = _session_rows(patients_info, sub, session)
    try:
        listed = table_runs(rows)
    except ValueError as error:
        logger.error(f'{sub} ses-{ses} in the preproc table: {error}')
        raise ValueError(f'{sub} ses-{ses} in the preproc table: {error}') from error
    if not listed:
        listed = folder_recordings(sub, ses, layout)
        from_folder = True
    else:
        from_folder = False
    if len(listed) == 1:
        return listed                   # one run: nothing to order
    where = f'{sub} ses-{ses}'
    path = session_runs_path(patients_info, sub, session, layout)
    recorded = read_session_runs(path)      # the recordings by their key (recording_key), not their name
    if recorded is not None:
        named = {recording_key(f): f for f, _ in listed}
        same = (sorted(recorded) == sorted((recording_key(f), run) for f, run in listed) if not from_folder
                else sorted(k for k, _ in recorded) == sorted(named))
        if same:
            return [(named[k], run) for k, run in recorded] if from_folder else listed
        if from_folder:
            known, now = {k for k, _ in recorded}, set(named)
            message = (f'{where}: the recordings of its folder are no longer those whose runs were '
                       f'numbered ({path})'
                       + (f' - added: {sorted(named[k] for k in now - known)}' if now - known else '')
                       + (f' - gone: {len(known - now)} recording(s)' if known - now else '')
                       + '. The run numbers name the files of every step, and numbering them again '
                         'may give a run the number of another. If the change is wanted, delete '
                         f'{os.path.basename(path)}, and the outputs of the runs whose number '
                         'changes, then run step01 again.')
            logger.error(message)
            raise ValueError(message)
        logger.info(f'{where}: the runs the preproc table gives have changed since {path}: '
                    f'checked again')
    data_path = os.path.join(layout.data_path, sub, f'ses-{ses}')
    spans = {f: recording_span(os.path.join(data_path, f)) for f in dict.fromkeys(f for f, _ in listed)}
    runs = time_ordered_runs(listed, spans, renumber=from_folder, where=where)
    # copies named after their recording, by a step01 from before the runs followed the time (and
    # before the outputs were named by the run: functions/anonymity.py renames them once numbered)
    copied = [f for f, _ in listed
              if _has_step01_copy(layout.copies_dir(subject_label(patients_info, sub), ses), f)]
    if from_folder and runs != listed and copied:
        # a session numbered by the names of its files, before the runs followed the time: its
        # outputs carry those numbers, which the time would now give to other recordings
        message = (f'{where}: the order of time numbers its runs otherwise than the names of the files '
                   f'did when step01 copied {copied}: '
                   + ', '.join(f'{f} run-{old} -> run-{dict(runs)[f]}' for f, old in listed
                               if dict(runs)[f] != old)
                   + '. Delete the EDF copies and the outputs of the session, then run step01 again.')
        logger.error(message)
        raise ValueError(message)
    dated = all(start is not None for start, _ in spans.values())
    numbered_by = 'table' if not from_folder else 'start' if dated else 'name'
    write_session_runs(path, runs, spans, numbered_by)
    logger.info(f'{where}: {len(runs)} runs (numbered by: {numbered_by}'
                + ('' if dated else ', not checked against the time') + '): '
                + ', '.join(f'{f} -> run-{run}' for f, run in runs) + f' - written to {path}')
    return runs


def _has_step01_copy(copies_dir, data_file):
    """Whether step01 has copied `data_file` into `copies_dir` (Layout.copies_dir;
    get_sub_session_paths names the copy)."""
    stem = os.path.splitext(data_file)[0]
    return any(os.path.isfile(os.path.join(copies_dir, stem + end)) for end in ('.edf', '_step01.edf')
               if not (end == '.edf' and data_file.lower().endswith('.edf')))


def session_folder_recordings(data_path, logger=None):
    """The recordings of the session folder `data_path`, in the natural order of their names
    (natural_key: night_2 before night_10): its files of a supported format, and the runs of each
    folder of a format recording folders (a Neuralynx folder: <folder>_seg-01..., seegma.io.formats.
    source_recordings). The EDF copies an earlier step01 wrote there are left out."""
    found = sorted(source_recordings(data_path), key=natural_key)
    # step01 writes its EDF copies in <dest_dir>/sub-XX/ses-XX/ (Layout.copies_dir); before, it
    # wrote them NEXT TO the recordings, and .edf being itself a supported source format, a copy left
    # there would be taken as a recording of its own. A copy is recognised by its name:
    # '<source stem>.edf' beside '<source stem>.<ext>' (or beside the run '<folder>_seg-01' of a
    # folder), or '<stem>_step01.edf' when the source was already an EDF (see get_sub_session_paths).
    stems = {os.path.splitext(f)[0] for f in found
             if os.path.splitext(f)[1].lower() != '.edf'}
    copies = [f for f in found if f.lower().endswith('.edf')
              and (f.endswith('_step01.edf') or os.path.splitext(f)[0] in stems)]
    if copies and logger is not None:
        logger.warning(f'Ignoring {len(copies)} step01 EDF copies beside the recordings in {data_path}: '
                       f'{copies}. step01 keeps its copies in <dest_dir>/sub-XX/ses-XX/: move them there '
                       f'(the next step renames them after their run), or step01 '
                       f'copies the recordings again.')
    return [f for f in found if f not in copies]


def folder_recordings(sub, ses, layout):
    """The recordings of a session folder (session_folder_recordings), numbered in that order for
    now ('01', '02'...): the (data_file, run) of a session whose ieeg_file is empty in the preproc
    table, before time_ordered_runs numbers them by their start."""
    logger = setup_logger('main - get_session_runs')
    data_path = os.path.join(layout.data_path, sub, f'ses-{ses}')
    if not os.path.isdir(data_path):
        logger.error(f"No 'ieeg_file' in the preproc table for {sub} ses-{ses}, and no folder "
                     f'{data_path} to enumerate: check the session number in the table')
        raise ValueError(f"No 'ieeg_file' for {sub} ses-{ses} and no folder {data_path}")
    found = session_folder_recordings(data_path, logger)
    if not found:
        logger.error(f"No 'ieeg_file' in the preproc table for {sub} ses-{ses}, and no recording of "
                     f'a supported format {supported_formats()} in {data_path}')
        raise ValueError(f"No 'ieeg_file' for {sub} ses-{ses} and nothing readable in {data_path}")
    logger.info(f"No 'ieeg_file' in the preproc table for {sub} ses-{ses}: taking the "
                f'{len(found)} recordings of {data_path} as runs: {found}')
    return [(f, str(i + 1).zfill(2)) for i, f in enumerate(found)]


# ======================================================================
# The order of the runs of a session
# ======================================================================

# Two recordings of a session may overlap by this much (s) before it is an error: the clock of a
# header is given to the second
OVERLAP_TOLERANCE_SEC = 1.0
SESSION_RUNS_COLUMNS = ['run', 'recording', 'start', 'duration_s', 'numbered_by']


def recording_span(filepath):
    """(start, duration in s) of a recording, from its header (no signal read); start None when the
    header carries no date (a format mne reads without one: seegma.io.formats)."""
    from seegma.io.formats import parse_source_header
    header = parse_source_header(filepath)
    durations = np.asarray(header['n_samples_per_ch'], dtype=float) / np.asarray(header['sfreq_per_ch'],
                                                                                dtype=float)
    start = header['meas_date'] if header.get('meas_date_known', True) else None
    if start is not None and start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return start, float(durations.max())


def time_ordered_runs(listed, spans, renumber, where=''):
    """The (data_file, run) of a session in the order of time, checked.

    `listed`: its (data_file, run), `spans`: {data_file: (start, duration_s)} (recording_span).
    renumber=True (the recordings of a folder): numbered '01', '02'... by their start, the natural
    order of their names (the order of `listed`) kept between those starting together. False (the
    preproc table numbers them): their numbers kept, and a ValueError when they do not follow the
    start of the recordings. A recording without a date leaves the order of `listed`, saying so.
    Two recordings overlapping (one starting before the end of the other, by more than
    OVERLAP_TOLERANCE_SEC) are refused either way: the same signal twice, or a wrong file. Two runs
    cut out of ONE recording (two rows naming it) share its span, and are not compared.

    >>> from datetime import datetime, timezone
    >>> t = lambda h: datetime(2025, 9, 8, h, tzinfo=timezone.utc)
    >>> time_ordered_runs([('a.TRC', '01'), ('b.TRC', '02')],
    ...                   {'a.TRC': (t(23), 3600.0), 'b.TRC': (t(21), 3600.0)}, renumber=True)
    [('b.TRC', '01'), ('a.TRC', '02')]
    """
    logger = setup_logger('main - get_session_runs')
    undated = [f for f in spans if spans[f][0] is None]
    if undated:
        logger.warning(f'{where}: no start date in the header of {undated}: the runs keep the order '
                       + ('of the names of the files' if renumber else 'the preproc table gives them')
                       + ', which is not checked against the time')
        return [(f, str(i + 1).zfill(2)) for i, (f, _) in enumerate(listed)] if renumber else list(listed)
    if renumber:
        order = sorted(range(len(listed)), key=lambda i: (spans[listed[i][0]][0], i))
        runs = [(listed[i][0], str(rank + 1).zfill(2)) for rank, i in enumerate(order)]
    else:
        runs = sorted(listed, key=lambda fr: int(fr[1]))
        starts = [spans[f][0] for f, _ in runs]
        if any(later < earlier for earlier, later in zip(starts, starts[1:])):
            given = ', '.join(f'run {run}: {f} ({spans[f][0]:%Y-%m-%d %H:%M:%S})' for f, run in runs)
            message = (f'{where}: the runs the preproc table gives do not follow the order of time '
                       f'({given}). Number them in the order the recordings were made - the run '
                       f'column, or the order of the rows without one.')
            logger.error(message)
            raise ValueError(message)
    for (f1, run1), (f2, run2) in zip(runs, runs[1:]):
        (start1, duration1), (start2, _) = spans[f1], spans[f2]
        overlap = (start1 + timedelta(seconds=duration1) - start2).total_seconds()
        if f1 != f2 and overlap > OVERLAP_TOLERANCE_SEC:
            message = (f'{where}: run {run2} ({f2}, from {start2:%Y-%m-%d %H:%M:%S}) starts {overlap:.0f} s '
                       f'before the end of run {run1} ({f1}, from {start1:%Y-%m-%d %H:%M:%S}, '
                       f'{duration1:.0f} s): the two recordings overlap - the same signal twice, or a '
                       f'recording that does not belong to this session')
            logger.error(message)
            raise ValueError(message)
    return runs


def session_runs_path(patients_info, sub, session, layout):
    """Where the runs of a session are written down, once numbered (get_session_runs): beside the
    other files of the session, named without the run - <session>_runs.tsv."""
    bids_paths = get_bids_paths(subject_number(patients_info, sub), str(int(session)).zfill(2), None, layout)
    return os.path.join(bids_paths['ieeg_deriv'], bids_paths['bids'].basename + '_runs.tsv')


def read_session_runs(path):
    """The (recording key, run) written to `path` (write_session_runs), in the order of the runs - the
    recordings by their key (recording_key), not their name; None when it does not exist yet. A file
    written before 2026-11, which named them (an ieeg_file column), is read the same."""
    if not os.path.isfile(path):
        return None
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    keys = table['recording'] if 'recording' in table else [recording_key(f) for f in table['ieeg_file']]
    return [(k, run_key(run)) for k, run in zip(keys, table['run'])]


def write_session_runs(path, runs, spans, numbered_by):
    """Write the runs of a session down: one row per run, its recording - its key (recording_key):
    the name may hold the CHU_ID or the date -, start and duration, and what numbered it ('start':
    the recordings of a folder, by their start; 'name': by their names, for want of a date; 'table':
    the preproc table)."""
    rows = [{'run': run, 'recording': recording_key(f),
             'start': spans[f][0].strftime('%Y-%m-%d %H:%M:%S') if spans[f][0] is not None else 'n/a',
             'duration_s': f'{spans[f][1]:.0f}', 'numbered_by': numbered_by} for f, run in runs]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=SESSION_RUNS_COLUMNS).to_csv(path, sep='\t', index=False)


def natural_key(name):
    """Sort key putting the numbers of a file name in numeric order: night_2 before night_10
    (plain sorting puts night_10 between night_1 and night_2), case ignored.

    >>> sorted(['night_10.TRC', 'night_2.TRC', 'Night_1.TRC'], key=natural_key)
    ['Night_1.TRC', 'night_2.TRC', 'night_10.TRC']
    """
    return [(0, int(part), '') if part.isdigit() else (1, 0, part.lower())
            for part in re.split(r'(\d+)', name)]


def get_bids_paths(subject_id, ses, run, layout):
    """The BIDS paths of a run (pure: builds them, creates nothing)."""
    bids_root = layout.bids_root
    deriv_root = bids_root / "derivatives" / layout.pipeline
    bids_path = BIDSPath(
        subject=subject_id,
        session=ses,
        task=layout.task,
        acquisition=layout.acq,
        run=run,
        datatype=layout.datatype,
        root=bids_root
    )
    paths = {'bids': bids_path}
    paths['ieeg'] = paths['bids'].copy().update(suffix=layout.datatype, extension='.edf')
    paths['events'] = paths['bids'].copy().update(suffix='events', extension='.tsv')
    paths['json'] = paths['bids'].copy().update(suffix=layout.datatype, extension='.json')
    paths['deriv_root'] = deriv_root
    paths['ieeg_deriv'] = paths['bids'].copy().update(root=deriv_root, datatype=layout.datatype).directory
    paths['beh_deriv'] = paths['bids'].copy().update(root=deriv_root, datatype='beh').directory

    return paths


def create_bids_folders(log_path, subject_id, ses, run, layout):
    """Create the BIDS + derivatives folders for one run if they don't exist yet.
    Returns the BIDS paths dict (from get_bids_paths)."""
    logger = setup_logger('main - create_bids_folders', log_path)
    bids_paths = get_bids_paths(subject_id, ses, run, layout)
    try:
        folders = [Path(bids_paths['bids'].root), Path(bids_paths['deriv_root']), Path(bids_paths['ieeg_deriv']),
                   Path(bids_paths['beh_deriv'])]
        created = [folder for folder in folders if not folder.is_dir()]
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
        if created:        # said once, by the step that makes them (step01), not by every step after it
            logger.info(f"BIDS folders created: {', '.join(str(f) for f in created)}", extra={'to_console': False})
    except Exception as e:
        logger.error(f'Failed to create BIDS folders: {e}')
        raise ValueError(f'Failed to create BIDS folders: {e}')
    return bids_paths


def _behav_file(patients_info, sub, session, data_file=None, run=None):
    """The behav_file cell of a session in the preproc table, '' when empty - of the row of
    `data_file` and `run` when the session takes several rows (one per run). Two rows may name the
    same recording, holding two runs of the task (each cut out of it by the crop of step01): the run
    tells them apart - the run column, or the rank of the row without one (table_runs). Read as it
    stands: the cell is simply EMPTY for a recording with no behaviour (a sleep night), so no flag
    is needed to know whether to look for one."""
    return _run_cell(patients_info, sub, session, 'behav_file', data_file, run, optional=False)


def _run_cell(patients_info, sub, session, column, data_file=None, run=None, optional=True):
    """The cell of `column` of the row of a run in the preproc table, '' when empty, or when the
    table has no such column and it is `optional`: the row of `data_file` and `run` when the session
    takes several rows, its only row otherwise (_behav_file)."""
    if optional and column not in patients_info:
        return ''
    rows = _session_rows(patients_info, sub, session)
    if rows.empty:
        raise ValueError(f'{sub} session {session}: no row of the preproc table')
    if len(rows) > 1 and data_file is not None:
        listed = table_runs(rows)
        same = [i for i, (f, r) in enumerate(listed) if f == data_file and (run is None or r == run)]
        rows = rows.iloc[same[:1]] if same else rows[[_cell(f) == data_file for f in rows['ieeg_file']]]
        if rows.empty:
            raise ValueError(f'{sub} session {session}: none of its {len(listed)} rows in the preproc table '
                             f'names the recording {data_file!r}{f" (run {run})" if run is not None else ""}; '
                             f'they name {[f for f, _ in listed]}. Write the ieeg_file cell as the file '
                             f'name on disk.')
    return _cell(rows[column].to_numpy()[0])


def _shared_recording(patients_info, sub, session, data_file):
    """Whether several rows of the session name `data_file`: several runs cut out of one recording,
    whose files must then carry their run not to overwrite one another."""
    rows = _session_rows(patients_info, sub, session)
    return sum(_cell(f) == data_file for f in rows['ieeg_file']) > 1 if 'ieeg_file' in rows else False


def legacy_names(patients_info, sub, session, data_file, run):
    """(stem, EDF copy) the files of a run were named after before 2026-11, when they were named after
    the recording rather than the run (functions/anonymity.py renames them): the name of the
    recording without its extension, with its run when several runs were cut out of it; the copy
    '<stem>.edf', '<stem>_step01.edf' for a recording that was itself an EDF or several runs of one."""
    stem = os.path.splitext(data_file)[0]
    shared = _shared_recording(patients_info, sub, session, data_file)
    if shared:
        stem += f'_run-{run}'
    return stem, stem + ('_step01.edf' if shared or data_file.lower().endswith('.edf') else '.edf')


# The folder of a session holding the logs of its blocks, which concatenate_behavior.py makes into
# the behavioural file: data_path/<CHU_ID>/ses-XX/behav/
BEHAV_BLOCKS_DIR = 'behav'


def concatenated_behav_name(patients_info, sub, session, label):
    """The name concatenate_behavior.py gives a behavioural file, always the same:
    sub-<patient_number>_ses-XX_<label>_concatenated_beh.tsv - the subject and session of the BIDS
    dataset, and the group of block logs it holds (`label`: the session of their names, 'nap' for
    sub-xxxx_ses-nap_run-07_...), a session of the recording holding the blocks of several tasks."""
    return f'{subject_label(patients_info, sub)}_ses-{str(int(session)).zfill(2)}_{label}_concatenated_beh.tsv'


def get_behaviour_paths(patients_info, sub, session, layout):
    """Where concatenate_behavior.py reads the logs of the blocks of a session and writes its
    behavioural files: {'blocks': data_path/<CHU_ID>/ses-XX/behav, 'session': data_path/<CHU_ID>/ses-XX,
    where they go (concatenated_behav_name), 'table': the behav_file cells of the session's rows in
    the preproc table, the empty ones left out - where step02 looks}. Creates nothing."""
    data_path = os.path.join(layout.data_path, sub, f'ses-{str(int(session)).zfill(2)}')
    cells = [_cell(v) for v in _session_rows(patients_info, sub, session)['behav_file']]
    return {'blocks': os.path.join(data_path, BEHAV_BLOCKS_DIR), 'session': data_path,
            'table': [c for c in cells if c]}


def get_sub_session_paths(patients_info, sub, session, run, data_file, layout):
    """ Build the scalar paths dict for a single (sub, session, run, data_file).
    Steps loop over get_session_runs(...) and call this once per run,
    so every `paths` value here is a plain string BIDSPath (no per-run lists).

    Everything is logged into THIS run's own step01 log, under derivatives/ - never into a log next
    to the scripts. That is possible even though this function is what computes the log path,
    because get_bids_paths is a pure path builder: the destination is known before anything is
    written.
    """
    ses = str(int(session)).zfill(2)
    data_path_sub = os.path.join(layout.data_path, sub) # path of the subject's data (for anatomy file for instance)
    data_path = os.path.join(layout.data_path, sub, f'ses-{ses}') # path of the session's data, only read
    subject_id = subject_number(patients_info, sub)  # the subject's number: what every output is named by
    label = f'sub-{subject_id}'

    # Resolve where this run logs BEFORE logging anything, so that nothing is written elsewhere
    bids_paths = get_bids_paths(subject_id, ses, run, layout)  # pure: builds paths, creates nothing
    base = bids_paths['bids'].basename
    log_dir = Path(bids_paths['deriv_root']) / f"sub-{subject_id}" / f"ses-{ses}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(log_dir, base + '_step01.log')

    # the folders of the run are made here, by whichever step comes first; the step's own header
    # (initialise_logger_step) says which session and run this is, so nothing more is logged
    bids_paths = create_bids_folders(log_path, subject_id, ses, run, layout)
    tag = _trig_tag(layout.trig_epochs)
    anat_file = str(patients_info['anat_file'].loc[patients_info['CHU_ID'] == sub].to_numpy()[0])
    # optional: a table naming the electrodes as the recordings do, with the positions of their contacts
    # (VERA's), from which step01 proposes pairs of names (electrode_matching.position_proposals)
    recording_anat = ''
    if 'recording_anat_file' in patients_info:
        value = patients_info['recording_anat_file'].loc[patients_info['CHU_ID'] == sub].to_numpy()[0]
        recording_anat = '' if pd.isna(value) or str(value).strip().lower() in ('', 'nan', 'none') \
            else str(value).strip()
    behav_file = _behav_file(patients_info, sub, session, data_file, run)
    # optional, per recording: the contact each input of the amplifier carries, for a recording whose
    # channels are named after the inputs (C1 ... C256) rather than the contacts (channels.apply_channel_map)
    channel_map = _run_cell(patients_info, sub, session, 'channel_map_file', data_file, run)
    # Every file of the run is named after its BIDS name (sub-XX_ses-XX_task-..._run-XX), never after
    # the recording, whose name may hold the CHU_ID or the date (redaction.py) - the EDF copy of
    # step01 (in Layout.copies_dir), its reports, the analysis of the triggers of step02. Before
    # 2026-11 they were named after the recording: functions/anonymity.py renames those (legacy_stem).
    files_names = {
        'data_file': data_file,
        'anat': anat_file,
        'behav': behav_file,
        'edf': base + '.edf',
        'behav_output': base + '_derivative-beh.csv',
        'PSD_fig': base + '_PSD_allChannels.png',
        'PSD_spectra': base + '_PSD_allChannels.npz',  # its spectra, added up for the PSD of the session
        'bad_channels': base + '_bad_channels.txt',
        'bad_channels_tsv': base + '_bad_channels.tsv',  # verdict of every channel in every chunk of the automatic rejection, its proposal and the final decision
        'scalp_windows': base + '_scalp_windows.tsv',  # the measures and verdict of each scalp EEG in each window of 5 s
        'channel_metrics_fig': base + '_channel_metrics.png',  # its measures, contact by contact
        'channel_bands_fig': base + '_channel_bands.png',  # the share of each band, contact by contact
        'nans': base + '_nans.csv',
        'extremes': base + '_extreme-values.csv',
        # not written itself: the analysis of the triggers writes beside it, <base>_trigger_analysis.csv...
        'events_analysis': base + '.csv',
    }
    files_names['cmp_triggers'] = files_names['behav_output'].replace('.csv', f'_cmp_triggers_{tag}.csv')

    ieeg_deriv = bids_paths['ieeg_deriv']
    beh_deriv = bids_paths['beh_deriv']
    paths = dict(bids_paths)  # bids, ieeg, events, json, deriv_root, ieeg_deriv, beh_deriv
    paths.update({
        'log1': log_path,  # resolved at the top, and already written to by this function
        'log2': os.path.join(log_dir, base + '_step02.log'),
        'log3': os.path.join(log_dir, base + '_step03.log'),
        'log4': os.path.join(log_dir, base + '_step04.log'),
        'log5a': os.path.join(log_dir, base + '_step05_A.log'),
        'log5b': os.path.join(log_dir, base + '_step05_B.log'),
        'log6': os.path.join(log_dir, base + '_step06.log'),
        'data': data_path,
        'data_file': os.path.join(data_path, files_names['data_file']),
        'edf': os.path.join(layout.copies_dir(label, ses), files_names['edf']),  # in dest_dir, not beside the recording
        # a full path in the anat_file column is taken as it is (os.path.join): the anatomy may sit
        # in a folder of its own, shared with other studies
        'anat': os.path.join(data_path_sub, files_names['anat']),
        # the electrode names decided for this anatomy (functions/electrode_matching.py): this study's,
        # in dest_dir, the anatomy's folder left untouched
        'names_table': names_table_path(layout.subject_dir(label), label),
        # None without one; a full path is taken as it is, like the anatomy's
        'recording_anat': os.path.join(data_path_sub, recording_anat) if recording_anat else None,
        # None without one; in the subject's folder like the anatomy file (which may be the map itself), or a full path
        'channel_map': os.path.join(data_path_sub, channel_map) if channel_map else None,
        'behav': os.path.join(data_path, files_names['behav']),
        'nans': os.path.join(ieeg_deriv, files_names['nans']),
        'extremes': os.path.join(ieeg_deriv, files_names['extremes']),
        'events_analysis': os.path.join(ieeg_deriv, files_names['events_analysis']),
        'crop': os.path.join(ieeg_deriv, base + '_crop.csv'),  # manual crop period (step01)
        'events_file': os.path.join(ieeg_deriv, base + f'_events_{tag}.csv'),  # events computed in step02
        'trigger_intervals': os.path.join(ieeg_deriv, base + '_trigger_intervals.tsv'),  # cfg.expected_intervals (step02)
        'behav_output': os.path.join(beh_deriv, files_names['behav_output']),
        'cmp_triggers': os.path.join(beh_deriv, files_names['cmp_triggers']),
        'PSD_fig': os.path.join(ieeg_deriv, files_names['PSD_fig']),
        'PSD_spectra': os.path.join(ieeg_deriv, files_names['PSD_spectra']),
        'bad_channels': os.path.join(ieeg_deriv, files_names['bad_channels']),
        'bad_channels_tsv': os.path.join(ieeg_deriv, files_names['bad_channels_tsv']),
        'scalp_windows': os.path.join(ieeg_deriv, files_names['scalp_windows']),
        'channel_metrics_fig': os.path.join(ieeg_deriv, files_names['channel_metrics_fig']),
        'channel_bands_fig': os.path.join(ieeg_deriv, files_names['channel_bands_fig']),
        # epochs of step05_B, a numbered set per run of it (functions/epochs.py): <epochs>-01_raw-epo.fif,
        # <epochs>-01_band-70-148Hz_db-epo.fif..., and <epochs>_sets.tsv, what each set was made with
        'epochs': os.path.join(ieeg_deriv, base + f'_epochs_{tag}'),
        # continuous signals of step05_B for a recording without a task, a numbered set of the night
        # (functions/night_baseline.py): <continuous>-01_raw.fif, the bipolar signal, and
        # <continuous>-01_band-1-4Hz_db-baseline01_raw.fif... one envelope per band and baseline
        'continuous': os.path.join(ieeg_deriv, base + '_bipolar'),
        # what each set of the signals of a night was made with: one file per session, named without the run
        'bipolar_sets_session': os.path.join(ieeg_deriv, bids_paths['bids'].copy().update(run=None).basename
                                             + '_bipolar_sets.tsv'),
        # the bad channels of every run of the session, and their union, left out of all its runs:
        # written by step03 once all its runs are checked, read by step05_B - one file per session,
        # named without the run; beside it the PSD of the session, its channels kept over all its runs
        'bad_channels_session': os.path.join(ieeg_deriv, bids_paths['bids'].copy().update(run=None).basename
                                             + '_bad_channels_session.txt'),
        'PSD_session_fig': os.path.join(ieeg_deriv, bids_paths['bids'].copy().update(run=None).basename
                                        + '_PSD_session.png'),
        # the scalp EEG / EOG over the session (step03, check_session_quality): the share of it each is
        # bad over and the decision, and the bad periods of those kept - one file per session each
        'scalp_night': os.path.join(ieeg_deriv, bids_paths['bids'].copy().update(run=None).basename
                                    + '_scalp_night.tsv'),
        'scalp_bad_periods': os.path.join(ieeg_deriv, bids_paths['bids'].copy().update(run=None).basename
                                          + '_scalp_bad_periods.tsv'),
        # without a task, the baselines of the night, numbered (step05_B, functions/night_baseline.py):
        # one file per session, named without the run
        'baselines_session': os.path.join(ieeg_deriv, bids_paths['bids'].copy().update(run=None).basename
                                          + '_baselines.tsv'),
    })
    # the sleep stages of the session (step05_A), in their own derivatives folder, the figures beside
    paths.update(sleep_scoring_paths(bids_paths['bids'], layout))
    return subject_id, paths, files_names


# The derivatives folder of the sleep scoring (step05_A), beside <pipeline>: <study>_bids/derivatives/
SLEEP_PIPELINE = 'sleep_scoring'


def sleep_scoring_paths(bids_path, layout):
    """Where the sleep stages of a session are - one table for all its runs, named without the run, in
    numbered sets (step05_A): {'sleep_root': derivatives/sleep_scoring, 'sleep_stem':
    .../sub-XX/ses-XX/ieeg/<session> (its sets <stem>-NN_sleepstages.tsv, their table
    <stem>_sleepstages_sets.tsv), 'sleep_figures_stem': .../sub-XX/ses-XX/figures/<session>, and those of
    the set step05_B and step06 read (layout.sleep_scoring_set, None the last complete one;
    seegma.io.epochs.find_sleep_stages): 'sleep_set' its number, 'sleep_stages' its table, 'sleep_figures'
    the stem of its figures, to which each adds its name (_hypnogram.png...). A session scored before the
    sets has its table without a number ('sleep_set' None); one not scored, or without that set, the path
    the set would have, not on disk (a step reading it says so). Creates nothing."""
    root = layout.bids_root / 'derivatives' / SLEEP_PIPELINE
    session = bids_path.copy().update(run=None)
    folder = root / f'sub-{session.subject}' / f'ses-{session.session}'
    stem = str(folder / layout.datatype / session.basename)
    figures = str(folder / 'figures' / session.basename)
    wanted = layout.sleep_scoring_set
    try:
        number = find_sleep_stages(stem, wanted)[1]
    except FileNotFoundError:
        number = None if wanted is None else str(int(wanted)).zfill(2)
    paths = {'sleep_root': str(root), 'sleep_stem': stem, 'sleep_figures_stem': figures}
    if number is None:              # scored before the sets, or not scored
        return {**paths, 'sleep_set': None, 'sleep_stages': f'{stem}_sleepstages.tsv', 'sleep_figures': figures}
    return sleep_set_paths(paths, number)


def sleep_set_paths(paths, number):
    """`paths` (sleep_scoring_paths) on set `number` ('02') of the sleep stages: 'sleep_set', 'sleep_stages'
    <stem>-02_sleepstages.tsv, 'sleep_figures' <figures stem>-02."""
    return {**paths, 'sleep_set': number, 'sleep_stages': f"{paths['sleep_stem']}-{number}_sleepstages.tsv",
            'sleep_figures': f"{paths['sleep_figures_stem']}-{number}"}


def anat_log_path(label, layout):
    """The log of create_anatomy_file_from_vera.py for a subject (`label`: subject_label), which is
    not one of the numbered steps and carries its own name: in the subject's folder of dest_dir."""
    return os.path.join(layout.subject_dir(label), label + '_create_anatomy_file_from_vera.log')


def get_anat_paths(sub, layout, label):
    """The files create_anatomy_file_from_vera.py reads for the subject `sub` (its CHU_ID: its folder
    in data_path) and its log (`label`: subject_label); None without VERA's output."""
    log_path = anat_log_path(label, layout)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = setup_logger('functions - get_anat_paths', log_path)
    data_path_sub = os.path.join(layout.data_path, sub) # Data and output path for the current subject
    if not os.path.isdir(data_path_sub):
        logger.error(f"Subject directory not found: {data_path_sub}")
        raise FileNotFoundError(f"Subject directory not found: {data_path_sub}")
    paths = {'log1': log_path,
             'anat': os.path.join(data_path_sub, sub + '_anat.csv')}
    seg_file = [f for f in os.listdir(data_path_sub) if f.lower().endswith('segmentation_labels.xlsx')]
    logger.info(f'Found {seg_file} in {data_path_sub}', extra={'to_console': False})
    if len(seg_file) > 1:
        logger.warning(f"Found {len(seg_file)} 'segmentation_labels.xlsx' files in {data_path_sub}: {seg_file}")
        logger.info(f'Selecting {seg_file[0]}')
    if not seg_file:
        logger.info(f'No *segmentation_labels.xlsx in {data_path_sub}')
        return None
    paths['seg_labels'] = os.path.join(data_path_sub, seg_file[0])
    elec_folder = [f for f in os.listdir(data_path_sub) if f.lower().endswith('electrodes')]
    logger.info(f'Found folder {elec_folder} in {data_path_sub}', extra={'to_console': False})
    if len(elec_folder) > 1:
        logger.warning(f"Found {len(elec_folder)} 'electrodes' folders in {data_path_sub}: {elec_folder}")
        logger.info(f'Selecting {elec_folder[0]}')
    if not elec_folder:
        logger.info(f'No *electrodes folder in {data_path_sub}')
        return None
    paths['elec'] = os.path.join(data_path_sub, elec_folder[0])
    return paths


def band_label(sub_bands):
    """The name of a band in its file names: its range, 'band-1-6Hz', 'band-70-148Hz'."""
    lo, hi = min(sb[0] for sb in sub_bands), max(sb[1] for sb in sub_bands)
    return f'band-{lo:g}-{hi:g}Hz'
