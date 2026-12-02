"""The outputs name a subject by its number, never its CHU_ID - and the outputs named otherwise
before 2026-11, renamed once.

Everything the steps write in cfg.dest_dir is an output, which may be shared: a subject is named
there by its number (sub-12: the patient_number of the preproc table), never by its CHU_ID, and a
run by its BIDS name, never by the name of its recording, which often holds the CHU_ID or the date
('ans904 Dream Study Day 2 Evening 01-02-2000.EDF'). The preproc table, in cfg.data_path, is the
only link between the two.

    <dest_dir>/sub-12/                          the subject's folder (paths.Layout.subject_dir)
        sub-12_electrode_names.csv              the electrode names decided (step01)
        ses-02/sub-12_ses-02_task-..._run-01.edf  the EDF copies of step01
    <dest_dir>/<study>_bids/derivatives/<pipeline>/sub-12/
        sub-12_electrode_names.png              the figure of the names
        ses-02/ieeg/sub-12_..._run-01_nans.csv  and every other file of a run, by its BIDS name

What a step writes as text may still quote them - a message of its log, a path, a setting of
cfg.py: the CHU_IDs of the preproc table and the names of the files of each session are registered
here (redaction.add, when paths.get_session_runs lists the runs of a session), and the log files,
the configurations saved and the tracking table are written through redaction.redact.

The outputs of an earlier version of the pipeline (before 2026-11) are renamed the first time a step
lists the runs of their session, nothing computed again:
    before_session  <dest_dir>/<CHU_ID>/ becomes <dest_dir>/sub-XX/; the table of the electrode names
                    and its figure, named after the anatomy file, are renamed; once per study
                    (migrate_dataset), the tracking table loses its CHU_ID and data_file columns,
                    and the configurations saved their CHU_IDs
    after_session   the runs numbered: the EDF copies and the files of each run named after its
                    recording are renamed after the run; <session>_runs.tsv keeps a key of each
                    recording instead of its name (paths.recording_key); the texts of the session
                    (its logs, tables, the sidecars of its BIDS run) are written through redaction.
                    Marked done by <dest_dir>/sub-XX/ses-XX/.anonymised.
A name registered is one a patient can be told by: a CHU_ID, a file name holding a digit or long
(_distinctive) - not 'night.edf', whose name is a word of the messages too.

The subject's folder of dest_dir says which study it is (<dest_dir>/sub-XX/.study): its number is that
of the study's preproc table, and another study sharing the dest_dir may number another patient
alike. A step of that other study stops on it (_check_study): each study needs a dest_dir of its own.
A figure drawn before shows what it was drawn with: only drawing it again changes it.
"""
import shutil

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
import redaction
from seegma.io.tables import read_edited_csv
from .paths import (get_bids_paths, legacy_names, session_runs_path, subject_label, subject_number,
                    table_columns, recording_key, _cell, SESSION_RUNS_COLUMNS, SLEEP_PIPELINE)
from .electrode_matching import legacy_names_table_name, names_table_path
from .tracking import TABLE_NAME, configs_dir, table_path

__all__ = ['register_subjects', 'before_session', 'after_session', 'migrate_dataset', 'MARKER']

# What says a session's outputs were renamed and written through redaction (after_session)
MARKER = '.anonymised'
# The files read as text by the migration: the logs (and the files of their rotation, .log.1...),
# the tables, the sidecars of BIDS, the configurations saved
_TEXT = re.compile(r'\.(tsv|csv|json|txt|log|py)(\.\d+)?$', re.IGNORECASE)
# A file name without a digit is registered for redaction from this length on (_distinctive)
DISTINCTIVE_LENGTH = 12
# What says which study a subject's folder of dest_dir is: its numbers are those of that study's
# preproc table, and another study numbering its subjects alike would mix two patients in it
STUDY_FILE = '.study'

_tables_read = set()       # the preproc tables registered (register_preproc_table)
_datasets_done = set()     # the BIDS datasets migrated in this process (migrate_dataset)


def _logger():
    return setup_logger('functions - anonymity')    # the console: the renames are said there


def _distinctive(name):
    """Whether the name of a file is worth registering for redaction: one holding a digit (a CHU_ID, a
    date: 'ans904 Dream Study Day 2 Evening 01-02-2000') or of DISTINCTIVE_LENGTH characters or more.
    A short name without a digit ('night', 'task') says nothing of the patient, and is a word of the
    messages too: replaced, 'the runs of the night' would lose its sense.

    >>> _distinctive('night'), _distinctive('ans008_GOC'), _distinctive('Thum-JF-Implants')
    (False, True, True)
    """
    return any(c.isdigit() for c in name) or len(name) >= DISTINCTIVE_LENGTH


def _register_names(names):
    """redaction.add, the names that are not _distinctive left out."""
    redaction.add({name: pseudonym for name, pseudonym in names.items() if _distinctive(name)})


def register_subjects(table):
    """Register for redaction the CHU_ID of every subject of the preproc table `table`: written as
    sub-XX from now on, in the logs and the texts saved."""
    if 'CHU_ID' not in table or 'patient_number' not in table:
        return
    rows = table.dropna(subset=['CHU_ID', 'patient_number'])
    redaction.add({str(c).strip(): f'sub-{str(n).strip().zfill(2)}'
                   for c, n in zip(rows['CHU_ID'], rows['patient_number']) if str(c).strip()})


def register_preproc_table(layout):
    """register_subjects for the whole preproc table of `layout` (Layout.preproc_table), the
    subjects cfg.include leaves out included: the tracking table and the configurations name them
    too. Read once per process."""
    path = getattr(layout, 'preproc_table', '') or ''
    if not path or path in _tables_read or not os.path.isfile(path):
        return
    _tables_read.add(path)
    try:
        register_subjects(table_columns(read_edited_csv(path, header=0)))
    except Exception as error:      # noqa: BLE001 - the steps read it again, and say what is wrong
        _logger().warning(f'Preproc table {path} not read for redaction: {error}')


def _register_files(patients_info, sub, label):
    """Register the names of the files of the subject the preproc table gives (its anatomy, its
    behavioural files...): they may hold its CHU_ID or initials ('sub_amrh_anat.csv')."""
    columns = {'anat_file': 'anat', 'recording_anat_file': 'recording-anat', 'channel_map_file': 'channel-map'}
    rows = patients_info[patients_info['CHU_ID'] == sub]
    names = {}
    for column, what in columns.items():
        for value in rows.get(column, []):
            stem = os.path.splitext(os.path.basename(_cell(value)))[0]
            if stem:
                names[stem] = f'{label}_{what}'
    if 'behav_file' in rows:
        for session, value in zip(rows['session'], rows['behav_file']):
            stem = os.path.splitext(os.path.basename(_cell(value)))[0]
            if stem:
                names[stem] = f'{label}_ses-{str(int(session)).zfill(2)}_behav'
    _register_names(names)


# ======================================================================
# Before the runs are listed: the subject's folder, the names table
# ======================================================================

def _move_into(old, new):
    """Move what folder `old` holds into folder `new`, what `new` already holds left in `old`;
    `old` removed when empty. Returns the names left."""
    left = []
    for name in os.listdir(old):
        source, target = os.path.join(old, name), os.path.join(new, name)
        if not os.path.exists(target):
            shutil.move(source, target)
        elif os.path.isdir(source) and os.path.isdir(target):
            left += [os.path.join(name, n) for n in _move_into(source, target)]
        else:
            left.append(name)
    if not left:
        os.rmdir(old)
    return left


def _rename(old, new, what, logger):
    """`old` renamed `new` when it exists and `new` does not; True when renamed."""
    if not os.path.exists(old) or os.path.exists(new) or os.path.normcase(old) == os.path.normcase(new):
        return False
    os.makedirs(os.path.dirname(new), exist_ok=True)
    os.replace(old, new)
    logger.info(f'Anonymised outputs: {what} renamed {os.path.basename(new)}')
    return True


def before_session(patients_info, sub, session, layout):
    """Register the CHU_IDs and the files of the subject for redaction, migrate the study once
    (migrate_dataset), and rename what an earlier version named after the CHU_ID: the subject's
    folder <dest_dir>/<CHU_ID>/, the log of create_anatomy_file_from_vera.py, the table of the
    electrode names and its figure. Before the runs are listed: they look for the EDF copies in the
    renamed folder."""
    register_preproc_table(layout)
    register_subjects(patients_info)
    label = subject_label(patients_info, sub)
    _register_files(patients_info, sub, label)
    migrate_dataset(layout)
    logger = _logger()
    new_dir = layout.subject_dir(label)
    _check_study(new_dir, label, layout.study)          # before anything is moved into it
    old_dir = os.path.join(layout.dest_dir, str(sub))
    if str(sub) != label and os.path.isdir(old_dir) and os.path.normcase(old_dir) != os.path.normcase(new_dir):
        if not os.path.exists(new_dir):
            os.replace(old_dir, new_dir)
            logger.info(f'Anonymised outputs: the folder of {sub} in {layout.dest_dir} renamed {label}')
        else:
            left = _move_into(old_dir, new_dir)
            logger.info(f'Anonymised outputs: the folder of {sub} in {layout.dest_dir} moved into {label}')
            if left:
                logger.warning(f'Anonymised outputs: {old_dir} still holds {left}, which {new_dir} holds '
                               f'too: the files of {label} kept, look at those left and delete them')
    _rename(os.path.join(layout.dest_dir, f'{sub}_create_anatomy_file_from_vera.log'),
            os.path.join(new_dir, f'{label}_create_anatomy_file_from_vera.log'),
            'the log of create_anatomy_file_from_vera.py', logger)
    _rename_names_table(patients_info, sub, label, layout, logger)
    _check_study(new_dir, label, layout.study, claim=True)


def _check_study(folder, label, study, claim=False):
    """The subject's folder of dest_dir is that of ONE study: its number is that of the study's
    preproc table, and two studies sharing a dest_dir may each have a sub-03, two patients. The
    folder says which study it is (STUDY_FILE); ValueError when it is another's. claim=True writes it
    for `study` when it says none."""
    path = os.path.join(folder, STUDY_FILE)
    owner = ''
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as file:
            owner = file.read().strip()
    if owner and owner != study:
        raise ValueError(f'{folder} holds {label} of the study {owner!r}, not {study!r}: each study numbers '
                         f'its subjects in its own preproc table, so the two may be different patients. '
                         f'Give each study a dest_dir of its own (cfg.dest_dir).')
    if claim and not owner:
        os.makedirs(folder, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as file:
            file.write(study + '\n')


def _rename_names_table(patients_info, sub, label, layout, logger):
    """The table of the electrode names and its figure, named after the anatomy file before
    2026-11: that of the anatomy file of the table now becomes sub-XX_electrode_names, those of
    another (an anatomy file changed since) sub-XX_electrode_names_previous-N."""
    subject_dir = layout.subject_dir(label)
    figures_dir = os.path.join(str(layout.bids_root), 'derivatives', layout.pipeline, label)
    new_table = names_table_path(subject_dir, label)
    new_stem = os.path.splitext(os.path.basename(new_table))[0]
    old = sorted(n for n in os.listdir(subject_dir) if n.endswith('_electrode_names.csv')
                 and not n.startswith(new_stem)) if os.path.isdir(subject_dir) else []
    figures = [n for n in os.listdir(figures_dir) if n.endswith('_electrode_names.png')
               and not n.startswith(new_stem)] if os.path.isdir(figures_dir) else []
    if not old and not figures:
        return
    rows = patients_info[patients_info['CHU_ID'] == sub]
    anat = _cell(rows['anat_file'].to_numpy()[0]) if 'anat_file' in rows and len(rows) else ''
    current = legacy_names_table_name(anat)[:-len('.csv')] if anat else None
    # every table, and every figure (one whose table was deleted too), by the stem they share
    stems = {n[:-len('.csv')] for n in old} | {n[:-len('.png')] for n in figures}
    renames, k = {}, 1
    for stem in sorted(stems, key=lambda s: s != current):     # the anatomy file of the table now first
        if stem == current and not os.path.exists(new_table):
            target = new_stem
        else:       # the decisions for another anatomy file: kept aside, not applied
            while os.path.exists(os.path.join(subject_dir, f'{new_stem}_previous-{k}.csv')) or \
                    os.path.exists(os.path.join(figures_dir, f'{new_stem}_previous-{k}.png')):
                k += 1
            target = f'{new_stem}_previous-{k}'
            k += 1
        renames[stem] = target
        _rename(os.path.join(subject_dir, stem + '.csv'), os.path.join(subject_dir, target + '.csv'),
                f'the electrode names table {stem}.csv', logger)
        _rename(os.path.join(figures_dir, stem + '.png'), os.path.join(figures_dir, target + '.png'),
                f'the electrode names figure {stem}.png', logger)
    # the figure column of the tables, and the logs that name them
    redaction.add(renames)
    for target in renames.values():
        _redact_file(os.path.join(subject_dir, target + '.csv'))


# ======================================================================
# Once the runs are numbered: the files of each run, the texts of the session
# ======================================================================

def after_session(patients_info, sub, session, runs, layout):
    """Register the names of the recordings of the session (their name -> the BIDS name of their
    run), then, once per session: rename the EDF copies and the files of each run named after their
    recording, write <session>_runs.tsv with the keys of the recordings, and write the texts of the
    session through redaction. `runs`: its (data_file, run), as numbered (paths.get_session_runs)."""
    ses = str(int(session)).zfill(2)
    number, label = subject_number(patients_info, sub), subject_label(patients_info, sub)
    session_base = get_bids_paths(number, ses, None, layout)['bids'].basename
    stems, names = {}, {}
    for data_file, run in runs:
        bids = get_bids_paths(number, ses, run, layout)
        base = bids['bids'].basename
        stem, copy = legacy_names(patients_info, sub, session, data_file, run)
        stems[stem] = (base, copy, str(bids['ieeg_deriv']))
        plain = os.path.splitext(data_file)[0]
        # several runs cut out of one recording: its name is the session's
        names[plain] = base if plain == stem else session_base
        names[stem] = base
    _register_names(names)
    copies = layout.copies_dir(label, ses)
    # the EDF copies at every listing, the marker notwithstanding: a copy an earlier step01 wrote beside
    # the recordings is moved in by hand after the listing that warned of it (paths.session_folder_
    # recordings) has marked the session. _rename never overwrites a copy already named after its run;
    # the logger is set up only for a rename (setup_logger without a file detaches mne's from the run's log)
    logger = None
    for stem, (base, copy, _) in stems.items():
        old, new = os.path.join(copies, copy), os.path.join(copies, base + '.edf')
        if os.path.exists(old) and not os.path.exists(new):
            logger = logger or _logger()
            _rename(old, new, f'the EDF copy {copy}', logger)
    marker = os.path.join(copies, MARKER)
    if os.path.isfile(marker):
        return
    logger = logger or _logger()
    _rename_run_files(stems, logger)
    _rewrite_session_runs(session_runs_path(patients_info, sub, session, layout), logger)
    for folder in _session_folders(label, ses, layout):
        for root, _dirs, files in os.walk(folder):
            for name in files:
                if _TEXT.search(name):
                    _redact_file(os.path.join(root, name))
    subject_dir = layout.subject_dir(label)
    if os.path.isdir(subject_dir):
        for name in os.listdir(subject_dir):
            if _TEXT.search(name):
                _redact_file(os.path.join(subject_dir, name))
    os.makedirs(copies, exist_ok=True)
    with open(marker, 'w', encoding='utf-8') as file:
        file.write('The outputs of this session name the subject by its number and the runs by their '
                   'BIDS name (seegma, functions/anonymity.py).\n')


def _rename_run_files(stems, logger):
    """The files of each run its recording's name `stem` began - the reports of step01
    (<stem>_nans.csv), the analysis of the triggers of step02 (<stem>_trigger_analysis.csv,
    <stem>_delay_...png) - renamed after the BIDS name of the run. `stems`: {stem: (base, copy, the
    run's ieeg folder of the derivatives)}. A file begun by a longer stem of the session is that
    one's (night_2_nans.csv is not night's)."""
    longest_first = sorted(stems, key=len, reverse=True)
    for folder in {deriv for _, _, deriv in stems.values()}:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            for stem in longest_first:
                if name.startswith(stem) and name[len(stem):len(stem) + 1] in ('_', '.'):
                    base, _, deriv = stems[stem]
                    if deriv == folder:
                        _rename(os.path.join(folder, name), os.path.join(folder, base + name[len(stem):]),
                                f'the file {name}', logger)
                    break


def _rewrite_session_runs(path, logger):
    """<session>_runs.tsv written before 2026-11, which named the recordings (ieeg_file): written
    again with their key (paths.recording_key) instead."""
    if not os.path.isfile(path):
        return
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    if 'ieeg_file' not in table:
        return
    table['recording'] = [recording_key(f) for f in table['ieeg_file']]
    columns = [c for c in SESSION_RUNS_COLUMNS if c in table] + \
              [c for c in table.columns if c not in SESSION_RUNS_COLUMNS and c != 'ieeg_file']
    table[columns].to_csv(path, sep='\t', index=False)
    logger.info(f'Anonymised outputs: {os.path.basename(path)} keys its recordings instead of naming them')


def _session_folders(label, ses, layout):
    """The folders of a session the steps write texts in: its derivatives, those of the sleep
    scoring, its BIDS run."""
    root = layout.bids_root
    return [str(root / 'derivatives' / layout.pipeline / label / f'ses-{ses}'),
            str(root / 'derivatives' / SLEEP_PIPELINE / label / f'ses-{ses}'), str(root / label / f'ses-{ses}')]


def _read_text(path):
    """(text, encoding) of a file: utf-8, else the code page of Windows the logs were written in."""
    with open(path, 'rb') as file:
        raw = file.read()
    for encoding in ('utf-8', 'cp1252', 'latin-1'):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return None, None


def _redact_file(path):
    """Write the file `path` again through redaction.redact, when that changes it; True if it did."""
    try:
        text, encoding = _read_text(path)
        if text is None:
            return False
        redacted = redaction.redact(text)
        if redacted == text:
            return False
        with open(path, 'w', encoding=encoding, newline='') as file:
            file.write(redacted)
        return True
    except OSError as error:        # a file open elsewhere (Excel): said, the others go on
        _logger().warning(f'Anonymised outputs: {path} not written again ({error})')
        return False


# ======================================================================
# Once per study: the tracking table, the configurations saved
# ======================================================================

def migrate_dataset(layout):
    """The tracking table and the configurations of the study, once per process: a table written
    before 2026-11 loses its CHU_ID and data_file columns, the EDF copy of each row named again after
    its run; every text of it, and of each configuration saved, written through redaction."""
    root = str(layout.bids_root)
    if root in _datasets_done or not os.path.isdir(root):
        return
    _datasets_done.add(root)
    logger = _logger()
    # the table of the pipeline, and one an older version kept in derivatives/ itself
    for path in dict.fromkeys([table_path(layout), os.path.join(root, 'derivatives', TABLE_NAME)]):
        if os.path.isfile(path):
            try:
                _migrate_tracking(path, layout, logger)
            except Exception as error:      # noqa: BLE001 - bookkeeping: never stops a step
                logger.warning(f'Anonymised outputs: tracking table {path} not migrated ({error})')
    folder = configs_dir(layout)
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            if name.endswith('.py'):
                _redact_file(os.path.join(folder, name))


def _migrate_tracking(path, layout, logger):
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    changed = False
    if 'CHU_ID' in table or 'data_file' in table:
        if 'subject' not in table and 'CHU_ID' in table:
            table['subject'] = [redaction.pseudonym(c) for c in table['CHU_ID']]
        table = table.drop(columns=[c for c in ('CHU_ID', 'data_file') if c in table])
        if 's01_edf' in table:
            # the copy, named after its run now (paths.get_sub_session_paths)
            table['s01_edf'] = [_copy_name(row, layout) if row['s01_edf'] else '' for _, row in table.iterrows()]
        changed = True
    redacted = table.map(lambda v: redaction.redact(v) if isinstance(v, str) else v) \
        if hasattr(table, 'map') else table.applymap(lambda v: redaction.redact(v) if isinstance(v, str) else v)
    if changed or not redacted.equals(table):
        from .tracking import _columns_order
        redacted = redacted[_columns_order(redacted.columns)]
        tmp = path + '.tmp'
        redacted.to_csv(tmp, sep='\t', index=False)
        os.replace(tmp, path)
        logger.info(f'Anonymised outputs: tracking table {path} names the subjects by their number')


def _copy_name(row, layout):
    """The name of the EDF copy of a row of the tracking table, after its run."""
    subject = str(row.get('subject', ''))[len('sub-'):]
    try:
        bids = BIDSPath(subject=subject, session=row['session'], task=row.get('task') or layout.task,
                        acquisition=layout.acq, run=row['run'] or None, datatype=layout.datatype)
        return bids.basename + '.edf'
    except Exception:      # noqa: BLE001 - a row it cannot be told of: its old name, redacted
        return redaction.redact(row['s01_edf'])
