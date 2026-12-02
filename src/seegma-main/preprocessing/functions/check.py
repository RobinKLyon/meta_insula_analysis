"""check_config.py: cfg.py, the preproc table and the files they name, checked before a run.

    check_settings      the settings of cfg.py: what complete_cfg refuses (every problem, not the
                        first), missing ones, and those no step reads - misspelt, or left from an
                        older version
    check_table         the preproc table: its columns, rows with a required field empty, and the
                        subjects and sessions cfg.include / cfg.exclude and cfg.sleep_night_runs name
    check_recordings    for each recording the selection keeps: its folder and file, its format, its
                        header (channels, rate, duration), cfg.freqs against that rate, and the
                        anatomy and behavioural files of its row
    check_all           the three, in that order, into one Report

It reads cfg.py, the table and the HEADERS of the recordings, never their signal, so it takes
seconds; and it writes nothing (no log, no folder). Every function takes the configuration as an
argument: nothing here reads cfg.py itself.
"""
import ast
import difflib
import glob
import os
from dataclasses import dataclass, field, fields

import pandas as pd

from seegma.io.formats import is_source_recording, parse_source_header, supported_formats, source_format
from seegma.io.tables import read_edited_csv
from seegma.preprocess.cleaning import voltage_unit_factor
from seegma.preprocess.data_quality import ChunkRejectConfig
from seegma.preprocess.envelope import envelope_decimation
from ._cfg_defaults import (CONSTANTS, DEFAULTS, RENAMED, TASK_TUNING_FIELDS, by_run, check_freqs,
                            config_problems, fill_defaults, unmatched_night_runs)
from .night_baseline import parse_period_cell
from .channels import read_channel_map
from .electrode_matching import legacy_names_table_name, names_table_path
from .paths import (BEHAV_BLOCKS_DIR, _has_step01_copy, _selection_mask, selected_sessions,
                    session_folder_recordings, table_columns, table_runs)

PIPELINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Columns of the preproc table every step reads, and those of them that may be left empty
TABLE_COLUMNS = ('CHU_ID', 'patient_number', 'session', 'ieeg_file', 'anat_file', 'behav_file')
MAY_BE_EMPTY = ('ieeg_file', 'behav_file')

# What complete_cfg sets itself: a cfg.py does not write them
DERIVED = ('has_task', 'has_sleep', 'nbTrig_train', 'datatype', 'night_baselines')


@dataclass
class Report:
    """The problems found, in order, each (level, section, message); level 'error' or 'warning'.
    `recordings` lists what the selection keeps, one line each."""
    problems: list = field(default_factory=list)
    recordings: list = field(default_factory=list)

    def error(self, section, message):
        self.problems.append(('error', section, message))

    def warning(self, section, message):
        self.problems.append(('warning', section, message))

    @property
    def errors(self):
        return [p for p in self.problems if p[0] == 'error']

    def text(self, title=''):
        # the recordings first, the problems after: next to the count that closes the report
        lines = [title] if title else []
        lines.append(f'\nRecordings selected ({len(self.recordings)})')
        lines += [f'  {line}' for line in self.recordings] or ['  none']
        sections = list(dict.fromkeys(s for _, s, _ in self.problems))
        for section in sections:
            lines.append(f'\n{section}')
            for level, s, message in self.problems:
                if s == section:
                    head = 'ERROR  ' if level == 'error' else 'warning'
                    lines.append(f'  {head} ' + message.replace('\n', '\n          '))
        n_err, n_warn = len(self.errors), len(self.problems) - len(self.errors)
        lines.append(f'\n{n_err} error(s), {n_warn} warning(s)'
                     + (': fix the errors before running the steps' if n_err else ''))
        return '\n'.join(lines)


# ======================================================================
# Settings
# ======================================================================

def settings_read(folder=PIPELINE_DIR):
    """(read, required): the settings the pipeline reads anywhere - cfg.X, getattr / hasattr(cfg,
    'X'), the fields of ChunkRejectConfig (step03 passes it the whole cfg) -, and among them those it
    reads as cfg.X, with no default. Found in the code itself, so that the list never falls behind."""
    read, direct = set(), set()
    files = glob.glob(os.path.join(folder, '*.py')) + glob.glob(os.path.join(folder, 'functions', '*.py'))
    for path in files:
        if os.path.basename(path).startswith('template_cfg') or os.path.basename(path) == 'cfg.py':
            continue
        with open(path, encoding='utf-8') as f:
            tree = ast.parse(f.read(), path)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == 'cfg' and isinstance(node.ctx, ast.Load)):
                read.add(node.attr)
                direct.add(node.attr)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2
                  and isinstance(node.args[0], ast.Name) and node.args[0].id == 'cfg'
                  and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
                read.add(node.args[1].value)
    read |= {f.name for f in fields(ChunkRejectConfig)}
    read |= set(DEFAULTS) | set(TASK_TUNING_FIELDS)
    # the constants of the methods (docs/preprocessing/constants.md) are read on the cfg, where
    # complete_cfg sets them, but are no settings: one a cfg.py writes is reported as no step reading it
    read -= set(CONSTANTS)
    return read, direct


def user_settings(cfg):
    """The settings cfg.py writes: its public names, modules and functions left out."""
    return {name for name, value in vars(cfg).items()
            if not name.startswith('_') and not callable(value) and type(value).__name__ != 'module'}


def check_settings(cfg, report):
    """Check the settings of the module `cfg` (cfg.py, NOT yet completed) and complete it: the
    problems complete_cfg would stop a step with (_cfg_defaults.config_problems, one error each), the
    settings no step reads, and those a step reads without a default that the file lacks. Returns
    True when the settings are sound, which the checks of the table and the recordings assume."""
    section = f'Settings ({getattr(cfg, "__file__", "cfg")})'
    written = user_settings(cfg)
    read, direct = settings_read()
    for name in sorted(written & set(RENAMED)):
        report.warning(section, f'{name}: renamed {RENAMED[name]} - read as it for now, rename it')
    for name in sorted(written - read - set(DERIVED) - set(RENAMED)):
        close = difflib.get_close_matches(name, sorted(read), n=1, cutoff=0.75)
        report.warning(section, f'{name}: no step reads it - '
                       + (f'misspelt {close[0]}?' if close else 'left from an older version?'))
    try:
        fill_defaults(cfg)
    except Exception as error:               # a field of a type no default expects (a list where a dict...)
        report.error(section, str(error))
        return False
    problems = config_problems(cfg)
    for problem in problems:
        report.error(section, problem)
    # sound as settings, but step05_A stops on it (sleep_scoring.score_session): said here when the
    # configuration needs step05_A - a task recorded during sleep, or a night whose baseline is found
    # on its stages ('last_wake'). Not otherwise: continuous envelopes against a 'period' or a 'sliding'
    # baseline never run step05_A, and are right to leave the scoring alone
    needs_stages = bool(cfg.sleep_task) or 'last_wake' in (getattr(cfg, 'night_baselines', None) or ())
    if (not problems and cfg.has_sleep and needs_stages and cfg.automatic_scoring
            and cfg.sleep_scoring_method in ('both', 'yasa') and not cfg.yasa_eeg):
        why = ('sleep_task = True' if cfg.sleep_task else
               "baseline = 'last_wake', the default of a recording without a task, found on the stages of "
               "step05_A - a recording that is no night takes baseline = 'period' or ('sliding', s)")
        report.warning(section, f"sleep_scoring_method = {cfg.sleep_scoring_method!r} needs YASA, which reads "
                       f"the scalp EEG yasa_eeg names, and it names none: step05_A will stop, and this "
                       f"configuration needs it ({why}). Name the channel (yasa_eeg = 'Cz'), or set "
                       f"sleep_scoring_method = 'sleepseeg'")
    # read as cfg.X with no default, and neither written nor filled in. Those of the task are needed
    # only with a task, and config_problems already asked for its tuning ones
    task_only = set(TASK_TUNING_FIELDS) | {'freqs', 'baseline', 'filter_order', 'trigger_corrections',
                                           'event_code_dat', 'stim_chans'}
    missing = sorted(n for n in direct - set(vars(cfg)) - set(DERIVED)
                     if cfg.has_task or n not in task_only)
    for name in missing:
        report.error(section, f'{name}: missing - a step reads it (see template_cfg.py)')
    return not problems


# ======================================================================
# The preproc table
# ======================================================================

def _empty(value):
    return pd.isna(value) or str(value).strip().lower() in ('', 'nan', 'none')


def check_table(cfg, report):
    """Check the preproc table of `cfg` and return it (None when it cannot be read): its columns,
    its rows, and what cfg.include / cfg.exclude name."""
    section = f'Preproc table ({cfg.preproc_table})'
    if not os.path.isfile(cfg.preproc_table):
        report.error(section, 'not found')
        return None
    try:
        table = table_columns(read_edited_csv(cfg.preproc_table, header=0))
    except Exception as error:
        report.error(section, f'cannot be read: {error}')
        return None
    absent = [c for c in TABLE_COLUMNS if c not in table.columns]
    if absent:
        report.error(section, f'column(s) {absent} missing; it has {list(table.columns)}')
        return None
    if 'ieeg_reference' not in table.columns:
        report.warning(section, "no 'ieeg_reference' column: BIDS requires the reference, step04 "
                                "writes n/a")
    for i, row in table.iterrows():
        empty = [c for c in TABLE_COLUMNS if c not in MAY_BE_EMPTY and _empty(row[c])]
        if empty:
            report.error(section, f'row {i + 2} ({row["CHU_ID"]}): {empty} empty')
    # the baseline period of a night (step05_B without a task, functions/night_baseline.py)
    if 'baseline' in table.columns:
        for i, row in table.iterrows():
            if _empty(row['baseline']):
                continue
            if cfg.has_task:
                report.warning(section, f'row {i + 2} ({row["CHU_ID"]}): baseline filled, ignored with a '
                                        f'task (cfg.baseline gives it, around the events)')
                continue
            try:
                parse_period_cell(row['baseline'])
            except ValueError as error:
                report.error(section, f'row {i + 2} ({row["CHU_ID"]}): {error}')
    numbers = table.dropna(subset=['CHU_ID', 'patient_number']).groupby('patient_number')['CHU_ID'].unique()
    for number, subjects in numbers.items():
        if len(subjects) > 1:
            if isinstance(number, float) and number.is_integer():
                number = int(number)
            report.error(section, f'patient_number {number} given to several subjects {list(subjects)}: '
                                  f'they would be the same BIDS subject')
    # a session on several rows is one run per row (paths.table_runs): each names its recording
    for (sub, ses), rows in table.dropna(subset=['CHU_ID', 'session']).groupby(['CHU_ID', 'session'],
                                                                              sort=False):
        try:
            table_runs(rows)
        except ValueError as error:
            report.error(section, f'{sub} session {ses}: {error}')
    for name in ('include', 'exclude'):
        for sub, sessions in (getattr(cfg, name, None) or {}).items():
            rows = table[table['CHU_ID'] == sub]
            if rows.empty:
                report.error(section, f'cfg.{name} names {sub}, absent from the table')
                continue
            for ses in selected_sessions(sessions):
                if ses not in set(rows['session']):
                    report.error(section, f'cfg.{name} names {sub} session {ses}, absent from the table '
                                          f'(it has {sorted(rows["session"].tolist())})')
    if getattr(cfg, 'include', None) and getattr(cfg, 'exclude', None):
        report.warning(section, 'cfg.include and cfg.exclude both filled in: exclude is ignored')
    # the nights of cfg.sleep_night_runs: keyed by the CHU_ID of the table, otherwise never read
    try:
        nights = table.dropna(subset=['CHU_ID', 'session'])[['CHU_ID', 'session']]
        for message in unmatched_night_runs(getattr(cfg, 'sleep_night_runs', None),
                                            nights.itertuples(index=False, name=None)):
            report.error(section, f'cfg.sleep_night_runs: {message} - this night would be '
                                  f'scored with every run as the night proper')
    except ValueError:
        pass        # a setting of the wrong form, or a session not a number: reported elsewhere
    return table


def selected(cfg, table):
    """The rows of `table` cfg.include / cfg.exclude keep (as paths.load_patient_info, silently)."""
    if cfg.include:
        return table[_selection_mask(table, cfg.include)]
    if cfg.exclude:
        return table[~_selection_mask(table, cfg.exclude)]
    return table


# ======================================================================
# The recordings
# ======================================================================

def check_recordings(cfg, table, report):
    """Check every recording the selection keeps, and the files of its row."""
    section = 'Files'
    for name in ('data_path',):
        if not os.path.isdir(getattr(cfg, name, '') or ''):
            report.error(section, f'cfg.{name} = {getattr(cfg, name, None)!r}: no such folder')
            return
    parent = os.path.dirname(os.path.normpath(cfg.dest_dir or ''))
    if not cfg.dest_dir or not os.path.isdir(parent):
        report.error(section, f'cfg.dest_dir = {cfg.dest_dir!r}: its parent folder does not exist')
    for (sub, session), rows in selected(cfg, table).groupby(['CHU_ID', 'session'], sort=False):
        ses = str(int(session)).zfill(2)
        where = f'{sub} ses-{ses}'
        sub_dir = os.path.join(cfg.data_path, str(sub))
        if not os.path.isdir(sub_dir):
            report.error(section, f'{where}: no folder {sub_dir}')
            continue
        row = rows.iloc[0]
        anat = os.path.join(sub_dir, str(row['anat_file']))
        if not _empty(row['anat_file']) and not os.path.isfile(anat):
            report.error(section, f'{where}: anatomy file {anat} not found')
        if 'recording_anat_file' in row and not _empty(row['recording_anat_file']):
            named = os.path.join(sub_dir, str(row['recording_anat_file']).strip())
            if not os.path.isfile(named):
                report.error(section, f'{where}: table named like the recordings {named} not found '
                                      f'(column recording_anat_file)')
        label = f"sub-{str(row['patient_number']).zfill(2)}"
        subject_out = os.path.join(cfg.dest_dir or '', label)
        if not _empty(row['anat_file']):
            # step01 wrote the table of the electrode names next to the anatomy file before it wrote it
            # in dest_dir: one left there is no longer read
            old = os.path.join(os.path.dirname(anat), legacy_names_table_name(anat))
            new = names_table_path(subject_out, label)
            if os.path.isfile(old) and not os.path.isfile(new):
                report.warning(section, f'{where}: {old} is no longer read: step01 reads the electrode '
                                        f'names decided in {new} - move it there')
        ses_dir = os.path.join(sub_dir, f'ses-{ses}')
        if not os.path.isdir(ses_dir):
            report.error(section, f'{where}: no folder {ses_dir}')
            continue
        try:
            runs = table_runs(rows)
        except ValueError:
            continue                    # reported with the table
        if not runs:
            files = session_folder_recordings(ses_dir)
            if not files:
                report.error(section, f'{where}: ieeg_file empty, and no recording of a supported format '
                                      f'{supported_formats()} in {ses_dir}')
            runs = [(f, str(i + 1).zfill(2)) for i, f in enumerate(files)]
        # the behavioural file of each row: of each run when the session takes several rows
        for _, row in rows.iterrows():
            label = where + (f" ({row['ieeg_file']})" if len(rows) > 1 else '')
            if not _empty(row['behav_file']):
                behav = os.path.join(ses_dir, str(row['behav_file']))
                if not os.path.isfile(behav):
                    made = os.path.isdir(os.path.join(ses_dir, BEHAV_BLOCKS_DIR))
                    report.error(section, f'{label}: behavioural file {behav} not found'
                                 + (f' - its {BEHAV_BLOCKS_DIR} folder holds the logs of the blocks: '
                                    f'run concatenate_behavior.py to write it' if made else ''))
            elif cfg.has_task:
                report.warning(section, f'{label}: no behavioural file - step02 compares nothing')
            if 'channel_map_file' in row and not _empty(row['channel_map_file']):
                _check_channel_map(os.path.join(sub_dir, str(row['channel_map_file']).strip()),
                                   os.path.join(ses_dir, str(row['ieeg_file']).strip())
                                   if not _empty(row.get('ieeg_file')) else None, label, report)
        copies_dir = os.path.join(subject_out, f'ses-{ses}')
        for data_file, run in runs:
            _check_recording(cfg, os.path.join(ses_dir, data_file), f'{where} run {run}', report)
            if _has_step01_copy(ses_dir, data_file) and not _has_step01_copy(copies_dir, data_file):
                report.warning(section, f'{where} run {run}: the EDF copy of {data_file} is beside the '
                                        f'recording, where step01 no longer reads it: move it to '
                                        f'{copies_dir}, or step01 copies the recording again')
        _check_run_entries(cfg, [run for _, run in runs], where, report)


def _check_channel_map(path, recording, label, report):
    """The channel map of a row (column channel_map_file): there, readable, and naming inputs of its
    recording when the row names one (channels.read_channel_map, apply_channel_map)."""
    section = 'Files'
    if not os.path.isfile(path):
        report.error(section, f'{label}: channel map {path} not found (column channel_map_file)')
        return
    try:
        mapping = read_channel_map(path)
    except ValueError as error:
        report.error(section, f'{label}: {error}')
        return
    if not recording or not (os.path.isfile(recording) or is_source_recording(recording)):
        return  # no recording named, or reported missing by _check_recording
    try:
        names = set(parse_source_header(recording)['ch_names'])
    except Exception:
        return  # reported by _check_recording
    found = [i for i in mapping if i in names]
    if not found:
        report.error(section, f'{label}: none of the {len(mapping)} inputs of the channel map {path} is a '
                              f'channel of {os.path.basename(recording)}')
    elif len(found) < len(mapping):
        report.warning(section, f'{label}: {len(mapping) - len(found)} of the {len(mapping)} inputs of the '
                                f'channel map are not channels of {os.path.basename(recording)}')


def _check_run_entries(cfg, runs, where, report):
    """The runs of a session that cfg.instructions or cfg.run_labels, given run by run, leave out."""
    for name in ('instructions', 'run_labels'):
        keyed = by_run(name, getattr(cfg, name), text_allowed=True)
        if keyed and not isinstance(keyed, str):
            absent = [run for run in runs if run not in keyed]
            if absent:
                report.warning('Settings', f'{where}: cfg.{name} has no entry for run(s) {absent} - '
                                           f'nothing written for them')


def _check_recording(cfg, path, where, report):
    section = 'Files'
    if not (os.path.isfile(path) or is_source_recording(path)):
        report.error(section, f'{where}: recording {path} not found')
        return
    if source_format(path) not in supported_formats():
        report.error(section, f'{where}: {os.path.basename(path)} is not of a format the pipeline '
                              f'reads {supported_formats()}')
        return
    try:
        header = parse_source_header(path)
    except Exception as error:
        report.error(section, f'{where}: the header of {os.path.basename(path)} cannot be read: {error}')
        return
    sfreq = float(max(header['sfreq_per_ch']))
    duration = float(max(n / f for n, f in zip(header['n_samples_per_ch'], header['sfreq_per_ch'])))
    rate = float(cfg.down_freq) if cfg.down_freq and cfg.down_freq < sfreq else sfreq
    # channels in another unit (a polygraphy montage's SpO2 in '%', pulse in bpm): copied as
    # recorded by step01 if dict_chans or the anatomy file keeps them, dropped otherwise
    other = [f'{name} ({unit or "no unit"})' for name, unit in zip(header['ch_names'], header['unit_per_ch'])
             if voltage_unit_factor(unit) is None]
    report.recordings.append(f'{where}  {os.path.basename(path)}  {len(header["ch_names"])} channels, '
                             f'{sfreq:g} Hz, {duration / 60:.1f} min'
                             + (f'; not in a voltage unit: {", ".join(other)}' if other else ''))
    if source_format(path) == '.dat' and cfg.has_task and not cfg.event_code_dat:
        report.error('Settings', f'{where}: a BCI2000 .dat with a task, and cfg.event_code_dat empty')
    if getattr(cfg, 'freqs', None):
        try:
            # envelope_decimation itself, not check_envelope_down_freq: that one logs a line per recording
            envelope_decimation(rate, cfg.envelope_down_freq, check_freqs(None, cfg.freqs, rate))
        except ValueError as error:
            # check_freqs names cfg.freqs itself, envelope_decimation names only envelope_down_freq
            message = str(error) if str(error).startswith('cfg.') else f'cfg.{error}'
            report.error(section, f'{where} ({rate:g} Hz after step01): {message}')


def check_all(cfg):
    """The settings, the table and the recordings of the module `cfg` (cfg.py as written, completed
    here), in one Report."""
    report = Report()
    if not check_settings(cfg, report):
        return report
    table = check_table(cfg, report)
    if table is not None:
        check_recordings(cfg, table, report)
    return report
