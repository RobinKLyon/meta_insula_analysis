"""step01: the recordings it copies, and the passes that need the user (step01_clean_and_export_edf.py).

What step01 learns about each recording travels in a Recording, whose `status` says how far it got:

    copied    its EDF copy existed before this run of step01: not made again
    to_copy   its EDF copy is to be made
    opened    its header read (pass 1)
    ready     its channels chosen (pass 1); then its period too, with crop_manually (pass 2)
    done      its EDF copy written (pass 3, in the script)
    failed    left out of the passes after the one it failed in; reported in the summary (runs.py)

The functions are the passes that need the user, in the order the script calls them. The copies
themselves (pass 3) are written out in the script.
"""
from contextlib import contextmanager
from dataclasses import dataclass

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from .bci2000 import register_dat_reader
from .channels import ChannelRules, apply_channel_map, decide_electrode_names
from .cleaning import copy_channels, get_aux_channels, kept_channels, session_channel_differences
from .electrode_matching import NamesToDecide
from .paths import get_sub_session_paths, sessions_of
from seegma.io.export import open_recording
from seegma.preprocess.crop import crop_manually

__all__ = ['Step01Settings', 'Recording', 'on_recording', 'list_recordings', 'open_recordings', 'choose_channels',
           'check_session_channels', 'report_names_left', 'choose_periods']


@dataclass
class Step01Settings:
    """The settings of step01, gathered once by the script (`s = func.Step01Settings.from_cfg(cfg)`)
    and passed to the passes and the copy.

    rules               how the channels are named, typed and kept (channels.ChannelRules)
    crop_manually       whether the period to keep is marked by hand (cfg.crop_manually)
    crop_display_chans  the channels the crop window shows (cfg.crop_display_chans)
    down_freq           the rate of the EDF copy, None for the recording's (cfg.down_freq)
    thresh_extremes     the samples beyond this voltage are interpolated (cfg.thresh_extremes)
    event_code_dat      the state a BCI2000 .dat records its triggers in (cfg.event_code_dat), and
    original_mapping    the names of its codes (cfg.original_mapping): what its reader needs
    """
    rules: ChannelRules = None
    crop_manually: bool = False
    crop_display_chans: object = None
    down_freq: object = None
    thresh_extremes: float = None
    event_code_dat: object = None
    original_mapping: object = None

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of step01 of the configuration a step loaded (func.load_config)."""
        return cls(rules=ChannelRules.from_cfg(cfg), crop_manually=bool(cfg.crop_manually),
                   crop_display_chans=cfg.crop_display_chans, down_freq=cfg.down_freq, thresh_extremes=cfg.thresh_extremes,
                   event_code_dat=cfg.event_code_dat, original_mapping=cfg.original_mapping)


@dataclass
class Recording:
    """One recording of the selected sessions, and what the passes of step01 learn about it."""
    sub: str                # CHU_ID
    session: object
    run: str
    data_file: str          # its file name, in the session folder
    subject_id: str         # the anonymised subject number
    paths: dict             # every path of the run (paths.get_sub_session_paths)
    status: str             # how far it got: see the module docstring
    source: dict = None     # open_recording: its header, and the channels and period to copy
    to_drop: list = None    # get_aux_channels: the channels left out of the copy,
    declared: list = None   # those kept that cfg.dict_chans / cfg.stim_chans declare (not contacts),
    renames: dict = None    # {channel: name} of the contacts written under the anatomy's electrode name,
    types: dict = None      # {channel: mne type} of the channels kept


@contextmanager
def on_recording(runs, r, count=False, start=False):
    """The work of one recording, in its step01 log: an error is logged and recorded
    (runs.recording), the recording marked 'failed', and the step goes on with the next one.

    Yields the logger of its log: begun with the header of the step (start=True, the first time
    the recording is worked on) or written on (runs.resume). count=False: a pass that is not the last,
    whose success does not yet count the recording as processed.
    """
    with runs.recording(r.sub, r.session, r.run, r.data_file, count=count):
        try:
            if start:
                logger = runs.start(r.sub, r.subject_id, r.session, r.run, r.paths['log1'])
            else:
                logger = runs.resume(r.paths['log1'])
            yield logger
        except Exception:
            r.status = 'failed'
            raise


def list_recordings(patients_info, layout, runs):
    """A Recording for every recording of the subjects and sessions selected, with its paths: 'copied'
    when its EDF copy exists, 'to_copy' otherwise. A session whose recordings cannot be listed is
    recorded as failed, and left out."""
    recordings = []
    for sub in np.unique(patients_info['CHU_ID']):
        for session in sessions_of(patients_info, sub):  # each once, even on several rows
            # its recordings and their run numbers, in the order of time (paths.get_session_runs)
            for data_file, run in runs.of_session(patients_info, sub, session):
                with runs.recording(sub, session, run, data_file, count=False):
                    # every path of the run; creates its BIDS and derivatives folders, and its log
                    subject_id, paths, _ = get_sub_session_paths(patients_info, sub, session, run,
                                                                 data_file, layout)
                    status = 'copied' if os.path.isfile(paths['edf']) else 'to_copy'
                    recordings.append(Recording(sub, session, run, data_file, subject_id, paths, status))
    return recordings


def open_recordings(recordings, s, runs):
    """Read the header of every recording to copy, its log begun: 'opened'. `s`: Step01Settings.
    A recording given a channel map (the preproc table's `channel_map_file`) has its channels renamed
    after the contact of their input (channels.apply_channel_map)."""
    to_copy = [r for r in recordings if r.status == 'to_copy']
    setup_logger('main - step01').info(
        f'step01, pass 1/3: the electrode names of the {len(to_copy)} recording(s) to copy')
    # A BCI2000 .dat holds no trigger marker, only a state recorded at every sample: its reader needs
    # the state to read (cfg.event_code_dat) and the names of its codes (cfg.original_mapping). The
    # other formats store markers, copied as they are (bci2000.py)
    register_dat_reader(s.event_code_dat, s.original_mapping)
    for r in to_copy:
        with on_recording(runs, r, start=True):
            r.source = open_recording(r.paths['data_file'])  # its header only: no signal read
            if r.paths.get('channel_map'):
                # channels named after the inputs of the amplifier: under the contact names from here
                # on, which every later pass and the copy then use. Read by index, the signal is unchanged
                r.source['ch_names'] = apply_channel_map(r.paths['log1'], r.source['ch_names'],
                                                         r.paths['channel_map'])
            r.status = 'opened'


def choose_channels(recordings, rules, runs):
    """The electrode names, then the channels kept, of every recording opened: 'ready'.

    The names are decided once per subject, on all its recordings to copy together
    (channels.decide_electrode_names, functions/electrode_matching.py). Returns the recordings of
    the subjects whose names are left to decide (report_names_left): they are not copied, each of
    their recordings failed, and the other subjects go on.
    """
    subjects = {}  # one anatomy file, one decision
    for r in recordings:
        if r.status == 'opened':
            subjects.setdefault((r.sub, r.paths['anat']), []).append(r)
    names_left = []
    for (sub, anat_path), rs in subjects.items():
        names_table = rs[0].paths['names_table']
        first = rs[0]  # the decision is logged in the log of its first recording
        # once a copy of the subject exists, made from the decisions, they are no longer reopened
        locked = any(x.status == 'copied' for x in recordings if (x.sub, x.paths['anat']) == (sub, anat_path))
        decided, waiting = False, False
        with on_recording(runs, first):
            try:
                # each recording by its session and run, written in the table and the figure: its
                # name may hold the CHU_ID or the date (redaction.py)
                decide_electrode_names(first.paths['log1'],
                                       {f'ses-{str(int(r.session)).zfill(2)} run-{r.run}': r.source['ch_names']
                                        for r in rs},
                                       anat_path, names_table, rules, locked=locked,
                                       recording_anat=first.paths.get('recording_anat'))
            except NamesToDecide:  # rows of the names table to fill, or the window closed without Done
                names_left += rs
                waiting = True
                raise
            decided = True
        if not decided:
            # the failure is recorded on the first recording: each other one has its line in the summary too
            for r in rs[1:]:
                with on_recording(runs, r):
                    if waiting:
                        raise NamesToDecide(f'electrode names left to decide, with those of ses-{first.session} '
                                            f'{first.data_file}: {names_table}')
                    raise RuntimeError(f'the electrode names of {sub} were not decided: see the failure of '
                                       f'ses-{first.session} {first.data_file}')
            continue
        for r in rs:
            with on_recording(runs, r):
                # decide_names=False: the names were decided just above, they are only checked here
                r.to_drop, r.declared, r.renames, r.types = get_aux_channels(
                    r.paths['log1'], r.source['ch_names'], rules, r.paths['anat'], r.paths['names_table'],
                    decide_names=False)
                r.status = 'ready'
    return names_left


def check_session_channels(recordings, s, rules, runs):
    """The runs of a session must hold the same channels, at the same rate and in the same unit
    (cleaning.session_channel_differences), those already copied included: those of a session where
    they differ are not copied ('failed'). A stimulus channel only some runs have is only a warning.
    `s`: Step01Settings (down_freq), `rules`: ChannelRules."""
    sessions = {}
    for r in recordings:
        if r.status in ('copied', 'ready'):
            sessions.setdefault((r.sub, r.session), []).append(r)
    for rs in sessions.values():
        new = [r for r in rs if r.status == 'ready']  # the runs of the session to copy now
        if len(rs) < 2 or not new:  # a single run: nothing to compare; nothing new: checked when copied
            continue
        channels = {}  # {run: {channel name: (type, unit, rate)}}, as its EDF copy holds them, or will
        for r in rs:
            with on_recording(runs, r):
                if r.status == 'copied':
                    channels[r.run] = copy_channels(r.paths['log1'], r.paths['edf'], rules)
                else:
                    channels[r.run] = kept_channels(r.source, r.to_drop, r.declared, r.renames,
                                                    r.types, rules.naming, s.down_freq)
        if len(channels) < len(rs):  # a run failed above, reported: nothing to compare
            for r in new:
                r.status = 'failed'  # none of the session is copied
            continue
        errors, warnings = session_channel_differences(channels)
        for r in new:  # reported in the log of every run to copy
            with on_recording(runs, r) as logger:
                for warning in warnings:
                    logger.warning(f'The runs of the session differ: {warning}')
                if errors:
                    raise ValueError(f"The runs of ses-{r.session} of {r.sub} do not hold the same "
                                     f"channels, and are scored and analysed together: "
                                     + '; '.join(errors) + '. Check the recordings, the anatomy file, '
                                     'cfg.dict_chans and cfg.stim_chans: nothing of the session was copied.')
                logger.info(f"The {len(rs)} runs of the session hold the same channels"
                            + (' (but the stimulus channels above)' if warnings else ''))


def report_names_left(names_left):
    """The electrode names left to decide, at the end of the step: their subjects were not copied, the
    others were. List the names tables to fill in; their recordings are failures in the summary."""
    if not names_left:
        return
    tables = sorted({r.paths['names_table'] for r in names_left})
    setup_logger('main - step01').error(
        f'Electrode names left to decide for {len(tables)} subject(s), not copied. '
        f'Decide them, then run step01 again: ' + ''.join(f'\n    {table}' for table in tables))


def choose_periods(recordings, s, rules, runs):
    """The period of interest of every recording ready, marked by hand in the mne browser
    (seegma.preprocess.crop), recording after recording. The choice is saved (paths['crop']).
    `s`: Step01Settings (crop_display_chans), `rules`: ChannelRules (naming, stim_chans)."""
    ready = [r for r in recordings if r.status == 'ready']
    setup_logger('main - step01').info(
        f'step01, pass 2/3: the period of interest of the {len(ready)} recording(s) to copy')
    for r in ready:
        with on_recording(runs, r):
            r.source = crop_manually(r.source, r.paths['crop'], rules.naming,
                                     s.crop_display_chans, rules.stim_chans)
