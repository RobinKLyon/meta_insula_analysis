from dataclasses import dataclass, field

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from .triggers import TRIAL_STATUSES
from .anatomy import load_anat_table
from seegma.bids import (write_bids_run, acquisition_system, contact_positions, check_positions_space,
                         hardware_filters, software_filters, note_interpolated_channels,
                         note_channel_status, complete_events_tsv, write_dataset_info, note_in_scans,
                         remove_lock_files, PARTICIPANT_COLUMNS)
from seegma.io.tables import position_column
from ._cfg_defaults import of_run
from .channels import ChannelRules, classify_channels, set_channel_types
from .channel_quality import get_latest_channels_removed, bad_channel_reasons

__all__ = ['BidsSettings', 'Step04Settings', 'check_events_kept', 'create_bids_dataset']


@dataclass(frozen=True)
class BidsSettings:
    """What the BIDS dataset says beyond the signal: the settings of cfg.py step04 writes, which the
    step script gathers once (`bids = func.BidsSettings.from_cfg(cfg)`) and passes on.

    study               the name of the dataset, in dataset_description.json
    task, has_task      the task name, and whether it has events (cfg.has_task, derived)
    coord_frame, coord_space, coord_desc   the space of the contact positions (electrodes.tsv)
    hardware_filters    the amplifier's filters when the source file does not say (ieeg.json)
    thresh_extremes     the extreme-value threshold step01 used, reported as a software filter
    task_description    the TaskDescription of ieeg.json
    instructions        the Instructions of ieeg.json: one text, or {run: text}
    manufacturer        the Manufacturer of ieeg.json (the acquisition system), when the
                        recording does not state it (seegma.bids.acquisition_system)
    electrode_manufacturer   the ElectrodeManufacturer of ieeg.json
    run_labels          {run: label}, the run_label column of scans.tsv
    events_tsv          what is added to events.tsv (seegma.bids.complete_events_tsv)
    authors             the authors of dataset_description.json
    """
    task: str
    study: str = ''
    has_task: bool = False
    coord_frame: object = None
    coord_space: str = ''
    coord_desc: str = ''
    hardware_filters: dict = field(default_factory=dict)
    thresh_extremes: object = None
    task_description: str = ''
    manufacturer: str = 'n/a'
    electrode_manufacturer: str = ''
    events_tsv: object = None
    authors: object = None
    instructions: object = ''
    run_labels: object = None

    @classmethod
    def from_cfg(cls, cfg):
        """The BIDS settings of the configuration a step loaded (func.load_config)."""
        return cls(task=cfg.task, study=cfg.study, has_task=cfg.has_task, coord_frame=cfg.coord_frame,
                   coord_space=cfg.coord_space, coord_desc=cfg.coord_desc,
                   hardware_filters=cfg.hardware_filters, thresh_extremes=cfg.thresh_extremes,
                   task_description=cfg.task_description, manufacturer=cfg.manufacturer,
                   electrode_manufacturer=cfg.electrode_manufacturer,
                   events_tsv=cfg.events_tsv,
                   authors=cfg.authors, instructions=cfg.instructions,
                   run_labels=cfg.run_labels)


@dataclass(frozen=True)
class Step04Settings:
    """The settings of step04, gathered once by the script (`s = func.Step04Settings.from_cfg(cfg)`).

    rules       how the channels are named, typed and kept (ChannelRules)
    bids        what the BIDS dataset says beyond the signal (BidsSettings)
    line_freq   the line noise frequency (Hz): PowerLineFrequency of ieeg.json
    """
    rules: ChannelRules
    bids: BidsSettings
    line_freq: float

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of step04 of the configuration a step loaded (func.load_config)."""
        return cls(rules=ChannelRules.from_cfg(cfg), bids=BidsSettings.from_cfg(cfg), line_freq=cfg.line_freq)


def _anatomy_of_copy(log_path, raw, anat_path, names_table, rules):
    """The anatomy table of the EDF copy, checked against it first.

    The check is channels.classify_channels, with the electrode names as step01 decided them: none
    is decided here, and the step stops if one is left to decide. Step01 has already left out every
    channel it does not keep, so nothing should be left to drop: if something is, the anatomy file
    or the cfg changed since the copy was written, and the step stops - the copy goes into the BIDS
    dataset as it is, so its channels have to be the right ones.
    """
    logger = setup_logger('functions - anatomy_of_copy', log_path)
    _types, to_drop = classify_channels(log_path, list(raw.ch_names), rules, anat_path=anat_path,
                                        names_table=names_table, decide_names=False, renamed=True)
    if to_drop:
        logger.error(f'Channels of the EDF copy that step01 would no longer keep: {to_drop}')
        raise ValueError(f'The EDF copy holds {len(to_drop)} channel(s) the anatomy file and the cfg '
                         f'no longer keep ({to_drop[:5]}{"..." if len(to_drop) > 5 else ""}): one of them '
                         f'changed after step01. Delete the copy and run step01 again, then step03.')
    anat = load_anat_table(log_path, anat_path)
    if anat is None:
        logger.error(f'{anat_path} does not exist or is not a file.')
        raise FileNotFoundError(
            f'The anatomy file {anat_path} does not exist. It gives the contact coordinates of '
            f'the montage, and must be there before the pipeline runs.')
    return anat


def _participant_values(log_path, patients_info, sub):
    """{column: value} of the preproc table's participant columns (seegma.bids.PARTICIPANT_COLUMNS:
    age, sex, hand, weight, height) for one subject, for participants.tsv.

    The subject has one row per session, and a column may be filled in on only one of them: the
    first non-empty value is taken, from whichever row holds it. The table may name its columns with
    stray spaces (' sex'), as csv exports often do.
    """
    logger = setup_logger('functions - participant_values', log_path)
    row = patients_info[patients_info['CHU_ID'] == sub]
    if row.empty:
        logger.warning(f'{sub} not found in the preproc table: participants.tsv left as it is')
        return {}
    available = {str(c).strip().lower(): c for c in row.columns}
    absent = [c for c in PARTICIPANT_COLUMNS if c not in available]
    if absent:
        logger.info(f'Not in the preproc table, left n/a in participants.tsv: {absent} (the columns '
                    f'must be named exactly {list(PARTICIPANT_COLUMNS)})')
    values = {}
    for column in PARTICIPANT_COLUMNS:
        if column not in available:
            continue
        filled = [str(v).strip() for v in row[available[column]] if pd.notna(v) and str(v).strip()]
        if not filled:
            continue
        values[column] = filled[0]
        if len(set(filled)) > 1:
            logger.warning(f'{sub}: the rows of the preproc table disagree on {column!r} '
                           f'({sorted(set(filled))}): {filled[0]!r} written')
    if not values:
        logger.info(f'The preproc table holds none of {PARTICIPANT_COLUMNS} for {sub}')
    return values


def _ieeg_reference(log_path, patients_info=None, sub=None):
    """The reference of the raw recording, for the REQUIRED iEEGReference field of ieeg.json.

    Never guessed from the file: a Micromed name ("o'1-G2") gives the amplifier SOCKET, not
    which contact was plugged into it - 'z12', say - and that is what a reader needs. BIDS wants
    the scheme or the reference contact, which only the experimenter knows.

    Read from the 'ieeg_reference' column of the preproc table, one value per patient: the reference
    contact is chosen at implantation, so it is a property of the SUBJECT, not of the study - which
    is why it is not in cfg.
    """
    logger = setup_logger('functions - ieeg_reference', log_path)
    if patients_info is not None and sub is not None:
        row = patients_info[patients_info['CHU_ID'] == sub]
        columns = {str(c).strip().lower(): c for c in row.columns}
        if not row.empty and 'ieeg_reference' in columns:
            value = row.iloc[0][columns['ieeg_reference']]
            if pd.notna(value) and str(value).strip():
                logger.info(f'iEEGReference: {str(value).strip()!r} (preproc table, {sub})')
                return str(value).strip()
    logger.warning(
        "iEEGReference written as n/a, which BIDS REQUIRES to be filled in: add an "
        "'ieeg_reference' column to the preproc table, one value per patient - the contact plugged "
        "into the amplifier's reference socket, or the scheme used ('bipolar', 'left mastoid').")
    return 'n/a'


def check_events_kept(log_path, bids_path, has_task):
    """Stop a configuration without a task from writing over the run of a task's BIDS dataset.

    Two cfg.py may share a BIDS root and differ in their pipeline only - the task one, and one
    without a task that takes the continuous envelopes of the same recording (step05_B). The second
    has no events to write, and step04 would rewrite the run without those of the first: refused
    when the run already has an events.tsv written for a task (it has a trial_status column; the
    markers of a night, which mne-bids writes too, have none). Its step05_B needs no step04 of its
    own: the BIDS dataset of the task configuration is the one it reads.
    """
    if has_task:
        return
    events = bids_path.copy().update(suffix='events', extension='.tsv')
    if os.path.isfile(events.fpath) and 'trial_status' in pd.read_csv(events.fpath, sep='\t', nrows=0).columns:
        logger = setup_logger('functions - check_events_kept', log_path)
        logger.error(f'{events.fpath} exists and this cfg.py has no task')
        raise ValueError(f'{events.fpath} holds the events of a task and this cfg.py has no task: '
                         f'step04 would rewrite the run without them. With this cfg.py, run step05_B '
                         f'only (it reads the BIDS dataset as it is); to rewrite the run, use the '
                         f"task's cfg.py.")


def create_bids_dataset(log_path, raw, paths, rules, bids, patients_info=None, sub=None, subject_id=None):
    """Write one run of the BIDS dataset (seegma.bids.write_bids_run) from what the earlier steps
    left, then complete it.

    Gathered here, because they are the pipeline's: the channel types (cfg.dict_chans), the contact
    positions (the anatomy file, checked against the copy), the bad channels marked in step03, the
    events of step02 (when cfg.has_task), the amplifier filters (the source file, or
    cfg.hardware_filters), what step01 did to the signal (its reports), the reference contact and the
    participant columns of the preproc table. `rules`: the channel rules (channels.ChannelRules);
    `bids`: what the dataset says beyond the signal (BidsSettings).
    """
    logger = setup_logger('functions - create_bids_dataset', log_path)
    check_events_kept(log_path, paths['bids'], bids.has_task)
    ieeg_reference = _ieeg_reference(log_path, patients_info, sub)
    # The channels already carry their final names (step01): they are only typed, and placed by the
    # anatomy file - which also checks that the copy holds exactly the channels step01 keeps.
    set_channel_types(log_path, raw, rules)
    anat = _anatomy_of_copy(log_path, raw, paths['anat'], paths['names_table'], rules)
    # the space cfg.coord_space declares must be the one the anatomy file's column says (MNI or MRI)
    check_positions_space(position_column(anat), bids.coord_space, bids.coord_desc)
    positions = contact_positions(raw.ch_names, anat, rules.naming)

    # Bad channels were marked during step03 (check_data_quality); load and apply them here.
    if not os.path.isfile(paths['bad_channels']):
        logger.error(f"{paths['bad_channels']} does not exist: run step03 first")
        raise FileNotFoundError(f"No bad-channels file for this run ({paths['bad_channels']}): run "
                                f"step03 first, then this step.")
    bads = get_latest_channels_removed(log_path, paths['bad_channels'])
    logger.info(f"Loaded bad channels marked in step03: {bads}")

    # The events step02 computed, written to BIDS. A recording with no task has no events file, and
    # the BIDS dataset then holds the continuous signal only.
    events = event_desc = None
    if bids.has_task and not os.path.isfile(paths['events_file']):
        logger.error(f"{paths['events_file']} does not exist: run step02 first")
        raise FileNotFoundError(f"cfg names triggers, but there is no events file for this run "
                                f"({paths['events_file']}): run step02 first, then this step.")
    if bids.has_task:
        ev = pd.read_csv(paths['events_file'])
        events = ev[['sample', 'prev', 'code']].to_numpy().astype(int)
        event_desc = {int(c): str(n) for c, n in zip(ev['code'], ev['name'])}
        logger.info(f'{len(events)} events read from {paths["events_file"]}', extra={'to_console': False})

    source = paths.get('data_file')
    run = paths['bids'].run
    # the system that made the recording: what it states (Neuralynx), else cfg.manufacturer
    system = acquisition_system(source, bids.manufacturer)
    events_id = write_bids_run(
        raw, paths['bids'], positions, coord_frame=bids.coord_frame,
        coord_space=bids.coord_space, coord_desc=bids.coord_desc,
        bads=bads, events=events, event_desc=event_desc,
        hardware=hardware_filters(source, bids.hardware_filters),
        software=software_filters(raw.info['sfreq'], paths['nans'], paths['extremes'],
                                  bids.thresh_extremes, paths['bids'].root, source),
        ieeg_reference=ieeg_reference, task_description=bids.task_description,
        instructions=of_run('instructions', bids.instructions, run), manufacturer=system['Manufacturer'],
        electrode_manufacturer=bids.electrode_manufacturer,
        model_name=system.get('ManufacturersModelName', ''),
        software_versions=system.get('SoftwareVersions', ''))

    note_channel_status(paths['bids'], bad_channel_reasons(log_path, paths['bad_channels_tsv'], bads,
                                                           paths.get('scalp_night')),
                        'bad-channel reason')
    note_interpolated_channels(paths['bids'], paths['nans'], paths['extremes'], bids.thresh_extremes, source)
    if events_id is not None:
        behav = pd.read_csv(paths['behav_output']) if os.path.isfile(paths['behav_output']) else None
        complete_events_tsv(paths['bids'], pd.read_csv(paths['events_file']), behav,
                            bids.events_tsv, TRIAL_STATUSES)
    if bids.run_labels:
        note_in_scans(paths['bids'], 'run_label', of_run('run_labels', bids.run_labels, run),
                      'The part of the protocol the run records (cfg.run_labels of the pipeline)')
    if patients_info is not None:
        write_dataset_info(paths['bids'].root, subject_id, bids.study, bids.authors,
                           _participant_values(log_path, patients_info, sub))
    remove_lock_files(paths['bids'].root)
    del raw  # free variables to avoid memory issues
    gc.collect()

