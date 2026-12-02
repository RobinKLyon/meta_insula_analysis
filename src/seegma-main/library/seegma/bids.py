"""
Writing an iEEG-BIDS dataset, one run at a time, with mne-bids - and filling in what it leaves out.

    write_bids_run              the run: montage, bad channels, events, ieeg.json, coordinate space
    contact_positions           {channel: [x, y, z] mm} from an anatomy table (Contact, MNI or MRI)
    check_positions_space       the coordinate space declared agrees with the anatomy table's column
    hardware_filters / software_filters   HardwareFilters and SoftwareFilters of ieeg.json
    note_interpolated_channels  status_description of channels.tsv: the samples repaired before
    note_channel_status         status_description of channels.tsv: a note per channel (why it is bad)
    complete_events_tsv         events.tsv / events.json: duration, channel, trial, behaviour columns
    note_in_scans               a column of scans.tsv (and scans.json): a value of the run
    write_dataset_info          dataset_description.json and participants.tsv

What mne-bids 0.19 gets wrong or leaves out, and is corrected here, is written in each function:
positions written in metres (write_positions_in_mm), a coordinate space guessed among thirteen
(set_coordinate_space), lock files left on Windows (remove_lock_files), filters not written.

Provenance: preprocessing/functions/bids.py (Flore Boscher). The pipeline's create_bids_dataset
is split in two: this module writes a run from inputs already computed (write_bids_run), and the
pipeline gathers them - channel types from cfg.dict_chans, the anatomy checked against the copy, the
bad channels of step03, the events of step02, the participant columns and the reference contact of
its preproc table - and calls it. What changed on the way: no log_path (the ``seegma.bids``
logger); every cfg read is an argument (coord_frame, coord_space, coord_desc, hardware filters,
thresh, events_tsv, task name, authors); the paths dict gives way to the run's BIDSPath and the
report paths; _coord_frame, _set_coordinate_space, _write_positions_in_mm, _remove_lock_files,
_source_sfreq, _hardware_filters, _note_interpolated_channels are public without their underscore,
_step01_processing is software_filters; write_dataset_info takes the participant's values instead
of reading the preproc table. The descriptions written to events.json no longer name cfg fields.
"""
import json
import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import mne
from mne_bids import BIDSPath, write_raw_bids, update_sidecar_json, make_dataset_description
from mne_bids.config import ALLOWED_SPACES, BIDS_COORD_FRAME_DESCRIPTIONS

from .io.formats import parse_source_header, read_source_acquisition_system, read_source_hardware_filters
from .io.tables import parse_coordinates, position_column
from .naming import normalise_channel_name

__all__ = ["write_bids_run", "contact_positions", "write_positions_in_mm", "PARTICIPANT_COLUMNS",
           "SUPPORTED_COORD_FRAMES", "check_coord_frame", "UNKNOWN_SPACE", "set_coordinate_space",
           "NATIVE_SPACES", "check_positions_space",
           "write_dataset_info", "note_in_scans", "remove_lock_files", "source_sfreq", "hardware_filters",
           "acquisition_system",
           "note_interpolated_channels", "note_channel_status", "software_filters", "RESERVED_EVENT_COLUMNS",
           "check_events_tsv_config", "complete_events_tsv"]

logger = logging.getLogger(__name__)


# ======================================================================
# The run
# ======================================================================

def write_bids_run(raw, bids_path, positions_mm, coord_frame=None, coord_space='', coord_desc='',
                   bads=None, events=None, event_desc=None, hardware=None, software=None,
                   ieeg_reference=None, task_description='', instructions='', manufacturer='n/a',
                   electrode_manufacturer='', model_name='', software_versions=''):
    """Write one run of an iEEG-BIDS dataset from a recording whose channels are already typed.

    raw          : the recording, read lazily from an .edf (seegma.io.edf.load_edf_copy):
                   mne-bids COPIES that file without loading it (allow_preload=False). Its channel
                   types and raw.info['line_freq'] must be set.
    bids_path    : mne_bids.BIDSPath of the run (subject, session, task, acquisition, run, datatype,
                   root).
    positions_mm : {channel: [x, y, z]} in MILLIMETRES (contact_positions), in `coord_frame`
                   (check_coord_frame) and the template `coord_space`, described by `coord_desc`
                   (set_coordinate_space). Written in mm to electrodes.tsv (write_positions_in_mm).
    bads         : the bad channels, status 'bad' in channels.tsv.
    events, event_desc : an mne events array (n, 3) and {code: name}, written as events.tsv (None:
                   continuous recording only). Returns the event_id written, or None.
    hardware     : HardwareFilters of ieeg.json (hardware_filters), also the low_cutoff / high_cutoff
                   of channels.tsv (low_cutoff n/a when it has no HighPass: not known);
                   software: its SoftwareFilters (software_filters).
    ieeg_reference : the REQUIRED iEEGReference (the reference contact or scheme); None writes 'n/a'.
    task_description, instructions : TaskDescription and Instructions of ieeg.json (RECOMMENDED),
                   left out when empty.
    manufacturer : Manufacturer of ieeg.json, the acquisition system ('Micromed'), RECOMMENDED;
                   'n/a' when not known (acquisition_system: the recording, else the declaration).
    model_name, software_versions : ManufacturersModelName ('ATLAS') and SoftwareVersions
                   ('Pegasus 2.3.1') of ieeg.json, RECOMMENDED; left out when empty.
    electrode_manufacturer : ElectrodeManufacturer of ieeg.json ('DIXI'), RECOMMENDED; left out
                   when empty.

    The lock files mne-bids leaves on Windows are removed (remove_lock_files). The pipeline's step04
    then completes events.tsv (complete_events_tsv), channels.tsv (note_interpolated_channels) and the
    dataset files (write_dataset_info).
    """
    logger.info(f'Number of channels in data file: {len(raw.ch_names)}', extra={'to_console': False})

    # Constructing montage with channels coordinates and adding it to the file
    try:
        logger.info('Set montage for BIDS', extra={'to_console': False})
        # mne works in METRES; the anatomy file gives millimetres. Handed over as they are, the
        # positions would be 1000 times too far apart for mne, and written as metres in BIDS.
        seeg_montage = {ch: np.asarray(pos) / 1000 for ch, pos in positions_mm.items() if ch in raw.ch_names}
        digmontage = mne.channels.make_dig_montage(ch_pos=seeg_montage,
                                                  coord_frame=check_coord_frame(coord_frame))
        types = dict(zip(raw.ch_names, raw.get_channel_types()))
        missing = [ch for ch, kind in types.items()
                   if kind in ('seeg', 'ecog', 'dbs', 'eeg') and ch not in seeg_montage]
        # mne would also warn that the montage has no fiducials (nasion...): contact positions have none
        with mne.utils.use_log_level('error'):
            raw.set_montage(digmontage, on_missing='ignore')
        contacts = [ch for ch in missing if types[ch] != 'eeg']
        if contacts:
            logger.warning(f'No position for {len(contacts)} contact(s), n/a in electrodes.tsv: {contacts}')
        if len(missing) > len(contacts):
            logger.info(f'No position for the scalp EEG: {[ch for ch in missing if types[ch] == "eeg"]}',
                        extra={'to_console': False})
    except Exception as e:
        logger.error(f"Could not set montage for BIDS dataset: {e}", exc_info=True)
        raise

    if bads is not None:
        raw.info['bads'] = list(bads)
        logger.info(f"Bad channels: {raw.info['bads']}", extra={'to_console': False})

    events_id = None
    if events is not None:
        raw.set_annotations(mne.annotations_from_events(events=events, event_desc=event_desc, sfreq=raw.info['sfreq']))
        events_id = {name: int(code) for code, name in event_desc.items()}
        logger.info(f'Applied {len(events)} events with event_id {events_id}', extra={'to_console': False})

    # The filters of the AMPLIFIER: in ieeg.json (HardwareFilters, below), and in the low_cutoff /
    # high_cutoff columns of channels.tsv, which mne-bids reads from raw.info
    _set_info_cutoffs(raw, hardware)

    # Everything set above - types, montage, bad channels, events, line frequency - lives in
    # raw.info / raw.annotations and goes into the sidecar files mne-bids writes around the copy.
    # format must stay 'auto': any explicit format, 'EDF' included, makes mne-bids 0.19 CONVERT the
    # file (write_raw_bids: `if format != "auto": ... convert = True`), i.e. load the whole recording
    # and re-encode it with one physical range per channel type.
    logger.info(f'Writing BIDS with events_id = {events_id}', extra={'to_console': False})
    try:
        write_raw_bids(raw, bids_path, allow_preload=False, format='auto', event_id=events_id,
                       overwrite=True)
        logger.info('BIDS created successfully (EDF copy copied as it is)', extra={'to_console': False})
    except Exception as e:
        logger.error(f"Failed to write BIDS: {e}", exc_info=True)
        raise
    _note_unknown_high_pass(bids_path, raw, hardware)

    # Add run and electrode information in the ieeg json file saved in BIDS
    sidecar = bids_path.copy().update(suffix=bids_path.datatype, extension='.json')
    if ieeg_reference is None:
        logger.warning('iEEGReference written as n/a, which BIDS REQUIRES to be filled in: give the '
                       'contact plugged into the reference socket, or the scheme used.')
    try:
        entries = {'iEEGReference': ieeg_reference or 'n/a',   # REQUIRED by BIDS
                   'Manufacturer': manufacturer or 'n/a'}
        # RECOMMENDED: written only when known
        for key, value in (('TaskDescription', task_description), ('Instructions', instructions),
                           ('ElectrodeManufacturer', electrode_manufacturer),
                           ('ManufacturersModelName', model_name), ('SoftwareVersions', software_versions)):
            if str(value or '').strip():
                entries[key] = str(value).strip()
        # mne-bids writes neither HardwareFilters (RECOMMENDED) nor a real SoftwareFilters
        if hardware:
            entries['HardwareFilters'] = hardware
        # What was done to the signal of the copy, 'n/a' when nothing
        if software:
            entries['SoftwareFilters'] = software
        update_sidecar_json(sidecar, entries=entries)
        logger.info(f"{sidecar} updated successfully with {entries}", extra={'to_console': False})
    except Exception as e:
        # without it, ieeg.json lacks iEEGReference, which BIDS requires: the run is not valid
        logger.error(f"Failed to update file {sidecar}: {e}", exc_info=True)
        raise

    set_coordinate_space(bids_path, str(coord_space or '').strip(), str(coord_desc or '').strip())
    write_positions_in_mm(bids_path, positions_mm)
    remove_lock_files(bids_path.root)
    return events_id

# ======================================================================
# Contact positions and coordinates
# ======================================================================

def contact_positions(ch_names, anat, convention):
    """The montage of a recording: {channel: [x, y, z]} for the contacts the anatomy table places,
    in MILLIMETRES, as the anatomy table gives them.

    `anat` is the anatomy table (columns Contact and MNI, or MRI when the positions are in the
    patient's own T1 - seegma.io.tables.position_column -, '[x, y, z]' strings); its contacts are
    named the way the channels are (seegma.naming.normalise_channel_name under `convention`)
    and matched case-insensitively. A contact nobody recorded is left out, and named in the log; so is
    a recorded contact whose position cannot be read ('n/a', empty): it goes to BIDS without one.
    Positions all within 1 of the origin are metres, not millimetres: ValueError.

    >>> import pandas as pd
    >>> from seegma.bids import contact_positions
    >>> anat = pd.DataFrame({'Contact': ['A1', 'A2', 'A3', 'B1'],
    ...                      'MNI': ['[1, 2, 3]', '[4, 5, 6]', 'n/a', '[7, 8, 9]']})
    >>> contact_positions(['A01', 'A02', 'A03', 'fz'], anat, 'plain')
    {'A01': [1.0, 2.0, 3.0], 'A02': [4.0, 5.0, 6.0]}
    """
    try:
        column = position_column(anat)
    except ValueError:
        logger.error('No contact positions in the anatomy file.')
        raise
    # The contacts of the anatomy, named the way the channels are
    by_name = {ch.lower(): ch for ch in ch_names}
    mni_coord, absent, unplaced = {}, [], []
    for contact, position in zip(anat['Contact'], parse_coordinates(anat[column].tolist())):
        try:
            name = normalise_channel_name(contact, convention) or contact
        except ValueError:
            name = contact
        ch = by_name.get(str(name).lower())
        if ch is None:
            absent.append(contact)
            continue
        if not np.all(np.isfinite(position)):
            unplaced.append(ch)
            continue
        mni_coord[ch] = [float(v) for v in position]
    if unplaced:
        logger.warning(f'{len(unplaced)} recorded contact(s) with no readable position in the anatomy '
                       f'file, written without one: {unplaced}')
    if absent:
        logger.info(f'{len(absent)} contact(s) of the anatomy file not recorded: {absent}',
                    extra={'to_console': False})
    # Positions are millimetres in the anatomy file, but the file may have been exported from mne,
    # which works in metres: every position within 1 of the origin is a brain 1000 times too small.
    # Written as they are, they would be declared in mm in BIDS without a word.
    if mni_coord and max(abs(v) for pos in mni_coord.values() for v in pos) < 1:
        logger.error('Contact positions of the anatomy file in metres, not millimetres')
        raise ValueError(f"The anatomy file's {column} column looks like metres (all {len(mni_coord)} "
                         f"positions within 1 of the origin, e.g. {next(iter(mni_coord.items()))}): it "
                         f"must be in millimetres. Multiply the positions by 1000.")
    logger.info(f'{len(mni_coord)} contacts placed by the anatomy file')
    return mni_coord


def write_positions_in_mm(bids_path, positions_mm):
    """Write the contact positions of electrodes.tsv in millimetres, and say so in coordsystem.json.

    mne-bids 0.19 always writes them in metres, the unit mne works in (`unit = "m"` in
    _write_dig_bids, nothing to choose). BIDS allows m, mm or cm; millimetres are the unit of the
    anatomy file and of the MNI templates, the one people read. So the positions are written back
    from the anatomy file's own values - not multiplied by 1000, which would round them and, on a
    file a previous run already converted, multiply them twice - and iEEGCoordinateUnits is set to
    mm. mne_bids.read_raw_bids reads that unit and converts back to metres.
    """
    folder = Path(bids_path.directory)
    tsvs = sorted(folder.glob('*space-*_electrodes.tsv'))
    if not tsvs:
        return
    by_name = {str(ch).lower(): pos for ch, pos in positions_mm.items()}
    for tsv in tsvs:
        table = pd.read_csv(tsv, sep='\t', dtype=str, keep_default_na=False)
        placed = 0
        for i, name in enumerate(table['name']):
            pos = by_name.get(str(name).lower())
            if pos is None:
                continue                                # a contact with no position: n/a stays
            table.loc[i, ['x', 'y', 'z']] = [repr(float(v)) for v in pos]
            placed += 1
        table.to_csv(tsv, sep='\t', index=False, lineterminator='\n')
        logger.info(f'{tsv.name}: {placed} contact positions written in mm', extra={'to_console': False})
    for json_path in sorted(folder.glob('*space-*_coordsystem.json')):
        content = json.loads(json_path.read_text())
        content['iEEGCoordinateUnits'] = 'mm'
        json_path.write_text(json.dumps(content, indent=4))
        logger.info(f'{json_path.name}: iEEGCoordinateUnits = mm', extra={'to_console': False})


# Columns that describe the PARTICIPANT rather than the recording, and that BIDS knows in
# participants.tsv (the pipeline reads them from its preproc table; anything else in that table is
# pipeline bookkeeping - which file to read, which behaviour file - and has nothing to do there).
PARTICIPANT_COLUMNS = ('age', 'sex', 'hand', 'weight', 'height')


# Coordinate frames of the contact positions the pipeline can write to BIDS (see check_coord_frame)
SUPPORTED_COORD_FRAMES = ('mni_tal',)


def check_coord_frame(frame=None):
    """The mne coordinate frame the contact positions are in, checked ('mni_tal' when None).

    This is a mne notion - which geometric frame the x, y, z are expressed in. Only 'mni_tal'
    (positions normalised to a template) is supported, because it is the only frame mne-bids 0.19
    writes for iEEG as the pipeline calls it: its MNE_TO_BIDS_FRAMES table turns 'mni_tal' into
    'fsaverage', which set_coordinate_space then corrects. The other frames mne knows do not work:
      - 'mri', 'mri_voxel', 'unknown': no BIDS frame, so mne-bids writes no electrodes.tsv and no
        coordsystem.json at all - the dataset silently loses the contact positions;
      - 'ras': write_raw_bids raises unless called with acpc_aligned=True;
      - 'mri_voxel' is moreover voxel indices of one image, not positions: it needs the T1 to be
        converted (mne_bids.convert_montage_to_ras);
      - 'head' becomes CapTrak, a scalp EEG frame.
    Positions in the patient's own space would need that support written first.

    >>> from seegma.bids import check_coord_frame
    >>> check_coord_frame(), check_coord_frame(' mni_tal ')
    ('mni_tal', 'mni_tal')
    """
    frame = str(frame or 'mni_tal').strip()
    if frame not in SUPPORTED_COORD_FRAMES:
        logger.error(f'coord_frame = {frame!r} is not supported')
        raise ValueError(f"coord_frame = {frame!r} is not supported: only "
                         f"contact positions normalised to a template are written, {SUPPORTED_COORD_FRAMES}. "
                         f"Positions in the patient's own space ('mri', 'ras', 'mri_voxel') would "
                         f"be left out of the BIDS dataset, or make its writing fail.")
    logger.info(f'Contact positions declared in the {frame!r} coordinate frame', extra={'to_console': False})
    return frame


# BIDS has no name for "unknown space": 'Other' is what it provides for a space that is not one
# of its listed templates, and it makes iEEGCoordinateSystemDescription mandatory - which is where
# the ignorance gets stated. Better that than a precise template name that may be the wrong one.
UNKNOWN_SPACE = 'Other'
UNKNOWN_SPACE_DESCRIPTION = ('Unknown. The contact positions are in the coordinate frame declared, '
                             'but the template they were normalised to was not declared (no '
                             'coordinate space and no description were given).')


def _coordinate_description(space, desc):
    """What goes in iEEGCoordinateSystemDescription, and where it comes from.

    `desc` first (cfg.coord_desc in the pipeline), for what a template name cannot say ("IntrAnat, module unknown"). Left
    empty - the normal case once coord_space names a template - the official BIDS description of
    that template is used: mne-bids ships the whole table, there is nothing to write by hand.
    """
    if desc:
        return desc, 'the description given'
    if space == UNKNOWN_SPACE:
        return UNKNOWN_SPACE_DESCRIPTION, 'nowhere (space unknown)'
    # the table mixes cases ('mni152nlin2009aSym'), so both sides are lowered
    official = {k.lower(): v for k, v in BIDS_COORD_FRAME_DESCRIPTIONS.items()}.get(space.lower())
    return (official, 'the BIDS description of that space') if official else ('n/a', 'nowhere')


# The BIDS spaces of positions that are NOT normalised to a template: the patient's own T1 (ScanRAS
# its scanner coordinates, ACPC the same once aligned on the anterior and posterior commissures),
# or 'Other', described. ('Pixels', a photograph, is no space for an anatomy file.)
NATIVE_SPACES = ('Other', 'ScanRAS', 'ACPC')


def check_positions_space(column, space, desc=''):
    """Stop when the coordinate space declared (`space`, cfg.coord_space in the pipeline) is not the
    one the positions of the anatomy table are in, as its column says (`column`,
    seegma.io.tables.position_column): BIDS would publish one space's coordinates under the name of another.

      - 'MRI', the patient's own T1 (create_anatomy_file_from_vera): the space must be one of
        NATIVE_SPACES ('' is UNKNOWN_SPACE, 'Other'), and `desc` (cfg.coord_desc) must say which T1
        - nothing else tells a reader of the dataset. A template name is refused.
      - 'MNI', a template: a native space ('ScanRAS', 'ACPC') is refused; 'Other' stays allowed,
        for a template BIDS does not list or that is not known.

    Only the name is checked: the numbers do not say which space they are in (a contact 20 mm in front
    of the origin is plausible in both). The positions are still given to mne-bids in the 'mni_tal'
    frame (check_coord_frame), the only one it writes for iEEG; set_coordinate_space then writes the
    space checked here.

    >>> from seegma.bids import check_positions_space
    >>> check_positions_space('MRI', 'Other', "VERA: scanner coordinates of the patient's T1")
    >>> check_positions_space('MRI', 'fsaverage')
    Traceback (most recent call last):
    ...
    ValueError: The anatomy file gives the contact positions in the patient's own T1 (column MRI), and coord_space = 'fsaverage' names a template: ...
    """
    space, desc = str(space or '').strip() or UNKNOWN_SPACE, str(desc or '').strip()
    if column == 'MRI':
        if space not in NATIVE_SPACES:
            problem = f'coord_space = {space!r} names a template'
        elif not desc:
            problem = 'coord_desc is empty'
        else:
            problem = None
        if problem:
            logger.error(f"Positions in the patient's own T1 (MRI column) and {problem}")
            raise ValueError(f"The anatomy file gives the contact positions in the patient's own T1 "
                             f"(column MRI), and {problem}: BIDS must be told which space and which "
                             f"T1. Set cfg.coord_space to one of {NATIVE_SPACES} ('ScanRAS' for VERA's "
                             f"scanner coordinates) and cfg.coord_desc to the T1 used, or give template "
                             f"positions in an MNI column.")
    elif column == 'MNI' and space in NATIVE_SPACES and space != UNKNOWN_SPACE:
        logger.error(f'Positions normalised to a template (MNI column) and coord_space = {space!r}')
        raise ValueError(f"coord_space = {space!r} names the patient's own space, but the anatomy file's "
                         f"MNI column holds positions normalised to a template. Set cfg.coord_space to "
                         f"that template (template_cfg.py lists them), or give native positions in "
                         f"an MRI column.")
    logger.info(f'Contact positions of the {column} column declared in the {space!r} space')


def set_coordinate_space(bids_path, space, desc=''):
    """Declare which coordinate space the contact positions are in, in the BIDS dataset.

    mne-bids derives it from the montage's frame: ours is 'mni_tal', which it writes as 'fsaverage'
    (= MNI305, the FreeSurfer average). Thirteen BIDS spaces map to that same mne frame - MNI305 and
    the MNI152 family among them - so mne-bids cannot tell which one a set of coordinates really
    comes from. Only the person who computed them can, hence `space` (cfg.coord_space in the pipeline).

    An empty `space` is NOT taken as "leave whatever mne-bids guessed": that guess names one precise
    template and has one chance in thirteen of being the right one. It is replaced by UNKNOWN_SPACE,
    which says plainly that the template is unknown, and `desc` is where the user says what IS known ("IntrAnat, but the normalisation module is not known").

    The correction is applied AFTER the writing rather than through BIDSPath(space=...): mne-bids
    would then put the entity in every filename, including '_ieeg.edf' and '_channels.tsv', where
    the BIDS specification does not allow it (space belongs to _electrodes and _coordsystem only).
    So the two files it does belong to are renamed, and the space they declare inside is corrected.
    """
    if not space:
        space = UNKNOWN_SPACE
        logger.warning(f'No coordinate space given (cfg.coord_space): declared as {UNKNOWN_SPACE!r}, '
                       f'the BIDS name for an unlisted space, rather than the template mne-bids would '
                       f'guess. Set cfg.coord_space once the template of the positions is known.')
    description, source = _coordinate_description(space, desc)
    if space not in ALLOWED_SPACES['ieeg']:
        logger.error(f'coord_space = {space!r} is not a BIDS coordinate space')
        raise ValueError(f'coord_space = {space!r} is not one of the coordinate spaces BIDS '
                         f'allows for iEEG: {sorted(ALLOWED_SPACES["ieeg"])}')
    folder = Path(bids_path.directory)
    written = {m.group(1) for p in folder.glob('*space-*')
               for m in [re.search(r'space-([A-Za-z0-9]+)', p.name)] if m}
    if not written:
        logger.info('No electrodes.tsv / coordsystem.json was written (no contact position): there '
                    'is no coordinate space to declare')
        return
    renamed = []
    for old in sorted(p for p in folder.glob('*space-*')):
        new = old.with_name(re.sub(r'space-[A-Za-z0-9]+', f'space-{space}', old.name))
        old.replace(new)
        renamed.append(new.name)
        if new.suffix == '.json':
            content = json.loads(new.read_text())
            if 'iEEGCoordinateSystem' in content:
                content['iEEGCoordinateSystem'] = space
                # the description mne-bids wrote is the one of the space it guessed: it no longer
                # applies, and BIDS requires a real one when the space is 'Other'
                content['iEEGCoordinateSystemDescription'] = description
            if 'SpatialReference' in content:
                content['SpatialReference'] = space
            new.write_text(json.dumps(content, indent=4))
    logger.info(f'Coordinate space declared as {space!r} in {renamed}, described from {source}', extra={'to_console': False})

# ======================================================================
# ieeg.json and channels.tsv
# ======================================================================

def source_sfreq(source_path):
    """The sampling rate of the SOURCE recording (the one most channels share), read from its
    header (seegma.io.formats); None when no source is given. The rate the pipeline's step01
    counted its corrections in.

    A source that cannot be read raises: ieeg.json would otherwise lose the down-sampling of
    SoftwareFilters, and only a warning in the log would say so."""
    if not source_path:
        return None
    rates = parse_source_header(source_path)['sfreq_per_ch']
    return float(pd.Series(rates).mode().iloc[0])


def acquisition_system(source_path, declared_manufacturer=None):
    """Manufacturer, ManufacturersModelName and SoftwareVersions of ieeg.json, as a dict (a key left
    out when not known; 'Manufacturer' always there, 'n/a' when nobody states it).

    Taken from the source file when its format states them (a Neuralynx folder: its AcquisitionSystem
    and ApplicationName - seegma.io.formats.read_source_acquisition_system), the
    Manufacturer from `declared_manufacturer` otherwise (cfg.manufacturer in the pipeline; 'n/a' or
    empty: not declared), as hardware_filters does with the filters. When both state it and disagree
    (case ignored), the file is kept and the log says so.

    >>> from seegma.bids import acquisition_system
    >>> acquisition_system('night.fif', 'Blackrock')
    {'Manufacturer': 'Blackrock'}
    """
    declared = str(declared_manufacturer or '').strip()
    declared = '' if declared.lower() == 'n/a' else declared
    from_file = read_source_acquisition_system(source_path) or {}
    stated = from_file.get('Manufacturer')
    if stated and declared and stated.lower() != declared.lower():
        logger.warning(f'The declared manufacturer {declared!r} (cfg.manufacturer) disagrees with the one '
                       f'{os.path.basename(str(source_path))} states, {stated!r}: the file is written to '
                       f'ieeg.json')
    if from_file:
        logger.info(f'Acquisition system read from the recording: {from_file}')
    system = dict(from_file)
    if not stated:
        system['Manufacturer'] = declared or 'n/a'
        logger.info(f"Manufacturer as declared: {system['Manufacturer']}", extra={'to_console': False})
    return system


def hardware_filters(source_path, declared=None):
    """HardwareFilters of ieeg.json: the filters of the AMPLIFIER, None when nobody states them.

    Each filter is taken from the source file when its format stores it (.trc, .edf, .vhdr:
    seegma.io.formats.read_source_hardware_filters): that is what this recording was really made
    with, session by session. From `declared` otherwise ({'HighPass': 0.15, 'LowPass': None}, in Hz,
    None for a filter not engaged; cfg.hardware_filters in the pipeline). When both state a filter
    and disagree, the file is kept and the log says so: the declaration is then wrong, or the
    setting changed.

    Three states per filter, written as BIDS allows (each filter an object, 'n/a' only for the
    whole field):
      - applied     : {'CutoffFrequency': hz};
      - not engaged : a high-pass at {'CutoffFrequency': 0}, as channels.tsv writes it (low_cutoff 0:
                      no high-pass); any other filter left out (a low-pass at 0 Hz would cut
                      everything);
      - unknown     : left out. A high-pass left out thus means unknown, and write_bids_run writes
                      low_cutoff 'n/a' for it.

    >>> from seegma.bids import hardware_filters
    >>> hardware_filters('night.fif', {'HighPass': None, 'LowPass': 300})
    {'HighPass': {'CutoffFrequency': 0.0}, 'LowPass': {'CutoffFrequency': 300.0}}
    """
    declared = dict(declared or {})
    from_file = read_source_hardware_filters(source_path) or {}
    differ = {name: (declared[name], from_file[name]) for name in declared
              if name in from_file and declared[name] != from_file[name]}
    if differ:
        logger.warning(f'The declared hardware filters disagree with the filters stated by '
                       f'{os.path.basename(source_path)}: {differ} (declared, file; None: not '
                       f'engaged). The file is written to ieeg.json')
    stated = {**declared, **from_file}
    if from_file:
        logger.info(f'Hardware filters read from the recording: {from_file}')
    as_declared = {name: hz for name, hz in declared.items() if name not in from_file}
    if as_declared:
        logger.info(f'Hardware filters as declared: {as_declared}')
    if 'HighPass' not in stated:
        logger.warning('Hardware high-pass not stated by the recording nor declared '
                       '(cfg.hardware_filters): low_cutoff is written n/a in channels.tsv')

    hardware = {}
    for name, hz in stated.items():
        if hz is not None:
            hardware[name] = {'CutoffFrequency': float(hz)}
        elif name == 'HighPass':
            hardware[name] = {'CutoffFrequency': 0.0}
    if not hardware:
        logger.info('HardwareFilters: nothing known, left out of ieeg.json')
    return hardware or None


def _set_info_cutoffs(raw, hardware):
    """Carry the amplifier's filters into raw.info, which mne-bids writes as the low_cutoff /
    high_cutoff columns of channels.tsv: the band the signal really holds is the narrower of the
    amplifier's and the EDF copy's. The copy states no high-pass (raw.info['highpass'] 0) and its
    Nyquist frequency as low-pass (sfreq / 2, below the anti-aliasing of step01's down-sampling
    when there was one), a true bound whatever the amplifier did."""
    hardware = hardware or {}
    high = hardware.get('HighPass')
    low = hardware.get('LowPass')
    with raw.info._unlock():
        if isinstance(high, dict) and high['CutoffFrequency'] > raw.info['highpass']:
            raw.info['highpass'] = float(high['CutoffFrequency'])
        if isinstance(low, dict) and low['CutoffFrequency'] < raw.info['lowpass']:
            raw.info['lowpass'] = float(low['CutoffFrequency'])
    logger.info(f"Band of the signal written to channels.tsv: {raw.info['highpass']:g} - "
                f"{raw.info['lowpass']:g} Hz", extra={'to_console': False})


def _note_unknown_high_pass(bids_path, raw, hardware):
    """low_cutoff 'n/a' in channels.tsv when nobody states the high-pass: mne-bids writes the number
    of raw.info['highpass'], whose 0 would say 'no high-pass' (BIDS) when it is not known. A high-pass
    raw.info states itself (a signal filtered before) is kept."""
    if 'HighPass' in (hardware or {}) or raw.info['highpass'] > 0:
        return
    tsv = bids_path.copy().update(suffix='channels', extension='.tsv').fpath
    table = pd.read_csv(tsv, sep='\t', dtype=str, keep_default_na=False)
    table['low_cutoff'] = 'n/a'
    table.to_csv(tsv, sep='\t', index=False, lineterminator='\n')
    logger.info(f'{os.path.basename(str(tsv))}: low_cutoff n/a, the high-pass is not known')


def note_interpolated_channels(bids_path, path_nans, path_extremes, thresh, source_path=None):
    """Say, in the status_description column of channels.tsv, which channels step01 interpolated and
    how much: 'interpolated in step01: 5 samples above 1000 V (2.4 ms)'. A channel the cleaning
    could not repair, because more than 3/4 of a chunk of it was beyond the threshold, was set to 0
    (seegma.preprocess.cleaning.replace_extremes): its note says so ('set to 0 in step01, too few
    valid samples to interpolate from: ...') and its status becomes bad.

    `path_nans` / `path_extremes` are the reports of seegma.preprocess.cleaning (as the
    pipeline's step01 passes them to seegma.io.export.clean_and_export_edf), `thresh` the
    threshold (V) it was given, `source_path` the recording it read, for its sampling rate.

    Written by note_channel_status: whatever status_description already holds is kept, the note
    added after it.

    Read from the per-channel summaries written beside those reports (*_summary.csv),
    which exist only when it corrected something. The samples are counted at the SOURCE rate, which
    is also given as a duration, the one readable whatever the rate of the copy. ieeg.json says what
    the interpolation is (SoftwareFilters); this says where it happened.
    """
    notes, zeroed = {}, set()
    sfreq = None
    for report, what in ((path_nans, 'NaN samples'), (path_extremes, f'samples above {thresh:g} V')):
        summary = report.replace('.csv', '_summary.csv')
        if not os.path.isfile(summary):
            continue
        sfreq = sfreq or source_sfreq(source_path)
        table = pd.read_csv(summary)
        if 'n_zeroed' not in table.columns:
            table['n_zeroed'] = 0
        for ch, n, n_zero in table[['Channel', 'n_samples', 'n_zeroed']].itertuples(index=False):
            def duration(samples):
                seconds = samples / sfreq if sfreq else None
                return '' if seconds is None else (f' ({1000 * seconds:.3g} ms)' if seconds < 1
                                                   else f' ({seconds:.1f} s)')
            parts = notes.setdefault(str(ch), {'interpolated': [], 'zeroed': []})
            if n - n_zero > 0:
                parts['interpolated'].append(f'{int(n - n_zero)} {what}{duration(n - n_zero)}')
            if n_zero > 0:
                parts['zeroed'].append(f'{int(n_zero)} {what}{duration(n_zero)}')
                zeroed.add(str(ch))
    text = {}
    for ch, parts in notes.items():
        said = []
        if parts['interpolated']:
            said.append('interpolated in step01: ' + ', '.join(parts['interpolated']))
        if parts['zeroed']:
            said.append('set to 0 in step01, too few valid samples to interpolate from: '
                        + ', '.join(parts['zeroed']))
        text[ch] = '; '.join(said)
    note_channel_status(bids_path, text, 'interpolation', bad=zeroed)


def note_channel_status(bids_path, notes, what='status', bad=()):
    """Write `notes` ({channel: text}) in the status_description column of the run's channels.tsv,
    after whatever it already holds ('; ' between). `what` names the notes in the log. The channels
    of `bad` get the status bad as well.

    status_description is where BIDS puts what affects the quality of a channel's data, "meant to
    explain why the channel was declared bad in the status column"; description says what the
    channel IS (its type), and is left as mne-bids wrote it.
    """
    if not notes:
        return
    tsv = bids_path.copy().update(suffix='channels', extension='.tsv').fpath
    table = pd.read_csv(tsv, sep='\t', dtype=str, keep_default_na=False)
    noted = []
    for i, name in enumerate(table['name']):
        if name in notes:
            before = table.loc[i, 'status_description']
            note = notes[name]
            table.loc[i, 'status_description'] = f'{before}; {note}' if before not in ('', 'n/a') else note
            if name in bad:
                table.loc[i, 'status'] = 'bad'
            noted.append(name)
    table.to_csv(tsv, sep='\t', index=False, lineterminator='\n')
    missing = sorted(set(notes) - set(noted))
    logger.info(f'{os.path.basename(str(tsv))}: {what} noted on {len(noted)} channel(s)'
                + (f'; not in the dataset: {missing}' if missing else ''), extra={'to_console': bool(missing)})


def software_filters(sfreq, path_nans, path_extremes, thresh, bids_root, source_path=None):
    """The SoftwareFilters of ieeg.json: what seegma.io.export.clean_and_export_edf did to the
    signal of the copy (`sfreq`, its rate), {} if nothing.

    Two things can have happened, and each is read from what the export LEFT rather than from the
    settings, which may have changed since:
      - a down-sampling (down_freq), by scipy.signal.resample_poly, whose polyphase FIR is an
        anti-aliasing low-pass at the new Nyquist frequency: the rate of the copy is compared with the
        rate of the source file (`source_path`), read from its header;
      - the replacement of invalid samples (NaNs, |x| > `thresh`) by a linear interpolation: the
        export writes a report (`path_nans`, `path_extremes`) only when it corrected something. The
        reports are named relative to `bids_root`.
    """
    software = {}
    source_rate = source_sfreq(source_path)
    if source_rate is None:
        logger.warning('No source recording given: a down-sampling in step01, if any, is not '
                       'declared in SoftwareFilters')
        source_rate = sfreq
    if sfreq < source_rate:
        software['Anti-aliasing low-pass (down-sampling)'] = {
            'Description': f'Down-sampled from {source_rate:g} to {sfreq:g} Hz by '
                           f'scipy.signal.resample_poly: polyphase FIR low-pass (Kaiser window, '
                           f'beta 5) at the new Nyquist frequency',
            'CutoffFrequency': f'{sfreq / 2:g} Hz'}
    # Only what was really corrected is named: step01 writes a report only when it corrected
    # something, so a recording with extreme values and no NaN does not claim NaNs. The reports are
    # given from the root of the BIDS dataset, where a reader can find them (derivatives/...)
    corrected = [(report, what) for report, what in
                 ((path_nans, 'NaNs'), (path_extremes, f'samples above {thresh:g} V in absolute value'))
                 if os.path.isfile(report)]
    if corrected:
        root = str(bids_root)
        summary = path_extremes.replace('.csv', '_summary.csv')
        zeroed = os.path.isfile(summary) and 'n_zeroed' in pd.read_csv(summary, nrows=0).columns
        software['Interpolation of invalid samples'] = {
            'Description': f'{" and ".join(what for _k, what in corrected)} replaced by a linear '
                           f'interpolation of their valid neighbours'
                           + ('; a channel with more than 3/4 of a chunk of its samples beyond the '
                              'threshold could not be interpolated and was set to 0 there (status bad '
                              'in channels.tsv)' if zeroed else '')
                           + '; the channels concerned, and how much, are in the status_description '
                             'column of channels.tsv',
            'Report': [os.path.relpath(report, root).replace(os.sep, '/') for report, _w in corrected]}
    logger.info(f'SoftwareFilters: {software if software else "n/a (signal left as recorded)"}', extra={'to_console': False})
    return software

# ======================================================================
# events.tsv
# ======================================================================

def _event_duration(name, pulse, behav_row, durations, behav):
    """The duration (s) of one event, per events_tsv['duration'] - None for n/a.

    The trigger's entry when it has one: a number of seconds, the column of the behaviour that gives
    it trial by trial (in s), {'column': c, 'values': {category: seconds}} when that column holds
    categories (short / long), or None (unknown). Without an entry, the duration measured on the
    stimulus channel for an event read on one, unknown otherwise."""
    if name in durations:
        rule = durations[name]
        if rule is None:
            return None
        if isinstance(rule, (str, dict)):
            if behav is None or behav_row is None:
                return None
            if isinstance(rule, str):
                value = pd.to_numeric(behav.iloc[behav_row][rule], errors='coerce')
            else:
                value = rule['values'].get(str(behav.iloc[behav_row][rule['column']]))
            return None if value is None or pd.isna(value) else float(value)
        return float(rule)
    return None if pd.isna(pulse) else float(pulse)


# Columns events.tsv holds whatever the behaviour: those BIDS defines, and those the pipeline adds
RESERVED_EVENT_COLUMNS = {'onset', 'duration', 'trial_type', 'value', 'sample', 'response_time',
                          'HED', 'stim_file', 'channel', 'trial', 'trial_status', 'correction'}


def check_events_tsv_config(events_tsv, behav):
    """What events.tsv gets beyond the events, checked against the behaviour (one row per trial, or
    None): ({trigger: duration rule}, {behaviour column: description}).

    `events_tsv` (cfg.events_tsv in the pipeline) = {'duration': {trigger or tuple of triggers: rule},
    'columns': {behaviour column: description}}; a rule is a number of seconds, a behaviour column
    (s), {'column': c, 'values': {category: seconds}}, or None (n/a). A duration read from the
    behaviour must be a number (s). The error messages name it cfg.events_tsv, as the pipeline's
    users write it.

    >>> from seegma.bids import check_events_tsv_config
    >>> check_events_tsv_config({'duration': {('stim', 'probe'): 0.6}}, None)
    ({'stim': 0.6, 'probe': 0.6}, {})
    """
    conf = events_tsv or {}
    unknown = set(conf) - {'duration', 'columns'}
    if unknown:
        logger.error(f'cfg.events_tsv has unknown key(s) {sorted(unknown)}')
        raise ValueError(f"cfg.events_tsv has unknown key(s) {sorted(unknown)}: expected 'duration' "
                         f"and 'columns'.")
    # Triggers sharing a duration are given together, as a tuple of names (a list cannot be a key of
    # a dict): ('visual_stim', 'AV_stim', 'audio_stim'): 0.6. Each gets it, and none may get two
    durations = {}
    for key, rule in (conf.get('duration') or {}).items():
        for name in (key if isinstance(key, tuple) else (key,)):
            if name in durations:
                logger.error(f"cfg.events_tsv['duration'] gives {name!r} two durations")
                raise ValueError(f"cfg.events_tsv['duration'] gives the trigger {name!r} two durations: "
                                 f"name it once.")
            durations[str(name)] = rule
    columns = dict(conf.get('columns') or {})
    taken = sorted(set(columns) & RESERVED_EVENT_COLUMNS)
    if taken:
        logger.error(f"cfg.events_tsv['columns'] names {taken}, columns events.tsv already has")
        raise ValueError(f"cfg.events_tsv['columns'] names {taken}, which events.tsv already holds "
                         f"(BIDS columns, or those the pipeline adds: {sorted(RESERVED_EVENT_COLUMNS)}). "
                         f"Give that behavioural column another name in cfg.columns_behav (e.g. "
                         f"'duration_cond'), and run step02 again.")
    for name, rule in durations.items():
        if isinstance(rule, dict) and (set(rule) != {'column', 'values'} or not isinstance(rule['values'], dict)):
            logger.error(f"cfg.events_tsv['duration'][{name!r}] = {rule!r} is malformed")
            raise ValueError(f"cfg.events_tsv['duration'][{name!r}] = {rule!r}: a duration read from "
                             f"categories is {{'column': <column of columns_behav>, 'values': "
                             f"{{category: seconds}}}}, e.g. {{'column': 'duration_cond', 'values': "
                             f"{{'short': 0.6, 'long': 1}}}}.")
    behav_columns = {r if isinstance(r, str) else r['column'] for r in durations.values()
                     if isinstance(r, (str, dict))}
    wanted = sorted(behav_columns | set(columns))
    if wanted and behav is None:
        logger.warning(f'cfg.events_tsv names behavioural columns {wanted}, but there is no '
                       f'behaviour for this recording: they are written n/a')
    elif wanted:
        missing = [c for c in wanted if c not in behav.columns]
        if missing:
            logger.error(f'cfg.events_tsv names {missing}, absent from the behaviour saved by step02')
            raise ValueError(f'cfg.events_tsv names the column(s) {missing}, which the behaviour saved '
                             f'by step02 does not hold. Its columns are {list(behav.columns)} (the '
                             f'keys of cfg.columns_behav).')
        for name, rule in durations.items():
            if isinstance(rule, dict):
                found = {str(v) for v in behav[rule['column']].dropna().unique()}
                unknown = sorted(found - {str(k) for k in rule['values']})
                if unknown:
                    logger.warning(f"cfg.events_tsv['duration'][{name!r}]: the categories {unknown} of "
                                   f"{rule['column']!r} have no duration: written n/a")
            if isinstance(rule, str) and pd.to_numeric(behav[rule], errors='coerce').isna().all():
                logger.error(f"cfg.events_tsv['duration'][{name!r}] = {rule!r} holds no number")
                raise ValueError(f"cfg.events_tsv['duration'][{name!r}] = {rule!r}: this behavioural "
                                 f"column holds no number (e.g. {list(behav[rule].dropna().unique()[:3])}), "
                                 f"and a duration is in seconds. For categories, give "
                                 f"{{'column': {rule!r}, 'values': {{category: seconds}}}}; otherwise a "
                                 f"number of seconds, or None (n/a).")
    for column, description in columns.items():
        if not description:
            logger.warning(f'events.tsv column {column!r} has no description in cfg.events_tsv: '
                           f'events.json will only say where it comes from')
    return durations, columns


def complete_events_tsv(bids_path, events, behav=None, events_tsv=None, trial_statuses=None):
    """Complete the events.tsv mne-bids wrote, and describe what was added in events.json.

    mne-bids writes onset, duration (0 for every event), trial_type (the trigger name), value (its
    code) and sample. Added from `events`, the events table of the pipeline's step02 (columns
    sample, code, behav_trial, pulse_duration_s, channel, trial_status), matched on (sample, value):
      - duration : per events_tsv['duration'] (see _event_duration); n/a when unknown - 0 would
                   say the event is instantaneous;
      - channel  : the stimulus channel an event was detected on (BIDS column), n/a for an event
                   read from the markers of the recording file;
      - trial, trial_status : the behavioural trial of the event and its status (triggers.assign_trials);
      - correction : 'added' for a trigger rebuilt from the behaviour, 'removed' for one taken out
                     (the pipeline's step02 trigger corrections), n/a for the others - and for an
                     events table that has no `correction` column;
      - the behavioural columns of events_tsv['columns'] (rows of `behav`), on every event of a trial.
    `trial_statuses` ({status: description}) documents trial_status in events.json.
    """
    tsv = bids_path.copy().update(suffix='events', extension='.tsv').fpath
    if not os.path.isfile(tsv):
        logger.warning(f'No events.tsv in the dataset ({tsv}): nothing to complete')
        return
    ev = events
    durations, columns = check_events_tsv_config(events_tsv, behav)
    if 'behav_trial' not in ev:
        logger.error('The events table has no trial column: written by an older step02')
        raise ValueError('The events table (the events file of step02) does not say which trial each '
                         'event belongs to: it was written before this version. Run step02 again, '
                         'then this step.')
    by_key = {(int(s), int(c)): row for s, c, row in zip(ev['sample'], ev['code'], ev.itertuples())}

    table = pd.read_csv(tsv, sep='\t', dtype=str, keep_default_na=False)
    added = {k: [] for k in ['duration', 'channel', 'trial', 'trial_status', 'correction', *columns]}
    unmatched = 0
    for sample, value, name in zip(table['sample'], table['value'], table['trial_type']):
        row = by_key.get((int(float(sample)), int(float(value))))
        if row is None:
            unmatched += 1
            for k in added:
                added[k].append('n/a')
            continue
        trial = int(row.behav_trial)
        behav_row = trial - 1 if trial > 0 and behav is not None and trial <= len(behav) else None
        duration = _event_duration(name, row.pulse_duration_s, behav_row, durations, behav)
        added['duration'].append('n/a' if duration is None else f'{duration:.4g}')
        added['channel'].append(row.channel if isinstance(row.channel, str) and row.channel else 'n/a')
        added['trial'].append(str(trial) if trial > 0 else 'n/a')
        added['trial_status'].append(row.trial_status if isinstance(row.trial_status, str) else 'n/a')
        correction = getattr(row, 'correction', None)    # absent from an events table without corrections
        added['correction'].append(correction if isinstance(correction, str) and correction else 'n/a')
        for column in columns:
            value_ = behav.iloc[behav_row][column] if behav_row is not None else None
            if value_ is None or pd.isna(value_):
                added[column].append('n/a')
            elif isinstance(value_, float) and value_.is_integer():
                added[column].append(str(int(value_)))    # pandas reads 1 as 1.0 next to a missing value
            else:
                added[column].append(str(value_))
    for column, values in added.items():
        table[column] = values
    # BIDS wants onset and duration first; the columns mne-bids wrote keep their order
    order = ['onset', 'duration'] + [c for c in table.columns if c not in ('onset', 'duration')]
    table[order].to_csv(tsv, sep='\t', index=False, lineterminator='\n')
    if unmatched:
        logger.warning(f'{unmatched} row(s) of events.tsv not found in the events file of step02: '
                       f'their added columns are n/a')

    # events.json: what each added column means (BIDS: additional columns SHOULD be described)
    sidecar = str(tsv)[:-len('.tsv')] + '.json'
    content = json.loads(Path(sidecar).read_text()) if os.path.isfile(sidecar) else {}
    content['duration'] = {**content.get('duration', {}), 'Description': (
        'Duration of the event (s): from the behavioural file or a fixed value, or measured on the '
        'stimulus channel for an event detected on one; n/a when unknown'), 'Units': 's'}
    content['channel'] = {'Description': 'Stimulus channel the event was detected on; n/a for an event '
                                         'read from the markers of the recording file'}
    content['trial'] = {'Description': 'Behavioural trial the event belongs to: its row in the '
                                       'behavioural file, from 1; n/a for an event of no trial'}
    content['trial_status'] = {'Description': 'Status of the trial the event belongs to',
                               'Levels': {**(trial_statuses or {}), 'n/a': 'event of no trial'}}
    content['correction'] = {'Description': 'Correction made to the triggers of the recording',
                             'Levels': {'added': 'trigger missing in the recording, rebuilt from the '
                                                 'behavioural file (onset on the recording clock)',
                                        'removed': 'trigger with no behavioural trial, taken out of '
                                                   'the analyses (trial_status removed)',
                                        'n/a': 'trigger as recorded'}}
    for column, description in columns.items():
        content[column] = {'Description': description or f'Column {column!r} of the behavioural file'}
    Path(sidecar).write_text(json.dumps(content, indent=4))
    logger.info(f'{os.path.basename(str(tsv))}: duration, channel, trial, trial_status, correction'
                + (f' and {list(columns)}' if columns else '') + ' written, described in events.json', extra={'to_console': False})

# ======================================================================
# Dataset level
# ======================================================================

def note_in_scans(bids_path, column, value, description):
    """Write `value` in the `column` of the session's scans.tsv, on the row of the run `bids_path`,
    and describe the column in scans.json.

    BIDS allows scans.tsv columns of one's own, described in its sidecar: what is known of each run
    beforehand and holds for the whole run (the pipeline: cfg.run_labels, 'psychom' / 'nap'). The
    other runs keep their value, 'n/a' when they have none. Called after write_bids_run, since
    write_raw_bids writes the row of the run - and rewrites it, value lost, when the run is written
    again.
    """
    scans = BIDSPath(subject=bids_path.subject, session=bids_path.session, suffix='scans',
                     extension='.tsv', root=bids_path.root).fpath
    if not scans.is_file():
        raise FileNotFoundError(f'{scans} not found: write the run first (write_bids_run)')
    table = pd.read_csv(scans, sep='	', dtype=str, keep_default_na=False)
    prefix = bids_path.copy().update(suffix=None, extension=None).basename + '_'
    row = table['filename'].map(lambda f: Path(f).name.startswith(prefix))
    if not row.any():
        raise ValueError(f'{scans} has no row for {prefix[:-1]}: write the run first (write_bids_run)')
    if column not in table.columns:
        table[column] = 'n/a'
    table.loc[row, column] = value or 'n/a'
    table.to_csv(scans, sep='	', index=False)
    sidecar = scans.with_suffix('.json')
    content = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    content[column] = {'Description': description}
    sidecar.write_text(json.dumps(content, indent=4))
    logger.info(f'{scans.name}: {column} = {value!r} for {prefix[:-1]}', extra={'to_console': False})
    remove_lock_files(bids_path.root)


def write_dataset_info(bids_root, subject_id, name, authors=None, participant=None):
    """Fill in what mne-bids leaves '[Unspecified]' or 'n/a' at the dataset level.

      - dataset_description.json: its Name (`name`: the pipeline gives the study) and its Authors.
        Left to mne-bids, they come out as '[Unspecified]' and two placeholder authors, which a
        published dataset should not carry.
      - participants.tsv: `participant`, {column: value} for the columns of PARTICIPANT_COLUMNS
        (age, sex, hand, weight, height) - the pipeline takes them from its preproc table. mne-bids
        fills that file from raw.info['subject_info'], which a recording read from EDF simply does
        not have, so the row came out as 'n/a' throughout. The columns not given stay 'n/a'.

    Called after the run is written (write_bids_run), since write_raw_bids creates both files.
    """
    root = bids_root

    # --- dataset_description.json
    # Not caught: the dataset would keep the placeholders of mne-bids, and only the log would say so
    authors = authors or None
    make_dataset_description(path=root, name=name, authors=authors, overwrite=True)
    logger.info(f'dataset_description.json: Name={name!r}, Authors={authors}', extra={'to_console': False})

    # --- participants.tsv
    values = dict(participant or {})
    if not values:
        logger.info(f'No participant information for sub-{subject_id}: participants.tsv left as it is')
        remove_lock_files(root)
        return
    participants = Path(root) / 'participants.tsv'
    if not participants.is_file():
        logger.warning(f'{participants} not found: nothing to fill in')
        remove_lock_files(root)
        return
    table = pd.read_csv(participants, sep='\t', dtype=str).fillna('n/a')
    mask = table['participant_id'] == f'sub-{subject_id}'
    if not mask.any():
        logger.warning(f'sub-{subject_id} not found in {participants}: nothing to fill in')
        remove_lock_files(root)
        return
    for column, value in values.items():
        if column not in table.columns:
            table[column] = 'n/a'
        table.loc[mask, column] = value
    table.to_csv(participants, sep='\t', index=False)
    logger.info(f'participants.tsv: {values} written for sub-{subject_id}', extra={'to_console': False})
    # These two writes went through mne-bids' file locking as well: clear what it left behind.
    remove_lock_files(root)


def remove_lock_files(bids_root):
    """Delete the empty '.lock' files mne-bids leaves in the dataset ON WINDOWS.

    Since 0.18, mne-bids wraps every file it writes in a filelock, held on a neighbouring
    '<file>.lock' (its own words: "Lock files are left behind to avoid race conditions during
    concurrent operations"). What happens next depends on the platform, and only one of them leaves
    anything behind:
      - POSIX (filelock._unix): the lock file is unlinked on release, so nothing accumulates;
      - WINDOWS (filelock._windows): release only unlocks and closes the descriptor - the file stays.
    Hence an empty file beside every file written, which makes the dataset look duplicated and which
    the BIDS validator reports as not belonging to the specification.

    Removing them cannot break the mutual exclusion they provide. Windows refuses to delete a file
    another process holds open (PermissionError), so a lock in use simply survives the sweep, which
    skips it. And a concurrent unlink is a case filelock handles by design - it does exactly that
    itself on POSIX, and its acquire loop detects a lock taken on an unlinked file and starts over.
    """
    removed, kept = 0, []
    for lock in Path(bids_root).rglob('*.lock'):
        try:
            lock.unlink()
            removed += 1
        except OSError as e:      # still held by another process, or read-only
            kept.append(f'{lock.name} ({e.__class__.__name__})')
    if removed or kept:
        logger.info(f'{removed} lock file(s) left by mne-bids removed from {bids_root}'
                    + (f'; still held, left alone: {kept}' if kept else ''))


# ======================================================================
# Validation
# ======================================================================

#: How to install the validator (the Deno one the BIDS project distributes); validate_dataset
#: runs it only when it is found, and never installs anything
VALIDATOR_INSTALL = 'deno install -ERWN -g -n bids-validator jsr:@bids/validator'


def validate_dataset(bids_root, report_path=None, executable='bids-validator', timeout=1800):
    """Run the BIDS validator on `bids_root`, if it is installed: (valid, report).

    `valid` is True when the validator exits with status 0, False otherwise, and None when there
    is no `executable` on the PATH (the report then says how to install it, VALIDATOR_INSTALL) or
    it did not finish within `timeout` seconds. The report, the validator's own output, is also
    written to `report_path` when given and the validator ran (nothing is written when it is not
    installed: the report only says how to install it). Nothing here raises: a dataset the validator rejects is
    reported, not stopped, as each run of it has been written already.

    >>> import tempfile
    >>> from seegma.bids import validate_dataset
    >>> valid, report = validate_dataset(tempfile.mkdtemp(), executable='no-such-validator')
    >>> valid, report.startswith('no-such-validator not found')
    (None, True)
    """
    import shutil
    import subprocess

    found = shutil.which(executable)
    if found is None:
        report = (f'{executable} not found on the PATH: the dataset was not validated. Install it '
                  f'once with {VALIDATOR_INSTALL} (needs Deno, https://deno.com), or check the '
                  f'folder at https://bids-standard.github.io/bids-validator/ (nothing is uploaded).')
        valid = None
    else:
        try:
            proc = subprocess.run([found, str(bids_root)], capture_output=True, text=True,
                                  timeout=timeout)
            report = (proc.stdout + proc.stderr).strip()
            valid = proc.returncode == 0
        except subprocess.TimeoutExpired:
            report, valid = f'{executable} did not finish within {timeout} s', None
    if report_path is not None and found is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(report + '\n', encoding='utf-8')
    if valid is None:
        logger.info(report)
    elif valid:
        logger.info(f'BIDS validator: {bids_root} is valid' + (f' (report: {report_path})' if report_path else ''))
    else:
        tail = '\n'.join(report.splitlines()[-30:])
        logger.warning(f'BIDS validator: {bids_root} has errors' +
                       (f', all of them in {report_path}' if report_path else '') + f':\n{tail}')
    return valid, report
