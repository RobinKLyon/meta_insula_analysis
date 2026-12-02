"""What each channel IS, and whether the pipeline keeps it - from cfg.dict_chans alone.

ONE declaration, read identically by step01 (which decides what goes into the EDF copy) and by
step03/04 (which set the mne channel types on reload). Before this module the two questions were
answered by two separate pieces of code carrying two different HARDCODED name rules - a 'del'
prefix meant emg on the Micromed path, a name ending in 'z' meant eeg, cfg.eeg_chans was read on
the UAB path only - so a channel could be kept by step01 and dropped by step03 (a scalp 'F3',
declared in cfg.eeg_chans, survived the first and was deleted by the second). Nothing about a
channel's identity is site-specific any more: a new centre declares its own names and the whole
pipeline follows.

The contract:
    KEPT    = declared in cfg.dict_chans, or in cfg.stim_chans, or described by the ANATOMY FILE.
              The anatomy file is final when step01 runs - one row per contact known for sure - so
              a recorded contact it does not describe is dropped, even on one of its electrodes:
              it would have no coordinates and no region. It is named in the log.
    TYPE    = the type it is declared under; 'seeg' for a contact of the anatomy file ('ecog' for one
              of cfg.ecog_electrodes)
    DROPPED = everything else (the filler channels an amplifier writes, the unused sockets of a
              montage) - which is why no blacklist has to be maintained per centre (cfg.unused_chans
              used to be exactly that, and only for UAB).

cfg.dict_chans maps an mne channel type to the names carrying it, as an exact name or as a pattern:

    dict_chans = {'eeg':  ['FZ', 'CZ', 'PZ'],   # exact names, case-insensitive
                  'emg':  'del*',               # a pattern: every name starting with 'del'
                  'misc': ['mkr*']}             # a single string or a list, both accepted

A declaration holding none of * ? [ is an EXACT name; one holding any of them is a pattern. Both
are matched case-insensitively and against every spelling of a channel - the one the amplifier
writes ("Delg1-G2"), the one step01 writes in the copy ("Delg1": a declared channel only loses its
reference, seegma.naming.strip_reference) and the normalised one of a contact - so the user never
has to know which step is doing the reading. An exact declaration is read as a channel name is, its
reference cut off ('MG-G2' declares MG): it then names the channel in the copy too.
"""
from dataclasses import dataclass, field

from ._common import *  # shared imports (os, np, pd, mne, setup_logger, ...)
from ._cfg_defaults import _as_list
from seegma.naming import (electrode_key, electrodes_of, name_forms, contact_forms, strip_reference,
                               matches_declaration, check_anat_matches_recording)
from .anatomy import load_anat_table
from seegma.io.tables import read_anat_table, read_edited_csv
from .electrode_matching import anatomy_names, check_names_decided, resolve_electrode_names

__all__ = ['MNE_CHANNEL_TYPES', 'RESERVED_TYPES', 'ChannelRules', 'read_declarations', 'classify_channels', 'on_grid',
           'read_channel_map', 'apply_channel_map',
           'decide_electrode_names', 'check_anatomy_names', 'get_channel_types', 'set_channel_types']


# The types cfg.dict_chans may declare. Written out rather than read from mne: the table lives in
# mne._fiff.pick.get_channel_type_constants(), a private module that has already moved once (it was
# mne.io.pick), and a mistyped key must fail with a readable message, not an ImportError.
MNE_CHANNEL_TYPES = ('bio', 'chpi', 'csd', 'dbs', 'dipole', 'ecg', 'ecog', 'eeg', 'emg', 'eog',
                     'exci', 'eyegaze', 'fnirs_cw_amplitude', 'fnirs_fd_ac_amplitude',
                     'fnirs_fd_phase', 'fnirs_od', 'gof', 'grad', 'gsr', 'hbo', 'hbr', 'ias',
                     'mag', 'misc', 'pupil', 'ref_meg', 'resp', 'seeg', 'stim', 'syst',
                     'temperature')

# Two types cannot be declared in cfg.dict_chans, each because it already has its own source of
# truth. Declaring them there would create a second one, and the two would diverge.
RESERVED_TYPES = {
    'stim': ("the stimulus channels are declared in cfg.stim_chans, which also carries the "
             "event_value each of them codes (step02 needs it). They are typed 'stim' and kept "
             "automatically - there is nothing to repeat here."),
    'seeg': ("'seeg' is what the ANATOMY FILE declares: every contact it describes is kept and "
             "typed 'seeg' - or 'ecog' on the electrodes of cfg.ecog_electrodes (a grid or a strip). "
             "A contact missing from the pipeline belongs in the anatomy file, "
             "where its coordinates are - not here, where it would have none."),
}

# Used for one warning only, never to decide anything: a channel that looks auxiliary and is about
# to be dropped for want of a declaration is worth a line in the log, because the alternative is
# half a day spent looking for an EOG that silently disappeared in step01.
_LOOKS_AUXILIARY = ('eog', 'ecg', 'ekg', 'emg')


@dataclass(frozen=True)
class ChannelRules:
    """How the channels of a recording are named, typed and kept: the channel settings of cfg.py,
    which the step script gathers once (`rules = func.ChannelRules.from_cfg(cfg)`) and passes on.

    naming         how a channel name is normalised (cfg.channel_naming, seegma.naming)
    declared       mne type -> names or patterns of the channels that are not contacts (cfg.dict_chans)
    stim_chans     the stimulus channels and the event value each codes (cfg.stim_chans)
    name_matching  how the electrode names left to decide are decided, 'file' or 'interactive'
                   (cfg.anat_name_matching, electrode_matching.py)
    ecog_electrodes  the electrodes of the anatomy file that are ECoG grids or strips, typed 'ecog'
                   instead of 'seeg' (cfg.ecog_electrodes)
    """
    naming: str
    declared: dict = field(default_factory=dict)
    stim_chans: dict = field(default_factory=dict)
    name_matching: str = 'file'
    ecog_electrodes: tuple = ()

    @classmethod
    def from_cfg(cls, cfg):
        """The channel rules of the configuration a step loaded (func.load_config)."""
        return cls(naming=cfg.channel_naming, declared=cfg.dict_chans, stim_chans=cfg.stim_chans,
                   name_matching=cfg.anat_name_matching, ecog_electrodes=tuple(cfg.ecog_electrodes))


def read_declarations(log_path, rules):
    """cfg.dict_chans (rules.declared), checked: {mne type -> [declarations]}, plus cfg.stim_chans
    under 'stim'."""
    logger = setup_logger('functions - read_declarations', log_path)
    declared = rules.declared or {}
    if not isinstance(declared, dict):
        logger.error(f'cfg.dict_chans is a {type(declared).__name__}, not a dict')
        raise ValueError(f'cfg.dict_chans must be a dict of mne channel type -> channel names, '
                         f'e.g. {{"eeg": ["FZ", "CZ"], "emg": "del*"}}. Got a '
                         f'{type(declared).__name__}.')
    declarations = {}
    for ch_type, value in declared.items():
        ch_type = str(ch_type).strip().lower()
        if ch_type in RESERVED_TYPES:
            logger.error(f'cfg.dict_chans declares the reserved type {ch_type!r}')
            raise ValueError(f'cfg.dict_chans cannot declare {ch_type!r}: {RESERVED_TYPES[ch_type]}')
        if ch_type not in MNE_CHANNEL_TYPES:
            logger.error(f'cfg.dict_chans declares {ch_type!r}, which is not an mne channel type')
            raise ValueError(f'cfg.dict_chans declares the type {ch_type!r}, which mne does not '
                             f'know. Expected one of {MNE_CHANNEL_TYPES}.')
        names = [_as_declaration(name, rules.naming) for name in _as_list(value)]
        if names:
            declarations[ch_type] = names
    # cfg.stim_chans is the stimulus declaration, and the ONLY one: its channels are kept and typed
    # here so that no centre has to write them down twice.
    stim = [_as_declaration(c, rules.naming) for info in rules.stim_chans.values() for c in info['channel']]
    if stim:
        declarations['stim'] = stim
    return declarations


def _as_declaration(name, convention):
    """A declaration as it is matched: an exact name without its reference ('MG-G2' -> 'MG'), as the
    channel is named in the copy, and a pattern as written."""
    name = str(name).strip()
    return name if any(w in name for w in '*?[') else strip_reference(name, convention)


def classify_channels(log_path, ch_names, rules, contacts=None, convention=None, anat_path=None,
                      names_table=None, decide_names=True, renamed=False, with_renames=False):
    """Decide the mne type of every channel, and which ones the pipeline drops.

    Returns (types, to_drop): {channel name -> mne type} for the channels kept, and the list of
    names to drop, in the order they were given - and, with_renames=True, a third item: {channel ->
    name} of the channels step01 writes under the anatomy's name (electrode_matching.anatomy_names).

    The anatomy file is what makes a channel 'seeg' and what makes an undeclared channel droppable -
    the step02 situation, and the step03/04 one once the anatomy has been read. It is given either as
    `anat_path`, and then its electrode names are first reconciled with the recording's, the decisions
    in the table `names_table` (check_anatomy_names), or directly as `contacts`, its Contact column. WITHOUT either, nothing is
    dropped and everything undeclared is taken to be 'seeg': step02 has already made the selection,
    there is nothing left to throw away.

    `decide_names` (with `anat_path`): True to propose and decide the electrode names left to decide
    on this recording alone; False to only check that none is left - step01 once it has decided them
    on every recording of the subject (decide_electrode_names), and step04, whose EDF copy already
    carries the anatomy's names (`renamed`=True; see check_anatomy_names).
    """
    logger = setup_logger('functions - classify_channels', log_path)
    convention = rules.naming if convention is None else convention
    declarations = read_declarations(log_path, rules)
    declared, undeclared, matched_by = _declared(logger, ch_names, declarations, convention)

    # Do the anatomy and the recording describe the same electrodes? Asked on the channels that are
    # NOT declared as something else, i.e. exactly those the anatomy is supposed to cover - and
    # BEFORE deciding what is a contact, since a validated electrode name changes the answer.
    renames = {}
    if anat_path is not None:
        anat, renames = check_anatomy_names(log_path, undeclared, anat_path, names_table, rules,
                                            decide_names, renamed)
        contacts = None if anat is None else anat['Contact']
    elif contacts is not None:
        check_anat_matches_recording(undeclared, contacts, convention)
    known = contact_forms(contacts, convention) if contacts is not None else None
    if known is not None:
        _check_no_contact_captured(logger, declarations, known)

    # The anatomy file is final when step01 runs: a contact it does not describe is dropped, even on
    # one of its electrodes - it would have no coordinates and no region. What is dropped is
    # otherwise the amplifier's filler channels (C1..C256, DC...) and anything undeclared. A channel
    # validated under the anatomy's name is looked for under that name.
    known_electrodes = electrodes_of(contacts, convention) if contacts is not None else {}

    def contact_type(ch):
        """'ecog' for a contact of one of cfg.ecog_electrodes, else 'seeg'."""
        return 'ecog' if on_grid(renames.get(ch, ch), rules, convention) else 'seeg'

    types, beyond = {}, []
    for ch in ch_names:
        if ch in declared:
            types[ch] = declared[ch]
            continue
        _forms, normalised = name_forms(renames.get(ch, ch), convention)
        if known is None:                 # no anatomy to check against: nothing is dropped
            types[ch] = contact_type(ch)
        elif normalised and str(normalised).strip().lower() in known:
            types[ch] = contact_type(ch)
        else:
            key = electrode_key(renames.get(ch, ch), convention)
            if key and key[0] in known_electrodes:
                beyond.append(ch)
    to_drop = [ch for ch in ch_names if ch not in types]
    if beyond:
        logger.warning(f'{len(beyond)} recorded contact(s) dropped because the anatomy file does not '
                       f'describe them, although their electrode is in it: {beyond}. Add them to the '
                       f'anatomy file, with their coordinates, if they are contacts to keep.')
    _report(logger, declarations, matched_by, types, to_drop)
    renames = {ch: new for ch, new in renames.items() if ch in types}
    return (types, to_drop, renames) if with_renames else (types, to_drop)


def on_grid(name, rules, convention=None):
    """Whether the contact `name` belongs to one of the electrodes of cfg.ecog_electrodes
    (rules.ecog_electrodes), named as the anatomy file names them: a grid or a strip, typed 'ecog'."""
    grids = {str(e).strip().upper() for e in rules.ecog_electrodes}
    key = electrode_key(name, rules.naming if convention is None else convention) if grids else None
    return bool(key and key[0] in grids)


def _declared(logger, ch_names, declarations, convention):
    """The channels cfg.dict_chans / cfg.stim_chans declare ({channel: type}), the others (the
    channels the anatomy is supposed to describe), and what each declaration caught."""
    declared, undeclared, matched_by = {}, [], {}
    for ch in ch_names:
        forms, _normalised = name_forms(ch, convention)
        hits = set()
        for ch_type, names in declarations.items():
            for name in names:
                if matches_declaration(name, forms):
                    hits.add(ch_type)
                    matched_by.setdefault((ch_type, name), []).append(ch)
        if len(hits) > 1:
            logger.error(f'{ch} is declared under several types in cfg.dict_chans: {sorted(hits)}')
            raise ValueError(f'The channel {ch!r} is declared under several types at once '
                             f'({sorted(hits)}). A channel has one type: remove it from all but '
                             f'one of the cfg.dict_chans entries (a pattern such as "e*" easily '
                             f'catches a name meant for another type).')
        if hits:
            declared[ch] = hits.pop()
        else:
            undeclared.append(ch)
    return declared, undeclared, matched_by


# The columns of a channel map (read_channel_map), case ignored: the input of the amplifier, then the
# contact it carries. 'edf_channel' and 'contact' are those of the anatomy tables built for the UAB
# exports, which can then be named as the channel map themselves
CHANNEL_MAP_INPUT = ('input', 'edf_channel')
CHANNEL_MAP_CONTACT = ('contact',)


def read_channel_map(path):
    """{input: contact} of a channel map: a table giving the contact each input of the amplifier
    carries, for a recording whose channels are named after the inputs of the headbox (C1 ... C256)
    rather than after the contacts (the preproc table's `channel_map_file`).

    Its input column is `input` or `edf_channel`, its contact column `contact` (case ignored); any
    other column is left aside, so an anatomy table holding both can be named as it is. A .tsv is read
    with tabs, anything else with its separator detected (seegma.io.tables.read_edited_csv). A row
    with an empty input or contact is left out (a contact the recording does not hold). Raises
    ValueError when a column is missing, when an input is given two contacts, or when two inputs are
    given the same contact.

    >>> import tempfile, os
    >>> path = os.path.join(tempfile.mkdtemp(), "map.csv")
    >>> _ = open(path, "w").write("Contact,MNI,edf_channel\\nA1,\\"[1, 2, 3]\\",C3\\nA2,\\"[1, 2, 4]\\",C4\\nA3,,\\n")
    >>> read_channel_map(path)
    {'C3': 'A1', 'C4': 'A2'}
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f'The channel map {path} (column channel_map_file of the preproc table) '
                                f'does not exist.')
    if os.path.splitext(path)[1].lower() == '.tsv':
        table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    else:
        table = read_edited_csv(path, dtype=str, keep_default_na=False)
    columns = {str(c).strip().lower(): c for c in table.columns}
    found = [next((columns[c] for c in names if c in columns), None)
             for names in (CHANNEL_MAP_INPUT, CHANNEL_MAP_CONTACT)]
    if None in found:
        raise ValueError(f'The channel map {path} needs a column of the inputs ({" or ".join(CHANNEL_MAP_INPUT)}) '
                         f'and one of the contacts ({" or ".join(CHANNEL_MAP_CONTACT)}); its columns: '
                         f'{list(table.columns)}.')
    pairs = [(str(i).strip(), str(c).strip()) for i, c in zip(table[found[0]], table[found[1]])]
    pairs = [(i, c) for i, c in pairs if i and c and i.lower() != 'nan' and c.lower() != 'nan']
    mapping, problems = {}, []
    for i, c in pairs:
        if mapping.get(i, c) != c:
            problems.append(f'input {i} is given two contacts, {mapping[i]} and {c}')
        mapping.setdefault(i, c)
    twice = sorted({c for c in mapping.values() if list(mapping.values()).count(c) > 1})
    if twice:
        problems.append('contact(s) given to several inputs: ' + ', '.join(
            f'{c} ({", ".join(i for i, x in mapping.items() if x == c)})' for c in twice))
    if problems:
        raise ValueError(f'The channel map {path} is ambiguous: ' + '; '.join(problems) + '.')
    if not mapping:
        raise ValueError(f'The channel map {path} gives no contact to any input.')
    return mapping


def apply_channel_map(log_path, ch_names, map_path):
    """The channel names of a recording, those its channel map (read_channel_map, the preproc table's
    `channel_map_file`) lists replaced by the contact their input carries: step01 then pairs them with
    the anatomy file as if the recording had named them so. Only the names change: the channels are
    read by their place in the file. The inputs the map does not list keep their name.

    Raises ValueError when no input of the map is in the recording (the map of another recording, or
    another spelling of the inputs) or when a new name is already the name of another channel; an input
    of the map the recording lacks is a warning.
    """
    logger = setup_logger('functions - apply_channel_map', log_path)
    mapping = read_channel_map(map_path)
    recorded = set(ch_names)
    absent = [i for i in mapping if i not in recorded]
    if len(absent) == len(mapping):
        raise ValueError(f'None of the {len(mapping)} inputs of the channel map {map_path} is a channel of '
                         f'the recording (map: {list(mapping)[:5]}..., recording: {list(ch_names)[:5]}...): '
                         f'is it the map of this recording? Check the channel_map_file column of the '
                         f'preproc table.')
    renamed = [mapping.get(ch, ch) for ch in ch_names]
    kept = {ch for ch in ch_names if ch not in mapping}
    clash = sorted({new for ch, new in zip(ch_names, renamed) if ch in mapping and new in kept})
    if clash:
        raise ValueError(f'The channel map {map_path} gives names the recording already holds on other '
                         f'channels: {clash}. Two channels cannot share a name.')
    logger.info(f'Channel map {map_path}: {len(mapping) - len(absent)} of the {len(ch_names)} channels '
                f'renamed after the contact of their input; the {len(ch_names) - len(mapping) + len(absent)} '
                f'others keep their name')
    logger.info('Renamed: ' + ', '.join(f'{ch} -> {new}' for ch, new in zip(ch_names, renamed) if ch != new))
    if absent:
        logger.warning(f'{len(absent)} input(s) of the channel map are not channels of the recording, '
                       f'their contacts not recorded: {absent}')
    return renamed


def decide_electrode_names(log_path, recordings, anat_path, names_table, rules, locked=False,
                           recording_anat=None):
    """Get the electrode names of a subject decided on EVERY recording of it step01 is about to copy,
    at once: one window, or one table, for all of them (electrode_matching.resolve_electrode_names).

    recordings: {label: channel names}, the channels as the recordings write them; those cfg.dict_chans
    or cfg.stim_chans declare are left aside, as classify_channels does. `names_table`: the table of
    the decisions (electrode_matching.names_table_path, paths['names_table']). `locked`: an EDF copy of the
    subject exists already, made from the decisions - a recording needing a new one then stops the
    step. Nothing is done without an anatomy file: get_aux_channels says so, recording by recording.
    `recording_anat`: the path of a table naming the electrodes as the recordings do, with the positions
    of their contacts (paths['recording_anat'], the preproc table's `recording_anat_file`), or None:
    its electrodes are paired with the anatomy's by position (electrode_matching.position_proposals).
    """
    if not anat_path or not os.path.isfile(anat_path):
        return
    logger = setup_logger('functions - decide_electrode_names', log_path)
    declarations = read_declarations(log_path, rules)
    undeclared = {label: _declared(logger, names, declarations, rules.naming)[1]
                  for label, names in recordings.items()}
    anat = load_anat_table(log_path, anat_path)
    logger.info(f'Electrode names decided on {len(recordings)} recording(s) of the subject together: '
                f'{list(recordings)}')
    named = None
    if recording_anat:
        named = read_anat_table(recording_anat)
        if named is None:
            raise FileNotFoundError(f'The table named like the recordings ({recording_anat}, column '
                                    f'recording_anat_file of the preproc table) does not exist.')
        logger.info(f'Electrodes paired by the positions of their contacts too, with {recording_anat}')
    resolve_electrode_names(log_path, undeclared, anat, names_table, rules, locked=locked, named=named)


def check_anatomy_names(log_path, rec_names, anat_path, names_table, rules, decide_names=True, renamed=False):
    """Read the anatomy file, reconciling its electrode names with the recording's first.

    The electrodes left unmatched are paired where their names allow it, and those left in one file
    only are shown (electrode_matching.resolve_electrode_names, per cfg.anat_name_matching). Then the
    match is checked (seegma.naming.check_anat_matches_recording), on the channels named as step01
    writes them, which stops the step when too much of the anatomy is still missing from the recording.

    With decide_names=False, nothing is proposed nor drawn: the names were decided in the first pass of
    step01, and the step stops if one is left to decide (electrode_matching.check_names_decided) - in
    step01 on the recording, in step04 on its EDF copy (`renamed`: its channels already carry the
    anatomy's names).

    `rec_names` are the channels the anatomy is supposed to describe, `names_table` the table of the
    decisions (electrode_matching.names_table_path). Returns (anatomy table, renames),
    renames the {channel: name} of the channels written under the anatomy's name
    (electrode_matching.anatomy_names); (None, {}) when there is no anatomy file.
    """
    anat = load_anat_table(log_path, anat_path)
    if anat is None:
        return None, {}
    if names_table is None:
        raise ValueError(f'No table of the electrode names given for the anatomy file {anat_path}')
    # Every time step01 runs, even when the two files agree: an electrode left in one file only has
    # to be seen once, and the figure of where every electrode stands is saved with the run
    if not decide_names:
        check_names_decided(log_path, rec_names, anat, names_table, rules, renamed)
    else:
        resolve_electrode_names(log_path, rec_names, anat, names_table, rules)
    renames = {} if renamed else anatomy_names(log_path, rec_names, anat, names_table, rules.naming)
    check_anat_matches_recording([renames.get(ch, ch) for ch in rec_names], anat['Contact'], rules.naming,
                                 names_table=names_table)
    return anat, renames


def _check_no_contact_captured(logger, declarations, known):
    """Refuse a declaration that catches a contact of the anatomy file.

    A pattern is easy to write too wide ('*z' for the scalp catching a contact named 'oz'), and the
    damage is silent: the contact stops being 'seeg', so it leaves the analysis without any error.
    """
    for ch_type, names in declarations.items():
        for name in names:
            caught = sorted(c for c in known if matches_declaration(name, {c}))
            if caught:
                logger.error(f'cfg declaration {name!r} ({ch_type}) catches contacts of the '
                             f'anatomy file: {caught}')
                raise ValueError(f'The cfg.dict_chans declaration {name!r} (type {ch_type!r}) '
                                 f'catches {len(caught)} contact(s) of the anatomy file '
                                 f'({caught[:5]}{"..." if len(caught) > 5 else ""}), which would '
                                 f'silently leave the analysis. Narrow the declaration, or remove these '
                                 f'contacts from the anatomy file. Grids and strips are typed ecog by '
                                 f'cfg.ecog_electrodes.')


def _report(logger, declarations, matched_by, types, to_drop):
    """Say what each declaration caught, and what is being dropped.

    Both are how a user finds out that a name was misspelled: the pipeline cannot tell a typo from
    a channel this patient simply does not have, so it reports rather than decides.
    """
    for ch_type, names in declarations.items():
        for name in names:
            caught = matched_by.get((ch_type, name), [])
            if caught:
                logger.info(f'cfg declaration {name!r} ({ch_type}) matched {caught}',
                            extra={'to_console': False})
            else:
                logger.info(f'cfg declaration {name!r} ({ch_type}) matched no channel of this '
                            f'recording (a montage varies from one patient to the next)')
    for ch in to_drop:
        if any(marker in str(ch).lower() for marker in _LOOKS_AUXILIARY):
            logger.warning(f'{ch} looks like an auxiliary channel but is declared nowhere in '
                           f'cfg.dict_chans: it is dropped. Declare it if it must be kept.')
    counts = Counter(types.values())
    logger.info(f'{len(types)} channels kept {dict(sorted(counts.items()))}, {len(to_drop)} dropped')


# ======================================================================
# Typing the channels of the EDF copy (step03, step04)
# ======================================================================

def get_channel_types(log_path, ch_names, rules):
    """The mne type of each channel name, from cfg.dict_chans / cfg.stim_chans (channels.py).

    Used to type the channels of the EDF copy on reload (EDF does not store channel types), in
    step03 and step04. Whatever is declared nowhere is an intracranial contact: the filler channels
    an acquisition system writes never reach this point, step01 having left them out of the copy
    (cleaning.get_aux_channels, on the strength of the anatomy file and of that same declaration).
    """
    types, _to_drop = classify_channels(log_path, ch_names, rules)   # no anatomy here: nothing is dropped
    return np.array([types[ch] for ch in ch_names], dtype=object)


def set_channel_types(log_path, raw, rules):
    """Type the channels of the EDF copy on reload (EDF does not store types), in step03 and step04.

    The copy already carries the final channel names (seegma.naming.rename_channels, step01): nothing is
    renamed here, nor checked - step01 is trusted to have written them.
    """
    logger = setup_logger('functions - set_channel_types', log_path)
    raw.set_channel_types(dict(zip(raw.ch_names, get_channel_types(log_path, raw.ch_names, rules))))
    logger.info(f'Channel types set: {dict(Counter(raw.get_channel_types()))}', extra={'to_console': False})
