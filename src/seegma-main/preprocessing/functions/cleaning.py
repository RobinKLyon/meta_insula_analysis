"""Signal cleaning applied by step01 to EVERY recording, whatever the site and the file format.

What step01 (see step01_clean_and_export_edf.py) keeps of each recording is decided here:
    get_aux_channels            -> the channels to leave out: everything but the channels the
                                   anatomy file describes and those cfg.dict_chans and cfg.stim_chans
                                   declare - and, of the channels kept, the declared ones
    session_channel_differences -> what the runs of a session would not share in their copies
                                   (kept_channels, copy_channels): the same channels in every run
The rest of the sequence is in the library: seegma.preprocess.cleaning.remove_aux_channels drops
those channels, seegma.naming.rename_channels gives the others their final names (the contacts
normalised, o'1-G2 -> op01, PUL6 -> PUL06; the declared channels only without their reference,
MG-G2 -> MG), and seegma.io.export.clean_and_export_edf repairs the NaNs and extreme values of
each chunk (seegma.preprocess.cleaning).

No acquisition-site distinction: what is kept is decided by the ANATOMY FILE, which describes the
implantation of this subject, plus the channels that are legitimately absent from it because they
are not implanted - everything cfg.dict_chans declares (scalp eeg, eog, ecg, emg, misc...) and the
stimulus channels of cfg.stim_chans. The anatomy file must therefore exist before the pipeline is
run: without it, step01 stops rather than copy channels it cannot tell apart.

Note on what step01 does NOT do: channel TYPES are not set (EDF does not store them) - step03 and
step04 set them on reload (channels.set_channel_types). The NAMES, on the other hand, are written final
in the copy (seegma.naming.rename_channels): no later step renames anything.
"""
from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from .channels import classify_channels, on_grid

__all__ = ['get_aux_channels', 'EDF_LABEL_CHARS', 'kept_channels', 'copy_channels',
           'session_channel_differences']


# ======================================================================
# 1. Auxiliary channel removal
# ======================================================================

def get_aux_channels(log_path, ch_names, rules, anat_path=None, names_table=None, decide_names=True):
    """Return (to_drop, declared, renames, types): the names, among ch_names, of the channels step01
    leaves out of the EDF copy; those of the channels it keeps that are declared rather than contacts
    (named without their reference only, seegma.naming.rename_channels); {channel: name} of the
    contacts written under the anatomy's name, their electrode validated under it
    (electrode_matching.anatomy_names); and {channel: mne type} of the channels kept.

    `names_table`: the table of the electrode names decided for the anatomy (paths['names_table']).
    `decide_names`: False once the electrode names are decided on every recording of the subject
    (channels.decide_electrode_names, the first pass of step01): they are then only checked.

    KEPT are the channels the ANATOMY FILE describes - the implanted contacts of this subject - plus
    the ones legitimately absent from it because they are not implanted: everything cfg.dict_chans
    declares (scalp eeg, eog, ecg, emg, misc... - whatever a centre records) and the stimulus
    channels of cfg.stim_chans. Everything else is auxiliary: the generic filler channels an
    acquisition system writes (C1..C256, DC..., Pleth, TRIG) and the unused sockets of a montage.

    The decision is NOT taken here: channels.classify_channels takes it, so that step03/04 - which
    must keep exactly the same channels and give them their types - reads the very same declaration
    rather than a second set of rules that would drift from this one.

    Dropping them HERE rather than in step03 is what keeps the EDF copy - and every later read of it -
    to the size of the data that will actually be analysed: on a sleep night it halves a 37 GB
    recording. Without an anatomy file there is nothing to tell a contact from a filler channel with,
    so the step stops. `rules`: the channel rules (channels.ChannelRules).
    """
    logger = setup_logger('functions - get_aux_channels', log_path)

    if not anat_path or not os.path.isfile(anat_path):
        logger.error(f'No anatomy file: {anat_path}')
        raise FileNotFoundError(
            f'The anatomy file {anat_path} does not exist: step01 needs it to tell the contacts from '
            f'the other channels. Create it (generate_anatomy_file.py, or create_anatomy_file_from_vera.py '
            f'for VERA), and check that the anat_file column of the preproc table names it in the '
            f'subject folder.')

    # the electrode names of the anatomy are reconciled with the recording's there, before the choice
    types, aux_channels, renames = classify_channels(log_path, ch_names, rules, anat_path=anat_path,
                                                     names_table=names_table, decide_names=decide_names,
                                                     with_renames=True)
    logger.info(f'{len(ch_names) - len(aux_channels)} channels kept of {len(ch_names)}: the '
                f'contacts described by the anatomy, plus what cfg.dict_chans and cfg.stim_chans '
                f'declare', extra={'to_console': False})
    # 'seeg' cannot be declared (channels.RESERVED_TYPES), and the contacts of cfg.ecog_electrodes are
    # described by the anatomy file as the sEEG ones are: every other type was declared
    declared = [ch for ch, ch_type in types.items()
                if ch_type != 'seeg' and not (ch_type == 'ecog' and on_grid(renames.get(ch, ch), rules))]
    return aux_channels, declared, renames, types


# ======================================================================
# 2. The same channels in every run of a session
# ======================================================================
#
# The runs of a session are analysed as one: a night is scored on the same channels from one end to
# the other, and step05_B leaves out of every run the channels bad in any. A run whose copy lacks a
# channel the others have - a contact, a scalp electrode, the ECG - or holds it at another rate or in
# another unit would only show it then. What a recording holds but step01 does not copy (the
# PATIENT EVENT of one file of a night, a filler channel) plays no part: only the channels KEPT are
# compared. A stimulus channel (cfg.stim_chans) may be plugged in for one run only (the task, not the
# nap): its absence is only a warning - each run reads its events in the channels it has.

EDF_LABEL_CHARS = 16    # the EDF copy names a channel with its first 16 characters (seegma.io.edf)


def _unit_out(unit):
    """The unit a channel is written in, in the EDF copy (seegma.preprocess.cleaning.get_unit_factors):
    'uV' for a voltage, its own otherwise."""
    from seegma.preprocess.cleaning import voltage_unit_factor
    return 'uV' if voltage_unit_factor(unit) is not None else str(unit).strip()[:8]


def kept_channels(recording, to_drop, declared, renames, types, convention, down_freq):
    """{name: (type, unit, rate)} of the channels the EDF copy of `recording` (open_recording) will
    hold, as it will name them (seegma.naming.rename_channels) and at the rate it will be written at
    (down_freq), before it is written."""
    from seegma.naming import rename_channels
    header, drop = recording['header'], set(to_drop)
    kept = [(i, ch) for i, ch in zip(recording['ch_indices'], recording['ch_names']) if ch not in drop]
    names = rename_channels({'ch_names': [ch for _, ch in kept]}, convention, declared=declared,
                            renames=renames)['ch_names']
    return {name[:EDF_LABEL_CHARS]: (types.get(ch, 'seeg'), _unit_out(header['unit_per_ch'][i]),
                                     int(down_freq or header['sfreq_per_ch'][i]))
            for (i, ch), name in zip(kept, names)}


def copy_channels(log_path, edf_path, rules):
    """{name: (type, unit, rate)} of the channels of an EDF copy step01 has already written."""
    from seegma.io.edf import parse_edf_header
    from .channels import get_channel_types
    header = parse_edf_header(edf_path)
    signals = [i for i, annotation in enumerate(header['is_annotation']) if not annotation]
    names = [header['labels'][i] for i in signals]
    types = get_channel_types(log_path, names, rules)
    return {name: (ch_type, str(header['phys_dim'][i]).strip(), int(round(header['sfreq'][i])))
            for name, ch_type, i in zip(names, types, signals)}


def session_channel_differences(channels):
    """(errors, warnings) of the runs of a session, {run: kept_channels or copy_channels}: what they
    do not share. Channels some runs lack are an error - a warning when they are stimulus channels
    (type 'stim'); a channel in another unit, or a run at another rate, is an error. [] each when
    the runs agree. The channels are listed together when they are missing from the same runs.

    >>> session_channel_differences({'01': {'A01': ('seeg', 'uV', 512), 'TRIG': ('stim', '', 512)},
    ...                              '02': {'A01': ('seeg', 'uV', 512)}})
    ([], ["stim channel(s) ['TRIG']: in run(s) ['01'], not in ['02']"])
    """
    errors, warnings = [], []
    runs = sorted(channels)
    missing = {}                        # (type, runs having them) -> names
    for name in dict.fromkeys(name for run in runs for name in channels[run]):
        having = tuple(run for run in runs if name in channels[run])
        if len(having) < len(runs):
            missing.setdefault((channels[having[0]][name][0], having), []).append(name)
        units = {run: channels[run][name][1] for run in having}
        if len(set(units.values())) > 1:
            errors.append(f'{name}: its unit differs between the runs {units}')
    for (ch_type, having), names in missing.items():
        text = (f'{ch_type} channel(s) {names}: in run(s) {list(having)}, '
                f'not in {[run for run in runs if run not in having]}')
        (warnings if ch_type == 'stim' else errors).append(text)
    rates = {run: Counter(rate for _, _, rate in channels[run].values()).most_common(1)[0][0]
             for run in runs if channels[run]}
    if len(set(rates.values())) > 1:
        errors.append(f'the runs are not at the same rate (Hz): {rates}')
    return errors, warnings
