"""
Micromed .TRC recordings (Grenoble), read in bounded memory through micromed_io.

It implements, for .trc, the four operations of the pipeline's format registry (parse the header /
read a window of samples / read the annotations / self-check the reader), plus the acquisition
filters BIDS asks for (read_trc_hardware_filters).

Reading is delegated to micromed_io throughout: MicromedTRC's bounded seek+read for the signal,
scaled here from the raw samples so that a channel not in a voltage unit can be read too, and
micromed_io's own conversion to Volts as the reference the reader is checked against.
Requires micromed-io (``pip install seegma[pipeline]``).

See also :mod:`seegma.io.trc`, which reads only the header of a .TRC with no dependency (trigger
and segment tables), to survey a cohort over a network share.

Provenance: preprocessing/functions/micromed.py (Flore Boscher), moved here with the logging
going through the ``seegma.io.micromed`` logger instead of a log_path argument.
"""
import logging
import os
from collections import Counter
from datetime import timezone
from struct import unpack

import numpy as np
from micromed_io.trc import MicromedTRC  # bounded seek+read reader, see read_trc_signals_chunk

try:
    # A PRIVATE function of micromed_io (the only one that exposes the per-channel filter settings):
    # a future version may drop it, which must cost the BIDS its HardwareFilters, not the pipeline.
    from micromed_io.in_out import _read_header
except ImportError:
    _read_header = None

__all__ = ["parse_trc_header", "read_trc_signals_chunk", "read_trc_annotations",
           "validate_trc_reader", "read_trc_hardware_filters"]

logger = logging.getLogger(__name__)

# The voltage units micromed_io names (in_out.UNITS, with a Greek mu), and their factor to Volts.
# A Micromed channel can also be in '%' (SpO2), 'bpm' (pulse) or 'dimentionless' (micromed_io's
# spelling: respiratory belts, accelerometer): those are read in their own unit, see parse_trc_header.
TRC_VOLT_FACTORS = {'nV': 1e-9, 'μV': 1e-6, 'mV': 1e-3, 'V': 1.0}


def parse_trc_header(trc_path):
    """Header of a Micromed .TRC, via micromed_io's MicromedTRC — which reads only up to the file's
    data address, whatever the recording length. Registry key 'header'.

    Returns the uniform header description of the format registry, plus the .trc-only
    keys read back by read_trc_signals_chunk ('trc', 'n_channels').

    Channel names, sampling frequency and recording date are taken from the very same objects
    micromed_io.to_mne.create_mne_from_micromed_recording uses, so the EDF copy describes a TRC exactly
    as micromed_io's own mne conversion would.

    Each channel's unit is the one its header states. A voltage channel (nV, µV, mV or V) is
    declared in Volts, because read_trc_signals_chunk scales it to Volts. Any other channel (a
    polygraphy montage records SpO2 in '%', the pulse in bpm, respiratory belts and accelerometers
    'dimentionless') is declared in its own unit and read unconverted: micromed_io's use_volt=True
    refuses those channels, and since it decodes every channel of the file, a single one of them made
    the whole recording unreadable, whichever channels were kept. A dimensionless channel is declared
    with an empty unit, as EDF writes one.
    """
    trc = MicromedTRC(trc_path)
    mh = trc.get_header()
    n_channels = mh.nb_of_channels
    bytes_per_sample = mh.nb_of_bytes
    n_samples = (os.path.getsize(trc_path) - mh.data_address) // (n_channels * bytes_per_sample)
    sfreq = float(trc.get_sfreq())
    logger.info(f'{trc_path}: {n_channels} channels, {n_samples} samples at {sfreq} Hz, '
                f'{bytes_per_sample} bytes/sample')
    _warn_segments(trc_path, sfreq)

    # (sample - logic_ground) * scale: micromed_io's own conversion (in_out.decode_data_eeg_packet),
    # done here so that a non-voltage channel can be read too
    units = [ref.units for ref in mh.elec_refs]
    scale = np.array([ref.factor * TRC_VOLT_FACTORS.get(u, 1.0) for ref, u in zip(mh.elec_refs, units)])
    unit_per_ch = ['V' if u in TRC_VOLT_FACTORS else ('' if u == 'dimentionless' else u) for u in units]
    other = [(name, u) for name, u in zip(mh.ch_names, units) if u not in TRC_VOLT_FACTORS]
    if other:
        logger.info(f'{trc_path}: {len(other)} channel(s) not in a voltage unit, read unconverted '
                    f'if kept: {other}')
    return dict(
        format='.trc',
        ch_names=list(mh.ch_names),
        sfreq_per_ch=np.full(n_channels, sfreq),
        unit_per_ch=unit_per_ch,
        n_samples_per_ch=np.full(n_channels, n_samples, dtype=np.int64),
        meas_date=mh.recording_date.replace(tzinfo=timezone.utc),
        n_channels=n_channels,
        # read_trc_signals_chunk decodes every channel of the file, whichever are kept: the chunks of
        # a whole-recording pass are sized for that many (seegma.io.export)
        n_channels_read=n_channels,
        trc=trc,
        scale=scale,
        logic_ground=np.array([ref.logic_ground for ref in mh.elec_refs], dtype=np.float64),
    )


def _warn_segments(trc_path, sfreq):
    """Warn when the recording was paused or truncated on the acquisition system.

    Micromed then stores the pieces one after the other, with no gap between them in the file, and
    lists them in the TRONCA zone of the header (seegma.io.trc.read_trc_header). The samples read as
    one continuous signal, but the clock time no longer advances with them across a pause: times read
    from the copy (wall clock, alignment with a behavioural file) are off after it. Nothing is changed
    here; the log says where the pieces start.
    """
    from .trc import read_trc_header

    try:
        segments = read_trc_header(trc_path)['segments']
    except Exception as e:                      # an unexpected header layout: say so, go on
        logger.warning(f'{trc_path}: the TRONCA zone (pauses) could not be read ({type(e).__name__}: '
                       f'{e}): whether the recording was paused is not known, and with a pause the '
                       f'clock time is off after it')
        return
    if len(segments):
        starts = [round(int(s) / sfreq, 1) for s in segments['sample']]
        logger.warning(f'{trc_path} was paused or truncated: {len(segments)} segment(s) in its TRONCA '
                       f'zone, at samples {segments["sample"].tolist()} ({starts} s). The file and its '
                       f'EDF copy join them without a gap, so clock times after each pause are off '
                       f'(wall clock, alignment with the behaviour).')


def read_trc_signals_chunk(trc_path, header, ch_indices, start_sample, stop_sample):
    """Read samples [start_sample, stop_sample) for ch_indices from a Micromed .TRC, in the unit
    parse_trc_header declares for each: Volts for a voltage channel, its own unit for the others.
    Registry key 'read_chunk'.

    MicromedTRC.get_data(start=, stop=) seeks to the requested sample and reads exactly the requested
    number of bytes, so the memory used is bounded by the chunk — no lazy/memory-mapped reader of our
    own is needed here, unlike for .dat. All channels of the window are decoded (the file interleaves
    them sample by sample, so they are read anyway) and the requested ones sliced out.

    The samples are taken raw (keep_raw=True) and scaled here, with the factor and logical ground
    micromed_io reads from the header: its use_volt=True raises on the first channel that is not in
    a voltage unit, even one that is not requested. validate_trc_reader checks this scaling against
    micromed_io's own.
    """
    raw = header['trc'].get_data(picks=None, start=start_sample, stop=stop_sample, keep_raw=True)
    ch_indices = np.asarray(ch_indices)
    data = np.asarray(raw)[ch_indices].astype(np.float64)
    return (data - header['logic_ground'][ch_indices, None]) * header['scale'][ch_indices, None]


def read_trc_annotations(trc_path, header):
    """The TRC markers and notes, as (onsets in seconds, durations, descriptions).
    Registry key 'annotations'.

    Same two sources, in the same order, as create_mne_from_micromed_recording: both are stored in
    the file header as {sample: text}, so no signal data is read here.
    """
    trc, sfreq = header['trc'], header['sfreq_per_ch'][0]
    onsets, descriptions = [], []
    for source, entries in (('note', trc.get_notes()), ('marker', trc.get_markers())):
        logger.info(f'{len(entries)} {source}s in {trc_path}')
        for sample, value in entries.items():
            onsets.append(int(sample) / sfreq)
            descriptions.append(str(value))
    order = np.argsort(onsets) if onsets else []
    onsets = np.asarray(onsets, dtype=float)[order]
    return onsets, np.zeros(len(onsets)), [descriptions[i] for i in order]


def validate_trc_reader(trc_path, header, ch_indices, ch_names, factor,
                        n_check_channels=2, n_check_seconds=10):
    """Cross-check the chunked TRC reads against micromed_io's own conversion to Volts, over the
    first seconds of the file. Registry key 'validate': a guardrail run once per file, so that a
    reader that mis-parses a file fails loudly instead of producing a silently wrong copy.

    The reference is MicromedTRC.get_data(use_volt=True) - what create_mne_from_micromed_recording
    calls - on a fresh MicromedTRC, asked for the checked channels only (voltage channels: see
    seegma.io.export._self_check_source). Asking it for every channel, as this check used to through
    create_mne_from_micromed_recording, fails on any recording that also holds a channel not in a
    voltage unit ('%', bpm, 'dimentionless'), which micromed_io refuses to convert.

    micromed_io picks channels BY NAME and returns them in the file's order, whatever the order
    asked for, so each checked channel is located here among the rows returned, by its index in the
    file. It also adds the MKR channels to the picks, to check the decoding against them, then
    removes them by their position in the PICKS rather than in the rows: the channel removed is
    then often the one asked for. This is the bug of create_mne_from_micromed_recording's
    `sub_channels` in micromed_io 0.4.5 (on a 256-channel Grenoble .TRC with MKR channels at 64,
    129, 194 and 255, asking for channel 127 or 200 alone returned the MKR channel 64). Asking for
    the MKR channels too means none is removed.
    """
    from micromed_io.trc import MicromedTRC

    check_idx = [int(i) for i in ch_indices[:n_check_channels]]
    file_names = header['ch_names']
    check_names = [file_names[i] for i in check_idx]
    sfreq = header['sfreq_per_ch'][check_idx[0]]
    n_samples_check = int(min(n_check_seconds * sfreq, header['n_samples_per_ch'][check_idx[0]]))
    logger.info(f'Reader self-check: comparing {check_names} against micromed_io\'s conversion to '
                f'Volts over the first {n_check_seconds}s')

    picks = list(dict.fromkeys(check_names + [name for name in file_names if 'MKR' in name]))
    ref = np.asarray(MicromedTRC(trc_path).get_data(picks=list(picks), start=0, stop=n_samples_check,
                                                    use_volt=True))
    rows = [i for i, name in enumerate(file_names) if name in picks]   # the rows of `ref`, in order
    ref_volts = ref[[rows.index(i) for i in check_idx]]
    mine_volts = read_trc_signals_chunk(trc_path, header, check_idx, 0, n_samples_check) * factor

    max_diff_uV = float(np.max(np.abs(ref_volts - mine_volts))) * 1e6
    if max_diff_uV > 1.0:  # 1 uV: far above float rounding noise, far below any real physiological signal
        logger.error(f'Chunked TRC reader disagrees with micromed_io on {check_names} (max diff '
                     f'{max_diff_uV:.3g} uV) - refusing to proceed on {trc_path}')
        raise ValueError(f'Chunked TRC reader / micromed_io mismatch on {trc_path} (max diff '
                         f'{max_diff_uV:.3g} uV) - aborting rather than risk producing a silently '
                         f'wrong cleaned copy')
    logger.info(f'Reader self-check OK: {check_names} match micromed_io within {max_diff_uV:.3g} uV '
                f'over the first {n_check_seconds}s')


# The Micromed header states the acquisition filters per channel, as a limit plus a type code giving
# its unit. micromed_io reads both (in_out._read_labcod) and then drops them, so they are read again
# here. The limit is a whole number and the unit is this factor: 150 with HZ_PER_UNIT = 0.001 is a
# 0.15 Hz high pass, the usual setting of an sEEG acquisition.
HZ_PER_UNIT = 0.001


def read_trc_hardware_filters(filepath):
    """The acquisition (analog) filters a Micromed recording was made with, in Hz.

    Returns them as cfg.hardware_filters declares them - {'HighPass': 0.15, 'LowPass': None} - or
    None when the file says nothing: None for a filter not engaged (a limit of 0), a filter left out
    when the file does not state it. seegma.bids.hardware_filters turns them into the HardwareFilters
    of ieeg.json. These are the filters of the AMPLIFIER, not filters applied to the data afterwards:
    those are SoftwareFilters, and this pipeline applies none to the signal it writes to BIDS.

    Only the setting shared by most channels is reported: the few marker channels of a Micromed
    montage carry their own, which say nothing about the sEEG contacts.

    Only the header is read (its first BOData bytes, ~650 kB, as seegma.io.trc does): the whole
    file, 2 GB for an hour of sEEG, once ran out of memory. A file that cannot be read raises: the
    BIDS would otherwise be written without the filters it was recorded with, and only a warning
    in the log would say so.
    """
    if _read_header is None:
        logger.warning('This version of micromed_io has no _read_header: the acquisition filters of '
                       f'{filepath} cannot be read, only the declared ones are written to BIDS')
        return None
    with open(filepath, 'rb') as fh:
        bodata = unpack('I', fh.read(142)[138:142])[0]   # where the header ends, the data begin
        fh.seek(0)
        chans = _read_header(fh.read(bodata))['chans']

    filters = {}
    for name, limit_key in (('HighPass', 'HiPass_Limit'), ('LowPass', 'LowPass_Limit')):
        limits = Counter(c[limit_key] for c in chans if limit_key in c)
        if not limits:
            continue
        limit, count = limits.most_common(1)[0]
        if count <= len(chans) / 2:
            logger.info(f'{name}: no setting shared by most channels ({limits.most_common(3)}), '
                        f'nothing written')
            continue
        if limit == 0:                 # filter not engaged at acquisition
            filters[name] = None
            logger.info(f'{name}: not engaged on {count} of the {len(chans)} channels', extra={'to_console': False})
        else:
            filters[name] = round(limit * HZ_PER_UNIT, 4)
            logger.info(f'{name}: {limit} x {HZ_PER_UNIT} Hz = {limit * HZ_PER_UNIT} Hz on {count} '
                        f'of the {len(chans)} channels', extra={'to_console': False})
    return filters or None
