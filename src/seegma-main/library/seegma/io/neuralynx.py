"""
Neuralynx recordings (Pegasus): a FOLDER holding one .ncs file per channel, read with neo.

A Pegasus folder is not one recording but several, and each becomes a run of its own:
  - several files per channel (a1.ncs, a1_0001.ncs, a1_0002.ncs...): one GROUP of files per suffix,
    each written between a Start and a Stop of the acquisition, its events in Events.nev,
    Events_0001.nev...;
  - inside a group, the acquisition may also have been stopped and restarted without closing the
    files: a gap in the timestamps of the records.
Each stretch of signal between two gaps is a run, named after the folder and its rank in it, the
groups in the order of their suffix: <folder>_seg-01, <folder>_seg-02... Every stretch is numbered,
the short ones too, so that a minimum duration (min_run_s) leaves runs out without renumbering the
others. The samples of a gap are never read: a run holds its own stretch only, so its EDF copy
never holds the zeros mne fills a gap with.

The reader is neo's NeuralynxRawIO, opened once per group and kept: it then reads a window of
samples from the memory-mapped files, so the memory used stays bounded by the window. Two things
are deliberately NOT done the way mne.io.read_raw_neuralynx does them:
  - strict_gap_mode=False: on a Micromed ATLAS, neo's default tolerates no jitter at all between
    two records, and cuts a segment at each of them (the records move by -1.4 ms to +0.2 ms) -
    about one per second, ~39,000 for a night, each holding a memory map of every channel (7.6 KB
    each, i.e. ~76 GB for a night of 256 channels). Tolerating a quarter of a record (31 ms) leaves
    the real gaps only (measured on the Pegasus test folders: 81 segments -> 2, +352 MB -> +8 MB);
  - mne opens the whole folder again at every window it reads (40 s on a 2 GB folder), and keeps one
    integer per sample to map them to the segments (~1 GB for a night).

The start of a run (meas_date) is the timestamp of its first record. Pegasus writes the timestamps
in the LOCAL wall-clock time, as microseconds since 1970 as if it were UTC: it is labelled UTC as it
stands, the convention of the .TRC and .EDF readers (seegma.io.micromed, seegma.io.edf), so that the
runs of a night are placed on its clock whatever machine reads them. mne's meas_date is neither: it
is the opening of the files (TimeCreated, minutes before the first sample) converted with the time
zone of the machine reading it.

Which files are read: the .ncs files of the group holding data (neo leaves out the files holding
only their 16 KiB header: channels configured but not recorded), less those matching
`exclude_patterns` (the micro-electrodes, e.g. '*_tt*': the pattern depends on the site, so it is a
setting of the pipeline), and the group's events file. The .ntt, .nde and log files are never read.
"""
import fnmatch
import logging
import os
import re
from collections import OrderedDict
from datetime import datetime, timezone
from functools import partial

import numpy as np

__all__ = ["RUN_TAG", "DEFAULT_MIN_RUN_S", "is_ncs_recording", "ncs_groups", "ncs_runs", "list_ncs_runs",
           "parse_ncs_header", "read_ncs_chunk", "read_ncs_annotations", "validate_ncs_reader",
           "read_ncs_hardware_filters", "read_ncs_acquisition_system", "neuralynx_entry",
           "register_ncs_reader"]

logger = logging.getLogger(__name__)

HEADER_BYTES = 16384        # the text header of every Neuralynx file: a file of that size holds no data
RECORD_SAMPLES = 512        # samples per record of a .ncs
GAP_TOLERANCE_RECORDS = 0.25  # neo segments closer than this (in records) are one stretch: neo's own
                            # tolerance with strict_gap_mode=False, far above the jitter of the records
RUN_TAG = '_seg-'           # <folder>_seg-01: a run of a folder
DEFAULT_MIN_RUN_S = 1.0     # a stretch shorter than this (s) is not a run (a Start/Stop at once)
VALIDATE_SECONDS = 10       # window compared against the samples of the files (validate_ncs_reader)
MAX_OPEN_GROUPS = 4         # groups whose neo reader is kept open (_reader)

_SUFFIX = re.compile(r'_(\d{4})$')                          # a1_0003 -> group '0003'
_RUN = re.compile(r'^(?P<folder>.+)' + re.escape(RUN_TAG) + r'(?P<rank>\d+)$')
_TTL = re.compile(r'ttl=(-?\d+)')

_READERS = OrderedDict()    # (folder, files) -> neo reader, parsed once
_STRETCHES = {}             # (folder, file, size, mtime) -> stretches of a group, from one of its files


# ======================================================================
# The folder: its groups of files, and the runs they hold
# ======================================================================

def _has_ncs(folder):
    try:
        with os.scandir(folder) as entries:
            return any(e.is_file() and e.name.lower().endswith('.ncs') for e in entries)
    except OSError:
        return False


def _split(path):
    """(folder, rank) of a run <folder>_seg-NN, (folder, None) of a folder itself, None otherwise."""
    path = os.path.normpath(str(path))
    if os.path.isdir(path):
        return (path, None) if _has_ncs(path) else None
    match = _RUN.match(os.path.basename(path))
    if match:
        folder = os.path.join(os.path.dirname(path), match['folder'])
        if os.path.isdir(folder) and _has_ncs(folder):
            return folder, int(match['rank'])
    return None


def is_ncs_recording(path):
    """Whether `path` is a Neuralynx folder (holding .ncs files) or a run of one (<folder>_seg-NN).

    >>> from seegma.io.neuralynx import is_ncs_recording
    >>> is_ncs_recording('/data/sub-01/night_01.TRC')
    False
    """
    return _split(path) is not None


def _excluded(name, patterns):
    return any(fnmatch.fnmatch(name.lower(), str(p).lower()) for p in patterns)


def ncs_groups(folder, exclude_patterns=()):
    """{suffix: [the .ncs files of that group holding data]} of a folder, in the order of the suffixes
    ('' first, then '0001'...): the files holding only their header, and those matching
    `exclude_patterns`, left out; a group left with no file is left out too."""
    groups = {}
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name)
        if ext.lower() != '.ncs' or _excluded(name, exclude_patterns):
            continue
        if os.path.getsize(os.path.join(folder, name)) <= HEADER_BYTES:
            continue
        match = _SUFFIX.search(stem)
        groups.setdefault(match.group(1) if match else '', []).append(name)
    return dict(sorted(groups.items()))


def _events_file(folder, suffix):
    """The events file of a group (Events.nev, Events_0003.nev), None when it holds none."""
    name = 'Events.nev' if not suffix else f'Events_{suffix}.nev'
    path = os.path.join(folder, name)
    return name if os.path.isfile(path) and os.path.getsize(path) > HEADER_BYTES else None


def _open(folder, files):
    """neo's reader of `files` (names in `folder`), the other files of the folder left out."""
    from neo.rawio import NeuralynxRawIO
    keep = set(files)
    reader = NeuralynxRawIO(dirname=folder, exclude_filenames=[f for f in os.listdir(folder) if f not in keep],
                            strict_gap_mode=False)
    try:
        reader.parse_header()
    except ValueError as error:   # neo reads the channels of several rates, or records, as one block
        raise ValueError(f'{folder}: neo cannot read its {len(files)} files together ({error}) - the '
                         f'micro-electrodes, at another rate, are left out by a pattern of their file '
                         f'names (cfg.neuralynx_exclude, e.g. ["*_tt*"])') from error
    return reader


def _reader(folder, files):
    """The reader of a group, opened once and kept (the MAX_OPEN_GROUPS last used): opening scans
    every record of every file, reading a window afterwards costs one seek."""
    key = (os.path.normcase(os.path.abspath(folder)), tuple(files))
    if key in _READERS:
        _READERS.move_to_end(key)
        return _READERS[key]
    reader = _open(folder, files)
    _READERS[key] = reader
    while len(_READERS) > MAX_OPEN_GROUPS:
        _READERS.popitem(last=False)
    return reader


def _stretches_of(reader):
    """The stretches of signal of an open reader, in time: [(pieces, start)], `pieces` the neo
    segments it is made of [(segment, n_samples)], `start` its first sample in neo's time (s).
    Two segments closer than GAP_TOLERANCE_RECORDS are one stretch: neo may still cut one at a
    record not full, where the acquisition did not stop."""
    sfreq = float(reader.get_signal_sampling_rate(0))
    tolerance = GAP_TOLERANCE_RECORDS * RECORD_SAMPLES / sfreq
    stretches, end = [], None
    for seg in range(reader.header['nb_segment'][0]):
        start = float(reader.get_signal_t_start(0, seg, 0))
        n = int(reader.get_signal_size(0, seg, 0))
        if end is None or start - end > tolerance:
            stretches.append(([], start))
        stretches[-1][0].append((seg, n))
        end = start + n / sfreq
    return stretches


def _group_stretches(folder, files):
    """[(start as a date, duration in s)] of the stretches of a group, from ONE of its files: all
    the channels of a group are recorded together, and scanning one file takes a fraction of the
    time of scanning them all. Kept for the process, as long as that file does not change."""
    path = os.path.join(folder, files[0])
    stat = os.stat(path)
    key = (os.path.normcase(os.path.abspath(path)), stat.st_size, stat.st_mtime_ns)
    if key not in _STRETCHES:
        reader = _open(folder, files[:1])
        sfreq = float(reader.get_signal_sampling_rate(0))
        _STRETCHES[key] = [(_date(reader.global_t_start + start), sum(n for _, n in pieces) / sfreq)
                           for pieces, start in _stretches_of(reader)]
    return _STRETCHES[key]


def _date(seconds):
    """A timestamp of Pegasus (s since 1970, in local wall-clock time) as a date, labelled UTC."""
    return datetime.fromtimestamp(seconds, tz=timezone.utc)


def ncs_runs(folder, exclude_patterns=()):
    """Every stretch of signal of a folder, numbered: [(name, suffix, rank in its group, start,
    duration in s)], <folder>_seg-01 first. The short ones are listed too (list_ncs_runs leaves
    them out): their ranks keep the others' names whatever the minimum duration."""
    runs = []
    base = os.path.basename(os.path.normpath(folder))
    for suffix, files in ncs_groups(folder, exclude_patterns).items():
        for rank, (start, duration) in enumerate(_group_stretches(folder, files)):
            runs.append((f'{base}{RUN_TAG}{len(runs) + 1:02d}', suffix, rank, start, duration))
    return runs


def list_ncs_runs(folder, exclude_patterns=(), min_run_s=DEFAULT_MIN_RUN_S):
    """The names of the runs of a folder (ncs_runs), those shorter than `min_run_s` left out and
    logged."""
    runs = ncs_runs(folder, exclude_patterns)
    short = [(name, duration) for name, _, _, _, duration in runs if duration < min_run_s]
    if short:
        logger.warning(f'{folder}: {len(short)} stretch(es) shorter than {min_run_s:g} s left out, not '
                       f'runs: ' + ', '.join(f'{name} ({duration:.2f} s)' for name, duration in short))
    kept = [name for name, _, _, _, duration in runs if duration >= min_run_s]
    logger.info(f'{folder}: {len(kept)} run(s): '
                + ', '.join(f'{name} ({"group " + suffix if suffix else "first files"}, from '
                            f'{start:%H:%M:%S}, {duration:.1f} s)'
                            for name, suffix, _, start, duration in runs if duration >= min_run_s))
    return kept


def _locate(path, exclude_patterns, min_run_s):
    """(folder, suffix, rank in its group, name) of the run `path` names: <folder>_seg-NN, or the
    folder itself when it holds a single run."""
    folder, rank = _split(path) or (None, None)
    if folder is None:
        raise ValueError(f'{path}: neither a Neuralynx folder (holding .ncs files) nor a run of one '
                         f'(<folder>{RUN_TAG}NN)')
    runs = ncs_runs(folder, exclude_patterns)
    if rank is None:
        kept = [r for r in runs if r[4] >= min_run_s]
        if len(kept) != 1:
            raise ValueError(f'{folder} holds {len(kept)} runs ({", ".join(r[0] for r in kept) or "none"}): '
                             f'name one of them, <folder>{RUN_TAG}NN, or leave ieeg_file empty to take '
                             f'them all')
        name, suffix, in_group, _, _ = kept[0]
        return folder, suffix, in_group, name
    if not 1 <= rank <= len(runs):
        raise ValueError(f'{path}: {folder} holds {len(runs)} stretch(es) of signal, no {RUN_TAG}{rank:02d}')
    name, suffix, in_group, _, _ = runs[rank - 1]
    return folder, suffix, in_group, name


# ======================================================================
# The four operations of the registry (seegma.io.formats)
# ======================================================================

def parse_ncs_header(path, exclude_patterns=(), min_run_s=DEFAULT_MIN_RUN_S):
    """The uniform header of a run (seegma.io.formats), no signal read. Opens the reader of its
    group (kept under 'reader', as mne_lazy_entry keeps its raw) and the neo segments the run is made
    of ('pieces')."""
    folder, suffix, rank, name = _locate(path, exclude_patterns, min_run_s)
    files = ncs_groups(folder, exclude_patterns)[suffix]
    events = _events_file(folder, suffix)
    reader = _reader(folder, files + ([events] if events else []))
    streams = reader.header['signal_streams']
    channels = reader.header['signal_channels']
    if len(streams) != 1:
        rates = sorted({float(r) for r in channels['sampling_rate']})
        raise ValueError(f'{folder}: its .ncs files form {len(streams)} groups of channels that differ '
                         f'in rate ({rates} Hz) or in their records - the micro-electrodes are left '
                         f'out by a pattern of their file names (cfg.neuralynx_exclude, e.g. ["*_tt*"])')
    stretches = _stretches_of(reader)
    listed = _group_stretches(folder, files)
    if len(stretches) != len(listed):
        raise ValueError(f'{folder}: {len(listed)} stretch(es) of signal in {files[0]}, {len(stretches)} '
                         f'in all the files of the group: its channels were not recorded together')
    pieces, start = stretches[rank]
    sfreq = float(reader.get_signal_sampling_rate(0))
    n_samples = sum(n for _, n in pieces)
    n_channels = len(channels)
    meas_date = _date(reader.global_t_start + start)
    logger.info(f'{name}: {n_channels} channels at {sfreq:g} Hz, {n_samples / sfreq:.1f} s from '
                f'{meas_date:%Y-%m-%d %H:%M:%S.%f} (wall-clock time of the acquisition), files '
                f'{"_" + suffix if suffix else "without suffix"} of {folder}')
    return dict(
        format='.ncs',
        ch_names=[str(c) for c in channels['name']],
        sfreq_per_ch=np.full(n_channels, sfreq),
        unit_per_ch=[str(u) for u in channels['units']],        # 'uV': neo scales to microvolts
        n_samples_per_ch=np.full(n_channels, n_samples, dtype=np.int64),
        meas_date=meas_date,
        reader=reader,       # kept open: a window is then read from the memory-mapped files
        pieces=pieces,       # [(neo segment, n_samples)], in time
        folder=folder, files=files, run=name,
    )


def read_ncs_chunk(path, header, ch_indices, start_sample, stop_sample):
    """Samples [start_sample, stop_sample) of the run, of those channels, in microvolts (neo applies
    ADBitVolts and the sign of InputInverted). Registry key 'read_chunk'."""
    reader, idx = header['reader'], np.asarray(ch_indices)
    parts, offset = [], 0
    for seg, n in header['pieces']:
        a, b = max(int(start_sample) - offset, 0), min(int(stop_sample) - offset, n)
        if a < b:
            raw = reader.get_analogsignal_chunk(block_index=0, seg_index=seg, i_start=a, i_stop=b,
                                                stream_index=0, channel_indexes=idx)
            parts.append(reader.rescale_signal_raw_to_float(raw, dtype='float64', stream_index=0,
                                                            channel_indexes=idx))
        offset += n
        if offset >= stop_sample:
            break
    return np.concatenate(parts).T if parts else np.zeros((len(idx), 0))


def read_ncs_annotations(path, header):
    """The events of the run (its group's Events.nev), as (onsets in s from its first sample,
    durations, descriptions). Registry key 'annotations'.

    A TTL is described by its value ('4'), as a trigger code; any other event by its text
    ('Starting Recording'). An event between two stretches (during a stop) belongs to no run, but
    one within the gap tolerance of its ends is its own (Pegasus logs 'Starting Recording' a fraction
    of a millisecond before the first sample), placed on its first or last sample."""
    reader = header['reader']
    sfreq = float(header['sfreq_per_ch'][0])
    tolerance = GAP_TOLERANCE_RECORDS * RECORD_SAMPLES / sfreq
    pieces = [(float(reader.get_signal_t_start(0, seg, 0)), n) for seg, n in header['pieces']]
    first, last = pieces[0][0] - tolerance, pieces[-1][0] + pieces[-1][1] / sfreq + tolerance
    starts = np.array([t for t, _ in pieces])
    offsets = np.cumsum([0] + [n for _, n in pieces[:-1]])
    onsets, descriptions = [], []
    for e, channel in enumerate(reader.header['event_channels']):
        ttl = _TTL.search(str(channel['name']))
        ttl = int(ttl.group(1)) if ttl else 0
        stamps, _, labels = reader.get_event_timestamps(block_index=0, seg_index=0, event_channel_index=e,
                                                        t_start=first, t_stop=last)
        times = reader.rescale_event_timestamp(stamps, dtype='float64', event_channel_index=e)
        for t, label in zip(times, labels):
            k = max(int(np.searchsorted(starts, t, side='right')) - 1, 0)
            sample = offsets[k] + min(max((t - starts[k]) * sfreq, 0), pieces[k][1] - 1)
            onsets.append(sample / sfreq)
            descriptions.append(str(ttl) if ttl else str(label).strip())
    order = np.argsort(onsets, kind='stable')
    return (np.asarray(onsets, dtype=float)[order], np.zeros(len(onsets)),
            [descriptions[i] for i in order])


def validate_ncs_reader(path, header, ch_indices, ch_names, factor):
    """Cross-check the window read against the samples of the files themselves. Registry key
    'validate'.

    What neo does here and could get silently wrong is the mapping of the run's samples onto its
    segments and records (a record not full, a jitter between records): the first VALIDATE_SECONDS
    of two channels are compared with the int16 of their .ncs, record by record from the run's first
    timestamp, scaled by the ADBitVolts and the sign of their header."""
    from neo.rawio import NeuralynxRawIO
    reader = header['reader']
    sfreq = float(header['sfreq_per_ch'][0])
    n_check = int(min(VALIDATE_SECONDS * sfreq, header['n_samples_per_ch'][0]))
    idx = np.asarray(ch_indices[:2])
    checked = [header['ch_names'][i] for i in idx]
    logger.info(f'Reader self-check: comparing {checked} against the records of their files over the first '
                f'{n_check / sfreq:g} s')
    read = read_ncs_chunk(path, header, idx, 0, n_check)
    first = reader.global_t_start + float(reader.get_signal_t_start(0, header['pieces'][0][0], 0))
    by_name = {info['channel_names'][0]: (name, info) for name, info in reader.file_headers.items()
               if name.lower().endswith('.ncs')}
    for row, i in enumerate(idx):
        filename, info = by_name[header['ch_names'][i]]
        records = np.memmap(filename, dtype=NeuralynxRawIO._ncs_dtype, mode='r', offset=HEADER_BYTES)
        k = int(np.searchsorted(records['timestamp'], round(first * 1e6) - 1))
        samples, n = [], 0
        while n < n_check and k < len(records):
            valid = records['samples'][k][:records['nb_valid'][k]]
            samples.append(valid)
            n, k = n + len(valid), k + 1
        gain = float(info['bit_to_microVolt'][0]) * (-1 if info.get('input_inverted', False) else 1)
        direct = np.concatenate(samples)[:n_check].astype(float) * gain
        diff = float(np.max(np.abs(read[row] - direct))) if len(direct) == n_check else np.inf
        if diff > 1e-6:  # uV: the same int16 times the same gain, so equal but for float rounding
            logger.error(f'neo and the records of {filename} disagree on {header["ch_names"][i]} '
                         f'(max diff {diff:.3g} uV) - refusing to proceed')
            raise ValueError(f'Neuralynx read / records mismatch on {filename} (max diff {diff:.3g} uV) '
                             f'- aborting rather than risk producing a silently wrong cleaned copy')
    logger.info(f'Reader self-check OK: {checked} equal to the records of their files', extra={'to_console': False})


def read_ncs_hardware_filters(path, exclude_patterns=()):
    """The filters of the acquisition the .ncs headers of the run's group state, {'HighPass': 0.1,
    'LowPass': 1000.0} in Hz (DspLowCutFrequency / DspHighCutFrequency, None when not engaged
    - DSPLowCutFilterEnabled / DSPHighCutFilterEnabled False), each the setting most channels share;
    None when they state none. Reads the headers only (neo's NlxHeader). Registry key
    'hardware_filters'."""
    from neo.rawio.neuralynxrawio.nlxheader import NlxHeader
    from .formats import filter_of_most_channels
    folder, files = _files_of(path, exclude_patterns)

    def setting(info, enabled, frequency):
        if frequency not in info:
            return None
        return float(info[frequency]) if str(info.get(enabled, 'True')).strip() == 'True' else 0

    headers = [NlxHeader(os.path.join(folder, f)) for f in files]
    filters = {}
    filter_of_most_channels(filters, 'HighPass',
                            [setting(h, 'DSPLowCutFilterEnabled', 'DspLowCutFrequency') for h in headers])
    filter_of_most_channels(filters, 'LowPass',
                            [setting(h, 'DSPHighCutFilterEnabled', 'DspHighCutFrequency') for h in headers])
    return filters or None


def read_ncs_acquisition_system(path, exclude_patterns=()):
    """The system the .ncs headers of the run's group state: {'Manufacturer': 'Micromed',
    'ManufacturersModelName': 'ATLAS', 'SoftwareVersions': 'Pegasus 2.3.1'} from '-AcquisitionSystem
    Micromed ATLAS' (its first word the manufacturer, the rest the model) and '-ApplicationName Pegasus
    "2.3.1 "'; a key left out when its header does not say. Reads one header (neo's NlxHeader).
    Registry key 'acquisition_system'."""
    from neo.rawio.neuralynxrawio.nlxheader import NlxHeader
    folder, files = _files_of(path, exclude_patterns)
    if not files:
        return None
    info = NlxHeader(os.path.join(folder, files[0]))
    system = {}
    words = str(info.get('AcquisitionSystem', '')).split(maxsplit=1)
    if words:
        system['Manufacturer'] = words[0]
    if len(words) > 1:
        system['ManufacturersModelName'] = words[1].strip()
    # neo splits '-ApplicationName Pegasus "2.3.1 "' into ApplicationName and ApplicationVersion
    software = ' '.join(str(info.get(key, '')) for key in ('ApplicationName', 'ApplicationVersion')).strip()
    if software:
        system['SoftwareVersions'] = software
    return system or None


def _files_of(path, exclude_patterns):
    """(folder, the .ncs files of the group of the run `path`): of its first group for a folder."""
    folder, rank = _split(path) or (None, None)
    if folder is None:
        raise ValueError(f'{path}: neither a Neuralynx folder nor a run of one')
    groups = ncs_groups(folder, exclude_patterns)
    if rank is None:
        return folder, next(iter(groups.values()), [])
    runs = ncs_runs(folder, exclude_patterns)
    return folder, groups[runs[rank - 1][1]] if 1 <= rank <= len(runs) else []


# ======================================================================
# Registration
# ======================================================================

def neuralynx_entry(exclude_patterns=(), min_run_s=DEFAULT_MIN_RUN_S):
    """The registry entry of the .ncs folders (seegma.io.formats.register_format), the micro-electrodes
    left out by `exclude_patterns` and the stretches shorter than `min_run_s` (s) not runs."""
    exclude_patterns = tuple(exclude_patterns or ())
    return dict(header=partial(parse_ncs_header, exclude_patterns=exclude_patterns, min_run_s=min_run_s),
                read_chunk=read_ncs_chunk, annotations=read_ncs_annotations, validate=validate_ncs_reader,
                hardware_filters=partial(read_ncs_hardware_filters, exclude_patterns=exclude_patterns),
                acquisition_system=partial(read_ncs_acquisition_system, exclude_patterns=exclude_patterns),
                recording_of=is_ncs_recording,
                runs=partial(list_ncs_runs, exclude_patterns=exclude_patterns, min_run_s=min_run_s))


def register_ncs_reader(exclude_patterns=(), min_run_s=DEFAULT_MIN_RUN_S):
    """Register (again) the .ncs reader with seegma.io.formats with these settings: the registry calls
    every reader with the path alone, so they are bound here. Registered without them by the registry
    itself; the pipeline registers it with those of its cfg (cfg.neuralynx_exclude,
    cfg.neuralynx_min_run_s)."""
    from .formats import register_format
    register_format('.ncs', **neuralynx_entry(exclude_patterns, min_run_s))
