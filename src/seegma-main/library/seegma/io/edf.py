"""
EDF: reading an EDF(+) recording in bounded memory, and WRITING the EDF+ copy of the preprocessing
pipeline (step01).

Two roles in one module, because they share the same byte layout knowledge:

- as a source format, it implements for .edf the four operations of the pipeline's format registry
  (parse the header / read a window of samples / read the annotations / self-check the reader),
  and reads the acquisition filters its header states;
- as the OUTPUT format, it holds the small vectorized EDF+ writer of the pipeline's chunked export
  (write_edf_header + tal_records). The output of step01 is always EDF, whatever the input.

read_raw_edf_lazy and load_edf_copy, finally, are how the later steps reload the EDF copy step01
wrote.

Reading a large EDF cannot go through mne (see parse_edf_header), hence the minimal parser here.

A discontinuous EDF (EDF+D: a Natus export of a session whose acquisition was stopped and started
again) is read as the Neuralynx folders are (seegma.io.neuralynx): each stretch of signal between two
gaps of the time stamps of its records is a run of its own, named after the file and its rank,
<file stem>_seg-01.EDF, <file stem>_seg-02.EDF..., and read alone: the samples of a gap are never
made up. The file itself names its only stretch when it holds one. mne 1.13 does not do this: it
reads the records of an EDF+D one after the other as if they were contiguous, so the signal after a
gap is placed earlier than it was recorded, and the annotations after it fall beyond the data.

Provenance: preprocessing/functions/edf.py and io.load_data (Flore Boscher), moved here with
the logging going through the ``seegma.io.edf`` logger instead of a log_path argument.
"""
import logging
import os
import re
import warnings
from datetime import datetime, timedelta, timezone

import mne
import numpy as np

__all__ = ["DIG_MIN", "DIG_MAX", "RUN_TAG", "MIN_RUN_S", "read_raw_edf_lazy", "load_edf_copy",
           "is_edf_recording", "edf_runs", "list_edf_runs", "parse_edf_header",
           "read_edf_chunk", "read_edf_annotations", "validate_edf_reader",
           "read_edf_hardware_filters", "tal_records",
           "write_edf_header"]

logger = logging.getLogger(__name__)

DIG_MIN, DIG_MAX = -32767, 32767  # digital range written for every data signal of the EDF copy
RUN_TAG = '_seg-'   # <file stem>_seg-01.EDF: a stretch of signal of an EDF+D (seegma.io.neuralynx's tag)
MIN_RUN_S = 1.0     # a stretch shorter than this (s) is not a run: the copy is written in whole seconds
_RUN = re.compile(r'^(?P<stem>.+)' + re.escape(RUN_TAG) + r'(?P<rank>\d+)(?P<ext>\.edf)$', re.IGNORECASE)
_STRETCHES = {}     # (file, size, mtime) -> the stretches of an EDF+D, scanned once per process


# ======================================================================
# .edf as a SOURCE format (an entry of the format registry)
# ======================================================================

def read_raw_edf_lazy(edf_path, preload=False, exclude=()):
    """mne.io.read_raw_edf with a fallback for the 'mixed sampling rate forces preload' MemoryError.

    If mne raises a MemoryError, it usually means it had to *preload* the whole recording because the
    EDF mixes sampling rates (typically the EDF+ 'EDF Annotations' channel at a different rate from the
    data channels). In that case we retry while excluding that channel, so the uniform-rate data
    channels can still be read lazily. numpy's _ArrayMemoryError (raised when the allocation is too
    large for the available RAM) is a MemoryError subclass, so it is caught here too.

    Used by load_edf_copy to reload the EDF copy of the pipeline's step01 in its later steps.
    """
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=preload, exclude=exclude)
    except MemoryError as e:
        logger.warning(f"MemoryError reading {edf_path} ({e}). This EDF likely mixes sampling rates "
                       f"(the 'EDF Annotations' channel differs from the data), forcing mne to preload "
                       f"the whole recording. Retrying lazily while excluding the annotation channel.")
        raw = mne.io.read_raw_edf(edf_path, preload=preload, exclude=tuple(exclude) + ('EDF Annotations',))
        logger.info('EDF read lazily after excluding the annotation channel.')
    return raw


def load_edf_copy(edf_path, preload=False, exclude=()):
    """The EDF copy step01 wrote, read lazily (preload=False) by default so that arbitrarily long
    recordings (e.g. a full sleep night) can be inspected without holding the whole signal in RAM -
    the mne-qt-browser then lazy-loads only the visible window.

    See read_raw_edf_lazy for the mixed-sampling-rate MemoryError fallback. The annotations are not
    needed for the data-quality display (and, for the cognitive analyses, the triggers come from the
    step02 events file). Raises FileNotFoundError when the copy does not exist yet.
    """
    logger.info(f"Loading data from {edf_path}.", extra={'to_console': False})
    if not os.path.isfile(edf_path):
        logger.error(f"{edf_path} doesn't exist. Please run step01 before this step.")
        raise FileNotFoundError(f"{edf_path} doesn't exist. Please run step01 before this step.")
    try:
        raw = read_raw_edf_lazy(edf_path, preload=preload, exclude=exclude)  # data read in Volts
        logger.debug('EDF file loaded successfully.')
    except Exception as e:
        logger.error(f"Failed to read {edf_path}: {e}", exc_info=True)
        raise
    return raw


# ----------------------------------------------------------------------
# A discontinuous EDF (EDF+D): its stretches of signal, each a run
# ----------------------------------------------------------------------

def _split_edf_run(path):
    """(file, rank) of a run <file stem>_seg-NN.edf of an EDF+D, (path, None) of a file itself, None
    otherwise. A file of that name on disk is that file, not a run of another."""
    path = str(path)
    if os.path.isfile(path):
        return path, None
    match = _RUN.match(os.path.basename(path))
    if match:
        file = os.path.join(os.path.dirname(path), match['stem'] + match['ext'])
        if os.path.isfile(file):
            return file, int(match['rank'])
    return None


def is_edf_recording(path):
    """Whether `path` is an .edf file, or a run of one (<file stem>_seg-NN.edf: a stretch of signal
    of an EDF+D). Registry key 'recording_of'.

    >>> from seegma.io.edf import is_edf_recording
    >>> is_edf_recording('/data/sub-01/night_01.TRC')
    False
    """
    return os.path.splitext(str(path))[1].lower() == '.edf' and _split_edf_run(path) is not None


def _is_discontinuous(edf_path):
    """Whether the fixed header of the file says EDF+D (its first 256 bytes only)."""
    with open(edf_path, 'rb') as f:
        return f.read(256)[192:236].decode('ascii', errors='replace').strip().startswith('EDF+D')


def _edf_stretches(edf_path, fields):
    """[(first record, n records, onset in s)] of the stretches of signal of an EDF+D, in the order of
    its records; the whole file for any other EDF. Scanned once per process (the file's size and date
    as key)."""
    if not fields['reserved'].startswith('EDF+D'):
        return [(0, fields['n_records'], 0.0)]
    stat = os.stat(edf_path)
    key = (os.path.normcase(os.path.abspath(edf_path)), stat.st_size, stat.st_mtime_ns)
    if key not in _STRETCHES:
        _STRETCHES[key] = _scan_stretches(edf_path, fields)
    return _STRETCHES[key]


def _scan_stretches(edf_path, fields):
    """The stretches of an EDF+D, from the time stamp of each record: the first TAL of its first
    annotation signal, '+<onset>\\x14\\x14', in s from the start time of the header (EDF+ requires it
    in every record of an EDF+D). Two records follow each other when the second starts one record
    duration after the first, within what the time stamps can say: they are written with a few
    decimals (Natus: the millisecond, for 31.25 ms records), so the tolerance is their resolution;
    when the record duration is a whole number of it, the stamps are exact and the tolerance is half
    a sample. A gap shorter than that tolerance cannot be told from the rounding and is not one.

    Reads the annotation bytes of each record only (a seek per record), not the signal.
    """
    annot = np.where(fields['is_annotation'])[0]
    if not len(annot):
        raise ValueError(f'{edf_path}: a discontinuous EDF (EDF+D) without an EDF Annotations signal, so '
                         f'the time of its records is not known')
    spr = fields['n_samples_per_record']
    first_byte, n_bytes = int(spr[:annot[0]].sum()) * 2, int(spr[annot[0]]) * 2
    stamps = []
    with open(edf_path, 'rb') as f:
        for r in range(fields['n_records']):
            f.seek(fields['n_header_bytes'] + r * fields['bytes_per_record'] + first_byte)
            stamps.append(f.read(n_bytes).split(b'\x14', 1)[0].split(b'\x15', 1)[0].strip(b'\x00 '))
    onsets = np.empty(len(stamps))
    for r, stamp in enumerate(stamps):
        try:
            onsets[r] = float(stamp)
        except ValueError:
            raise ValueError(f'{edf_path}: record {r} of this EDF+D starts with no time stamp '
                             f'({stamp[:20]!r}), which the format requires') from None

    decimals = max(len(s.split(b'.', 1)[1]) if b'.' in s else 0 for s in stamps)
    resolution = 10.0 ** -decimals
    duration = fields['record_duration']
    exact = abs(duration / resolution - round(duration / resolution)) < 1e-9
    tolerance = (0.5 / float(fields['sfreq'][~fields['is_annotation']].max()) if exact else resolution) + 1e-9
    step = np.diff(onsets) - duration
    if np.any(step < -tolerance):
        r = int(np.argmax(step < -tolerance)) + 1
        raise ValueError(f'{edf_path}: record {r} of this EDF+D starts at {onsets[r]:.4f} s, before the '
                         f'end of record {r - 1} ({onsets[r - 1] + duration:.4f} s): its records overlap '
                         f'or are out of order')
    bounds = np.concatenate([[0], np.where(step > tolerance)[0] + 1, [len(onsets)]])
    stretches = [(int(a), int(b - a), float(onsets[a])) for a, b in zip(bounds[:-1], bounds[1:])]
    logger.info(f'{edf_path}: discontinuous EDF (EDF+D), {len(stretches)} stretch(es) of signal: '
                + ', '.join(f'+{onset:.3f} s for {n * duration:.1f} s' for _, n, onset in stretches))
    return stretches


def edf_runs(edf_path):
    """Every stretch of signal of an .edf file, numbered: [(name, first record, n records, onset in s
    from the start time of the header, duration in s)], <file stem>_seg-01.edf first, the short ones
    too (list_edf_runs leaves them out): their ranks keep the others' names. A continuous EDF is one
    stretch."""
    return _runs_of(edf_path, _parse_edf_header_fields(edf_path))


def _runs_of(edf_path, fields):
    stem, ext = os.path.splitext(os.path.basename(edf_path))
    return [(f'{stem}{RUN_TAG}{i + 1:02d}{ext}', first, n, onset, n * fields['record_duration'])
            for i, (first, n, onset) in enumerate(_edf_stretches(edf_path, fields))]


def list_edf_runs(edf_path):
    """The recordings an .edf file holds, as names in its folder: the file itself, unless it is an
    EDF+D whose gaps cut it into several stretches of at least MIN_RUN_S - then <stem>_seg-01.edf,
    <stem>_seg-02.edf... (those shorter left out, and logged). Registry key 'file_runs'. Reads the
    256 bytes of the fixed header only, unless the file is an EDF+D."""
    name = os.path.basename(edf_path)
    if not _is_discontinuous(edf_path):
        return [name]
    runs = edf_runs(edf_path)
    kept = [r for r in runs if r[4] >= MIN_RUN_S]
    short = [r for r in runs if r[4] < MIN_RUN_S]
    if short:
        logger.warning(f'{edf_path}: {len(short)} stretch(es) shorter than {MIN_RUN_S:g} s left out, not '
                       f'runs: ' + ', '.join(f'{r[0]} ({r[4]:.2f} s)' for r in short))
    if len(kept) <= 1:
        return [name]
    logger.info(f'{edf_path}: {len(kept)} runs: '
                + ', '.join(f'{r[0]} (+{r[3]:.0f} s, {r[4]:.1f} s)' for r in kept))
    return [r[0] for r in kept]


def _locate(path):
    """(file, its header fields, the run `path` names or None for the whole file). The run of an
    EDF+D is the stretch its rank names, or the only stretch of at least MIN_RUN_S of the file
    itself; several such stretches and no rank is an error that names them."""
    split = _split_edf_run(path)
    if split is None:
        raise FileNotFoundError(f'{path}: no such EDF file, nor a run <file stem>{RUN_TAG}NN.edf of one')
    file, rank = split
    fields = _parse_edf_header_fields(file)
    if not fields['reserved'].startswith('EDF+D'):
        if rank is not None:  # _split_edf_run found the file the name points to: say it is continuous
            raise ValueError(f'{path}: {os.path.basename(file)} is a continuous EDF, read whole: name it '
                             f'instead of a run {RUN_TAG}{rank:02d} of it')
        return file, fields, None
    runs = _runs_of(file, fields)
    if rank is not None:
        if not 1 <= rank <= len(runs):
            raise ValueError(f'{path}: {os.path.basename(file)} holds {len(runs)} stretch(es) of signal, '
                             f'no {RUN_TAG}{rank:02d}')
        return file, fields, runs[rank - 1]
    kept = [r for r in runs if r[4] >= MIN_RUN_S]
    if len(kept) != 1:
        start = fields['meas_date']
        listed = ', '.join(f'{name} ({duration:.1f} s from {start + timedelta(seconds=onset):%H:%M:%S})'
                           for name, _, _, onset, duration in kept) or 'none'
        raise ValueError(f'{file} is a discontinuous EDF (EDF+D) with {len(kept)} stretches of at least '
                         f'{MIN_RUN_S:g} s, each a run: {listed}. Name one run (ieeg_file in the preproc '
                         f'table), or leave ieeg_file empty to read every recording in the session folder.')
    return file, fields, kept[0]


def parse_edf_header(edf_path):
    """Parse an EDF(+)/BDF(+) header directly (no signal data read), bypassing mne.io.read_raw_edf.
    Registry key 'header'.

    Returns the uniform header description of the format registry, plus the .edf-only
    keys read back by read_edf_chunk / read_edf_annotations / validate_edf_reader ('labels',
    'data_idx', 'n_samples_per_record', 'phys_min', ... — the raw header fields; 'file', the file
    read; 'first_record' and 'onset', where the run starts in it, in records and in s).

    `edf_path` is a file, or a run of an EDF+D (<file stem>_seg-NN.edf, see the module docstring):
    the header is then that of its stretch, which starts (meas_date) at the start time of the file
    plus the time stamp of its first record.

    mne's EDF reader unconditionally parses annotations at Raw construction whenever the file has a
    TAL/'EDF Annotations' channel (mne/io/edf/edf.py: RawEDF.__init__ -> _read_segment_file), which
    allocates a (n_channels, n_total_samples) scratch array for the WHOLE recording regardless of
    preload or of excluding that channel by name - verified against mne 1.11.0's source and against a
    real ~9h/276-channel UAB sleep EDF: this is exactly the origin of the reported _ArrayMemoryError,
    and it is NOT fixed by excluding 'EDF Annotations' (that channel was never counted in the
    allocation to begin with; the allocation is sized for all the *other*, real data channels).
    EDFlib-Python's EDFreader also can't be used here: it rejects this file outright (its TAL
    validation is stricter than what this real clinical recording's annotation channel satisfies).

    This minimal parser reads only the fixed-layout ASCII header (a few hundred KB at most, regardless
    of recording length) to get per-signal label/sample-rate/physical-range/date, so the chunked
    export can then read signal data itself in bounded-memory chunks (see read_edf_chunk).
    """
    file, header, run = _locate(edf_path)
    header.update(file=file, first_record=0, onset=0.0)
    if run is not None:
        name, first, n, onset, duration = run
        header.update(first_record=first, n_records=n, onset=onset, run=name,
                      meas_date=header['meas_date'] + timedelta(seconds=onset))
        logger.info(f'{edf_path}: records {first}-{first + n - 1} of {file}, {duration:.1f} s from '
                    f'{header["meas_date"]:%Y-%m-%d %H:%M:%S.%f}')
    data_idx = np.where(~header['is_annotation'])[0]
    spr = header['n_samples_per_record']
    header.update(
        format='.edf',
        data_idx=data_idx,  # position of each DATA channel in the full signal list
        ch_names=[header['labels'][i] for i in data_idx],
        sfreq_per_ch=header['sfreq'][data_idx],
        unit_per_ch=[header['phys_dim'][i] for i in data_idx],
        n_samples_per_ch=(header['n_records'] * spr[data_idx]).astype(np.int64),
    )
    logger.info(f"{edf_path}: {len(data_idx)} data channels out of {header['ns']} signals, "
                f"{header['n_records']} records of {header['record_duration']}s", extra={'to_console': False})
    return header


def _parse_edf_header_fields(edf_path):
    """The raw fixed-layout EDF header fields, as stored in the file. See parse_edf_header, which
    wraps this into the uniform description the rest of the pipeline uses.
    """
    file_size = os.path.getsize(edf_path)
    with open(edf_path, 'rb') as f:
        header = f.read(256)
        version = header[0:8].decode('ascii', errors='replace').strip()
        reserved = header[192:236].decode('ascii', errors='replace').strip()
        n_header_bytes = int(header[184:192])
        n_records = int(header[236:244])
        record_duration = float(header[244:252])
        ns = int(header[252:256])

        labels = [f.read(16).decode('ascii', errors='replace').strip() for _ in range(ns)]
        f.read(80 * ns)  # transducer type (unused)
        phys_dim = [f.read(8).decode('ascii', errors='replace').strip() for _ in range(ns)]
        phys_min = np.array([float(f.read(8)) for _ in range(ns)])
        phys_max = np.array([float(f.read(8)) for _ in range(ns)])
        dig_min = np.array([float(f.read(8)) for _ in range(ns)])
        dig_max = np.array([float(f.read(8)) for _ in range(ns)])
        prefiltering = [f.read(80).decode('latin-1').strip() for _ in range(ns)]
        # dtype=int64 is required: np.array() of plain Python ints defaults to the platform C 'long',
        # which is 32-bit on Windows (unlike 64-bit on Linux/Mac). Byte offsets computed downstream
        # (record index * bytes per record) routinely exceed the ~2.1 billion int32 range for a
        # multi-hour recording, silently overflowing/wrapping and producing an invalid seek() position.
        n_samples_per_record = np.array([int(f.read(8)) for _ in range(ns)], dtype=np.int64)
        f.read(32 * ns)  # reserved per-signal (unused)

    # Fail loudly on anything this minimal parser does not know it handles correctly, rather than
    # silently mis-reading a file it hasn't been validated against.
    if version != '0':
        raise ValueError(f"{edf_path}: unsupported version marker {version!r} (expected '0'); this "
                          f"parser only supports plain EDF/EDF+, not BDF or other variants")
    # an EDF+D is read stretch by stretch: see _scan_stretches
    if record_duration <= 0:
        raise ValueError(f"{edf_path}: non-positive data record duration ({record_duration}s) is not supported")
    if n_records <= 0:
        raise ValueError(f"{edf_path}: invalid or unknown number of data records ({n_records})")
    bytes_per_record = int(np.sum(n_samples_per_record) * 2)  # EDF = 16-bit signed samples
    expected_size = n_header_bytes + n_records * bytes_per_record
    if expected_size != file_size:
        raise ValueError(f"{edf_path}: header declares {n_records} records of {bytes_per_record} bytes "
                          f"(+ {n_header_bytes}-byte header) = {expected_size} bytes, but the file is "
                          f"{file_size} bytes - header parsing may be wrong, or the file is truncated/corrupted")

    startdate = header[168:176].decode('ascii').strip()
    starttime = header[176:184].decode('ascii').strip()
    day, month, year = (int(x) for x in startdate.split('.'))
    year += 2000 if year < 85 else 1900  # EDF spec: 85-99 -> 1985-1999, 00-84 -> 2000-2084
    hour, minute, second = (int(x) for x in starttime.split('.'))

    is_annotation = np.array([lab.lower().replace(' ', '') == 'edfannotations' for lab in labels])

    return dict(
        labels=labels, is_annotation=is_annotation, phys_dim=phys_dim, prefiltering=prefiltering,
        phys_min=phys_min, phys_max=phys_max, dig_min=dig_min, dig_max=dig_max,
        n_samples_per_record=n_samples_per_record, sfreq=n_samples_per_record / record_duration,
        ns=ns, n_records=n_records, record_duration=record_duration, n_header_bytes=n_header_bytes,
        bytes_per_record=bytes_per_record, reserved=reserved,
        meas_date=datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc),
    )


def read_edf_chunk(edf_path, header, ch_indices, start_sample, stop_sample):
    """Read samples [start_sample, stop_sample) for ch_indices (indices into header['ch_names']) from
    an EDF, in the file's declared physical dimension. Registry key 'read_chunk'.

    Maps the data-channel indices to the absolute signal indices the file uses, since an EDF+ numbers
    its annotation channel among the signals — the one .edf-only quirk the generic layer would
    otherwise have to know about.
    """
    return _read_edf_signals(edf_path, header, header['data_idx'][np.asarray(ch_indices)],
                             start_sample, stop_sample)


def _read_edf_signals(edf_path, header, signal_indices, start_sample, stop_sample):
    """Read samples [start_sample, stop_sample) for signal_indices (ABSOLUTE signal indices, which
    must all share one sample rate) converted to physical units (i.e. in the file's declared physical
    dimension for those channels, e.g. uV - not yet converted to Volts).

    Reads whole data records with a single bulk file.read() + vectorized numpy reshape/slicing
    (unlike mne/EDFlib-Python, which decode sample-by-sample in a Python loop), and never touches
    bytes outside the requested record range, so total I/O over a full chunked pass is bounded by the
    file size, not by n_channels * n_samples like mne's annotation-parsing step.
    """
    spr_all = header['n_samples_per_record']
    spr = spr_all[signal_indices[0]]
    if not np.all(spr_all[signal_indices] == spr):
        raise ValueError('_read_edf_signals requires all requested channels to share the same '
                          'sample rate (samples per data record)')

    rec_start = start_sample // spr
    rec_stop = int(np.ceil(stop_sample / spr))
    n_recs = rec_stop - rec_start

    # a run of an EDF+D: its samples count from the first record of its stretch, in the file
    with open(header.get('file', edf_path), 'rb') as f:
        f.seek(header['n_header_bytes'] + (header.get('first_record', 0) + rec_start) * header['bytes_per_record'])
        raw_bytes = f.read(n_recs * header['bytes_per_record'])

    all_samples_per_record = int(np.sum(spr_all))
    block = np.frombuffer(raw_bytes, dtype='<i2').reshape(n_recs, all_samples_per_record)
    ch_offsets = np.concatenate([[0], np.cumsum(spr_all)])

    out = np.empty((len(signal_indices), n_recs * spr), dtype=np.float64)
    for out_i, ch in enumerate(signal_indices):
        digital = block[:, ch_offsets[ch]:ch_offsets[ch] + spr].reshape(-1).astype(np.float64)
        gain = (header['phys_max'][ch] - header['phys_min'][ch]) / (header['dig_max'][ch] - header['dig_min'][ch])
        out[out_i] = header['phys_min'][ch] + (digital - header['dig_min'][ch]) * gain

    local_start = start_sample - rec_start * spr
    local_stop = local_start + (stop_sample - start_sample)
    return out[:, local_start:local_stop]


def read_edf_annotations(edf_path, header):
    """Parse the EDF+ 'EDF Annotations' channel(s), as (onsets in seconds, durations, descriptions).
    Registry key 'annotations'.

    Reads the records in bounded batches and keeps only the bytes of the annotation signal, so an
    arbitrarily long recording costs no more memory than its annotations. Each data record holds a
    sequence of TALs, NUL-separated: 'onset[\\x15duration]\\x14text\\x14'. The first TAL of every
    record is the record's own timestamp and carries no text, so it drops out on its own.

    For a run of an EDF+D, the records of its stretch only, and the onsets counted from its start
    (they are written from the start time of the file).
    """
    annot_idx = np.where(header['is_annotation'])[0]
    if len(annot_idx) == 0:
        logger.info(f'{edf_path} holds no EDF Annotations channel')
        return np.array([]), np.array([]), []

    spr_all = header['n_samples_per_record']
    offsets = np.concatenate([[0], np.cumsum(spr_all)])
    total_samples = int(np.sum(spr_all))
    n_records = header['n_records']
    batch = max(1, int(8e6 // header['bytes_per_record']))  # ~8 MB of records at a time

    first_record = header.get('first_record', 0)
    onsets, durations, descriptions = [], [], []
    with open(header.get('file', edf_path), 'rb') as f:
        for rec_start in range(0, n_records, batch):
            n_recs = min(batch, n_records - rec_start)
            f.seek(header['n_header_bytes'] + (first_record + rec_start) * header['bytes_per_record'])
            block = np.frombuffer(f.read(n_recs * header['bytes_per_record']),
                                  dtype='<i2').reshape(n_recs, total_samples)
            for ch in annot_idx:
                col = np.ascontiguousarray(block[:, offsets[ch]:offsets[ch] + spr_all[ch]])
                for record_bytes in col.view(np.uint8):
                    for tal in record_bytes.tobytes().split(b'\x00'):
                        if not tal.strip(b'\x00'):
                            continue
                        fields = tal.split(b'\x14')
                        head = fields[0].split(b'\x15')
                        try:
                            onset = float(head[0])
                            duration = float(head[1]) if len(head) > 1 and head[1] else 0.0
                        except ValueError:  # not a TAL (padding, or a malformed block)
                            continue
                        for text in fields[1:]:
                            if text:
                                onsets.append(onset)
                                durations.append(duration)
                                descriptions.append(_decode_tal_text(text))
    logger.info(f'{len(onsets)} annotations read from the EDF Annotations channel', extra={'to_console': False})
    return (np.asarray(onsets, dtype=float) - header.get('onset', 0.0), np.asarray(durations, dtype=float),
            descriptions)


def _decode_tal_text(text):
    """An annotation text of an EDF+: UTF-8 as the format requires, latin-1 for the acquisition systems
    that write their local encoding anyway (latin-1 maps every byte, so this never fails)."""
    try:
        return text.decode('utf-8')
    except UnicodeDecodeError:
        return text.decode('latin-1')


def validate_edf_reader(edf_path, header, ch_indices, ch_names, factor,
                        n_check_channels=2, n_check_seconds=10):
    """Cross-check read_edf_chunk against mne.io.read_raw_edf on a small channel subset. Registry key
    'validate': a guardrail run once per file, so that a reader that mis-parses a file it was never
    validated against fails loudly instead of producing a silently wrong copy.

    Reading a SMALL channel subset via mne is safe even for a huge recording (the memory blowup
    described in parse_edf_header's docstring only happens when mne has to allocate a scratch array
    sized for *all* the real data channels at once - not for a couple of them), though it still has to
    scan through the whole file once for its annotation parsing, so this can take a few minutes on a
    very large recording.
    """
    signal_indices = header['data_idx'][np.asarray(ch_indices)]
    # mne only knows the labels of the FILE: ch_names may already be the renamed ones of the copy
    # (e.g. 'C1' -> 'LA01' at UAB), which would match nothing in it
    check_names = [header['labels'][i] for i in signal_indices[:n_check_channels]]
    sfreq = header['sfreq'][signal_indices[0]]
    n_samples_check = int(min(n_check_seconds * sfreq,
                              header['n_records'] * header['n_samples_per_record'][signal_indices[0]]))
    logger.info(f'Reader self-check: comparing {check_names} against mne.io.read_raw_edf over the '
                f'first {n_check_seconds}s (this reads through the whole file once for annotation '
                f'parsing, so it can take a few minutes on a very large recording)')

    # only the samples are compared: latin-1 maps every byte, so a source whose annotations are not
    # the UTF-8 of EDF+ (an accent written in the local encoding) is not refused for them
    with warnings.catch_warnings():
        # an EDF+D: mne, reading its records as contiguous, finds the annotations after a gap beyond
        # its data - only the samples are compared here
        warnings.filterwarnings('ignore', message='Omitted .* outside data range')
        raw_check = mne.io.read_raw_edf(header.get('file', edf_path), preload=False, include=check_names,
                                        verbose=False, encoding='latin1')
    # mne reads the records of an EDF+D one after the other, gaps ignored: a run starts at the
    # sample of its first record there
    first = int(header.get('first_record', 0) * header['n_samples_per_record'][signal_indices[0]])
    ref_volts = raw_check.get_data(start=first, stop=first + n_samples_check)
    idx_map = np.array([header['labels'].index(ch) for ch in raw_check.ch_names])
    mine_volts = _read_edf_signals(edf_path, header, idx_map, 0, n_samples_check) * factor

    max_diff_uV = float(np.max(np.abs(ref_volts - mine_volts))) * 1e6
    if max_diff_uV > 1.0:  # 1 uV: far above float rounding noise, far below any real physiological signal
        logger.error(f"Custom EDF reader disagrees with mne on {raw_check.ch_names} (max diff "
                     f"{max_diff_uV:.3g} uV) - refusing to proceed on {edf_path}")
        raise ValueError(f"Custom EDF reader/mne mismatch on {edf_path} (max diff {max_diff_uV:.3g} uV) "
                          f"- aborting rather than risk producing a silently wrong cleaned copy")
    logger.info(f"Reader self-check OK: {raw_check.ch_names} match mne within {max_diff_uV:.3g} uV "
                f"over the first {n_check_seconds}s", extra={'to_console': False})


# 'HP:0.1Hz LP:75Hz N:50Hz': the prefiltering field of each signal, as the EDF specification writes
# it; 'HP:DC' is a high-pass not engaged
_PREFILTER = {name: re.compile(rf'\b{key}\s*:\s*(DC|\d+(?:[.,]\d+)?)\s*(kHz|mHz|Hz)?', re.IGNORECASE)
              for name, key in (('HighPass', 'HP'), ('LowPass', 'LP'))}
_HZ = {'khz': 1e3, 'mhz': 1e-3, 'hz': 1.0, '': 1.0}


def _prefilter_hz(text, name):
    """The cutoff `name` states in a prefiltering field, in Hz: 0 for DC (not engaged), None when it
    states none."""
    found = _PREFILTER[name].search(text)
    if found is None:
        return None
    value, unit = found.groups()
    if value.upper() == 'DC':
        return 0.0
    return float(value.replace(',', '.')) * _HZ[(unit or '').lower()]


def read_edf_hardware_filters(edf_path):
    """The acquisition filters an EDF recording states in the prefiltering field of its signals
    ('HP:0.1Hz LP:75Hz N:50Hz'), as cfg.hardware_filters declares them - {'HighPass': 0.1,
    'LowPass': 75.0} - or None when it states none. Registry key 'hardware_filters'.

    The setting most data channels share (seegma.io.formats.filter_of_most_channels); 'HP:DC' or a
    0 Hz cutoff is a filter not engaged (None). The field is free text, often left empty (in every
    Grenoble and UAB recording looked at, 2026-10): those state nothing.
    """
    from .formats import filter_of_most_channels
    split = _split_edf_run(edf_path)   # a run of an EDF+D: the header of its file
    fields = _parse_edf_header_fields(split[0] if split else edf_path)
    texts = [text for text, annot in zip(fields['prefiltering'], fields['is_annotation']) if not annot]
    filters = {}
    for name in _PREFILTER:
        filter_of_most_channels(filters, name, [_prefilter_hz(text, name) for text in texts])
    return filters or None


# ======================================================================
# EDF+ WRITING (the output format of step01, whatever the input)
# ======================================================================

def _format_edf_number(value, width=8):
    """Format a number as ASCII text within an EDF fixed-width field. Tries the plain repr first, and
    if it doesn't fit (e.g. too many decimals), progressively drops decimal precision until it does -
    same approach edfio/EDFlib use internally for this same EDF-spec constraint.
    """
    s = str(int(value)) if float(value).is_integer() else repr(float(value))
    if len(s) <= width:
        return s
    for prec in range(width, -1, -1):
        s = f'{value:.{prec}f}'
        if len(s) <= width:
            return s
    raise ValueError(f'Cannot format {value} to fit an {width}-character EDF field')


def _edf_field(value, width):
    s = str(value)
    if len(s) > width:
        raise ValueError(f"EDF field value {s!r} exceeds the {width}-character field width")
    return s.ljust(width).encode('ascii')


def tal_records(annotations, n_records):
    """Build the EDF+ annotation block of every 1-second data record, and the number of 2-byte
    samples each block needs.

    EDF+ requires the first TAL of every record to timestamp that record ('+<record onset>\\x14\\x14'),
    which is what makes the file a valid continuous EDF+ (EDF+C); the source annotations are then
    appended to the record their onset falls in. Every block is padded with NULs to the same length,
    since EDF declares one sample count per signal for the whole file. An annotation outside the
    records (before the start of a cropped copy, or after its end) is left out.

    >>> import numpy as np
    >>> from seegma.io.edf import tal_records
    >>> blocks, n = tal_records(([-0.5, 1.25], [0, 0], ['before', 'stim']), n_records=2)
    >>> [bytes(b).rstrip(b'\\x00') for b in blocks]
    [b'+0\\x14\\x14', b'+1\\x14\\x14\\x00+1.25\\x14stim\\x14']
    """
    onsets, durations, descriptions = annotations
    blocks = [bytearray(f'+{r}\x14\x14'.encode('latin-1')) for r in range(n_records)]
    for onset, duration, description in zip(onsets, durations, descriptions):
        # floor, not int: int() rounds towards 0, so an annotation less than 1 s BEFORE the exported
        # window (onset -0.5 after a crop) would land in record 0 with a negative onset
        record = int(np.floor(onset))
        if not 0 <= record < n_records:  # annotation outside the exported window (cropped head or tail)
            continue
        onset_txt = f'+{onset:.3f}'.rstrip('0').rstrip('.')
        tal = onset_txt
        if duration:
            tal += f'\x15{duration:.3f}'.rstrip('0').rstrip('.')
        tal += f'\x14{description}\x14'
        # UTF-8, as EDF+ requires and mne reads: a source annotation with an accent ('réveil') written
        # in latin-1 makes mne refuse the whole copy when the later steps reload it
        blocks[record] += b'\x00' + tal.encode('utf-8')
    # +1 byte for the NUL that terminates the last TAL of a record, then round up to whole samples
    n_samples = max(8, max((len(b) + 1 + 1) // 2 for b in blocks))
    padded = np.zeros((n_records, n_samples * 2), dtype=np.uint8)
    for i, b in enumerate(blocks):
        padded[i, :len(b)] = np.frombuffer(bytes(b), dtype=np.uint8)
    return padded, n_samples


def write_edf_header(f, ch_names, sfreq, phys_min_arr, phys_max_arr, meas_date, n_records,
                     units, annot_samples_per_record=0):
    """Write a minimal, standard-conformant continuous EDF+ header for len(ch_names) signals, all at
    the same integer sfreq, one 1-second data record at a time. n_records must be known up front (it
    is, from the source recording's duration), so the header
    is written once and never needs to be patched after writing data.

    `units` is the physical dimension of each channel, one string per channel (see
    seegma.preprocess.cleaning.get_unit_factors): 'uV' for the voltage channels, and its own dimension for a channel
    that is not a voltage (a SpO2 sensor in '%', a pulse rate in bpm), so the copy stays readable.

    The dimension is deliberately NOT conditioned on channel type (e.g. mne's own EDF exporter writes
    '' for its 'stim' channel type): this pipeline's stim channels are analog photodiode/trigger
    voltage signals, not abstract event codes, and are recorded as plain uV in the source files
    (verified against a real UAB file) like every other voltage channel, so treating them differently
    here would be inconsistent for no reason.

    phys_min_arr/phys_max_arr: one physical min/max PER CHANNEL (not per channel type - EDF/BDF has no
    reliable notion of channel type to key off, and this pipeline's own seeg/eeg/eog/... classification
    is a name-based heuristic, not something read from the file - so, like mne's
    physical_range='channelwise', every channel gets its own true data-derived range; see
    the pipeline's chunked export (_scan_physical_ranges) for how these are computed without loading
    the whole recording).

    annot_samples_per_record: if > 0, one extra signal named 'EDF Annotations' is declared as the LAST
    one, holding that many 2-byte samples per record (see tal_records). EDF+ mandates that layout for
    annotations, and mne reads them back from it.
    """
    ns = len(ch_names) + (1 if annot_samples_per_record else 0)
    f.write(_edf_field('0', 8))
    f.write(_edf_field('X X X X', 80))  # patient id: not read back downstream, kept minimal/anonymous
    f.write(_edf_field(f'Startdate {meas_date.strftime("%d-%b-%Y").upper()} X X X', 80))
    f.write(_edf_field(meas_date.strftime('%d.%m.%y'), 8))
    f.write(_edf_field(meas_date.strftime('%H.%M.%S'), 8))
    f.write(_edf_field(256 + 256 * ns, 8))
    f.write(_edf_field('EDF+C', 44))
    f.write(_edf_field(n_records, 8))
    f.write(_edf_field(1, 8))  # 1-second data records
    f.write(_edf_field(ns, 4))  # number of signals: 4-byte field (unlike every other main-header field)

    # Per-signal fields, data channels first and the annotation channel (if any) last. The annotation
    # signal carries text, not a measurement: no physical dimension, and the -1/1 physical range and
    # -32768/32767 digital range the EDF+ spec prescribes for it.
    annot = bool(annot_samples_per_record)
    for ch in ch_names:
        f.write(_edf_field(ch[:16], 16))
    if annot:
        f.write(_edf_field('EDF Annotations', 16))
    for _ in range(ns):
        f.write(_edf_field('', 80))  # transducer type
    for unit in units:
        f.write(_edf_field(unit, 8))
    if annot:
        f.write(_edf_field('', 8))
    for pmin in phys_min_arr:
        f.write(_edf_field(_format_edf_number(pmin), 8))
    if annot:
        f.write(_edf_field(-1, 8))
    for pmax in phys_max_arr:
        f.write(_edf_field(_format_edf_number(pmax), 8))
    if annot:
        f.write(_edf_field(1, 8))
    for _ in ch_names:
        f.write(_edf_field(DIG_MIN, 8))
    if annot:
        f.write(_edf_field(-32768, 8))
    for _ in ch_names:
        f.write(_edf_field(DIG_MAX, 8))
    if annot:
        f.write(_edf_field(32767, 8))
    for _ in range(ns):
        f.write(_edf_field('', 80))  # prefiltering
    for _ in ch_names:
        f.write(_edf_field(int(sfreq), 8))
    if annot:
        f.write(_edf_field(int(annot_samples_per_record), 8))
    for _ in range(ns):
        f.write(bytes(32))  # reserved per-signal
