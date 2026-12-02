"""Reading BCI2000 .dat recordings (UAB): header, signal, state vector.

It implements, for .dat, the four operations of the format registry of seegma.io.formats (parse
the header / read a window of samples / read the annotations / self-check the reader), and registers
them there when the pipeline's functions are imported - without a task, as nothing here reads
cfg.py: step01, which writes the annotations into the EDF copy, registers them again with the
triggers of its cfg (register_dat_reader). It stays in the pipeline rather than moving to seegma
with the other readers because it rests on FileReader.py, which is GPL-licensed (3.0 or later,
licenses/FileReader-GPL-3.0.txt), while seegma is MIT: see licenses/README.md.

Why not FileReader.bcistream (the BCPy2000 reader shipped in scripts/FileReader.py): it opens the
.dat in TEXT mode to parse the header, so Python's text reader buffers ~8 kB ahead and decodes the
binary signal that follows the ASCII header with the machine's locale encoding. That raises a
UnicodeDecodeError as soon as one of those bytes is not decodable — verified on a synthetic file in
both modes ('utf-8' chokes on 0xDA, and cp1252 has no mapping for 0x81/0x8D/0x90/0x9D either). It
only ever works when the bytes right after the header happen to be decodable. FileReader is
third-party GPL code (BCPy2000, Jeremy Hill) that we do not modify, so the header is parsed here in
binary instead — while still handing the parameter and state lines to FileReader's own ParseParam /
ParseState, so the meaning of a parameter stays defined in exactly one place.
"""
from functools import partial

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from FileReader import ParseParam, ParseState  # pure text parsers (no file I/O), shared with bcistream
from contextlib import redirect_stderr
from io import StringIO
from seegma.io.formats import register_format

__all__ = ['parse_dat_header', 'read_dat_signals_chunk', 'read_dat_states', 'measure_dat_clock_drift',
           'read_dat_annotations', 'read_data_from_dat', 'validate_dat_reader', 'register_dat_reader']

# The reader is registered with seegma.io.formats (see the bottom of this module), whose operations
# take no log_path: it logs through this logger, which logger_config routes into the run's log file
# like the library's own.
logger = logging.getLogger('preproc.bci2000')


def parse_dat_header(dat_path):
    """Parse a BCI2000 .dat header (no signal data read) and return a dict describing the recording.
    Registry key 'header' (see seegma.io.formats).

    Holds the uniform description documented in seegma.io.formats ('format', 'ch_names',
    'sfreq_per_ch', 'unit_per_ch', 'n_samples_per_ch', 'meas_date'), plus the .dat-only keys:

        'sfreq', 'n_channels', 'n_frames', 'unit'             (single-valued, for validate_dat_reader)
        'headerlen', 'bytesperframe', 'stateveclen', 'dtype'  (layout, for read_dat_signals_chunk)
        'state_defs'                                          (for read_dat_states)

    A BCI2000 recording stores one frame per sample: n_channels values of 'dtype', followed by
    stateveclen bytes of state vector.
    """
    params, state_defs = {}, {}
    with open(dat_path, 'rb') as f:
        first = f.readline().decode('latin-1').split()  # latin-1 maps every byte, explicitly
        headline = dict(zip([tok.rstrip('=') for tok in first[::2]], first[1::2]))
        missing = [k for k in ('HeaderLen', 'SourceCh', 'StatevectorLen') if k not in headline]
        if missing:
            logger.error(f'{dat_path}: BCI2000 header is missing {missing}')
            raise ValueError(f'{dat_path}: BCI2000 header is missing {missing}')
        header_len = int(headline['HeaderLen'])
        n_channels = int(headline['SourceCh'])
        state_vec_len = int(headline['StatevectorLen'])
        section = ''
        # FileReader.Warn writes straight to sys.stderr, so no warnings filter can catch it. It fires
        # on every parameter BCI2000 stores as the literal 'auto' while declaring it an int
        # (SourceMin, SourceMax, VisualizeSource*), none of which this pipeline reads - four lines of
        # noise per file. Captured here and re-emitted into the log: nothing is lost, the console
        # stays readable, and a warning about a parameter we DO use is still on record.
        parser_stderr = StringIO()
        with redirect_stderr(parser_stderr):
            while f.tell() < header_len:
                line = f.readline().decode('latin-1')
                if not line.strip():
                    continue
                if line.lstrip().startswith('['):
                    section = line.strip()
                    continue
                try:
                    # Parameters are 'Category type Name= value(s) //comment'; state vector
                    # definitions are 'Name length startVal bytePos bitPos' — only the former hold '='.
                    if 'State Vector Definition' in section and '=' not in line:
                        rec = ParseState(line)
                        state_defs[rec.pop('name')] = rec
                    elif '=' in line:
                        rec = ParseParam(line)
                        params[rec.pop('name')] = rec.get('scaled', rec['val'])
                except Exception as e:  # e.g. a line straddling the end of the header
                    logger.warning(f'Could not parse header line {line.strip()!r}: {e}')
    for warning in parser_stderr.getvalue().splitlines():
        if warning.strip():
            logger.info(f'BCI2000 header parser: {warning.strip()}', extra={'to_console': False})

    dtype = np.dtype(headline.get('DataFormat', 'int16')).newbyteorder('<')  # BCI2000 is little-endian
    bytes_per_frame = n_channels * dtype.itemsize + state_vec_len
    n_frames = (os.path.getsize(dat_path) - header_len) // bytes_per_frame
    if 'SamplingRate' not in params:
        logger.error(f'{dat_path}: no SamplingRate in the Parameter Definition section')
        raise ValueError(f'{dat_path}: no SamplingRate in the Parameter Definition section')
    sfreq = float(str(params['SamplingRate']).rstrip('Hz'))
    ch_names = list(params.get('ChannelNames') or [f'Ch{i + 1}' for i in range(n_channels)])
    if len(ch_names) != n_channels:
        logger.error(f'{dat_path}: {len(ch_names)} channel names for {n_channels} channels')
        raise ValueError(f'{dat_path}: {len(ch_names)} channel names for {n_channels} channels')
    logger.info(f'{dat_path}: {n_channels} channels, {n_frames} samples at {sfreq} Hz')

    header = dict(
        format='.dat',
        ch_names=ch_names, sfreq=sfreq, n_channels=n_channels, n_frames=n_frames,
        meas_date=_parse_dat_date(params.get('StorageTime')),
        headerlen=header_len, bytesperframe=bytes_per_frame, stateveclen=state_vec_len,
        dtype=dtype, state_defs=state_defs, params=params,
        # Uniform per-channel view: a .dat holds one rate and one unit for every channel, but the
        # generic layer must be able to ask each channel individually (an EDF can differ per channel).
        sfreq_per_ch=np.full(n_channels, sfreq),
        n_samples_per_ch=np.full(n_channels, n_frames, dtype=np.int64),
    )
    header['unit'] = _dat_unit(dat_path, header, params)
    header['unit_per_ch'] = [header['unit']] * n_channels
    return header


def _dat_unit(dat_path, header, params):
    """Unit the samples are expressed in: the header's SourceChGain when it is there and identical
    for every channel, otherwise inferred from the amplitude of the first channel (same rule as the
    original read_dat_file).
    """
    gains = params.get('SourceChGain')
    if gains is not None:
        gains = list(gains)[:header['n_channels']]
        if not all(str(u).lower() == str(gains[0]).lower() for u in gains):
            logger.error("All channels don't have the same unit: the script must be adapted to "
                         "convert channels in the same unit")
            raise ValueError("All channels don't have the same unit: the script must be adapted to "
                             "convert channels in the same unit")
        logger.info(f'All channels are expressed in {gains[0]}')
        return str(gains[0])
    logger.warning('Unit information absent from .dat file')
    probe = read_dat_signals_chunk(dat_path, header, np.array([0]), 0,
                                   min(int(30 * header['sfreq']), header['n_frames']))
    med = float(np.nanmedian(np.abs(probe)))
    unit = '1V' if med < 1e-4 else '1muV'
    logger.info(f'Median value of first channel = {med}. Assuming data in '
                f'{"V" if unit == "1V" else "uV"}.')
    return unit


def _parse_dat_date(storage_time):
    """Recording date from the .dat StorageTime parameter, in the layouts BCI2000 writes it
    ('Sun Sep 13 12:26:40 2020' or '2020-09-13T12:26:40').

    Declared UTC, like the original read_dat_file did, so that both step01 paths timestamp a
    recording identically (BCI2000 writes local wall-clock time; nothing in the file says the zone).
    """
    for fmt in ('%a %b %d %H:%M:%S %Y', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S'):
        try:
            return datetime.strptime(str(storage_time).strip(), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    logger.error(f'Could not read the recording date from StorageTime={storage_time!r}')
    raise ValueError(f'Could not read the recording date from StorageTime={storage_time!r}')


def _dat_memmap(dat_path, header):
    """Memory-map the whole recording as (n_frames, bytes_per_frame) raw bytes. Nothing is read until
    a slice is taken, and only the sliced rows are ever materialized — the technique used by the
    RawDat lazy reader, and what makes reading a bounded window of a huge .dat possible.
    """
    return np.memmap(dat_path, dtype='uint8', mode='r', offset=header['headerlen'],
                     shape=(header['n_frames'], header['bytesperframe']))


def read_dat_signals_chunk(dat_path, header, ch_indices, start_sample, stop_sample):
    """Read samples [start_sample, stop_sample) for ch_indices, in the unit declared by the header
    (see parse_dat_header['unit']; not converted to Volts here).

    Returns (len(ch_indices), stop - start) float64.
    """
    n_bytes_signal = header['bytesperframe'] - header['stateveclen']
    mm = _dat_memmap(dat_path, header)
    try:
        # ascontiguousarray materializes ONLY this window, and makes the .view below legal
        frames = np.ascontiguousarray(mm[start_sample:stop_sample, :n_bytes_signal])
    finally:
        del mm  # release the mapping as soon as the window has been copied out
    frames = frames.view(header['dtype'])  # (n_samples, n_channels)
    return frames[:, ch_indices].T.astype(np.float64)


def read_dat_states(dat_path, header, state_name, start_sample=0, stop_sample=None):
    """Decode one BCI2000 state (e.g. cfg.event_code_dat = 'StimulusCode') from the state vector that
    closes each frame, for samples [start_sample, stop_sample).

    Same bit arithmetic as FileReader.bcistream.decode (the state occupies `length` bits starting at
    `bitPos` of the byte at `bytePos`), but reading only the state bytes of the requested window
    instead of decoding the whole recording frame by frame.
    """
    if state_name not in header['state_defs']:
        raise KeyError(f'No state {state_name!r} in this .dat (states: {sorted(header["state_defs"])})')
    sd = header['state_defs'][state_name]
    stop_sample = header['n_frames'] if stop_sample is None else stop_sample
    n_bytes_signal = header['bytesperframe'] - header['stateveclen']
    n_bytes = (sd['bitPos'] + sd['length'] + 7) // 8
    first = n_bytes_signal + sd['bytePos']

    mm = _dat_memmap(dat_path, header)
    try:
        raw = np.array(mm[start_sample:stop_sample, first:first + n_bytes], dtype=np.uint64)
    finally:
        del mm
    values = np.zeros(raw.shape[0], dtype=np.uint64)
    for i in range(n_bytes):  # little-endian within the state vector
        values |= raw[:, i] << np.uint64(8 * i)
    values >>= np.uint64(sd['bitPos'])
    return values & np.uint64((1 << sd['length']) - 1)


def measure_dat_clock_drift(dat_path):
    """How fast the amplifier really samples, measured with the clock of the BCI2000 PC: the drift, in
    ppm, of the recording's time base (samples / declared SamplingRate) against the PC's.

    BCI2000 writes the PC time into the SourceTime state at every block of samples: a 16-bit count of
    milliseconds, wrapping every 65.5 s. Unwrapped, and fitted against the index of the first sample
    of each block, it gives the number of samples per PC second - 2048.093 for a UAB recording
    declared at 2048 Hz, i.e. +45.6 ppm. Measured WITHOUT any trigger, it is what the drift between the
    behavioural file (timed by the PC) and the recording has to be if nothing but the clocks differ.

    Positive: the recording counts more time than the PC. Returns None when the file has no SourceTime.
    """
    header = parse_dat_header(dat_path)
    if 'SourceTime' not in header['state_defs']:
        logger.info(f'{dat_path}: no SourceTime state, the clock drift cannot be measured')
        return None
    source_time = read_dat_states(dat_path, header, 'SourceTime').astype(np.int64)
    block_starts = np.where(np.diff(source_time) != 0)[0] + 1
    if len(block_starts) < 10:
        logger.warning(f'{dat_path}: SourceTime changes {len(block_starts)} times only, no drift measured')
        return None
    wrap = 1 << header['state_defs']['SourceTime']['length']
    pc_ms = np.unwrap(source_time[block_starts] * 2 * np.pi / wrap) * wrap / (2 * np.pi)
    ms_per_sample = np.polyfit(block_starts, pc_ms, 1)[0]
    drift_ppm = (1000 / ms_per_sample / header['sfreq'] - 1) * 1e6
    logger.info(f'{dat_path}: {1000 / ms_per_sample:.4f} samples per PC second for a declared '
                f"{header['sfreq']:g} Hz - clock drift {drift_ppm:+.1f} ppm (from SourceTime)")
    return drift_ppm


def read_dat_annotations(dat_path, header, state_name='', event_desc=None):
    """The recording's trigger events, as (onsets in seconds, durations, descriptions).

    Events are the rising edges of the BCI2000 state `state_name` (cfg.event_code_dat, i.e.
    'StimulusCode'), named through `event_desc` (cfg.original_mapping, code -> name). Codes absent
    from that mapping are dropped, as mne.annotations_from_events(event_desc=dict) would. The sleep
    analysis has no task configuration, hence no name to give a code: no annotation is produced.
    """
    empty = (np.array([]), np.array([]), [])
    if not event_desc:
        logger.info('No task configuration (sleep analysis): no annotation built from the state vector')
        return empty
    if state_name not in header['state_defs']:
        logger.warning(f'No state {state_name!r} in {dat_path} (states: {sorted(header["state_defs"])}): '
                       f'no annotation built')
        return empty

    logger.info(f'Extracting state {state_name} from {dat_path}')
    stim = read_dat_states(dat_path, header, state_name).astype(np.int64)
    diff = np.diff(stim)
    changes = np.where(diff > 0)[0] + 1  # rising edges
    codes = stim[changes]
    # Counted PER CODE, not just listed: {1: 150, 2: 84} says something '[1 2]' does not.
    per_code = dict(sorted(Counter(codes.tolist()).items()))
    logger.info(f'Found {len(changes)} events in {state_name}, per code: {per_code}')
    # A rising edge only catches a change to a HIGHER value. That is enough whenever the state
    # returns to 0 between stimuli (the usual BCI2000 layout, verified on the UAB recordings), but a
    # paradigm that goes straight from one code to a lower one would have those events silently
    # dropped - so say so rather than report a count that is quietly short.
    missed = np.where((diff < 0) & (stim[1:] != 0))[0] + 1
    if len(missed):
        logger.warning(f'{len(missed)} transitions to a LOWER non-zero code '
                       f'({dict(sorted(Counter(stim[missed].tolist()).items()))}) are not counted as '
                       f'events: {state_name} does not return to 0 between stimuli in this file, so '
                       f'the rising-edge rule misses them')
    keep = np.array([int(c) in event_desc for c in codes], dtype=bool)
    if not keep.all():
        logger.info(f'Ignoring {int((~keep).sum())} events whose code is absent from '
                    f'original_mapping ({sorted(event_desc)})')
    onsets = changes[keep] / header['sfreq']
    descriptions = [str(event_desc[int(c)]) for c in codes[keep]]
    # The per-name breakdown is logged for every format by seegma.io.formats.read_source_annotations;
    # what is worth saying here is how many of the state's events survived the mapping.
    logger.info(f'{len(onsets)} annotations built from {len(changes)} {state_name} events')
    return onsets, np.zeros(len(onsets)), descriptions


def read_data_from_dat(filename, hlen, fsize, dtype, nchan, dbytes, n_frames = None, start = 0):
    """Frame-by-frame .dat reader (struct-style, one file.read() per frame).

    Superseded by read_dat_signals_chunk, which is both faster and bounded in memory, but kept as the
    INDEPENDENT reference implementation the chunked reader is validated against on every file
    (validate_dat_reader).
    """
    file_size = os.path.getsize(filename)
    # Number of complete frames in file
    if n_frames is None:
        n_frames = (file_size - hlen) // fsize
        logger.info(f'Found no frame in {filename}. n_frames = (file_size - hlen) // fsize = {n_frames}')
    data = np.empty((nchan, n_frames), dtype=dtype) # Preallocate output array
    try:
        with open(filename, "rb") as f:
            logger.info(f'{filename} opened successfully: reading data...')
            f.seek(hlen + start*fsize)
            for i in range(n_frames):
                raw = f.read(fsize)
                # Safety check (should not happen)
                if len(raw) != fsize:
                    logger.error(f'Expected {fsize} frames at sample {i}, found {len(raw)}')
                    raise EOFError("Unexpected len of frame")
                frame_data = np.frombuffer(raw[:dbytes],dtype=dtype,count=nchan)
                data[:, i] = frame_data
    except Exception as e:
        logger.error(f"Failed open file {filename}: {e}", exc_info=True)
        raise ValueError(f'Failed open file {filename}')

    return data


def validate_dat_reader(dat_path, header, ch_indices, ch_names, factor=None,
                        n_check_channels=2, n_check_seconds=10):
    """Cross-check read_dat_signals_chunk (memory-mapped) against read_data_from_dat (frame by frame,
    an independent implementation) over the first seconds of the file. Registry key 'validate'; see
    seegma.io.formats.validate_source_reader for why this guardrail exists.

    `factor` is part of the uniform registry signature but unused here: both readers return the same
    raw integers, so the comparison needs no unit conversion.
    """
    check_idx = np.asarray(ch_indices[:n_check_channels])
    n_samples_check = int(min(n_check_seconds * header['sfreq'], header['n_frames']))
    logger.info(f'Reader self-check: comparing {[ch_names[i] for i in range(len(check_idx))]} against '
                f'read_data_from_dat over the first {n_check_seconds}s')

    ref = read_data_from_dat(dat_path, header['headerlen'], header['bytesperframe'],
                             header['dtype'], header['n_channels'],
                             header['bytesperframe'] - header['stateveclen'],
                             n_frames=n_samples_check)[check_idx]
    mine = read_dat_signals_chunk(dat_path, header, check_idx, 0, n_samples_check)

    max_diff = float(np.max(np.abs(ref.astype(np.float64) - mine)))
    if max_diff > 0:  # both read the very same integers: any difference at all is a parsing bug
        logger.error(f'Chunked .dat reader disagrees with read_data_from_dat (max diff {max_diff:.3g} '
                     f'in raw units) - refusing to proceed on {dat_path}')
        raise ValueError(f'Chunked .dat reader / read_data_from_dat mismatch on {dat_path} '
                         f'(max diff {max_diff:.3g}) - aborting rather than risk producing a '
                         f'silently wrong cleaned copy')
    logger.info(f'Reader self-check OK: identical to read_data_from_dat over the first '
                f'{n_check_seconds}s', extra={'to_console': False})


def register_dat_reader(state_name='', event_desc=None):
    """Register (again) the .dat reader with seegma.io.formats, its annotations read from the state
    `state_name` (cfg.event_code_dat) and named through `event_desc` (cfg.original_mapping): the
    registry calls every reader with (path, header) alone, so the two are bound here. Registered
    without them when this module is imported, i.e. with no annotation; step01 registers it with
    those of its cfg."""
    register_format('.dat', header=parse_dat_header, read_chunk=read_dat_signals_chunk,
                    annotations=partial(read_dat_annotations, state_name=state_name,
                                        event_desc=event_desc),
                    validate=validate_dat_reader, clock_drift=measure_dat_clock_drift)


register_dat_reader()
