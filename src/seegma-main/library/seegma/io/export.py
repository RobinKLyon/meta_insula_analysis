"""
How the pipeline's step01 copies a recording to EDF: read, cleaned, optionally down-sampled and written one
bounded chunk at a time.

The whole recording is never held in memory, so a 1 GB task file and a 35 GB sleep night go through
the very same code. Holding it whole was the original design, and was abandoned on measurement: its
peak reached 3.5x the signal in float64 (mne's EDF export), so an ordinary 1 GB task TRC needed
~14 GB of free RAM. The chunked export writes the same EDF (checked on a real TRC: same channels,
samples, date and annotations, signal within 0.1 uV, i.e. the 16-bit rounding), in under 20 s for a
1 GB TRC.

step01 calls the two public operations of this module in turn:

    open_recording        the header only - channels, rates, units, date - no signal read
    (crop.crop_manually and cleaning.remove_aux_channels then narrow what will be read)
    clean_and_export_edf  interpolate the invalid samples and write the EDF+ copy

Cleaning and writing are one call, because they cannot be two: there is never a whole recording to
hand from one to the other, the cleaning runs TWICE over each chunk (pass 1 measures every channel's
true physical range, which the EDF header must declare before the first sample is written; pass 2
writes), and each cleaned chunk goes straight to disk. The interpolation itself is
seegma.preprocess.cleaning.interpolate_invalid_samples.

NOTHING here is format-specific. Reading a source recording goes through seegma.io.formats, the
single registry of what each format can do (add a format there, see its docstring); writing goes
through seegma.io.edf, since the output is always EDF whatever the input.

Why a custom EDF writer rather than mne's: the source-read side is necessarily custom for a large
EDF (see seegma.io.edf.parse_edf_header), and the write side is then written the same way
for consistency and speed. Writing is comparatively low-risk because we fully control the output layout ourselves (one
sfreq for every channel, standard continuous EDF+), unlike reading, which has to cope with whatever
a given source file actually contains.

Provenance: preprocessing/functions/chunked_export.py (Flore Boscher), moved here without
log_path arguments (the ``seegma.io.export`` logger instead); cfg.thresh_extremes and cfg.down_freq
became the `thresh` and `down_freq` arguments of clean_and_export_edf.
"""
import gc
import logging
import os
import time
from datetime import timedelta

import numpy as np

from ..chunking import chunk_bounds
from ..log import log_chunk_progress, write_collected_report
from ..preprocess.cleaning import check_amplitude_plausible, get_unit_factors, interpolate_invalid_samples
from .edf import DIG_MAX, DIG_MIN, tal_records, write_edf_header
from .formats import parse_source_header, read_source_annotations, read_source_chunk, validate_source_reader

__all__ = ["open_recording", "clean_and_export_edf", "CHUNK_OVERLAP_SEC"]

logger = logging.getLogger(__name__)


# ======================================================================
# The chunks: cut by seegma.chunking.chunk_bounds, sized against the available RAM
# (chunk_sec=None) and padded with CHUNK_OVERLAP_SEC on each side. Computed ONCE per file (_finalise_source): the same
# chunking must be used by both passes, so that the physical ranges pass 1 measures are exactly those
# pass 2 encodes against.
# ======================================================================

# down_freq, when set, is applied at the end of each chunk (_downsample): the reading, the
# chunking and the interpolation all stay at the recording's rate, and only the EDF is written lower.
# The resampled chunk is smaller than the one it comes from, so the sizing still holds.
CHUNK_OVERLAP_SEC = 5          # seconds read on each side of a chunk and discarded after interpolation,
                               # so a NaN / extreme run near a boundary still has valid neighbours.


# ======================================================================
# open_recording
# ======================================================================

def open_recording(filepath):
    """Open a raw recording (.trc / .dat / .edf / a Neuralynx run..., see seegma.io.formats) for step01:
    read its HEADER only.

    No signal is read here - the recording is never held in RAM. What is returned is a 'recording'
    dict describing it and WHICH of its channels are selected; the signal is read later, one chunk
    at a time, by clean_and_export_edf.

    Every channel is selected at this stage, auxiliary ones included: crop.crop_manually then narrows
    the exported period, and cleaning.remove_aux_channels the channels.

    Keys at this point:
        'filepath', 'header' : the recording and its uniform description (see seegma.io.formats)
        'ch_indices'         : the selected channels, as indices into header['ch_names']
        'ch_names'           : their names
    cleaning.remove_aux_channels narrows the last two; clean_and_export_edf then adds what the export
    needs (rate, unit, chunking) - see _finalise_source.

    A header the format's parser rejects (a truncated file, an EDF+D holding several stretches and
    named whole...) raises here, with the parser's own explanation, before anything is written.
    """
    header = parse_source_header(filepath)
    ch_names = list(header['ch_names'])
    on_disk = (f'{os.path.getsize(filepath) / 1024 ** 3:.2f} GB on disk' if os.path.isfile(filepath)
               else 'a run')  # a stretch of the files of a Neuralynx folder, or of an EDF+D
    logger.info(f'{filepath} ({on_disk}) opened: '
                f'{len(ch_names)} channels, {int(header["n_samples_per_ch"].max())} samples '
                f'(header only, no signal read)', extra={'to_console': False})
    return dict(filepath=filepath, header=header,
                ch_indices=np.arange(len(ch_names)), ch_names=ch_names)


def _finalise_source(source, chunk_duration_sec, overlap_sec, down_freq, thresh):
    """Complete a source, once the auxiliary channels have been dropped, with everything the export
    needs: the common rate and unit of the KEPT channels, the exported window, and the chunking.

    Deliberately not done in open_recording: the sampling rate is a property of the channels
    actually KEPT, and an auxiliary channel is allowed to differ from them. Adds to the dict:
        'n_channels', 'ch_names_out'     : how many are kept, and their 16-char EDF labels
        'sfreq'                          : their common sampling frequency, an integer
        'factors', 'out_scale', 'units_out', 'is_voltage' : per-channel unit handling
                                           (see seegma.preprocess.cleaning.get_unit_factors)
        'crop_start', 'meas_date'        : where the exported window starts, in samples and as a date
        'duration_sec', 'n_samples_kept' : the exported window, cropped to the last full second
        'chunks', 'n_chunks'             : the chunking (seegma.chunking.Chunk), fixed for the whole file
        'sfreq_out', 'thresh'            : the rate the copy is written at, and the extreme-value
                                           threshold (V) of the cleaning
    """
    header, ch_indices, ch_names = source['header'], source['ch_indices'], source['ch_names']
    n_channels = len(ch_names)

    # --- the kept channels must share one rate and one unit (the EDF copy declares one of each)
    sfreq_kept = header['sfreq_per_ch'][ch_indices]
    if not np.all(sfreq_kept == sfreq_kept[0]):
        logger.error(f"Kept channels don't all share the same sampling frequency: "
                     f"{dict(zip(ch_names, sfreq_kept))}")
        raise ValueError("Kept channels don't all share the same sampling frequency")
    if not float(sfreq_kept[0]).is_integer():
        logger.error(f"Non-integer sampling frequency {sfreq_kept[0]}: chunked export requires an integer rate")
        raise ValueError(f"Non-integer sampling frequency {sfreq_kept[0]}: chunked export requires an integer rate")
    sfreq = int(sfreq_kept[0])

    # Units are handled PER CHANNEL: a recording may legitimately mix them (a UAB SpO2 sensor is in
    # '%', its pulse rate in bpm, next to sEEG channels in µV). get_unit_factors warns about the
    # channels that differ from the majority rather than aborting, converts the voltage ones to Volts
    # and leaves the others untouched, and says what dimension each must be declared with in the copy.
    units = [str(header['unit_per_ch'][i]).strip() for i in ch_indices]
    factors, out_scale, units_out, is_voltage = get_unit_factors(units, ch_names)

    # --- the exported window, and how it is cut up. crop.crop_manually may have narrowed it: the
    # samples outside [crop_start, crop_stop) are then simply never read.
    n_samples_total = int(header['n_samples_per_ch'][ch_indices].min())
    crop_start = int(source.get('crop_start', 0))
    crop_stop = int(source.get('crop_stop', n_samples_total))
    duration_sec = int((crop_stop - crop_start) / sfreq)  # to the last full second: one EDF record = 1 s
    n_samples_kept = duration_sec * sfreq
    # The copy starts where the window starts, so its measurement date moves with it
    meas_date = header['meas_date'] + timedelta(seconds=crop_start / sfreq)
    if crop_start or crop_stop != n_samples_total:
        logger.info(f'Exporting the window {crop_start}-{crop_stop} of {n_samples_total} samples '
                    f'({duration_sec}s), starting at {meas_date}')

    truncated = [ch for ch in ch_names if len(ch) > 16]
    if truncated:
        logger.warning(f"Channel names truncated to 16 characters for the EDF label: {truncated}")

    # The copy may be written at a lower rate than the recording (down_freq). Everything the
    # chunking does stays at the SOURCE rate - bounds, overlap, reading - and the resampling happens
    # at the end of each chunk (_read_and_interpolate_chunk); only the EDF is written at sfreq_out.
    sfreq_out = int(down_freq or sfreq)
    if sfreq_out > sfreq:
        logger.error(f'down_freq = {sfreq_out} Hz is above the {sfreq} Hz of the recording')
        raise ValueError(f'down_freq = {sfreq_out} Hz, but {os.path.basename(source["filepath"])} '
                         f'was recorded at {sfreq} Hz: this copies a recording, it does not invent '
                         f'samples. Lower it, or set it to None.')
    if sfreq_out != sfreq:
        logger.info(f'The copy will be written at {sfreq_out} Hz instead of {sfreq} Hz '
                    f'(down_freq), anti-aliased by scipy.signal.resample_poly')

    # chunk_duration_sec None, the normal case: as long as the available RAM allows. Whole seconds,
    # the last chunk holding what is left: every bound stays a whole second, as the EDF records are
    # sized for the channels the reader really decodes per chunk: all of the file's for a reader
    # that cannot read a subset (Micromed, header 'n_channels_read'), the kept ones otherwise
    n_read = max(n_channels, int(header.get('n_channels_read', 0)))
    chunks = chunk_bounds(n_samples_kept, sfreq, chunk_duration_sec, overlap_sec=overlap_sec,
                          n_channels=n_read)
    n_chunks = len(chunks)
    chunk_sec = (chunks[0].stop - chunks[0].start) // sfreq if chunks else 0
    logger.info(f'Exporting {duration_sec}s of data ({n_channels} channels, {sfreq} Hz) in {n_chunks} '
                f'chunks of {chunk_sec}s (+/-{overlap_sec}s overlap)')

    source.update(
        crop_start=crop_start, meas_date=meas_date,
        n_channels=n_channels, ch_names_out=[ch[:16] for ch in ch_names],
        sfreq=sfreq, sfreq_out=sfreq_out, factors=factors, out_scale=out_scale, units_out=units_out,
        is_voltage=is_voltage, thresh=thresh,
        duration_sec=duration_sec, n_samples_kept=n_samples_kept,
        chunks=chunks, n_chunks=n_chunks,
    )
    return source


# ======================================================================
# Guardrails, run once per file before committing to a long export
# ======================================================================

def _self_check_source(source, validate_reader=True):
    """Two checks run once per file, before an export that can take hours: the chunked reader agrees
    with the format's reference reader (seegma.io.formats.validate_source_reader), and the amplitude of the
    signal is plausible for its declared unit.

    The plausibility check looks at a 30-second sample of ONE channel only, not at the whole
    recording, which is never in RAM.
    """
    # Both checks are about VOLTAGE channels: the reader cross-check compares in µV, and an amplitude
    # is only implausible relative to a voltage unit. A '%' or bpm channel is skipped here.
    if not source['is_voltage'].any():
        volt = np.array([], dtype=int)
    else:
        # among the voltage channels, those sharing the first one's factor (a recording could mix µV
        # and mV): the cross-check below compares against one scalar factor
        first_volt = int(np.argmax(source['is_voltage']))
        volt = np.where(source['is_voltage'] & (source['factors'] == source['factors'][first_volt]))[0]
    if len(volt) == 0:
        logger.warning('No voltage channel among those kept: skipping the reader cross-check and the '
                       'amplitude plausibility check')
        return
    factor = float(source['factors'][volt[0]])

    if validate_reader:
        validate_source_reader(source['filepath'], source['header'],
                               source['ch_indices'][volt], [source['ch_names'][i] for i in volt],
                               factor)
    n_check = min(int(30 * source['sfreq']), source['n_samples_kept'])
    sample_check = read_source_chunk(source['filepath'], source['header'],
                                     source['ch_indices'][volt[:1]], 0, n_check) * factor
    check_amplitude_plausible(sample_check, 'volts (V)')
    del sample_check


# ======================================================================
# Reading and cleaning one chunk (shared by both passes)
# ======================================================================

def _iter_chunk_bounds(source):
    """Yield (chunk_i, core_start, core_stop, pad_start, pad_stop) sample bounds for the overlap-save
    chunking scheme shared by both passes (source['chunks'], from seegma.chunking.chunk_bounds).

    The CORE is the region this chunk is responsible for; the PAD adds CHUNK_OVERLAP_SEC on each
    side, read and cleaned but then discarded, so that a NaN/extreme run sitting on a chunk boundary
    still has valid neighbours to interpolate from. The first and last chunks have no pad on their
    outer side, and the last core holds whatever is left — the peak memory is therefore reached on any
    interior chunk.
    """
    for chunk_i, chunk in enumerate(source['chunks']):
        yield chunk_i, chunk.start, chunk.stop, chunk.read_start, chunk.read_stop


def _downsample(source, data, core_start, core_stop):
    """One padded chunk brought from `sfreq` to `sfreq_out`, and where its core now sits.

    `scipy.signal.resample_poly` with the ratio in lowest terms: a polyphase FIR that filters and
    decimates in one pass, so nothing above the new Nyquist is folded back into the signal. The
    filter is applied to the PADDED chunk and the core is cut afterwards, which is what keeps its
    edges free of the filter's transient - the overlap is seconds, the transient a few samples. Only
    the first and last chunks of a recording have no padding on their outer side, so only the very
    first and last samples of the copy carry it.

    Every chunk bound is a whole number of seconds (chunk, overlap and total length are all multiples
    of sfreq), so `seconds * sfreq_out` is exact: no chunk is a sample short or long, and their
    lengths add up to the duration written in the header.

    It runs AFTER the interpolation, never before: a NaN put through a filter spreads over its whole
    support, and the invalid samples are what the interpolation has just removed.
    """
    from math import gcd
    from scipy.signal import resample_poly
    sfreq, sfreq_out = source['sfreq'], source['sfreq_out']
    g = gcd(sfreq_out, sfreq)
    data = resample_poly(data, sfreq_out // g, sfreq // g, axis=1)
    return data, core_start * sfreq_out // sfreq, core_stop * sfreq_out // sfreq


def _read_and_interpolate_chunk(source, path_nans, path_extremes, pad_start, pad_stop,
                                keep_range, nan_collector, extreme_collector):
    """Read one padded chunk and interpolate its invalid samples
    (seegma.preprocess.cleaning.interpolate_invalid_samples: NaNs first, then extreme values), returning only the core
    (non-overlap) region, in the unit each channel is declared with in the EDF copy (µV for the
    voltage channels, their own unit for the others - see seegma.preprocess.cleaning.get_unit_factors).

    The interpolation runs on data converted to Volts, because the threshold is in Volts; the
    conversion to the output unit happens after it. A channel not in a voltage unit has no extreme
    value: only its NaNs are interpolated.

    Interpolation is ALL the cleaning left at this point: the auxiliary channels were dropped once
    and for all by cleaning.remove_aux_channels, on indices, so they are never among the channels
    read here.

    Shared by both passes so the exact same cleaning runs identically whether the caller is scanning
    for the true physical range (pass 1) or writing (pass 2).
    """
    # + crop_start: chunk bounds count from the start of the EXPORTED window, the reader from the
    # start of the source recording
    offset = source['crop_start']
    data = read_source_chunk(source['filepath'], source['header'], source['ch_indices'],
                             pad_start + offset, pad_stop + offset) * source['factors'][:, None]
    # the threshold is in Volts: a channel in another unit ('%', bpm) is never an extreme value
    thresh = np.where(source['is_voltage'], source['thresh'], np.inf)
    data = interpolate_invalid_samples(data, source['ch_names'], thresh, path_nans,
                                       path_extremes, idx_offset=pad_start,
                                       nan_collector=nan_collector,
                                       extreme_collector=extreme_collector, keep_range=keep_range)
    core_local_start, core_local_stop = keep_range
    if source['sfreq_out'] != source['sfreq']:
        data, core_local_start, core_local_stop = _downsample(
            source, data, core_local_start, core_local_stop)
    # To the unit each channel is written with: V -> µV for a voltage channel, unchanged otherwise
    return data[:, core_local_start:core_local_stop] * source['out_scale'][:, None]




# ======================================================================
# Pass 1/2: each channel's true physical range, in bounded memory
# ======================================================================

def _say_extremes(extremes, thresh):
    """The extreme samples of the whole recording, said once (the chunks say nothing at the console):
    how many, in which channels, and the channels that held too few valid samples to be repaired and
    were set to 0 instead. `extremes` is the merged report of write_collected_report, or None."""
    if extremes is None or not len(extremes):
        return
    zeroed = []
    if 'zeroed' in extremes.columns:
        zeroed = sorted(extremes.loc[extremes['zeroed'], 'Channel'].unique())
    repaired = extremes[~extremes['Channel'].isin(zeroed)]
    if len(repaired):
        per_channel = repaired.groupby('Channel')['n_samples'].sum().sort_values(ascending=False)
        top = ', '.join(f'{ch} ({int(n)})' for ch, n in per_channel.head(5).items())
        logger.warning(f'{int(per_channel.sum())} extreme samples (> {thresh:g} V) in {len(per_channel)} '
                       f'channel(s), replaced by a linear interpolation of their valid neighbours: '
                       f'{top}' + (', ...' if len(per_channel) > 5 else ''))
    if zeroed:
        logger.warning(f'{zeroed}: more than 3/4 of a chunk beyond {thresh:g} V, too few samples to '
                       f'interpolate from: set to 0 there and marked bad in channels.tsv. For a channel '
                       f'bad throughout, check its physical range in the recording header.')


def _scan_physical_ranges(source, path_nans, path_extremes):
    """Pass 1/2: the true min/max of every channel AFTER cleaning, tracked as a running min/max over
    the chunks so that no more than one chunk is ever in memory. Also writes the nan/extremes reports.

    This pass exists because the EDF copy declares each channel's own physical range (so that each
    channel keeps the full 16-bit resolution) - and the true range cannot be known without having
    seen the whole recording. Channel *type* (seeg/eeg/eog/...) is deliberately not used to pick it: that
    is a name-based heuristic of this pipeline, while EDF has no reliable per-channel type of its own.

    Returns (phys_min_arr, phys_max_arr), guaranteed to satisfy max > min for every channel.
    """
    t_scan = time.time()
    phys_min_arr = np.full(source['n_channels'], np.inf)
    phys_max_arr = np.full(source['n_channels'], -np.inf)
    nan_collector, extreme_collector = [], []

    for chunk_i, core_start, core_stop, pad_start, pad_stop in _iter_chunk_bounds(source):
        core_data_uV = _read_and_interpolate_chunk(
            source, path_nans, path_extremes, pad_start, pad_stop,
            (core_start - pad_start, core_stop - pad_start), nan_collector, extreme_collector)
        phys_min_arr = np.minimum(phys_min_arr, core_data_uV.min(axis=1))
        phys_max_arr = np.maximum(phys_max_arr, core_data_uV.max(axis=1))
        del core_data_uV
        gc.collect()
        log_chunk_progress(logger, 'Scan', chunk_i, source['n_chunks'], t_scan)

    degenerate = phys_max_arr <= phys_min_arr
    if np.any(degenerate):
        logger.warning(f"Constant/degenerate channels (using pmin+1 as pmax, like mne's own exporter): "
                        f"{[source['ch_names'][i] for i in np.where(degenerate)[0]]}")
        phys_max_arr[degenerate] = phys_min_arr[degenerate] + 1

    write_collected_report(nan_collector, path_nans)
    _say_extremes(write_collected_report(extreme_collector, path_extremes), source['thresh'])
    logger.info(f'Scan pass done in {time.time() - t_scan:.1f}s')
    return phys_min_arr, phys_max_arr


# ======================================================================
# Pass 2/2: write the EDF+ copy
# ======================================================================

def _write_edf_chunks(source, phys_range, annotations, edf_path, path_nans, path_extremes):
    """Pass 2/2: write the EDF+ copy, one chunk at a time, now that every channel's true physical
    range is known.

    The header is written once up front (the number of data records is known from the source
    duration), then each chunk is cleaned again — identically to pass 1, which is what makes
    `phys_range` exact for it — encoded to 16-bit digital values and interleaved into 1-second EDF
    data records, each ending with its annotation block. Nothing is buffered: every chunk goes
    straight to disk.

    The nan/extremes reports were already written by pass 1, so throwaway collectors are passed here
    rather than duplicating them.
    """
    phys_min_arr, phys_max_arr = phys_range
    gain_arr = (phys_max_arr - phys_min_arr) / (DIG_MAX - DIG_MIN)
    sfreq, sfreq_out = source['sfreq'], source['sfreq_out']
    annot_blocks, annot_samples = tal_records(annotations, source['duration_sec'])

    t_write = time.time()
    with open(edf_path, 'wb') as f_out:
        write_edf_header(f_out, source['ch_names_out'], sfreq_out, phys_min_arr, phys_max_arr,
                         source['meas_date'], source['duration_sec'],
                         source['units_out'], annot_samples_per_record=annot_samples)

        for chunk_i, core_start, core_stop, pad_start, pad_stop in _iter_chunk_bounds(source):
            core_data_uV = _read_and_interpolate_chunk(
                source, path_nans, path_extremes, pad_start, pad_stop,
                (core_start - pad_start, core_stop - pad_start), [], [])

            # rec0 stays in source samples: it is a second index, not a sample count
            _write_records(f_out, core_data_uV, phys_min_arr, gain_arr, sfreq_out, annot_blocks,
                           core_start // sfreq)
            del core_data_uV
            gc.collect()
            log_chunk_progress(logger, 'Write', chunk_i, source['n_chunks'], t_write)

    logger.info(f'EDF file {edf_path} created successfully (write pass {time.time() - t_write:.1f}s).', extra={'to_console': False})


def _write_records(f_out, data, phys_min_arr, gain_arr, sfreq, annot_blocks, rec0):
    """Encode one chunk (n_channels x whole seconds, in the unit declared in the header) to 16-bit
    digital values and write it as 1-second EDF data records, starting at record `rec0`. Each record
    ends with its annotation block (the TAL channel is the last signal)."""
    n_channels = data.shape[0]
    n_records = data.shape[1] // sfreq
    data = data[:, :n_records * sfreq]
    digital = np.round((data - phys_min_arr[:, None]) / gain_arr[:, None]) + DIG_MIN
    digital = np.clip(digital, DIG_MIN, DIG_MAX).astype('<i2')
    # interleave into EDF data records: one record is one SECOND, sfreq samples of each channel
    block = digital.reshape(n_channels, n_records, sfreq).transpose(1, 0, 2).reshape(n_records, -1)
    block = np.hstack([np.ascontiguousarray(block).view(np.uint8),
                       annot_blocks[rec0:rec0 + n_records]])
    f_out.write(block.tobytes())


# ======================================================================
# clean_and_export_edf
# ======================================================================

def clean_and_export_edf(source, path_nans, path_extremes, edf_path, thresh, down_freq=None,
                         chunk_duration_sec=None, overlap_sec=None, validate_reader=True):
    """Interpolate the invalid samples and write the EDF+ copy, one chunk at a time.

    Cleaning and writing are one call because they cannot be two: there is never a whole recording
    to hand from the first to the second, the interpolation runs TWICE over each chunk (pass 1
    measures each channel's true physical range, pass 2 writes), and each cleaned chunk goes straight
    to disk. The interpolation itself is seegma.preprocess.cleaning.interpolate_invalid_samples (see
    _read_and_interpolate_chunk).

    `source` comes from open_recording (in the pipeline, then crop.crop_manually and
    cleaning.remove_aux_channels). `thresh` (V): a sample beyond +/- thresh is aberrant and
    interpolated (the pipeline's cfg.thresh_extremes). `down_freq` (Hz): the rate the copy is written
    at, anti-aliased; None keeps the recording's (cfg.down_freq).
    chunk_duration_sec left to None - the normal case - means "as long as the available RAM allows,
    up to CHUNK_DURATION_SEC" (see seegma.chunking.chunk_bounds); passing a value imposes it.
    overlap_sec left to None means CHUNK_OVERLAP_SEC.

    The source annotations (the triggers) are carried over into an EDF+ 'EDF Annotations' channel.
    """
    overlap_sec = CHUNK_OVERLAP_SEC if overlap_sec is None else overlap_sec
    t_start = time.time()

    source = _finalise_source(source, chunk_duration_sec, overlap_sec, down_freq, thresh)
    _self_check_source(source, validate_reader)
    annotations = read_source_annotations(source['filepath'], source['header'])
    if source['crop_start']:
        # Annotation onsets are counted from the start of the SOURCE recording; the copy starts
        # later. Those falling outside the window are dropped by seegma.io.edf.tal_records.
        shift = source['crop_start'] / source['sfreq']
        annotations = (np.asarray(annotations[0]) - shift, annotations[1], annotations[2])
        logger.info(f'Annotation onsets shifted by -{shift:.2f}s to match the exported window')
    phys_range = _scan_physical_ranges(source, path_nans, path_extremes)
    _write_edf_chunks(source, phys_range, annotations, edf_path, path_nans, path_extremes)

    logger.info(f"{source['filepath']} cleaned and exported to {edf_path} chunk by chunk in "
                f'{time.time() - t_start:.1f}s')
