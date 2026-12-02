"""
THE one place where the source recording formats differ.

Everything a whole-recording pass (the pipeline's step01 export, its crop preview) needs to know
about a recording format is four operations. The registry maps each supported file extension to the
four functions implementing them, and the code that reads recordings only ever goes through the
dispatchers of this module - never through an `if ext ==` of its own.

    'header'      (filepath) -> the uniform description below, reading NO signal data
    'read_chunk'  (filepath, header, ch_indices, start_sample, stop_sample) -> ndarray
                  samples [start, stop) of those channels, in the file's own physical unit
    'annotations' (filepath, header) -> (onsets in seconds, durations, descriptions)
    'validate'    (filepath, header, ch_indices, ch_names, factor) -> None or raises
                  cross-check of 'read_chunk' against the format's reference reader

and, optionally, 'clock_drift' (filepath) -> drift in ppm of the recording's time base against the
PC clock, for a format that records the PC time; and 'hardware_filters' (filepath) -> the filters
of the amplifier, {'HighPass': 0.15, 'LowPass': None} in Hz (None: not engaged, a filter left out:
not stated) or None, for a format that records them (seegma.bids.hardware_filters writes them); and
'acquisition_system' (filepath) -> what the recording says of the system that made it,
{'Manufacturer': 'Micromed', 'ManufacturersModelName': 'ATLAS', 'SoftwareVersions': 'Pegasus 2.3.1'}
(a key left out: not stated) or None (seegma.bids.acquisition_system writes them).

A recording is usually a FILE, its format its extension. A format that records a FOLDER (Neuralynx:
one .ncs file per channel) adds two operations: 'recording_of' (path) -> whether the path is such a
folder, or one of the runs it holds; and 'runs' (folder) -> the names of those runs, each then
read as a recording of its own (the path <session folder>/<run name>). A folder holds several
runs when its acquisition was stopped and started again: see seegma.io.neuralynx. A FILE may hold
several runs too, for the same reason (a discontinuous EDF+D: seegma.io.edf): its format adds
'recording_of', true of the file and of its runs, and 'file_runs' (path) -> the names of the runs it
holds, the file's own name when it holds one.

ADDING A FORMAT is therefore one entry in the registry (:func:`register_format`), and nothing else
mentions a file extension. Where those four functions come from depends on the format:
  - a format mne reads LAZILY (preload=False honoured) needs no parser at all: one line, binding the
    mne reader through :func:`mne_lazy_entry` - that is how .vhdr and .fif are supported;
  - a format that needs its own reader gets a module (:mod:`seegma.io.edf` = .edf,
    :mod:`seegma.io.micromed` = .trc, :mod:`seegma.io.neuralynx` = .ncs), each written because mne
    could not do the job: a whole-recording allocation on any annotated EDF, micromed_io for
    Micromed, and neo read directly for Neuralynx (mne opens the folder again at every window);
  - the BCI2000 .dat reader stays in the preprocessing pipeline (preprocessing/functions/
    bci2000.py), because it rests on BCPy2000's GPL-licensed parsers: the pipeline registers it here.

The uniform header 'header' must return, whatever the format:
    'format'           : the file extension, a key of the registry
    'ch_names'         : the DATA channel names, in file order (EDF annotation channels excluded)
    'sfreq_per_ch'     : sampling frequency of each of them
    'unit_per_ch'      : physical unit of each of them
    'n_samples_per_ch' : number of samples available for each of them
    'meas_date'        : start of the recording (tz-aware)
Format-specific keys may be added on top; only that format's own functions read them back - except
two, optional: 'n_channels_read', for a reader that decodes that many channels whatever is asked
(Micromed), which the chunks are then sized for; and 'meas_date_known', False when the file carries
no date and 'meas_date' is a stated placeholder (a format mne reads), so that the runs of a session
are not ordered by it.

The per-channel arrays are deliberately NOT collapsed to single values. Only the channels actually
KEPT need to share one sampling rate, and they may legitimately differ in UNIT: a UAB SpO2 sensor is
in '%' and its pulse rate in bpm, next to sEEG channels in µV. Each channel is converted and declared
with its own unit.

Provenance: preprocessing/functions/formats.py and mne_lazy.py (Flore Boscher), moved here: the
functions take no log_path (they log through ``seegma.io.formats``), the registry gained
register_format, and each format's dependencies are imported only when that format is read.
"""
import importlib
import logging
import os
from collections import Counter
from datetime import datetime, timezone

import numpy as np

__all__ = ["register_format", "supported_formats", "source_format", "source_recordings",
           "is_source_recording", "parse_source_header",
           "read_source_chunk", "read_source_annotations", "validate_source_reader",
           "measure_source_clock_drift", "read_source_hardware_filters", "read_source_acquisition_system",
           "filter_of_most_channels",
           "mne_lazy_entry", "OPERATIONS"]

logger = logging.getLogger(__name__)

OPERATIONS = ("header", "read_chunk", "annotations", "validate")
VALIDATE_SECONDS = 10  # window compared against an independent read, see _mne_lazy_validate


def _deferred(module, name):
    """`module.name`, imported on the first call: a format's dependency (micromed_io, mne) is needed
    only when a file of that format is read, not to import the registry."""
    def call(*args, **kwargs):
        return getattr(importlib.import_module(module), name)(*args, **kwargs)
    call.__name__ = name
    return call


def register_format(ext, header, read_chunk, annotations, validate, clock_drift=None,
                    hardware_filters=None, recording_of=None, runs=None, acquisition_system=None,
                    file_runs=None):
    """Declare (or replace) how files with extension `ext` ('.dat') are read: the four operations
    described in this module's docstring, plus an optional clock-drift measure, optional readers of
    the amplifier's filters and of the acquisition system, for a format recording a folder,
    `recording_of` and `runs`, and for a file that may hold several runs, `recording_of` and
    `file_runs`."""
    ext = ext.lower()
    if not ext.startswith('.'):
        raise ValueError(f'register_format: {ext!r} is not an extension (expected e.g. ".dat")')
    _REGISTRY[ext] = dict(header=header, read_chunk=read_chunk, annotations=annotations,
                          validate=validate, clock_drift=clock_drift, hardware_filters=hardware_filters,
                          recording_of=recording_of, runs=runs, acquisition_system=acquisition_system,
                          file_runs=file_runs)


def supported_formats():
    """The extensions a reader is registered for, e.g. ('.trc', '.edf', '.vhdr', '.fif')."""
    return tuple(_REGISTRY)


def source_format(filepath):
    """The registry key of `filepath`: the format recording a folder it is, or one of the runs of
    (Neuralynx: '.ncs'), else its lowercased extension. Its own function so that the one rule
    turning a recording into a format lives here too.

    >>> from seegma.io.formats import source_format
    >>> source_format('/data/sub-01/night_01.TRC')
    '.trc'
    """
    for ext, entry in _REGISTRY.items():
        if entry['recording_of'] is not None and entry['recording_of'](filepath):
            return ext
    return os.path.splitext(filepath)[1].lower()


def is_source_recording(path):
    """Whether `path` is a recording the registry reads: a file of a supported extension, or a
    folder (or a run of one) of a format recording folders."""
    ext = source_format(path)
    if ext not in _REGISTRY:
        return False
    entry = _REGISTRY[ext]
    return entry['recording_of'](path) if entry['recording_of'] is not None else os.path.isfile(path)


def source_recordings(folder):
    """The recordings of `folder`, in the order of os.listdir: its files of a supported extension
    (the runs of a file holding several, an EDF+D: <file stem>_seg-01.edf...), and the runs of each
    sub-folder a format recording folders reads (a Neuralynx folder: its runs <folder>_seg-01...).
    Names relative to `folder`."""
    found = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isdir(path):
            for entry in _REGISTRY.values():
                if entry['runs'] is not None and entry['recording_of'](path):
                    found += entry['runs'](path)
                    break
            continue
        entry = _REGISTRY.get(os.path.splitext(name)[1].lower())
        if entry is None or entry['runs'] is not None:  # a .ncs alone: no recording
            continue
        found += entry['file_runs'](path) if entry['file_runs'] is not None else [name]
    return found


def _functions_for(filepath):
    """The functions registered for `filepath`, or a loud failure listing what is supported."""
    ext = source_format(filepath)
    if ext not in _REGISTRY:
        logger.error(f'Unsupported data format {ext} (expected one of {supported_formats()})')
        raise ValueError(f'Unsupported data format {ext} (expected one of {supported_formats()})')
    return _REGISTRY[ext]


def parse_source_header(filepath):
    """Read the header of `filepath` (no signal data) and return the uniform description documented
    in this module's docstring.
    """
    header = _functions_for(filepath)['header'](filepath)
    logger.info(f"{filepath}: {len(header['ch_names'])} data channels, recorded {header['meas_date']}", extra={'to_console': False})
    return header


def read_source_chunk(filepath, header, ch_indices, start_sample, stop_sample):
    """Read samples [start_sample, stop_sample) of the channels `ch_indices` (indices into
    header['ch_names']), in the file's own physical unit (not yet converted to Volts).

    Never reads bytes outside the requested sample range, so the memory used is bounded by the
    requested window — which is what makes a chunked pass possible.
    """
    return _REGISTRY[header['format']]['read_chunk'](filepath, header, ch_indices,
                                                     start_sample, stop_sample)


def read_source_annotations(filepath, header):
    """The source recording's annotations, as (onsets in seconds, durations, descriptions).

    Read once, before the chunked passes, so that the export can size the output's TAL channel and
    write the annotations at the right records (see seegma.io.edf.tal_records).
    """
    annotations = _REGISTRY[header['format']]['annotations'](filepath, header)
    counts = Counter(annotations[2])
    shown = dict(counts.most_common(20))
    more = f' (+{len(counts) - 20} other descriptions)' if len(counts) > 20 else ''
    logger.info(f'{len(annotations[0])} annotations read from {filepath}, per name: {shown}{more}')
    return annotations


def validate_source_reader(filepath, header, ch_indices, ch_names, factor):
    """Cross-check the chunk reader against the format's reference reader (mne, micromed_io...), on
    a small sample. Runs once per file (not per chunk), as an automatic guardrail: if the chunked
    reader ever mis-parses a file it has not specifically been validated against, it fails loudly
    here instead of silently producing a wrong cleaned copy.
    """
    _REGISTRY[header['format']]['validate'](filepath, header, ch_indices, ch_names, factor)


def measure_source_clock_drift(filepath):
    """Drift (ppm) of the recording's time base against the PC clock, measured from the file itself;
    None when its format records no PC time (Micromed, EDF...) or the file does not exist."""
    entry = _REGISTRY.get(source_format(filepath))
    if entry is None or entry['clock_drift'] is None or not os.path.isfile(filepath):
        return None
    return entry['clock_drift'](filepath)


def read_source_hardware_filters(filepath):
    """The filters of the amplifier the recording states, {'HighPass': 0.15, 'LowPass': None} in Hz
    (None: not engaged; a filter left out: not stated); None when it states none, or its format has
    no reader for them (.fif: its filters may be software ones; BCI2000 .dat: no standard field,
    each acquisition module names its own - docs/preprocessing/upgrade.md). A file that cannot be
    read raises: the BIDS would otherwise be written without the filters it was recorded with."""
    entry = _REGISTRY.get(source_format(str(filepath or '')))
    if entry is None or entry['hardware_filters'] is None:
        return None
    return entry['hardware_filters'](filepath)


def read_source_acquisition_system(filepath):
    """What the recording says of the system that made it: {'Manufacturer': ..., 'ManufacturersModelName':
    ..., 'SoftwareVersions': ...}, a key left out when not stated; None when its format has no reader
    for it (.trc: the format is Micromed's, but the header names the amplifier by a code only, and a
    file may be converted from another system; .edf, .vhdr, .fif, BCI2000 .dat: no field that says it
    reliably). Reads the header only."""
    entry = _REGISTRY.get(source_format(str(filepath or '')))
    if entry is None or entry['acquisition_system'] is None:
        return None
    return entry['acquisition_system'](filepath)


def filter_of_most_channels(filters, name, settings):
    """Set filters[name] to the setting most data channels share, from one setting per channel: a
    cutoff in Hz, 0 for a filter not engaged (written None), None for a channel that states nothing.
    Left unset when no setting is shared by most channels, or most state nothing: the few marker or
    polygraphy channels of a montage carry their own settings, which say nothing about the sEEG.

    >>> from seegma.io.formats import filter_of_most_channels
    >>> filters = {}
    >>> filter_of_most_channels(filters, 'HighPass', [0.15, 0.15, 0.15, 0])
    >>> filter_of_most_channels(filters, 'LowPass', [0, 0, 0, 300])
    >>> filters
    {'HighPass': 0.15, 'LowPass': None}
    """
    counts = Counter(settings)
    if not counts:
        return
    setting, count = counts.most_common(1)[0]
    if setting is None and count == len(settings):
        logger.info(f'{name}: not stated by the recording')
        return
    if setting is None or count <= len(settings) / 2:
        logger.info(f'{name}: no setting stated by most channels ({counts.most_common(3)}), not known')
        return
    filters[name] = None if setting == 0 else float(setting)
    logger.info(f'{name}: {"not engaged" if setting == 0 else f"{setting:g} Hz"} on {count} of the '
                f'{len(settings)} channels', extra={'to_console': False})


# ======================================================================
# Formats mne reads LAZILY: one adapter instead of one module per format
# ======================================================================
#
# For a format mne can read without preloading - BrainVision, FIF, and any other whose reader
# honours preload=False - all four operations follow mechanically from that reader, because mne
# itself provides the bounded window read a chunked pass needs:
#
#     raw = reader(path, preload=False)
#     raw.get_data(picks=..., start=..., stop=...)   # reads only that window from disk
#
# This is NOT how .edf, .dat and .trc are handled, and deliberately so:
#     .edf : mne allocates a whole-recording scratch array as soon as the file has an annotation
#            channel, whatever preload says (see seegma.io.edf.parse_edf_header);
#     .dat : mne has no BCI2000 reader at all;
#     .trc : micromed_io is the reader, not mne.

def mne_lazy_entry(reader, name):
    """The four operations of the registry, bound to one mne reader (an mne.io.read_raw_* function,
    or its name in mne.io); `name` is what appears in the logs."""
    if isinstance(reader, str):
        reader = _deferred('mne.io', reader)
    return dict(
        header=lambda path: _mne_lazy_header(path, reader, name),
        read_chunk=_mne_lazy_read_chunk,
        annotations=lambda path, header: _mne_lazy_annotations(path, header, name),
        validate=lambda path, header, ch_indices, ch_names, factor:
            _mne_lazy_validate(path, header, ch_indices, ch_names, name),
    )


def _mne_lazy_header(filepath, reader, name):
    """The uniform header description. Registry key 'header'.

    Opens the recording WITHOUT preloading and keeps it under the 'raw' key: reading a window later
    then costs one seek, instead of re-opening the file for every chunk.

    Units are declared 'V' because mne converts to Volts on read - that conversion is the reader's
    job here, not ours (the same choice seegma.io.micromed.parse_trc_header makes).
    """
    raw = reader(filepath, preload=False, verbose='ERROR')
    n_channels = len(raw.ch_names)
    meas_date = raw.info['meas_date']
    meas_date_known = meas_date is not None
    if meas_date is None:
        # The EDF copy must carry a start date; a format that stores none gets a stated placeholder
        # rather than a silent one.
        meas_date = datetime(2000, 1, 1, tzinfo=timezone.utc)
        logger.warning(f'{filepath} carries no measurement date: using {meas_date} in the EDF copy')
    logger.info(f'{filepath} ({name}): {n_channels} channels, {raw.n_times} samples at '
                f"{raw.info['sfreq']} Hz, recorded {meas_date}")
    return dict(
        format=source_format(filepath),
        ch_names=list(raw.ch_names),
        sfreq_per_ch=np.full(n_channels, float(raw.info['sfreq'])),
        unit_per_ch=['V'] * n_channels,
        n_samples_per_ch=np.full(n_channels, int(raw.n_times), dtype=np.int64),
        meas_date=meas_date,
        meas_date_known=meas_date_known,   # False: meas_date is the placeholder above
        raw=raw,          # kept open, not preloaded: this is what makes the window reads bounded
        reader_name=name,
    )


def _mne_lazy_read_chunk(filepath, header, ch_indices, start_sample, stop_sample):
    """Samples [start_sample, stop_sample) of those channels, in Volts. Registry key 'read_chunk'.

    mne reads only the requested window from disk, so the memory used is bounded by the chunk - the
    property the whole chunked export rests on.
    """
    return header['raw'].get_data(picks=np.asarray(ch_indices), start=int(start_sample),
                                  stop=int(stop_sample))


def _mne_lazy_annotations(filepath, header, name):
    """The recording's annotations, as (onsets in seconds, durations, descriptions).

    Onsets are re-based on the start of the file: mne counts an annotation from the recording's
    first_time, which is not 0 for a format that stores a non-zero first sample.
    """
    annot = header['raw'].annotations
    onsets = np.asarray(annot.onset, dtype=float) - float(header['raw'].first_time)
    logger.info(f'{len(onsets)} annotations read from {filepath} ({name})')
    return onsets, np.asarray(annot.duration, dtype=float), list(annot.description)


def _mne_lazy_validate(filepath, header, ch_indices, ch_names, name):
    """Cross-check the lazy window read against an independent one. Registry key 'validate'.

    The reader is mne either way, so what is checked here is the SEEK: that asking for samples
    [start, stop) of a lazily-opened file returns the same signal as loading that stretch on its own.
    That is exactly the class of bug the EDF path was written to avoid, and it is silent when it
    happens - the copy simply holds the wrong samples.
    """
    raw = header['raw']
    sfreq = float(raw.info['sfreq'])
    n_check = int(min(VALIDATE_SECONDS * sfreq, raw.n_times))
    idx = np.asarray(ch_indices[:2])
    checked = [header['ch_names'][i] for i in idx]
    logger.info(f'Reader self-check: comparing {checked} against an independent read of the first '
                f'{VALIDATE_SECONDS}s ({name})')

    lazy = _mne_lazy_read_chunk(filepath, header, idx, 0, n_check)
    ref = raw.copy().crop(tmax=(n_check - 1) / sfreq).load_data(verbose='ERROR').get_data(picks=idx)
    max_diff_uV = float(np.max(np.abs(lazy - ref[:, :n_check]))) * 1e6
    if max_diff_uV > 1.0:  # 1 uV: far above float noise, far below any real physiological signal
        logger.error(f'Lazy and direct reads of {filepath} disagree on {checked} (max diff '
                     f'{max_diff_uV:.3g} uV) - refusing to proceed')
        raise ValueError(f'Lazy / direct read mismatch on {filepath} (max diff {max_diff_uV:.3g} uV) '
                         f'- aborting rather than risk producing a silently wrong cleaned copy')
    logger.info(f'Reader self-check OK: {checked} match within {max_diff_uV:.3g} uV', extra={'to_console': False})


# ======================================================================
# The registry
# ======================================================================

_REGISTRY = {}
register_format('.trc', header=_deferred('seegma.io.micromed', 'parse_trc_header'),  # Micromed
                read_chunk=_deferred('seegma.io.micromed', 'read_trc_signals_chunk'),
                annotations=_deferred('seegma.io.micromed', 'read_trc_annotations'),
                validate=_deferred('seegma.io.micromed', 'validate_trc_reader'),
                hardware_filters=_deferred('seegma.io.micromed', 'read_trc_hardware_filters'))
register_format('.edf', header=_deferred('seegma.io.edf', 'parse_edf_header'),  # already EDF
                read_chunk=_deferred('seegma.io.edf', 'read_edf_chunk'),
                annotations=_deferred('seegma.io.edf', 'read_edf_annotations'),
                validate=_deferred('seegma.io.edf', 'validate_edf_reader'),
                hardware_filters=_deferred('seegma.io.edf', 'read_edf_hardware_filters'),
                # an EDF+D: each stretch between two gaps a run, <file stem>_seg-01.edf... The
                # extension is tested first: source_format asks every path, and seegma.io.edf imports mne
                recording_of=lambda path: (os.path.splitext(str(path))[1].lower() == '.edf'
                                           and _deferred('seegma.io.edf', 'is_edf_recording')(path)),
                file_runs=_deferred('seegma.io.edf', 'list_edf_runs'))
register_format('.vhdr', **mne_lazy_entry('read_raw_brainvision', 'BrainVision'),
                hardware_filters=_deferred('seegma.io.brainvision', 'read_vhdr_hardware_filters'))
# .fif states no hardware filter apart: its info['highpass'] / ['lowpass'] may be software ones
register_format('.fif', **mne_lazy_entry('read_raw_fif', 'FIF'))
# Neuralynx: a folder of .ncs files, each stretch of signal a run (neo imported when one is read).
# Registered without settings here; the pipeline registers it again with those of its cfg
from .neuralynx import neuralynx_entry  # noqa: E402
register_format('.ncs', **neuralynx_entry())
