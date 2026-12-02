"""
How a recording is cut into chunks, so that it can be read whole without being held in memory.

ONE function cuts, for every pass that goes through a whole recording: :func:`chunk_bounds`. What
differs between passes is a choice of arguments, not another way of cutting. In the preprocessing
pipeline:

    step01  export of the EDF copy    chunk_sec=None: as long as the available RAM allows, up to
                                      CHUNK_DURATION_SEC; overlap_sec=5, read and thrown away on each
                                      side, so that the interpolation and the down-sampling filter
                                      have the real neighbours of every sample at a junction
    step03  automatic rejection       chunk_sec=cfg.bad_chunk_sec, the SAME on every machine: the chunk
                                      is the unit a channel is judged on, so its duration changes the
                                      verdict and must not follow the RAM; equal_sizes=True, so that
                                      no chunk is a short remainder judged on a few seconds
    step03  PSD figure                fed by the chunks of the rejection; for the channels it does not
                                      read, chunk_sec=None (the RAM decides)
    step03  IED detection             chunk_sec fixed (channel_quality.IED_CHUNK_SEC), the SAME on every
                                      machine, equal_sizes=True, overlap_sec the margin of Janca's
                                      detector: where the junctions fall can move a detection, so the
                                      chunks must not follow the RAM - check_chunk_fits stops the step
                                      instead when one does not fit

The sizing against the RAM (MEMORY_FRACTION, MEMORY_EXPANSION_FACTOR) was measured on the export of
step01, the heaviest of these passes; the others hold fewer copies of a chunk, so it is a safe bound
for them too. Sizing against the RAM needs psutil (``pip install seegma[pipeline]``); a fixed
`chunk_sec` does not.

Provenance: preprocessing/functions/chunking.py (Flore Boscher, 2026-10-05), moved here
unchanged but for the logging, which goes through the ``seegma.chunking`` logger.
"""
import logging
from collections import namedtuple

import numpy as np

__all__ = ["Chunk", "chunk_bounds", "check_chunk_fits", "channel_groups", "memory_budget_bytes",
           "MEMORY_FRACTION", "MEMORY_EXPANSION_FACTOR", "CHUNK_DURATION_SEC"]

logger = logging.getLogger(__name__)

# ======================================================================
# Sizing the chunks against the available RAM. Not user settings: properties of this code and of the
# machine.
# ======================================================================

MEMORY_FRACTION = 0.8          # share of the AVAILABLE RAM one chunk may occupy. Measured once, at the
                               # start of a file that then takes seconds to an hour: the rest is the
                               # margin for what other programs take meanwhile.
MEMORY_EXPANSION_FACTOR = 3.5  # copies of the signal held at once, as a multiple of the signal in
                               # float64 (n_channels x n_samples x 8 bytes). 3.5 is the MEASURED peak of
                               # an export holding the whole recording (psutil peak working set, real
                               # 256-channel TRC, 2026-09-16): a safe upper bound for one chunk.
CHUNK_DURATION_SEC = 300       # CEILING on the seconds of signal per chunk (before overlap padding).
                               # The duration used is the largest that fits the memory budget, capped
                               # by this, so a tight machine gets shorter chunks instead of a MemoryError.


def memory_budget_bytes():
    """How much RAM one chunk is allowed to occupy: MEMORY_FRACTION of what is AVAILABLE right now
    (not of the machine's total) - available memory is what actually decides a MemoryError.

    Sizes the chunks (:func:`chunk_bounds` with ``chunk_sec=None``); the pipeline's crop window also
    uses it for the resolution of its preview.

    >>> from seegma.chunking import MEMORY_FRACTION, memory_budget_bytes
    >>> budget = memory_budget_bytes()                          # MEMORY_FRACTION of the RAM free at this moment
    >>> budget > 0, 0 < MEMORY_FRACTION <= 1
    (True, True)
    """
    import psutil

    return MEMORY_FRACTION * psutil.virtual_memory().available


def check_chunk_fits(chunks, n_channels, sfreq):
    """Stop when the longest of `chunks` (chunk_bounds), its overlap included, does not fit
    memory_budget_bytes() for `n_channels` channels at `sfreq` - for a pass whose chunks are FIXED,
    because their duration changes the result, and so cannot shrink to fit the RAM as chunk_sec=None
    does. A chunk costs n_channels * its samples * 8 bytes * MEMORY_EXPANSION_FACTOR.

    >>> from seegma.chunking import check_chunk_fits, chunk_bounds
    >>> chunks = chunk_bounds(n_times=60 * 512, sfreq=512.0, chunk_sec=10)
    >>> check_chunk_fits(chunks, n_channels=100, sfreq=512.0)   # 10 s of 100 channels: fits, nothing is said
    >>> try:
    ...     check_chunk_fits(chunk_bounds(10 ** 12, 512.0, chunk_sec=10 ** 9), n_channels=10 ** 6, sfreq=512.0)
    ... except MemoryError as error:
    ...     print(type(error).__name__)
    MemoryError
    """
    longest = max((c.read_stop - c.read_start for c in chunks), default=0)
    need = n_channels * longest * 8 * MEMORY_EXPANSION_FACTOR
    budget = memory_budget_bytes()
    if need > budget:
        logger.error(f'A chunk of {longest / sfreq:.0f}s ({n_channels} channels at {sfreq} Hz) needs '
                     f'~{need / 1024 ** 3:.2f} GB, over the {budget / 1024 ** 3:.2f} GB memory budget')
        raise MemoryError(f'Not enough RAM: chunks of {longest / sfreq:.0f}s of {n_channels} channels '
                          f'at {sfreq} Hz need ~{need / 1024 ** 3:.2f} GB each, over the '
                          f'{budget / 1024 ** 3:.2f} GB budget ({MEMORY_FRACTION:.0%} of the available '
                          f'RAM). Their duration is fixed: close other programs or use a machine with '
                          f'more memory.')


def _resolve_chunk_duration(n_channels, sfreq, overlap_sec):
    """How many seconds of signal one chunk may hold, for `n_channels` channels at `sfreq`: the largest
    WHOLE number of seconds whose padded chunk still fits in memory_budget_bytes(), capped by
    CHUNK_DURATION_SEC.

    A chunk costs n_channels * (chunk + 2*overlap) * sfreq * 8 bytes * MEMORY_EXPANSION_FACTOR.

    CHUNK_DURATION_SEC is therefore a CEILING, not the value used: on a machine with room to spare it
    is what comes out, but on a tight one the chunk shrinks instead of exhausting the RAM. Whole
    seconds, because the EDF copy of step01 is written in records of one second.
    """
    budget_bytes = memory_budget_bytes()
    bytes_per_second = n_channels * sfreq * 8 * MEMORY_EXPANSION_FACTOR
    max_sec = budget_bytes / bytes_per_second - 2 * overlap_sec
    chunk_duration_sec = int(min(CHUNK_DURATION_SEC, max_sec))

    # A chunk shorter than its own overlap padding: overlap-save no longer makes sense, and the
    # machine is out of RAM for this recording whatever we do. Without overlap, under one second.
    shortest = max(1, 2 * overlap_sec)
    if chunk_duration_sec < shortest:
        min_gb = (shortest + 2 * overlap_sec) * bytes_per_second / 1024 ** 3
        logger.error(f'Only {budget_bytes / 1024 ** 3:.2f} GB of memory budget for {n_channels} '
                     f'channels at {sfreq} Hz: not even a {shortest}s chunk fits (it needs '
                     f'~{min_gb:.2f} GB with its {overlap_sec}s overlap on each side)')
        raise ValueError(f'Not enough RAM to read this recording in chunks: the shortest usable chunk '
                         f'({shortest}s) needs ~{min_gb:.2f} GB, over the {budget_bytes / 1024 ** 3:.2f} GB '
                         f'budget ({MEMORY_FRACTION:.0%} of the available RAM). Close other programs and '
                         f'run again.')

    if chunk_duration_sec < CHUNK_DURATION_SEC:
        logger.warning(f'Chunk duration reduced to {chunk_duration_sec}s (from {CHUNK_DURATION_SEC}s) '
                       f'to fit the {budget_bytes / 1024 ** 3:.2f} GB memory budget for {n_channels} '
                       f'channels at {sfreq} Hz')
    else:
        logger.info(f'Chunk duration {chunk_duration_sec}s, well within the '
                    f'{budget_bytes / 1024 ** 3:.2f} GB memory budget (up to {int(max_sec)}s would fit)', extra={'to_console': False})
    return chunk_duration_sec


# One chunk: [start, stop) is the part it is responsible for, [read_start, read_stop) what is read to
# process it - the same, widened by the overlap on each side (never past the recording).
Chunk = namedtuple('Chunk', ['start', 'stop', 'read_start', 'read_stop'])


def chunk_bounds(n_times, sfreq, chunk_sec=None, overlap_sec=0, equal_sizes=False, n_channels=None):
    """The chunks covering samples [0, n_times), as a list of Chunk(start, stop, read_start, read_stop).

    chunk_sec    seconds per chunk. None lets the available RAM decide (_resolve_chunk_duration,
                 for `n_channels` channels, up to CHUNK_DURATION_SEC) - only where the chunk changes
                 nothing but the memory used: never where it is the unit of a verdict.
    overlap_sec  read on each side of every chunk, to be thrown away once processed (read_start,
                 read_stop): what a filter or an interpolation needs at a junction. 0 by default.
    equal_sizes  False: chunks of exactly chunk_sec, the last one holding what is left - whole seconds
                 stay whole seconds. True: the number of chunks closest to n_times / chunk_sec, all of
                 the same size (to a sample), so that none is a short remainder; at least one.

    The chunks are contiguous and cover every sample once: chunk k stops where chunk k+1 starts.

    >>> from seegma.chunking import chunk_bounds
    >>> chunk_bounds(1000, 100, chunk_sec=4, overlap_sec=1)
    [Chunk(start=0, stop=400, read_start=0, read_stop=500), Chunk(start=400, stop=800, read_start=300, read_stop=900), Chunk(start=800, stop=1000, read_start=700, read_stop=1000)]
    >>> [(c.start, c.stop) for c in chunk_bounds(1000, 100, chunk_sec=3, equal_sizes=True)]
    [(0, 333), (333, 666), (666, 1000)]
    """
    if chunk_sec is None:
        if n_channels is None:
            raise ValueError('chunk_bounds: chunk_sec=None sizes the chunks against the RAM, which '
                             'needs the number of channels read at once (n_channels)')
        chunk_sec = _resolve_chunk_duration(n_channels, sfreq, overlap_sec)
    if equal_sizes:
        n_chunks = max(1, int(round(n_times / (chunk_sec * sfreq))))
        edges = np.linspace(0, n_times, n_chunks + 1).astype(int)
    else:
        chunk = int(round(chunk_sec * sfreq))
        n_chunks = int(np.ceil(n_times / chunk))
        edges = [min(k * chunk, n_times) for k in range(n_chunks + 1)]
    overlap = int(round(overlap_sec * sfreq))
    return [Chunk(int(start), int(stop), max(0, int(start) - overlap), min(n_times, int(stop) + overlap))
            for start, stop in zip(edges[:-1], edges[1:])]


def channel_groups(n_channels, n_samples, copies, memory_fraction=0.5):
    """The channels (indices) split into groups whose `n_samples` each, with `copies` working copies
    in float64, fit in `memory_fraction` of the available RAM. One group, all the channels, whenever
    it fits: the channels of a chunk are read group by group when a pass (the rejection of
    seegma.preprocess.data_quality) works on each channel alone.

    >>> from seegma.chunking import channel_groups
    >>> channel_groups(5, 1000, copies=6)
    [[0, 1, 2, 3, 4]]
    """
    import psutil

    per_channel = n_samples * 8 * copies
    size = max(1, min(n_channels, int(memory_fraction * psutil.virtual_memory().available
                                      // per_channel)))
    return [list(range(i, min(i + size, n_channels))) for i in range(0, n_channels, size)]
