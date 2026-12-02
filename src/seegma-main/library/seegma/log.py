"""
Reports of what a preprocessing pass did, written next to its outputs.

The cleaning of samples (seegma.preprocess.cleaning) reports every stretch it corrected as a
table of contiguous segments, one file per kind of correction plus a per-channel summary.

A pass over a whole recording also logs its progress chunk by chunk (log_chunk_progress).

Provenance: preprocessing/functions/cleaning.py (segments_report, write_report,
write_collected_report) and chunked_export.py (_log_chunk_progress; Flore Boscher), moved here
without their log_path argument: they log through the ``seegma.log`` logger.
"""
import logging
import os
import time

import numpy as np
import pandas as pd

__all__ = ["segments_report", "write_report", "write_collected_report", "log_chunk_progress", "hhmm"]

logger = logging.getLogger(__name__)


def segments_report(ch_names, idx_per_channel, zeroed=()):
    """Turn per-channel sample indices into a table of CONTIGUOUS SEGMENTS.

    One row per run of consecutive corrected samples:

        Channel,start,stop,n_samples
        A1,0,4999,5000        <- a single 5000-sample dropout is ONE row
        B4,120,123,4
        B4,4501,4501,1        <- an isolated sample is a segment of length 1, not a special case
        B4,88010,88011,2

    Chosen over one row per sample (which would run to hundreds of thousands of rows on a noisy
    night) and over a list of indices packed into one cell (the previous format: a channel with a
    few thousand of them produced a 24 000-character cell, past the 32 767 an Excel cell holds, so
    the data was silently truncated - and it had to be parsed back out of a string to be reused).

    A channel with nothing to correct gets NO row: the file lists the problems, not the channels.
    `start` and `stop` are INCLUSIVE, in whole-recording sample coordinates.

    `zeroed`: the channels whose samples could not be repaired and were set to 0 instead (see
    seegma.preprocess.cleaning.replace_extremes). With any, the table gets a `zeroed` column (True on
    the rows of those channels), which write_report totals per channel as `n_zeroed`.

    >>> from seegma.log import segments_report
    >>> segments_report(["A1", "B4", "C1"], [range(0, 5000), [120, 121, 122, 123, 4501], []])
      Channel  start  stop  n_samples
    0      A1      0  4999       5000
    1      B4    120   123          4
    2      B4   4501  4501          1
    >>> segments_report(["A1", "B4"], [[7], [8, 9]], zeroed={"B4"})["zeroed"].tolist()
    [False, True]
    """
    rows = []
    for ch, idx in zip(ch_names, idx_per_channel):
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            continue
        idx.sort()
        cuts = np.where(np.diff(idx) > 1)[0]          # last index of each segment
        starts = np.concatenate([[idx[0]], idx[cuts + 1]])
        stops = np.concatenate([idx[cuts], [idx[-1]]])
        rows += [{'Channel': ch, 'start': int(s), 'stop': int(e), 'n_samples': int(e - s + 1),
                  'zeroed': ch in zeroed}
                 for s, e in zip(starts, stops)]
    columns = ['Channel', 'start', 'stop', 'n_samples']
    table = pd.DataFrame(rows, columns=columns + ['zeroed'])
    return table if len(zeroed) else table[columns]


def write_report(segments, savepath, n_zeroed=None):
    """Write a segment table (see segments_report) and, beside it, a per-channel summary.

    Two files, because they answer two different questions:
        <savepath>          : every segment - where exactly the signal was corrected
        <savepath>_summary  : one row per affected channel - how bad each one is, which is what one
                              looks at first (n_samples, n_segments, longest_segment)
    Neither lists the channels that needed no correction.

    `n_zeroed` ({channel: samples}): the samples of a channel that were set to 0 because they could
    not be repaired (segments_report, `zeroed`); the summary then has an `n_zeroed` column. Read from
    the `zeroed` column of `segments` when not given.

    NOTHING IS WRITTEN when there is nothing to report: an empty file says the same as no file, and
    only makes the derivatives folder harder to read. A report left over from an earlier run is
    deleted, since it would now be wrong.
    """
    summary_path = savepath.replace('.csv', '_summary.csv')
    if not len(segments):
        logger.info(f'Nothing to correct: no report written ({os.path.basename(savepath)})', extra={'to_console': False})
        for stale in (savepath, summary_path):
            if os.path.isfile(stale):
                os.remove(stale)
                logger.info(f'Removed {stale}, left over from an earlier run and now out of date')
        return

    segments = segments.sort_values(['Channel', 'start']).reset_index(drop=True)
    segments.to_csv(savepath, index=False)
    summary = (segments.groupby('Channel')['n_samples']
               .agg(n_samples='sum', n_segments='count', longest_segment='max')
               .reset_index())
    if n_zeroed is None and 'zeroed' in segments.columns:
        n_zeroed = segments[segments['zeroed']].groupby('Channel')['n_samples'].sum().to_dict()
    if n_zeroed:                       # only a recording with a channel set to 0 has the column
        summary['n_zeroed'] = summary['Channel'].map(n_zeroed).fillna(0).astype(int)
    summary = summary.sort_values('n_samples', ascending=False)
    summary.to_csv(summary_path, index=False)
    logger.info(f'{len(segments)} segments over {summary["Channel"].nunique()} channels '
                f'({int(summary["n_samples"].sum())} samples) -> {savepath} and {summary_path}', extra={'to_console': False})


def write_collected_report(collector, savepath):
    """Merge the per-chunk segment tables accumulated by interp_nans/replace_extremes into the single
    report of the whole recording (see write_report).

    Segments that touch across a chunk boundary are joined back into one: a dropout straddling two
    chunks is one episode of the recording, not two, and would otherwise be reported as two. Returns
    the merged table (None when there was nothing to report).

    >>> import os, tempfile, pandas as pd
    >>> from seegma.log import segments_report, write_collected_report
    >>> path = os.path.join(tempfile.mkdtemp(), "nans.csv")
    >>> chunks = [segments_report(["A1"], [range(90, 100)]), segments_report(["A1"], [range(100, 130)])]
    >>> merged = write_collected_report(chunks, path)
    >>> pd.read_csv(path).to_dict("records")
    [{'Channel': 'A1', 'start': 90, 'stop': 129, 'n_samples': 40}]
    """
    if not collector:
        write_report(segments_report([], []), savepath)
        return
    segments = pd.concat(collector, ignore_index=True)
    if len(segments) == 0:
        write_report(segments, savepath)
        return
    segments = segments.sort_values(['Channel', 'start']).reset_index(drop=True)
    if 'zeroed' not in segments.columns:
        segments['zeroed'] = False
    segments['zeroed'] = segments['zeroed'].fillna(False).astype(bool)
    n_zeroed = segments[segments['zeroed']].groupby('Channel')['n_samples'].sum().to_dict()
    merged = []
    for ch, grp in segments.groupby('Channel', sort=False):
        start, stop, zeroed = None, None, False
        for s, e, z in zip(grp['start'], grp['stop'], grp['zeroed']):
            if start is None:
                start, stop, zeroed = s, e, z
            elif s <= stop + 1:                    # contiguous with (or overlapping) the current one
                stop, zeroed = max(stop, e), zeroed or z
            else:
                merged.append({'Channel': ch, 'start': int(start), 'stop': int(stop),
                               'n_samples': int(stop - start + 1), 'zeroed': bool(zeroed)})
                start, stop, zeroed = s, e, z
        merged.append({'Channel': ch, 'start': int(start), 'stop': int(stop),
                       'n_samples': int(stop - start + 1), 'zeroed': bool(zeroed)})
    columns = ['Channel', 'start', 'stop', 'n_samples']
    merged = pd.DataFrame(merged, columns=columns + ['zeroed'])
    # the column exists only for a recording with a channel set to 0, as in segments_report
    write_report(merged if n_zeroed else merged[columns], savepath, n_zeroed=n_zeroed)
    return merged


def log_chunk_progress(logger, pass_name, chunk_i, n_chunks, t_start):
    """Progress of one pass, with a total-time estimate extrapolated from the first chunk (an export
    can run for hours, and the log is the only thing telling the user how long it will take).
    `logger` is the caller's, so that the message says which pass it is about.
    """
    if chunk_i == 0:
        elapsed = time.time() - t_start
        logger.info(f'{pass_name} pass, chunk 1/{n_chunks} in {elapsed:.1f}s -> estimated '
                    f'{pass_name.lower()} time ~{elapsed * n_chunks / 60:.1f} min '
                    f'({elapsed * n_chunks / 3600:.1f} h)')
    logger.info(f'{pass_name} pass: chunk {chunk_i + 1}/{n_chunks} done')


def hhmm(seconds):
    """A time in the recording as HH:MM, as the logs and tables of a long pass name their chunks.

    >>> from seegma.log import hhmm
    >>> hhmm(3725)
    '01:02'
    """
    return f'{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}'
