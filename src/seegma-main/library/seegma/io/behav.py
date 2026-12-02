"""
One trial table per session from the behavioural logs of its blocks.

A paradigm usually writes one log per block, and every project then writes the loop that
concatenates them. The version written in a hurry tends to share one bug: a block that cannot be
read (its file missing, or restarted under the same run number) is skipped inside an
``if os.path.exists``, the table loses a block while the recording still holds its triggers, and
the session is misaligned without an error. Here nothing is skipped:

    load_session        the blocks of a session, concatenated in run order: raises when a block
                        cannot be read, when two files share a run number (a restarted block:
                        which one counts is not guessed), and when the onsets do not increase;
                        records the companion files (a .tsv) whose block file is missing
    load_mat_block      the reader for MATLAB logs holding one struct per trial (P.T(k).field)

The onsets must be on one clock across blocks (a Unix timestamp, for a MATLAB log): their order is
checked over the whole session. A wall clock can still jump under an NTP correction; the alignment
with the triggers (seegma.io.align) handles that.

Provenance: conscious_nap/alignment/behav_log.py (Nathan Faivre), whose field names and folder
layout became arguments: `fields`, the struct names, the glob pattern of the files.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

__all__ = ["load_mat_block", "load_session"]

_RUN = r"run-(\d+)"


def _scalar(value):
    value = np.atleast_1d(value)
    if value.size == 0:
        return np.nan
    value = value.item(0)
    return value.decode("latin-1") if isinstance(value, bytes) else value


def load_mat_block(path, fields=None, struct="P", trials="T"):
    """The trials of one MATLAB log as a DataFrame, one row per trial, ``k_in_block`` their order.

    The log holds a struct `struct` whose field `trials` is an array of structs, one per trial
    (``P.T(k).actual_start``). `fields` = {column: field of a trial}; None keeps every field under
    its own name. A field a trial lacks is NaN.

    >>> import os, tempfile
    >>> import numpy as np
    >>> from scipy.io import savemat
    >>> from seegma.io.behav import load_mat_block
    >>> path = os.path.join(tempfile.mkdtemp(), 'sub-01_ses-nap_run-01.mat')
    >>> T = np.array([(10.0, 1), (12.5, 0)], dtype=[('actual_start', 'f8'), ('resp', 'i4')])
    >>> savemat(path, {'P': {'T': T}})
    >>> load_mat_block(path, {'onset': 'actual_start', 'resp': 'resp'}).to_dict('list')
    {'k_in_block': [0, 1], 'onset': [10.0, 12.5], 'resp': [1, 0]}
    """
    from scipy.io import loadmat

    log = loadmat(path, struct_as_record=False, squeeze_me=True)[struct]
    rows = []
    for k, trial in enumerate(np.atleast_1d(getattr(log, trials))):
        names = fields or {name: name for name in trial._fieldnames}
        row = {"k_in_block": k}
        for column, field in names.items():
            row[column] = _scalar(getattr(trial, field)) if hasattr(trial, field) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def load_session(pattern, read_block=load_mat_block, run_regex=_RUN, onset="onset",
                 companions=(".tsv",), strict=True):
    """Every block of one session, concatenated in run order, as one table.

    `pattern` is a glob matching the block files of the session (``behav/*_ses-nap_run-*.mat``);
    `read_block(path)` reads one into a DataFrame (load_mat_block, or a partial of it with the
    fields); `run_regex` finds the run number in a file name (its first group). Columns added:
    ``run``, ``log_file``, and ``trial`` (0, 1, ... over the session). `onset`, when not None, is
    the column whose values must increase over the whole session.

    Raises when no file matches, when two files share a run number (with `strict`; otherwise both
    are kept, and listed), and when the onsets do not increase. A file with an extension of
    `companions` and no block file beside it (a .tsv log whose .mat is missing: a block whose
    timestamps are lost) does not stop it, but is listed. Both lists are in ``df.attrs``:
    ``duplicate_runs`` ({run: [files]}) and ``companions_without_block``.

    >>> import os, tempfile
    >>> import pandas as pd
    >>> from seegma.io.behav import load_session
    >>> folder = tempfile.mkdtemp()
    >>> for run, onsets in ((2, [30.0, 31.0]), (1, [10.0, 12.0])):
    ...     pd.DataFrame({'onset': onsets}).to_csv(os.path.join(folder, f'ses-nap_run-0{run}.csv'),
    ...                                            index=False)
    >>> _ = open(os.path.join(folder, 'ses-nap_run-03.tsv'), 'w').write('onset\\n')
    >>> df = load_session(os.path.join(folder, '*_run-*.csv'), read_block=pd.read_csv)
    >>> df[['run', 'trial', 'onset']].to_dict('list')
    {'run': [1, 1, 2, 2], 'trial': [0, 1, 2, 3], 'onset': [10.0, 12.0, 30.0, 31.0]}
    >>> df.attrs['companions_without_block']     # run 3: a .tsv whose block file is missing
    ['ses-nap_run-03.tsv']
    """
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no block file matches {pattern}")

    def run_of(path):
        found = re.search(run_regex, os.path.basename(path))
        if not found:
            raise ValueError(f"no run number in {os.path.basename(path)} ({run_regex!r})")
        return int(found.group(1))

    # A restarted block leaves two files with one run number: which one was kept is not guessed
    by_run = {}
    for path in paths:
        by_run.setdefault(run_of(path), []).append(os.path.basename(path))
    duplicates = {run: names for run, names in by_run.items() if len(names) > 1}
    if duplicates and strict:
        raise ValueError(f"several files for one run in {pattern}: {duplicates}. Keep the block "
                         f"that was run to the end, or pass strict=False to keep them all")

    # the companions of THIS session: the pattern with the companion's extension
    extension = os.path.splitext(paths[0])[1]
    lonely = []
    for companion in companions:
        for path in glob.glob(os.path.splitext(pattern)[0] + companion):
            sibling = os.path.splitext(path)[0] + extension
            if sibling not in paths and re.search(run_regex, os.path.basename(path)):
                lonely.append(os.path.basename(path))

    blocks = []
    for path in paths:
        block = read_block(path)
        if "k_in_block" not in block:
            block = block.assign(k_in_block=np.arange(len(block)))
        blocks.append(block.assign(run=run_of(path), log_file=os.path.basename(path)))
    df = pd.concat(blocks, ignore_index=True)
    df = df.sort_values(["run", "k_in_block"], kind="stable").reset_index(drop=True)
    df["trial"] = np.arange(len(df))

    if onset is not None:
        steps = np.diff(df[onset].to_numpy(float))
        if not np.all(steps > 0):
            rows = (np.flatnonzero(~(steps > 0)) + 1).tolist()
            raise ValueError(f"the onsets do not increase over the session at rows {rows} "
                             f"({df.loc[rows, 'log_file'].unique().tolist()}): blocks overlapping, "
                             f"a run number out of order, or onsets on several clocks")
    df.attrs["duplicate_runs"] = duplicates
    df.attrs["companions_without_block"] = sorted(lonely)
    return df
