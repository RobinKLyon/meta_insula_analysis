"""A sleep scoring made elsewhere - an expert's hypnogram - brought onto the epochs of the pipeline.

    read_expert         the table of a scoring file (tsv, csv, or one stage per line): run, onset,
                        duration and the stage as a code of seegma.sleep.STAGES (-1: unscored)
    expert_codes        the stage of each epoch of a run of the pipeline, matched on its onset

The file is the expert's own export, not a format of ours. It holds one row per epoch (of 30 s, to
be compared with the pipeline's; of any length when the expert's scoring is the only one), with

    stage       required: wake / W, N1 / S1, N2 / S2, N3 / S3 / N4 / S4, REM / R - or the codes of the
                pipeline, 0 wake, 1 N1, 2 N2, 3 N3, 4 REM. The labels of the epochs the expert did
                not score (n/a, unscored, MT, movement, art, ?, -1 or empty) are unscored
    onset       s from the first sample of the run, as in the stage table of step05_A. Without it the
                epochs follow one another from the start of the run: the first one at 0
    duration    s; 30 when absent. Only 30 when the epochs are matched with the pipeline's
                (expert_codes); any length otherwise (read_expert(any_duration=True))
    run         the BIDS run ('01', 1); without it the file is that of the one run of the night

A file of a single column, with or without the header, is one stage per line. Columns are separated by
tabs, commas or semicolons, and named whatever their case.

An epoch of the pipeline takes the stage of the epoch of the file that starts at the same time
(to 10 ms): the grids must be the same, which is what cfg.sleep_epoch_start is for (a scoring made on
the recording, whose first epoch starts with it, is 0). An epoch the file has no row for is unscored.

Two epochs of a run that overlap are refused: an instant would have two stages - most often epochs of
another length than 30 s, in a file without a duration column.

Numbers read as the pipeline's codes, 0 to 4 - not as the 0 to 5 of a scoring that counts REM as 5
(or stage 4 as 4): give those their meaning with `labels`.
"""
import csv
import io
import os
import re

import numpy as np
import pandas as pd

from .sleepseeg import EPOCH_SEC, STAGES

__all__ = ["EXPERT_LABELS", "read_expert", "expert_codes"]

_NAMES = {name.lower(): code for code, name in STAGES.items()}
# What a label of the file means, written without spaces, dashes, underscores nor dots, in lower case
EXPERT_LABELS = {
    **{k: 0 for k in ("w", "wake", "awake", "wk", "s0", "stage0", "0")},
    **{k: 1 for k in ("n1", "nrem1", "s1", "stage1", "1")},
    **{k: 2 for k in ("n2", "nrem2", "s2", "stage2", "2")},
    **{k: 3 for k in ("n3", "nrem3", "s3", "stage3", "n4", "nrem4", "s4", "stage4", "sws", "3")},
    **{k: 4 for k in ("r", "rem", "remsleep", "stager", "4")},
    **{k: -1 for k in ("", "na", "nan", "none", "unscored", "unknown", "u", "?", "-1", "mt", "movement",
                       "art", "artefact", "artifact")},
}
_STAGE_COLUMNS = ("stage", "sleep_stage", "sleepstage", "label")


def _key(label):
    """A label as EXPERT_LABELS spells it: lower case, without spaces, dashes, underscores nor dots; a
    number as an integer ('2.0' is '2', '-1' stays)."""
    text = str(label).strip().lower()
    if re.fullmatch(r"-?\d+(\.0*)?", text):
        return str(int(float(text)))
    return re.sub(r"[\s_\-.]", "", text)


def _code(meaning):
    """What a `labels` value means: a stage name ('N2'), a code 0-4, or unscored (None, -1, 'unscored')."""
    if meaning is None or str(meaning).strip().lower() in ("unscored", "-1", "na", "n/a", ""):
        return -1
    text = str(meaning).strip().lower()
    if text in _NAMES:
        return _NAMES[text]
    if text.lstrip("-").isdigit() and int(text) in STAGES:
        return int(text)
    raise ValueError(f"expert label meaning {meaning!r}: expected one of {list(STAGES.values())}, a code "
                     f"{sorted(STAGES)}, or 'unscored'")


def _rows(source):
    """The rows of a scoring file as lists of text, split on its delimiter; a DataFrame is its own rows."""
    if isinstance(source, pd.DataFrame):
        return [list(map(str, source.columns))] + source.astype(str).values.tolist()
    if not os.path.isfile(source):
        raise FileNotFoundError(f"no scoring file {source}")
    with open(source, encoding="utf-8-sig") as f:
        lines = [line.rstrip("\r\n") for line in f if line.strip()]
    if not lines:
        raise ValueError(f"{source} is empty")
    delimiter = next((d for d in ("\t", ";", ",") if d in lines[0]), None)
    if delimiter is None:
        return [[line.strip()] for line in lines]
    return [[cell.strip() for cell in row] for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)]


def read_expert(source, labels=None, any_duration=False):
    """The scoring of `source` (path, or a DataFrame) as a table: run ('01', or None when the file has
    none), onset and duration (s), stage (code of seegma.sleep.STAGES, -1 unscored). `labels`: what
    the labels of this file mean when EXPERT_LABELS does not say, {'SWS': 'N3', '5': 'REM', 'X': None}.
    `any_duration`: epochs of any length are read (the expert's scoring the only one); otherwise of
    EPOCH_SEC only, those of the pipeline. Epochs of one run that overlap are refused.

    >>> import pandas as pd
    >>> from seegma.sleep import read_expert
    >>> read_expert(pd.DataFrame({'stage': ['W', 'S1', 'N2', 'REM', 'MT']}))['stage'].tolist()
    [0, 1, 2, 4, -1]
    >>> read_expert(pd.DataFrame({'onset': [1.25, 31.25], 'stage': ['5', 'N3']}), {'5': 'REM'})[['onset', 'stage']].values.tolist()
    [[1.25, 4.0], [31.25, 3.0]]
    """
    rows = _rows(source)
    header = [cell.strip().lower() for cell in rows[0]]
    column = next((c for c in _STAGE_COLUMNS if c in header), None)
    if column is None:
        if len(header) != 1:
            raise ValueError(f"{source if isinstance(source, str) else 'the scoring'} has no stage column "
                             f"(its columns: {rows[0]}): name it one of {list(_STAGE_COLUMNS)}")
        header, column = ["stage"], "stage"       # one stage per line, no header
    else:
        rows = rows[1:]
    if not rows:
        raise ValueError("the scoring holds no epoch")
    table = pd.DataFrame([(r + [""] * len(header))[:len(header)] for r in rows], columns=header)
    meanings = {**EXPERT_LABELS, **{_key(k): _code(v) for k, v in (labels or {}).items()}}
    raw = table[column]
    unknown = sorted({str(x) for x, k in zip(raw, map(_key, raw)) if k not in meanings})
    if unknown:
        raise ValueError(f"the scoring has stages the pipeline cannot read: {unknown[:8]}. Say what they "
                         f"mean (labels={{'{unknown[0]}': 'N2'}}, or None for an epoch not scored); it "
                         f"reads W, N1-N3 (S1-S4), R / REM, 0-4")
    stage = np.array([meanings[_key(x)] for x in raw], dtype=int)

    duration = (pd.to_numeric(table["duration"], errors="raise").to_numpy(float) if "duration" in table
                else np.full(len(table), float(EPOCH_SEC)))
    if not (np.isfinite(duration).all() and (duration > 0).all()):
        raise ValueError("the scoring has epochs whose duration is not a number of seconds above 0")
    if not any_duration and not np.allclose(duration, EPOCH_SEC):
        raise ValueError(f"the scoring has epochs of {sorted({float(d) for d in np.round(duration, 3)})} s: the pipeline "
                         f"scores epochs of {EPOCH_SEC} s")
    if "run" in table and table["run"].str.strip().ne("").any():
        run = table["run"].map(lambda r: re.sub(r"\D", "", r).zfill(2) if re.search(r"\d", r) else r.strip())
    else:
        run = pd.Series([None] * len(table))
    if "onset" in table and table["onset"].str.strip().ne("").all():
        onset = pd.to_numeric(table["onset"], errors="raise").to_numpy(float)
    else:                                         # one epoch after the other from the start of each run
        onset = np.zeros(len(table))
        for key in run.unique():
            rows_of = (run == key).to_numpy() if key is not None else np.ones(len(table), bool)
            lengths = duration[rows_of]
            onset[rows_of] = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    out = pd.DataFrame({"run": run.to_numpy(object), "onset": onset, "duration": duration, "stage": stage})
    for key, rows_of in out.groupby(out["run"].fillna(""), sort=False):
        rows_of = rows_of.sort_values("onset")
        ends, starts = (rows_of["onset"] + rows_of["duration"]).to_numpy()[:-1], rows_of["onset"].to_numpy()[1:]
        overlap = np.flatnonzero(starts < ends - 0.01)
        if overlap.size:
            i = overlap[0]
            raise ValueError(f"the scoring has epochs that overlap{f' in run {key}' if key else ''}: one from "
                             f"{rows_of['onset'].iloc[i]:g} s lasting {rows_of['duration'].iloc[i]:g} s, the next "
                             f"from {starts[i]:g} s ({overlap.size} such). If the epochs are not {EPOCH_SEC} s "
                             f"long, give their length in a duration column.")
    return out


def expert_codes(expert, run, onsets, tolerance=0.01):
    """The stage of each epoch of `run` of the pipeline, from `expert` (read_expert): a float array,
    the code of the epoch of the file that starts at the same onset (to `tolerance` s), NaN for an
    epoch the file has none for - plus the number of epochs of the file left unmatched.

    >>> import pandas as pd
    >>> from seegma.sleep import expert_codes, read_expert
    >>> expert = read_expert(pd.DataFrame({'onset': [0, 30, 60], 'stage': ['W', 'N2', 'N3']}))
    >>> codes, left = expert_codes(expert, '01', [0.0, 30.0, 90.0])
    >>> codes.tolist(), left
    ([0.0, 2.0, nan], 1)
    """
    rows = expert[(expert["run"].isna()) | (expert["run"] == str(run).zfill(2))].sort_values("onset")
    onsets = np.asarray(onsets, float)
    out = np.full(onsets.shape, np.nan)
    if rows.empty:
        return out, 0
    starts, stages = rows["onset"].to_numpy(float), rows["stage"].to_numpy(float)
    i = np.clip(np.searchsorted(starts, onsets), 1, len(starts) - 1) if len(starts) > 1 else np.zeros(len(onsets), int)
    nearest = np.where(np.abs(starts[np.clip(i - 1, 0, None)] - onsets) <= np.abs(starts[i] - onsets), np.clip(i - 1, 0, None), i)
    ok = np.abs(starts[nearest] - onsets) <= tolerance
    out[ok] = stages[nearest[ok]]
    return out, int(len(starts) - len(np.unique(nearest[ok])))
