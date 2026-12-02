'''
What was done to each run of a study: the tracking table, on the console.

Run it like a step, from this folder or through `seegma-preproc status`. It reads the configuration
(the file --config or SEEGMA_CFG names, else cfg.py), finds the tracking table of the study
(<dest_dir>/<study>_bids/derivatives/<pipeline>/preproc_tracking.tsv) and prints one line per run:
the date each step last ran on it, `-` where a step has not run (or its results were invalidated
by a step before it run again, docstring of functions/tracking.py). It writes nothing.

    python status.py --config cfg_brno.py            one line per run, the date of each step
    python status.py --config cfg_brno.py --step 03  the columns of step03 for every run
    python status.py --config cfg_brno.py --all      every row of the table, every column

The table is bookkeeping (functions/tracking.py): a run absent from it was never processed with
this configuration's study and pipeline.
'''
import argparse
import os

import pandas as pd

import functions as func
from functions import tracking

# How wide a cell may be on the console before it is cut (the full text is in the table)
WIDTH = 40


def step_name(text):
    """'step03' for '03', '3' or 'step03'; 'step05_A' for '05_A', '5a' or '05a'; None otherwise.

    >>> step_name('3'), step_name('05a'), step_name('step05_B'), step_name('7')
    ('step03', 'step05_A', 'step05_B', None)
    """
    import re
    match = re.fullmatch(r'(?:step)?0?(\d)[_-]?([ab]?)', text.strip().lower())
    if not match:
        return None
    name = f'step0{match.group(1)}' + (f'_{match.group(2).upper()}' if match.group(2) else '')
    return name if name in tracking.STEPS else None


def last_rows(table):
    """The last row of each run (tracking.KEY): the version of its preprocessing that stands."""
    if table.empty:
        return table
    return table.groupby(tracking.KEY, sort=False, as_index=False).tail(1)


def dates_of_steps(table):
    """One row per run: its key, then the date of each step ('-' when the step has no date)."""
    rows = last_rows(table)
    out = rows[tracking.KEY].copy()
    for step in tracking.STEPS:
        column = tracking.prefix(step) + '_date'
        dates = rows[column] if column in rows else pd.Series('', index=rows.index)
        out[step] = dates.where(dates != '', '-').str.slice(0, 16)
    return out


def columns_of_step(table, step):
    """One row per run: its key, then every column of `step` ('step03'), cut to WIDTH characters."""
    rows = last_rows(table)
    prefix = tracking.prefix(step) + '_'
    columns = [c for c in rows.columns if c.startswith(prefix)]
    out = rows[tracking.KEY + columns].copy()
    for c in columns:
        out[c] = out[c].where(out[c].str.len() <= WIDTH, out[c].str.slice(0, WIDTH - 1) + '…')
    return out


def main():
    parser = argparse.ArgumentParser(description='The tracking table of a study, on the console.')
    parser.add_argument('--config', help='the configuration file (else SEEGMA_CFG, else cfg.py)')
    parser.add_argument('--step', help='the columns of one step (03, 05_A...) instead of the dates')
    parser.add_argument('--all', action='store_true', help='every row and every column, as written')
    args = parser.parse_args()
    cfg = func.load_config()                    # the file --config names (functions/config.py)
    layout = func.Layout.from_cfg(cfg)
    path = tracking.table_path(layout)
    print(f'configuration: {cfg.__file__}\ntracking table: {path}')
    if not os.path.isfile(path):
        print('No tracking table yet: no step has run on this study with this pipeline.')
        return
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    runs = table[tracking.KEY].drop_duplicates()
    print(f'{len(table)} row(s), {len(runs)} run(s)\n')
    with pd.option_context('display.max_columns', None, 'display.width', 250,
                           'display.max_colwidth', WIDTH):
        if args.all:
            print(table.to_string(index=False))
        elif args.step:
            step = step_name(args.step)
            if step is None:
                raise SystemExit(f'--step {args.step}: not a step ({", ".join(tracking.STEPS)})')
            print(columns_of_step(table, step).to_string(index=False))
        else:
            print(dates_of_steps(table).to_string(index=False))


if __name__ == '__main__':
    main()
