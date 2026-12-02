"""Compare the sleep stages of a night scored by the MATLAB pipeline (step03 and step04 of
seeg_automaticsleepscoring) with those of step05_A. Not a pytest test: a script run by hand
(benchmarks/README.md).

    python benchmarks/compare_sleep_scoring_matlab.py [--config <cfg.py>] [--threshold 3]
    python benchmarks/compare_sleep_scoring_matlab.py --files <MATLAB .csv> <Python .tsv>

With cfg.py (preprocessing/cfg.py, or the file --config names): every subject and session that
cfg.include / cfg.exclude select, in the BIDS dataset <dest_dir>/<study>_bids/derivatives/:

    MATLAB  SASS/sub-XX/ses-XX/<session>_<datatype>_AutomaticSleepScoring_Rej_<n>SD.csv (step04)
    Python  sleep_scoring/sub-XX/ses-XX/<datatype>/<session>_sleepstages.tsv (step05_A)
    report  sleep_scoring/sub-XX/ses-XX/<session>_matlab_comparison.txt, also printed

A session without the two tables is skipped, saying so. With --files: those two tables, the report
printed only.

    1. the grid       per run, the first epoch of each pipeline and the offset between the two
    2. the columns    on the epochs of both: how many differ in stage_SEEG, stage_PSG and the stages
                      derived from them, the confusion of the two methods, how close the
                      probabilities and the artefact index are
    3. the rejection  the epochs one pipeline only takes as an artefact (index > threshold)
    4. the donuts     the epochs of each slice in both pipelines, and the epochs of stage_final and
                      stage_final_N2N3 that differ, each put down to its first cause: SleepSEEG,
                      YASA, or the artefact rejection alone

The two grids must be the same: step05_A run with cfg.sleep_epoch_start = 'sleepseeg' (SleepSEEG's
:29 / :59 s). With 'run' or 0 (the default), its epochs start with each run (or 1.25 s into it) and fall between
MATLAB's: the script says so, and compares nothing.

The epochs are matched on their run and first sample, not on their time: the datenum of MATLAB
carries a rounding error that the CSV keeps truncated (21:56:28.99999 written 21:56:28).

The threshold: --threshold, else the one in the name of the CSV (Rej_3SD: 3). With cfg.py, the CSV
of cfg.thresh_reject_eeg is taken when there are several.
"""
import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = {-1: 'No consensus', 0: 'wake', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM'}
STAGES_N2N3 = {**STAGES, 2: 'N2/N3'}
CODES = ['stage_SEEG', 'stage_PSG', 'stage_PSG_rej', 'stage_PSG_corrected', 'stage_final',
         'stage_final_N2N3']
FLOATS = ['probStage_SEEG', 'probStage_PSG', 'absMaxSTDval_PSG']


def read_matlab(path):
    """The table of step04, with the run, the first sample and the time of each epoch."""
    t = pd.read_csv(path)
    t['datetime'] = pd.to_datetime(t['startEpoch_SEEG'], format='%d-%b-%Y %H:%M:%S')
    # SleepSEEG's epochs start at :29 or :59; a truncated :28.99999 is put back on the second
    late = t['datetime'].dt.second % 30 == 28
    t.loc[late, 'datetime'] += pd.Timedelta(seconds=1)
    t['run'] = t['nameFile_SEEG'].str.extract(r'_run-(\d+)', expand=False).fillna('01')
    t['sample'] = t['sampleStart_SEEG']
    return t


def read_python(path):
    """The table of step05_A."""
    t = pd.read_csv(path, sep='\t', dtype={'run': str}, na_values=['n/a'])
    t['datetime'] = pd.to_datetime(t['datetime'])
    return t


def grid(m, p):
    rows = []
    for run in sorted(set(m['run']) | set(p['run'])):
        mm, pp = m[m['run'] == run], p[p['run'] == run]
        row = {'run': run, 'n MATLAB': len(mm), 'n Python': len(pp)}
        if len(mm) and len(pp):
            row.update({'MATLAB first': mm['datetime'].iloc[0], 'Python first': pp['datetime'].iloc[0],
                        'offset (s)': (pp['datetime'].iloc[0] - mm['datetime'].iloc[0]).total_seconds(),
                        'MATLAB sample': mm['sample'].iloc[0], 'Python sample': pp['sample'].iloc[0]})
        rows.append(row)
    rows = pd.DataFrame(rows)
    print('=== 1. The grid: first epoch of each run')
    print(rows.to_string(index=False))
    if (rows['offset (s)'].fillna(0) != 0).any():
        print('!! Runs whose grids differ: their epochs are not compared')
    print()


def confusion(a, b, labels=STAGES):
    a = a.astype('Int64').map(labels).rename('MATLAB')
    b = b.astype('Int64').map(labels).rename('Python')
    table = pd.crosstab(a, b)
    order = [name for name in dict.fromkeys(labels.values())]
    return table.reindex(index=[o for o in order if o in table.index],
                         columns=[o for o in order if o in table.columns], fill_value=0)


def columns(j):
    print(f'=== 2. Column by column ({len(j)} epochs in both tables)')
    for col in CODES:
        a, b = j[f'{col}_m'], j[f'{col}_p']
        both = a.notna() & b.notna()
        diff = both & (a != b)
        one = int((a.isna() != b.isna()).sum())
        print(f'{col:22s} {int(diff.sum()):4d} differ / {int(both.sum())} '
              f'({100 * diff.sum() / max(both.sum(), 1):.1f} %)'
              + (f'   [{one} scored by one pipeline only]' if one else ''))
    print()
    for col in FLOATS:
        a, b = j[f'{col}_m'], j[f'{col}_p']
        d = (b - a).abs()
        print(f'{col:22s} |difference|: median {d.median():.4f}, 95 % {d.quantile(.95):.4f}, '
              f'max {d.max():.4f}; r = {a.corr(b):.4f}')
    for col, method in (('SEEG', 'SleepSEEG'), ('PSG', 'YASA')):
        a, b = j[f'stage_{col}_m'], j[f'stage_{col}_p']
        diff = a != b
        if diff.any():
            prob = j.loc[diff, f'probStage_{col}_m']
            print(f'\n{method} (stage_{col}), rows MATLAB, columns Python. The {int(diff.sum())} epochs '
                  f'that differ had a probability of {prob.min():.2f} to {prob.max():.2f} in MATLAB '
                  f'(median of the night {j[f"probStage_{col}_m"].median():.2f})')
            print(confusion(a, b).to_string())
    print()


def rejection(j, threshold):
    a, b = j['absMaxSTDval_PSG_m'] > threshold, j['absMaxSTDval_PSG_p'] > threshold
    flip = a != b
    print(f'=== 3. Artefact rejection (index > {threshold:g}): {int(flip.sum())} epochs rejected by one '
          f'pipeline only ({int((a & ~b).sum())} MATLAB, {int((~a & b).sum())} Python)')
    if flip.any():
        print(j.loc[flip, ['run', 'datetime', 'absMaxSTDval_PSG_m', 'absMaxSTDval_PSG_p',
                           'stage_PSG_m', 'stage_PSG_p']].to_string(index=False))
    print()


def donuts(j, threshold):
    seeg = j['stage_SEEG_m'] != j['stage_SEEG_p']
    psg = j['stage_PSG_m'] != j['stage_PSG_p']
    rej = (j['absMaxSTDval_PSG_m'] > threshold) != (j['absMaxSTDval_PSG_p'] > threshold)
    cause = pd.Series(np.select([seeg & psg, seeg, psg, rej],
                                ['SleepSEEG and YASA', 'SleepSEEG', 'YASA', 'artefact rejection'],
                                'other'), index=j.index, name='cause')
    print('=== 4. The donuts')
    for col, labels, title in (('stage_final', STAGES, 'N2 and N3 apart'),
                               ('stage_final_N2N3', STAGES_N2N3, 'N2 and N3 together')):
        a, b = j[f'{col}_m'], j[f'{col}_p']
        counts = pd.DataFrame({'MATLAB': a.astype('Int64').map(labels).value_counts(),
                               'Python': b.astype('Int64').map(labels).value_counts()}).fillna(0).astype(int)
        counts = counts.reindex([s for s in dict.fromkeys(labels.values()) if s in counts.index])
        counts['difference'] = counts['Python'] - counts['MATLAB']
        diff = a != b
        print(f'\n{title} ({col}): {int(diff.sum())} epochs change slice. An epoch that changes leaves '
              f'one slice and enters another, so the differences of the slices add up to more')
        print(counts.to_string())
        if diff.any():
            print('\nThe epochs that change, rows MATLAB, columns Python')
            print(confusion(a, b, labels).to_string())
            print('\nWhat changed first, per run')
            print(pd.crosstab(j.loc[diff, 'run'], cause[diff]).to_string())
    print()


def compare(matlab_csv, python_tsv, threshold=None):
    """The report of the two tables, printed."""
    m, p = read_matlab(matlab_csv), read_python(python_tsv)
    print(f'MATLAB: {len(m)} epochs, {matlab_csv}\nPython: {len(p)} epochs, {python_tsv}\n')
    if threshold is None:
        found = re.search(r'Rej_(\d+(?:\.\d+)?)SD', str(matlab_csv))
        threshold = float(found.group(1)) if found else 3.0
    sidecar = Path(python_tsv).with_suffix('.json')
    sidecar = json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.is_file() else {}
    if sidecar.get('EpochStart', {}).get('Rule') not in (None, 'sleepseeg'):
        print("!! step05_A scored with cfg.sleep_epoch_start = "
              f"{sidecar['EpochStart']['Rule']!r}: its epochs start with the run (or 1.25 s into it), "
              "not on MATLAB's :29 / :59 s. Run step05_A again with 'sleepseeg' to compare\n")
    grid(m, p)
    j = m.merge(p, on=['run', 'sample'], how='inner', suffixes=('_m', '_p'))
    j['datetime'] = j['datetime_p']
    if len(j) < max(len(m), len(p)):
        print(f'!! {len(m) - len(j)} MATLAB and {len(p) - len(j)} Python epochs have no epoch at the '
              f'same run and sample in the other table\n')
    columns(j)
    rejection(j, threshold)
    donuts(j, threshold)


# The derivatives folder of the MATLAB pipeline (paths.pipeline of its config.m)
MATLAB_PIPELINE = 'SASS'


def _matlab_csv(folder, prefix, threshold):
    """The CSV of step04 in `folder`: the one of `threshold` when there are several; None if none."""
    found = sorted(folder.glob(f'{prefix}*_AutomaticSleepScoring_Rej_*SD.csv'))
    preferred = [f for f in found if re.search(rf'Rej_{threshold:g}SD', f.name)]
    return (preferred or found or [None])[0]


def sessions_from_cfg(config=None):
    """(label, MATLAB csv, Python tsv, report path, MATLAB folder) of every session cfg.include / cfg.exclude
    select; the csv or the tsv None when missing. Creates nothing."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
    from functions.config import load_config
    from functions.paths import (Layout, get_bids_paths, load_patient_info, sessions_of,
                                 sleep_scoring_paths)
    cfg = load_config(config)
    layout = Layout.from_cfg(cfg)
    patients_info = load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude)
    out = []
    for sub in pd.unique(patients_info['CHU_ID']):
        subject_id = str(patients_info.loc[patients_info['CHU_ID'] == sub, 'patient_number']
                         .to_numpy()[0]).zfill(2)
        for session in sessions_of(patients_info, sub):
            ses = str(int(session)).zfill(2)
            bids = get_bids_paths(subject_id, ses, None, layout)['bids']
            sleep = sleep_scoring_paths(bids, layout)
            tsv = Path(sleep['sleep_stages'])
            session_dir = tsv.parent.parent  # sleep_scoring/sub-XX/ses-XX
            matlab_dir = (layout.bids_root / 'derivatives' / MATLAB_PIPELINE / f'sub-{subject_id}'
                          / f'ses-{ses}')
            csv = _matlab_csv(matlab_dir, f'{bids.basename}_{layout.datatype}', cfg.thresh_reject_eeg)
            out.append((f'{sub} (sub-{subject_id}) ses-{ses}', csv, tsv if tsv.is_file() else None,
                        session_dir / f'{bids.basename}_matlab_comparison.txt', matlab_dir))
    return out


def main(config=None, threshold=None):
    sessions = sessions_from_cfg(config)
    if not sessions:
        sys.exit('cfg.include / cfg.exclude select no session')
    for label, csv, tsv, report, matlab_dir in sessions:
        print(f'##### {label}')
        if csv is None or tsv is None:
            if csv is None:
                print(f'Skipped: no MATLAB table (*_AutomaticSleepScoring_Rej_*SD.csv) in {matlab_dir}')
            if tsv is None:
                print('Skipped: no Python table (step05_A has not scored this session)')
            print()
            continue
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            compare(csv, tsv, threshold)
        print(text.getvalue())
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text.getvalue(), encoding='utf-8')
        print(f'Report written to {report}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=None,
                        help='the configuration file (default: preprocessing/cfg.py, or SEEGMA_CFG)')
    parser.add_argument('--files', nargs=2, metavar=('MATLAB_CSV', 'PYTHON_TSV'), default=None,
                        help='compare these two tables instead of the sessions of cfg.py')
    parser.add_argument('--threshold', type=float, default=None,
                        help='artefact threshold (default: read from the name of the CSV, else 3)')
    args = parser.parse_args()
    if args.files:
        compare(*args.files, threshold=args.threshold)
    else:
        main(args.config, args.threshold)
