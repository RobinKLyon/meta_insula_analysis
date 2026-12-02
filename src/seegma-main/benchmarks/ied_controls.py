"""Control of the IED detection of the pipeline over several subjects and studies, from what it wrote:
no reference here (unlike ied_falach_evaluate.py), only what discharges should look like.

    waveforms   the IEDs of the channels with the most, aligned on their detection, their mean
                against that of as many random moments (seegma.viz.plot_ied_waveforms): a wave out of
                the random band for real discharges, a flat mean inside it for false detections
    stages      the IEDs per minute in each stage, which should be higher in N2 and N3 than in wake
                and REM, and the same for every session side by side
    contacts    (step03) the IEDs per minute of every contact of every run, and whether step03
                rejected it

Two sources, --source:

step03 (the default): the detection step03 made on the contacts of each run, minus their common
average (<run>_ied-<tag>_detections_contacts.tsv, beside its *_bad_channels.tsv): the one the
configuration asks for (its detector, settings, montage; --aied-threshold for another threshold of
AiED, taken from the candidates step03 wrote, nothing detected again). The waveforms are drawn on the
EDF copy of step01 the detection was made on (found in <dest_dir>/*/ses-XX/ by what the .json of the
detection says of it), its contacts minus their common average as the detector saw them; the
channels with the most, those step03 rejected for their IEDs included - a focus discharging
nearly continuously, or false detections. The stages come from the table of step05_A
(<session>_sleepstages.tsv, cfg.sleep_scoring_method); a session without it has its waveforms and
its contacts, not its stages. Before / after are every contact detected / the contacts step03
kept (not bad in any run of the session); only the contacts detected in every run of the session
count, each over the same minutes.

step06: for each run, the last complete set of step05_B and the last decision of step06 on it
(seegma.io.epochs.find_night, the rule an analysis reads them by; --night-set for another set), and
the detection that decision was taken on (its tag, in its .json), on the bipolar signal of the set.
Before / after are the epochs before and after those rejected for their IEDs (the figure of step06,
night_ied_stages, drawn again here).

For each configuration given, every night on disk in its derivatives
(<dest_dir>/<study>_bids/derivatives/<pipeline>/sub-*/ses-*/<datatype>/). Nothing is detected, nothing
is written beside the data: a run without the detection asked, or whose detection is no longer on
disk, is left out and said so. The recordings themselves (cfg.data_path) are not needed.

Outputs, in --out:

    <label>_<sub>_ses-<ses>_ied_waveforms.png   the run of the session with the most IEDs
    <label>_<sub>_ses-<ses>_ied_stages.png      the session, before and after
    ied_stages.tsv                              one row per session and stage: minutes, IEDs, rate
                                                per channel, before and after (step03: all, kept)
    ied_stages.png                              every session: the rate per channel in each stage,
                                                and the same divided by the session's rate overall
    ied_contacts.tsv                            (step03) one row per run and contact: IEDs, per
                                                minute, bad and why
    runs.tsv                                    every run found, and what was read or why not

    python benchmarks/ied_controls.py --config cfg_sleep_UAB.py --out <results>
    python benchmarks/ied_controls.py --config cfg_sleep_UAB.py --subjects sub-12 sub-13 --aied-threshold 0.7 --out <results>
    python benchmarks/ied_controls.py --source step06 --config cfg_sleep_Grenoble.py cfg_sleep_UAB.py --out <results>

A configuration is found as the steps find it (from here, then from preprocessing/); its label is
its name without `cfg_` and `sleep_` (Grenoble, UAB), --labels to name them otherwise.

Run from VS Code without arguments (its Run button): fill in CONFIGS and OUT below. Given on the
command line, --config and --out take precedence over them. An argument this script does not know
(the --runs of a launch configuration shared with the steps) is ignored, and said so.
"""

# Used only when --config / --out are not given (VS Code's Run button); empty here, filled in locally
CONFIGS = []    # e.g. ['cfg_MetaMosquito.py']
OUT = r'Y:\LPNC-SecureVault\NFAIVRE\UAB\Processed\intraDreams\SLEEP_bids\derivatives\ied_controls'        # e.g. r'E:\BACK-UP\ied_controls_MetaMosquito' - outside the repository and the data

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import replace
from glob import escape, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'preprocessing'))
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from functions.config import load_config  # noqa: E402
from functions.epochs import file_fingerprint  # noqa: E402
from functions.epochs_quality import decision_detection  # noqa: E402
from functions.ied_detection import (IED_CHUNK_SEC, IedDetection, _detections_on_disk, _same_detection,  # noqa: E402
                                     above_threshold, candidate_settings, contact_candidate_paths,
                                     contact_detection, contact_ied_paths, describe_detector, detector_tag,
                                     ied_settings)
from functions.paths import SLEEP_PIPELINE, Layout  # noqa: E402
from functions.sleep_scoring import read_sleep_stages  # noqa: E402
from seegma.chunking import chunk_bounds  # noqa: E402
from seegma.io.epochs import find_night  # noqa: E402
from seegma.preprocess.ied import JANCA_MARGIN_SEC, VIGILANCE_STAGES, ied_channel_rates, ied_stage_counts  # noqa: E402
from seegma.version import stamp  # noqa: E402
from seegma.viz.ied import IED_WAVE_CONTACTS, plot_ied_stage_rates, plot_ied_waveforms  # noqa: E402

# The signal of a run of a night, a set of step05_B: <run>_bipolar-SS_raw.fif
SIGNAL = re.compile(r'^(?P<stem>(?P<sub>sub-[^_]+)_(?P<ses>ses-[^_]+)_.*_run-[^_]+_bipolar)-\d+_raw\.fif$')
# The bad-channels table of a run, written by step03: <run>_bad_channels.tsv
BAD_TABLE = re.compile(r'^(?P<sub>sub-[^_]+)_(?P<ses>ses-[^_]+)_.*_run-(?P<run>[^_]+)_bad_channels\.tsv$')
SITE_COLORS = ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377']
# What before / after compare, in the columns of ied_stages.tsv and on the figures
WHEN = {'step06': ('before', 'after'), 'step03': ('all', 'kept')}
STEP03_LABELS = (('every contact detected', 'the contacts step03 kept'),
                 ('every contact detected', 'the contacts kept (grey: rejected by step03)'))


def label_of(config):
    """Grenoble for cfg_sleep_Grenoble.py."""
    name = os.path.splitext(os.path.basename(config))[0]
    return re.sub(r'^(cfg_)?(sleep_)?', '', name) or name


def derivatives_of(cfg):
    return os.path.join(str(Layout.from_cfg(cfg).bids_root), 'derivatives', cfg.pipeline)


# ----------------------------------------------------------------------
# step06: the detection of the decision on each set of step05_B
# ----------------------------------------------------------------------

def nights_on_disk(cfg):
    """{(sub, ses): [stem of each run, in order]} of the nights step05_B wrote for this configuration."""
    deriv = derivatives_of(cfg)
    found = defaultdict(set)
    for path in glob(os.path.join(escape(deriv), 'sub-*', 'ses-*', cfg.datatype, '*_bipolar-*_raw.fif')):
        match = SIGNAL.match(os.path.basename(path))
        if match:
            found[(match['sub'], match['ses'])].add(os.path.join(os.path.dirname(path), match['stem']))
    return deriv, {key: sorted(stems) for key, stems in sorted(found.items())}


def decision_detection_files(set_stem, table):
    """(detections DataFrame, its .json) of the detection decision `table` was taken on, read only
    (step06's decision_detection_paths renames old files; not here); (None, why) when there is none."""
    paths = {'continuous': set_stem, 'epochs': set_stem}
    tag, description = decision_detection(paths, table)
    if not (tag or description):
        return None, 'decision taken without IEDs'
    found = [(path, side) for path, side in _detections_on_disk(paths)
             if (tag and (side.get('Tag') == tag or os.path.basename(path).endswith(f'_ied-{tag}_detections.tsv')))
             or (not tag and side.get('Description') == description)]
    if len(found) != 1:
        return None, f'detection {tag or description} of the decision not on disk ({len(found)} found)'
    path, side = found[0]
    return (pd.read_csv(path, sep='\t'), side), os.path.basename(path)


def read_session(stems, night_set):
    """The runs of a session: [{'run', 'signal', 'table', 'spikes', 'sidecar', 'status'}]."""
    runs = []
    for stem in stems:
        run = re.search(r'_run-([^_]+)_bipolar$', stem).group(1)
        row = {'run': run, 'signal': None, 'table': None, 'spikes': None, 'sidecar': None}
        try:
            night = find_night(stem, night_set=night_set)
        except (FileNotFoundError, ValueError) as error:
            runs.append({**row, 'status': f'no decision: {error}'})
            continue
        row.update(signal=night.signal, table=night.decision_table)
        read, why = decision_detection_files(night.signal[:-len('_raw.fif')], night.decision_table)
        if read is None:
            runs.append({**row, 'status': why})
            continue
        row.update(spikes=read[0], sidecar=read[1],
                   status=f'set {night.set}, decision {night.decision}, detection {why}')
        runs.append(row)
    return runs


def session_stage_counts(runs):
    """(before, after) of ied_stage_counts over the runs read, added up; the channels of the first."""
    before = after = None
    for r in runs:
        table = pd.read_csv(r['table'], sep='\t', keep_default_na=False, na_values=['n/a'])
        channels = r['sidecar'].get('Channels') or list(pd.unique(r['spikes']['channel']))
        bad = table['bad'].astype(bool).to_numpy()
        ied_only = table['reason'].fillna('').astype(str).eq('ied').to_numpy() if 'reason' in table else False
        counted = (ied_stage_counts(r['spikes'], table, channels, keep=~bad | ied_only),
                   ied_stage_counts(r['spikes'], table, channels, keep=~bad))
        if before is None:
            before, after = counted
            continue
        before, after = [(c0.add(c1, fill_value=0).astype(int), m0 + m1)
                         for (c0, m0), (c1, m1) in zip((before, after), counted)]
    return before, after


def draw_waveforms(runs, path, title):
    """plot_ied_waveforms on the run with the most IEDs, its signal of step05_B as the detector's
    pairs see it."""
    import mne
    best = max(runs, key=lambda r: len(r['spikes']))
    raw = mne.io.read_raw_fif(best['signal'], verbose='error')
    sfreq = raw.info['sfreq']
    rates = ied_channel_rates(best['spikes'], raw.n_times / sfreq / 60, list(raw.ch_names))
    rates = rates.sort_values('per_min', ascending=False, ignore_index=True)
    chunks = chunk_bounds(raw.n_times, sfreq, chunk_sec=IED_CHUNK_SEC, overlap_sec=JANCA_MARGIN_SEC,
                          equal_sizes=True)
    plot_ied_waveforms(raw, best['spikes'], rates, chunks, path,
                       f"{best['sidecar'].get('Description', '')}; {title}, run-{best['run']}")
    return best['run']


def control_step06(cfg, site, args):
    """(rows of ied_stages.tsv, rows of runs.tsv, rows of ied_contacts.tsv) of a configuration."""
    deriv, nights = nights_on_disk(cfg)
    print(f'{site}: {len(nights)} nights in {deriv}')
    rows, listed = [], []
    for (sub, ses), stems in nights.items():
        if args.subjects and sub not in args.subjects:
            continue
        runs = read_session(stems, args.night_set)
        listed += [{'site': site, 'subject': sub, 'session': ses, 'run': r['run'], 'status': r['status']}
                   for r in runs]
        read = [r for r in runs if r['spikes'] is not None]
        print(f'  {sub} {ses}: {len(read)} of {len(runs)} runs read')
        if not read:
            continue
        name = f'{site}_{sub}_{ses}'
        before, after = session_stage_counts(read)
        described = '; '.join(dict.fromkeys(r['sidecar'].get('Description', '') for r in read))
        plot_ied_stage_rates(before, after, f"{site} {sub} {ses}, {described}\nruns "
                             + ', '.join(r['run'] for r in read),
                             os.path.join(args.out, f'{name}_ied_stages.png'))
        rows += summary_rows(site, sub, ses, read, before, after, WHEN['step06'])
        if not args.no_waveforms:
            try:
                run = draw_waveforms(read, os.path.join(args.out, f'{name}_ied_waveforms.png'), f'{site} {sub} {ses}')
                print(f'    waveforms: run-{run}')
            except Exception as error:      # a signal unreadable: the stages are kept
                print(f'    waveforms not drawn: {error!r}')
    return rows, listed, []


# ----------------------------------------------------------------------
# step03: the detection on the contacts of each run
# ----------------------------------------------------------------------

def step03_runs_on_disk(cfg):
    """{(sub, ses): [the *_bad_channels.tsv of each run, in order]} step03 wrote for this configuration."""
    deriv = derivatives_of(cfg)
    found = defaultdict(list)
    for path in glob(os.path.join(escape(deriv), 'sub-*', 'ses-*', cfg.datatype, '*_bad_channels.tsv')):
        match = BAD_TABLE.match(os.path.basename(path))
        if match:
            found[(match['sub'], match['ses'])].append(path)
    return deriv, {key: sorted(paths) for key, paths in sorted(found.items())}


def wanted_detection(cfg, aied_threshold=None):
    """The detection step03 makes on the contacts with this configuration (contact_detection), with
    another threshold of AiED if asked."""
    ied = contact_detection(IedDetection.from_cfg(cfg))
    if aied_threshold is not None:
        if ied.detector != 'aied':
            raise SystemExit(f'--aied-threshold: the detector of this configuration is {ied.detector}, not aied')
        ied = replace(ied, aied_threshold=float(aied_threshold))
    return ied


def read_contact_detection(table_path, ied):
    """(detections, their .json, where from) of the detection `ied` step03 made on the contacts of a
    run (its *_bad_channels.tsv `table_path`): its own files, or AiED's candidates above the
    threshold when step03 used another one; (None, None, why) when neither is on disk."""
    paths = {'bad_channels_tsv': table_path}
    files = contact_ied_paths(paths, detector_tag(ied))
    why = f"no {os.path.basename(files['detections'])}"
    if os.path.isfile(files['sidecar']) and os.path.isfile(files['detections']):
        with open(files['sidecar'], encoding='utf-8') as f:
            sidecar = json.load(f)
        if _same_detection(sidecar, {**ied_settings(ied), 'LineFreq': float(ied.line_freq)}):
            return pd.read_csv(files['detections'], sep='\t'), sidecar, os.path.basename(files['detections'])
        why = f"{os.path.basename(files['detections'])} detected with other settings"
    cand = contact_candidate_paths(paths, ied)
    if cand and os.path.isfile(cand['sidecar']) and os.path.isfile(cand['candidates']):
        with open(cand['sidecar'], encoding='utf-8') as f:
            sidecar = json.load(f)
        if _same_detection(sidecar, {**candidate_settings(ied), 'LineFreq': float(ied.line_freq)}):
            spikes = above_threshold(pd.read_csv(cand['candidates'], sep='\t'), ied)
            return (spikes, {**sidecar, **ied_settings(ied), 'Description': describe_detector(ied)},
                    f"{os.path.basename(cand['candidates'])}, P(IED) > {ied.aied_threshold:g}")
        why += f"; {os.path.basename(cand['candidates'])} detected with other settings"
    return None, None, why


def bad_contacts(table_path):
    """{channel: reason} of the channels step03 marked bad in a run (its final decision)."""
    table = pd.read_csv(table_path, sep='\t', index_col=0, keep_default_na=False, dtype=str)
    if 'bad' not in table:
        return {}
    bad = table['bad'].str.strip().str.lower().eq('true')
    reasons = table['reason'] if 'reason' in table else pd.Series('', index=table.index)
    return {str(ch): str(reasons[ch]) for ch in table.index[bad]}


def read_step03_session(tables, ied):
    """The runs of a session: [{'run', 'table', 'spikes', 'sidecar', 'bad', 'status'}]."""
    runs = []
    for table in tables:
        run = BAD_TABLE.match(os.path.basename(table))['run']
        row = {'run': run, 'table': table, 'spikes': None, 'sidecar': None, 'bad': {}}
        spikes, sidecar, how = read_contact_detection(table, ied)
        if spikes is None:
            runs.append({**row, 'status': how})
            continue
        runs.append({**row, 'spikes': spikes, 'sidecar': sidecar, 'bad': bad_contacts(table),
                     'status': f'detection {how} ({len(spikes)} IEDs, detected on {sidecar.get("Date")})'})
    return runs


def sleep_stages_of(cfg, table_path):
    """(the table of step05_A of the session of a run, its path) - the stage of
    cfg.sleep_scoring_method as 'stage' -; (None, why) without one."""
    match = BAD_TABLE.match(os.path.basename(table_path))
    session = re.sub(r'_run-[^_]+_bad_channels\.tsv$', '', os.path.basename(table_path))
    path = os.path.join(str(Layout.from_cfg(cfg).bids_root), 'derivatives', SLEEP_PIPELINE, match['sub'],
                        match['ses'], cfg.datatype, f'{session}_sleepstages.tsv')
    try:
        stages = read_sleep_stages(path, cfg.sleep_scoring_method)
    except ValueError as error:
        return None, str(error)
    if stages is None:
        return None, f'no sleep stages (step05_A): {path}'
    return stages, path


def contact_stage_counts(runs, stages):
    """(all, kept) of ied_stage_counts over the runs, added up: the contacts detected in every run,
    and those of them step03 kept in every run (the others, bad in one, are left out of all by step05_B)."""
    common = [ch for ch in runs[0]['sidecar']['Channels'] if all(ch in r['sidecar']['Channels'] for r in runs)]
    kept = [ch for ch in common if not any(ch in r['bad'] for r in runs)]
    counts = minutes = None
    for r in runs:
        epochs = stages[stages['run'] == str(r['run']).zfill(2)]
        if epochs.empty:
            raise ValueError(f"no epoch of run {r['run']} in the table of step05_A")
        c, m = ied_stage_counts(r['spikes'], epochs, common)
        counts, minutes = (c, m) if counts is None else (counts.add(c, fill_value=0).astype(int), minutes + m)
    return (counts, minutes), (counts.loc[kept], minutes)


def find_edf_copy(cfg, ses, sidecar):
    """The EDF copy of step01 a detection of step03 was made on, in <dest_dir>/*/<ses>/: the one whose
    size and time of last change its .json says ('Input'), else (copied since) the one of that size;
    checked against its length and rate."""
    from seegma.io.edf import load_edf_copy
    fingerprint = str(sidecar.get('Input', ''))
    copies = glob(os.path.join(escape(cfg.dest_dir), '*', ses, '*.edf'))
    found = [p for p in copies if file_fingerprint(p) == fingerprint]
    if len(found) != 1:
        size = fingerprint.split(' bytes')[0]
        found = [p for p in copies if str(os.path.getsize(p)) == size]
    if len(found) != 1:
        raise FileNotFoundError(f'the EDF copy of the detection ({fingerprint}) not found in '
                                f'{os.path.join(cfg.dest_dir, "*", ses)} ({len(found)} of {len(copies)} copies match)')
    raw = load_edf_copy(found[0])
    if raw.n_times != sidecar.get('NTimes') or float(raw.info['sfreq']) != sidecar.get('SamplingFrequency'):
        raise ValueError(f'{found[0]}: {raw.n_times} samples at {raw.info["sfreq"]:g} Hz, the detection was made '
                         f'on {sidecar.get("NTimes")} at {sidecar.get("SamplingFrequency")} Hz')
    return raw, found[0]


def draw_contact_waveforms(cfg, ses, runs, path, title):
    """plot_ied_waveforms on the run with the most IEDs, its contacts minus their common average (or
    median) as the detector saw them, on the EDF copy of step01."""
    best = max(runs, key=lambda r: len(r['spikes']))
    sidecar = best['sidecar']
    raw, edf = find_edf_copy(cfg, ses, sidecar)
    sfreq = raw.info['sfreq']
    contacts = list(sidecar['Channels'])
    rates = ied_channel_rates(best['spikes'], raw.n_times / sfreq / 60, contacts)
    rates = rates.sort_values('per_min', ascending=False, ignore_index=True)
    shown = [ch for ch, n in zip(rates['channel'], rates['n']) if n > 0][:IED_WAVE_CONTACTS]
    rejected = [f"{ch} ({best['bad'][ch]})" for ch in shown if ch in best['bad']]
    chunks = chunk_bounds(raw.n_times, sfreq, chunk_sec=IED_CHUNK_SEC, overlap_sec=JANCA_MARGIN_SEC,
                          equal_sizes=True)
    plot_ied_waveforms(raw, best['spikes'], rates, chunks, path,
                       f"{sidecar.get('Description', '')}; {title}, run-{best['run']}, step03"
                       + (f"; rejected by step03: {', '.join(rejected)}" if rejected else ''),
                       montage=sidecar.get('Montage', 'car'), contacts=contacts)
    return best['run'], edf


def contact_rows(site, sub, ses, runs):
    """The rows of ied_contacts.tsv of a session: every contact detected in each run."""
    rows = []
    for r in runs:
        minutes = r['sidecar']['NTimes'] / r['sidecar']['SamplingFrequency'] / 60
        rates = ied_channel_rates(r['spikes'], minutes, list(r['sidecar']['Channels']))
        for ch, n, per_min in zip(rates['channel'], rates['n'], rates['per_min']):
            rows.append({'site': site, 'subject': sub, 'session': ses, 'run': r['run'], 'channel': ch,
                         'minutes': round(minutes, 1), 'ieds': int(n), 'per_min': round(float(per_min), 3),
                         'bad': ch in r['bad'], 'reason': r['bad'].get(ch, '')})
    return rows


def control_step03(cfg, site, args):
    """(rows of ied_stages.tsv, rows of runs.tsv, rows of ied_contacts.tsv) of a configuration."""
    ied = wanted_detection(cfg, args.aied_threshold)
    deriv, sessions = step03_runs_on_disk(cfg)
    print(f'{site}: {len(sessions)} sessions checked by step03 in {deriv}; detection {describe_detector(ied)}')
    rows, listed, contacts = [], [], []
    for (sub, ses), tables in sessions.items():
        if args.subjects and sub not in args.subjects:
            continue
        runs = read_step03_session(tables, ied)
        listed += [{'site': site, 'subject': sub, 'session': ses, 'run': r['run'], 'status': r['status']}
                   for r in runs]
        read = [r for r in runs if r['spikes'] is not None]
        print(f'  {sub} {ses}: {len(read)} of {len(runs)} runs read')
        if not read:
            continue
        name = f'{site}_{sub}_{ses}'
        contacts += contact_rows(site, sub, ses, read)
        stages, where = sleep_stages_of(cfg, read[0]['table'])
        if stages is None:
            print(f'    stages not counted: {where}')
            listed.append({'site': site, 'subject': sub, 'session': ses, 'run': '', 'status': f'no stages: {where}'})
        else:
            try:
                every, kept = contact_stage_counts(read, stages)
            except ValueError as error:
                print(f'    stages not counted: {error}')
                listed.append({'site': site, 'subject': sub, 'session': ses, 'run': '', 'status': f'no stages: {error}'})
            else:
                described = '; '.join(dict.fromkeys(r['sidecar'].get('Description', '') for r in read))
                plot_ied_stage_rates(every, kept, f"{site} {sub} {ses}, step03, {described}\nruns "
                                     + ', '.join(r['run'] for r in read)
                                     + f"; {len(every[0])} contacts detected in every run, {len(kept[0])} kept",
                                     os.path.join(args.out, f'{name}_ied_stages.png'), labels=STEP03_LABELS)
                rows += summary_rows(site, sub, ses, read, every, kept, WHEN['step03'])
        if not args.no_waveforms:
            try:
                run, edf = draw_contact_waveforms(cfg, ses, read, os.path.join(args.out, f'{name}_ied_waveforms.png'),
                                                  f'{site} {sub} {ses}')
                print(f'    waveforms: run-{run} ({edf})')
            except Exception as error:      # a copy unreadable or not found: the rest is kept
                print(f'    waveforms not drawn: {error!r}')
    return rows, listed, contacts


# ----------------------------------------------------------------------
# both
# ----------------------------------------------------------------------

def summary_rows(site, sub, ses, runs, before, after, when=WHEN['step06']):
    rows = []
    for stage in before[0].columns:
        row = {'site': site, 'subject': sub, 'session': ses, 'runs': ' '.join(r['run'] for r in runs),
               'stage': stage}
        for name, (counts, minutes) in zip(when, (before, after)):
            m, n, n_channels = float(minutes[stage]), int(counts[stage].sum()), len(counts)
            row.update({f'n_channels_{name}': n_channels, f'minutes_{name}': round(m, 1), f'ieds_{name}': n,
                        f'per_min_per_channel_{name}': n / m / n_channels if m > 0 and n_channels else np.nan})
        rows.append(row)
    return rows


def plot_summary(table, path, min_minutes, first='before', what='before the epochs rejected for them'):
    """Every session: the IEDs per minute per channel in each stage (log scale), and the same divided
    by the session's rate over all its stages - the shape, whatever the session's level. Those of
    `first` (before the epochs rejected for their IEDs; step03: every contact); a stage of fewer
    than `min_minutes` left out."""
    import matplotlib.pyplot as plt
    stages = list(VIGILANCE_STAGES)
    x = np.arange(len(stages))
    sites = list(pd.unique(table['site']))
    fig, (ax, ax_rel) = plt.subplots(1, 2, figsize=(13, 5.2))
    shapes = []
    for (site, sub, ses), g in table.groupby(['site', 'subject', 'session'], sort=False):
        g = g.set_index('stage').reindex(stages)
        rate = g[f'per_min_per_channel_{first}'].where(g[f'minutes_{first}'] >= min_minutes).to_numpy(float)
        overall = g[f'ieds_{first}'].sum() / g[f'minutes_{first}'].sum() / g[f'n_channels_{first}'].iloc[0]
        color = SITE_COLORS[sites.index(site) % len(SITE_COLORS)]
        ax.plot(x, rate, '-o', color=color, alpha=0.75, lw=1.2, ms=4)
        ax.annotate(f'{sub} {ses}', (x[np.isfinite(rate)][-1], rate[np.isfinite(rate)][-1]) if np.isfinite(rate).any()
                    else (0, 0), fontsize=6, color=color, xytext=(4, 0), textcoords='offset points')
        relative = rate / overall if overall > 0 else np.full(len(stages), np.nan)
        shapes.append(relative)
        ax_rel.plot(x, relative, '-o', color=color, alpha=0.6, lw=1, ms=3)
    if shapes:
        ax_rel.plot(x, np.nanmedian(np.vstack(shapes), axis=0), '-', color='k', lw=2.5, label='median of the sessions')
    for site in sites:
        ax.plot([], [], '-o', color=SITE_COLORS[sites.index(site) % len(SITE_COLORS)], label=site)
    ax.set_yscale('log')
    ax.set(ylabel='IEDs per minute per channel', title='Rate per stage, each session')
    ax_rel.set_yscale('log', base=2)
    ax_rel.axhline(1, color='0.5', ls='--', lw=1)
    ax_rel.set(ylabel="rate / the session's rate over the night", title='Shape: relative to each session')
    for a in (ax, ax_rel):
        a.set_xticks(x, stages)
        a.grid(True, alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f'IEDs per state of vigilance, {what} '
                 f'({table[["site", "subject", "session"]].drop_duplicates().shape[0]} sessions; '
                 f'a stage of fewer than {min_minutes:g} min left out)', fontsize=10)
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', nargs='+', help='the cfg.py of each study (default: CONFIGS, at the top)')
    parser.add_argument('--labels', nargs='+', help='a name per configuration (default: from its file name)')
    parser.add_argument('--out', help='the folder of the results, outside the repository (default: OUT, at the top)')
    parser.add_argument('--source', choices=('step03', 'step06'), default='step03',
                        help='the detection of step03 on the contacts (default), or that of the decisions of step06')
    parser.add_argument('--subjects', nargs='+', help='only these (sub-07 ...), in every configuration')
    parser.add_argument('--aied-threshold', type=float,
                        help='step03: this threshold of AiED instead of the configuration\'s, from its candidates')
    parser.add_argument('--night-set', help='step06: this set of step05_B (02) instead of the last complete one')
    parser.add_argument('--no-waveforms', action='store_true', help='the stages only: no signal read')
    parser.add_argument('--min-minutes', type=float, default=2.0,
                        help='a stage of fewer minutes is left out of the summary (default 2)')
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        print(f'Ignored (not arguments of this script): {" ".join(unknown)}')
    args.config = args.config or list(CONFIGS)
    args.out = args.out or OUT
    if not args.config:
        parser.error('no configuration: give --config, or fill in CONFIGS at the top of the script')
    if not args.out:
        parser.error('no folder for the results: give --out, or fill in OUT at the top of the script')
    if args.labels and len(args.labels) != len(args.config):
        parser.error('--labels: one per --config')
    if args.source == 'step06' and args.aied_threshold is not None:
        parser.error('--aied-threshold: with --source step03 only (step06 reads the detection of its decisions)')
    if args.source == 'step03' and args.night_set:
        parser.error('--night-set: with --source step06 only')
    labels = args.labels or [label_of(c) for c in args.config]
    os.makedirs(args.out, exist_ok=True)

    control = control_step03 if args.source == 'step03' else control_step06
    rows, listed, contacts = [], [], []
    for config, site in zip(args.config, labels):
        r, l, c = control(load_config(config), site, args)
        rows, listed, contacts = rows + r, listed + l, contacts + c

    pd.DataFrame(listed, columns=['site', 'subject', 'session', 'run', 'status']).to_csv(
        os.path.join(args.out, 'runs.tsv'), sep='\t', index=False)
    if contacts:
        pd.DataFrame(contacts).to_csv(os.path.join(args.out, 'ied_contacts.tsv'), sep='\t', index=False)
    if not rows:
        print(f'No session with its IEDs counted per stage; see {os.path.join(args.out, "runs.tsv")}')
        return
    table = pd.DataFrame(rows)
    table.round(4).to_csv(os.path.join(args.out, 'ied_stages.tsv'), sep='\t', index=False, na_rep='n/a')
    first = WHEN[args.source][0]
    plot_summary(table, os.path.join(args.out, 'ied_stages.png'), args.min_minutes, first=first,
                 what='every contact detected by step03' if args.source == 'step03'
                 else 'before the epochs rejected for them')
    print(f'Results in {args.out}')


if __name__ == '__main__':
    main()
