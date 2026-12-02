"""
How well the IED detectors of step06 find the discharges experts marked: Janca's and AiED's, run as
step06 runs them, against the annotated sleep sEEG of Falach et al. (2024).

    Falach R, Geva-Sagiv M, Eliashiv D, et al. Annotated interictal discharges in intracranial EEG
    sleep data and related machine learning detection scheme. Sci Data 11, 1354 (2024).
    Dataset (CC-BY-NC): https://doi.org/10.6084/m9.figshare.26131978

25 patients (Tel Aviv, UCLA), one NREM extract each of 1 to 5 min at 1000 Hz, referenced to the scalp;
852 discharges, each with the contacts the expert saw it on (derivatives/sub-XX_task-sleep_events_
interpretation.tsv). The EDF of sub-01 to sub-15 also hold bipolar channels ('LA1-LA2'), never
annotated: only the referential contacts are read, as the authors' notebook reads them.

For each patient, each montage of cfg.ied_montage looked at - 'car' (the contacts minus their
average; scored on the contacts, those the experts named) and 'bipolar' (each contact minus the next
on its electrode; a pair holds a discharge when one of its contacts does) - and each detector:

    janca   run once per k1 of JANCA_K1 (cfg.ied_janca_k1), the band (10, 60) Hz
    aied    run once; every candidate of its templates kept with its P(IED), then thresholded at each
            value of AIED_THRESHOLDS (cfg.ied_aied_threshold) - the candidates do not depend on it

A detection and an annotation of the same channel within --tolerance s of each other are one
discharge found (one to one, the closest first). Two levels:

    channel     a discharge per channel, what step06 counts and shows in red: sensitivity = the
                annotations (channel, time) found, precision = the detections that are one
    event       a discharge whatever the channel: the annotations against the detections merged
                across channels (ied_events, 120 ms), the question "was there an IED then?"

The precision is computed on every channel of the montage, and again on the channels the expert
named at least once in that patient (precision_annotated): a detection on a channel the expert never
named may be a discharge he did not list, or a false one - the truth lies between the two.

Outputs, in --out: detections/<sub>_<detector>_<montage>.tsv (read back on a later run instead of
detected again; --redo detects anew), scores.tsv (one row per patient, montage, detector, setting
and level), summary.tsv (pooled over the patients, and the median of the patients),
offsets.tsv (detection minus annotation, s: says whether --tolerance fits how the experts placed
their marks) and precision_sensitivity.png.

    python benchmarks/ied_falach_evaluate.py --bids E:/ied_detection/ieeg_ieds_bids --out E:/ied_detection/results

Run in the seegma environment (torch for AiED; its weights are fetched once).
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from seegma.preprocess.ied import (apply_montage, contacts_to_pairs, detect_ieds_aied, detect_ieds_janca,
                                   ied_events)
from seegma.preprocess.referencing import bipolar_pairs

# The settings tried: the published one of each detector among them (k1 3.65, P(IED) 0.5)
JANCA_K1 = (3.0, 3.65, 4.5, 5.5, 6.5, 7.0)
AIED_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
# The montages each detector is scored on: 'falach' (ied_falach_model.py, its detections written
# beforehand) on 'ref', the recording as it is, as its authors trained it, and on 'car'
MONTAGES = {'janca': ('car', 'bipolar'), 'aied': ('car', 'bipolar'), 'falach': ('ref', 'car')}
# Detections within this many seconds are one event across channels, and one discharge on the two
# contacts of a pair (as step06: seegma.preprocess.ied, union_s)
UNION_S = 0.12
# Default seconds between a detection and an annotation for them to be the same discharge: the
# experts marked the peak (sub-01: detections within 80 ms of it), and a wider window would pair a
# detection with the next discharge of a burst
TOLERANCE_S = 0.15
# The settings whose offsets are written (the published ones)
DEFAULTS = {'janca': 3.65, 'aied': 0.5, 'falach': 0.5}


def load_subject(bids, sub):
    """The referential contacts of `sub` (µV, contacts x samples), their names, the sampling rate,
    the line frequency, and its annotations: one row per discharge, time_s and the list of the
    contacts the expert named."""
    ieeg = os.path.join(bids, sub, 'ieeg')
    with open(os.path.join(ieeg, f'{sub}_task-sleep_ieeg.json'), encoding='utf-8') as f:
        sidecar = json.load(f)
    raw = mne.io.read_raw_edf(os.path.join(ieeg, f'{sub}_task-sleep_ieeg.edf'), preload=True, verbose='error')
    contacts = [ch for ch in raw.ch_names if '-' not in ch]
    data = raw.get_data(picks=contacts) * 1e6   # V -> µV
    table = pd.read_csv(os.path.join(bids, 'derivatives', f'{sub}_task-sleep_events_interpretation.tsv'),
                        sep='\t')
    annotations = pd.DataFrame({'time_s': table['time_in_sec'].astype(float),
                                'channels': [str(c).split() for c in table['chans']]})
    unknown = sorted({c for chans in annotations['channels'] for c in chans} - set(contacts))
    if unknown:
        raise ValueError(f'{sub}: annotated contacts not in the EDF: {unknown}')
    return data, contacts, raw.info['sfreq'], float(sidecar['PowerLineFrequency']), annotations


def truth(annotations, montage, pairs):
    """The annotations as (channel, time_s) rows on the channels of `montage`: the contacts ('car',
    'ref'), or the pairs holding an annotated contact, a discharge on both contacts of a pair once
    ('bipolar', as step06 brings the detections of the contacts onto the pairs)."""
    rows = pd.DataFrame([(c, t) for t, chans in zip(annotations['time_s'], annotations['channels'])
                         for c in chans], columns=['channel', 'time_s'])
    return contacts_to_pairs(rows, pairs, UNION_S) if montage == 'bipolar' else rows


def detect(data, contacts, sfreq, line_freq, montage, pairs, detector, n_jobs):
    """The detections of `detector` on `montage`: channel, time_s and `setting` - k1 for Janca, one
    run per value of JANCA_K1; for AiED every candidate with its p_ied, setting NaN. Falach's are
    not detected here: ied_falach_model.py writes them."""
    if detector == 'falach':
        raise FileNotFoundError('No detections of falach: run benchmarks/ied_falach_model.py first')
    X, names = apply_montage(data, contacts, montage, pairs)
    if detector == 'janca':
        found = [detect_ieds_janca(X, sfreq, ch_names=names, union_s=UNION_S, n_jobs=n_jobs,
                                   line_freq=line_freq, k1=k1)[0][['channel', 'time_s']].assign(setting=k1)
                 for k1 in JANCA_K1]
        return pd.concat(found, ignore_index=True)
    _spikes, _events, candidates = detect_ieds_aied(X, sfreq, ch_names=names, union_s=UNION_S, n_jobs=n_jobs,
                                                    line_freq=line_freq, return_candidates=True)
    return candidates[['channel', 'time_s', 'p_ied']].assign(setting=np.nan)


def at_setting(detections, detector, setting):
    """The detections a detector makes at one setting: k1 for Janca, a threshold of P(IED) else."""
    if detector == 'janca':
        return detections[np.isclose(detections['setting'], setting)]
    return detections[detections['p_ied'] > setting]


def match(found, expected, tolerance):
    """One-to-one pairs of `found` and `expected` times (s) closer than `tolerance`, the closest
    first: (number matched, offsets found - expected of the matches)."""
    if not len(found) or not len(expected):
        return 0, []
    gaps = np.abs(np.subtract.outer(found, expected))
    i, j = np.nonzero(gaps <= tolerance)
    used_f, used_e, offsets = set(), set(), []
    for k in np.argsort(gaps[i, j], kind='stable'):
        if i[k] not in used_f and j[k] not in used_e:
            used_f.add(i[k])
            used_e.add(j[k])
            offsets.append(found[i[k]] - expected[j[k]])
    return len(offsets), offsets


def score(detections, expected, annotations, channels, tolerance):
    """The counts of the two levels (module docstring) for the detections of one setting, and the
    offsets of the channel level."""
    named = set(expected['channel'])
    n_hit, offsets, n_det_named = 0, [], 0
    for ch in channels:
        det = np.sort(detections.loc[detections['channel'] == ch, 'time_s'].to_numpy(float))
        exp = np.sort(expected.loc[expected['channel'] == ch, 'time_s'].to_numpy(float))
        n, off = match(det, exp, tolerance)
        n_hit += n
        offsets += off
        n_det_named += len(det) if ch in named else 0
    events = ied_events(detections[['channel', 'time_s']], UNION_S)
    n_event_hit, _ = match(np.sort(events['onset_sec'].to_numpy(float)),
                           np.sort(annotations['time_s'].to_numpy(float)), tolerance)
    channel = dict(level='channel', n_annotations=len(expected), n_found=n_hit, n_detections=len(detections),
                   n_true=n_hit, n_detections_annotated=n_det_named)
    event = dict(level='event', n_annotations=len(annotations), n_found=n_event_hit, n_detections=len(events),
                 n_true=n_event_hit, n_detections_annotated=np.nan)
    return [channel, event], offsets


def rates(table):
    """Sensitivity, precision (all channels, annotated ones) and false detections per minute of
    each row of `table` (counts, and its minutes and channels)."""
    table = table.copy()
    table['sensitivity'] = table['n_found'] / table['n_annotations']
    table['precision'] = table['n_true'] / table['n_detections']
    table['precision_annotated'] = table['n_true'] / table['n_detections_annotated']
    table['false_per_min'] = (table['n_detections'] - table['n_true']) / table['minutes']
    return table


def summarise(scores):
    """Per montage, detector, setting and level: the rates of the counts pooled over the patients
    (each discharge weighs the same), and the median of the patients' (each patient weighs the same)."""
    keys = ['montage', 'detector', 'setting', 'level']
    counts = ['n_annotations', 'n_found', 'n_detections', 'n_true', 'n_detections_annotated', 'minutes']
    pooled = rates(scores.groupby(keys, as_index=False)[counts].sum(min_count=1))
    medians = (scores.groupby(keys)[['sensitivity', 'precision', 'precision_annotated', 'false_per_min']]
               .median().add_prefix('median_').reset_index())
    return pooled.merge(medians, on=keys)


def plot(summary, path):
    """Precision against sensitivity, pooled, one line per montage and detector through its settings."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    styles = {('car', 'aied'): ('#D62728', '-'), ('bipolar', 'aied'): ('#D62728', '--'),
              ('car', 'janca'): ('#1F77B4', '-'), ('bipolar', 'janca'): ('#1F77B4', '--'),
              ('car', 'falach'): ('#2CA02C', '-'), ('ref', 'falach'): ('#2CA02C', ':')}
    for ax, level in zip(axes, ('channel', 'event')):
        for (montage, detector), (color, line) in styles.items():
            rows = summary[(summary['level'] == level) & (summary['montage'] == montage)
                           & (summary['detector'] == detector)].sort_values('setting')
            if not len(rows):
                continue
            ax.plot(rows['sensitivity'], rows['precision'], line, color=color, marker='o',
                    label=f'{detector}, {montage}')
            for _, r in rows.iterrows():
                ax.annotate(f"{r['setting']:g}", (r['sensitivity'], r['precision']), fontsize=7,
                            xytext=(3, 3), textcoords='offset points', color=color)
        ax.set_title(f'{level} level' + (' (a discharge per channel)' if level == 'channel'
                                         else ' (a discharge whatever the channel)'), fontsize=10)
        ax.set_xlabel('sensitivity (annotations found)')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('precision (detections that are an annotation)')
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle('IED detectors against the expert annotations of Falach et al. (2024), pooled over the '
                 'patients\nnext to each point: k1 (janca) or P(IED) threshold (aied, falach)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('--bids', required=True, help='the ieeg_ieds_bids folder of the dataset')
    parser.add_argument('--out', required=True, help='where to write the detections and the scores')
    parser.add_argument('--subjects', default=None, help='e.g. sub-01,sub-02 (default: all)')
    parser.add_argument('--detectors', default='janca,aied')
    parser.add_argument('--tolerance', type=float, default=TOLERANCE_S,
                        help=f's between a detection and an annotation of one discharge ({TOLERANCE_S})')
    parser.add_argument('--n-jobs', type=int, default=4, help='channels detected in parallel')
    parser.add_argument('--redo', action='store_true', help='detect again even when detections exist')
    args = parser.parse_args()

    subjects = (args.subjects.split(',') if args.subjects else
                sorted(d for d in os.listdir(args.bids) if d.startswith('sub-')))
    detectors = args.detectors.split(',')
    os.makedirs(os.path.join(args.out, 'detections'), exist_ok=True)
    rows, offsets = [], []
    for sub in subjects:
        data, contacts, sfreq, line_freq, annotations = load_subject(args.bids, sub)
        anodes, cathodes = bipolar_pairs(contacts, 'plain')
        pairs = list(zip(anodes, cathodes))
        minutes = data.shape[1] / sfreq / 60
        print(f'{sub}: {len(contacts)} contacts, {len(pairs)} pairs, {minutes:.1f} min, '
              f'{len(annotations)} annotated discharges, line {line_freq:g} Hz')
        for detector in detectors:
            for montage in MONTAGES[detector]:
                channels = [f'{a}-{b}' for a, b in pairs] if montage == 'bipolar' else contacts
                expected = truth(annotations, montage, pairs)
                path = os.path.join(args.out, 'detections', f'{sub}_{detector}_{montage}.tsv')
                if os.path.isfile(path) and not args.redo:
                    detections = pd.read_csv(path, sep='\t')
                else:
                    start = time.time()
                    detections = detect(data, contacts, sfreq, line_freq, montage, pairs, detector, args.n_jobs)
                    detections.to_csv(path, sep='\t', index=False)
                    print(f'  {detector} on {montage}: {time.time() - start:.0f} s')
                settings = JANCA_K1 if detector == 'janca' else AIED_THRESHOLDS
                for setting in settings:
                    levels, off = score(at_setting(detections, detector, setting), expected, annotations,
                                        channels, args.tolerance)
                    for level in levels:
                        rows.append(dict(subject=sub, montage=montage, detector=detector, setting=setting,
                                         minutes=minutes, n_channels=len(channels), **level))
                    if np.isclose(setting, DEFAULTS[detector]):
                        offsets += [dict(subject=sub, montage=montage, detector=detector, offset_s=o) for o in off]

    scores = rates(pd.DataFrame(rows))
    scores.to_csv(os.path.join(args.out, 'scores.tsv'), sep='\t', index=False)
    summary = summarise(scores)
    summary.to_csv(os.path.join(args.out, 'summary.tsv'), sep='\t', index=False)
    offsets = pd.DataFrame(offsets, columns=['subject', 'montage', 'detector', 'offset_s'])
    offsets.to_csv(os.path.join(args.out, 'offsets.tsv'), sep='\t', index=False)
    plot(summary, os.path.join(args.out, 'precision_sensitivity.png'))

    shown = ['montage', 'detector', 'setting', 'level', 'sensitivity', 'precision', 'precision_annotated',
             'false_per_min']
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(summary[shown].round(3).to_string(index=False))
        print('\nDetection minus annotation (s), published settings, channel level:')
        print(offsets.groupby(['montage', 'detector'])['offset_s'].describe(percentiles=[.25, .5, .75]).round(3))
    print(f'\nWritten to {args.out}')


if __name__ == '__main__':
    main()
