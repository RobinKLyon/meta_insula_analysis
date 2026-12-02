"""
The IED detector of Falach et al. (2024) - a LightGBM classifier of 250 ms windows - retrained leaving
each patient out, and run on the whole extract of the patient left out: its detections, scored by
ied_falach_evaluate.py against the experts exactly as Janca's and AiED's are.

    Falach R, Geva-Sagiv M, Eliashiv D, et al. Annotated interictal discharges in intracranial EEG
    sleep data and related machine learning detection scheme. Sci Data 11, 1354 (2024).
    Code: https://github.com/NirLab-TAU/iEEG_ied_detection (final_pipeline.ipynb)

As their notebook: each contact z-scored over the extract, cut into windows of 250 ms (none in the
last second), each window labelled 1 when an annotation of that contact falls in it; 14 features
(FEATURES: kurtosis, Hjorth mobility and complexity, peak to peak, sample entropy, Teager-Kaiser
energy of mne-features, and the peak to peak and kurtosis of the whole channel); trained on the
channels the expert named in the patients kept, as many windows without a discharge drawn at random
as with one (their RandomUnderSampler), LGBMClassifier with its defaults.

Unlike their evaluation, the patient left out is not undersampled: every window of every contact is
classified, as a detector meets a recording. A window is a detection at the time of its largest
deviation from its median (the experts marked the peak), with its P(IED) - thresholded afterwards,
as AiED's.

Two montages: 'ref' (the recording as it is, referenced to the scalp: theirs) and 'car' (each contact
minus the average of all: what step06 would give it). Outputs, in --out: falach_features/ (the
features, read back on a later run) and detections/<sub>_falach_<montage>.tsv, then:

    python benchmarks/ied_falach_model.py    --bids E:/ied_detection/ieeg_ieds_bids --out E:/ied_detection/results
    python benchmarks/ied_falach_evaluate.py --bids E:/ied_detection/ieeg_ieds_bids --out E:/ied_detection/results --detectors janca,aied,falach

Needs lightgbm, antropy and mne-features (pip install mne-features).
"""
import argparse
import os
import time

import antropy as ant
import numpy as np
import pandas as pd
import scipy.stats as sp_stats
from lightgbm import LGBMClassifier
from mne_features.feature_extraction import extract_features

from ied_falach_evaluate import load_subject
from seegma.preprocess.ied import apply_montage

# Their window: 250 samples at 1000 Hz (the rate of every patient of the dataset)
WINDOW_S = 0.25
SFREQ = 1000.0
# The features their model was trained on (final_pipeline.ipynb, feat_to_choose)
FEATURES = ['teager_kaiser_energy_1_std', 'teager_kaiser_energy_2_std', 'chan_ptp', 'ptp_amp', 'hjorth_mobility',
            'hjorth_complexity', 'teager_kaiser_energy_3_std', 'chan_kurt', 'teager_kaiser_energy_5_mean',
            'teager_kaiser_energy_0_std', 'kurtosis', 'teager_kaiser_energy_1_mean', 'teager_kaiser_energy_5_std',
            'samp_entropy']
MONTAGES = ('ref', 'car')
# Windows written with a P(IED) from this one: the thresholds scored start at 0.5
KEEP_P = 0.05
SEED = 42


def channel_features(x, sfreq):
    """The features of every 250 ms window of one channel (as their extract_epochs_features and
    get_subj_data), its first sample and the sample of its largest deviation from its median."""
    x = (x - x.mean()) / x.std()
    w = int(round(WINDOW_S * sfreq))
    starts = np.arange(0, len(x) - 4 * w, w)
    epochs = np.stack([x[i:i + w] for i in starts])
    mobility, complexity = ant.hjorth_params(epochs, axis=1)
    feat = pd.DataFrame({'kurtosis': sp_stats.kurtosis(epochs, axis=1), 'hjorth_mobility': mobility,
                         'hjorth_complexity': complexity, 'ptp_amp': np.ptp(epochs, axis=1),
                         'samp_entropy': np.apply_along_axis(ant.sample_entropy, 1, epochs)})
    tke = extract_features(epochs[:, np.newaxis, :], sfreq, ['teager_kaiser_energy'], return_as_df=True)
    tke.columns = [name[0] + '_' + name[1].replace('ch0_', '') for name in tke.columns]
    feat = pd.concat([feat, tke.reset_index(drop=True)], axis=1)
    feat['chan_ptp'] = np.ptp(x)
    feat['chan_kurt'] = sp_stats.kurtosis(x)
    feat['start'] = starts
    feat['peak'] = starts + np.argmax(np.abs(epochs - np.median(epochs, axis=1, keepdims=True)), axis=1)
    return feat


def subject_features(bids, out, sub, montage):
    """The features of every window of every contact of `sub` on `montage`, with its label (1: an
    annotation of that contact in it) and whether the expert named the contact in this patient;
    computed once, then read back from out/falach_features/."""
    path = os.path.join(out, 'falach_features', f'{sub}_{montage}.pkl')
    if os.path.isfile(path):
        return pd.read_pickle(path)
    data, contacts, sfreq, _line, annotations = load_subject(bids, sub)
    if sfreq != SFREQ:
        raise ValueError(f'{sub}: {sfreq} Hz; the windows of their model are 250 samples at {SFREQ:g} Hz')
    if montage == 'car':
        data, _ = apply_montage(data, contacts, 'car')
    named = {c for chans in annotations['channels'] for c in chans}
    parts = []
    for ch, x in zip(contacts, data):
        feat = channel_features(x, sfreq)
        hits = {int(t // WINDOW_S) for t, chans in zip(annotations['time_s'], annotations['channels'])
                if ch in chans}
        feat['label'] = np.isin(np.arange(len(feat)), list(hits)).astype(int)
        parts.append(feat.assign(subject=sub, channel=ch, named=ch in named))
    table = pd.concat(parts, ignore_index=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_pickle(path)
    return table


def undersample(table, rng):
    """All the windows with a discharge and as many without, drawn at random."""
    pos = np.flatnonzero(table['label'].to_numpy() == 1)
    neg = np.flatnonzero(table['label'].to_numpy() == 0)
    keep = np.concatenate([pos, rng.choice(neg, size=min(len(pos), len(neg)), replace=False)])
    return table.iloc[np.sort(keep)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('--bids', required=True, help='the ieeg_ieds_bids folder of the dataset')
    parser.add_argument('--out', required=True, help='where ied_falach_evaluate.py reads the detections')
    args = parser.parse_args()

    subjects = sorted(d for d in os.listdir(args.bids) if d.startswith('sub-'))
    os.makedirs(os.path.join(args.out, 'detections'), exist_ok=True)
    for montage in MONTAGES:
        start = time.time()
        tables = {sub: subject_features(args.bids, args.out, sub, montage) for sub in subjects}
        print(f'{montage}: features of {sum(len(t) for t in tables.values())} windows ({time.time() - start:.0f} s)')
        for sub in subjects:
            # trained as they trained it: the channels the expert named, in the other patients
            train = pd.concat([t[t['named']] for s, t in tables.items() if s != sub], ignore_index=True)
            train = undersample(train, np.random.default_rng(SEED))
            model = LGBMClassifier(random_state=SEED, verbose=-1)
            model.fit(train[FEATURES], train['label'])
            test = tables[sub]
            p = model.predict_proba(test[FEATURES])[:, 1]
            kept = p >= KEEP_P
            detections = pd.DataFrame({'channel': test['channel'][kept], 'time_s': test['peak'][kept] / SFREQ,
                                       'p_ied': p[kept], 'setting': np.nan})
            detections.sort_values('time_s', kind='stable').to_csv(
                os.path.join(args.out, 'detections', f'{sub}_falach_{montage}.tsv'), sep='\t', index=False)
            print(f'  {sub}: trained on {len(train)} windows, {int((p > 0.5).sum())} of {len(test)} above 0.5')


if __name__ == '__main__':
    main()
