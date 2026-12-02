"""From what the preprocessing writes to a contrast over patients, on synthetic data.

    python docs/analysis/from_pipeline.py             # in a temporary folder: about a minute
    python docs/analysis/from_pipeline.py <folder>    # the study is built there once and kept

The first part builds a study of six fake patients and runs the six steps of the preprocessing on
it; the second is the analysis, read step by step in docs/analysis/from_pipeline.md, and only that
part is what a real study needs. Nothing here comes from a patient.

The study is the task study of the tests (tests/pipeline_data.py: ten minutes at 512 Hz, 80 trials
of two interleaved conditions A and B, two shafts of eight contacts, B05 noisy and B07 dead, a
high-gamma burst after each stimulus on A1 and A2), with two things added: a second burst on the
trials of condition A, which is the contrast to find, and an anatomy file that names a region for
each contact, as the localisation writes it.
"""
import glob
import os
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N_PATIENTS = 6
STEPS = ("step01_clean_and_export_edf", "step02_get_and_analyze_triggers", "step03_check_channels_quality",
         "step04_create_bids_dataset", "step05_B_referencing_filtering", "step06_check_epochs_quality")
REGIONS = {"A": "superiortemporal", "B": "precentral"}      # the label of each shaft's contacts...
OTHER = {"A8": "insula"}                                    # ...but one, so that a pair straddles two regions


# ---------------------------------------------------------------------------------------------
# The synthetic study (not part of an analysis)
# ---------------------------------------------------------------------------------------------

def _add_contrast(edf, seed, pipeline_data):
    """A second burst on the trials of condition A (the even ones, as make_behaviour names them), at
    83 Hz: the study's own burst is at 100 Hz, a harmonic of the line frequency, which step05_B notches."""
    import mne

    raw = mne.io.read_raw_edf(edf, preload=True, verbose="error")
    onsets, _ = pipeline_data.trial_times(seed)
    t = raw.times
    carrier = np.sin(2 * np.pi * 83 * t)
    scale = 0.3 * np.random.default_rng(100 + seed).uniform(0.7, 1.3)    # patients differ
    for k, onset in enumerate(onsets):
        if k % 2 == 0:
            window = np.exp(-0.5 * ((t - onset - 0.3) / 0.1) ** 2)
            for ch, amp in pipeline_data.RESPONSIVE.items():
                raw._data[raw.ch_names.index(ch)] += scale * amp * window * carrier
    mne.export.export_raw(edf, raw, fmt="edf", overwrite=True, verbose="error")


def _write_anatomy(path, k):
    """Contact, MNI and DKT, as an anatomy file of seegma's localisation holds them."""
    rows = ["Contact,MNI,DKT"]
    for e, (shaft, region) in enumerate(REGIONS.items()):
        for i in range(1, 9):
            x, y, z = -62.0 + 3.5 * i + k, -20.0 + 22 * e, 8.0 + 2 * k
            rows.append(f'{shaft}{i:02d},"[{x:.1f}, {y:.1f}, {z:.1f}]",{OTHER.get(f"{shaft}{i}", region)}')
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")


def build_study(root, n_patients=N_PATIENTS):
    """The study under `root` (data/, cfg/, out/), its six steps run. Returns its cfg.py."""
    sys.path.insert(0, os.path.join(REPO, "tests"))
    import pipeline_data

    cfg_dir = pipeline_data.make_study(root, seed=0, task=True)           # patient 1, the table, cfg.py
    data = os.path.join(root, "data")
    ids = [pipeline_data.SUBJECT] + [f"GRE_FAKE{k}" for k in range(1, n_patients)]
    with open(os.path.join(data, "preproc_table.csv"), "a") as table:
        for k, chu_id in enumerate(ids):
            session = os.path.join(data, chu_id, "ses-01")
            if k:
                os.makedirs(session)
                pipeline_data.make_recording(os.path.join(session, "task.edf"), seed=k, task=True)
                pipeline_data.make_behaviour(os.path.join(session, "task_behaviour.csv"), seed=k)
                table.write(f"{chu_id},{k + 1},1,task.edf,{chu_id}_anat.csv,task_behaviour.csv,n/a,40,F,R,\n")
            _add_contrast(os.path.join(session, "task.edf"), k, pipeline_data)
            _write_anatomy(os.path.join(data, chu_id, f"{chu_id}_anat.csv"), k)
    cfg = os.path.join(cfg_dir, "cfg.py")
    env = dict(os.environ, MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    env.pop("SEEGMA_CFG", None)
    for step in STEPS:
        print(f"  {step} ...", flush=True)
        done = subprocess.run([sys.executable, os.path.join(REPO, "preprocessing", step + ".py"), "--config", cfg],
                              env=env, cwd=root, capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"{step} failed:\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}")
    return cfg


# ---------------------------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------------------------

def contact_key(name):
    """'A01' -> 'A1': the contact as `parse_bipolar` and `bipolar_midpoints` name it (None for a
    name that is no contact of a shaft: a scalp channel)."""
    match = re.fullmatch(r"([A-Za-z]+'?)(\d+)", str(name))
    return f"{match.group(1)}{int(match.group(2))}" if match else None


def channel_anatomy(ch_names, anat_path, electrodes_tsv):
    """(region of each bipolar channel, its MNI coordinates). A channel is given a region when its
    two contacts carry the same label, 'n/a' otherwise; its position is the midpoint of the two."""
    from seegma.io.tables import read_anat_table
    from seegma.stats.adjacency import parse_bipolar
    from seegma.viz import bipolar_midpoints

    anat = read_anat_table(anat_path)                                  # Contact, MNI, DKT ...
    label = {contact_key(c): r for c, r in zip(anat["Contact"], anat["DKT"])}
    positions = pd.read_csv(electrodes_tsv, sep="\t")                  # written by step04, in mm
    coords = {contact_key(n): xyz for n, *xyz in positions[["name", "x", "y", "z"]].itertuples(index=False)}
    roi = []
    for ch in ch_names:
        shaft, low, high = parse_bipolar(ch)
        a, b = label.get(f"{shaft}{low}"), label.get(f"{shaft}{high}")
        roi.append(a if a is not None and a == b else "n/a")
    return np.array(roi), bipolar_midpoints(ch_names, coords)


def analyse(root):
    from seegma.io import load_epochs
    from seegma.stats import channel_table, design_matrix, group_signflip, ols_tvals

    data, bids = os.path.join(root, "data"), os.path.join(root, "out", "smoke_bids")
    patients = pd.read_csv(os.path.join(data, "preproc_table.csv"))
    window = (0.1, 0.5)                    # s: the window of the group stage, written in the plan

    rows, first = [], True
    for chu_id, number, anat_file in patients[["CHU_ID", "patient_number", "anat_file"]].itertuples(index=False):
        sub = f"sub-{number:02d}"
        # <dest_dir>/<study>_bids/derivatives/<pipeline>/sub-XX/ses-XX/ieeg/<run>_epochs_<trig_epochs>
        stem = os.path.join(bids, "derivatives", "ieeg_preproc", sub, "ses-01", "ieeg",
                            f"{sub}_ses-01_task-smoketask_acq-seeg_run-01_epochs_stim")

        # 1. the epochs step06 kept, of the last set of step05_B, and which they are
        epochs, found = load_epochs(stem, "band-70-110Hz_db", verbose="error")
        db, times = epochs.get_data(), epochs.times           # (n_trials, n_channels, n_times), dB

        # 2. the trial table: the metadata step05_B wrote with the epochs, one row per trial kept
        trials = epochs.metadata
        trials = trials.assign(a_minus_b=np.where(trials["condition"] == "A", 0.5, -0.5))
        X, names = design_matrix("a_minus_b", trials)
        beta, _, _ = ols_tvals(X, db)                          # (n_predictors, n_channels, n_times)
        in_window = (times >= window[0]) & (times <= window[1])
        effect = beta[names.index("a_minus_b")][:, in_window].mean(axis=1)     # one number per channel

        # 3. the region and the position of each channel
        electrodes, = glob.glob(os.path.join(bids, sub, "ses-01", "ieeg", "*_electrodes.tsv"))
        roi, mni = channel_anatomy(epochs.ch_names, os.path.join(data, chu_id, anat_file), electrodes)

        # 4. one row per channel, the patient as the group
        rows.append(channel_table(effect, [sub] * len(effect), epochs.ch_names, roi=roi,
                                  x=mni[:, 0], y=mni[:, 1], z=mni[:, 2]))
        if first:
            print(f"{sub}: {os.path.basename(found.path)}")
            print(f"  set {found.set}, decision {found.decision}; {db.shape[0]} trials kept of "
                  f"{len(pd.read_csv(stem + '-' + found.set + '_bad_epochs-' + found.decision + '.tsv', sep=chr(9)))}, "
                  f"{db.shape[1]} channels, {db.shape[2]} samples at {epochs.info['sfreq']:g} Hz")
            print(f"  metadata: {list(epochs.metadata.columns)}")
            print(pd.DataFrame({"channel": epochs.ch_names, "roi": roi, "x": mni[:, 0], "y": mni[:, 1],
                                "z": mni[:, 2], "effect": effect.round(2)}).to_string(index=False))
            first = False

    table = pd.concat(rows, ignore_index=True)
    print(f"\nchannel table: {len(table)} rows, columns {list(table.columns)}")
    print(table.groupby("roi").agg(n_channels=("effect", "size"), n_subjects=("subject", "nunique"),
                                   mean_effect=("effect", "mean")).round(3).to_string())

    # 5. the group test, on the regions declared in the plan
    declared = table[table["roi"].isin(["superiortemporal", "precentral"])]
    out = group_signflip(declared, n_perms=5000, seed=0)
    print("\n" + out[["roi", "n_channels", "n_subjects", "estimate_signflip", "p_signflip", "p_signflip_min",
                      "p_fdr", "p_fwe", "significant"]].round(4).to_string(index=False))
    return table, out


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    keep = len(sys.argv) > 1
    root = os.path.abspath(os.path.expanduser(sys.argv[1])) if keep else tempfile.mkdtemp(prefix="seegma_from_pipeline_")
    if not os.path.isdir(os.path.join(root, "out", "smoke_bids", "derivatives")):
        print(f"building the synthetic study in {root} (six fake patients, the six steps):")
        build_study(root)
    analyse(root)
    if not keep:
        import shutil
        shutil.rmtree(root)
