"""1. Discover PBLT recordings and verify usable adjacent SEEG contacts."""

from dataclasses import dataclass
import json
from pathlib import Path

import mne
import pandas as pd

from .common import write_table
from src.bids_geometry import channel_table, patient_key, previous_contact, run_paths, seeg_contacts


@dataclass
class Run:
    subject: str
    path: Path
    fs: int
    n_samples: int
    contacts: dict
    pairs: dict
    sources: list

    @property
    def key(self):
        return self.path.stem.removesuffix("_ieeg")

    def input(self, suffix):
        return self.path.with_name(f"{self.key}_{suffix}")

    def output(self, root, bids, suffix):
        return root / self.path.parent.relative_to(bids) / f"{self.key}_{suffix}"


def open_raw(path):
    return mne.io.read_raw(path, preload=False, verbose="ERROR")


def discover(config, root):
    bids = config["paths"]["bids"]
    requested = {patient_key(subject) for subject in config["subjects"]}
    recordings = run_paths(bids, config["task"])
    missing = requested - {patient_key(subject) for subject in recordings}
    if missing:
        raise ValueError(f"Requested subjects missing from BIDS: {sorted(missing)}")
    runs, audit = [], []
    for subject, paths in sorted(recordings.items()):
        if requested and patient_key(subject) not in requested:
            continue
        for path in paths:
            contacts = seeg_contacts(channel_table(path))
            with open_raw(path) as raw:
                fs = raw.info["sfreq"]
                if fs <= 0 or fs != int(fs):
                    raise ValueError(f"Unsupported sampling frequency {fs:g} Hz in {path}")
                present = set(raw.ch_names) - set(raw.info["bads"])
                absent = set(contacts.values()) - set(raw.ch_names)
                if absent:
                    raise ValueError(f"BIDS SEEG channels missing from {path.name}: {sorted(absent)}")
                contacts = {key: name for key, name in contacts.items() if name in present}
                n_samples = raw.n_times
                sources = [path, *[Path(item) for item in raw.filenames if item]]
            sidecar = path.with_suffix(".json")
            if sidecar.is_file():
                meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
                if float(meta.get("SamplingFrequency", fs)) != fs:
                    raise ValueError(f"Signal and BIDS sampling frequencies differ in {path}")
                sources.append(sidecar)
            pairs = {}
            for positive in sorted(contacts):
                negative = previous_contact(positive)
                if negative in contacts:
                    pairs[f"{subject}:{positive}-{negative}"] = (positive, negative)
            run = Run(subject, path, int(fs), n_samples, contacts, pairs, sorted(set(sources)))
            runs.append(run)
            audit.append(dict(participant_id=subject, recording=run.key, sampling_frequency=fs,
                              samples=n_samples, seeg_contacts=len(contacts), bipolar_pairs=len(pairs)))
    if not runs:
        raise ValueError(f"No iEEG recordings for task {config['task']} in {bids}")
    write_table(root / "recordings.tsv", pd.DataFrame(audit))
    print(f"BIDS: {len({run.subject for run in runs})} participants, {len(runs)} runs", flush=True)
    return runs
