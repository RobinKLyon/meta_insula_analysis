"""Hands-on 1, part 3: the same epochs under three baselines (step05_B with baseline_mode = ['db', 'log', 'pct']).

    python tutorial/ex_baselines.py <folder of the workshop study>      # e.g. ~/seegma_ws

Prints, for a responsive channel and a quiet one, the mean before the stimulus (the baseline window)
and 0.1-0.5 s after it, in each mode's own unit. Each run of step05_B writes a numbered set of epochs:
this reads the last one, and says which.
"""
import glob
import os
import re
import sys

import mne
from seegma.io import find_epochs

if len(sys.argv) != 2:
    sys.exit(__doc__)
root = os.path.abspath(os.path.expanduser(sys.argv[1]))
ieeg = os.path.join(root, "out", "*_bids", "derivatives", "ieeg_preproc", "sub-01", "ses-01", "ieeg")
raw = sorted(glob.glob(os.path.join(ieeg, "*-[0-9][0-9]_raw-epo.fif")))
if not raw:
    sys.exit("no epochs of step05_B: run it first")
stem = re.sub(r"-\d+_raw-epo\.fif$", "", raw[0])           # <run>_epochs_<trig>, without a set number
print(f"{'mode':5s} {'channel':8s} {'baseline':>9s} {'0.1-0.5 s':>10s}   unit, 'no change'")
for mode, unit in (("db", "dB, 0"), ("pct", "%, 0"), ("log", "dB, no reference")):
    try:
        found = find_epochs(stem, f"band-70-110Hz_{mode}", clean=False)
    except FileNotFoundError:
        sys.exit(f"no {mode} epochs: set baseline_mode = ['db', 'log', 'pct'] in cfg.py and rerun step05_B")
    ep = mne.read_epochs(found.path, verbose="error")
    for ch in ("A01-A02", "B02-B03"):
        x = ep.copy().pick([ch]).get_data()[:, 0]
        t = ep.times
        base = x[:, (t >= -0.5) & (t < -0.05)].mean()
        post = x[:, (t >= 0.1) & (t < 0.5)].mean()
        print(f"{mode:5s} {ch:8s} {base:9.2f} {post:10.2f}   {unit}")
print(f"epochs: set {found.set} of step05_B (the last; find_epochs(..., epochs_set=1) reads the first)")
