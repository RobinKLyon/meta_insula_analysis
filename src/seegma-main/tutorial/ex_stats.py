"""Hands-on 2 of the sEEGma workshop: which test, which correction, how many patients.

    python tutorial/ex_stats.py [n_patients]

Runs on the synthetic cohort of docs/analysis/tutorial.py: each patient has 16 bipolar channels on
two shafts, 100 trials, half of them "detected"; detected trials carry 1.5 dB more high gamma on
A3-A4, A4-A5 and A5-A6 only. Shaft B carries nothing. About a minute with six patients.

Things to change, one at a time, and rerun:
    - n_patients (the second argument): 4, 6, 10. What happens to p_signflip, p_fdr, p_fwe?
    - ADJACENCY = "none" instead of "shaft": what does the test now claim, channel by channel?
    - CORRECTION = "fwe" instead of "fdr": which regions are "significant"?
"""
import os
import sys
import warnings

import pandas as pd

ADJACENCY = "shaft"      # "shaft": neighbours on a shaft pool their evidence; "none": each channel alone
CORRECTION = "fdr"       # how group_signflip corrects across regions: "fdr" or "fwe"
N_PERMS = 200            # within one patient (200 is enough to see; use 1000+ in a paper)

# zsh does not treat "#" as a comment at the prompt, so drop a pasted trailing comment
args = sys.argv[1:]
args = next((args[:i] for i, a in enumerate(args) if a.startswith("#")), args)
n_patients = int(args[0]) if args else 6
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(repo, "docs", "analysis"))
warnings.filterwarnings("ignore")

from tutorial import HIGH_GAMMA, SFREQ, analyse_subject              # noqa: E402
from seegma.preprocess import suggest_baseline_window                 # noqa: E402
from seegma.stats import (channel_adjacency, channel_table, design_matrix, fdr_bh, group_signflip,  # noqa: E402
                          permutation_cluster_glm, signflip_floor)

baseline = suggest_baseline_window(HIGH_GAMMA[:5], SFREQ, n_trials=300)
patients = [analyse_subject(s, baseline) for s in range(n_patients)]

# 1. Within one patient: detected against missed trials. A difference between trials, so the null
#    shuffles the labels (permutation_cluster_glm), it does not flip signs.
p0 = patients[0]
step = 8                                               # ~64 Hz in time is plenty for clusters
Y = p0["db"][:, :, ::step]
X, names = design_matrix("detected", pd.DataFrame({"detected": p0["detected"]}))
adj = channel_adjacency(p0["ch_names"], mode=ADJACENCY)
res = permutation_cluster_glm(X, Y, "detected", adj, n_perms=N_PERMS, names=names)
print(f"1. patient 0, detected vs missed, adjacency={ADJACENCY!r}, {N_PERMS} permutations")
print(f"   smallest p_fwe possible: {1 / (N_PERMS + 1):.4f}")
print(f"   channels in a significant cluster (p_fwe <= 0.05): "
      f"{[c for c, k in zip(p0['ch_names'], res['significant']) if k]}")
rej, p_fdr = fdr_bh(res["p_fwe_time"])
print(f"   per channel, p_fwe_time then BH across channels: "
      f"{[c for c, k in zip(p0['ch_names'], rej) if k]}\n")

# 2. Across patients: one value per channel (the mean effect 0.05-0.45 s, a window chosen in
#    advance), one model per region, the patient as the unit of the sign flip.
rows = []
for p in patients:
    w = (p["times"] > 0.05) & (p["times"] < 0.45)
    rows.append(channel_table(effects=p["beta"][:, w].mean(axis=1),
                              subjects=[p["subject"]] * len(p["ch_names"]), channels=p["ch_names"],
                              roi=["shaft-A" if c.startswith("A") else "shaft-B" for c in p["ch_names"]]))
out = group_signflip(pd.concat(rows, ignore_index=True), n_perms=2000, seed=0, correction=CORRECTION,
                     wald=True)      # wald: also the mixed model's estimate and p_wald, for question j
cols = ["roi", "n_subjects", "estimate", "p_wald", "p_signflip", "p_signflip_min", "p_fdr", "p_fwe", "significant"]
print(f"2. {n_patients} patients, group_signflip(correction={CORRECTION!r})")
print(out[[c for c in cols if c in out]].to_string(index=False))

# 3. The floor: with n patients, no sign-flip p goes below 2 / 2**n, whatever the effect.
print("\n3. smallest possible p_signflip by number of patients")
for n in (3, 4, 5, 6, 8, 10):
    print(f"   {n:2d} patients: {signflip_floor(n):.4f}")

# 4. The same results as one HTML file to open and keep (seegma.report; interactive with plotly)
from seegma.report import Report                                       # noqa: E402
report = Report(f"Tutorial: detected against missed, {n_patients} patients")
report.add_text(f"{n_patients} patients; patient 0: {N_PERMS} permutations, adjacency {ADJACENCY!r}; "
                f"across patients: 2000 sign flips, correction {CORRECTION!r}, seed 0", "Choices")
report.add_cluster(res, p0["times"][::step], p0["ch_names"], "Patient 0")
report.add_group(out, "Across patients", df=pd.concat(rows, ignore_index=True), ylabel="high gamma (dB)")
path = report.save(os.path.join(repo, "tutorial", "tutorial_report.html"))
print(f"\n4. report written: {path}" + ("" if report.interactive else " (static: pip install plotly for hover and zoom)"))

