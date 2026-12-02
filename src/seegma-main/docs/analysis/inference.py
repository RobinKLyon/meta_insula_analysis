"""
Which p-value, which correction: the numbers quoted in inference.md, on the tutorial's cohort.

Runs anywhere, needs no data (the first part takes seconds, the decoding part about a minute, the
last part, 400 cluster tests, about six minutes):

    python docs/analysis/inference.py

Six simulated patients; on shaft A three contacts respond on detected trials, shaft B never does
(tutorial.py). Output is deterministic.
"""

import warnings

import numpy as np
import pandas as pd
from tutorial import HIGH_GAMMA, SFREQ, analyse_subject

from seegma.preprocess import suggest_baseline_window
from seegma.stats import (channel_adjacency, channel_table, fdr_bh, group_signflip,
                          permutation_cluster_1samp, prevalence_inference, signflip_floor)

warnings.filterwarnings("ignore")


def main():
    win = suggest_baseline_window(HIGH_GAMMA[:5], SFREQ, n_trials=300)
    subjects = [analyse_subject(s, win) for s in range(6)]

    print("1. Per patient and shaft: the cluster test run on that shaft's channels, its smallest p_fwe, "
          "and the statistic (largest cluster mass) with its permutation null")
    rows, observed, nulls = [], {"A": [], "B": []}, {"A": [], "B": []}
    for s in subjects:
        contrast = (s["db"] * s["detected"][:, None, None] * 2)[:, :, ::8]
        row = {"subject": s["subject"]}
        for shaft in ("A", "B"):
            idx = [i for i, c in enumerate(s["ch_names"]) if c.startswith(shaft)]
            names = [s["ch_names"][i] for i in idx]
            res = permutation_cluster_1samp(contrast[:, idx], channel_adjacency(names), n_perms=200,
                                            seed=0)
            row[f"p_fwe_{shaft}"] = res["p_fwe"].min()
            observed[shaft].append(res["observed"].max())
            nulls[shaft].append(res["null"].max(axis=1))
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n2. In how many patients, and what that supports (prevalence_inference, 10**6 draws)")
    for shaft in ("A", "B"):
        for gamma0 in (0.0, 0.5):
            r = prevalence_inference(np.array(observed[shaft]), np.array(nulls[shaft]), gamma0=gamma0,
                                     n_draws=10 ** 6, seed=0)
            print(f"  shaft {shaft}, H0: prevalence <= {gamma0:.1f}: p = {r['p_prev'][0]:.4f}, "
                  f"lower bound of the prevalence = {r['prevalence_lower'][0]:.2f} "
                  f"(at most {r['prevalence_max']:.2f} with this many draws)")

    print("\n3. The mean of the population, per shaft, corrected across the two shafts")
    rows = []
    for s in subjects:
        w = (s["times"] > 0.05) & (s["times"] < 0.45)
        rows.append(channel_table(effects=s["beta"][:, w].mean(axis=1),
                                  subjects=[s["subject"]] * len(s["ch_names"]),
                                  channels=s["ch_names"],
                                  roi=["A" if c.startswith("A") else "B" for c in s["ch_names"]]))
    tab = pd.concat(rows, ignore_index=True)
    fdr = group_signflip(tab, n_perms=2000, seed=0, correction="fdr")
    fwe = group_signflip(tab, n_perms=2000, seed=0, correction="fwe")
    both = fdr[["roi", "p_signflip", "p_fdr", "p_fwe"]].assign(significant_fdr=fdr["significant"],
                                                                significant_fwe=fwe["significant"])
    print(both.to_string(index=False))

    print("\n4. The best p a region can get: its floor, and what Benjamini-Hochberg does to it")
    print("  subjects   floor   best p_fdr with 2 / 5 / 10 regions   (p_fwe keeps the floor)")
    for n in (4, 6, 8, 10):
        f = signflip_floor(n)
        print(f"  {n:8d}  {f:6.4f}   " + " / ".join(f"{min(1, m * f):.4f}" for m in (2, 5, 10)))

    print("\n5. A decoding time course, five patients, each with a null of their own "
          "(detected against missed on shaft A)")
    from seegma.decoding import time_resolved_auc, time_resolved_auc_null
    from seegma.stats import permutation_cluster_nulls

    obs, nulls = [], []
    for s in subjects[:5]:
        idx = [i for i, c in enumerate(s["ch_names"]) if c.startswith("A")]
        ep = s["db"][:, idx][:, :, ::64]
        times, y = s["times"][::64], (s["detected"] > 0).astype(int)
        obs.append(time_resolved_auc(ep, times, y, n_splits=4)[0])
        nulls.append(time_resolved_auc_null(ep, times, y, n_perms=100, n_splits=4))
    res = permutation_cluster_nulls(np.array(obs), np.array(nulls), n_draws=500, seed=0)
    print(f"  time (s):       {np.round(times, 2).tolist()}")
    print(f"  mean AUC:       {np.round(np.mean(obs, axis=0), 2).tolist()}")
    print(f"  mean null AUC:  {np.round(np.mean(nulls, axis=(0, 1)), 2).tolist()}")
    print(f"  z:              {np.round(res['zmap'][0], 1).tolist()}")
    print(f"  p_fwe = {res['p_fwe'][0]:.3f}  (significant: {bool(res['significant'][0])})")

    adjacency_leak()


def adjacency_leak(n_sims=200, n_trials=40, n_times=60, planted=3):
    """p_fwe_time read channel by channel, with and without the adjacency of the shaft: an effect
    planted on one channel of a shaft of eight, and how often each channel passes at 0.05, alone and
    after Benjamini-Hochberg across the channels. With the adjacency, a channel's p_fwe_time is the
    largest cluster mass touching it, the neighbours' clusters included (inference.md, "Within one
    patient")."""
    print(f"\n6. A one-channel effect on a shaft of eight: the share of {n_sims} simulations in which a "
          f"channel passes p_fwe_time <= 0.05 (then BH across channels)")
    rng = np.random.default_rng(0)
    names = [f"A{i}-A{i + 1}" for i in range(1, 9)]
    shaft = channel_adjacency(names, mode="shaft")
    counts = {m: dict.fromkeys(("self", "neigh", "far", "self_bh", "neigh_bh", "far_bh"), 0)
              for m in ("shaft", "none")}
    neighbours, far = [planted - 1, planted + 1], [0, 6, 7]
    for s in range(n_sims):
        x = rng.standard_normal((n_trials, len(names), n_times))
        x = np.apply_along_axis(lambda v: np.convolve(v, np.ones(5) / 5, "same"), 2, x)   # smooth in time
        x[:, planted, 20:40] += 0.35                     # the effect: one channel, 20 samples
        for mode, adj in (("shaft", shaft), ("none", None)):
            p = np.asarray(permutation_cluster_1samp(x, adj, n_perms=200, seed=s)["p_fwe_time"])
            bh = np.asarray(fdr_bh(p)[0])
            c = counts[mode]
            c["self"] += p[planted] <= 0.05
            c["neigh"] += (p[neighbours] <= 0.05).any()
            c["far"] += (p[far] <= 0.05).any()
            c["self_bh"] += bh[planted]
            c["neigh_bh"] += bh[neighbours].any()
            c["far_bh"] += bh[far].any()
    print("  adjacency   the channel   a neighbour (either)   a far channel (any of 3)")
    for mode, c in counts.items():
        print(f"  {mode:9s}   {c['self'] / n_sims:5.3f} ({c['self_bh'] / n_sims:.3f})   "
              f"{c['neigh'] / n_sims:5.3f} ({c['neigh_bh'] / n_sims:.3f})          "
              f"{c['far'] / n_sims:5.3f} ({c['far_bh'] / n_sims:.3f})")


if __name__ == "__main__":
    main()
