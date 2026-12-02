"""
Which correction of group_signflip is the less strict, "fwe" or "fdr"? A simulation.

Runs anywhere, needs no data, takes several tens of minutes (the rows of 6 and 8 patients were
run to the end on 2026-10-12, those of 12 patients were not):

    python docs/analysis/corrections.py

The numbers quoted in inference.md ("Where seegma is stricter or looser than you may expect") and in
the docstring of group_signflip are this script's output (deterministic). Each data set has 6, 8 or
12 patients with six channels in each of 3 or 5 regions; some regions carry an effect of 0.9 (the
patients' own effects spread around it with an SD of 0.5, the channels with an SD of 1). For each
correction it prints the share of the regions with an effect called at 0.05 (power), and the share
of data sets where a region without an effect is called (any false positive).
"""

import warnings

import numpy as np

from seegma.stats import channel_table, group_signflip

warnings.filterwarnings("ignore")

N_SETS = 200
EFFECT = 0.9


def table(rng, n_patients, n_regions, n_effects, n_channels=6):
    """One row per channel: the first `n_effects` regions carry the effect."""
    effects, subjects, channels, roi = [], [], [], []
    for k in range(n_regions):
        for i in range(n_patients):
            mean = rng.normal(EFFECT if k < n_effects else 0.0, 0.5)
            effects += list(mean + rng.normal(0, 1.0, n_channels))
            subjects += [f"s{i}"] * n_channels
            channels += [f"r{k}s{i}c{j}" for j in range(n_channels)]
            roi += [f"roi{k}"] * n_channels
    return channel_table(np.array(effects), subjects, channels, roi=roi)


def main():
    print("patients ROIs with_effect | power fdr fwe | any false positive fdr fwe | reps", flush=True)
    for n_patients in (6, 8, 12):
        for n_regions, n_effects in ((3, 1), (5, 1), (5, 3), (5, 5), (5, 0)):
            rng = np.random.default_rng(100 * n_patients + 10 * n_regions + n_effects)
            hits = {"fdr": 0, "fwe": 0}
            false_positive = {"fdr": 0, "fwe": 0}
            for i in range(N_SETS):
                out = group_signflip(table(rng, n_patients, n_regions, n_effects), n_perms=1000, seed=i)
                with_effect = out["roi"].str[3:].astype(int).to_numpy() < n_effects
                for name in ("fdr", "fwe"):
                    called = (out["p_" + name] <= 0.05).to_numpy()
                    hits[name] += called[with_effect].sum()
                    false_positive[name] += bool(called[~with_effect].any())
            power = {name: f"{hits[name] / (N_SETS * n_effects):.2f}" if n_effects else " -  " for name in hits}
            print(f"{n_patients:8d} {n_regions:4d} {n_effects:11d} | {power['fdr']} {power['fwe']} | "
                  f"{false_positive['fdr'] / N_SETS:.3f} {false_positive['fwe'] / N_SETS:.3f} | {N_SETS}",
                  flush=True)


if __name__ == "__main__":
    main()
