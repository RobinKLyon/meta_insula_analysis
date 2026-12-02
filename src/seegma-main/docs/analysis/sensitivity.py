"""
What each sensitivity tool gains, and what it costs, on simulated data where the truth is known.

Runs anywhere, needs no data, takes several minutes:

    python docs/analysis/sensitivity.py

The numbers quoted in sensitivity.md and baselines.md are this script's output (deterministic). These
are simulations: they show that a tool keeps its error rate and how much it gains in one situation
built to resemble a small sEEG study. They do not show the gain on your data; for that, inject a
known effect into your own recordings (injection.md) and compare.
"""

import warnings

import numpy as np
import pandas as pd

from seegma.preprocess import baseline_level, baseline_normalise
from seegma.stats import (permutation_cluster_1samp, permutation_cluster_glm, permutation_cluster_nulls,
                          prevalence_inference, responsive_channels, signflip_fwe, ols_tvals)

warnings.filterwarnings("ignore")


def rate(x):
    return f"{np.mean(x):.2f}"


# --------------------------------------------------------------------------- 1. baseline
def baselines(reps=2000, seed=0):
    """A between-condition contrast of the post-stimulus level, 40 trials, a 1.5 dB effect.

    Each trial: an envelope (Rayleigh: the envelope of noise) with `k` independent samples in the
    baseline window and 8 after onset, plus a slow drift of the channel's level across trials (a
    random walk in dB). Conditions interleaved at random, or in two blocks (first half, second half).
    """
    rng = np.random.default_rng(seed)
    print("1. Baseline: power at 1.5 dB / false-positive rate (alpha 0.05), 40 trials, "
          f"{reps} simulations each")
    print("   db: each trial's own baseline subtracted;  log + covariate: nothing subtracted, the "
          "baseline level in the model;  log: no baseline at all;\n"
          "   shrunk (not in seegma): the trial's baseline blended with that of its 10 neighbours, "
          "the blend chosen per channel blind to the labels")
    n, k_post = 40, 8
    for design in ("interleaved", "blocks"):
        for k_base in (4, 16):
            for drift in (0.0, 1.0):
                n_t = k_base + k_post
                times = np.r_[np.linspace(-0.5, -0.1, k_base), np.linspace(0.05, 0.4, k_post)]
                post = times > 0
                tally = {v: [[], []] for v in ("db", "log + covariate", "log", "shrunk")}
                for effect, slot in ((1.5, 0), (0.0, 1)):
                    for _ in range(reps):
                        cond = np.repeat([-0.5, 0.5], n // 2)
                        if design == "interleaved":
                            cond = rng.permutation(cond)
                        level = np.cumsum(rng.normal(0, drift, n)) if drift else np.zeros(n)
                        gain = 10 ** ((level[:, None] + effect * (cond[:, None] > 0) * post) / 20)
                        env = rng.rayleigh(1.0, (n, 1, n_t)) * gain[:, None, :]
                        X = np.column_stack([np.ones(n), cond])
                        db = baseline_normalise(env, times, (-0.5, -0.1), "db")[:, :, post].mean(2, keepdims=True)
                        log = baseline_normalise(env, times, (-0.5, -0.1), "log")[:, :, post].mean(2, keepdims=True)
                        base = baseline_level(env, times, (-0.5, -0.1))
                        local = np.array([np.delete(base[max(0, i - 5):i + 6, 0], min(i, 5)).mean()
                                          for i in range(n)])[:, None]
                        lam = np.linspace(0, 1, 11)
                        lam = lam[np.argmin([np.var(log[:, 0, 0] - (l * base[:, 0] + (1 - l) * local[:, 0]))
                                             for l in lam])]
                        shrunk = log - (lam * base + (1 - lam) * local)[:, :, None]
                        for v, (Y, cov) in {"db": (db, None), "log + covariate": (log, base),
                                            "log": (log, None), "shrunk": (shrunk, None)}.items():
                            p = ols_tvals(X, Y, use_t=True, covariate=cov)[2][1, 0, 0]
                            tally[v][slot].append(p <= 0.05)
                print(f"   {design:11s} baseline of {k_base:2d} samples, drift {drift} dB/trial:  " +
                      ";  ".join(f"{v} {rate(a)} / {rate(b)}" for v, (a, b) in tally.items()))


# --------------------------------------------------------------------------- 2. few patients
def existence(reps=100, seed=1):
    """Five patients, 60 trials each, a response of 0.35 SD over 8 of 20 time points in every patient.

    The sign flip of the patients' means cannot go below 2 / 2**5 = 0.0625. A group test built on each
    patient's own trial-level null (permutation_cluster_nulls; prevalence_inference with gamma0 = 0)
    has no such floor, but answers a different question: does the effect exist, not is the mean of
    the population different from zero."""
    rng = np.random.default_rng(seed)
    n_pat, n_tr, n_t = 5, 60, 20
    print(f"\n2. Existence with {n_pat} patients: rejection rate at 0.05 with an effect / without "
          f"({reps} simulations)")
    out = {"sign flip of patient means": [[], []], "permutation_cluster_nulls": [[], []],
           "prevalence_inference, gamma0 = 0": [[], []]}
    flips = np.array(np.meshgrid(*[[-1, 1]] * n_pat)).reshape(n_pat, -1).T     # all 32 patterns
    for effect, slot in ((0.35, 0), (0.0, 1)):
        for _ in range(reps):
            obs, null = [], []
            for _ in range(n_pat):
                y = rng.normal(size=(n_tr, n_t))
                y[:, 6:14] += effect
                s = rng.choice([-1.0, 1.0], size=(200, n_tr, 1))
                t = lambda z: z.mean(-2) / (z.std(-2, ddof=1) / np.sqrt(n_tr))
                obs.append(t(y))
                null.append(t(s * y[None]))
            obs, null = np.array(obs), np.array(null)
            means = obs[:, 6:14].mean(1)                  # each patient's window mean, as a group stage would
            p_flip = np.mean(np.abs((flips * means).mean(1)) >= abs(means.mean()) - 1e-12)
            out["sign flip of patient means"][slot].append(p_flip <= 0.05)
            res = permutation_cluster_nulls(obs, null, n_draws=300, seed=0)
            out["permutation_cluster_nulls"][slot].append(res["p_fwe"][0] <= 0.05)
            pr = prevalence_inference(np.abs(obs).max(1), np.abs(null).max(2), gamma0=0.0, n_draws=2000)
            out["prevalence_inference, gamma0 = 0"][slot].append(pr["p_exist"][0] <= 0.05)
    for v, (a, b) in out.items():
        print(f"   {v:34s} {rate(a)} / {rate(b)}")


# --------------------------------------------------------------------------- 3. precision weights
def weights(reps=1000, seed=2):
    """Eight patients x 10 channels per region. Half the channels are well estimated (se 0.2: many
    trials), half poorly (se 1.0). The true effect is 0.15 in every channel, or varies between
    channels around 0.15 (SD 0.3)."""
    rng = np.random.default_rng(seed)
    print(f"\n3. Precision weights in the group stage: power / false-positive rate ({reps} simulations)")
    subjects = np.repeat([f"s{k}" for k in range(8)], 10)
    for tau in (0.0, 0.3):
        out = {"unweighted": [[], []], "1/se^2": [[], []], "1/(se^2 + median se^2)": [[], []]}
        for effect, slot in ((0.15, 0), (0.0, 1)):
            for _ in range(reps):
                se = rng.choice([0.2, 1.0], size=80)
                y = effect + rng.normal(0, tau, 80) * (effect > 0) + rng.normal(0, se)
                ws = {"unweighted": np.ones(80), "1/se^2": 1 / se ** 2,
                      "1/(se^2 + median se^2)": 1 / (se ** 2 + np.median(se ** 2))}
                for v, w in ws.items():
                    p = signflip_fwe({"R": (subjects, y, np.zeros(80), w)}, n_perms=256)["R"][1]
                    out[v][slot].append(p <= 0.05)
        label = "same true effect in every channel" if tau == 0 else "true effects vary (SD 0.3)"
        print(f"   {label:34s} " + ";  ".join(f"{v} {rate(a)} / {rate(b)}" for v, (a, b) in out.items()))


# --------------------------------------------------------------------------- 4. variance regularisation
def regularisation(reps=60, seed=3):
    """Group stage: six patients, 10 channels x 30 time points tested, each point with its own noise
    level (0.3 to 2), a response of 1.2 noise SD on 3 channels x 10 time points."""
    rng = np.random.default_rng(seed)
    print(f"\n4. Variance regularisation (sigma) of the cluster t, 6 patients: power (planted channels "
          f"found) / false-positive rate ({reps} simulations)")
    out = {s: [[], []] for s in (0.0, 1e-3, 1e-2, 1e-1)}
    for effect, slot in ((1.2, 0), (0.0, 1)):
        for r in range(reps):
            scale = rng.uniform(0.3, 2.0, size=(1, 10, 30))
            x = rng.normal(size=(6, 10, 30)) * scale
            x[:, :3, 10:20] += effect * scale[:, :3, 10:20]
            for s in out:
                res = permutation_cluster_1samp(x, None, n_perms=100, seed=r, sigma=s)
                out[s][slot].append(res["significant"][:3].mean() if effect else res["p_fwe"].min() <= 0.05)
    print("   " + ";  ".join(f"sigma {s:g}: {rate(a)} / {rate(b)}" for s, (a, b) in out.items()))


# --------------------------------------------------------------------------- 5. localiser
def localiser(reps=40, seed=4):
    """One patient, 80 trials (40 hits, 40 misses), 40 channels x 20 time points. Five channels respond
    to every trial (0.6 SD); on three of them hits respond 0.5 SD more than misses."""
    rng = np.random.default_rng(seed)
    print(f"\n5. Localiser, then the contrast on the selected channels: share of the 3 contrast channels "
          f"found / false-positive rate ({reps} simulations)")
    hit = np.repeat([-0.5, 0.5], 40)
    X = np.column_stack([np.ones(80), hit])
    out = {"all 40 channels": [[], []], "localiser-selected": [[], []]}
    n_sel = []
    for effect, slot in ((0.5, 0), (0.0, 1)):
        for r in range(reps):
            Y = rng.normal(size=(80, 40, 20))
            Y[:, :5, 6:14] += 0.6
            Y[:, :3, 6:14] += effect * hit[:, None, None]
            full = permutation_cluster_glm(X, Y, 1, n_perms=100, seed=r)
            mask, _ = responsive_channels(Y, n_perms=1000, seed=r)     # BH over 40 channels needs it
            n_sel.append(mask.sum())
            found = np.zeros(40, bool)
            if mask.any():
                found[mask] = permutation_cluster_glm(X, Y[:, mask], 1, n_perms=100, seed=r)["significant"]
            if effect:
                out["all 40 channels"][0].append(full["significant"][:3].mean())
                out["localiser-selected"][0].append(found[:3].mean())
            else:
                out["all 40 channels"][1].append(full["p_fwe"].min() <= 0.05)
                out["localiser-selected"][1].append(found.any())
    print("   " + ";  ".join(f"{v} {rate(a)} / {rate(b)}" for v, (a, b) in out.items()) +
          f"   (channels selected: median {int(np.median(n_sel))})")


# --------------------------------------------------------------------------- 6. the lab's block design
def _block_trial(rng, n, times, level, effect, cond, antic=0.0):
    post, pre = times > 0, times < 0
    shift = level[:, None] + effect * (cond[:, None] > 0) * post + antic * (cond[:, None] > 0) * pre
    env = rng.rayleigh(1.0, (n, 1, times.size)) * 10 ** (shift[:, None, :] / 20)
    db = baseline_normalise(env, times, (-0.5, -0.1), "db")[:, :, post].mean(2, keepdims=True)
    log = baseline_normalise(env, times, (-0.5, -0.1), "log")[:, :, post].mean(2, keepdims=True)
    return db, log, baseline_level(env, times, (-0.5, -0.1))


def block_design(reps=500, seed=5):
    """The usual design of the lab: 252 trials in 6 blocks of 42, a 0.75 dB effect, a slow drift (random
    walk in dB per trial) and a level shift between blocks (sd 1 dB). The contrast is either between
    conditions shuffled within each block, between conditions alternating in runs of 10 trials, or
    between two types of block (alternating), with or without a pre-stimulus level raised by 1 dB in
    one type (anticipation)."""
    rng = np.random.default_rng(seed)
    n, nb, eff = 252, 6, 0.75
    times = np.r_[np.linspace(-0.5, -0.1, 4), np.linspace(0.05, 0.4, 8)]
    block = np.repeat(np.arange(nb), n // nb)
    dummies = (block[:, None] == np.arange(1, nb)[None, :]).astype(float)
    print(f"\n6. The lab's block design ({n} trials, {nb} blocks, {eff} dB): power / false-positive rate, "
          f"{reps} simulations each")
    designs = [("within blocks", 0.1, 0.0), ("within blocks", 0.3, 0.0), ("runs of 10 trials", 0.3, 0.0),
               ("between block types", 0.1, 0.0), ("between block types, anticipation", 0.1, 1.0)]
    for design, drift, antic in designs:
        tally = {v: [[], []] for v in ("db", "log + covariate", "log + covariate + block")}
        for effect, slot in ((eff, 0), (0.0, 1)):
            for _ in range(reps):
                if design == "within blocks":
                    cond = np.concatenate([rng.permutation(np.repeat([-0.5, 0.5], n // nb // 2))
                                           for _ in range(nb)])
                elif design == "runs of 10 trials":
                    cond = np.resize(np.repeat([-0.5, 0.5], 10), n) * rng.choice([-1, 1])
                else:
                    cond = np.where(block % 2 == 0, -0.5, 0.5)
                level = np.cumsum(rng.normal(0, drift, n)) + rng.normal(0, 1, nb)[block]
                db, log, base = _block_trial(rng, n, times, level, effect, cond, antic)
                X = np.column_stack([np.ones(n), cond])
                todo = {"db": (X, db, None), "log + covariate": (X, log, base)}
                if not design.startswith("between"):          # there, the block is the condition
                    todo["log + covariate + block"] = (np.column_stack([X, dummies]), log, base)
                for v, (XX, Y, cov) in todo.items():
                    tally[v][slot].append(ols_tvals(XX, Y, use_t=True, covariate=cov)[2][1, 0, 0] <= 0.05)
        print(f"   {design:34s} drift {drift} dB/trial:  " +
              ";  ".join(f"{v} {rate(a)} / {rate(b)}" for v, (a, b) in tally.items() if a))


# --------------------------------------------------------------------------- 7. a contrast the design does not balance
def unbalanced_blocks(reps=1000, seed=6):
    """Hits and misses are the participant's, not the design's: when the hit rate differs between blocks
    and follows the block's level (fatigue), the block enters the contrast. 252 trials, 6 blocks, no
    effect; false-positive rate at 0.05 with and without the block in the design."""
    rng = np.random.default_rng(seed)
    n, nb = 252, 6
    times = np.r_[np.linspace(-0.5, -0.1, 4), np.linspace(0.05, 0.4, 8)]
    block = np.repeat(np.arange(nb), n // nb)
    dummies = (block[:, None] == np.arange(1, nb)[None, :]).astype(float)
    print(f"\n7. Hit rate that follows the level of the block, no effect: false-positive rate, {reps} simulations")
    for spread in (0.0, 0.15, 0.3):
        fp = {v: [] for v in ("db", "db + block", "log + covariate", "log + covariate + block")}
        for _ in range(reps):
            offsets = rng.normal(0, 1, nb)
            z = (offsets - offsets.mean()) / offsets.std()
            hit_rate = np.clip(0.5 + spread * z / 2, 0.05, 0.95)
            cond = (rng.random(n) < hit_rate[block]) - 0.5
            level = np.cumsum(rng.normal(0, 0.1, n)) + offsets[block]
            db, log, base = _block_trial(rng, n, times, level, 0.0, cond)
            X = np.column_stack([np.ones(n), cond])
            XB = np.column_stack([X, dummies])
            for v, (XX, Y, cov) in {"db": (X, db, None), "db + block": (XB, db, None),
                                    "log + covariate": (X, log, base),
                                    "log + covariate + block": (XB, log, base)}.items():
                fp[v].append(ols_tvals(XX, Y, use_t=True, covariate=cov)[2][1, 0, 0] <= 0.05)
        print(f"   hit rate 0.5 +/- {spread} with the block level:  " +
              ";  ".join(f"{v} {np.mean(a):.3f}" for v, a in fp.items()))


if __name__ == "__main__":
    baselines()
    existence()
    weights()
    regularisation()
    localiser()
    block_design()
    unbalanced_blocks()
