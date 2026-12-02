"""
End-to-end walk-through on synthetic data: raw traces to a group result.

Runs anywhere, needs no data, takes a few seconds:

    python docs/analysis/tutorial.py

It builds a small cohort with a planted response on a few contacts of one shaft,
then goes through the pipeline the way a real analysis would: reject channels,
extract a high-gamma envelope, epoch, baseline, reject trials, fit a per-channel
model, run a spatiotemporal cluster test, pool across subjects, and finally ask
what effect size would have been detectable.
"""

import warnings

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

# MixedLM on a handful of subjects routinely fails to converge and reports a
# singular random-effects covariance. That is expected, and it is exactly why
# the permutation p-value below is the one to read. Silenced for legibility.
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.simplefilter("ignore", ConvergenceWarning)
except ImportError:
    pass

from seegma.preprocess import (HIGH_GAMMA, band_envelope, baseline_normalise, epoch_array,
                               reject_trials, suggest_baseline_window)
from seegma.preprocess.data_quality import ChunkRejectConfig, reject_channels_by_chunk
from seegma.stats import (channel_adjacency, channel_table, describe_adjacency,
                              design_matrix, detection_threshold, fdr_bh,
                              group_signflip, injection_curve, ols_tvals,
                              permutation_cluster_glm)

SFREQ = 512.0
N_CH = 16
CH_NAMES = [f"A{i}-A{i+1}" for i in range(1, 9)] + [f"B{i}-B{i+1}" for i in range(1, 9)]
RESPONSIVE = slice(2, 5)            # A3-A4 .. A5-A6 carry the effect
# what step03 judges the channels with: the pipeline's constants (preprocessing/functions/_cfg_defaults.py,
# CONSTANTS), in chunks of 60 s instead of 300 s because these recordings last three minutes
STEP03 = ChunkRejectConfig(line_freq=50, thresh_noise_ratio=3, thresh_dead_ratio=0.1,
                           thresh_loud_ratio=10, thresh_line_ratio=1000, bad_chunk_fraction=0.2,
                           bad_chunk_sec=60)


def simulate_subject(seed, n_trials=100, effect_db=1.5, minutes=3, fault="noisy"):
    """A continuous recording with a planted high-gamma response on one shaft. `fault`: what is
    wrong with B5-B6, high-frequency noise ("noisy") or 80 times the amplitude ("loud")."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * SFREQ)

    # 1/f-ish background, one dead channel and one with high-frequency noise
    x = rng.standard_normal((N_CH, n))
    for k in range(1, 8):
        x += np.roll(x, k, axis=1) * 0.4 / k
    x *= 30e-6
    x[7] = 0.0                                        # dead
    if fault == "noisy":
        hiss = np.random.default_rng(1000 + seed).standard_normal(n)
        x[12] += 6 * 30e-6 * sosfiltfilt(butter(4, 100.0, "high", fs=SFREQ, output="sos"), hiss)
    else:
        x[12] *= 80.0                                 # loud

    onsets = np.sort(rng.choice(np.arange(int(2 * SFREQ), n - int(4 * SFREQ)),
                                n_trials, replace=False))
    detected = rng.random(n_trials) < 0.5

    # planted response: a burst of extra high-gamma power on hit trials only
    gain = 10 ** (effect_db / 20.0) - 1.0
    burst = int(0.4 * SFREQ)
    for o, hit in zip(onsets, detected):
        if hit:
            seg = slice(o + int(0.05 * SFREQ), o + int(0.05 * SFREQ) + burst)
            carrier = rng.standard_normal((RESPONSIVE.stop - RESPONSIVE.start, burst))
            x[RESPONSIVE, seg] += gain * 30e-6 * carrier * 3
    return x, onsets, detected


def analyse_subject(seed, baseline_win):
    x, onsets, detected = simulate_subject(seed)

    # the automatic rejection of step03, with its thresholds
    raw = mne.io.RawArray(x, mne.create_info(CH_NAMES, SFREQ, "seeg"), verbose="error")
    bad = reject_channels_by_chunk(raw, STEP03)
    good = [i for i, c in enumerate(CH_NAMES) if c not in bad]
    good_names = [CH_NAMES[i] for i in good]

    env = band_envelope(x[good], SFREQ, sub_bands=HIGH_GAMMA[:5])
    ep, times, kept = epoch_array(env, SFREQ, onsets, tmin=-0.6, tmax=0.8)
    db = baseline_normalise(ep, times, baseline=baseline_win, mode="db")

    broad, _, _ = epoch_array(x[good], SFREQ, onsets, tmin=-0.6, tmax=0.8)
    keep, _ = reject_trials(broad)
    usable = keep.all(axis=1)                         # conservative for this demo

    md = pd.DataFrame({"detected": np.where(detected[kept], 0.5, -0.5)})[usable]
    X, names = design_matrix("detected", md)
    beta, tvals, pvals = ols_tvals(X, db[usable])
    j = names.index("detected")

    return dict(subject=f"s{seed}", ch_names=good_names, bad=bad, times=times,
                beta=beta[j], t=tvals[j], p=pvals[j], db=db[usable],
                detected=md["detected"].to_numpy())


def main():
    baseline_win = suggest_baseline_window(HIGH_GAMMA[:5], SFREQ, n_trials=300)
    print(f"baseline window measured for this filter: {baseline_win}\n")

    subjects = [analyse_subject(s, baseline_win) for s in range(6)]

    # ---- per-subject: spatiotemporal cluster test on one subject -------------
    s0 = subjects[0]
    adj = channel_adjacency(s0["ch_names"], mode="shaft")
    print("adjacency:", describe_adjacency(adj, s0["ch_names"]))

    # Detected against missed trials is a difference between two sets of trials: the null permutes
    # the labels of the trials (permutation_cluster_glm). A sign flip of the signed per-trial
    # envelope would be no null for it (inference.md, "Within one patient").
    step = 8                                          # ~64 Hz is plenty for clusters
    X0, design_names = design_matrix("detected", pd.DataFrame({"detected": s0["detected"]}))
    res = permutation_cluster_glm(X0, s0["db"][:, :, ::step], "detected", adj, n_perms=200,
                                  seed=0, names=design_names)
    sig = [c for c, k in zip(s0["ch_names"], res["significant"]) if k]
    print(f"sub-0 significant channels (FWE over channels x time): {sig}")

    # The per-channel reading, a second run without adjacency. With the shaft adjacency, a
    # channel's p_fwe_time is the largest cluster mass touching it, its neighbours' included: it
    # says "here or next to here", and a neighbour of a one-channel effect passes it far more
    # often than 5 % (inference.md, "Within one patient"). Without adjacency, clusters form
    # over time within each channel: p_fwe_time is then one valid p-value per channel,
    # corrected over time, and can go to BH across channels. Taking each channel's smallest
    # uncorrected p over the window instead would not be a p-value at all: the minimum of
    # ~200 of them is small even where nothing happened.
    alone = permutation_cluster_glm(X0, s0["db"][:, :, ::step], "detected",
                                    channel_adjacency(s0["ch_names"], mode="none"), n_perms=200,
                                    seed=0, names=design_names)
    rej, q = fdr_bh(alone["p_fwe_time"])
    print(f"sub-0 channels surviving BH across channels:          "
          f"{[c for c, k in zip(s0['ch_names'], rej) if k]}\n")

    # ---- group stage --------------------------------------------------------
    rows = []
    for s in subjects:
        w = (s["times"] > 0.05) & (s["times"] < 0.45)
        rows.append(channel_table(
            effects=s["beta"][:, w].mean(axis=1),
            subjects=[s["subject"]] * len(s["ch_names"]),
            channels=s["ch_names"],
            roi=["shaft-A" if c.startswith("A") else "shaft-B" for c in s["ch_names"]]))
    tab = pd.concat(rows, ignore_index=True)

    print("group model per ROI (sign-flip null, subject as the exchangeable unit):")
    out = group_signflip(tab, n_perms=2000, seed=0, wald=True)       # wald: the mixed model too, to compare
    print(out.to_string(index=False))
    print("p_wald can be far below p_signflip (shaft-A): with six subjects the mixed model's\n"
          "asymptotics do not hold, and the permutation p-value is the one to read.\n")

    # ---- what would we have detected? ---------------------------------------
    # Run it on shaft B, where nothing was planted: the question is what size of
    # effect this pipeline *would* have found there, which is what makes the
    # shaft-B null above interpretable.
    s = subjects[0]
    template = np.exp(-((s["times"] - 0.25) ** 2) / 0.01)
    hits = s["detected"] > 0
    quiet = np.array([c.startswith("B") for c in s["ch_names"]])
    w = (s["times"] > 0.05) & (s["times"] < 0.45)

    def test(planted, rng):
        """The same hit-minus-miss test, with a sign-flip null at alpha = .05."""
        d = planted[:, quiet][:, :, w].mean(axis=(1, 2))
        obs = d[hits].mean() - d[~hits].mean()
        null = [((f := rng.choice([-1.0, 1.0], d.size)) * d)[hits].mean()
                - (f * d)[~hits].mean() for _ in range(200)]
        return np.mean(np.abs(null) >= abs(obs)) < 0.05

    curve = injection_curve(s["db"], template, hits, quiet, test,
                            amplitudes=[0.0, 0.1, 0.2, 0.4, 0.8], n_reps=20)
    print("injection on the quiet shaft (no effect was planted there):")
    print(curve.to_string(index=False))
    print(f"\nsmallest amplitude recovered at 80% power: "
          f"{detection_threshold(curve, 0.8):.2f} dB\n"
          "-> the shaft-B null means 'nothing above that size', not 'nothing'.")


if __name__ == "__main__":
    main()
