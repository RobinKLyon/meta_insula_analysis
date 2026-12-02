"""
Figures of the analysis pages (docs/analysis/), on synthetic data only.

    python docs/analysis/make_figures.py          # ~1 min; writes docs/analysis/img/

Every figure is drawn by the library's own functions where one exists, so a
change in the code shows up here: rerun it when the code a figure shows changes.
Nothing is read from disk except, for the 3D brain, a FreeSurfer subjects folder
holding fsaverage (SUBJECTS_DIR, else MNE's fetch). The 3D brain needs pyvista,
pyvistaqt and a Qt binding, and a session with a display; it is skipped otherwise.
The implantation in the brain figures is simulated and labelled so.
"""

import importlib.util
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

warnings.filterwarnings("ignore")

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
C_HIT, C_MISS, C_NULL, C_OBS = "#4477AA", "#EE6677", "0.6", "#228833"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------- #
# 0. how an analysis is put together (replaces a Mermaid block)
# --------------------------------------------------------------------------- #

def pipeline_flow():
    nodes = {
        "R": (0.27, 9.0, "BIDS recording", "bipolar, continuous"),
        "B": (0.75, 9.0, "behaviour log", "one row per trial"),
        "CH": (0.27, 7.9, "preprocess.data_quality", "bad channels (step03)"),
        "AL": (0.75, 7.9, "io.align", "trials to triggers"),
        "ENV": (0.27, 6.8, "preprocess.envelope", "high-gamma envelope"),
        "EP": (0.51, 5.7, "epoch_array", "cut around onsets"),
        "BL": (0.51, 4.6, "preprocess.baseline", "dB against a baseline"),
        "TR": (0.51, 3.5, "preprocess.epochs / ied", "bad trials, discharges"),
        "OLS": (0.51, 2.4, "stats.ols", "one model per channel x time"),
        "CL": (0.27, 1.3, "stats.cluster", "within a patient"),
        "MX": (0.75, 1.3, "stats.group", "across patients"),
        "VZ": (0.27, 0.2, "viz", "time courses, brain maps"),
        "INJ": (0.75, 0.2, "stats.injection", "what would have been detected"),
    }
    edges = [("R", "CH"), ("B", "AL"), ("CH", "ENV"), ("ENV", "EP"), ("AL", "EP"),
             ("EP", "BL"), ("BL", "TR"), ("TR", "OLS"), ("OLS", "CL"), ("OLS", "MX"),
             ("CL", "VZ"), ("MX", "VZ"), ("MX", "INJ")]
    w, h = 0.36, 0.78
    fig, ax = plt.subplots(figsize=(6.4, 7.6))
    ax.set(xlim=(0, 1.02), ylim=(-0.4, 9.6))
    ax.axis("off")
    for x, y, name, desc in nodes.values():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    fc="#EEF3FA", ec="#4477AA", lw=1))
        ax.text(x, y + 0.13, name, ha="center", va="center", family="monospace", fontsize=8.5, weight="bold")
        ax.text(x, y - 0.17, desc, ha="center", va="center", fontsize=8, color="0.25")
    for a, b in edges:
        xa, ya = nodes[a][:2]
        xb, yb = nodes[b][:2]
        ax.annotate("", xy=(xb, yb + h / 2), xytext=(xa, ya - h / 2),
                    arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1, shrinkA=1, shrinkB=1))
    save(fig, "library_flow.png")


# --------------------------------------------------------------------------- #
# the tutorial cohort, run through tutorial.py's own functions
# --------------------------------------------------------------------------- #

def load_example(script="tutorial.py"):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), script)
    spec = importlib.util.spec_from_file_location(script[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tutorial(ex):
    from seegma.preprocess import HIGH_GAMMA, detect_bad_channels, suggest_baseline_window
    from seegma.stats import (channel_adjacency, channel_table, design_matrix, detection_threshold,
                                  injection_curve, permutation_cluster_glm, signflip_p)
    from seegma.viz import channel_time_image, condition_timecourse

    win = suggest_baseline_window(HIGH_GAMMA[:5], ex.SFREQ, n_trials=300)
    subjects = [ex.analyse_subject(s, win) for s in range(6)]
    s0 = subjects[0]
    names = s0["ch_names"]
    planted = {"A3-A4", "A4-A5", "A5-A6"}

    # --- channels x time t-map, cluster-significant channels marked
    step = 8
    X0, design_names = design_matrix("detected", pd.DataFrame({"detected": s0["detected"]}))
    res = permutation_cluster_glm(X0, s0["db"][:, :, ::step], "detected",
                                  channel_adjacency(names, mode="shaft"), n_perms=200, seed=0,
                                  names=design_names)
    t = s0["times"][::step]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    channel_time_image(t, res["tmap"], ch_names=names, ax=ax, cbar_label="t (detected - missed)")
    for i, c in enumerate(names):
        lab = ax.get_yticklabels()[i]
        if res["significant"][i]:
            lab.set_fontweight("bold")
            ax.plot(t[-1] + 0.02, i, marker="<", color="k", clip_on=False, ms=5)
        if c in planted:
            lab.set_color(C_OBS)
    ax.set_title("sub-0: bold and ◀ = significant (cluster test, FWE);  green = response planted",
                 fontsize=8)
    save(fig, "tutorial_tmap.png")

    # --- hits vs misses on a responsive and a silent channel
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    labels = np.where(s0["detected"] > 0, "detected", "missed")
    for ax, ch in zip(axes, ["A4-A5", "B3-B4"]):
        condition_timecourse(s0["times"], s0["db"][:, names.index(ch)], labels, ax=ax,
                             colors=[C_HIT, C_MISS], ylabel="HGA (dB)", title=ch)
        ax.axvspan(*win, color="0.9", zorder=0)
    axes[1].set_ylabel("")
    fig.suptitle("mean ± SEM; grey band = baseline window", fontsize=8, y=1.02)
    save(fig, "tutorial_timecourse.png")

    # --- injection power curve on the silent shaft (same test as the example)
    template = np.exp(-((s0["times"] - 0.25) ** 2) / 0.01)
    hits = s0["detected"] > 0
    quiet = np.array([c.startswith("B") for c in names])
    w = (s0["times"] > 0.05) & (s0["times"] < 0.45)

    def test(planted_data, rng):
        d = planted_data[:, quiet][:, :, w].mean(axis=(1, 2))
        obs = d[hits].mean() - d[~hits].mean()
        null = [((f := rng.choice([-1.0, 1.0], d.size)) * d)[hits].mean()
                - (f * d)[~hits].mean() for _ in range(200)]
        return np.mean(np.abs(null) >= abs(obs)) < 0.05

    amps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
    curve = injection_curve(s0["db"], template, hits, quiet, test, amplitudes=amps, n_reps=20)
    thr = detection_threshold(curve, 0.8)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.errorbar(curve.amplitude, curve.rate, yerr=curve.se, marker="o", color=C_HIT, capsize=2)
    ax.axhline(0.8, color="0.5", ls="--", lw=0.8)
    ax.axvline(thr, color=C_OBS, lw=1)
    ax.text(thr + 0.02, 0.1, f"{thr:.2f} dB", color=C_OBS)
    ax.set(xlabel="injected amplitude (dB)", ylabel="detection rate", ylim=(-0.05, 1.05),
           title="shaft B, sub-0: smallest effect found 80 % of the time")
    ax.title.set_fontsize(8)
    save(fig, "injection_curve.png")

    # --- group stage: sign-flip null for shaft A
    rows = []
    for s in subjects:
        ww = (s["times"] > 0.05) & (s["times"] < 0.45)
        rows.append(channel_table(effects=s["beta"][:, ww].mean(axis=1),
                                  subjects=[s["subject"]] * len(s["ch_names"]), channels=s["ch_names"],
                                  roi=["shaft-A" if c.startswith("A") else "shaft-B" for c in s["ch_names"]]))
    tab = pd.concat(rows, ignore_index=True)
    obs, p, null = signflip_p(tab[tab.roi == "shaft-A"], n_perms=2000, seed=0)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.hist(null, bins=60, color=C_NULL)
    ax.axvline(obs, color=C_OBS, lw=1.5)
    ax.axvline(-obs, color=C_OBS, lw=1, ls=":")
    ax.set(xlabel="mean effect over subjects (dB), signs of whole subjects flipped", ylabel="permutations",
           title=f"shaft A, 6 subjects: observed {obs:.2f} dB, p = {p:.3f} (floor 2/2⁶ = 0.031)")
    ax.title.set_fontsize(8)
    save(fig, "signflip_null.png")

    # --- bad channels: robust z of each metric, sub-0
    x, _, _ = ex.simulate_subject(0, fault="loud")
    bad, qc = detect_bad_channels(x, ex.SFREQ, ch_names=ex.CH_NAMES)
    metrics = ["log_std", "ptp", "kurtosis", "spike_rate", "line_ratio"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for k, m in enumerate(metrics):
        z = qc[f"z_{m}"].to_numpy(float)
        ax.scatter(np.arange(len(z)) + (k - 2) * 0.12, np.clip(z, -12, 12), s=14, label=m,
                   marker="o" if m != "line_ratio" else "x")
    ax.axhline(5, color="0.4", ls="--", lw=0.8)
    ax.axhline(-5, color="0.4", ls="--", lw=0.8)
    ax.set_xticks(range(len(qc)), qc.channel, rotation=90, fontsize=7)
    for i, lab in enumerate(ax.get_xticklabels()):
        if qc.bad.iloc[i]:
            lab.set_color(C_MISS)
            lab.set_fontweight("bold")
    ax.set(ylabel="robust z (clipped at ±12)",
           title="sub-0: red = rejected (A8-A9 flat, B5-B6 loud); dashed = threshold; x = line ratio, not used")
    ax.title.set_fontsize(8)
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="upper left")
    save(fig, "bad_channels.png")


# --------------------------------------------------------------------------- #
# interictal discharges: Janca's detector on a synthetic bipolar montage
# --------------------------------------------------------------------------- #

def ieds():
    from seegma.preprocess import detect_ieds_seeg

    rng = np.random.default_rng(0)
    sf = 512.0
    n = int(60 * sf)
    contacts = [f"A{i}" for i in range(1, 7)]
    X = rng.normal(0, 20, (6, n))
    w = np.arange(int(0.06 * sf))
    shape = 400 * np.sin(np.pi * w / w.size)
    for s in rng.choice(np.arange(int(2 * sf), n - int(2 * sf)), 30, replace=False):
        X[2, s:s + w.size] += shape
        X[3, s:s + w.size] += 0.4 * shape
    pairs = [(contacts[i], contacts[i + 1]) for i in range(5)]
    spikes, _ = detect_ieds_seeg(X, sf, contacts, pairs, montage="bipolar", detector="janca")
    t0, t1 = 20.0, 30.0
    sl = slice(int(t0 * sf), int(t1 * sf))
    tt = np.arange(n)[sl] / sf
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for k, (a, b) in enumerate(pairs):
        ch = f"{a}-{b}"
        y = X[contacts.index(a), sl] - X[contacts.index(b), sl]
        off = -k * 500
        ax.plot(tt, y + off, lw=0.5, color="0.2")
        ts = spikes.loc[(spikes.channel == ch) & spikes.time_s.between(t0, t1), "time_s"]
        ax.plot(ts, np.full(len(ts), off + 330), "v", color=C_MISS, ms=4)
    ax.set_yticks([-k * 500 for k in range(5)], [f"{a}-{b}" for a, b in pairs])
    ax.set(xlabel="time (s)", title="synthetic discharges on contact A3 (and weaker on A4); ▼ = Janca detections")
    ax.title.set_fontsize(8)
    ax.spines["left"].set_visible(False)
    save(fig, "ied_detections.png")


# --------------------------------------------------------------------------- #
# baseline leak of zero-phase filtering, by band
# --------------------------------------------------------------------------- #

def baseline_leak():
    from scipy.signal import butter, hilbert, sosfiltfilt

    from seegma.preprocess import BANDS, HIGH_GAMMA, suggest_baseline_window

    sf = 512.0
    sets = {"high gamma, 20-Hz sub-bands": HIGH_GAMMA,
            "high gamma, 10-Hz sub-bands": [(f, f + 10) for f in range(70, 150, 10)],
            "alpha 8-13 Hz": BANDS["alpha"], "theta 4-8 Hz": BANDS["theta"]}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for (name, sb), col in zip(sets.items(), ["#4477AA", "#66CCEE", "#EE7733", "#AA3377"]):
        width = min(hi - lo for lo, hi in sb)
        settle = max(1.0, 10.0 / width)
        dur = 5.0 * settle
        n = int(dur * sf)
        t = np.arange(n) / sf - dur / 2
        env = np.zeros(n)
        for _ in range(2):
            x = rng.standard_normal((150, n))
            x[:, t >= 0] *= 4.0
            env += np.mean([np.abs(hilbert(sosfiltfilt(butter(4, b, btype="band", fs=sf, output="sos"),
                                                        x, axis=-1), axis=-1)) for b in sb], axis=0).sum(0)
        pre = (t >= -dur / 2 + settle) & (t < -settle)
        post = (t > settle) & (t <= dur / 2 - settle)
        frac = (env - env[pre].mean()) / (env[post].mean() - env[pre].mean())
        keep = (t > -0.6) & (t < 0.3)
        ax.plot(t[keep], 100 * frac[keep], color=col, label=name)
        end = suggest_baseline_window(sb, sf, n_trials=300)[1]
        ax.axvline(end, color=col, ls=":", lw=1)
    ax.axhline(5, color="0.4", ls="--", lw=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlim=(-0.6, 0.3), ylim=(-5, 60), xlabel="time from a step onset (s)",
           ylabel="% of the final response",
           title="an onset at 0 leaks backwards; dotted = end of the window suggest_baseline_window returns")
    ax.title.set_fontsize(8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    save(fig, "baseline_leak.png")


# --------------------------------------------------------------------------- #
# spectra: aperiodic fit; connectivity: surrogate null
# --------------------------------------------------------------------------- #

def spectral():
    from seegma.connectivity import connectivity_permutation
    from seegma.spectral import spectral_parameters, welch_psd

    rng = np.random.default_rng(0)
    sf = 512.0
    x = np.cumsum(rng.normal(size=(3, int(60 * sf))), axis=1)
    x += 30 * np.sin(2 * np.pi * 10 * np.arange(x.shape[1]) / sf)
    bands = {"alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
    par = spectral_parameters(x, sf, bands=bands)
    psd, f = welch_psd(x, sf, fmin=8.0, fmax=30.0)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(f, np.log10(psd.mean(0)), color="0.2", label="spectrum (channel mean)")
    ax.plot(f, par["aperiodic_offset"] - par["aperiodic_exponent"] * np.log10(f), color=C_MISS, ls="--",
            label=f"aperiodic fit, exponent {par['aperiodic_exponent']:.2f}")
    ax.set_xscale("log")
    ax.set_xticks([8, 10, 13, 20, 30], ["8", "10", "13", "20", "30"])
    ax.set(xlabel="frequency (Hz)", ylabel="log10 power",
           title=f"periodic_alpha = {par['periodic_alpha']:.2f}, periodic_beta = {par['periodic_beta']:.2f}")
    ax.title.set_fontsize(8)
    ax.legend(fontsize=7, frameon=False)
    save(fig, "spectral_parameters.png")

    from scipy.signal import butter, filtfilt
    n = int(256 * 120)
    b, a = butter(4, [8 / 128, 13 / 128], btype="band")
    drive = filtfilt(b, a, rng.normal(size=n))
    drive /= drive.std()
    data = np.vstack([drive + rng.normal(size=n), drive + rng.normal(size=n), rng.normal(size=n)])
    table, null = connectivity_permutation(data, 256.0, seed=[0], target=[1, 2],
                                           bands={"alpha": (8.0, 13.0)}, n_perms=200)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, k, title in zip(axes, [0, 1], ["seed vs coupled target", "seed vs independent target"]):
        ax.hist(null[:, k], bins=30, color=C_NULL)
        ax.axvline(table.value[k], color=C_OBS, lw=1.5)
        ax.set(xlabel="alpha coherence", title=f"{title}: p = {table.p_surrogate[k]:.3f}")
        ax.title.set_fontsize(8)
    axes[0].set_ylabel("shuffled epochs")
    fig.suptitle("observed coherence (green) against the epoch-shuffled null (grey)", fontsize=8, y=1.03)
    save(fig, "connectivity_null.png")


# --------------------------------------------------------------------------- #
# decoding over time, and RSA
# --------------------------------------------------------------------------- #

def multivariate():
    from seegma.decoding import generalisation_matrix, time_resolved_auc
    from seegma.rsa import (categorical_rdm, crossnobis_rdm, crossnobis_timecourse, graded_rdm,
                                rsa_timecourse)

    rng = np.random.default_rng(0)
    n_t, n_ch = 40, 12
    times = np.linspace(-0.2, 1.0, n_t)
    y = np.repeat([0, 1], 40)
    ep = rng.normal(size=(80, n_ch, n_t))
    early = (times > 0.1) & (times < 0.35)
    late = (times > 0.5) & (times < 0.95)
    # transient code: the information moves to a new channel at every time point
    # (channels 0-7 in turn), so a decoder trained at one time is blind at the next:
    # the diagonal
    for k, ti in enumerate(np.flatnonzero(early)):
        ep[y == 1, k % 8, ti] += 2.0
    # sustained code: one fixed pattern on channels 8-10 throughout (the square)
    ep[np.ix_(y == 1, range(8, 11), np.flatnonzero(late))] += 0.8
    aucs, _ = time_resolved_auc(ep, times, y)
    gm = generalisation_matrix(ep, times, y)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1.2, 1]})
    axes[0].plot(times, aucs, color=C_HIT)
    axes[0].axhline(0.5, color="0.5", lw=0.8, ls="--")
    axes[0].set(xlabel="time (s)", ylabel="cross-validated AUC", title="time-resolved decoding")
    im = axes[1].imshow(gm, origin="lower", cmap="RdBu_r", vmin=0.2, vmax=0.8,
                        extent=[times[0], times[-1], times[0], times[-1]])
    axes[1].set(xlabel="tested at (s)", ylabel="trained at (s)", title="temporal generalisation")
    plt.colorbar(im, ax=axes[1], label="AUC")
    for ax in axes:
        ax.title.set_fontsize(8)
    fig.subplots_adjust(wspace=0.5)
    fig.suptitle("synthetic: early, the information moves to a new channel at every sample (diagonal); late, it stays on the same 3 (square)",
                 fontsize=8, y=1.03)
    save(fig, "decoding.png")

    levels = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    labels = np.repeat(np.arange(5), 30)
    pattern = rng.normal(size=10)
    X = rng.normal(size=(150, 10, 30))
    for k, lv in enumerate(levels):                                     # a graded code, 10-25 samples
        X[labels == k, :, 10:25] += np.log2(lv) * 0.6 * pattern[:, None]
    D, conds = crossnobis_rdm(X[:, :, 10:25].mean(axis=2), labels)
    models = {"graded": graded_rdm(np.log2(levels)), "categorical": categorical_rdm(levels >= 1.0)}
    rdms, centres, _ = crossnobis_timecourse(X, labels, window=3, step=1)
    fit = rsa_timecourse(rdms, models, centres)
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.6]})
    for ax, (title, M) in zip(axes, [("neural (crossnobis)", D), ("graded model", models["graded"]),
                                     ("categorical model", models["categorical"])]):
        ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(5), levels, fontsize=6)
        ax.set_yticks(range(5), levels, fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.spines[:].set_visible(False)
    for m, col in zip(models, [C_HIT, C_MISS]):
        d = fit[fit.model == m]
        axes[3].plot(d.centre, d.beta, color=col, label=f"beta {m}")
        axes[3].plot(d.centre, d.r, color=col, ls=":", label=f"r {m}")
    axes[3].axvspan(10, 24, color="0.92", zorder=0)
    axes[3].set(xlabel="window centre (sample)", title="model fits over time")
    axes[3].title.set_fontsize(8)
    axes[3].legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, "rsa.png")


# --------------------------------------------------------------------------- #
# FIR: overlapping responses separated
# --------------------------------------------------------------------------- #

def fir():
    from seegma.fir import build_design, fit_kernels, kernel_of
    from seegma.preprocess import epoch_array

    rng = np.random.default_rng(1)
    sf, dur = 64.0, 900
    n = int(sf * dur)
    lag_t = np.arange(0, int(0.8 * sf)) / sf
    k_stim = np.exp(-((lag_t - 0.15) ** 2) / (2 * 0.05 ** 2))
    k_resp = 0.8 * np.exp(-((lag_t - 0.10) ** 2) / (2 * 0.06 ** 2))
    stim = np.arange(int(2 * sf), n - int(3 * sf), int(2.5 * sf))
    resp = stim + rng.integers(int(0.25 * sf), int(0.6 * sf), stim.size)
    y = rng.normal(0, 0.5, n)
    for on in stim:
        y[on:on + k_stim.size] += k_stim
    for on in resp:
        y[on:on + k_resp.size] += k_resp
    X, _, fam, lag = build_design({"stim": stim, "resp": resp}, n, sf, tmin=0.0, tmax=0.75)
    beta, _ = fit_kernels(X, y[None])
    ep, et, _ = epoch_array(y[None], sf, stim, tmin=0.0, tmax=0.75)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    axes[0].plot(et, ep[:, 0].mean(0), color="0.2", label="epoched average")
    axes[0].plot(lag_t[:et.size], k_stim[:et.size], color=C_OBS, ls="--", label="true stimulus response")
    axes[0].set(title="epoched on the stimulus", xlabel="time from stimulus (s)", ylabel="signal")
    for f_, k_true, col in [("stim", k_stim, C_HIT), ("resp", k_resp, C_MISS)]:
        lags, kv = kernel_of(beta, fam, lag, f_)
        axes[1].plot(lags, kv[:, 0], color=col, label=f"FIR kernel: {f_}")
        axes[1].plot(lag_t[:lags.size], k_true[:lags.size], color=col, ls="--", lw=0.8)
    axes[1].set(title="FIR kernels (dashed = truth)", xlabel="lag (s)")
    for ax in axes:
        ax.title.set_fontsize(8)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("a response follows each stimulus 0.25-0.6 s later: the average mixes both, the FIR model separates them",
                 fontsize=8, y=1.03)
    save(fig, "fir_overlap.png")


# --------------------------------------------------------------------------- #
# MUA raster and PSTH
# --------------------------------------------------------------------------- #

def mua():
    from seegma.spikes import epoch_crossings, psth

    rng = np.random.default_rng(0)
    sf = 30000.0
    times = np.arange(-0.5, 1.0, 1 / sf)
    n_ep = 30
    noise = np.linspace(8, 14, n_ep)                      # the noise level drifts over the session
    x = rng.normal(size=(n_ep, times.size)) * noise[:, None]
    for i in range(n_ep):
        base = rng.choice(times.size, 8, replace=False)
        resp = rng.choice(np.flatnonzero((times > 0.05) & (times < 0.3)), 15, replace=False)
        for s in np.r_[base, resp]:
            x[i, s:s + 15] -= 90 * np.hanning(15)
    st, thr = epoch_crossings(x, times, sf, k=5.0, scope="prestim")
    rate, centres = psth(st, times, bin_s=0.025)
    fig, axes = plt.subplots(2, 1, figsize=(5.0, 3.4), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    for i, s in enumerate(st):
        axes[0].vlines(s, i, i + 0.8, color="0.15", lw=0.6)
    axes[0].set(ylabel="trial", title="threshold: 5 robust SD of each trial's own pre-stimulus window")
    axes[0].title.set_fontsize(8)
    axes[1].bar(centres, rate, width=0.025, color=C_HIT)
    axes[1].set(xlabel="time (s)", ylabel="spikes/s")
    for ax in axes:
        ax.axvline(0, color="k", lw=0.8)
    save(fig, "mua_raster.png")


# --------------------------------------------------------------------------- #
# the four time-course and scatter functions of seegma.viz
# --------------------------------------------------------------------------- #

def viz_functions():
    from seegma.viz import channel_time_image, condition_timecourse, effect_scatter, model_timecourse

    rng = np.random.default_rng(0)
    times = np.linspace(-0.5, 1.0, 151)
    data = rng.normal(0, 1.0, (80, 151))
    labels = np.repeat(["miss", "hit"], 40)
    data[labels == "hit", 60:] += 1.0
    tmap = rng.normal(0, 1.0, (6, 151))
    tmap[2, 70:110] += 5.0
    names = [f"A{k}-A{k + 1}" for k in range(1, 7)]
    a = rng.normal(0, 1.0, 40)
    b = 0.8 * a + rng.normal(0, 0.5, 40)

    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4), constrained_layout=True)
    condition_timecourse(times, data, labels, ax=axs[0, 0], sig_mask=times > 0.1,
                         title="condition_timecourse")
    hit, miss = np.where(times > 0, 1.0, 0.0), np.zeros(151)
    model_timecourse(times, {"hit": (hit, np.full(151, 0.1)), "miss": (miss, np.full(151, 0.1))},
                     ax=axs[0, 1], sig_mask=times > 0.1, title="model_timecourse")
    channel_time_image(times, tmap, ch_names=names, ax=axs[1, 0], sig=np.abs(tmap) > 4)
    axs[1, 0].set_title("channel_time_image")
    effect_scatter(a, b, subjects=np.repeat(["s1", "s2", "s3", "s4"], 10), ax=axs[1, 1],
                   xlabel="detection", ylabel="confidence")
    axs[1, 1].set_title("effect_scatter")
    for ax in axs.flat:
        ax.title.set_fontsize(8)
    save(fig, "timecourse_functions.png")


# --------------------------------------------------------------------------- #
# brain maps on a simulated implantation
# --------------------------------------------------------------------------- #

def simulated_implantation(rng):
    """Twelve lateral trajectories, 3.5 mm contact spacing, kept inside MNI's brain mask."""
    from nilearn.datasets import load_mni152_brain_mask
    from nilearn.image import coord_transform

    mask = load_mni152_brain_mask()
    inv = np.linalg.inv(mask.affine)
    m = mask.get_fdata() > 0
    targets = [(-25, 10, 0), (-30, -20, -15), (-35, -50, 10), (-30, 30, 20), (-20, -10, 45), (-40, 0, -25),
               (25, 15, 5), (30, -15, -12), (35, -55, 20), (30, 35, 10), (22, -5, 50), (40, 5, -28)]
    contacts = {}
    for k, tgt in enumerate(targets):
        side = np.sign(tgt[0])
        name = "ABCDEFGHJKLM"[k] + ("'" if side < 0 else "")
        direction = np.array([side, rng.normal(0, 0.15), rng.normal(0, 0.15)])
        direction /= np.linalg.norm(direction)
        for c in range(12):
            xyz = np.asarray(tgt, float) + direction * 3.5 * c
            i, j, l = np.round(coord_transform(*xyz, inv)).astype(int)
            if 0 <= i < m.shape[0] and 0 <= j < m.shape[1] and 0 <= l < m.shape[2] and m[i, j, l]:
                contacts[f"{name}{c + 1}"] = xyz
    return contacts


def brains():
    from seegma.viz import (bipolar_midpoints, brain_groups_2d, brain_values_2d,
                                group_marker_specs, legend_handles, palette_for)

    rng = np.random.default_rng(3)
    contacts = simulated_implantation(rng)
    ch = []
    for name in contacts:
        shaft = name.rstrip("0123456789")
        nxt = f"{shaft}{int(name[len(shaft):]) + 1}"
        if nxt in contacts:
            ch.append(f"{name}-{nxt}")
    xyz = bipolar_midpoints(ch, contacts)
    focus = np.array([-32, -22, -12])
    vals = 6 * np.exp(-np.sum((xyz - focus) ** 2, 1) / (2 * 12 ** 2)) + rng.normal(0, 0.8, len(ch))
    sig = vals > 2.5
    d = brain_values_2d(xyz, vals, significant=sig, cbar_label="t", vlim=(-6, 6),
                        title="simulated implantation: significant channels coloured, the rest dimmed")
    d.savefig(os.path.join(OUT, "brain_values_2d.png"), dpi=150)
    d.close()
    print("wrote brain_values_2d.png")

    region = np.where(xyz[:, 2] < -5, "temporal", np.where(xyz[:, 1] > 10, "frontal",
                      np.where(xyz[:, 1] < -35, "parietal", "central")))
    sides = np.where(xyz[:, 0] < 0, "L", "R")
    grey, colored, ringed = group_marker_specs(xyz, region, show=["temporal", "frontal"],
                                               ring=["temporal"], sides=sides)
    fig = plt.figure(figsize=(9, 2.6))
    brain_groups_2d(grey, colored, ringed, figure=fig,
                    title="groups by hemisphere; one ring per side at the group centroid")
    fig.legend(handles=legend_handles({k: v for k, v in palette_for(region).items()
                                       if k in ("temporal", "frontal")}),
               loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.05))
    fig.savefig(os.path.join(OUT, "brain_groups_2d.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote brain_groups_2d.png")

    try:
        from seegma.viz import brain_values_3d
        sd = os.environ.get("SUBJECTS_DIR")
        fig3 = brain_values_3d(xyz, vals, significant=sig, vlim=(-6, 6), cbar_label="t", subjects_dir=sd,
                               title="the same values on fsaverage")
        save(fig3, "brain_values_3d.png")
    except Exception as exc:                                  # no GL, no pyvista, no fsaverage
        print("3D skipped:", type(exc).__name__, exc)


def slice_maps():
    """slice_figure on 16 simulated patients: lateral shafts in either hemisphere, an effect planted
    around (±52, -22, 8) in one map and none in the other. No atlas: the docs build downloads nothing."""
    from nilearn.datasets import load_mni152_brain_mask
    from nilearn.image import coord_transform

    from seegma.viz import slice_figure

    rng = np.random.default_rng(5)
    mask = load_mni152_brain_mask()
    inv, m = np.linalg.inv(mask.affine), mask.get_fdata() > 0
    rows = []
    for p in range(16):
        for s in range(rng.integers(6, 10)):
            side = rng.choice([-1, 1])
            tip = np.array([side * rng.uniform(25, 40), rng.uniform(-45, 35), rng.uniform(-10, 25)])
            for c in range(10):
                xyz = tip + np.array([side * 3.5 * c, 0, 0])
                i, j, k = np.round(coord_transform(*xyz, inv)).astype(int)
                if m[i, j, k]:
                    rows.append(dict(subject=f"P{p:02d}", channel=f"{s}{c}", x=xyz[0], y=xyz[1], z=xyz[2]))
    E = pd.DataFrame(rows)
    planted = np.exp(-((np.abs(E.x) - 52) ** 2 + (E.y + 22) ** 2 + (E.z - 8) ** 2) / (2 * 9 ** 2))
    noise = rng.normal(0, 0.5, len(E))
    fig, _ = slice_figure([("16 simulated patients: planted effect", E.assign(effect=planted + noise), 6),
                           ("the same channels: no effect", E.assign(effect=noise), 6)],
                          "z", 8, box=(18, 70, -48, 40), n_perms=2000)
    fig.savefig(os.path.join(OUT, "slice_figure.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote slice_figure.png")


# --------------------------------------------------------------------------- #
# trial-level mixed models: what the patient random slope changes
# --------------------------------------------------------------------------- #

def group_models():
    from scipy import stats

    from seegma.stats import group_lmm

    mm = load_example("mixed_models.py")
    # the first cohort of mixed_models.py (8 patients, each with a relation, none on average) in
    # which the intercepts-only model rejects and the slope model does not
    for k in range(200):
        df = mm.cohort(8, 0.0, 0.10, seed=10000 + 8000 + k)
        fits = {r: group_lmm(df, random=r) for r in ("intercept", "slope")}
        if fits["intercept"]["p_satterthwaite"] <= 0.05 < fits["slope"]["p_satterthwaite"]:
            break
    slopes = mm.channel_slopes(df).groupby("subject")["effect"].mean().to_numpy()

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    rng = np.random.default_rng(0)
    ax.scatter(rng.uniform(-0.12, 0.12, len(slopes)), slopes, s=22, color="0.45", zorder=3)
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    labels = {"intercept": ("trials as the error\n(intercepts only)", C_MISS, 0.8),
              "slope": ("patients as the error\n(group_lmm)", C_HIT, 1.6)}
    for name, (label, col, x) in labels.items():
        f = fits[name]
        half = stats.t.ppf(0.975, f["df"]) * f["se"]
        ax.errorbar(x, f["estimate"], yerr=half, marker="o", ms=7, lw=2.5, capsize=4, color=col)
        ax.text(x + 0.12, f["estimate"], f"p = {f['p_satterthwaite']:.2g}\ndf = {f['df']:.0f}",
                va="center", fontsize=8, color=col)
    ax.set_xticks([0, 0.8, 1.6], ["each patient's\nslope"] + [v[0] for v in labels.values()], fontsize=8)
    ax.set_xlim(-0.35, 2.2)
    ax.set(ylabel="slope of log power on x (dB per sd)",
           title="simulated: 8 patients, slopes of sd 0.10 around a true mean of 0; mean ± 95 % CI")
    ax.title.set_fontsize(8)
    save(fig, "mixed_models_slopes.png")


# --------------------------------------------------------------------------- #
# baselines.md: what each mode reports when nothing happens
# --------------------------------------------------------------------------- #

def baseline_modes():
    from seegma.preprocess import baseline_normalise

    rng = np.random.default_rng(0)
    fs = 64
    to_pct = lambda db: 100 * (10 ** (db / 20) - 1)          # dB of an amplitude, as a percent change

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    ks = [2, 4, 8, 16, 64]
    pct, db = [], []
    for k in ks:
        t = np.arange(k + 10) / 10.0 - k / 10.0
        ep = rng.rayleigh(1.0, (20000, 1, t.size))
        base = (t[0], t[k - 1])
        pct.append(baseline_normalise(ep, t, baseline=base, mode="pct")[:, :, t > 0].mean())
        db.append(to_pct(baseline_normalise(ep, t, baseline=base, mode="db")[:, :, t > 0].mean()))
    ax.plot(ks, pct, "o-", color=C_MISS, label="pct")
    ax.plot(ks, db, "o-", color=C_HIT, label="db")
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set(xlabel="independent samples in the baseline", ylabel="apparent change (%)",
           title="no response: a noisy denominator inflates pct")
    ax.legend(frameon=False)

    ax = axes[1]
    times = np.arange(-0.6, 0.8, 1 / fs)
    after, n = times > 0.1, 2000
    drifting = rng.rayleigh(1.0, (n, 1, times.size)) * np.linspace(1, 2, n)[:, None, None]
    ratio = baseline_normalise(drifting, times, baseline=(-0.4, -0.15), mode="ratio")[:, 0][:, after].mean(axis=1)
    dbm = baseline_normalise(drifting, times, baseline=(-0.4, -0.15), mode="db")[:, 0][:, after].mean(axis=1)
    bins = np.arange(0, n, 100)
    ax.plot(bins + 50, [100 * (ratio[b:b + 100].mean() - 1) for b in bins], "o-", color=C_MISS, label="ratio")
    ax.plot(bins + 50, [to_pct(dbm[b:b + 100].mean()) for b in bins], "o-", color=C_HIT, label="db")
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.set(xlabel="trial (the level doubles over the session)", ylabel="apparent change (%)",
           title="no response: ratio follows the drift, db does not")
    ax.legend(frameon=False)
    for a in axes:
        a.title.set_fontsize(8)
    fig.tight_layout()
    save(fig, "baseline_modes.png")


# --------------------------------------------------------------------------- #
# alignment.md: a session with a lost trigger and a sound test
# --------------------------------------------------------------------------- #

def alignment():
    from seegma.io import UNMATCHED, match_qc, match_session, match_verdict

    rng = np.random.default_rng(3)
    block = lambda n: np.cumsum(rng.uniform(2.0, 3.5, n)).round(3)
    on1, on2 = block(40), block(40)
    dur = rng.uniform(2.0, 4.0, 80).round(3)
    behav = pd.DataFrame({"run": np.repeat([1, 2], 40), "onset": np.r_[on1, on2], "duration": dur})
    clock = np.r_[1000 + on1, 1400 + on2] + rng.normal(0, 0.003, 80)    # the recording's clock
    e_dur = dur + rng.normal(0, 0.003, 80)
    lost = 12
    lost_time = clock[lost]
    e_on, e_dur = np.delete(clock, lost), np.delete(e_dur, lost)
    sound = 900 + np.arange(5) * 1.5
    order = np.argsort(np.r_[sound, e_on])
    e_on, e_dur = np.r_[sound, e_on][order], np.r_[np.full(5, 0.5), e_dur][order]

    m, _, unused = match_session(behav, e_on, e_dur, min_gap=10.0)
    summary, per_block = match_qc(behav, e_on, e_dur, m)
    fatal, notes = match_verdict(summary, per_block, unused)
    print("alignment:", fatal, notes, round(summary["dur_err_p95_ms"], 1), "ms")

    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.0), gridspec_kw={"height_ratios": [1, 1.2]})
    ax = axes[0]
    matched = np.zeros(len(e_on), bool)
    matched[m[m != UNMATCHED]] = True
    for x, ok in zip(e_on, matched):
        ax.plot([x, x], [0, 1], color=("0.7" if not ok else C_HIT), lw=1.2)
    ax.plot([lost_time, lost_time], [0, 1], color=C_MISS, lw=1.2, ls=":")
    ax.annotate("trigger lost,\nits trial unmatched", (lost_time, 1.0), (lost_time + 25, 1.45),
                color=C_MISS, fontsize=8, arrowprops=dict(arrowstyle="-", color=C_MISS), va="center")
    ax.annotate("sound test,\nset aside", (sound.mean(), 1.0), (sound.mean() - 10, 1.45), color="0.4",
                fontsize=8, ha="center", va="center")
    ax.set(ylim=(0, 1.9), yticks=[], xlabel="time on the recording's clock (s)",
           title="triggers: matched to a trial (blue), set aside (grey)")
    ax.spines["left"].set_visible(False)

    ax = axes[1]
    ok = m != UNMATCHED
    err = np.full(len(m), np.nan)
    err[ok] = np.abs(e_dur[m[ok]] - behav["duration"].to_numpy()[ok]) * 1000
    ax.plot(np.arange(len(m)), err, "o", ms=3.5, color=C_HIT)
    ax.axvline(lost, color=C_MISS, ls=":", lw=1)
    ax.axhline(80, color="0.4", lw=0.8, ls="--")
    ax.text(len(m) - 1, 80, "fatal above 80 ms (95th percentile)  ", ha="right", va="bottom", fontsize=8,
            color="0.3")
    ax.set(xlabel="behavioural trial", ylabel="|duration error| (ms)", ylim=(0, 100),
           title="decisive check: the logged duration against the trigger's, trial by trial")
    for a in axes:
        a.title.set_fontsize(8)
    fig.tight_layout()
    save(fig, "alignment.png")


# --------------------------------------------------------------------------- #
# decoding.md: a decoding time course tested across patients
# --------------------------------------------------------------------------- #

def decoding_group(ex):
    from seegma.decoding import time_resolved_auc, time_resolved_auc_null
    from seegma.preprocess import HIGH_GAMMA, suggest_baseline_window
    from seegma.stats import permutation_cluster_nulls

    win = suggest_baseline_window(HIGH_GAMMA[:5], ex.SFREQ, n_trials=300)
    subjects = [ex.analyse_subject(s, win) for s in range(5)]
    obs, nulls = [], []
    for s in subjects:
        idx = [i for i, c in enumerate(s["ch_names"]) if c.startswith("A")]
        ep = s["db"][:, idx][:, :, ::32]
        times, y = s["times"][::32], (s["detected"] > 0).astype(int)
        obs.append(time_resolved_auc(ep, times, y, n_splits=4)[0])
        nulls.append(time_resolved_auc_null(ep, times, y, n_perms=100, n_splits=4))
    obs, nulls = np.array(obs), np.array(nulls)
    res = permutation_cluster_nulls(obs, nulls, n_draws=500, seed=0)

    rng = np.random.default_rng(0)
    draws = np.array([nulls[np.arange(len(obs)), rng.integers(0, nulls.shape[1], len(obs))].mean(axis=0)
                      for _ in range(2000)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for o in obs:
        ax.plot(times, o, color="0.8", lw=0.8)
    ax.fill_between(times, lo, hi, color=C_NULL, alpha=0.35, lw=0, label="null: mean of one permutation per patient (95 %)")
    ax.plot(times, obs.mean(axis=0), color=C_OBS, lw=2, label="mean AUC over 5 patients")
    sig = res["p_fwe_map"][0] <= 0.05
    ax.plot(times[sig], np.full(sig.sum(), 0.36), "s", color="k", ms=3.5, label="p_fwe ≤ 0.05")
    ax.axhline(0.5, color="0.4", lw=0.7, ls="--")
    ax.axvline(0, color="0.4", lw=0.7)
    ax.set(xlabel="time from stimulus (s)", ylabel="cross-validated AUC", ylim=(0.33, 0.9),
           title=f"detected against missed, shaft A, 5 patients (grey: each patient); p_fwe = {res['p_fwe'][0]:.3f}")
    ax.title.set_fontsize(8)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, "decoding_group.png")


# --------------------------------------------------------------------------- #
# sleep.md: what step05_A draws for a night (the stages are simulated)
# --------------------------------------------------------------------------- #

def hypnogram():
    from seegma.sleep.plots import plot_hypnograms

    rng = np.random.default_rng(1)
    n = 960                                       # 8 h of 30 s epochs
    parts = [[0] * 40]                            # wake before sleep
    for k in range(8):                            # cycles of about 90 min: less N3 and more REM as the night goes
        parts += [[1] * 6, [2] * (28 + 4 * k), [3] * max(0, 36 - 9 * k), [2] * 14, [4] * (10 + 5 * k), [0] * (k % 2 + 1)]
    stages = np.concatenate(parts)[:n]
    stages = np.pad(stages, (0, n - stages.size), constant_values=2).astype(float)
    sleepseeg = stages.copy()                     # each method differs from the truth on a few isolated epochs
    flip = rng.random(n) < 0.02
    sleepseeg[flip] = np.clip(sleepseeg[flip] + rng.choice([-1, 1], flip.sum()), 0, 4)
    yasa = stages.copy()
    yasa[rng.random(n) < 0.02] = -1               # an artefact of the scalp EEG
    yasa[rng.random(n) < 0.02] = 2
    both = np.where(sleepseeg == yasa, sleepseeg, -1)
    t0 = np.datetime64("2024-01-01T23:10:00")
    times = t0 + (np.arange(n) * 30).astype("timedelta64[s]")
    span = (times[0] + np.timedelta64(8, "m"), times[0] + np.timedelta64(13, "m"))
    fig = plot_hypnograms(times, [("SleepSEEG", sleepseeg, "none"), ("both (where SleepSEEG and YASA agree)", both, "disagree")],
                          title="simulated night", span=span)
    fig.set_size_inches(7.0, 4.2)
    for ax in fig.axes:
        ax.title.set_fontsize(8)
    fig.tight_layout()
    save(fig, "hypnogram.png")


if __name__ == "__main__":
    pipeline_flow()
    ex = load_example()
    tutorial(ex)
    group_models()
    ieds()
    baseline_leak()
    spectral()
    multivariate()
    fir()
    mua()
    baseline_modes()
    alignment()
    decoding_group(ex)
    hypnogram()
    viz_functions()
    brains()
    slice_maps()
