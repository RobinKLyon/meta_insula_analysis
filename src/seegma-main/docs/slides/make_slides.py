"""
Slides presenting seegma: one overview, and one technical slide per part.

    python docs/slides/make_slides.py          # writes .svg, .pdf and .png next to this file

seegma_overview: three lanes (localisation, preprocessing, analysis) with a
small plot in every box showing what that stage produces, for a general audience.
seegma_{localisation,preprocessing,library}: one slide each, for a
specialised audience - the script or function behind every stage, the method it
implements and its main parameters. Every plot is drawn from
synthetic data, most of it through the library's own functions; nothing is read
from disk. Text in the SVG stays text, so labels can be edited in Keynote,
PowerPoint or Inkscape.
"""

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

warnings.filterwarnings("ignore")

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})

W, H = 16.0, 9.0
LANES = {   # name: (colour, light fill, y0, subtitle)
    "Electrode localisation": ("#AA3377", "#F6EAF1", 6.30, "localisation/generate_anatomy_file.py  ·  once per patient"),
    "Preprocessing pipeline": ("#4477AA", "#EAF0F7", 3.80, "preprocessing/step01 … step06  ·  once per recording"),
    "Analysis library": ("#228833", "#E9F4EB", 1.30, "import seegma  ·  every analysis"),
}
BOX_H, X0, X1, GAP = 2.02, 0.95, 15.75, 0.30
PAL = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"]
rng = np.random.default_rng(7)


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------------------- #
# mini plots: localisation
# --------------------------------------------------------------------------- #

def head_image(n=140, ct=True):
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.sqrt((xx / 0.82) ** 2 + (yy / 0.95) ** 2)
    img = np.zeros((n, n))
    if ct:
        img[(r > 0.86) & (r < 0.97)] = 0.75          # skull
        img[r <= 0.86] = 0.22
    else:
        img[r <= 0.86] = (0.55 + 0.08 * np.sin(9 * xx) * np.cos(7 * yy))[r <= 0.86]
        for cx in (-0.1, 0.1):                                                # ventricles
            img[((xx - cx) / 0.07) ** 2 + (yy / 0.28) ** 2 < 1] = 0.15
        img[(r > 0.86) & (r < 0.97)] = 0.3
    return img, xx, yy


SHAFTS = [((-0.95, 0.30), (-0.25, 0.18)), ((-0.95, -0.25), (-0.30, -0.30)),
          ((0.95, 0.40), (0.30, 0.30)), ((0.95, -0.15), (0.25, -0.05))]


def contacts(n=8):
    pts = []
    for k, (a, b) in enumerate(SHAFTS):
        a, b = np.array(a), np.array(b)
        for i in range(n):
            pts.append((k, *(b + (a - b) * (0.04 + i * 0.11))))
    return np.array(pts)


def mini_ct(ax):
    img, xx, yy = head_image(ct=True)
    for _, x, y in contacts():
        img += 1.4 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 0.0006)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1.1, extent=[-1, 1, -1, 1], origin="lower")
    ax.text(-0.95, 0.88, "CT", color="w", fontsize=7, weight="bold")
    ax.set_xlim(-1, 1)
    clean(ax)


def mini_coreg(ax):
    img, _, _ = head_image(ct=False)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=[-1, 1, -1, 1], origin="lower")
    c = contacts()
    ax.scatter(c[:, 1], c[:, 2], s=7, color="#EE7733", zorder=3)
    ax.text(-0.95, 0.88, "T1 + CT metal", color="w", fontsize=7, weight="bold")
    clean(ax)


def mini_shafts(ax):
    c = contacts()
    for k in range(len(SHAFTS)):
        s = c[c[:, 0] == k]
        ax.plot(s[:, 1], s[:, 2], color=PAL[k], lw=1, alpha=0.5)
        ax.scatter(s[:, 1], s[:, 2], s=12, color=PAL[k], zorder=3)
    junk = rng.uniform(-0.9, 0.9, (6, 2))
    ax.scatter(junk[:, 0], junk[:, 1], s=8, color="0.7", marker="x")
    ax.set(xlim=(-1, 1), ylim=(-0.75, 0.75), aspect="equal")
    clean(ax)


def mini_naming(ax):
    x = np.arange(8)
    ax.plot(x, np.zeros(8), color="0.5", lw=1)
    ax.scatter(x, np.zeros(8), s=22, color=PAL[1], zorder=3)
    for i in x[::2]:
        ax.text(i, 0.35, f"A'{i + 1}", ha="center", fontsize=6.5)
    ax.plot(x + 0.35, np.full(8, -0.45), color="0.4", ls="--", lw=1)
    ax.text(3.5, -0.85, "plan: names, not positions", ha="center", fontsize=6.5, color="0.35")
    ax.set(xlim=(-0.8, 8.2), ylim=(-1.1, 0.8))
    clean(ax)


def mini_glass(ax, values=None):
    from nilearn import plotting
    from nilearn.datasets import load_mni152_brain_mask
    from nilearn.image import coord_transform

    mask = load_mni152_brain_mask()
    inv = np.linalg.inv(mask.affine)
    m = mask.get_fdata() > 0
    pts, shaft = [], []
    targets = [(-25, 10, 0), (-30, -20, -15), (-35, -50, 10), (-30, 30, 20), (30, -15, -12), (35, -55, 20),
               (30, 35, 10), (40, 5, -28)]
    for k, t in enumerate(targets):
        d = np.array([np.sign(t[0]), 0.1 * (k % 3 - 1), 0.05])
        d /= np.linalg.norm(d)
        for c in range(10):
            p = np.asarray(t, float) + d * 3.5 * c
            i, j, l = np.round(coord_transform(*p, inv)).astype(int)
            if m[i, j, l]:
                pts.append(p)
                shaft.append(k)
    pts, shaft = np.array(pts), np.array(shaft)
    disp = plotting.plot_glass_brain(None, display_mode="z", axes=ax, annotate=False, alpha=0.45)
    if values is None:
        for k in np.unique(shaft):
            disp.add_markers(pts[shaft == k], marker_color=PAL[k % len(PAL)], marker_size=7)
    else:
        v = (5 * np.exp(-np.sum((pts - np.array([-30, -20, -12])) ** 2, 1) / 400)
             - 4 * np.exp(-np.sum((pts - np.array([33, -50, 18])) ** 2, 1) / 400))
        sig = np.abs(v) > 1.2
        disp.add_markers(pts[~sig], marker_color="0.6", marker_size=5)
        disp.add_markers(pts[v > 1.2], marker_color="#CC3311", marker_size=12)
        disp.add_markers(pts[v < -1.2], marker_color="#2166AC", marker_size=12)


def mini_anat(ax):
    rows = [("contact", "MNI (mm)", "label"), ("A'1", "-27  -21  -14", "hippocampus"),
            ("A'2", "-31  -21  -14", "hippocampus"), ("A'3", "-34  -21  -13", "white matter")]
    for i, r in enumerate(rows):
        y = 0.86 - i * 0.2
        for x, t in zip((0.02, 0.27, 0.66), r):
            ax.text(x, y, t, fontsize=6.3, family="monospace", weight="bold" if i == 0 else "normal",
                    transform=ax.transAxes, va="center")
    ax.axhline(0.76, color="0.6", lw=0.6)
    ax.text(0.02, 0.0, "and qc/index.html", fontsize=6.3, color="#AA3377", transform=ax.transAxes)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    clean(ax)


# --------------------------------------------------------------------------- #
# mini plots: preprocessing
# --------------------------------------------------------------------------- #

T = np.linspace(0, 2, 800)
TRACES = rng.normal(0, 1, (6, T.size)).cumsum(axis=1) * 0.05 + rng.normal(0, 0.25, (6, T.size))


def mini_raw(ax):
    x = TRACES.copy()
    x[2, 300:315] += 4
    x[4] *= 0.02
    for i, tr in enumerate(x):
        ax.plot(T, tr - tr.mean() - 2.2 * i, lw=0.5, color="0.2")
    clean(ax)


def mini_step01(ax):
    names = ["op01", "op02", "op03", "op04", "op05", "op06"]
    for i, tr in enumerate(TRACES):
        ax.plot(T[100:700], tr[100:700] - tr.mean() - 2.2 * i, lw=0.5, color="#4477AA")
        ax.text(0.17, -2.2 * i, names[i], fontsize=5.5, ha="right", va="center", family="monospace")
    ax.set_xlim(-0.05, 2)
    clean(ax)


def mini_step02(ax):
    rng2 = np.random.default_rng(3)
    on = np.cumsum(rng2.uniform(1.0, 2.5, 9))
    ax.vlines(on, 0.6, 1.0, color="#4477AA", lw=1.4)
    beh = np.delete(on, 5) + 0.05
    ax.vlines(np.delete(on, 5), -1.0, -0.6, color="0.25", lw=1.4)
    for k, t in enumerate(on):
        if k == 5:
            continue
        ax.plot([t, t], [-0.55, 0.55], color="0.75", lw=0.6, ls=":")
    ax.vlines(on[5], 0.6, 1.0, color="#EE6677", lw=1.6)
    ax.text(on[5], 0.0, "×", color="#EE6677", ha="center", va="center", fontsize=9, weight="bold")
    ax.text(on[0] - 0.3, 0.8, "triggers", fontsize=6, ha="right", va="center")
    ax.text(on[0] - 0.3, -0.8, "behaviour", fontsize=6, ha="right", va="center")
    ax.set(xlim=(on[0] - 3.4, on[-1] + 0.4), ylim=(-1.3, 1.3))
    _ = beh
    clean(ax)


def mini_step03(ax):
    z = rng.normal(0, 1, 18)
    z[[4, 13]] = [7.5, -0.2]
    z[13] = 8.5
    ax.axhline(5, color="0.5", ls="--", lw=0.7)
    bad = z > 5
    ax.scatter(np.flatnonzero(~bad), z[~bad], s=9, color="0.45")
    ax.scatter(np.flatnonzero(bad), z[bad], s=16, color="#EE6677")
    ax.text(17.5, 5.4, "bad", fontsize=6, color="#EE6677", ha="right")
    ax.set(ylim=(-3, 10))
    clean(ax)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("0.7")


def mini_bids(ax):
    lines = ["sub-01/ses-01/ieeg/", "  ├ channels.tsv", "  ├ electrodes.tsv",
             "  ├ events.tsv", "  └ *_ieeg.edf"]
    for i, t in enumerate(lines):
        ax.text(0.04, 0.88 - i * 0.19, t, fontsize=6.4, family="monospace", transform=ax.transAxes,
                va="center", weight="bold" if i == 0 else "normal")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    clean(ax)


def hga_epochs(n=30):
    t = np.linspace(-0.5, 1.0, 150)
    resp = np.exp(-((t - 0.3) ** 2) / 0.02)
    ep = rng.normal(0, 0.6, (n, t.size)) + resp * rng.uniform(1.0, 2.5, (n, 1))
    return t, ep


T_EP, EP = hga_epochs()


def mini_step05_B(ax):
    ax.imshow(EP, aspect="auto", cmap="magma", extent=[T_EP[0], T_EP[-1], 0, len(EP)],
              origin="lower", vmin=-1, vmax=3)
    ax.axvline(0, color="w", lw=0.8)
    ax.text(-0.45, len(EP) - 4, "A1-A2", color="w", fontsize=6, family="monospace")
    clean(ax)


def mini_step06(ax):
    for i in range(12):
        bad = i in (3, 9)
        ax.plot(T_EP, EP[i] * 0.25 - i, lw=0.6 if not bad else 0.9, color="#EE6677" if bad else "0.35")
    ax.axvline(0, color="0.6", lw=0.6)
    clean(ax)


# --------------------------------------------------------------------------- #
# mini plots: analysis library (through the library itself)
# --------------------------------------------------------------------------- #

def mini_ied(ax):
    t = np.linspace(0, 4, 1600)
    x = rng.normal(0, 1, t.size)
    for s in (0.6, 1.9, 3.1):
        i = int(s / 4 * t.size)
        x[i:i + 18] += 9 * np.sin(np.pi * np.arange(18) / 18)
        ax.plot(s + 0.02, 12, "v", color="#EE6677", ms=4)
    ax.plot(t, x, lw=0.45, color="0.2")
    ax.set_ylim(-6, 15)
    clean(ax)


def mini_hga(ax):
    from seegma.preprocess import baseline_normalise
    t = np.linspace(-0.6, 0.8, 200)
    hit = np.exp(-((t - 0.25) ** 2) / 0.02) * 4 + 1 + rng.normal(0, 0.15, (40, t.size)) ** 2
    miss = 1 + rng.normal(0, 0.15, (40, t.size)) ** 2
    for d, col in ((hit, "#4477AA"), (miss, "#EE6677")):
        db = baseline_normalise(d[:, None, :], t, baseline=(-0.4, -0.05), mode="db")[:, 0]
        ax.plot(t, db.mean(0), color=col, lw=1.2)
    ax.axvspan(-0.4, -0.05, color="0.88", zorder=0)
    ax.axvline(0, color="0.5", lw=0.6)
    clean(ax)


def mini_spectrum(ax):
    from seegma.spectral import spectral_parameters, welch_psd
    sf = 256.0
    x = np.cumsum(rng.normal(size=(2, int(60 * sf))), axis=1)
    x += 25 * np.sin(2 * np.pi * 10 * np.arange(x.shape[1]) / sf)
    par = spectral_parameters(x, sf, bands={"a": (3.0, 13.0), "b": (13.0, 40.0)})
    psd, f = welch_psd(x, sf, fmin=3, fmax=40)
    ax.plot(np.log10(f), np.log10(psd.mean(0)), color="0.2", lw=1)
    ax.plot(np.log10(f), par["aperiodic_offset"] - par["aperiodic_exponent"] * np.log10(f), color="#EE6677",
            ls="--", lw=1)
    ax.text(0.97, 0.88, "1/f fit", color="#EE6677", fontsize=6, transform=ax.transAxes, ha="right")
    clean(ax)


def mini_tmap(ax):
    from scipy.ndimage import gaussian_filter
    tm = gaussian_filter(rng.normal(0, 1, (12, 60)), 1.0) * 1.5
    tm[3:7, 25:45] += 3
    ax.imshow(tm, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4, origin="lower")
    ax.contour((tm > 2.2).astype(float), levels=[0.5], colors="k", linewidths=0.7)
    clean(ax)


def mini_gen(ax):
    n = 30
    g = 0.5 + rng.normal(0, 0.04, (n, n))
    for i in range(4, 12):
        g[i, i] = 0.92
    g[17:28, 17:28] = 0.85 + rng.normal(0, 0.03, (11, 11))
    ax.imshow(g, cmap="RdBu_r", vmin=0.2, vmax=0.8, origin="lower")
    ax.set_xlabel("test time", fontsize=5.5, labelpad=1)
    ax.set_ylabel("train", fontsize=5.5, labelpad=1)
    clean(ax)


# --------------------------------------------------------------------------- #
# layout
# --------------------------------------------------------------------------- #

STAGES = {
    "Electrode localisation": [
        ("Post-implant CT + T1", "the inputs", mini_ct),
        ("Coregister", "CT into T1 space", mini_coreg),
        ("Detect & group", "contacts → electrodes", mini_shafts),
        ("Name", "from the plan / IntrAnat", mini_naming),
        ("FreeSurfer + MNI", "labels, MNI coordinates", mini_glass),
        ("Anatomy file", "anat.csv + QC report", mini_anat),
    ],
    "Preprocessing pipeline": [
        ("Raw recording", "Micromed / EDF", mini_raw),
        ("01  Clean & export", "select, rename, crop", mini_step01),
        ("02  Triggers", "match the behaviour", mini_step02),
        ("03  Channel quality", "mark bad channels", mini_step03),
        ("04  iEEG-BIDS", "signal + anatomy + events", mini_bids),
        ("05  Stages, bands", "sleep, bipolar, envelopes", mini_step05_B),
        ("06  Epoch review", "task recordings", mini_step06),
    ],
    "Analysis library": [
        ("Clean", "channels, trials, discharges", mini_ied),
        ("High gamma", "envelope, dB baseline", mini_hga),
        ("Spectra", "1/f, oscillations, coupling", mini_spectrum),
        ("Statistics", "clusters, patients, bounds", mini_tmap),
        ("Multivariate", "decoding, RSA, FIR", mini_gen),
        ("Figures", "brain maps, time courses", lambda ax: mini_glass(ax, values=True)),
    ],
}


def box_positions(n):
    w = (X1 - X0 - (n - 1) * GAP) / n
    return [(X0 + i * (w + GAP), w) for i in range(n)], w


def to_fig(x, y, w, h):
    return [x / W, y / H, w / W, h / H]


def main():
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set(xlim=(0, W), ylim=(0, H))
    bg.axis("off")

    bg.text(X0 - 0.6, 8.55, "sEEGma", fontsize=22, weight="bold", va="center")
    bg.text(X0 + 1.55, 8.52, "from implanted electrodes to a group result", fontsize=14, color="0.35",
            va="center")

    centres = {}
    for lane, (col, fill, y0, sub) in LANES.items():
        bg.add_patch(FancyBboxPatch((0.25, y0), 0.42, BOX_H, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=col, ec="none"))
        bg.text(0.46, y0 + BOX_H / 2, lane, rotation=90, ha="center", va="center", color="w",
                fontsize=9.5, weight="bold")
        bg.text(X1, y0 + BOX_H + 0.06, sub, fontsize=9, color=col, va="bottom", ha="right", style="italic")
        stages = STAGES[lane]
        pos, w = box_positions(len(stages))
        for i, ((title, caption, draw), (x, _)) in enumerate(zip(stages, pos)):
            bg.add_patch(FancyBboxPatch((x, y0), w, BOX_H, boxstyle="round,pad=0,rounding_size=0.10",
                                        fc=fill, ec=col, lw=1.2))
            bg.text(x + w / 2, y0 + BOX_H - 0.22, title, ha="center", va="center", fontsize=10.5,
                    weight="bold", color="0.1")
            bg.text(x + w / 2, y0 + 0.19, caption, ha="center", va="center", fontsize=8.5, color="0.3")
            ax = fig.add_axes(to_fig(x + 0.12, y0 + 0.40, w - 0.24, BOX_H - 0.82))
            ax.set_facecolor("none")
            draw(ax)
            if i:
                bg.annotate("", xy=(x - 0.02, y0 + BOX_H / 2), xytext=(x - GAP + 0.02, y0 + BOX_H / 2),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))
            centres[(lane, i)] = (x + w / 2, y0, y0 + BOX_H)

    def link(a, b, label, col):
        xa, ya, _ = centres[a]
        xb, _, yb = centres[b]
        ym = ya - 0.22
        bg.plot([xa, xa, xb], [ya, ym, ym], color=col, lw=1.6, solid_capstyle="round")
        bg.annotate("", xy=(xb, yb + 0.01), xytext=(xb, ym + 0.01),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))
        bg.text((xa + xb) / 2, ym + 0.05, label, ha="center", va="bottom", fontsize=8, color=col,
                weight="bold", family="monospace",
                bbox=dict(fc="white", ec="none", pad=1.2))

    link(("Electrode localisation", 5), ("Preprocessing pipeline", 4), "anat.csv", "#AA3377")
    link(("Preprocessing pipeline", 4), ("Analysis library", 0), "iEEG-BIDS dataset", "#4477AA")

    # all three rest on one package and one environment
    bg.add_patch(FancyBboxPatch((0.25, 0.62), X1 - 0.25, 0.50, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="0.93", ec="0.55", lw=1.0))
    bg.text(0.46, 0.87, "library/seegma", fontsize=10.5, weight="bold", va="center", family="monospace",
            color="0.15")
    bg.text(2.55, 0.87, "one package under all three:  localisation · io · naming · triggers · bids · "
            "preprocess · sleep · spectral · connectivity · stats · decoding · rsa · fir · spikes · viz",
            fontsize=8.8, va="center", color="0.25")
    bg.text(X1 - 0.15, 0.87, "one conda environment:  seegma", fontsize=8.8, va="center", ha="right",
            color="0.25", style="italic")
    for x in (X0 + 1.2, (X0 + X1) / 2, X1 - 1.2):
        bg.annotate("", xy=(x, 1.28), xytext=(x, 1.13), arrowprops=dict(arrowstyle="-", color="0.55",
                    lw=1.0, ls=(0, (2, 2))))
    bg.text(X0, 0.32, "Every panel is drawn from synthetic data. "
            "Re-generate with  python docs/slides/make_slides.py", fontsize=7.5, color="0.5")
    bg.text(X1, 0.32, "gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma", fontsize=7.5,
            color="0.5", ha="right")

    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"seegma_overview.{ext}"), dpi=200 if ext == "png" else None,
                    facecolor="white")
        print("wrote", f"seegma_overview.{ext}")


# --------------------------------------------------------------------------- #
# technical slides: one per lane, 2 x 3 boxes with the script and the method
# --------------------------------------------------------------------------- #

def mini_detect(ax):
    """Intensity histogram of a CT: the threshold sits halfway between the brain's median and
    the upper tail."""
    vals = np.r_[rng.normal(40, 12, 200000), rng.normal(1100, 250, 6000), rng.normal(2600, 150, 400)]
    h, e = np.histogram(vals, bins=120, range=(-100, 3200))
    ax.fill_between(e[:-1], np.log10(h + 1), step="post", color="0.75")
    med, tail = 40.0, 2600.0
    for x, lab, col in ((med, "brain\nmedian", "0.3"), (tail, "upper\ntail", "0.3"),
                        ((med + tail) / 2, "threshold", "#EE6677")):
        ax.axvline(x, color=col, lw=1.1, ls="--" if col != "#EE6677" else "-")
        ax.text(x + 40, 4.6, lab, fontsize=6, color=col, va="top")
    ax.set(ylim=(0, 5), xlim=(-150, 3200))
    clean(ax)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("0.7")
    ax.set_xlabel("CT intensity (height: log count)", fontsize=6, labelpad=1)


TECH = {
    "localisation": dict(
        lane="Electrode localisation",
        title="Electrode localisation",
        sub="localisation/generate_anatomy_file.py + cfg_anatomy.py  (or  seegma-localise <subject>.toml)  ·  once per patient  ·  FreeSurfer 8, seegma.localisation",
        io=("post-implant CT, pre-implant T1 (NIfTI / DICOM), a naming reference",
            "<subject>_anat.csv (IntrAnat format)  +  qc/index.html"),
        boxes=[
            ("1  Inputs & brain mask", "inputs · brainmask", mini_ct, [
                "header checks: placeholder headers (left-right mirror), anisotropic voxels, a T1 cropped through the brain",
                "brain mask with SynthStrip (mri_synthstrip, about 10 s)",
                "all later steps work in the T1's scanner space, in mm"]),
            ("2  Coregistration", "coregister", mini_coreg, [
                "one 4 x 4 matrix: CT voxel -> T1 scanner mm",
                "four methods: shared voxel grid; BrainVISA's own .trm/.minf transforms (archived IntrAnat CTs); FreeSurfer mri_coreg (rigid); or a given matrix",
                "the CT then only contributes its intensities"]),
            ("3  Contact detection", "detect", mini_detect, [
                "CT smoothed (0.5 mm); local maxima at least 1.5 mm apart",
                "threshold from the image itself: halfway between the brain's median and the upper intensity tail",
                "kept within 6 mm of the brain mask",
                "output: an unordered cloud of candidate contacts"]),
            ("4  Contacts to electrodes", "shafts", mini_shafts, [
                "seeds: triplets of collinear, regularly spaced points, grown into lines and followed along bends",
                "depth filter: deepest contact at least 5 mm inside the brain",
                "electrode-model catalogue slid along each lead (else one pitch per lead): hidden contacts and contact count",
                "oriented (contact 1 deepest), anchor bolt trimmed, metal tracked past the last peak"]),
            ("5  Naming", "name", mini_naming, [
                "reference: ROSA plan, IntrAnat export, Brno workbook, UAB table, VERA, or a CSV",
                "similarity registration: 48 signed axis permutations, trimmed ICP, scale bounded 0.8-1.3",
                "one-to-one shaft matching (Hungarian), affine refit, unambiguous second pass",
                "the reference gives names, numbering and counts, never positions"]),
            ("6  Anatomy & QC", "recon_all · hcp · anat · qc · benchmark", mini_glass, [
                "FreeSurfer 8 recon-all (1-3 h): surfaces, Destrieux, DKT, ASEG",
                "HCP-MMP1 from fsaverage to the patient (mri_surf2surf, mri_aparc2aseg)",
                "labels in native space, nearest grey matter within 5 mm; MNI152NLin2009cAsym through the SynthMorph warp",
                "each contact's kind: detected, interpolated, tracked, tube, extrapolated, external"]),
        ]),
    "preprocessing": dict(
        lane="Preprocessing pipeline",
        title="Preprocessing pipeline",
        sub="preprocessing/step01-06 + cfg.py + preproc table  ·  once per recording  ·  signal work in seegma (io, naming, triggers, preprocess, bids)",
        io=("Micromed .TRC, EDF or BCI2000 .dat; the behaviour file; the anatomy file",
            "an iEEG-BIDS dataset; bipolar band-envelope epochs (tasks) or continuous envelopes (nights)"),
        boxes=[
            ("01  Clean & export", "step01_clean_and_export_edf.py", mini_step01, [
                "header-only read; optional crop in a window, saved and redrawn",
                "channels kept from cfg.dict_chans and the anatomy file; names normalised (o'1 -> op01); electrode names paired with the anatomy file once per subject, validated by you",
                "NaNs and extreme samples interpolated; polyphase FIR down-sampling; EDF written in RAM-sized chunks"]),
            ("02  Triggers & behaviour", "step02_get_and_analyze_triggers.py", mini_step02, [
                "events from annotations and stimulus channels (made 0/1 with 60/40 % hysteresis)",
                "trials validated against cfg.correct_sequence",
                "behaviour paired with the triggers block by block (dynamic programming): a missing trigger costs one trial",
                "issues file; missing or extra triggers corrected in a table or a window",
                "no event dropped: each keeps its behavioural trial and status"]),
            ("03  Channel quality", "step03_check_channels_quality.py", mini_step03, [
                "300-s chunks: flat, NaN, dead (< 0.1 x median amplitude), loud (>= 10 x) or noisy (pyprep >= 3 x median) contacts",
                "bad when bad in > 20 % of chunks; the IEDs left to step06 (no contact rejected on them)",
                "drawn, rejecting nothing: neighbour correlation, spectrum shape, 1/f slope",
                "review: click or drag on the figures and the PSD, then the MNE browser",
                "marked, never removed; a reason per channel"]),
            ("04  iEEG-BIDS", "step04_create_bids_dataset.py", mini_bids, [
                "mne-bids: the EDF of step01 copied byte for byte",
                "channels.tsv (bad channels, what was interpolated); electrodes.tsv in mm and the coordinate space, from the anatomy file",
                "events.tsv: every event with its trial, status and behaviour",
                "stops if the anatomy file or cfg.py no longer match the copy"]),
            ("05  Stages, bipolar & bands", "step05_A_* · step05_B_*", mini_step05_B, [
                "A, nights: sleep stage per 30-s epoch, by SleepSEEG (sEEG) and YASA (scalp); within 1 % of MATLAB on one night",
                "B: line notch; bipolar montage skipping bad contacts; Hilbert envelope of each band of cfg.freqs",
                "B, tasks: baseline ends where the filter leak is < 5 %; dB, ratio or %; one -epo.fif per band",
                "B, nights: dB against a period or a sliding window, stages annotated"]),
            ("06  Epoch review", "step06_check_epochs_quality.py", mini_step06, [
                "proposed on the bipolar signal, never the envelope: out of bounds (median + 6 robust SD) on a share of the channels",
                "channels with an evoked response do not vote, so a large response cannot propose its epoch; reviewed in the MNE viewer",
                "each decision numbered, kept in a table, the last one reused on the next run if you choose",
                "step05_B's files rewritten without them (_clean-NN-epo.fif)"]),
        ]),
    "library": dict(
        lane="Analysis library",
        title="Analysis library",
        sub="import seegma  ·  library/seegma/  ·  arrays in, arrays or tables out  ·  no study-specific code  ·  docstring examples run as tests",
        io=("a bipolar recording or epochs, sampling rate, channel names (BIDS, via the pipeline)",
            "statistics, tables and figures"),
        boxes=[
            ("Cleaning", "preprocess.data_quality · epochs · ied", mini_ied, [
                "bad channels as step03: flat, dead (< 0.1 x median amplitude), loud (>= 10 x) or noisy (pyprep >= 3 x) in > 20 % of the chunks",
                "bad trials on the broadband: per contact, median + 6 robust SD of the peak",
                "discharges: Janca's envelope-distribution detector or AiED (template matching + ResNet-18 on spectrograms), bipolar, common-average or common-median montage"]),
            ("High gamma & baseline", "preprocess.envelope · baseline", mini_hga, [
                "70-150 Hz in 20-Hz sub-bands, 10-Hz hop; Butterworth order 4, second-order sections, zero phase",
                "Hilbert amplitude, each sub-band normalised by its mean, filtered continuous then epoched",
                "dB against each trial's baseline (20 log10 of the amplitude)",
                "baseline end measured from the filter's backward leak"]),
            ("Spectra & connectivity", "spectral · connectivity", mini_spectrum, [
                "Welch PSD (2-s windows); band power averaged in dB",
                "specparam: aperiodic exponent and offset, periodic power per band",
                "Morlet time-frequency power",
                "coh, imcoh, PLI, wPLI, debiased wPLI, dPLI, PSI in one cross-spectral pass; epoch-shuffled surrogate null"]),
            ("Statistics", "stats.ols · cluster · group · lmm · multitest · injection", mini_tmap, [
                "exact OLS for every channel x time point in one solve",
                "sign-flip cluster / TFCE permutation over channels x time; p_fwe and p_fwe_time",
                "group_signflip: one number per channel, whole patients flipped; p_fwe or p_fdr; prevalence inference",
                "group_lmm: the trials in one mixed model, a slope per patient, Satterthwaite test",
                "injection of the real response: the minimum detectable effect"]),
            ("Multivariate", "decoding · rsa · fir", mini_gen, [
                "shrinkage LDA (Ledoit-Wolf), AUC on pooled out-of-fold scores, label-permutation null re-running the whole CV",
                "time-resolved decoding and temporal generalisation",
                "crossnobis RDMs (split-half CV, Ledoit-Wolf whitening), regression on model RDMs",
                "lagged FIR encoding models, checked by VIF and contrast efficiency"]),
            ("Files, sleep, figures, units", "io · naming · bids · sleep · viz · spikes", lambda ax: mini_glass(ax, values=True), [
                "readers, chunked EDF export (Micromed, EDF, BCI2000), naming, triggers, BIDS: what the steps run",
                "behaviour-to-trigger alignment by dynamic programming",
                "2D (nilearn) and 3D (fsaverage) brain maps, non-significant channels dimmed; time courses from the tested model",
                "sleep stages: SleepSEEG (sEEG), YASA (scalp); spindles, slow waves and whether stimuli evoke them",
                "multi-unit crossings, ISI and waveform QC"]),
        ]),
}


def wrapped(lines, width):
    import textwrap
    out = []
    for line in lines:
        out += textwrap.wrap(line, width=width, initial_indent="• ", subsequent_indent="   ")
    return out


def technical(key):
    spec = TECH[key]
    col, fill = LANES[spec["lane"]][:2]
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set(xlim=(0, W), ylim=(0, H))
    bg.axis("off")

    bg.add_patch(FancyBboxPatch((0.35, 8.25), 0.12, 0.55, boxstyle="square,pad=0", fc=col, ec="none"))
    bg.text(0.65, 8.62, spec["title"], fontsize=22, weight="bold", va="center")
    bg.text(0.65, 8.28, spec["sub"], fontsize=10, color="0.35", va="center", family="monospace")
    bg.text(0.65, 7.86, "in:", fontsize=9.5, color=col, weight="bold", va="center")
    bg.text(0.98, 7.86, spec["io"][0], fontsize=9.5, color="0.25", va="center")
    bg.text(8.4, 7.86, "out:", fontsize=9.5, color=col, weight="bold", va="center")
    bg.text(8.85, 7.86, spec["io"][1], fontsize=9.5, color="0.25", va="center")

    x0, x1, gap, bw, bh = 0.35, 15.65, 0.40, None, 3.32
    bw = (x1 - x0 - 2 * gap) / 3
    rows = [4.12, 0.42]
    pos = [(x0 + c * (bw + gap), rows[r]) for r in range(2) for c in range(3)]
    for i, ((title, script, draw, bullets), (x, y)) in enumerate(zip(spec["boxes"], pos)):
        bg.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.10",
                                    fc=fill, ec=col, lw=1.3))
        bg.text(x + 0.2, y + bh - 0.28, title, fontsize=13, weight="bold", va="center", color="0.1")
        bg.text(x + 0.2, y + bh - 0.6, script, fontsize=8.8, family="monospace", color=col, va="center")
        ax = fig.add_axes(to_fig(x + 0.18, y + 0.35, 1.75, bh - 1.2))
        ax.set_facecolor("none")
        draw(ax)
        lines = wrapped(bullets, 41)
        if len(lines) > 13:
            raise ValueError(f"{title}: {len(lines)} lines of text, 13 fit")
        for k, line in enumerate(lines):
            bg.text(x + 2.12, y + bh - 0.92 - k * 0.182, line, fontsize=9.6, color="0.15", va="top")
        if i % 3:                                         # arrow from the box on the left
            bg.annotate("", xy=(x - 0.03, y + bh / 2), xytext=(x - gap + 0.03, y + bh / 2),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))
    # row 1 -> row 2: down from box 3, left along the gap, down into box 4
    xa = pos[2][0] + bw / 2
    xb = pos[3][0] + bw / 2
    ym = (rows[1] + bh + rows[0]) / 2
    bg.plot([xa, xa, xb], [rows[0], ym, ym], color=col, lw=1.6)
    bg.annotate("", xy=(xb, rows[1] + bh + 0.01), xytext=(xb, ym + 0.01),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))

    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"seegma_{key}.{ext}"), dpi=200 if ext == "png" else None,
                    facecolor="white")
    plt.close(fig)
    print("wrote", f"seegma_{key}.svg/.pdf/.png")


if __name__ == "__main__":
    main()
    for key in TECH:
        technical(key)
