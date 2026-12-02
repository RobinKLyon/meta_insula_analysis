"""qc.py — quality checks and figures for one subject, and across subjects.

Automatic checks (`input_checks`, `mni_tissue_check`) return warnings rather than
failing, because each one flags something a human should look at:

* header problems (`coreg.check_header`) — the archived Grenoble CTs carried a
  placeholder header that mirrors left and right;
* a brain truncated by the image's field of view — two Brno MRIs were cropped
  through the brain, which degraded FreeSurfer near the cut and broke MNI
  normalisation;
* a spin-echo T1 (`t1_sequence_check`, TE above 10 ms) and, once recon-all has run, a
  small or thin cortex (`freesurfer_stats_check`) — the UAB planning scan is a T1 spin
  echo: recon-all runs without error on it and gives about half the cortex;
* contacts losing their tissue class in MNI — on 13 subjects, 75-89 % of
  cortex/white-matter contacts keep their class against the MNI152NLin2009cAsym
  template's own segmentation; the truncated P9 kept 52 %, and UAB patient P14 58 % with a
  spin-echo T1 that FreeSurfer reconstructed with half the cortex (87 % with an MPRAGE). The
  check compares the patient's segmentation with the template's, so it measures the
  reconstruction as much as the warp.

Figures (all written to the subject's `qc/` folder, browsable through `index.html`):

``coregistration.png``  CT metal over the T1 in three planes — the first thing to
                        check, including left/right
``leads.png``           every shaft resliced along its own axis THROUGH THE CT, so the
                        metal of the image is what is seen (red outline: the metal
                        threshold); detected contacts as crosses (squares when placed by
                        the lead model rather than seen in the CT), and the naming
                        reference as rings when one exists
``naming.png``          fit of each named shaft to its reference, which pass named it,
                        numbering-direction agreement, spacing regularity
``glass_mni.png``       contacts on an MNI glass brain
``benchmark.png``       when a native reference exists: the error of every contact by
                        electrode, its distribution, and the contacts each side has
"""

from __future__ import annotations

import html
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from ..version import code_version, stamp  # noqa: E402
from . import coreg  # noqa: E402
from .surface import SURFACE_KINDS, lead_shape  # noqa: E402

OURS, REF = "#e377c2", "#17becf"


# ---------------------------------------------------------------------------
# automatic checks
# ---------------------------------------------------------------------------

def fov_truncation(mask_img, min_voxels=200):
    """Brain-mask voxels on each face of the volume; faces above `min_voxels` suggest a
    field of view or crop that cuts through the brain."""
    m = np.asarray(mask_img.dataobj) > 0
    faces = {"x-": m[0].sum(), "x+": m[-1].sum(), "y-": m[:, 0].sum(), "y+": m[:, -1].sum(),
             "z-": m[:, :, 0].sum(), "z+": m[:, :, -1].sum()}
    return {k: int(v) for k, v in faces.items()}, [k for k, v in faces.items() if v >= min_voxels]


# a T1-weighted gradient echo (MPRAGE, SPGR/FSPGR, "3D T1") has TE 2-5 ms; a T1-weighted spin echo
# (TSE, the UAB planning scan "AX 3D T1 HR 1.4 PRE") has TE 10-20 ms, and FreeSurfer gives it half a cortex
SPIN_ECHO_TE_MS = 10.0
# a TR this short is a gradient echo (a spin echo needs hundreds of ms): what decides when the TE is not recorded
GRADIENT_ECHO_TR_S = 0.05
# what recon-all gave 10 UAB patients with a gradient-echo T1 (cortex 396-556 ml, mean thickness
# 2.29-2.68 mm) and 2 with a spin echo (208-219 ml, 1.54-1.67 mm); below these, the T1 is to blame
CORTEX_MIN_ML, THICKNESS_MIN_MM = 300.0, 2.0


def t1_sequence(t1_path):
    """TE (ms), TR (s), TI (ms) and DICOM ScanningSequence of the T1, from what its file keeps of them: the
    BIDS JSON beside it (<name>.json, written by dcm2niix), else the header's description, where dcm2niix
    writes 'TE=19;...'. A value nothing records is None, and `source` says where the others came from."""
    stem = t1_path[:-7] if t1_path.endswith(".nii.gz") else os.path.splitext(t1_path)[0]
    seq = dict(te_ms=None, tr_s=None, ti_ms=None, scanning_sequence=None, source="")
    if os.path.isfile(stem + ".json"):
        with open(stem + ".json") as f:
            meta = json.load(f)
        ms = lambda k: round(meta[k] * 1000, 3) if isinstance(meta.get(k), (int, float)) else None  # noqa: E731
        scanning = meta.get("ScanningSequence")
        seq.update(te_ms=ms("EchoTime"), tr_s=meta.get("RepetitionTime"), ti_ms=ms("InversionTime"),
                   scanning_sequence="\\".join(scanning) if isinstance(scanning, list) else scanning,
                   source=os.path.basename(stem + ".json"))
    if seq["te_ms"] is None and os.path.isfile(t1_path):
        try:
            descrip = np.asarray(nib.load(t1_path).header["descrip"]).item()
        except (KeyError, TypeError, ValueError):        # a .mgz has no description
            descrip = b""
        match = re.search(r"TE=([\d.]+)", descrip.decode("latin-1") if isinstance(descrip, bytes) else str(descrip))
        if match:
            seq.update(te_ms=float(match.group(1)), source=seq["source"] or "NIfTI header (descrip)")
    if seq["tr_s"] is None and os.path.isfile(t1_path) and t1_path.endswith((".nii", ".nii.gz")):
        tr = float(nib.load(t1_path).header["pixdim"][4])
        if 0 < tr < GRADIENT_ECHO_TR_S:             # dcm2niix's TR, in s; 1 or 0 is the default of the others
            seq.update(tr_s=tr, source=seq["source"] or "NIfTI header (pixdim)")
    return seq


def t1_sequence_check(seq):
    """A warning when the T1 is a spin echo (TE above SPIN_ECHO_TE_MS, or a ScanningSequence SE without GR):
    FreeSurfer puts the white surface close to the pial one and the cortical labels go wrong."""
    scanning = str(seq.get("scanning_sequence") or "").upper()
    spin = ((seq.get("te_ms") or 0) > SPIN_ECHO_TE_MS
            or ("SE" in scanning.split("\\") and "GR" not in scanning.split("\\")))
    if not spin:
        return []
    found = ", ".join(f"{label} {seq[k]:g}{unit}" if isinstance(seq[k], (int, float)) else f"{label} {seq[k]}"
                      for k, label, unit in (("te_ms", "TE", " ms"), ("tr_s", "TR", " s"), ("ti_ms", "TI", " ms"),
                                             ("scanning_sequence", "sequence", "")) if seq.get(k))
    return [f"T1: a spin echo ({found}, from {seq['source']}) — FreeSurfer reconstructs it with about half "
            "the cortex, so the cortical labels (DKT, Destrieux, HCP-MMP1, grey/white) are unreliable; use a 3D "
            "gradient echo (MPRAGE, SPGR, TE 2-5 ms) of the same patient - docs/localisation/README.md, 'Which T1'"]


def freesurfer_stats_check(fs_subject_dir):
    """Cortical volume (stats/aseg.stats) and mean thickness (stats/?h.aparc.stats) of a finished recon-all,
    and a warning when they are below what a gradient-echo T1 gives (CORTEX_MIN_ML, THICKNESS_MIN_MM)."""
    stats = os.path.join(fs_subject_dir, "stats")

    def measure(name, key):
        path = os.path.join(stats, name)
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            match = re.search(rf"^# Measure [^,]+, {key}, [^,]+, ([\d.]+)", f.read(), re.M)
        return float(match.group(1)) if match else None

    cortex = measure("aseg.stats", "CortexVol")
    thickness = [t for t in (measure(f"{h}.aparc.stats", "MeanThickness") for h in ("lh", "rh")) if t is not None]
    report = dict(cortex_ml=round(cortex / 1000, 1) if cortex is not None else None,
                  mean_thickness_mm=[round(t, 2) for t in thickness])
    low = []
    if cortex is not None and cortex / 1000 < CORTEX_MIN_ML:
        low.append(f"a cortex of {cortex / 1000:.0f} ml")
    if thickness and min(thickness) < THICKNESS_MIN_MM:
        low.append(f"a mean thickness of {' / '.join(f'{t:.2f}' for t in thickness)} mm")
    warnings = [f"FreeSurfer: {' and '.join(low)} (an adult: about 400-550 ml and 2.3-2.8 mm) — most often a "
                "T1 that is not a 3D gradient echo; the cortical labels are unreliable (docs/localisation/README.md, "
                "'Which T1')"] if low else []
    return report, warnings


def input_checks(ct_img, t1_img, mask_img=None, t1_seq=None):
    warnings = coreg.check_header(ct_img, "CT") + coreg.check_header(t1_img, "T1")
    report = dict(ct_shape=list(ct_img.shape[:3]), ct_zooms=[float(z) for z in ct_img.header.get_zooms()[:3]],
                  t1_shape=list(t1_img.shape[:3]), t1_zooms=[float(z) for z in t1_img.header.get_zooms()[:3]],
                  ct_axcodes="".join(nib.aff2axcodes(ct_img.affine)),
                  t1_axcodes="".join(nib.aff2axcodes(t1_img.affine)))
    if t1_seq is not None:
        report["t1_sequence"] = t1_seq
        warnings += t1_sequence_check(t1_seq)
    if mask_img is not None:
        faces, cut = fov_truncation(mask_img)
        report["brain_on_fov_faces"] = faces
        if cut:
            warnings.append(f"T1: the brain touches the image edge on {cut} — the field of view or crop "
                            "cuts through the brain; FreeSurfer and MNI normalisation degrade near the cut")
    return report, warnings


def structure_class(name):
    low = str(name).lower()
    for s in ["hippocampus", "amygdala", "putamen", "caudate", "thalamus", "pallidum", "accumbens"]:
        if s in low:
            return s
    if "white" in low and "cerebral" in low:
        return "white"
    if low.startswith(("ctx-", "ctx_")) or ("cerebral" in low and "cortex" in low):
        return "cortex"
    return "other"


def mni_tissue_check(native_pts, mni_pts, fs_subject_dir, fs_home, lut, warn_below=0.70):
    """Fraction of cortex / white-matter contacts whose class in the subject's
    aparc+aseg is also their class at their MNI position in MNI152NLin2009cAsym's own
    segmentation (shipped with FreeSurfer 8, SynthMorph's target)."""
    from . import labels as L
    ref = nib.load(os.path.join(fs_home, "average", "mni_icbm152_nlin_asym_09c", "synthseg.t1.nii.gz"))
    nat = [structure_class(lut.get(int(v), "N/A"))
           for v in L.sample_labels(nib.load(os.path.join(fs_subject_dir, "mri", "aparc+aseg.mgz")), native_pts)]
    mni_cls = [structure_class(lut.get(int(v), "N/A")) for v in L.sample_labels(ref, mni_pts)]
    keep = [i for i, c in enumerate(nat) if c in ("cortex", "white")]
    frac = float(np.mean([nat[i] == mni_cls[i] for i in keep])) if keep else float("nan")
    warnings = []
    if keep and frac < warn_below:
        warnings.append(f"MNI: only {frac:.0%} of cortex/white contacts keep their tissue class after "
                        f"normalisation (typically 75-89 %). Check for a truncated field of view or a "
                        "badly reconstructed T1, e.g. a spin echo (docs/localisation/README.md, "
                        "'Which T1').")
    return dict(n=len(keep), tissue_preserved=frac), warnings


# ---------------------------------------------------------------------------
# sampling helpers
# ---------------------------------------------------------------------------

class Volume:
    """Trilinear sampling of an image at scanner-mm points through an explicit
    scanner -> voxel map (for the CT: the inverse of the coregistration)."""

    def __init__(self, data, scanner_to_voxel):
        self.data = np.asarray(data, np.float32)
        self.s2v = scanner_to_voxel

    def __call__(self, pts):
        pts = np.asarray(pts, float)
        v = nib.affines.apply_affine(self.s2v, pts.reshape(-1, 3)).T
        return ndimage.map_coordinates(self.data, v, order=1, mode="constant", cval=0).reshape(pts.shape[:-1])


def _frame(points, in_plane=False):
    """(centre, u along the points, v, w). `in_plane`: v in the plane the points bend in (their second
    principal axis), for a curved lead; otherwise v is the vertical, or the y axis for a vertical lead."""
    P = points[np.all(np.isfinite(points), axis=1)]
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c)
    u = vt[0]
    if in_plane and len(P) >= 3:
        return c, u, vt[1], np.cross(u, vt[1])
    ref = np.array([0, 0, 1.0]) if abs(u[2]) < 0.9 else np.array([0, 1.0, 0])
    v = ref - (ref @ u) * u
    v /= np.linalg.norm(v)
    return c, u, v, np.cross(u, v)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def reference_on_metal(contacts, ref_native, metal, threshold, tol_mm=1.5, radius_mm=1.0, min_contacts=2):
    """Warnings for the reference contacts that lie on metal of the CT farther than `tol_mm` from
    every contact of ours: contacts the CT shows and the localisation did not place there.

    `metal(points)` samples the CT in native mm (`Volume`); a reference contact is on metal when the
    CT reaches `threshold` within `radius_mm` of it (its centre, and that distance along each axis).
    On a matched lead the distance that counts is `tol_mm` or twice the lead's mean distance to its
    reference (`match_mm`), whichever is larger: a reference sitting 1-2 mm beside every lead
    (Gre_2026_QZAj, IntrAnat's own coregistration) says nothing about single contacts.
    A lead is reported from `min_contacts` such contacts, with their numbers: on a matched lead, a
    wrong electrode model (contacts 4-6 of a Dixi MM08-06B placed on the lead's body while the
    reference has them 16-32 mm on), or a numbering shifted by one; on a lead the naming left
    unmatched, metal that the detection missed. Reference contacts in the bone or outside the head,
    where a lead's outer contacts are extrapolated, show no metal and raise nothing.
    """
    out = []
    if ref_native is None or not len(ref_native):
        return out
    ours = contacts[contacts.kind != "external"] if "kind" in contacts else contacts
    tree = cKDTree(ours[["x", "y", "z"]].to_numpy(float)) if len(ours) else None
    named = set(contacts.shaft_name.dropna().astype(str)) if "shaft_name" in contacts else set()
    fit = {}
    if "match_mm" in contacts and "shaft_name" in contacts:
        fit = pd.to_numeric(contacts.groupby("shaft_name").match_mm.first(), errors="coerce").dropna().to_dict()
    shifts = np.r_[np.zeros((1, 3)), radius_mm * np.eye(3), -radius_mm * np.eye(3)]
    sheets = set(contacts[contacts.kind.isin(SURFACE_KINDS)].shaft_name.astype(str)) if "kind" in contacts else set()
    for lead, h in ref_native.groupby("shaft", sort=True):
        if lead in sheets:          # a grid is metal from end to end at the threshold (its wires); its reference,
            continue                # VERA's, lies on the pial surface: the share on metal says it (lead_checks)
        h = h.sort_values("num")
        P = h[["x", "y", "z"]].to_numpy(float)
        v = np.asarray(metal((P[:, None, :] + shifts[None, :, :]).reshape(-1, 3)), float).reshape(len(P), -1)
        on_metal = v.max(1) >= threshold
        tol = max(tol_mm, 2.0 * float(fit.get(lead, 0.0)))
        far = np.ones(len(P), bool) if tree is None else tree.query(P)[0] > tol
        bad = h.num.to_numpy()[on_metal & far]
        if len(bad) < min_contacts:
            continue
        where = ", ".join(str(int(k)) for k in bad)
        if lead in named:
            out.append(f"{lead}: {len(bad)} of its {len(P)} reference contacts ({where}) lie on metal more than "
                       f"{tol:.1f} mm from every contact of ours - the CT shows contacts there that were not "
                       f"placed: a wrong electrode model (the implantation file's, if there is one, is used "
                       f"when the catalogue holds it) or a numbering shifted by one - check the lead figure")
        else:
            out.append(f"{lead}: a reference lead no shaft matched, with metal under {len(bad)} of its {len(P)} "
                       f"contacts ({where}): the detection missed it - check the lead figure")
    return out


def two_spacings(contacts, uneven_models=(), min_steps=2, min_change_mm=1.0, min_rel=0.25, model_tol_mm=0.8,
                 skip=()):
    """{lead: what was seen} for the named leads in two spacings whose numbering the CT does not confirm.

    Two spacings: the contacts seen (`detected`, `axial`), the distance between two of them divided by
    the difference of their numbers, change along the lead by `min_change_mm` and `min_rel` of the larger
    (medians of at least `min_steps` steps on each side of the change), or the lead's fitted model is
    one of `uneven_models` ({name: offsets}, or names). Not confirmed: a contact placed where the CT shows
    none (an `interpolated` slot, or a deep end not `detected`), or two contacts seen, in the unevenly
    spaced part of the model or the step after it, whose distance is not the model's (`uneven_models` with
    offsets; by more than `model_tol_mm` or 5 %) but is that of the model's contacts one to three numbers
    further on or back: the numbering is shifted there. A distance no shift explains is not reported
    (Behnke-Fried leads: contacts 1 and 2 seen 1.9 to 2.2 mm apart, 3 mm in the catalogue, on six
    leads numbered as the reference). `skip`: leads laid out on the model the reference describes
    (`pipeline.reference_models`), which the QC names on their own.

    Ad-Tech's thalamic leads (RD16R-SP47X/48X/49X: 4, 6 or 8 contacts 3 mm apart, then 5 mm) whose 3 mm
    group the CT does not resolve came out with a contact placed where none is and numbered 1 or 2 off
    the reference (UAB ans028 04_RAI, 06_LOpMegI, 07_RpMFG, ans026 RPI): which of the three the lead is,
    the CT alone cannot always say. Others had every contact seen and the fitted model contradicting them
    (ans019 RpostCG, SP47X: its contacts 1 and 2 seen 2.0 mm apart; ans026 LPI, a Behnke-Fried model laid
    out from the outer end). Leads placed by hand or from their tube are left out.

    >>> c = pd.DataFrame(dict(shaft_name="A", number=range(1, 9), model="",
    ...                       kind=["detected"] * 4 + ["interpolated"] + ["detected"] * 3,
    ...                       x=[0, 3, 6, 9, 11.5, 14, 19, 24], y=0.0, z=0.0))
    >>> two_spacings(c)
    {'A': 'about 3.0 mm, then 5.0 mm, 1 contact(s) placed where the CT shows none'}
    >>> two_spacings(c.assign(kind="detected"))
    {}
    >>> two_spacings(c.assign(kind="detected", model="G", x=[0, 5, 10, 15, 20, 25, 30, 35]),
    ...              {"G": [0, 3, 6, 9, 14, 19, 24, 29]})
    {'A': 'model G, contacts 1-2 seen 5.0 mm apart where it puts 3.0 mm, the distance of its contacts 4-5 being 5.0'}
    """
    out = {}
    if not {"shaft_name", "number", "kind"} <= set(contacts.columns):
        return out
    offsets = uneven_models if isinstance(uneven_models, dict) else dict.fromkeys(uneven_models)
    named = contacts[contacts.shaft_name.notna() & (contacts.shaft_name.astype(str) != "")]
    for lead, g in named.groupby("shaft_name"):
        g = g[g.kind != "external"].sort_values("number")
        if g.kind.isin(["manual", "tube", *SURFACE_KINDS]).any() or lead in set(skip):
            continue
        kinds = g.kind.to_numpy()
        unseen = int((kinds == "interpolated").sum()) + int(len(kinds) > 0 and kinds[0] != "detected")
        seen = g[g.kind.isin(["detected", "axial"])]
        num, P = seen.number.to_numpy(int), seen[["x", "y", "z"]].to_numpy(float)
        dist = np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.empty(0)
        model = str(g.model.iloc[0]) if "model" in g else ""
        contradicted = None
        off = offsets.get(model)
        if off is not None:
            off = np.asarray(off, float)
            gaps = np.diff(off)
            odd = np.flatnonzero(np.abs(gaps - gaps[-1]) > 0.01) if len(gaps) else []
            last = int(odd[-1]) + 3 if len(odd) else 0            # the uneven part, and the first even step
            tol = lambda w: max(model_tol_mm, 0.05 * w)                       # noqa: E731
            for a, b, d in zip(num[:-1], num[1:], dist):
                if b > min(len(off), last):
                    continue
                want = float(off[b - 1] - off[a - 1])
                if abs(d - want) <= tol(want):
                    continue
                shifted = [k for k in (1, -1, 2, -2, 3, -3) if a + k >= 1 and b + k <= len(off)
                           and abs(d - (off[b + k - 1] - off[a + k - 1])) <= tol(off[b + k - 1] - off[a + k - 1])]
                if shifted:
                    k = shifted[0]
                    contradicted = (f"contacts {a}-{b} seen {d:.1f} mm apart where it puts {want:.1f} mm, the "
                                    f"distance of its contacts {a + k}-{b + k} being {off[b + k - 1] - off[a + k - 1]:.1f}")
                    break
        if not unseen and contradicted is None:
            continue
        steps = dist / np.maximum(np.diff(num), 1) if len(dist) else dist
        found = None
        for i in range(min_steps, len(steps) - min_steps + 1):
            a, b = float(np.median(steps[:i])), float(np.median(steps[i:]))
            if abs(a - b) >= min_change_mm and abs(a - b) >= min_rel * max(a, b) and \
                    (found is None or abs(a - b) > abs(found[0] - found[1])):
                found = (a, b)
        if found is None and model not in offsets:
            continue
        if contradicted:
            out[str(lead)] = f"model {model}, {contradicted}"
        else:
            what = f"about {found[0]:.1f} mm, then {found[1]:.1f} mm" if found else f"model {model}"
            out[str(lead)] = f"{what}, {unseen} contact(s) placed where the CT shows none"
    return out


def half_spacing(contacts, min_interpolated=4, min_share=0.4):
    """{lead: what was seen} for the named leads whose contacts are seen one in two, the others
    `interpolated` between them: a lead fitted at half its spacing, its count doubled. UAB ans030 RPIN,
    without a catalogue: 30 contacts 3.3 mm apart, every other one interpolated, for a lead the ROSA plan
    gives 16, its spacing (about 6.5 mm) past `[shafts] pitch_range`. The spacing check of `lead_checks`
    compares 3.3 mm with the subject's median and lets it pass.

    >>> c = pd.DataFrame(dict(shaft_name="P", number=range(1, 12), kind=["detected", "interpolated"] * 5 + ["detected"],
    ...                       x=[3.3 * k for k in range(11)], y=0.0, z=0.0))
    >>> half_spacing(c)
    {'P': '5 of 11 contacts interpolated between contacts seen 6.6 mm apart'}
    """
    out = {}
    if not {"shaft_name", "number", "kind"} <= set(contacts.columns):
        return out
    named = contacts[contacts.shaft_name.notna() & (contacts.shaft_name.astype(str) != "")]
    for lead, g in named.groupby("shaft_name"):
        g = g[g.kind != "external"].sort_values("number")
        kinds = g.kind.to_numpy()
        seen = np.flatnonzero(np.isin(kinds, ["detected", "axial"]))
        if len(seen) < 2:
            continue
        inner = kinds[seen[0]:seen[-1] + 1]
        alone = [k for k in range(1, len(inner) - 1) if inner[k] == "interpolated"
                 and inner[k - 1] != "interpolated" and inner[k + 1] != "interpolated"]
        if len(alone) < min_interpolated or len(alone) < min_share * len(inner):
            continue
        P = g[["x", "y", "z"]].to_numpy(float)[seen[0]:seen[-1] + 1]
        step = 2 * float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        out[str(lead)] = f"{len(alone)} of {len(inner)} contacts interpolated between contacts seen {step:.1f} mm apart"
    return out


def lead_checks(contacts, ref_native=None, pitch_tol=0.2, fragment_mm=3.0, min_fill=0.8, metal=None,
                threshold=None, tol_mm=1.5, uneven_models=(), from_reference=()):
    """Warnings a reader would otherwise have to find by eye in `leads.png`.

    - a lead the catalogue fits poorly: `model_fill` is the share of the chosen model's contacts that
      landed on a peak, so a low one means the model is the least bad rather than the right one;
    - WITHOUT a catalogue, a lead whose spacing is far from the subject's median, which is the sign of
      a lead fitted at a sub-multiple of its true pitch. That rule cannot be used with a catalogue: a
      centre that implants 4, 5, 6 and 10 mm leads in one patient (UAB) would trip it constantly, and
      the 10 mm lead - correctly fitted - was the first thing it flagged;
    - an unnamed shaft lying along a reference trajectory: almost always the other half of a lead
      that was split, not a lead of its own;
    - a lead whose contacts were fitted to several electrode models (only with a catalogue);
    - with `metal` (the CT sampled in native mm) and `threshold`, reference contacts on metal that no
      contact of ours covers (`reference_on_metal`);
    - a lead in two spacings numbered where the CT does not confirm it (`two_spacings`; `uneven_models`, the
      catalogue's unevenly spaced models, {name: offsets}; `from_reference`, leads laid out on the model the
      reference describes, left to `naming_warnings`);
    - a lead seen one contact in two, the others interpolated: fitted at half its spacing (`half_spacing`).
    """
    out = []
    named = contacts[contacts.shaft_name.notna() & (contacts.shaft_name != "")]
    fitted = "model" in named and named.model.astype(str).str.len().gt(0).any()
    if fitted and "model_fill" in named:
        fill = named.groupby("shaft_name").model_fill.first().dropna()
        poor = fill[fill < min_fill]
        if len(poor):
            chosen = named.groupby("shaft_name").model.first()
            out.append("the electrode model fits poorly on "
                       + ", ".join(f"{k} ({chosen.get(k, '?')}, {v:.0%} of its contacts on metal)"
                                   for k, v in poor.items())
                       + ": the catalogue may not hold the reference that was implanted — check these "
                         "leads in the lead figure")
    by_hand = named[named.kind.isin(("manual",) + SURFACE_KINDS)].shaft_name.unique() if "kind" in named else []
    pitch = named[~named.shaft_name.isin(by_hand)].groupby("shaft_name").pitch_mm.first().dropna()
    if not fitted and len(pitch) >= 4:
        median = float(pitch.median())
        odd = pitch[(pitch - median).abs() > pitch_tol * median]
        if len(odd):
            out.append(f"the contact spacing of {', '.join(f'{k} ({v:.1f} mm)' for k, v in odd.items())} "
                       f"is far from this subject's median ({median:.1f} mm): check these leads in the lead "
                       f"figure — a lead fitted at a fraction of its true spacing looks too short")
    if ref_native is not None and len(ref_native):
        unnamed = contacts[contacts.shaft_name.isna() | (contacts.shaft_name == "")]
        for sid, g in unnamed.groupby("detected_shaft"):
            P = g[["x", "y", "z"]].to_numpy(float)
            near = []
            for lead, h in ref_native.groupby("shaft"):
                a, b = h.sort_values("num")[["x", "y", "z"]].to_numpy()[[0, -1]]
                ab = b - a
                t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
                if np.linalg.norm(P - (a + np.outer(t, ab)), axis=1).mean() <= fragment_mm:
                    near.append(lead)
            if near:
                out.append(f"unnamed{sid} ({len(g)} contacts) lies along {', '.join(near)}: it is probably the "
                           f"rest of that lead, detached because the lead was fitted with the wrong spacing")
            else:
                out.append(f"unnamed{sid} ({len(g)} contacts) matches no lead of the reference and is left "
                           f"out of the anatomy file: bone or an anchor bolt, or a lead implanted after the "
                           f"plan - check it in the lead figure")
    if "kind" in named:
        sheet = named[named.kind.isin(SURFACE_KINDS)]
        off = {lead: (int((g.kind == "surface-interpolated").sum()), len(g)) for lead, g in sheet.groupby("shaft_name")}
        off = {k: v for k, v in off.items() if v[0] > 0.2 * v[1]}
        if off:
            out.append("grids or strips with contacts the CT does not show, placed with their neighbours: "
                       + ", ".join(f"{k} ({a} of {b})" for k, (a, b) in off.items())
                       + " - check them in the lead figure; the viewer places a grid or strip by hand from a few "
                         "numbered clicks")
    if "model" in named and named.model.astype(str).str.len().gt(0).any():
        mixed = named.groupby("shaft_name").model.nunique()
        if (mixed > 1).any():
            out.append(f"several electrode models on one lead: {sorted(mixed[mixed > 1].index)}")
    if metal is not None and threshold is not None:
        out += reference_on_metal(contacts, ref_native, metal, threshold, tol_mm=tol_mm)
    uneven = two_spacings(contacts, uneven_models, skip=from_reference)
    if uneven:
        out.append("contacts in two spacings, numbered where the CT does not confirm it: "
                   + "; ".join(f"{k} ({v})" for k, v in uneven.items())
                   + " - the numbering of such a lead can be one or two off: check its electrode model against the "
                     "implantation sheet, and the lead figure")
    halved = half_spacing(contacts)
    if halved:
        out.append("every other contact placed where the CT shows none: "
                   + "; ".join(f"{k} ({v})" for k, v in halved.items())
                   + " - probably a lead fitted at half its spacing, with twice its contacts: check it in the lead "
                     "figure; a catalogue holding its model ([shafts] models), or a wider [shafts] pitch_range, "
                     "fits it")
    return out


def projection_warnings(anat_csv, far_mm=10.0):
    """A warning naming the grid or strip contacts the `anat` step moved more than `far_mm` onto the brain's
    envelope (`projected_mm` of the anatomy file): metal that far from the brain is not where the T1 shows
    cortex under it (a contact off the brain, a coregistration off, a reconstruction cut short).

    >>> import tempfile
    >>> p = os.path.join(tempfile.mkdtemp(), "x_anat.csv")
    >>> with open(p, "w") as f:
    ...     _ = f.write("Contacts Positions\\nSource\\tseegma\\ncontact\\tprojected_mm\\nG1\\t3.10\\nG2\\t12.40\\nA1\\tN/A\\n")
    >>> [w[:42] for w in projection_warnings(p)]
    ['grid or strip contacts moved more than 10 ']
    >>> "G2 (12.40 mm)" in projection_warnings(p)[0], "G1" in projection_warnings(p)[0]
    (True, False)
    """
    if not os.path.exists(anat_csv):
        return []
    a = pd.read_csv(anat_csv, sep="\t", header=2, keep_default_na=False, dtype=str)
    if "projected_mm" not in a:
        return []
    d = pd.to_numeric(a["projected_mm"], errors="coerce")
    far = a[d > far_mm]
    if not len(far):
        return []
    return [f"grid or strip contacts moved more than {far_mm:.0f} mm from the CT's metal onto the brain's envelope "
            f"(projected_mm of the anatomy file): " + ", ".join(f"{c} ({v} mm)" for c, v in zip(far.contact, far.projected_mm))
            + " - the brain the T1 shows lies far from that metal: check the coregistration and the reconstruction"]


def naming_warnings(info, matches=None):
    """Warnings from what the `name` step wrote: `info` is naming.json, `matches` naming.tsv (None without
    a reference). A lead numbered against the reference, an electrode model the CT contradicts or that the
    reference supplied, a tube numbered from the end the reference's contact 1 lies at against the depth of its
    ends (`tubes.orient_and_tip`), a lead numbered by `naming.reverse`. A lead placed by hand (`placed_by_hand`) is
    left out of each: what the detection made of it was replaced, and a naming.json written by an earlier
    version of the `name` step still describes it (Gre_2023_MILe Q: its implantation model, refused).

    >>> naming_warnings({"placed_by_hand": {"Q": 12}, "reversed_by_configuration": ["Q"],
    ...                  "implantation_models": {"Q": {"status": "refused: ...", "model": "a", "fitted": "b"}}})
    []
    """
    out = []
    placed = set(info.get("placed_by_hand", {}))
    if matches is not None and len(matches):
        against = matches[~matches.same_direction.astype(bool) & ~matches.ref_shaft.isin(placed)]
        if len(against):
            out.append(f"numbering runs opposite to the reference for {against.ref_shaft.tolist()} — check the "
                       "lead figure")
    laid = {k: v for k, v in info.get("implantation_models", {}).items() if k not in placed}
    refused = {k: v for k, v in laid.items() if str(v.get("status", "")).startswith("refused")}
    if refused:
        out.append("an electrode model the CT contradicts (contacts seen beyond it), so the fitted model was kept: "
                   + ", ".join(f"{k} ({v['model']} "
                               f"{'from the reference' if v.get('source') == 'reference' else 'in the file'}"
                               f", {v['fitted']} fitted)" for k, v in refused.items())
                   + " - check the implantation sheet and the lead figure")
    from_ref = {k: v for k, v in laid.items() if v.get("status") == "laid out" and v.get("source") == "reference"}
    if from_ref:
        out.append("laid out on the electrode model the reference's own contacts describe, the implantation file "
                   "giving another or none: "
                   + ", ".join(f"{k} ({v['model']}; file: {v.get('file_model') or 'none'})" for k, v in from_ref.items())
                   + " - the benchmark is not independent of the reference on these leads; check the implantation "
                     "sheet")
    chosen = {k: v for k, v in info.get("reference_models", {}).items() if k not in placed}
    laid = {k: v for k, v in chosen.items() if v.get("status") == "laid out" and v.get("fitted") != v.get("model")}
    if laid:
        out.append("laid out on the electrode model the reference's own contacts describe, the CT fit choosing "
                   "another: " + ", ".join(f"{k} ({v['model']}; fitted {v['fitted'] or 'none'})" for k, v in laid.items())
                   + " - the benchmark is not independent of the reference on these leads; check the implantation "
                     "sheet")
    again = {k: v for k, v in chosen.items() if v.get("status") == "laid out" and v.get("fitted") == v.get("model")}
    if again:
        out.append("laid out again on the electrode model the CT fit chose, which the reference's own contacts also "
                   "describe, the contacts as found lying off it: "
                   + ", ".join(f"{k} ({v['model']})" for k, v in again.items())
                   + " - the benchmark is not independent of the reference on these leads; check the lead figure")
    contradicted = {k: v for k, v in chosen.items() if str(v.get("status", "")).startswith("refused")}
    if contradicted:
        out.append("the electrode model the reference's own contacts describe is contradicted by the CT (contacts seen "
                   "beyond it), the fitted model kept: "
                   + ", ".join(f"{k} ({v['model']}; fitted {v['fitted'] or 'none'})" for k, v in contradicted.items())
                   + " - check the lead figure and the implantation sheet")
    against = [k for k, v in info.get("tubes", {}).items()
               if k not in placed and isinstance(v, dict) and v.get("depth_agrees") is False]
    if against:
        out.append(f"tube numbered from the end the reference's contact 1 lies at, its other end lying deeper in the "
                   f"brain: {against} - check the lead figure")
    reversed_ = [lead for lead in info.get("reversed_by_configuration", []) if lead not in placed]
    if reversed_:
        out.append(f"numbered from the other end than the CT suggests (naming.reverse): {reversed_}")
    wide = {k: v for k, v in info.get("unmatched_wide", {}).items() if k not in placed}
    if wide:
        out.append("reference leads no shaft matched, spaced as strips are: "
                   + ", ".join(f"{k} ({v} mm)" for k, v in wide.items())
                   + " - a strip is placed on the CT's metal when [surface] leads names it")
    if info.get("reference_aliases"):
        out.append("reference leads whose every contact another lead holds, left out: "
                   + ", ".join(f"{k} (= {' + '.join(v)})" for k, v in info["reference_aliases"].items()))
    return out


def fig_coregistration(path, t1_img, ct_img, ct_vox_to_t1, threshold):
    """T1 slices through the centre of the metal with CT metal in red."""
    t1 = Volume(t1_img.dataobj, np.linalg.inv(t1_img.affine))
    ct = Volume(ct_img.dataobj, np.linalg.inv(ct_vox_to_t1))
    metal_vox = np.argwhere(np.asarray(ct_img.dataobj) >= threshold)
    if len(metal_vox) > 50000:
        metal_vox = metal_vox[np.random.default_rng(0).choice(len(metal_vox), 50000, replace=False)]
    centre = np.median(nib.affines.apply_affine(ct_vox_to_t1, metal_vox), axis=0) if len(metal_vox) else \
        nib.affines.apply_affine(t1_img.affine, np.array(t1_img.shape[:3]) / 2)
    r = np.arange(-90, 90.1, 0.75)
    A, B = np.meshgrid(r, r)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (i, j, k, title) in zip(axes, [(0, 1, 2, "axial — x: left − / right +, y: posterior − / anterior +"),
                                           (0, 2, 1, "coronal — x: left − / right +, z: inferior − / superior +"),
                                           (1, 2, 0, "sagittal — y: posterior − / anterior +, z: inferior − / superior +")]):
        pts = np.zeros(A.shape + (3,))
        pts[..., i], pts[..., j], pts[..., k] = centre[i] + A, centre[j] + B, centre[k]
        img = t1(pts)
        slab = np.max([ct(pts + np.eye(3)[k] * o) for o in np.arange(-3, 3.1, 1.0)], axis=0)
        lo, hi = np.percentile(img[img > 0], [1, 99.5]) if (img > 0).any() else (0, 1)
        ext = [centre[i] + r[0], centre[i] + r[-1], centre[j] + r[0], centre[j] + r[-1]]
        ax.imshow(img, cmap="gray", origin="lower", extent=ext, vmin=lo, vmax=hi)
        ax.imshow(np.where(slab >= threshold, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap(["#d62728"]),
                  origin="lower", extent=ext, alpha=0.6, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
    fig.suptitle("Coregistration: CT metal (red, 6 mm slab) on the T1. Leads must sit in the brain, "
                 "in the right hemisphere, entering through the skull — check left/right here.", fontsize=10)
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _reslice(ax, ct, thr, sets, title, margin=8.0, half_width=12.0, step=0.3, slab=1.5, in_plane=False):
    allp = np.vstack([s[0] for s in sets if len(s[0])])
    c, u, v, w = _frame(allp, in_plane)
    t_all = (allp - c) @ u
    ts = np.arange(t_all.min() - margin, t_all.max() + margin, step)
    rs = np.arange(-half_width, half_width + 1e-9, step)
    T, R = np.meshgrid(ts, rs)
    plane = c + T[..., None] * u + R[..., None] * v
    metal = np.max([ct(plane + o * w) for o in np.arange(-slab, slab + 1e-9, step)], axis=0)
    ext = [ts[0], ts[-1], rs[0], rs[-1]]
    # THE BACKGROUND IS THE CT, not the T1: what this figure is for is telling the metal really in
    # the image from what the script called metal. Greys are the CT itself, the brightest voxel of a
    # slab around the lead, windowed so that everything at the metal threshold is white - each
    # contact is a white blob. The red outline is that threshold, so the crosses, the blobs and the
    # outline can be compared: a cross off its blob is a contact placed wrong. The T1 is left out:
    # metal leaves nothing on it, and it was hiding the only thing this panel is read for.
    # the greys are stretched (gamma 0.4) so that brain and skull stay visible under a scale whose
    # white is the metal threshold: metal is 20-50 times brighter than tissue, and a linear scale
    # would leave everything but the contacts black
    lo = float(np.percentile(metal, 2)) if metal.size else 0.0
    ax.imshow(metal, cmap="gray", origin="lower", extent=ext,
              norm=matplotlib.colors.PowerNorm(0.4, vmin=lo, vmax=max(thr, lo + 1e-6)))
    if (metal >= thr).any():
        ax.contour(np.linspace(ext[0], ext[1], metal.shape[1]), np.linspace(ext[2], ext[3], metal.shape[0]),
                   metal, levels=[thr], colors="#d62728", linewidths=0.6)
    for pts, style, hollow in sets:
        if not len(pts):
            continue
        tt, rr = (pts - c) @ u, (pts - c) @ v
        if hollow is None:
            ax.scatter(tt, rr, **style)
        else:
            ax.scatter(tt[~hollow], rr[~hollow], **style)
            hs = {k: v for k, v in style.items() if k not in ("c", "marker")}
            ax.scatter(tt[hollow], rr[hollow], facecolors="none", edgecolors=style["c"], marker="s", **hs)
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=5)
    ax.set_xlim(ts[0], ts[-1])
    ax.set_ylim(rs[0], rs[-1])


def _curve_opts(pts):
    """For a lead that bends (contacts placed by hand along a curve): the plane it bends in, and a slab
    and a width that hold all of it. Empty for a straight lead."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return {}
    c, u, v, w = _frame(pts, in_plane=True)
    off = float(np.abs((pts - c) @ v).max())
    if off < 1.0:
        return {}
    return dict(in_plane=True, slab=1.5 + float(np.abs((pts - c) @ w).max()), half_width=max(12.0, off + 4.0))


def _sheet_panel(ax, ct, thr, grid, sets, title, slab=2.0, margin=6.0, step=0.3):
    """A grid unrolled: the CT read on the curved surface through the grid's contacts `grid` (a thin-plate
    spline over their plane), the brightest voxel within `slab` mm of it along its
    normal at each point, windowed on the grid's own metal. A plane cut through a grid that wraps the cortex
    holds a few of its contacts and much of the skull; this holds every disc and none of the bone 3-4 mm
    over them. The points of every
    set are drawn where the surface passes nearest them (a reference projected onto the pial surface lies
    a few mm under it)."""
    from scipy.interpolate import RBFInterpolator
    P = np.asarray(grid, float)
    c = P.mean(0)
    ax2 = np.linalg.svd(P - c, full_matrices=False)[2][:2]
    u = (P - c) @ ax2.T
    f = RBFInterpolator(u, P, kernel="thin_plate_spline", degree=1, smoothing=0.5 * len(P))
    us = np.arange(u[:, 0].min() - margin, u[:, 0].max() + margin, step)
    vs = np.arange(u[:, 1].min() - margin, u[:, 1].max() + margin, step)
    G = np.stack(np.meshgrid(us, vs), -1).reshape(-1, 2)
    S, h = f(G), 0.5
    N = np.cross(f(G + [h, 0]) - f(G - [h, 0]), f(G + [0, h]) - f(G - [0, h]))
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    metal = np.max([ct(S + o * N) for o in np.arange(-slab, slab + 1e-9, step)], axis=0).reshape(len(vs), len(us))
    # windowed on the grid's own metal, not on the threshold: a grid of discs 5 mm apart and its wires are
    # metal from end to end at the threshold, one white plate. The outline is the level the placement keeps
    # its peaks from (`surface.place_lead`), halfway from the threshold to the brightest metal
    lo, top = (float(np.percentile(metal, 2)), float(np.percentile(metal, 99.5))) if metal.size else (0.0, 1.0)
    ax.imshow(metal, cmap="gray", origin="lower", extent=[us[0], us[-1], vs[0], vs[-1]],
              norm=matplotlib.colors.Normalize(vmin=min(lo, thr), vmax=max(top, thr + 1e-6)))
    ax.contour(us, vs, metal, levels=[thr + 0.5 * max(top - thr, 0.0)], colors="red", linewidths=0.5)
    tree = cKDTree(S)
    for pts, style, hollow in sets:
        if not len(pts):
            continue
        k = tree.query(np.asarray(pts, float))[1]
        tt, rr = G[k, 0], G[k, 1]
        if hollow is None:
            ax.scatter(tt, rr, **style)
        else:
            ax.scatter(tt[~hollow], rr[~hollow], **style)
            hs = {k2: v for k2, v in style.items() if k2 not in ("c", "marker")}
            ax.scatter(tt[hollow], rr[hollow], facecolors="none", edgecolors=style["c"], marker="s", **hs)
    ax.set_title(title + " (unrolled)", fontsize=7)
    ax.tick_params(labelsize=5)
    ax.set_aspect("equal")


def fig_leads(path, contacts, t1_img, ct_img, ct_vox_to_t1, threshold, reference_native=None, title="", ncol=4):
    """contacts: named contact table; reference_native: reference contacts in native mm
    (columns shaft, num, x, y, z), drawn as rings."""
    ct = Volume(ct_img.dataobj, np.linalg.inv(ct_vox_to_t1))
    key = contacts.shaft_name.where(contacts.shaft_name.notna(),
                                    "unnamed" + contacts.detected_shaft.astype(str))
    panels = {}
    for name, g in contacts.groupby(key):
        pts = g[["x", "y", "z"]].to_numpy()
        hollow = (~g.kind.isin(["detected", "axial", "surface"])).to_numpy() if "kind" in g else None
        sets = [(pts, dict(s=18, c=OURS, marker="x", linewidths=0.9), hollow)]
        label = f"{name}: {len(g)} contacts"
        if "kind" in g and (g.kind == "manual").all():
            label += " (placed by hand)"
        elif "kind" in g and g.kind.isin(SURFACE_KINDS).all():
            label += f" (grid or strip, {int((g.kind == 'surface').sum())} on metal)"
        elif hollow is not None:
            label += f" ({int((~hollow).sum())} seen in CT"
            n_ext = int((g.kind == "external").sum()) if "kind" in g else 0
            label += f", {n_ext} external candidate{'s' if n_ext > 1 else ''})" if n_ext else ")"
        if reference_native is not None and name in set(reference_native.shaft):
            r = reference_native[reference_native.shaft == name][["x", "y", "z"]].to_numpy()
            sets.insert(0, (r, dict(s=28, facecolors="none", edgecolors=REF, linewidths=0.9), None))
            # coerced rather than trusted: contacts.tsv can be read with its empty cells left as
            # strings, and a figure must not die on how its caller opened a file
            fit = pd.to_numeric(g.match_mm.iloc[0], errors="coerce") if "match_mm" in g else None
            if fit is not None and np.isfinite(fit):
                label += f", fit {fit:.2f} mm"
        # a detected lead keeps the usual cut; a lead placed by hand, a grid or a strip is cut in its own plane
        bent = "kind" in g and g.kind.isin(("manual",) + SURFACE_KINDS).any()
        sheet = bent and lead_shape(pts) == "grid"
        panels[name] = (sets, label, {"sheet": pts} if sheet else _curve_opts(pts) if bent else {})
    if reference_native is not None:
        for name in sorted(set(reference_native.shaft) - set(key)):
            r = reference_native[reference_native.shaft == name][["x", "y", "z"]].to_numpy()
            panels[f"{name} (reference only)"] = (
                [(r, dict(s=28, facecolors="none", edgecolors=REF, linewidths=0.9), None)],
                f"{name}: NOT MATCHED — reference position only", {})
    names = sorted(panels, key=lambda s: (s.startswith("unnamed"), s.replace("'", "~")))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.0 * nrow + 0.6), squeeze=False)
    for ax, name in zip(axes.flat, names):
        sets, label, opts = panels[name]
        if "sheet" in opts:
            _sheet_panel(ax, ct, threshold, opts["sheet"], sets, label)
        else:
            _reslice(ax, ct, threshold, sets, label, **opts)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.suptitle(title or "Each shaft resliced along its axis, through the CT: the metal of the image in grey "
                          "(red outline: the metal threshold), contacts (pink x; squares = placed by the lead "
                          "model, including the 'external' candidates), reference (cyan rings)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    stamp(fig)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_benchmark_leads(path, contacts, ref, matched, t1_img, ct_img, ct_vox_to_t1, threshold, title=""):
    """`leads.png` drawn against the benchmark reference: our contacts and the reference's, per lead.

    The figures differ in what the rings are. In `leads.png` they are the NAMING reference - a ROSA
    plan, trajectories - so a cross away from a ring means nothing. Here they are another
    localisation of the same patient, contact for contact, so every ring should carry a cross and
    every cross should sit in a ring.

    The two files name their leads independently (ours from the plan, the reference from whoever
    wrote it), so the reference is relabelled with OUR name for the lead it was paired with - the
    pairing `benchmark.score_contacts` made, by position. A reference lead paired with nothing keeps
    its own name and gets a panel of its own, which is the point: it is a lead we did not find.
    """
    if len(matched):
        pairs = matched.groupby("rshaft").dshaft.agg(lambda s: s.mode().iloc[0])
        ours = contacts.groupby("detected_shaft").shaft_name.first()
        rename = {r: ours.get(d) for r, d in pairs.items() if isinstance(ours.get(d), str)}
        ref = ref.assign(shaft=[rename.get(s, s) for s in ref.shaft])
    fig_leads(path, contacts, t1_img, ct_img, ct_vox_to_t1, threshold, reference_native=ref,
              title=title or "Our contacts (pink) against the benchmark reference (cyan rings), on the CT")


def fig_naming(path, matches, contacts):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    if len(matches):
        colors = matches.get("match_pass", pd.Series(1, index=matches.index)).map(
            {1: "#2ca02c", 2: "#ff7f0e", 3: "#9467bd"}).fillna("k")
        axes[0].bar(range(len(matches)), matches.mean_mm, color=colors)
        axes[0].set_xticks(range(len(matches)), matches.ref_shaft, rotation=90, fontsize=7)
        axes[0].set_ylabel("mean distance to reference segment (mm)")
        if "same_direction" in matches:
            for i, ok in enumerate(matches.same_direction):
                if not ok:
                    axes[0].text(i, matches.mean_mm.iloc[i], "↔", ha="center", color="r")
    axes[0].set_title("Naming fit per shaft (green strict, orange second pass, purple rescued; "
                      "red ↔ = numbering runs opposite to the reference)", fontsize=8)
    steps = []
    named = contacts[contacts.shaft_name.notna()] if "shaft_name" in contacts else contacts
    for _, g in named.groupby("detected_shaft"):
        g = g.sort_values("number")
        X = g[["x", "y", "z"]].to_numpy()
        if len(X) > 1:
            steps += list(np.linalg.norm(np.diff(X, axis=0), axis=1) / g.pitch_mm.iloc[0])
    steps = np.array(steps)
    axes[1].hist(steps, bins=np.arange(0.5, 1.6, 0.025), color="0.4")
    for v in (0.8, 1.2):
        axes[1].axvline(v, color="r", ls=":")
    out = float(np.mean((steps < .8) | (steps > 1.2))) if len(steps) else float("nan")
    axes[1].set_title(f"Neighbouring-contact step / shaft pitch ({out:.1%} outside 0.8-1.2)", fontsize=9)
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return out


def fig_glass(path, groups, title):
    """groups: {label: (N,3) MNI coordinates}."""
    from nilearn import plotting
    disp = plotting.plot_glass_brain(None, display_mode="lyrz", plot_abs=False, title=title)
    for k, (label, pts) in enumerate(groups.items()):
        pts = np.asarray(pts, float)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts):
            disp.add_markers(pts, marker_color=matplotlib.colors.to_hex(plt.cm.tab10(k)),
                             marker_size=6 if k == 0 else 3)
    stamp(disp.frame_axes.figure)
    disp.savefig(path, dpi=120)
    disp.close()


KIND_COLOURS = {"detected": "#1f77b4", "interpolated": "#ff7f0e", "tracked": "#2ca02c", "axial": "#bcbd22",
                "extrapolated": "#9467bd", "tube": "#17becf", "external": "#8c564b", "manual": "#e377c2",
                "surface": "#393b79", "surface-interpolated": "#9c9ede"}

# how each contact was obtained (column `kind` of contacts.tsv and of the anatomy file), spelt out
# for the figures: a reader should not have to know the vocabulary to read them
KIND_GLOSS = {"detected": "detected: a bright spot of the CT",
              "interpolated": "interpolated: a gap between two contacts of the lead",
              "tracked": "tracked: metal followed in the CT past the last spot",
              "axial": "axial: a maximum of the CT along the lead, below the metal threshold",
              "extrapolated": "extrapolated: placed by the lead model or the contact count",
              "tube": "tube: contacts the CT cannot separate, placed along their metal tube",
              "external": "external: proposed past the last contact seen",
              "manual": "manual: placed by hand from clicks in the viewer",
              "surface": "surface: a grid or strip contact, on the CT's metal nearest the reference's",
              "surface-interpolated": "surface-interpolated: a grid or strip contact the CT does not show, placed "
                                      "with its neighbours"}


def _shaft_counts(matched, ref, contacts):
    """Per reference electrode: contacts matched, ours with no counterpart, the reference's with none.

    Our shafts carry a number, the reference a name: the two are tied by the pairs in `matched`, each
    detected shaft going with the reference electrode most of its contacts matched.
    """
    pairs = matched.groupby("dshaft").rshaft.agg(lambda s: s.mode().iloc[0])
    ours = contacts.assign(rshaft=contacts.detected_shaft.map(pairs)).dropna(subset=["rshaft"])
    rows = []
    for shaft in sorted(set(ref.shaft)):
        n_matched = int((matched.rshaft == shaft).sum())
        rows.append(dict(shaft=shaft, matched=n_matched,
                         only_ours=int((ours.rshaft == shaft).sum()) - n_matched,
                         only_reference=int((ref.shaft == shaft).sum()) - n_matched))
    return pd.DataFrame(rows).set_index("shaft")


def fig_benchmark(path, matched, title, ref=None, contacts=None):
    """How far our contacts are from the reference's, one point per contact.

    Left: the error of every contact, grouped by electrode, worst electrode first - what a scattered
    column or a whole column high up shows is an electrode to look at in `leads.png`, not a method
    that is a little off. Middle: the share of contacts under a given error, the one number to quote.
    Right (when `ref` and `contacts` are given): how many contacts each side has, so that an electrode
    we made too long or too short is visible even where the contacts we do share are within a
    fraction of a millimetre.
    """
    if not len(matched):        # no contact of ours within tolerance of one of the reference's
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "no contact matched the reference within the tolerance:\nthe two files are "
                          "probably not in the same frame", ha="center", va="center", fontsize=10)
        ax.axis("off")
        fig.suptitle(title, fontsize=10)
        stamp(fig)
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return
    counts = None if ref is None or contacts is None else _shaft_counts(matched, ref, contacts)
    fig, axes = plt.subplots(1, 3 if counts is not None else 2,
                             figsize=(17 if counts is not None else 12, 4.6),
                             gridspec_kw=dict(width_ratios=[2, 1, 1.2] if counts is not None else [2, 1]))
    order = matched.groupby("rshaft").err.median().sort_values(ascending=False).index
    rng = np.random.default_rng(0)
    for i, shaft in enumerate(order):
        g = matched[matched.rshaft == shaft]
        for kind, h in g.groupby("kind"):
            axes[0].scatter(i + rng.uniform(-0.22, 0.22, len(h)), h.err, s=14, alpha=0.8,
                            color=KIND_COLOURS.get(kind, "#7f7f7f"), edgecolors="none",
                            label=(KIND_GLOSS.get(kind, kind)
                                   if KIND_GLOSS.get(kind, kind) not in axes[0].get_legend_handles_labels()[1]
                                   else None))
        axes[0].plot([i - 0.32, i + 0.32], [g.err.median()] * 2, color="k", lw=1.2)
    for y, style in ((1.0, ":"), (2.0, "--")):
        axes[0].axhline(y, color="#999", ls=style, lw=0.8)
    axes[0].set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    axes[0].set_ylabel("distance to the reference (mm)")
    axes[0].set_title("one point per contact: how far it is from the contact of the reference it was "
                      "paired with\n(black bar: the median of the electrode)", fontsize=8)
    axes[0].legend(fontsize=6.5, title="how the contact was obtained", title_fontsize=7, markerscale=1.2)

    err = np.sort(matched.err.to_numpy())
    axes[1].plot(err, 100 * np.arange(1, len(err) + 1) / len(err), color=REF)
    for q, style in ((0.5, ":"), (0.9, "--")):
        axes[1].axhline(100 * q, color="#999", ls=style, lw=0.8)
        axes[1].annotate(f"{q:.0%}: {np.quantile(err, q):.2f} mm", (err[-1], 100 * q), fontsize=7,
                         ha="right", va="bottom")
    axes[1].set_xlabel("distance to the reference (mm)")
    axes[1].set_ylabel("share of the paired contacts (%)")
    axes[1].set_title(f"how close we are overall: share of the {len(err)} paired\ncontacts that fall "
                      f"within a given distance", fontsize=8)

    if counts is not None:
        counts = counts.loc[[s for s in order if s in counts.index]
                            + [s for s in counts.index if s not in set(order)]]
        y = np.arange(len(counts))
        axes[2].barh(y, counts.matched, color="#1f77b4", label="paired: in both files")
        axes[2].barh(y, counts.only_ours, left=counts.matched, color="#d62728",
                     label="ours only: nothing there in the reference")
        axes[2].barh(y, counts.only_reference, left=counts.matched + counts.only_ours,
                     color="#999999", label="reference only: we missed it")
        axes[2].set_yticks(y, counts.index, fontsize=7)
        axes[2].invert_yaxis()
        axes[2].set_xlabel("contacts")
        axes[2].set_title("did we find the right number of contacts?\n"
                          "contacts of each electrode, on each side", fontsize=8)
        axes[2].legend(fontsize=6.5, loc="lower right")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    stamp(fig)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def step_version_warnings(steps):
    """Warnings on `steps` ({step: {seegma, finished} or None}, `Subject.step_versions`): steps made by
    different seegma versions, and steps whose output is there with no record of what made it.

    >>> step_version_warnings({"name": {"seegma": "seegma 0.3.0 @ a"}, "anat": {"seegma": "seegma 0.3.0 @ b"},
    ...                        "inputs": None})[0][:44]
    'the steps were made by different seegma vers'
    >>> step_version_warnings({"name": {"seegma": "seegma 0.3.0 @ a"}, "qc": {"seegma": "seegma 0.3.0 @ a"}})
    []
    """
    out = []
    made = {s: e["seegma"] for s, e in steps.items() if e}
    if len(set(made.values())) > 1:
        by = {}
        for s, v in made.items():
            by.setdefault(v, []).append(s)
        out.append("the steps were made by different seegma versions: "
                   + "; ".join(f"{v}: {', '.join(ss)}" for v, ss in by.items())
                   + " - rerun from the earliest step that differs to have one version")
    unknown = [s for s, e in steps.items() if not e]
    if unknown:
        out.append(f"no record of the seegma that made {', '.join(unknown)} (made before steps.json existed)")
    return out


def write_index(qc_dir, subject, summary, warnings):
    captions = {
        "coregistration.png": "Coregistration — metal must sit inside the brain and on the correct side.",
        "leads.png": "Every shaft resliced along its axis, through the CT: crosses must sit on the white metal (red outline: the metal threshold); rings are the reference.",
        "naming.png": "Naming fit per shaft and spacing regularity.",
        "glass_mni.png": "Contacts in MNI152NLin2009cAsym.",
        "benchmark.png": "Against the anatomy file found in the subject's folder: the error of every contact by electrode, the share of contacts under a given error, and how many contacts each side has.",
        "benchmark_leads.png": "The same comparison lead by lead, on the CT: our contacts (pink crosses) and the reference's (cyan rings). A ring with no cross on it is a contact we missed, a cross with no ring one we added.",
    }
    parts = ["<!doctype html><meta charset='utf-8'>",
             f"<title>{html.escape(subject)} localisation QC</title>",
             "<style>body{font-family:sans-serif;max-width:1400px;margin:auto;padding:16px}"
             "img{max-width:100%;border:1px solid #ccc;margin:4px 0 20px}.w{color:#b00}"
             "pre{background:#f4f4f4;padding:8px;overflow-x:auto}"
             "table{border-collapse:collapse}td,th{padding:2px 12px;text-align:left}</style>",
             f"<h1>{html.escape(subject)}: electrode localisation QC</h1>",
             f"<p>Written by {html.escape(code_version())}; each figure carries the version that drew it, "
             "in its bottom-right corner.</p>"]
    parts.append("<h2>Warnings</h2>" + ("".join(f"<p class='w'>⚠ {html.escape(w)}</p>" for w in warnings)
                                        if warnings else "<p>None.</p>"))
    if summary.get("steps"):
        rows = "".join(f"<tr><td>{html.escape(s)}</td><td>{html.escape(e['seegma']) if e else 'not recorded'}</td>"
                       f"<td>{html.escape(e['finished']) if e else ''}</td></tr>" for s, e in summary["steps"].items())
        parts.append("<h2>Which seegma made each step</h2><table><tr><th>step</th><th>seegma</th><th>finished</th>"
                     f"</tr>{rows}</table>")
    parts.append("<h2>Summary</h2><pre>" + html.escape(json.dumps(summary, indent=2, default=str)) + "</pre>")
    for f, cap in captions.items():
        if os.path.exists(os.path.join(qc_dir, f)):
            parts.append(f"<h2>{html.escape(cap)}</h2><a href='{f}'><img src='{f}'></a>")
    with open(os.path.join(qc_dir, "index.html"), "w") as fh:
        fh.write("\n".join(parts))
