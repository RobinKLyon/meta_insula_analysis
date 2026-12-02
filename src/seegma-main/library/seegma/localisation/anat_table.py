"""anat_table.py — named contacts -> anatomy tables in two formats.

``write_intranat_csv``  IntrAnat's `<sub>_anat.csv` (tab-separated, two preamble lines,
                        `[x, y, z]` coordinates), so code that already reads IntrAnat
                        exports keeps working. One row per monopolar contact.
``write_bids_electrodes`` BIDS iEEG `*_electrodes.tsv` (name, x, y, z, size) plus the
                        labels as extra columns, in either frame.

Columns (IntrAnat names where one exists): contact, MNI, T1pre Scanner Based,
Destrieux and DKT (nearest grey), Destrieux-voxel and DKT-voxel (the voxel's own
label), ASEG, HCP-MMP1 (native, surface-projected, nearest grey), GreyWhite, MNI-AAL3,
MNI-HCP-MMP1, MNI-Brodmann, MNI-JulichBrain, MNI-HarvardOxford, kind, model. The last
two are ours: how the contact was obtained, and the electrode reference its lead was
fitted to. IntrAnat columns with no maintained source outside BrainVISA (MarsAtlas,
Lausanne, Hammers, AICHA) are written as N/A. After them come Julich-Brain and
MNI-Julich-Brain when asked for, then fov_edge_mm, each contact's distance to the edge of
the T1's field of view, and projected_mm for a run with grids or strips: how far each of their contacts was
moved from the CT's metal onto the brain's envelope, where its position and labels are taken (N/A for a
depth contact); such a contact's GreyWhite is GreyMatter when its DKT label (nearest grey) is grey. Segmentations made outside the pipeline (thalamic nuclei) add one
column each, named in the `[segmentations]` section of the configuration, after these.
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np
import pandas as pd

from . import labels as L
from . import mni

INTRANAT_COLUMNS = ["contact", "MNI", "T1pre Scanner Based", "MarsAtlasFull", "MarsAtlas", "Destrieux",
                    "Destrieux-voxel", "DKT", "DKT-voxel", "ASEG", "HCP-MMP1", "Lausanne2008-125",
                    "Lausanne2008-250", "GreyWhite", "MNI-AAL", "MNI-AAL3", "MNI-Brodmann", "MNI-Hammers",
                    "MNI-HCP-MMP1", "MNI-AICHA", "MNI-JulichBrain", "MNI-HarvardOxford", "kind", "model"]


def _fmt(v):
    return "[" + ", ".join(f"{x:.3f}" for x in v) + "]"


def fov_edge_mm(t1_img, xyz):
    """Distance (mm) from each point (T1 scanner mm) to the nearest face of the T1's field of view, measured
    to the centre of the edge voxel; negative outside it. The definition of the pink_absence writer, where
    labels within 5 mm of a cropped T1's border were blanked: FreeSurfer extrapolates there."""
    v = nib.affines.apply_affine(np.linalg.inv(t1_img.affine), np.atleast_2d(xyz))
    n = np.array(t1_img.shape[:3]) - 1
    return np.min(np.minimum(v, n - v) * np.array(t1_img.header.get_zooms()[:3]), axis=1)


def anatomy_table(contacts, fs_subject_dir, lut, mni_atlases=None, hcp_annot="HCPMMP1", max_grey_mm=5.0,
                  segmentations=None, julich_annot=None):
    """contacts: DataFrame with name, x, y, z (T1 scanner mm) and optionally kind.
    segmentations: column name -> (image, names) from `labels.load_segmentation`; each becomes a column
    after the IntrAnat ones, holding the voxel's own label in the patient's native space.
    julich_annot: name of the Julich-Brain annotation projected onto the patient (`mri/<name>+aseg.mgz`); adds
    the `Julich-Brain` column (cortical areas, nearest grey matter like HCP-MMP1; a contact in a deep
    structure reads FreeSurfer's name for it). The `MNI-Julich-Brain` column, deep areas included,
    comes from `mni_atlases`. Both come after the IntrAnat columns and only when asked for.
    The `fov_edge_mm` column, after them, measures each contact against `mri/orig/001.mgz` (recon-all's copy
    of the T1 it was given, the frame of the contacts), rounded to 0.1 mm; N/A when that file is missing."""
    xyz = contacts[["x", "y", "z"]].to_numpy(float)
    mni_pts = mni.native_to_mni(xyz, fs_subject_dir)
    vol = lambda f: nib.load(os.path.join(fs_subject_dir, "mri", f))           # noqa: E731
    name = lambda vals, names: [names.get(int(v), "N/A") if v >= 0 else "N/A" for v in vals]  # noqa: E731
    destrieux, dkt = vol("aparc.a2009s+aseg.mgz"), vol("aparc.DKTatlas+aseg.mgz")
    t = pd.DataFrame({
        "contact": contacts["name"].to_numpy(),
        "MNI": [_fmt(p) for p in mni_pts],
        "T1pre Scanner Based": [_fmt(p) for p in xyz],
        "Destrieux": name(L.nearest_grey_labels(destrieux, xyz, lut, max_grey_mm), lut),
        "Destrieux-voxel": name(L.sample_labels(destrieux, xyz), lut),
        "DKT": name(L.nearest_grey_labels(dkt, xyz, lut, max_grey_mm), lut),
        "DKT-voxel": name(L.sample_labels(dkt, xyz), lut),
        "ASEG": name(L.sample_labels(vol("aseg.mgz"), xyz), lut),
        "GreyWhite": [L.grey_white(n) for n in name(L.sample_labels(vol("aparc+aseg.mgz"), xyz), lut)],
        "kind": contacts["kind"].to_numpy() if "kind" in contacts else "detected",
        # which electrode reference this lead was fitted to, so that a reader of the anatomy file
        # alone knows what was assumed - and so that the preproc pipeline can name it when the
        # recording turns out to go past it
        "model": contacts["model"].to_numpy() if "model" in contacts else "N/A",
    })
    hcp = os.path.join(fs_subject_dir, "mri", f"{hcp_annot}+aseg.mgz")
    if os.path.exists(hcp):
        names = L.hcp_mmp1_names(fs_subject_dir, lut, hcp_annot)
        t["HCP-MMP1"] = [n.replace("ctx_", "") for n in name(L.nearest_grey_labels(nib.load(hcp), xyz, names,
                                                                                 max_grey_mm), names)]
    if julich_annot:
        jf = os.path.join(fs_subject_dir, "mri", f"{julich_annot}+aseg.mgz")
        if not os.path.exists(jf):
            raise FileNotFoundError(f"{jf} does not exist: run the `hcp` step (it also projects Julich-Brain)")
        names = L.hcp_mmp1_names(fs_subject_dir, lut, julich_annot)
        t["Julich-Brain"] = [n.replace("ctx_", "") for n in name(L.nearest_grey_labels(nib.load(jf), xyz, names,
                                                                                    max_grey_mm), names)]
    for col, vals in L.label_mni(mni_atlases or {}, mni_pts).items():
        t[col] = vals
    if "projected_mm" in contacts:
        # a grid or strip contact: labelled where it projects onto the brain's envelope, `x, y, z` being that point.
        # Its voxel there is CSF, which says nothing of what it records: it lies on the cortex, grey matter when
        # the nearest-grey label found grey within max_grey_mm (ang003: N/A for all 74 by voxel)
        moved = contacts["projected_mm"].astype(float).to_numpy()
        t["projected_mm"] = [f"{v:.2f}" if np.isfinite(v) else "N/A" for v in moved]
        on = np.isfinite(moved) & np.array([L.grey_white(n) == "GreyMatter" for n in t["DKT"]])
        t.loc[on, "GreyWhite"] = "GreyMatter"
    orig = os.path.join(fs_subject_dir, "mri", "orig", "001.mgz")
    t["fov_edge_mm"] = np.round(fov_edge_mm(nib.load(orig), xyz), 1) if os.path.exists(orig) else "N/A"
    clash = set(segmentations or {}) & set(INTRANAT_COLUMNS + ["fov_edge_mm"])
    if clash:
        raise ValueError(f"segmentation column(s) {sorted(clash)} would replace columns of the anatomy file")
    for col, vals in L.label_segmentations(segmentations or {}, xyz).items():
        t[col] = vals
    for col in INTRANAT_COLUMNS:
        if col not in t:
            t[col] = "N/A"
    extra = [c for c in ("Julich-Brain", "MNI-Julich-Brain", "fov_edge_mm", "projected_mm") if c in t]
    return t[INTRANAT_COLUMNS + extra + list(segmentations or {})]


def write_intranat_csv(table, path, provenance=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("Contacts Positions\n")
        f.write("\t".join(f"{k}\t{v}" for k, v in (provenance or {"Source": "seegma.localisation"}).items()) + "\n")
        table.to_csv(f, sep="\t", index=False)


def write_bids_electrodes(table, path, frame="native"):
    """BIDS `*_electrodes.tsv`. frame="native" writes T1 scanner mm (pair it with a
    `*_coordsystem.json` saying `Other`/scanner), frame="mni" writes MNI152NLin2009cAsym."""
    col = "T1pre Scanner Based" if frame == "native" else "MNI"
    xyz = np.array([[float(x) for x in s.strip("[]").split(",")] if s.startswith("[") else [np.nan] * 3
                    for s in table[col]])
    out = pd.DataFrame({"name": table.contact, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "size": "n/a"})
    for c in ["Destrieux", "DKT", "HCP-MMP1", "GreyWhite", "MNI-AAL3", "kind"] + [
            c for c in table if c not in INTRANAT_COLUMNS]:
        if c in table:
            out[c.lower().replace("-", "_")] = table[c].to_numpy()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out.to_csv(path, sep="\t", index=False, na_rep="n/a", float_format="%.3f")
