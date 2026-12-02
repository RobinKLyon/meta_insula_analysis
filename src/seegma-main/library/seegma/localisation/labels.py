"""labels.py — anatomical labels at contact positions, native and MNI.

Native labels come from the subject's own FreeSurfer run and are the ones to use
for inference: MNI is uncertain at the 2-3 mm scale whichever normalisation is
used (see `mni.py`), and at fine parcellations that decides the label — native
and MNI-volume HCP-MMP1 gave the same area for only 58 % of contacts across 13
subjects. MNI labels are for reporting and for comparison with the literature.

The cortical atlases (Destrieux, DKT, HCP-MMP1, Julich-Brain) take the nearest
grey-matter label within 5 mm (`nearest_grey_labels`); the anatomy file also keeps
the voxel's own label of Destrieux and DKT (`Destrieux-voxel`, `DKT-voxel`). The
rule was measured on IntrAnat's own positions (seven Grenoble subjects, FreeSurfer 8):
IntrAnat's Destrieux column contains no white-matter label at all, and the rule
reproduces it for 76.7 % of contacts, the voxel's own label for 40.2 %. IntrAnat's
DKT column is voxel-based instead (79.3 % against the voxel's label; every
nearest-grey variant does worse), so `DKT-voxel` is the column that matches it; DKT
follows the rule of Destrieux all the same, since a contact in the white matter
beside the cortex would otherwise read white matter in one atlas and a cortical
area in the other (24 pink_absence patients: 178 bipolar channels in the insula by
the voxel's DKT label, 257 by the nearest grey; 2 212 of 3 095 channels changed).

The remaining ~20-25 % is FreeSurfer 8 against IntrAnat's older parcellation, not
position: labelling IntrAnat's positions with FreeSurfer 8 agrees just as often.
"""

from __future__ import annotations

import os
import re

import nibabel as nib
import numpy as np
from scipy import ndimage

_GREY_SUBCORTICAL = {"Thalamus", "Thalamus-Proper", "Caudate", "Putamen", "Pallidum", "Hippocampus",
                     "Amygdala", "Accumbens-area", "VentralDC", "Cerebellum-Cortex", "Claustrum"}


def read_lut_file(path):
    """Value -> name from a text lookup table: one label per line, `value name [...]` (the
    FreeSurferColorLUT layout; further columns and lines not starting with a number are ignored)."""
    lut = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[0].isdigit():
                lut[int(p[0])] = p[1]
    return lut


def read_lut(fs_home):
    return read_lut_file(os.path.join(fs_home, "FreeSurferColorLUT.txt"))


def sample_labels(img, points):
    """Nearest-voxel integer labels at scanner-mm points; -1 outside the volume."""
    data = np.asarray(img.dataobj)
    pts = np.atleast_2d(np.asarray(points, float))
    v = np.rint(nib.affines.apply_affine(np.linalg.inv(img.affine), pts)).astype(int)
    ok = np.all((v >= 0) & (v < np.array(data.shape[:3])), axis=1) & np.all(np.isfinite(pts), axis=1)
    out = np.full(len(v), -1, int)
    out[ok] = data[tuple(v[ok].T)]
    return out


def grey_white(name):
    """GreyMatter / WhiteMatter / N/A from a FreeSurfer-style label name.

    >>> grey_white("ctx-lh-insula"), grey_white("Left-Cerebral-White-Matter"), grey_white("CC_Anterior"), grey_white("CSF")
    ('GreyMatter', 'WhiteMatter', 'WhiteMatter', 'N/A')
    """
    if name.startswith(("ctx-", "ctx_")):
        return "GreyMatter"
    base = name.replace("Left-", "").replace("Right-", "")
    if base in _GREY_SUBCORTICAL:
        return "GreyMatter"
    # the corpus callosum is white matter under its own names (aseg 251-255 `CC_Posterior`... and 192)
    if ("White-Matter" in name or "WM-hypointensities" in name or name.startswith(("wm-", "CC_"))
            or name == "Corpus_Callosum"):
        return "WhiteMatter"
    return "N/A"


def nearest_grey_labels(img, points, names, max_mm=5.0):
    """Label value of the nearest grey-matter voxel within `max_mm`, else the voxel's own.
    `names` maps every value in the volume to a name (used to decide what is grey)."""
    lab = np.asarray(img.dataobj).astype(int)
    grey = np.isin(lab, [v for v in np.unique(lab) if grey_white(names.get(int(v), "N/A")) == "GreyMatter"])
    dist, idx = ndimage.distance_transform_edt(~grey, sampling=img.header.get_zooms()[:3], return_indices=True)
    pts = np.atleast_2d(np.asarray(points, float))
    v = np.rint(nib.affines.apply_affine(np.linalg.inv(img.affine), pts)).astype(int)
    ok = np.all((v >= 0) & (v < np.array(lab.shape)), axis=1) & np.all(np.isfinite(pts), axis=1)
    out = np.full(len(v), -1, int)
    vv = tuple(v[ok].T)
    near = lab[idx[0][vv], idx[1][vv], idx[2][vv]]
    out[ok] = np.where(dist[vv] <= max_mm, near, lab[vv])
    return out


def hcp_mmp1_names(fs_subject_dir, lut, annot="HCPMMP1"):
    """Value -> name for `mri/<annot>+aseg.mgz` (`freesurfer.project_fsaverage_annot`):
    cortex is 1000 + annotation index (left) and 2000 + index (right), named with a
    `ctx_` prefix so `grey_white` reads them as cortex."""
    import nibabel.freesurfer as nfs
    names = dict(lut)
    for hemi, base in (("lh", 1000), ("rh", 2000)):
        _, _, ann = nfs.read_annot(os.path.join(fs_subject_dir, "label", f"{hemi}.{annot}.annot"))
        for i, n in enumerate(ann):
            n = n.decode()
            names[base + i] = f"ctx_{n}" if n != "???" else "Unknown"
    return names


# ---------------------------------------------------------------------------
# Native segmentations made outside the pipeline (thalamic nuclei, ...)
# ---------------------------------------------------------------------------

def load_segmentation(nii, names):
    """A label volume made on the patient's own T1 (HIPS-THOMAS, FreeSurfer's thalamic nuclei, ...)
    with its value -> name table. Any grid will do, as the volume is read through its own affine,
    but it has to be in the T1 scanner space of `images.t1`, which is where the contacts are.
    A value with no name is an error: a label silently written as N/A would pass for 'no nucleus'."""
    img = nib.load(nii)
    if len(img.shape) != 3:
        raise ValueError(f"{nii}: a 3-D label volume is expected, got shape {img.shape}")
    vals = np.unique(np.asarray(img.dataobj))
    if not np.allclose(vals, np.rint(vals)):
        raise ValueError(f"{nii}: not a label volume (non-integer values)")
    missing = set(vals.astype(int)) - {0} - set(names)
    if missing:
        raise ValueError(f"{nii}: no name for label value(s) {sorted(missing)[:10]} in the lookup table")
    return img, names


# HIPS-THOMAS label numbers (README of thalamicseg/hipsthomasdocker, "Label table"), the same for both
# sides in thomas_L / thomas_R. 1 (whole thalamus), 3, 4567 (VL combined) and 33 (GP) are
# overlapping labels of the per-nucleus files, not values of thomas_L / thomas_R.
THOMAS_NAMES = {2: "AV", 4: "VA", 5: "VLa", 6: "VLP", 7: "VPL", 8: "Pul", 9: "LGN", 10: "MGN", 11: "CM",
                12: "MD-Pf", 13: "Hb", 14: "MTT", 26: "Acc", 27: "Cau", 28: "Cla", 29: "GPe", 30: "GPi",
                31: "Put", 32: "RN", 34: "Amy"}


def combine_thomas(folder, out_nii, out_lut, right_offset=100):
    """One label volume and its lookup table from the two sides of a HIPS-THOMAS run in `folder`
    (`left/EXTRAS/thomas_L.nii.gz`, `right/EXTRAS/thomas_R.nii.gz`: the label numbers of
    THOMAS_NAMES, on the cropped grid THOMAS works on, with the header of that grid). Left keeps
    its number and right gets `right_offset` more, so that the hemisphere is in the value and in
    the name (`Left-CM`, `Right-CM`).

    The full-size images (`thomasfull_L/R`, and the per-nucleus files outside EXTRAS) are NOT
    used: on a T1 stored as RAS (UAB, VERA's MRI.nii) THOMAS 2025 put them back on the T1 grid
    mirrored in x and z about its crop (a left thalamus on the right, ~12 mm too low; found on UAB patient P13
    by comparison with FreeSurfer, 2026-10-14), while the cropped images carry the correct header.
    The composite `sthomas_LR_labels.nii.gz` is the cropped data too, with a numbering the README
    does not publish. Check any new run against another segmentation before using it."""
    left = nib.load(os.path.join(folder, "left", "EXTRAS", "thomas_L.nii.gz"))
    right = nib.load(os.path.join(folder, "right", "EXTRAS", "thomas_R.nii.gz"))
    if left.shape != right.shape or not np.allclose(left.affine, right.affine, atol=1e-3):
        raise ValueError(f"{folder}: the two sides are not on the same grid")
    lo, ro = np.asarray(left.dataobj), np.asarray(right.dataobj)
    for side, a in (("left", lo), ("right", ro)):
        if not np.allclose(a, np.rint(a)):
            raise ValueError(f"{folder}/{side}: not a label volume (non-integer values)")
        extra = set(np.unique(a).astype(int)) - {0} - set(THOMAS_NAMES)
        if extra:
            raise ValueError(f"{folder}/{side}: label(s) {sorted(extra)} not in THOMAS_NAMES (README table)")
    both = (lo > 0) & (ro > 0)
    if both.any():
        raise ValueError(f"{folder}: {int(both.sum())} voxel(s) labelled on both sides")
    out = np.where(lo > 0, lo, np.where(ro > 0, ro + right_offset, 0)).astype(np.int16)
    nib.save(nib.Nifti1Image(out, left.affine), out_nii)
    with open(out_lut, "w") as f:
        for v, n in THOMAS_NAMES.items():
            f.write(f"{v} Left-{n}\n")
        for v, n in THOMAS_NAMES.items():
            f.write(f"{v + right_offset} Right-{n}\n")
    return out_nii, out_lut


def label_segmentations(segmentations, points):
    """Column name -> list of the voxel's own label name at each scanner-mm point; N/A for
    background (0) and for a point outside the volume. No nearest-label rule: the nuclei are a
    few mm across, and a neighbour's name would be wrong, not approximate."""
    out = {}
    for col, (img, names) in segmentations.items():
        out[col] = [names.get(int(v), "N/A") if v > 0 else "N/A" for v in sample_labels(img, points)]
    return out


# ---------------------------------------------------------------------------
# MNI atlases
# ---------------------------------------------------------------------------

def load_aal3(nii):
    """AAL3v1 and its `<image>.txt` lookup (`index name value`). Downloaded by hand: the
    AAL server sends the wrong intermediate certificate, so automated fetches fail
    verification. Defined in SPM's MNI space (not MNI152NLin2009cAsym)."""
    img = nib.load(nii)
    txt = re.sub(r"\.nii(\.gz)?$", ".nii.txt", nii)
    labels = {}
    with open(txt) as f:
        for line in f:
            tok = line.split()
            if len(tok) >= 3 and tok[-1].isdigit():
                labels[int(tok[-1])] = tok[1]
    missing = set(np.unique(np.asarray(img.dataobj)).astype(int)) - {0} - set(labels)
    if missing:
        raise ValueError(f"{txt}: no label for image values {sorted(missing)[:10]}")
    return img, labels


def load_hcp_mmp1_volume(nii, xml=None):
    """HCP-MMP1.0 as an MNI volume (AFNI's conversion, as packaged for FSL). Values
    1-180 left, 1001-1180 right. Hemispheres are checked from label centroids. The
    package's own README advises against volumetric use for new analyses: prefer the
    native, surface-projected column."""
    img = nib.load(nii)
    data = np.asarray(img.dataobj).astype(int)
    xml = xml or os.path.join(os.path.dirname(nii), "HCP-Multi-Modal-Parcellation-1.0.xml")
    names = {int(m.group(1)): m.group(2).strip()
             for m in re.finditer(r'<label index="(\d+)"[^>]*>([^<]+)</label>', open(xml).read())}
    labels = {}
    for v in np.unique(data):
        if v == 0:
            continue
        base = names.get(int(v) if v < 1000 else int(v) - 1000)
        if base is None:
            raise ValueError(f"HCP-MMP1: no name for value {v}")
        labels[int(v)] = base if v < 1000 else "R_" + base[2:]
    idx = np.argwhere(data > 0)
    vals = data[tuple(idx.T)]
    xs = nib.affines.apply_affine(img.affine, idx)[:, 0]
    wrong = sum(1 for v, n in labels.items()
                if (n.startswith("L_") and xs[vals == v].mean() > 0) or (n.startswith("R_") and xs[vals == v].mean() < 0))
    if wrong:
        raise ValueError(f"HCP-MMP1: {wrong} labels on the wrong hemisphere; value/name mapping is wrong")
    return img, labels


def julich_fsaverage_to_annot(folder, out_dir, annot="JulichBrain31"):
    """Julich-Brain's fsaverage surface (`fsaverage_surface/?h.JulichBrainAtlas_*.label.gii`, EBRAINS
    data package) as FreeSurfer `?h.<annot>.annot`, so that `freesurfer.project_fsaverage_annot` can carry it
    onto a patient. Names get `L_`/`R_` in front (the file holds one hemisphere each). The 148 cortical
    areas only: the data package has no surface version of the deep areas. Returns `out_dir`."""
    import glob
    os.makedirs(out_dir, exist_ok=True)
    for hemi, side in (("lh", "L"), ("rh", "R")):
        found = glob.glob(os.path.join(folder, "fsaverage_surface", f"{hemi}.JulichBrainAtlas_*.label.gii"))
        if len(found) != 1:
            raise FileNotFoundError(f"{folder}/fsaverage_surface: expected one {hemi}.JulichBrainAtlas_*.label.gii, "
                                    f"found {len(found)}")
        gii = nib.load(found[0])
        table = {int(lab.key): lab.label for lab in gii.labeltable.labels}
        data = gii.darrays[0].data.astype(int)
        keys = sorted(table)
        if set(np.unique(data)) - set(keys):
            raise ValueError(f"{found[0]}: vertex values with no name in the label table")
        if len(keys) > 254:
            raise ValueError(f"{found[0]}: {len(keys)} labels do not fit the grey-level colour table")
        row = {k: i for i, k in enumerate(keys)}
        ctab = np.zeros((len(keys), 5), int)
        ctab[:, :3] = (np.arange(len(keys)) + 1)[:, None]            # unique, meaningless colours
        names = [f"{side}_{table[k]}" if k else "???" for k in keys]  # key 0: Unknown
        nib.freesurfer.write_annot(os.path.join(out_dir, f"{hemi}.{annot}.annot"),
                                   np.array([row[v] for v in data]), ctab, names, fill_ctab=True)
    return out_dir


def load_julich_mpm(folder):
    """Julich-Brain maximum-probability map as one MNI volume with its names: both hemispheres of
    `maximum-probability-maps*/JulichBrainAtlas_*_MPM_{lh,rh}_MNI152.nii.gz` (the package's
    "MNI152" is ICBM152 2009c nonlinear asymmetric, i.e. MNI152NLin2009cAsym), 207 areas
    including the deep ones. Left keeps its value, right gets 1000 more; names read `L_<area>` and
    `R_<area>`. Each file is checked against its XML for values with no name."""
    import glob
    vol, names = None, {}
    for hemi, side, off in (("lh", "L", 0), ("rh", "R", 1000)):
        nii = glob.glob(os.path.join(folder, "maximum-probability-maps*", f"*_MPM_{hemi}_MNI152.nii.gz"))
        if len(nii) != 1:
            raise FileNotFoundError(f"{folder}/maximum-probability-maps*: expected one MPM_{hemi}_MNI152.nii.gz, "
                                    f"found {len(nii)}")
        img = nib.load(nii[0])
        xml = open(nii[0][:-len(".nii.gz")] + ".xml", encoding="utf-8").read()
        known = {int(m.group(1)): m.group(2).strip()
                 for m in re.finditer(r'grayvalue="(\d+)">([^<]+)</Structure>', xml)}
        data = np.asarray(img.dataobj).astype(np.int16)
        missing = set(np.unique(data).tolist()) - {0} - set(known)
        if missing:
            raise ValueError(f"{nii[0]}: no name for value(s) {sorted(missing)[:10]}")
        if vol is None:
            vol, affine = np.zeros(data.shape, np.int16), img.affine
        elif data.shape != vol.shape or not np.allclose(img.affine, affine):
            raise ValueError(f"{folder}: the two hemispheres are not on the same grid")
        elif ((data > 0) & (vol > 0)).any():
            raise ValueError(f"{folder}: voxels labelled on both sides")
        vol[data > 0] = data[data > 0] + off
        names.update({v + off: f"{side}_{n}" for v, n in known.items()})
    return nib.Nifti1Image(vol, affine), names


def julich_deep_in_native(folder, fs_subject_dir, out_nii):
    """The deep areas of Julich-Brain (amygdala, hippocampal subfields, thalamic nuclei, ventral striatum, basal
    forebrain, cerebellum, ...: the areas of the maximum-probability map whose name is not in
    `fsaverage_surface`, plus the hippocampal subfields, which the surface file does carry, and without the
    volumetric gap maps, which are cortex) as a label volume in the patient's own space, written to `out_nii` with its names in `<out_nii minus .nii.gz>.lut.txt`.

    Each voxel of the grid of FreeSurfer's SynthMorph field gets the area of the MNI position that field gives
    it (`mni.native_to_mni`, whose displacement is read at the voxel centres, no interpolation), nearest
    voxel of the MNI map. The labels are therefore as good as the warp, a few mm at an area's border, and
    no FreeSurfer structure restricts them. Returns `(image, names)` for `label_segmentations`."""
    import glob
    from . import mni
    img, names = load_julich_mpm(folder)
    on_surface = set()
    for hemi in ("lh", "rh"):
        gii = nib.load(glob.glob(os.path.join(folder, "fsaverage_surface", f"{hemi}.JulichBrainAtlas_*.label.gii"))[0])
        on_surface |= {lab.label for lab in gii.labeltable.labels}
    deep = {v: n for v, n in names.items()                                   # n[2:]: without `L_` / `R_`
            if (n[2:] not in on_surface or "(Hippocampus" in n) and "GapMap" not in n}
    mpm = np.asarray(img.dataobj)
    lookup = np.zeros(int(mpm.max()) + 1, np.int16)
    lookup[list(deep)] = list(deep)
    mpm = lookup[mpm]
    warp = nib.load(os.path.join(fs_subject_dir, mni.WARP))
    field = np.asarray(warp.dataobj, np.float32)
    field = field.reshape(field.shape[:3] + (3,))
    out = np.zeros(field.shape[:3], np.int16)
    inv = np.linalg.inv(img.affine)
    for k in range(field.shape[0]):                                    # one slice at a time: the grid is 256^3
        ijk = np.stack(np.meshgrid([k], np.arange(field.shape[1]), np.arange(field.shape[2]), indexing="ij"), -1)
        pts = nib.affines.apply_affine(warp.affine, ijk.reshape(-1, 3)) + field[k].reshape(-1, 3)
        v = np.rint(nib.affines.apply_affine(inv, pts)).astype(int)
        ok = np.all((v >= 0) & (v < np.array(mpm.shape)), axis=1) & np.all(np.isfinite(pts), axis=1)
        sl = np.zeros(len(v), np.int16)
        sl[ok] = mpm[tuple(v[ok].T)]
        out[k] = sl.reshape(field.shape[1:3])
    res = nib.Nifti1Image(out, warp.affine)
    nib.save(res, out_nii)
    names = {v: deep[v] for v in np.unique(out) if v}
    with open(re.sub(r"\.nii(\.gz)?$", "", out_nii) + ".lut.txt", "w", encoding="utf-8") as f:
        for v, n in sorted(names.items()):
            f.write(f"{v} {n.replace(' ', '_')}\n")
    return res, names


def load_nilearn_atlases(data_dir):
    """Talairach Brodmann, Juelich (maxprob thr25) and Harvard-Oxford (cortical +
    subcortical) from nilearn, downloaded into `data_dir` on first use."""
    import nilearn.datasets as ds
    out = {}

    def add(col, fetch):
        try:
            a = fetch()
            img = a.maps if not isinstance(a.maps, str) else nib.load(a.maps)
            out[col] = (img, dict(enumerate(a.labels)))
        except Exception as e:                                   # noqa: BLE001
            print(f"  atlas {col} unavailable: {type(e).__name__}: {str(e)[:120]}")

    add("MNI-Brodmann", lambda: ds.fetch_atlas_talairach("ba", data_dir=data_dir))
    add("MNI-JulichBrain", lambda: ds.fetch_atlas_juelich("maxprob-thr25-1mm", data_dir=data_dir))
    add("_HO-cort", lambda: ds.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm", data_dir=data_dir))
    add("_HO-sub", lambda: ds.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=data_dir))
    return out


def label_mni(atlases, mni_pts):
    """Column name -> list of labels at MNI points. Harvard-Oxford cortical and
    subcortical are merged into one `MNI-HarvardOxford` column."""
    out = {}
    for col, (img, labels) in atlases.items():
        vals = sample_labels(img, mni_pts)
        out[col] = [labels.get(int(v), "N/A") if v > 0 else "N/A" for v in vals]
    if "_HO-cort" in out:
        cort, sub = out.pop("_HO-cort"), out.pop("_HO-sub", None)
        out["MNI-HarvardOxford"] = [c if c not in ("N/A", "Background") else (s if s else "N/A")
                                    for c, s in zip(cort, sub or [None] * len(cort))]
    return out
