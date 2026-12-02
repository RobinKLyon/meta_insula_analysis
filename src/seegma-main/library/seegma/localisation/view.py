"""view.py — the contacts of one subject in the browser: explored once localised, named by hand before (PROTOTYPE).

    seegma-localise view <subject>_localisation.toml            http://127.0.0.1:8766, opened in the browser
    seegma-localise view <toml> --port 8800 --no-browser
    seegma-localise view sub_*/sub_*_localisation.toml          several subjects: the cohort in MNI
    seegma-localise view <toml> --mni-atlas "AAL3=AAL3v1_1mm.nii.gz:AAL3v1_1mm.nii.txt"
    ssh -L 8766:127.0.0.1:8766 big-volta   then the command there, and the page on the Mac

(`python -m seegma.localisation.view ...` is the same command.)

One page: the T1 in three planes and in 3D, with over it, each on demand, the CT (through
`ct_vox_to_t1.txt`, metal above a threshold), one of FreeSurfer's parcellations of the patient
(Desikan, DKT, Destrieux, HCP-MMP1, Julich-Brain, aseg) with the name of the parcel under the cursor,
the pial and white surfaces, and the contacts of `contacts.tsv` as spheres. The list on the left
holds the leads and their contacts; a contact chosen there or clicked in the image shows its row of
`<subject>_anat.csv`.

"MNI" in the View panel shows the same contacts at the MNI coordinates of the anatomy file, over
MNI152NLin2009cAsym as FreeSurfer 8 ships it (the brain alone), with the template's own segmentation and
the MNI atlases the configuration names (`[atlases]`), each read by the function its MNI- column of the
anatomy file comes from. The CT, the patient's surfaces and the naming stay in the patient's space.

Which overlays there are. In the patient's space: FreeSurfer's parcellations found under the subject's
`mri/`, the volumes of `[segmentations]` in the configuration (THOMAS, thalamic nuclei: any label volume
on the patient's T1, with its table) and the deep Julich-Brain areas of the `anat` step. In MNI: the
template's segmentation, the atlases of `[atlases]`, and any label volume given with `--mni-atlas
NAME=VOLUME[:TABLE]` (table: lines `value name [r g b]`).

With several configurations the root page is the cohort (`Cohort`): every contact that has MNI
coordinates, folded by subject and coloured by subject, lead or any label column, over the template;
the menu of the header leads to each subject's own page. "Density" (MNI, one subject or the cohort)
draws `density_volume`: at each voxel of the template, the number of subjects with a contact within
a radius, or the number of contacts within it; "save as NIfTI" gives the volume, for a figure made
elsewhere (`nilearn.plotting.plot_stat_map(volume, bg_img=template, threshold=0.5)`).

"Reset view" undoes zoom, pan and rotation and puts the cursor at the middle of the implantation;
"Export PNG" saves the image without the cursor, transparent outside the head when asked. How to
use the page: docs/localisation/viewer.md.

"Name electrodes" replaces the Freeview route of docs/localisation/README.md ("No naming reference"):
after `--steps inputs brainmask coregister`, the cursor is put on the deepest contact of an electrode,
then on its outermost one, and each click is moved onto the metal next to it (`Viewer.snap`); with
the electrode's name and its number of contacts, the strip under the image shows the CT along the
lead with the contacts these clicks imply (`qc._reslice`). Save writes `<subject>_leads.csv`, the
table `[naming] reference = "table"` reads; that file is the only thing this page writes (the
configuration is not touched: the page says what to put in it).

How it is built. The server is the standard library (http.server), as `seegma-preproc web`: it
reads the subject's files with nibabel and sends them in the frame of the contacts (T1 scanner mm) -
volumes as NIfTI, surfaces and contacts as MZ3 meshes. The drawing is done in the browser by NiiVue
(https://github.com/niivue/niivue, BSD-2-Clause), one JavaScript file fetched on first use into
`$SEEGMA_CACHE` (`~/.cache/seegma`) and checked against its SHA-256 (`niivue_path`),
so the machine holding the data needs neither a display nor OpenGL. The server listens on
127.0.0.1 alone and has no password: on a server, reach it through an ssh tunnel.
"""

from __future__ import annotations

import argparse
import colorsys
import gzip
import hashlib
import html
import io
import json
import os
import re
import shutil
import struct
import threading
import time
import urllib.parse
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import nibabel as nib
import numpy as np
import pandas as pd

from seegma._assets import PAGE_CSS, wordmark_svg
from seegma.localisation import config, detect, labels, naming, qc, surface
from seegma.version import code_version

__all__ = ["Viewer", "serve", "main"]

# FreeSurfer's parcellations of the patient: (name on the page, file under mri/, annotation whose
# names and colours the cortex takes when FreeSurferColorLUT does not hold them)
ATLASES = [("DKT", "aparc.DKTatlas+aseg.mgz", None),
           ("Desikan", "aparc+aseg.mgz", None),
           ("Destrieux", "aparc.a2009s+aseg.mgz", None),
           ("HCP-MMP1", "HCPMMP1+aseg.mgz", "HCPMMP1"),
           ("Julich-Brain", "JulichBrain31+aseg.mgz", "JulichBrain31"),
           ("ASEG", "aseg.mgz", None)]
# MNI152NLin2009cAsym as FreeSurfer 8 ships it (SynthMorph's target, the frame of the MNI column): the brain
# alone, so that the 3D view shows a brain, and its own segmentation
MNI_DIR = os.path.join("average", "mni_icbm152_nlin_asym_09c")
MNI_T1 = "mni_icbm152_t1_tal_nlin_asym_09c_masked.nii.gz"
MNI_ASEG = "ASEG (template)"
SURFACES = [("lh.pial", "left pial"), ("rh.pial", "right pial"), ("lh.white", "left white"), ("rh.white", "right white")]
# the palette of seegma.viz.brain (no grey: grey is what has no value)
PALETTE = ["#4477AA", "#66CCEE", "#EE6677", "#EE7733", "#AA3377", "#228833", "#DDCC77", "#EE3377", "#882255",
           "#999933", "#009988", "#8833AA", "#CC6677", "#117733", "#CCBB44", "#DDAA33", "#33BBEE", "#AA4499",
           "#44AA99"]
NO_VALUE = "#9aa3ad"
CONTACT_RADIUS_MM = 1.0


# ---------------------------------------------------------------------------
# what the browser is sent
# ---------------------------------------------------------------------------

def nifti_bytes(data, affine, labels=False):
    """A gzipped NIfTI-1 of `data` with `affine` as its sform (the one NiiVue reads). `labels`: the
    header says the values are labels (intent 1002), without which NiiVue draws a parcellation as a
    continuous map - no outline, and the low values in the colour of the background."""
    data = np.asanyarray(data)
    if data.dtype.kind == "f":
        data = data.astype("<f4")
    elif data.dtype.kind in "iu" and data.dtype.itemsize > 2:
        # labels and CT counts fit 16 bits; NiiVue turns 32-bit integers into 64-bit floats
        lo, hi = (int(data.min()), int(data.max())) if data.size else (0, 0)
        data = data.astype("<i2") if -32768 <= lo and hi < 32768 else data.astype("<f4")
    else:
        data = data.astype(data.dtype.newbyteorder("<"))      # an .mgz is big-endian
    img = nib.Nifti1Image(data, affine)
    img.header.set_sform(affine, code=1)
    img.header.set_qform(affine, code=0)
    if labels:
        img.header.set_intent("label")
    return gzip.compress(img.to_bytes(), compresslevel=1)


def mz3_bytes(vertices, faces, rgba=None):
    """A mesh in NiiVue's MZ3 layout: 16-byte header, faces (uint32), vertices (float32, mm), then one
    RGBA per vertex when given. Gzipped."""
    attr = 3 | (4 if rgba is not None else 0)
    out = struct.pack("<HHIII", 23117, attr, len(faces), len(vertices), 0)
    out += np.ascontiguousarray(faces, "<u4").tobytes() + np.ascontiguousarray(vertices, "<f4").tobytes()
    if rgba is not None:
        out += np.ascontiguousarray(rgba, "u1").tobytes()
    return gzip.compress(out, compresslevel=1)


def icosphere(subdivisions=1):
    """Vertices (unit sphere) and faces of an icosahedron subdivided `subdivisions` times."""
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        mid, nf = {}, []

        def middle(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                mid[key] = len(v) - 1
            return mid[key]
        for a, b, c in f:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f)


def spheres(centres, colours, radius=CONTACT_RADIUS_MM):
    """One mesh holding a sphere of `radius` mm at each centre, each in its colour ('#rrggbb')."""
    v, f = icosphere(1)
    centres = np.asarray(centres, float).reshape(-1, 3)
    verts = (centres[:, None, :] + radius * v[None]).reshape(-1, 3)
    faces = (f[None] + (np.arange(len(centres)) * len(v))[:, None, None]).reshape(-1, 3)
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] + [255] for c in colours], np.uint8)
    return verts, faces, np.repeat(rgb, len(v), axis=0)


def tube(a, b, radius=0.3, sides=8):
    """Vertices and faces of a thin open tube from a to b (mm)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = b - a
    if np.linalg.norm(u) < 1e-6:
        return np.empty((0, 3)), np.empty((0, 3), int)
    u = u / np.linalg.norm(u)
    v = np.cross(u, [0, 0, 1.0] if abs(u[2]) < 0.9 else [0, 1.0, 0])
    v /= np.linalg.norm(v)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = radius * (np.cos(ang)[:, None] * v + np.sin(ang)[:, None] * np.cross(u, v))
    i = np.arange(sides)
    j = (i + 1) % sides
    return np.vstack([a + ring, b + ring]), np.vstack([np.c_[i, j, i + sides], np.c_[j, j + sides, i + sides]])


def marker_mesh(electrodes, radius=1.2):
    """The clicks of the naming table as one mesh: a sphere on each end clicked, a smaller one on each bend
    point of a lead placed by hand, a tube along them.
    electrodes: [(colour, deep or None, outer or None[, bends]), ...]."""
    V, F, C, n = [], [], [], 0
    for colour, deep, outer, *rest in electrodes:
        bends = [list(b)[:3] for b in (rest[0] if rest else []) or [] if b is not None]
        rgba = [int(colour[i:i + 2], 16) for i in (1, 3, 5)] + [255]
        parts = [spheres([p], [colour], radius)[:2] for p in (deep, outer) if p is not None]
        parts += [spheres([b], [colour], radius * 0.7)[:2] for b in bends]
        if deep is not None and outer is not None:
            path = [deep] + bends + [outer]
            parts += [tube(a, b) for a, b in zip(path[:-1], path[1:])]
        for v, f in parts:
            V.append(v), F.append(f + n), C.append(np.tile(rgba, (len(v), 1)))
            n += len(v)
    if not V:
        return None
    return mz3_bytes(np.vstack(V), np.vstack(F), np.vstack(C).astype(np.uint8))


_CONTACT = re.compile(r"^(?P<lead>.*?)(?P<num>\d+)$")       # naming.split_contact: every trailing digit is the number


def colour_of(name):
    """A colour for a label that has none, the same at every run; left and right of one region share it."""
    key = name.lower()
    for side in ("ctx-lh-", "ctx-rh-", "ctx_lh_", "ctx_rh_", "left-", "right-", "ctx_l_", "ctx_r_", "l_", "r_"):
        if key.startswith(side):
            key = key[len(side):]
            break
    h = zlib.crc32(key.encode())
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360, 0.45 + ((h >> 9) % 20) / 100, 0.55 + ((h >> 15) % 35) / 100)
    return int(r * 255), int(g * 255), int(b * 255)


def read_names_lut(path):
    """value -> name, or value -> (name, r, g, b) when the line gives a colour: `value name [r g b ...]`,
    the layout of FreeSurferColorLUT.txt and of the tables beside AAL3 or a THOMAS volume (`value name`)."""
    lut = {}
    with open(path) as f:
        for line in f:
            q = line.split()
            if len(q) >= 2 and q[0].isdigit():
                rgb = q[2:5] if len(q) >= 5 and all(x.isdigit() and int(x) < 256 for x in q[2:5]) else None
                lut[int(q[0])] = (q[1], *map(int, rgb)) if rgb else q[1]
    return lut


def density_volume(points_by_subject, affine, shape, radius_mm=5.0, measure="subjects"):
    """Where the contacts of a cohort are, as a volume on the grid (`affine`, `shape`): at each voxel, the
    number of subjects with at least one contact within `radius_mm` of its centre (measure "subjects"), or
    the number of contacts within it ("contacts"). points_by_subject: {subject: (n, 3) mm in the grid's space}."""
    A, shape = np.asarray(affine, float), tuple(int(n) for n in shape)
    inv, zooms = np.linalg.inv(A), np.sqrt((A[:3, :3] ** 2).sum(0))
    reach = [np.arange(-int(np.ceil(radius_mm / z)) - 1, int(np.ceil(radius_mm / z)) + 2) for z in zooms]
    off = np.stack(np.meshgrid(*reach, indexing="ij"), -1).reshape(-1, 3)        # every voxel that can be in reach
    out = np.zeros(int(np.prod(shape)), np.int32)
    for pts in points_by_subject.values():
        pts = np.asarray(pts, float).reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if not len(pts):
            continue
        vox = nib.affines.apply_affine(inv, pts)
        idx = np.floor(vox).astype(int)[:, None, :] + off[None]
        near = np.linalg.norm((idx - vox[:, None, :]) @ A[:3, :3].T, axis=2) <= radius_mm
        idx = idx[near & np.all((idx >= 0) & (idx < shape), axis=2)]
        flat = np.ravel_multi_index(idx.T, shape)
        if measure == "subjects":
            out[np.unique(flat)] += 1
        else:
            out += np.bincount(flat, minlength=len(out)).astype(np.int32)
    return out.reshape(shape)


def read_colour_lut(path):
    """value -> (name, r, g, b) from FreeSurferColorLUT.txt."""
    lut = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5 and p[0].isdigit():
                lut[int(p[0])] = (p[1], int(p[2]), int(p[3]), int(p[4]))
    return lut


# ---------------------------------------------------------------------------
# one subject
# ---------------------------------------------------------------------------

class Viewer:
    """The files of one localised subject, turned into what the page asks for; each is made once and kept."""

    native = True          # the patient's own images can be shown (not so for a cohort)

    def __init__(self, toml_path, extra_mni=None):
        """extra_mni: {name: (label volume in MNI, lookup table or None)}, atlases to show in MNI besides
        those of the configuration (`--mni-atlas`)."""
        self.extra_mni = dict(extra_mni or {})
        self.cfg = cfg = config.load(toml_path)
        self.id = cfg["subject"]
        self.dir = os.path.join(cfg["output_dir"], self.id)
        fs = cfg["freesurfer"]
        self.fs_home = fs["home"]
        self.fs_dir = os.path.join(fs["subjects_dir"], fs["subject"]) if fs["subjects_dir"] else ""
        self._cache, self._lock = {}, threading.Lock()
        self.contacts = self._read_contacts()

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def fs(self, *p):
        return os.path.join(self.fs_dir, *p)

    def kept(self, key, make):
        with self._lock:                 # one at a time: a CT is hundreds of MB while it is read
            if key not in self._cache:
                self._cache[key] = make()
            return self._cache[key]

    # ------------------------------------------------------------------ contacts
    def _read_contacts(self):
        self.label_columns = []
        if not os.path.exists(self.path("contacts.tsv")):        # before `name`: the page is there to name
            return pd.DataFrame(columns=["name", "lead", "x", "y", "z", "kind", "model", "mni"])
        c = pd.read_csv(self.path("contacts.tsv"), sep="\t", keep_default_na=False)
        lead = c["shaft_name"].astype(str) if "shaft_name" in c else pd.Series("", index=c.index)
        shaft = c["detected_shaft"].astype(str) if "detected_shaft" in c else pd.Series("?", index=c.index)
        lead = lead.where(lead != "", "shaft " + shaft)
        name = c["name"].astype(str) if "name" in c else pd.Series("", index=c.index)
        number = c["number"].astype(str) if "number" in c else pd.Series(np.arange(1, len(c) + 1).astype(str), index=c.index)
        out = pd.DataFrame({"name": name.where(name != "", lead + " #" + number), "lead": lead,
                            "x": c["x"].astype(float), "y": c["y"].astype(float), "z": c["z"].astype(float),
                            "kind": c["kind"] if "kind" in c else "detected",
                            "model": c["model"] if "model" in c else ""})
        anat = self.path(f"{self.id}_anat.csv")
        if os.path.exists(anat):
            a = pd.read_csv(anat, sep="\t", skiprows=2, keep_default_na=False, dtype=str).set_index("contact")
            a = a[~a.index.duplicated()].reindex(out["name"])
            skip = {"MNI", "T1pre Scanner Based", "kind", "model"}
            self.label_columns = [col for col in a.columns
                                  if col not in skip and not a[col].fillna("N/A").isin(["N/A", ""]).all()]
            for col in self.label_columns:
                out[col] = a[col].fillna("N/A").to_numpy()
            out["mni"] = [[float(v) for v in s.strip("[]").split(",")] if isinstance(s, str) and s.startswith("[")
                          else None for s in a["MNI"]] if "MNI" in a else None
        else:
            out["mni"] = None
        return out

    def colours(self, by="lead"):
        """The colour of each contact and the legend [(value, colour), ...]: by lead, or by the values of
        one column (most frequent first, the palette going round; what has no value in grey)."""
        values = self.contacts[by if by in self.contacts else "lead"].astype(str)
        order = list(dict.fromkeys(values)) if by == "lead" else list(values.value_counts().index)
        named = [v for v in order if v not in ("N/A", "", "nan")]
        table = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(named)}
        return [table.get(v, NO_VALUE) for v in values], [(v, table[v]) for v in named]

    def describe(self):
        """What the page needs to draw itself (JSON)."""
        c = self.contacts
        colours, _ = self.colours("lead")
        rows = [dict(name=r["name"], lead=r["lead"], xyz=[r["x"], r["y"], r["z"]], mni=r["mni"], kind=r["kind"],
                     model=r["model"], labels={col: r[col] for col in self.label_columns})
                for r in c.to_dict("records")]
        leads = [dict(name=k, n=len(g), colour=colours[c.index.get_loc(g.index[0])], model=str(g["model"].iloc[0]))
                 for k, g in c.groupby("lead", sort=False)]
        for r in rows:
            r["group"] = r["lead"]                      # what the list on the left folds the contacts under
        has_ct = self.native and os.path.exists(self.path("ct_vox_to_t1.txt")) and bool(self.cfg["images"]["ct"])
        thr, thr_from = self.threshold() if has_ct else (None, "")
        return dict(subject=self.id, version=code_version(), contacts=rows, leads=leads, groups=leads, native=self.native,
                    label_columns=self.label_columns, colour_by=["lead", "kind"] + self.label_columns,
                    atlases=self.atlas_names(),
                    surfaces=[dict(id=s, title=t) for s, t in SURFACES
                              if self.fs_dir and os.path.exists(self.fs("surf", s))],
                    ct=has_ct, ct_threshold=thr, ct_threshold_from=thr_from, radius=CONTACT_RADIUS_MM,
                    mni=dict(available=self.mni_available(), atlases=self.mni_atlas_names()),
                    palette=PALETTE, pitch_range=list(self.cfg["shafts"]["pitch_range"]))

    # ------------------------------------------------------------------ volumes
    def t1(self):
        def make():
            img = nib.load(self.cfg["images"]["t1"])
            data = np.asanyarray(img.dataobj)
            return nifti_bytes(data.reshape(data.shape[:3]) if data.ndim > 3 else data, img.affine)
        return self.kept("t1", make)

    def ct(self):
        """The CT with `ct_vox_to_t1.txt` as its header, cut to the box of the T1's field of view."""
        def make():
            img, t1 = nib.load(self.cfg["images"]["ct"]), nib.load(self.cfg["images"]["t1"])
            vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
            n = np.array(t1.shape[:3]) - 1
            corners = np.array([[i, j, k] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])], float)
            v = nib.affines.apply_affine(np.linalg.inv(vox2t1) @ t1.affine, corners)
            shape = np.array(img.shape[:3])
            lo = np.clip(np.floor(v.min(0)).astype(int), 0, shape - 1)
            hi = np.clip(np.ceil(v.max(0)).astype(int) + 1, lo + 1, shape)
            data = np.asanyarray(img.dataobj[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
            shift = np.eye(4)
            shift[:3, 3] = lo
            return nifti_bytes(data.reshape(data.shape[:3]), vox2t1 @ shift)
        return self.kept("ct", make)

    def ct_volume(self):
        """The CT sampled at T1 scanner mm (`qc.Volume`), whole and in float32: for the clicks."""
        def make():
            img = nib.load(self.cfg["images"]["ct"])
            data = np.asarray(img.dataobj, np.float32)
            return qc.Volume(data.reshape(data.shape[:3]), np.linalg.inv(np.loadtxt(self.path("ct_vox_to_t1.txt"))))
        return self.kept("ct_volume", make)

    def threshold(self):
        """(metal threshold, where it comes from): that of `detect` when it has run (detection.json), else
        computed here as `detect` will (`Subject.step_detect`: the brain mask carried to the CT, the CT
        smoothed, `detect.metal_threshold`); 1500 when there is no brain mask yet."""
        def make():
            if os.path.exists(self.path("detection.json")):
                return float(json.load(open(self.path("detection.json")))["threshold"]), "detection.json"
            if not os.path.exists(self.path("t1_brainmask.nii.gz")):
                return 1500.0, "a default (no brain mask yet)"
            from scipy import ndimage
            d, ct, mask_img = self.cfg["detection"], nib.load(self.cfg["images"]["ct"]), nib.load(self.path("t1_brainmask.nii.gz"))
            data = np.asarray(ct.dataobj)
            data = data.reshape(data.shape[:3])
            zooms = np.array(ct.header.get_zooms()[:3], float)
            mask = detect.ct_brain_mask(np.asarray(mask_img.dataobj), mask_img.affine, data.shape,
                                        np.loadtxt(self.path("ct_vox_to_t1.txt")), zooms, margin_mm=d["mask_margin_mm"])
            sm = ndimage.gaussian_filter(data.astype(np.float32), d["sigma_mm"] / zooms)
            return detect.metal_threshold(sm, mask, frac=d["frac"]), "computed as the detection will"
        return self.kept("threshold", make)

    def snap(self, point, radius=1.5, step=0.25, max_shift=2.5):
        """A click moved onto the metal next to it: the centre of the CT's brightest voxels (within 20 % of
        the brightest, and above the metal threshold) in a sphere of `radius` mm, followed four times. Left
        where it is when no metal lies within `radius`, and never moved by more than `max_shift`."""
        vol, thr = self.ct_volume(), self.threshold()[0]
        g = np.arange(-radius, radius + 1e-9, step)
        off = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        off = off[np.linalg.norm(off, axis=1) <= radius]
        p0 = c = np.asarray(point, float)
        snapped = False
        for _ in range(4):
            val = vol(c + off)
            if val.max() < thr:
                break
            new = (c + off)[val >= max(thr, 0.8 * val.max())].mean(0)
            if np.linalg.norm(new - p0) > max_shift:
                break
            c, snapped = new, True
        return dict(xyz=[round(float(v), 3) for v in c], snapped=snapped, shift_mm=round(float(np.linalg.norm(c - p0)), 2),
                    value=round(float(vol(c[None])[0]), 1), threshold=round(thr, 1))

    def sheet_points(self, name, deep, outer, n, bends, rows=1):
        """The contacts of a grid or strip placed by hand, as the `name` step will place them
        (`surface.place_surface_by_hand`: the reference's layout of the lead if it has the lead with `n`
        contacts, else `rows` rows; each contact onto the CT's metal next to it, the named leads of
        contacts.tsv keeping theirs). Returns (positions, how many on metal)."""
        clicks = np.array([list(deep)[:3]] + [list(b)[:3] for b in bends] + [list(outer)[:3]], float)
        nums = [1] + [int(b[3]) if len(b) > 3 else None for b in bends] + [int(n)]
        lead = naming.ManualLead(int(n), clicks, nums, int(rows), True)
        cols = ["detected_shaft", "number", "x", "y", "z", "kind", "shaft_name", "name"]
        have = os.path.exists(self.path("contacts.tsv"))
        contacts = pd.read_csv(self.path("contacts.tsv"), sep="\t", keep_default_na=False,
                               na_values={"shaft_name": [""]}) if have else pd.DataFrame(columns=cols)
        ref_native = None
        nm = self.cfg["naming"]
        if nm["reference"] != "none" and os.path.exists(self.path("native_to_reference.txt")):
            try:
                ref, _ = surface.drop_aliases(naming.read_reference(nm["path"], nm["reference"], nm["workbook_subject"]))
                M = np.loadtxt(self.path("native_to_reference.txt"))
                ref_native = ref.copy()
                ref_native[["x", "y", "z"]] = naming._apply(np.linalg.inv(M), ref[["x", "y", "z"]].to_numpy(float))
            except Exception:                                      # noqa: BLE001 - the preview does without
                ref_native = None
        vol = self.ct_volume()
        out, info = surface.place_surface_by_hand(contacts, {name or "?": lead}, ref_native, vol.data,
                                                  np.linalg.inv(vol.s2v), self.threshold()[0])
        g = out[out.shaft_name.astype(str) == (name or "?")].sort_values("number")
        return g[["x", "y", "z"]].to_numpy(float), int(info[name or "?"]["on_metal"])

    def shaft_png(self, deep, outer, n, name="", bends=(), rows=1, sheet=False):
        """The CT resliced along the line of the two clicks (`qc._reslice`, the panel of leads.png: the
        brightest voxel of a 3 mm slab, the metal threshold outlined in red), with the `n` contacts the
        table implies as crosses, evenly spaced from the deepest click (left) to the outermost. With bend
        points (a lead placed by hand), the contacts follow them (`naming.along_clicks`) and the CT is cut
        in the plane the lead bends in."""
        from matplotlib.figure import Figure
        clicks = np.array([list(deep)[:3]] + [list(b)[:3] for b in bends] + [list(outer)[:3]], float)
        n = max(2, min(int(n), 256 if sheet else 64))
        nums = [1] + [int(b[3]) if len(b) > 3 else None for b in bends] + [n]
        length = float(np.linalg.norm(np.diff(clicks, axis=0), axis=1).sum())
        if sheet:
            pts, on = self.sheet_points(name, deep, outer, n, bends, rows)
            title = (f"{name}: {n} contacts as a {'grid of ' + str(rows) + ' rows' if rows > 1 else 'strip'}, {on} on "
                     f"the CT's metal (crosses); rings: the clicks; red: the metal threshold")
        else:
            pts = naming.along_clicks(clicks, n, nums)
            title = (f"{name}: {n} contacts over {length:.1f} mm, {length / (n - 1):.2f} mm apart if evenly spaced "
                     f"(crosses); rings: the clicks; red: the metal threshold")
        fig = Figure(figsize=(9, 2.0 if not (sheet and rows > 1) else 4.0), dpi=120)
        ax = fig.subplots()
        sets = [(pts, dict(c=qc.OURS, marker="+", s=42, linewidths=1.0), None),
                (clicks, dict(facecolors="none", edgecolors=qc.REF, marker="o", s=110, linewidths=1.0), None)]
        if sheet and surface.lead_shape(pts) == "grid":           # unrolled: a plane cut of a curved grid is all metal
            qc._sheet_panel(ax, self.ct_volume(), self.threshold()[0], pts, sets, title)
            fig.tight_layout(pad=0.4)
            out = io.BytesIO()
            fig.savefig(out, format="png")
            return out.getvalue()
        opts = qc._curve_opts(pts) if len(bends) or sheet else {}
        opts["half_width"] = max(7.0, opts.get("half_width", 0.0) - (0.0 if sheet else 5.0))
        qc._reslice(ax, self.ct_volume(), self.threshold()[0], sets, title, **opts)
        c, u, _, _ = qc._frame(pts, opts.get("in_plane", False))
        if (deep - c) @ u > (outer - c) @ u:          # the deepest contact on the left, always
            ax.invert_xaxis()
        ax.set_xlabel("mm along the lead", fontsize=6)
        fig.tight_layout(pad=0.4)
        out = io.BytesIO()
        fig.savefig(out, format="png")
        return out.getvalue()

    # ------------------------------------------------------------------ the naming table
    def leads_path(self):
        return self.path(f"{self.id}_leads.csv")

    def manual_path(self):
        return self.path(f"{self.id}_manual_leads.csv")

    def read_leads(self):
        """The electrodes of `<subject>_leads.csv` when it exists: per lead, its lowest-numbered row as the
        deepest contact and its highest as the outermost, whose number is the lead's contact count."""
        out, path = [], self.leads_path()
        if os.path.exists(path):
            rows = {}
            for r in pd.read_csv(path).to_dict("records"):
                m = _CONTACT.match(str(r["contact"]).strip())
                if m:
                    rows.setdefault(m.group("lead"), []).append((int(m.group("num")), [float(r["x"]), float(r["y"]), float(r["z"])]))
            for lead, pts in rows.items():
                pts.sort()
                out.append(dict(name=lead, n=pts[-1][0] if len(pts) > 1 or pts[0][0] > 1 else None,
                                deep=pts[0][1] if pts[0][0] == 1 else None,
                                outer=pts[-1][1] if pts[-1][0] > 1 else None))
        manual = naming.read_manual_leads(self.manual_path()) if os.path.exists(self.manual_path()) else {}
        for e in out:
            if e["name"] in manual:
                m = manual[e["name"]]
                e["manual"], e["rows"], e["surface"] = True, int(m.rows), bool(m.surface)
                e["bends"] = [[float(v) for v in p] + ([k] if k is not None else []) for p, k in zip(m.points[1:-1], m.nums[1:-1])]
        return out

    def leads_problems(self, electrodes):
        """What stops a table from being written, as sentences."""
        problems, seen = [], set()
        for e in electrodes:
            name = str(e.get("name") or "").strip()
            if not name:
                problems.append("an electrode has no name")
            elif name[-1].isdigit():
                problems.append(f"{name}: a name ending with a digit cannot be written in this table, whose reader "
                                f"(naming.split_contact) takes every trailing digit as the contact number")
            elif any(ch in name for ch in ",\n\r\"\t"):
                problems.append(f"{name!r}: a comma, a quote or a tab in a name")
            elif name in seen:
                problems.append(f"{name}: two electrodes with this name")
            seen.add(name)
            if e.get("deep") is None or e.get("outer") is None:
                problems.append(f"{name or '?'}: {'deepest' if e.get('deep') is None else 'outermost'} contact not placed")
            n, sheet = e.get("n"), bool(e.get("manual") and e.get("surface"))
            if not isinstance(n, int) or not 2 <= n <= (256 if sheet else 64):
                problems.append(f"{name or '?'}: the number of the outermost contact is missing (2 or more)")
            rows = e.get("rows") or 1
            if sheet and (not isinstance(rows, int) or rows < 1 or (isinstance(n, int) and n % rows)):
                problems.append(f"{name or '?'}: {n} contacts cannot make {rows} rows of the same length")
            bends = e.get("bends") or []
            if not isinstance(bends, list) or not all(isinstance(b, list) and len(b) in (3, 4) for b in bends):
                problems.append(f"{name or '?'}: bend points must be [x, y, z] or [x, y, z, contact number] each")
            elif bends and not e.get("manual"):
                problems.append(f"{name or '?'}: bend points are only used for a lead placed by hand")
            elif sheet and isinstance(n, int):
                nums = [int(b[3]) if len(b) > 3 else None for b in bends]
                if any(k is None or not 1 < k < n for k in nums) or len(set(nums)) < len(nums):
                    problems.append(f"{name or '?'}: every click of a grid or strip carries the number of its contact, "
                                    f"between 2 and {n - 1}, each number once")
                elif isinstance(rows, int) and rows > 1 and not n % rows:
                    cols = n // rows
                    rc = np.array([[(k - 1) // cols, (k - 1) % cols, 1] for k in {1, n, *nums}], float)
                    if np.linalg.matrix_rank(rc) < 3:
                        problems.append(f"{name or '?'}: a grid needs a numbered click off the line from contact 1 to "
                                        f"contact {n}: a third corner ({cols} or {n - cols + 1})")
            elif bends and isinstance(n, int) and e.get("deep") is not None and e.get("outer") is not None:
                nums = [1] + [int(b[3]) for b in self._along(e) if len(b) > 3] + [n]
                if any(b <= a for a, b in zip(nums[:-1], nums[1:])):
                    problems.append(f"{name or '?'}: the numbers of the bend points must lie between 1 and {n} and "
                                    f"increase from the deepest click to the outermost, got {nums}")
        return problems

    def write_leads(self, electrodes):
        """Writes `<subject>_leads.csv` (contact,x,y,z: `<name>1` then `<name><n>` per electrode, T1 scanner
        mm), through a temporary file. A table that was there before this server first wrote one is kept
        beside it, once, as `<subject>_leads.csv.before_<time>`."""
        problems = self.leads_problems(electrodes)
        if problems:
            raise ValueError("; ".join(problems))
        path, kept = self.leads_path(), None
        if os.path.exists(path) and not getattr(self, "_wrote_leads", False):
            kept = f"{path}.before_{time.strftime('%Y%m%dT%H%M%S')}"
            shutil.copy2(path, kept)
        lines = ["contact,x,y,z"]
        for e in electrodes:
            for num, p in ((1, e["deep"]), (e["n"], e["outer"])):
                lines.append(f"{e['name'].strip()}{num},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}")
        with open(path + ".tmp", "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(path + ".tmp", path)
        # the leads placed by hand: every click, in order along the lead, for `[naming] manual`. Written
        # header-only when none is left, so that a configuration that names the file still reads it
        manual = [e for e in electrodes if e.get("manual")]
        mpath = self.manual_path()
        if manual or os.path.exists(mpath):
            rows = ["lead,n,point,x,y,z,num,rows,surface"]
            for e in manual:
                points = [("deepest", e["deep"])] + [("bend", b) for b in self._along(e)] + [("outermost", e["outer"])]
                nums = [1] + [int(b[3]) if len(b) > 3 else "" for b in self._along(e)] + [e["n"]]
                sheet = int(bool(e.get("surface")))
                rows += [f"{e['name'].strip()},{e['n']},{w},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{k},"
                         f"{(e.get('rows') or 1) if sheet else 1},{sheet}" for (w, p), k in zip(points, nums)]
            with open(mpath + ".tmp", "w") as f:
                f.write("\n".join(rows) + "\n")
            os.replace(mpath + ".tmp", mpath)
        self._wrote_leads = True
        return dict(path=path, electrodes=len(electrodes), kept=kept, time=time.strftime("%H:%M:%S"),
                    manual=len(manual), manual_path=mpath if manual else None)

    @staticmethod
    def _along(e):
        """The bend points of a lead in order from its deepest click to its outermost one (by their position
        along the line between the two), whatever order they were clicked in."""
        a, b = np.asarray(e["deep"], float), np.asarray(e["outer"], float)
        bends = [list(map(float, p[:3])) + ([int(p[3])] if len(p) > 3 and p[3] is not None else []) for p in e.get("bends") or []]
        return sorted(bends, key=lambda p: float((np.asarray(p[:3]) - a) @ (b - a)))

    def then(self):
        """What to put in the configuration and to run once the table is written."""
        toml = self.cfg["_config_path"]
        manual = (f'manual = "{self.manual_path()}"   # the leads placed by hand\n'
                  if os.path.exists(self.manual_path()) else "")
        return (f'In {toml}:\n\n[naming]\nreference = "table"\npath = "{self.leads_path()}"\n{manual}\n[counts]\n'
                f'source = "reference"      # or "channels", with [naming] channels = the recording\'s channels.tsv\n\n'
                f"Then:\n\nseegma-localise run {toml} --steps detect shafts name qc --force")

    def segmentation_files(self):
        """Label volumes made on the patient's T1 outside FreeSurfer's parcellations: name -> (volume, lookup
        table or None). Those of `[segmentations]` (THOMAS, thalamic nuclei...), and the deep Julich-Brain
        areas the `anat` step brought to the patient."""
        out = {}
        if os.path.exists(self.path("julich_deep.nii.gz")):
            lut = self.path("julich_deep.lut.txt")
            out["Julich-Brain-deep"] = (self.path("julich_deep.nii.gz"), lut if os.path.exists(lut) else None)
        for col, spec in self.cfg["segmentations"].items():
            vol = spec["volume"].replace(config.FS_DIR, self.fs_dir)
            if os.path.isfile(vol):
                out[col] = (vol, spec.get("lut") or None)
        return out

    def atlas_names(self):
        """The overlays of the patient's space: FreeSurfer's parcellations that exist, then the segmentations."""
        if not self.native:
            return []
        fs = [name for name, f, _ in ATLASES if self.fs_dir and os.path.exists(self.fs("mri", f))]
        return fs + [n for n in self.segmentation_files() if n not in fs]

    def atlas(self, name):
        def make():
            f = dict((n, f) for n, f, _ in ATLASES).get(name)
            img = nib.load(self.fs("mri", f) if f and os.path.exists(self.fs("mri", f)) else self.segmentation_files()[name][0])
            data = np.asanyarray(img.dataobj)
            return nifti_bytes(np.rint(data.reshape(data.shape[:3])).astype(np.int32), img.affine, labels=True)
        return self.kept(("atlas", name), make)

    def fs_colours(self):
        path = os.path.join(self.fs_home, "FreeSurferColorLUT.txt") if self.fs_home else ""
        return read_colour_lut(path) if os.path.exists(path) else {}

    @staticmethod
    def lut_json(data, lut):
        """NiiVue's label colour map: the values present in `data`, each with its name and colour from
        `lut` (value -> (name, r, g, b), or value -> name: a colour is then made from the name)."""
        R, G, B, A, I, names = [], [], [], [], [], []
        for v in [0] + [int(v) for v in np.unique(data) if v > 0]:
            entry = lut.get(v, f"label {v}")
            n, r, g, b = entry if isinstance(entry, tuple) else (entry, 0, 0, 0)
            if (r, g, b) == (0, 0, 0) and v:
                r, g, b = colour_of(str(n))
            R.append(r), G.append(g), B.append(b), A.append(255 if v else 0), I.append(v), names.append(str(n) if v else "")
        return json.dumps(dict(R=R, G=G, B=B, A=A, I=I, labels=names)).encode()

    def atlas_lut(self, name):
        """The colour map of one of the patient's parcellations, in FreeSurfer's colours."""
        f, annot = dict((n, (f, a)) for n, f, a in ATLASES).get(name, (None, None))

        def make():
            if not (f and os.path.exists(self.fs("mri", f))):          # a segmentation: its own table, else FreeSurfer's
                vol, table = self.segmentation_files()[name]
                return self.lut_json(np.rint(np.asanyarray(nib.load(vol).dataobj)), read_names_lut(table) if table else self.fs_colours())
            lut = self.fs_colours()
            if annot:
                import nibabel.freesurfer as nfs
                for hemi, base in (("lh", 1000), ("rh", 2000)):
                    p = self.fs("label", f"{hemi}.{annot}.annot")
                    if os.path.exists(p):
                        _, ctab, names = nfs.read_annot(p)
                        # an annotation written with grey levels as its colours carries no palette (Julich-Brain:
                        # `labels.julich_fsaverage_to_annot` numbers its areas 1, 2, 3... as r = g = b, which on a
                        # T1 reads as no overlay at all): the colours are then made from the names
                        palette = not np.all((ctab[:, 0] == ctab[:, 1]) & (ctab[:, 1] == ctab[:, 2]))
                        for i, n in enumerate(names):
                            lut[base + i] = (n.decode(), *(int(x) for x in ctab[i, :3])) if palette else n.decode()
            return self.lut_json(np.asanyarray(nib.load(self.fs("mri", f)).dataobj), lut)
        return self.kept(("lut", name), make)

    # ------------------------------------------------------------------ MNI
    def mni_path(self, *p):
        return os.path.join(self.fs_home, MNI_DIR, *p) if self.fs_home else ""

    def mni_atlas_names(self):
        """The MNI atlases there are to show: the template's own segmentation, and those the configuration
        names (`[atlases]`, the ones behind the MNI- columns of the anatomy file). Nothing is loaded here."""
        a = self.cfg["atlases"]
        names = [MNI_ASEG] if os.path.exists(self.mni_path("synthseg.t1.nii.gz")) else []
        names += [n for n, key in (("Julich-Brain", "julich_brain"), ("AAL3", "aal3"), ("HCP-MMP1", "hcp_mmp1_volume")) if a[key]]
        names += ["Harvard-Oxford cortical", "Harvard-Oxford subcortical", "Brodmann (Talairach)"] if a["nilearn_data"] else []
        return names + [n for n in self.extra_mni if n not in names]

    def mni_available(self):
        return bool(os.path.exists(self.mni_path(MNI_T1)) and len(self.contacts) and self.contacts["mni"].notna().any())

    def mni_t1(self):
        def make():
            img = nib.load(self.mni_path(MNI_T1))
            return nifti_bytes(np.asanyarray(img.dataobj), img.affine)
        return self.kept("mni_t1", make)

    def mni_atlas(self, name):
        """(NIfTI, colour map) of an MNI atlas, read by the function the anatomy file's column comes from."""
        def make():
            a = self.cfg["atlases"]
            if name in self.extra_mni:
                vol, table = self.extra_mni[name]
                img, lut = nib.load(vol), (read_names_lut(table) if table else {})
            elif name == MNI_ASEG:
                img, lut = nib.load(self.mni_path("synthseg.t1.nii.gz")), self.fs_colours()
            elif name == "Julich-Brain":
                img, lut = labels.load_julich_mpm(a["julich_brain"])
            elif name == "AAL3":
                img, lut = labels.load_aal3(a["aal3"])
            elif name == "HCP-MMP1":
                img, lut = labels.load_hcp_mmp1_volume(a["hcp_mmp1_volume"])
            else:
                key = {"Harvard-Oxford cortical": "_HO-cort", "Harvard-Oxford subcortical": "_HO-sub",
                       "Brodmann (Talairach)": "MNI-Brodmann"}[name]
                img, lut = labels.load_nilearn_atlases(a["nilearn_data"])[key]
            data = np.asanyarray(img.dataobj)
            data = np.rint(data.reshape(data.shape[:3])).astype(np.int32)
            return nifti_bytes(data, img.affine, labels=True), self.lut_json(data, lut)
        return self.kept(("mni_atlas", name), make)

    # ------------------------------------------------------------------ meshes
    def surface(self, name):
        """A FreeSurfer surface moved from its own frame (tkr) to scanner mm, the frame of the contacts."""
        def make():
            import nibabel.freesurfer as nfs
            coords, faces = nfs.read_geometry(os.path.realpath(self.fs("surf", name)))
            h = nib.load(self.fs("mri", "orig.mgz")).header
            to_scanner = h.get_vox2ras() @ np.linalg.inv(h.get_vox2ras_tkr())
            return mz3_bytes(nib.affines.apply_affine(to_scanner, coords), faces)
        return self.kept(("surf", name), make)

    def mni_points(self):
        """{subject: the MNI mm of its contacts that have one}."""
        pts = [p for p in self.contacts["mni"] if p is not None and np.all(np.isfinite(p))]
        return {self.id: np.array(pts, float).reshape(-1, 3)}

    def mni_density(self, measure="subjects", radius_mm=5.0):
        """`density_volume` of the contacts on the template's grid, inside the template's brain mask."""
        def make():
            t1 = nib.load(self.mni_path(MNI_T1))
            vol = density_volume(self.mni_points(), t1.affine, t1.shape[:3], radius_mm, measure)
            mask = self.mni_path(MNI_T1.replace("_masked", "_mask"))
            if os.path.exists(mask):
                vol[np.asanyarray(nib.load(mask).dataobj).reshape(vol.shape) == 0] = 0
            return nifti_bytes(vol, t1.affine)
        return self.kept(("density", measure, round(float(radius_mm), 1)), make)

    def contact_mesh(self, by="lead", radius=CONTACT_RADIUS_MM, space="native"):
        """The contacts as spheres, at their T1 scanner mm or at their MNI mm (those that have one)."""
        colours, _ = self.colours(by)
        if space == "mni" or not self.native:
            has = self.contacts["mni"].notna().to_numpy()
            xyz = np.array([p for p in self.contacts["mni"][has]], float).reshape(-1, 3)
            ok = np.all(np.isfinite(xyz), axis=1)
            xyz, colours = xyz[ok], [c for c, k in zip(np.array(colours)[has], ok) if k]
        else:
            xyz = self.contacts[["x", "y", "z"]].to_numpy()
        v, f, rgba = spheres(xyz, colours, radius)
        return mz3_bytes(v, f, rgba)


class Cohort(Viewer):
    """Several subjects together, in MNI: their contacts that have MNI coordinates, the template, the MNI
    atlases of the first configuration naming each, the density maps. No image of a patient, no naming."""

    native = False

    def __init__(self, viewers):
        self.viewers = list(viewers)
        first = self.viewers[0]
        self.id = f"{len(self.viewers)} subjects"
        self.dir = self.fs_dir = ""
        self.fs_home = next((v.fs_home for v in self.viewers if v.fs_home), "")
        self.extra_mni = first.extra_mni
        self.cfg = dict(first.cfg, atlases={k: next((v.cfg["atlases"][k] for v in self.viewers if v.cfg["atlases"][k]), "")
                                            for k in first.cfg["atlases"]})
        self._cache, self._lock = {}, threading.Lock()
        frames, self.label_columns, self.without_mni = [], [], []
        for v in self.viewers:
            c = v.contacts[v.contacts["mni"].notna()].copy() if len(v.contacts) else v.contacts.copy()
            if not len(c):
                self.without_mni.append(v.id)
                continue
            c.insert(0, "subject", v.id)
            c["lead"] = v.id + " " + c["lead"].astype(str)          # a lead is one subject's
            c["name"] = v.id + " " + c["name"].astype(str)
            frames.append(c)
            self.label_columns += [col for col in v.label_columns if col not in self.label_columns]
        self.contacts = pd.concat(frames, ignore_index=True) if frames else first.contacts.iloc[:0].assign(subject="")
        for col in self.label_columns:
            self.contacts[col] = self.contacts[col].fillna("N/A") if col in self.contacts else "N/A"

    def mni_points(self):
        return {k: np.array(list(g["mni"]), float).reshape(-1, 3) for k, g in self.contacts.groupby("subject", sort=False)}

    def describe(self):
        d = Viewer.describe(self)
        colours, _ = self.colours("subject")
        first = self.contacts.groupby("subject", sort=False).head(1)
        d["groups"] = [dict(name=s, n=int((self.contacts["subject"] == s).sum()), colour=colours[i], model="")
                       for i, s in zip(first.index, first["subject"])]
        for r, s in zip(d["contacts"], self.contacts["subject"]):
            r["group"] = r["subject"] = s
        d.update(colour_by=["subject", "lead", "kind"] + self.label_columns, cohort=True,
                 subjects=[v.id for v in self.viewers], without_mni=self.without_mni)
        return d


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------

# NiiVue, the one file the page needs besides this module: `dist/index.js` of the npm package @niivue/niivue at
# this version, a self-contained JavaScript module (BSD-2-Clause). 3.1 MB, so it is not in the repository: it is
# fetched once per user, like the weights of AiED and into the same folder.
NIIVUE_VERSION = "0.69.0"
NIIVUE_URL = f"https://unpkg.com/@niivue/niivue@{NIIVUE_VERSION}/dist/index.js"
NIIVUE_SHA256 = "d6c2be4feb1ad53b2ac76b4196da8d8fd2263b662b511c55ca0fd127eb6a6532"


def _niivue_folders():
    """Where a copy put by hand is looked for: next to this module, then seegma/_assets."""
    import seegma._assets as assets
    return [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(assets.__file__))]


def _cache_folder():
    # the folder of seegma.preprocess.ied_aied (not imported here: the localisation does not need mne)
    return (os.environ.get("SEEGMA_CACHE") or os.environ.get("SEEG_TOOLS_CACHE")
            or os.path.join(os.path.expanduser("~"), ".cache", "seegma"))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def niivue_path():
    """The path of `niivue-<NIIVUE_VERSION>.js`, fetched on first use.

    A copy put by hand next to this module or in seegma/_assets is used (a machine without Internet); else
    the copy of ``$SEEGMA_CACHE`` (default ``~/.cache/seegma``), downloaded from `NIIVUE_URL` when it is not
    there or is damaged. Whatever its origin, the file must have the SHA-256 of the pinned version: the page
    runs it in the browser beside patient images, so another file is refused, not served."""
    name = f"niivue-{NIIVUE_VERSION}.js"
    for folder in _niivue_folders():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            if _sha256(path) != NIIVUE_SHA256:
                raise ValueError(f"{path} is not NiiVue {NIIVUE_VERSION} as published ({NIIVUE_URL}): remove it, "
                                 f"and it will be fetched again")
            return path
    cache = _cache_folder()
    path = os.path.join(cache, name)
    if os.path.exists(path) and _sha256(path) == NIIVUE_SHA256:
        return path
    import tempfile
    import urllib.request
    os.makedirs(cache, exist_ok=True)
    print(f"fetching NiiVue {NIIVUE_VERSION} (3 MB, once) into {cache}", flush=True)
    fd, tmp = tempfile.mkstemp(dir=cache, prefix=name + ".", suffix=".part")       # a file of its own: two viewers
    os.close(fd)                                                                    # may start on an empty cache
    try:
        try:
            urllib.request.urlretrieve(NIIVUE_URL, tmp)
        except OSError as error:
            raise RuntimeError(f"NiiVue could not be fetched from {NIIVUE_URL} ({error}). On a machine without "
                               f"Internet, bring the file from another one and save it as {path}") from error
        digest = _sha256(tmp)
        if digest != NIIVUE_SHA256:
            raise ValueError(f"{NIIVUE_URL}: SHA-256 {digest} is not that of NiiVue {NIIVUE_VERSION} ({NIIVUE_SHA256})")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)                                               # mkstemp's 0600 would hide a shared cache
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


VIEW_CSS = """
 html, body { height: 100%; } body { display: flex; flex-direction: column; overflow: hidden; }
 header.top { flex: none; padding: .55em 1.2em; }
 #app { flex: 1; display: grid; grid-template-columns: 250px 1fr 310px; min-height: 0; }
 aside { background: var(--card); overflow-y: auto; padding: .7em .8em 2em; font-size: .88em; }
 aside#left { border-right: 1px solid var(--line); } aside#right { border-left: 1px solid var(--line); }
 #stage { position: relative; background: #101418; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
 #glbox { flex: 1; min-height: 0; position: relative; } #gl { width: 100%; height: 100%; display: block; outline: none; }
 #shaft { flex: none; display: none; background: #fff; border-top: 1px solid var(--line); text-align: center; }
 #shaft img { max-width: 100%; max-height: 190px; display: block; margin: 0 auto; }
 #status { flex: none; padding: .25em .8em; font: 12px/1.5 ui-monospace, Menlo, monospace;
           color: #cfd6dd; background: #101418; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
 #tabs { margin-bottom: .7em; } p.hint { color: var(--grey); margin: .2em 0 .7em; }
 .elec { border: 1px solid var(--line); border-radius: 7px; padding: .35em .5em; margin: 0 0 .5em; cursor: pointer; }
 .elec.on { border-color: var(--blue); box-shadow: 0 0 0 1px var(--blue); }
 .elec .row { margin: .2em 0; } .elec input.e_name { flex: 1; min-width: 0; padding: .15em .35em; }
 .elec input.e_n { width: 3.6em; padding: .15em .3em; font: inherit; border: 1px solid #c3cad2; border-radius: 6px; }
 .elec button { padding: .12em .55em; font-size: .95em; } .elec button.e_set { flex: 1; }
 .elec button.e_set.set { background: #e4eef7; border-color: var(--blue); } .elec button.e_go { flex: none; }
 .elec .e_read { color: var(--grey); font-size: .93em; } b.warn, p.bad { color: var(--accent); }
 #e_msg { margin: .5em 0; font-size: .93em; word-break: break-word; } #e_saved { color: var(--grey); }
 #e_then pre { white-space: pre-wrap; word-break: break-all; font-size: .85em; background: var(--bg); padding: .5em; border-radius: 6px; }
 #busy { position: absolute; top: .7em; left: 50%; transform: translateX(-50%); padding: .2em .9em; border-radius: 99px;
         background: rgba(48, 105, 152, .92); color: #fff; font-size: .85em; display: none; }
 h4 { margin: 1.1em 0 .4em; font-size: .78em; letter-spacing: .06em; text-transform: uppercase; color: var(--grey); font-weight: 600; }
 h4:first-child { margin-top: .2em; }
 #search { width: 100%; margin-bottom: .5em; }
 details.lead > summary { cursor: pointer; padding: .22em .2em; border-radius: 5px; list-style: none; display: flex; align-items: center; gap: .5em; }
 details.lead > summary::-webkit-details-marker { display: none; }
 details.lead > summary:hover { background: var(--bg); } details.lead > summary b { font-weight: 600; }
 details.lead > summary .n { color: var(--grey); margin-left: auto; font-size: .9em; }
 .chip { width: .75em; height: .75em; border-radius: 50%; flex: none; display: inline-block; }
 .contact { display: flex; align-items: center; gap: .5em; padding: .12em .2em .12em 1.3em; border-radius: 5px; cursor: pointer; }
 .contact:hover { background: var(--bg); } .contact.on { background: #e4eef7; }
 .contact .where { color: var(--grey); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .92em; }
 .contact .nm { font-variant-numeric: tabular-nums; min-width: 3.2em; }
 .row { display: flex; align-items: center; gap: .5em; margin: .3em 0; } .row label { flex: none; min-width: 5.4em; color: var(--grey); }
 .row input[type=range] { flex: 1; min-width: 0; } .row select { flex: 1; min-width: 0; padding: .2em .3em; }
 .seg { display: flex; flex-wrap: wrap; gap: .3em; } .seg button { padding: .2em .65em; font-size: .95em; }
 .seg button.on { background: var(--blue); color: #fff; border-color: var(--blue); }
 table.kv { border-collapse: collapse; width: 100%; } table.kv td { padding: .14em 0; vertical-align: top; }
 table.kv td:first-child { color: var(--grey); padding-right: .8em; white-space: nowrap; } table.kv td:last-child { word-break: break-word; }
 #contact h3 { margin: 0 0 .3em; font-size: 1.25em; } #contact .none { color: var(--grey); }
 .legend { display: flex; align-items: center; gap: .45em; padding: .08em 0; } .legend span.t { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
 label.check { display: flex; align-items: center; gap: .4em; margin: .15em 0; }
"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>%(subject)s - sEEGma localisation</title>
<style>%(css)s%(view_css)s</style></head>
<body>
<header class="top">%(wordmark)s<h1>%(subject)s</h1>%(nav)s<span class="meta">localisation viewer (prototype) &middot; %(version)s</span></header>
<div id="app">
 <aside id="left">
  <div class="seg" id="tabs"><button data-t="list" class="on">Contacts</button><button data-t="naming">Name electrodes</button></div>
  <div id="tab_list">
   <input type="text" id="search" placeholder="lead, contact or region">
   <div id="leads"></div>
  </div>
  <div id="tab_naming" style="display:none">
   <p class="hint">For each electrode: put the cursor on its deepest contact in the CT and press <b>deepest</b>, then on its
   outermost contact and press <b>outermost</b>; give its name and the number of that outermost contact. The strip under the
   image then shows the CT along the lead, with the contacts these two clicks imply. For a lead the detection misses or
   gets wrong, tick <b>place by hand</b>: its contacts are then spaced evenly along your clicks, through the <b>+ bend</b>
   points of a lead that curves. A grid or a strip: tick <b>grid or strip</b> as well, give a grid its rows, and number
   each click (<b>+ contact</b>; a grid's corners); the other contacts follow and move onto the metal of the CT.</p>
   <div id="electrodes"></div>
   <div class="row"><button id="e_add" title="Key: n">+ electrode</button>
    <label class="check" title="Move each click onto the metal within 1.5 mm of it"><input type="checkbox" id="snap" checked> snap to the metal</label></div>
   <div class="row"><button class="primary" id="e_save">Save the table</button><span id="e_saved"></span></div>
   <p id="e_msg"></p>
   <details id="e_then"><summary>Once it is saved</summary><pre></pre></details>
  </div>
 </aside>
 <div id="stage"><div id="glbox"><canvas id="gl" tabindex="0"></canvas><div id="busy"></div></div>
  <div id="shaft"><img id="shaft_img" alt="the CT along the lead"></div><div id="status">loading</div></div>
 <aside id="right">
  <div id="contact"><h4>Contact</h4><p class="none">Click a contact in the image or in the list.</p></div>
  <h4>View</h4>
  <div class="seg" id="spaces" style="margin-bottom:.4em"><button data-s="native" class="on" title="The patient's T1, contacts in T1 scanner mm">patient</button><button data-s="mni" title="MNI152NLin2009cAsym (the brain alone), contacts at the MNI coordinates of the anatomy file">MNI</button></div>
  <div class="seg" id="views">
   <button data-v="3" class="on" title="The three planes and the 3D view">all</button><button data-v="p3" title="The three planes, without the 3D view">3 planes</button>
   <button data-v="0">axial</button><button data-v="1">coronal</button><button data-v="2">sagittal</button><button data-v="4">3D</button>
  </div>
  <div class="row" style="margin-top:.5em"><button id="reset" title="Back to the starting view: every panel, no zoom, the cursor on the contact at the centre of the implantation, the 3D view turned to the implanted side">Reset view</button>
   <button id="export" title="Save what the image shows as a PNG, at twice the resolution of the screen, without the cursor">Export PNG</button></div>
  <label class="check" title="Outside the head, and outside the images, the PNG is transparent: it sits on a slide or a figure of any colour. Unticked: the dark background of the page"><input type="checkbox" id="transparent" checked> transparent background in the export</label>
  <label class="check" title="Unticked, the 3D view shows the pial surfaces as glass with the contacts inside"><input type="checkbox" id="head3d"> head from the T1 in the 3D view</label>
  <label class="check" title="Left of the image is the patient's right, as on a radiology console"><input type="checkbox" id="radio"> radiological (left of image = patient's right)</label>
  <h4>Contacts</h4>
  <div class="row"><label>colour by</label><select id="by"></select></div>
  <div class="row"><label>radius</label><input type="range" id="radius" min="0.4" max="2.5" step="0.1" value="1"><span id="radius_v">1.0 mm</span></div>
  <div class="row" title="A contact shows on a slice when it lies within this distance of it"><label>slab</label><input type="range" id="slab" min="0.5" max="6" step="0.5" value="1.5"><span id="slab_v">1.5 mm</span></div>
  <div id="legend"></div>
  <h4>CT</h4>
  <label class="check"><input type="checkbox" id="ct_on"> CT over the T1 (through ct_vox_to_t1.txt)</label>
  <div class="row"><label>above</label><input type="range" id="ct_min" min="0" max="4000" step="10" value="1500"><span id="ct_min_v"></span></div>
  <div class="row"><label>opacity</label><input type="range" id="ct_op" min="0" max="1" step="0.05" value="0.8"></div>
  <h4>Parcellation</h4>
  <div class="row"><label>atlas</label><select id="atlas"><option value="">none</option></select></div>
  <div class="row"><label>opacity</label><input type="range" id="atlas_op" min="0" max="1" step="0.05" value="0.35"></div>
  <label class="check"><input type="checkbox" id="outline"> outlines only</label>
  <h4>Density</h4>
  <div class="row" title="In MNI. Subjects: at each point, how many subjects have a contact within the radius. Contacts: how many contacts lie within it."><label>map of</label><select id="dens"><option value="">none</option><option value="subjects">subjects with a contact nearby</option><option value="contacts">contacts nearby</option></select></div>
  <div class="row"><label>within</label><input type="range" id="dens_r" min="2" max="15" step="1" value="5"><span id="dens_r_v">5 mm</span></div>
  <div class="row"><label>opacity</label><input type="range" id="dens_op" min="0" max="1" step="0.05" value="0.7"></div>
  <div class="row"><span id="dens_max" style="color:var(--grey)"></span><a id="dens_save" style="display:none;margin-left:auto" download="density.nii.gz">save as NIfTI</a></div>
  <h4>Surfaces</h4>
  <div id="surfaces"></div>
  <div class="row"><label>opacity</label><input type="range" id="surf_op" min="0.05" max="1" step="0.05" value="0.35"></div>
  <div class="row" title="How much of a surface or contact hidden behind the volume still shows in 3D"><label>see-through</label><input type="range" id="xray" min="0" max="1" step="0.05" value="0.3"></div>
  <h4>Help</h4>
  <p style="color:var(--grey);margin:.2em 0">Click: move the cursor. Wheel: next slice. With Shift held: the wheel zooms and a right-drag pans.
  Arrow up/down in the list: previous/next contact. In 3D, drag turns the head. Reset view undoes zoom, pan and rotation. Naming: d = deepest and o = outermost of the
  selected electrode at the cursor, n = new electrode.</p>
 </aside>
</div>
<script type="module">
import { Niivue, SLICE_TYPE, SHOW_RENDER, MULTIPLANAR_TYPE, DRAG_MODE } from './niivue.js';
const $ = id => document.getElementById(id);
const S = await (await fetch('api/subject')).json();
const busy = async (text, work) => { $('busy').textContent = text; $('busy').style.display = 'block';
  try { return await work(); } catch (e) { $('status').textContent = text + ': ' + e; console.error(e); } finally { $('busy').style.display = 'none'; } };

const nv = new Niivue({ backColor: [0.063, 0.078, 0.094, 1], show3Dcrosshair: true, crosshairWidth: 0.6, crosshairGap: 4,
  crosshairColor: [1, 1, 1, 0.7], isColorbar: false, dragAndDropEnabled: false, isOrientCube: true,
  multiplanarShowRender: SHOW_RENDER.ALWAYS, multiplanarLayout: MULTIPLANAR_TYPE.GRID, multiplanarEqualSize: true,
  meshThicknessOn2D: 1.5, meshXRay: 0.3, dragMode: DRAG_MODE.none, isSliceMM: true, loadingText: '', logLevel: 'warn' });
window.nv = nv; window.S = S;
await nv.attachToCanvas($('gl'));
let space = S.native ? 'native' : 'mni';
const background = () => space === 'mni' ? { url: 'vol/mni/t1.nii.gz', name: 'mni.nii.gz' } : { url: 'vol/t1.nii.gz', name: 't1.nii.gz' };
await busy(S.native ? 'loading the T1' : 'loading the MNI template', () => nv.loadVolumes([background()]));
if ($('who')) $('who').addEventListener('change', () => { location.href = $('who').value; });
const at = c => space === 'mni' ? c.mni : c.xyz;        // where a contact is in the space shown (null: nowhere)

// ---- contacts -------------------------------------------------------------------------------
let contactMesh = null, colours = [], selected = -1, atlas = null, atlasNames = {};
async function drawContacts() {
  if (!S.contacts.length) return;
  const by = $('by').value, r = $('radius').value;
  const c = await (await fetch('api/colours?by=' + encodeURIComponent(by))).json();
  colours = c.colours;
  const mesh = await nv.addMeshFromUrl({ url: `mesh/contacts.mz3?by=${encodeURIComponent(by)}&radius=${r}&space=${space}`, name: 'contacts.mz3' });
  if (contactMesh) nv.removeMesh(contactMesh);
  contactMesh = mesh;
  $('legend').innerHTML = by === 'lead' ? '' : c.legend.slice(0, 40).map(([v, col]) =>
    `<div class="legend"><span class="chip" style="background:${col}"></span><span class="t" title="${esc(v)}">${esc(v)}</span></div>`).join('')
    + (c.legend.length > 40 ? `<div class="legend">and ${c.legend.length - 40} more</div>` : '');
  document.querySelectorAll('.contact').forEach(el => { el.querySelector('.chip').style.background = colours[+el.dataset.i]; });
  nv.drawScene();
}
const esc = s => String(s).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
const short = s => String(s).replace(/^ctx[-_](lh|rh)[-_]/, '').replace(/^(Left|Right)-/, '');
const mainLabel = S.label_columns.includes('DKT') ? 'DKT' : S.label_columns[0];

function buildList() {
  const byLead = {};
  S.contacts.forEach((c, i) => (byLead[c.group] = byLead[c.group] || []).push(i));
  $('leads').innerHTML = S.groups.map(l => `<details class="lead" data-lead="${esc(l.name)}"><summary><span class="chip" style="background:${l.colour}"></span>
    <b>${esc(l.name)}</b><span class="n" title="${esc(l.model || '')}">${l.n}</span></summary>` + byLead[l.name].map(i => {
      const c = S.contacts[i], where = mainLabel ? short(c.labels[mainLabel]) : '';
      return `<div class="contact" data-i="${i}" title="${esc(where)}"><span class="chip"></span><span class="nm">${esc(c.name)}</span><span class="where">${esc(where)}</span></div>`;
    }).join('') + '</details>').join('');
  $('leads').addEventListener('click', e => { const el = e.target.closest('.contact'); if (el) select(+el.dataset.i, true); });
}
function select(i, jump) {
  selected = i;
  document.querySelectorAll('.contact.on').forEach(el => el.classList.remove('on'));
  const c = S.contacts[i], el = document.querySelector(`.contact[data-i="${i}"]`);
  if (el) { el.classList.add('on'); el.parentElement.open = true; el.scrollIntoView({ block: 'nearest' }); }
  const f = v => v.map(x => x.toFixed(1)).join(', ');
  $('contact').innerHTML = `<h4>Contact</h4><h3><span class="chip" style="background:${colours[i]}"></span> ${esc(c.name)}</h3><table class="kv">
    <tr><td>T1 scanner mm</td><td>${f(c.xyz)}</td></tr>` + (c.mni ? `<tr><td>MNI mm</td><td>${f(c.mni)}</td></tr>` : '')
    + `<tr><td>obtained</td><td>${esc(c.kind)}</td></tr><tr><td>lead model</td><td>${esc(c.model)}</td></tr>`
    + S.label_columns.map(k => `<tr><td>${esc(k)}</td><td>${esc(c.labels[k])}</td></tr>`).join('') + '</table>';
  if (jump && at(c)) { nv.scene.crosshairPos = nv.mm2frac(at(c)); nv.drawScene(); nv.createOnLocationChange(); }
}
function nearest(mm, within) {
  let best = -1, d2 = within * within;
  S.contacts.forEach((c, i) => { const p = at(c); if (!p) return; const d = (p[0] - mm[0]) ** 2 + (p[1] - mm[1]) ** 2 + (p[2] - mm[2]) ** 2; if (d < d2) { d2 = d; best = i; } });
  return best;
}
nv.onLocationChange = loc => {
  const mm = loc.mm, i = nearest(mm, Math.max(2, +$('radius').value + 1));
  const av = atlas && (loc.values || []).find(v => v.id === atlas.id);
  const parcel = av && atlasNames[Math.round(av.value)] ? `${$('atlas').value}: ${atlasNames[Math.round(av.value)]}` : '';
  $('status').textContent = `${space === 'mni' ? 'MNI ' : ''}${mm[0].toFixed(1)}, ${mm[1].toFixed(1)}, ${mm[2].toFixed(1)} mm` + (parcel ? `   ${parcel}` : '')
    + (i >= 0 ? `   contact ${S.contacts[i].name}` : '') + `   T1 ${loc.values && loc.values[0] ? (+loc.values[0].value).toFixed(0) : ''}`;
  if (i >= 0 && i !== selected) select(i, false);
};
$('search').addEventListener('input', () => {
  const q = $('search').value.trim().toLowerCase();
  document.querySelectorAll('details.lead').forEach(d => {
    let any = false;
    d.querySelectorAll('.contact').forEach(el => { const c = S.contacts[+el.dataset.i];
      const hit = !q || c.name.toLowerCase().includes(q) || c.lead.toLowerCase() === q || c.group.toLowerCase() === q || Object.values(c.labels).some(v => String(v).toLowerCase().includes(q));
      el.style.display = hit ? '' : 'none'; any = any || hit; });
    d.style.display = any ? '' : 'none'; d.open = !!q && any;
  });
});
document.addEventListener('keydown', e => {
  if ((e.key !== 'ArrowDown' && e.key !== 'ArrowUp') || e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.id === 'gl') return;
  const shown = [...document.querySelectorAll('.contact')].filter(el => el.style.display !== 'none' && el.parentElement.style.display !== 'none').map(el => +el.dataset.i);
  const k = shown.indexOf(selected) + (e.key === 'ArrowDown' ? 1 : -1);
  if (shown.length) { select(shown[Math.max(0, Math.min(shown.length - 1, k))], true); e.preventDefault(); }
});
$('by').innerHTML = S.colour_by.map(k => `<option>${esc(k)}</option>`).join('');
$('by').addEventListener('change', () => busy('colouring', drawContacts));
$('radius').addEventListener('change', () => { $('radius_v').textContent = (+$('radius').value).toFixed(1) + ' mm'; busy('drawing', drawContacts); });
$('slab').addEventListener('input', () => { $('slab_v').textContent = (+$('slab').value).toFixed(1) + ' mm'; nv.setMeshThicknessOn2D(+$('slab').value); });

// ---- view -----------------------------------------------------------------------------------
// the 3D view alone shows the brain as glass (the pial surfaces, the contacts inside) unless the head is asked
// for: a head rendered from the T1 hides the contacts, and shows a face
let view = '3';                                  // '3' all, 'p3' the three planes alone, '0' '1' '2' one plane, '4' 3D
function applyView() {
  const glass = view === '4' && !$('head3d').checked && space === 'native';
  if (glass) document.querySelectorAll('#surfaces input').forEach(x => { if (x.dataset.s.endsWith('pial') && !x.checked) x.click(); });
  nv.opts.multiplanarShowRender = view === 'p3' ? SHOW_RENDER.NEVER : SHOW_RENDER.ALWAYS;
  nv.opts.multiplanarLayout = view === 'p3' ? MULTIPLANAR_TYPE.AUTO : MULTIPLANAR_TYPE.GRID;
  nv.setSliceType(view === 'p3' ? 3 : +view); nv.setOpacity(0, glass ? 0 : 1);
}
function setView(v) { view = v; document.querySelectorAll('#views button').forEach(x => x.classList.toggle('on', x.dataset.v === v)); applyView(); }
$('views').addEventListener('click', e => { const b = e.target.closest('button'); if (b) setView(b.dataset.v); });

// Reset: every panel, no zoom nor pan, the cursor on the contact nearest the middle of the contacts (so that the
// three planes cut through the implantation), the 3D view turned to the side that holds most contacts
function resetView() {
  const pts = S.contacts.map(at).filter(Boolean);
  nv.setPan2Dxyzmm([0, 0, 0, 1]); nv.setScale(1); nv.setClipPlane([2, 0, 0]);
  let left = true;
  if (pts.length) {
    const mid = [0, 1, 2].map(k => pts.reduce((a, p) => a + p[k], 0) / pts.length);
    left = mid[0] <= 0;
    const i = nearest(mid, 1e6);
    if (i >= 0) select(i, true);
  } else { nv.scene.crosshairPos = [0.5, 0.5, 0.5]; }
  nv.setRenderAzimuthElevation(left ? 110 : 250, 15);
  setView('3'); nv.drawScene();
}
$('reset').addEventListener('click', resetView);

// Export: the image as it stands, without the cursor, at twice the screen's resolution. Transparent: the page's
// background is not drawn, nor the voxels of the background image below its dark limit (the air around the head)
async function exportPNG() {
  const o = nv.opts, keep = { backColor: o.backColor, crosshairWidth: o.crosshairWidth, show3Dcrosshair: o.show3Dcrosshair,
    isOrientCube: o.isOrientCube, fontColor: o.fontColor, ratio: o.forceDevicePixelRatio, clip: nv.isAlphaClipDark };
  const clear = $('transparent').checked;
  try {
    Object.assign(o, { crosshairWidth: 0, show3Dcrosshair: false, isOrientCube: false, forceDevicePixelRatio: Math.max(2, window.devicePixelRatio || 1) });
    if (clear) { o.backColor = [0, 0, 0, 0]; o.fontColor = [0.5, 0.5, 0.5, 1]; nv.isAlphaClipDark = true; }
    nv.resizeListener(); nv.updateGLVolume(); nv.drawScene();
    const blob = await new Promise(done => nv.canvas.toBlob(done, 'image/png'));
    const names = { 3: 'all', p3: 'planes', 0: 'axial', 1: 'coronal', 2: 'sagittal', 4: '3d' };
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${S.subject}_${space === 'mni' ? 'mni' : 'patient'}_${names[view]}.png`.replace(/ +/g, '_');
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    window.lastExport = { name: a.download, bytes: blob.size, width: nv.canvas.width, height: nv.canvas.height, blob };
  } finally {
    Object.assign(o, { backColor: keep.backColor, crosshairWidth: keep.crosshairWidth, show3Dcrosshair: keep.show3Dcrosshair,
      isOrientCube: keep.isOrientCube, fontColor: keep.fontColor, forceDevicePixelRatio: keep.ratio });
    nv.isAlphaClipDark = keep.clip; nv.resizeListener(); nv.updateGLVolume(); nv.drawScene();
  }
}
$('export').addEventListener('click', () => busy('exporting', exportPNG));
$('head3d').addEventListener('change', applyView);
// the wheel goes from slice to slice; while Shift is held it zooms (the cursor staying in place) and a right-drag
// pans: NiiVue gives the wheel one job per drag mode, so Shift switches the mode
const shiftMode = on => { nv.opts.dragMode = on ? DRAG_MODE.pan : DRAG_MODE.none; };
document.addEventListener('keydown', e => { if (e.key === 'Shift') shiftMode(true); });
document.addEventListener('keyup', e => { if (e.key === 'Shift') shiftMode(false); });
window.addEventListener('blur', () => shiftMode(false));
$('radio').addEventListener('change', () => nv.setRadiologicalConvention($('radio').checked));

// ---- CT -------------------------------------------------------------------------------------
let ct = null;
const thr = S.ct_threshold || 1500;
$('ct_min').max = Math.round(thr * 2.5); $('ct_min').value = Math.round(thr);
const ctLabel = () => { $('ct_min_v').textContent = $('ct_min').value; };
ctLabel();
if (!S.ct) { $('ct_on').disabled = true; }
$('ct_on').addEventListener('change', () => busy('loading the CT', async () => {
  if (!ct) { ct = await nv.addVolumeFromUrl({ url: 'vol/ct.nii.gz', name: 'ct.nii.gz', colormap: 'hot', opacity: +$('ct_op').value,
    cal_min: +$('ct_min').value, cal_max: thr * 1.6 }); }
  nv.setOpacity(nv.volumes.indexOf(ct), $('ct_on').checked ? +$('ct_op').value : 0);
}));
$('ct_min').addEventListener('input', () => { ctLabel(); if (ct) { ct.cal_min = +$('ct_min').value; ct.cal_max = Math.max(thr * 1.6, ct.cal_min * 1.3); nv.updateGLVolume(); } });
$('ct_op').addEventListener('input', () => { if (ct && $('ct_on').checked) nv.setOpacity(nv.volumes.indexOf(ct), +$('ct_op').value); });

// ---- parcellation ---------------------------------------------------------------------------
const atlasOptions = () => { $('atlas').innerHTML = '<option value="">none</option>' + (space === 'mni' ? S.mni.atlases : S.atlases).map(a => `<option>${esc(a)}</option>`).join(''); };
atlasOptions();
$('atlas').addEventListener('change', () => busy('loading the parcellation', async () => {
  if (atlas) { nv.removeVolume(atlas); atlas = null; }
  const name = $('atlas').value;
  if (!name) { nv.updateGLVolume(); return; }
  const where = space === 'mni' ? 'mni/' : '';
  const lut = await (await fetch(`lut/${where}${encodeURIComponent(name)}.json`)).json();
  atlas = await nv.addVolumeFromUrl({ url: `vol/${where}atlas/${encodeURIComponent(name)}.nii.gz`, name: name + '.nii.gz', opacity: +$('atlas_op').value });
  atlas.setColormapLabel(lut); atlas.colorbarVisible = false;
  atlasNames = {}; lut.I.forEach((v, k) => { atlasNames[v] = lut.labels[k]; });
  if (ct) { const i = nv.volumes.indexOf(ct); if (i >= 0 && i < nv.volumes.length - 1) nv.setVolume(ct, nv.volumes.length - 1); }
  nv.updateGLVolume();
}));
$('atlas_op').addEventListener('input', () => { if (atlas) nv.setOpacity(nv.volumes.indexOf(atlas), +$('atlas_op').value); });
$('outline').addEventListener('change', () => nv.setAtlasOutline($('outline').checked ? 1 : 0));

// ---- surfaces -------------------------------------------------------------------------------
const surfaces = {};
$('surfaces').innerHTML = S.surfaces.length ? S.surfaces.map(s => `<label class="check"><input type="checkbox" data-s="${s.id}"> ${esc(s.title)}</label>`).join('')
  : '<p style="color:var(--grey)">no FreeSurfer surfaces for this subject</p>';
$('surfaces').addEventListener('change', e => busy('loading the surface', async () => {
  const id = e.target.dataset.s;
  if (!surfaces[id]) surfaces[id] = await nv.addMeshFromUrl({ url: `mesh/surf/${id}.mz3`, name: id + '.mz3',
    rgba255: id.endsWith('white') ? [235, 235, 225, 255] : [205, 170, 150, 255], opacity: +$('surf_op').value });
  surfaces[id].visible = e.target.checked; nv.updateGLVolume();
}));
$('surf_op').addEventListener('input', () => { Object.values(surfaces).forEach(m => { m.opacity = +$('surf_op').value; }); nv.drawScene(); });
$('xray').addEventListener('input', () => { nv.opts.meshXRay = +$('xray').value; nv.drawScene(); });

buildList();
await busy('drawing the contacts', drawContacts);
if (S.contacts.length) select(0, true);
$('status').textContent = !S.contacts.length ? 'no contacts yet for this subject' : `${S.contacts.length} contacts on ${S.leads.length} leads`
  + (S.cohort ? ` in ${S.groups.length} subjects` + (S.without_mni.length ? `; without MNI coordinates: ${S.without_mni.join(', ')}` : '') : '');

// ---- naming: two clicks per electrode, written as <subject>_leads.csv -----------------------
let E = [], active = -1, dirty = false, markerMesh = null, markerSeq = 0, namingOn = false;
const cursorMM = () => Array.from(nv.frac2mm(nv.scene.crosshairPos)).slice(0, 3);
const eColour = k => S.palette[k %% S.palette.length];
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const jump = p => { nv.scene.crosshairPos = nv.mm2frac(p); nv.drawScene(); nv.createOnLocationChange(); };
const msg = (text, bad) => { $('e_msg').textContent = text || ''; $('e_msg').className = bad ? 'bad' : ''; };
const pathOf = e => [e.deep, ...(e.manual ? alongE(e) : []), e.outer];
function alongE(e) {          // the bend points in order from the deepest click to the outermost (as the server writes them)
  const a = e.deep, b = e.outer, d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  return (e.bends || []).slice().sort((p, q) => ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2])
    - ((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1] + (q[2] - a[2]) * d[2]));
}
function readout(e) {
  if (e.manual && e.surface && e.deep && e.outer) return `${e.n || '?'} contacts` + ((e.rows || 1) > 1 ? ` in ${e.rows} rows, numbered row after row` : ' in a row')
    + ': number every click' + ((e.rows || 1) > 1 ? ', a third corner at least' : '');
  if (!e.deep || !e.outer) return e.deep ? 'outermost contact to place' : (e.outer ? 'deepest contact to place' : 'cursor on the deepest contact, then press deepest');
  const P = pathOf(e), L = P.slice(1).reduce((s, q, i) => s + dist(P[i], q), 0);
  if (!(e.n >= 2)) return `${L.toFixed(1)} mm between the clicks; number of the outermost contact?`;
  const pitch = L / (e.n - 1), odd = pitch < S.pitch_range[0] || pitch > S.pitch_range[1];
  return `${L.toFixed(1)} mm, ${pitch.toFixed(2)} mm from one contact to the next` + (odd ? ` <b class="warn">(outside ${S.pitch_range[0]}-${S.pitch_range[1]} mm: count or clicks to check)</b>` : '');
}
function renderE() {
  $('electrodes').innerHTML = E.map((e, k) => `<div class="elec${k === active ? ' on' : ''}" data-k="${k}">
    <div class="row"><span class="chip" style="background:${eColour(k)}"></span>
     <input type="text" class="e_name" value="${esc(e.name || '')}" placeholder="name" title="The electrode's name as the recording spells it (A, B', LTP); it cannot end with a digit">
     <input type="number" class="e_n" min="2" max="${e.manual && e.surface ? 256 : 64}" value="${e.n || ''}" placeholder="n" title="The number of the outermost contact: how many contacts the electrode has">
     <button class="e_del" title="Remove this electrode from the table">&times;</button></div>
    <div class="row"><button class="e_set${e.deep ? ' set' : ''}" data-w="deep" title="Contact 1 is where the cursor is (key: d)">deepest</button>
     ${e.deep ? '<button class="e_go" data-w="deep" title="Show it">&#8599;</button>' : ''}
     <button class="e_set${e.outer ? ' set' : ''}" data-w="outer" title="The last contact, number n, is where the cursor is (key: o)">outermost</button>
     ${e.outer ? '<button class="e_go" data-w="outer" title="Show it">&#8599;</button>' : ''}</div>
    <div class="row"><label class="check" title="For a lead the CT detection misses or gets wrong: its contacts are placed from these clicks, evenly spaced from the deepest to the outermost, through the bend points if any, whatever the detection made of it ([naming] manual)"><input type="checkbox" class="e_manual"${e.manual ? ' checked' : ''}> place by hand</label>
     ${e.manual ? `<label class="check" title="A grid or a strip: its numbered clicks pin their contacts, the others follow (the reference's layout of the electrode, or its rows) and move onto the metal of the CT"><input type="checkbox" class="e_surface"${e.surface ? ' checked' : ''}> grid or strip</label>`
       + (e.surface ? ` <input type="number" class="e_rows" min="1" max="16" value="${e.rows || 1}" title="Rows of the grid, numbered row after row (1: a strip)" style="width:3.2em"> rows` : '') : ''}
     ${e.manual ? `<button class="e_bend" title="${e.surface ? 'A contact under the cursor, whose number you give below: a corner of a grid, a contact of a strip (key: b)' : 'The lead passes through the cursor: a point where it bends, best put on a contact (key: b)'}">${e.surface ? '+ contact' : '+ bend'}</button>`
       + ((e.bends || []).length ? `<button class="e_unbend" title="Remove the bend points">&times;</button>` : '') : ''}</div>
    ${e.manual && (e.bends || []).length ? `<div class="row">${e.bends.map((b, j) => `<input type="number" class="e_bnum" data-j="${j}" min="2" max="${(e.n || 64) - 1}" value="${b.length > 3 ? b[3] : ''}" placeholder="#" title="Bend point ${j + 1} from the deepest click: the number of the contact it sits on, if it sits on one (the contacts between two numbered clicks are spaced evenly; a lead with a gap between two groups of contacts needs the contacts on both sides of the gap numbered)" style="width:3.2em">`).join(' ')}</div>` : ''}
    <div class="e_read">${readout(e)}</div></div>`).join('') || '<p class="hint">No electrode yet.</p>';
}
function setActive(k) {
  active = k;
  document.querySelectorAll('.elec').forEach(el => el.classList.toggle('on', +el.dataset.k === k));
  showShaft();
}
let shaftTimer = null;
function showShaft() {
  const e = E[active], show = namingOn && S.ct && e && e.deep && e.outer && e.n >= 2, was = $('shaft').style.display === 'block';
  if (show) $('shaft_img').src = `api/shaft.png?a=${e.deep.join(',')}&b=${e.outer.join(',')}&n=${e.n}&name=${encodeURIComponent(e.name || '')}`
    + (e.manual && (e.bends || []).length ? '&c=' + alongE(e).map(b => b.join(',')).join(';') : '')
    + (e.manual && e.surface ? `&s=1&rows=${e.rows || 1}` : '');
  $('shaft').style.display = show ? 'block' : 'none';
  if (was !== !!show) setTimeout(() => { nv.resizeListener(); nv.drawScene(); }, 50);
}
$('shaft_img').addEventListener('load', () => { nv.resizeListener(); nv.drawScene(); });
async function drawMarkers() {
  const seq = ++markerSeq, list = E.map((e, k) => [eColour(k), e.deep || null, e.outer || null, e.manual ? (e.bends || []) : []])
    .filter(x => x[1] || x[2]);
  let mesh = null;
  if (list.length) mesh = await nv.addMeshFromUrl({ url: 'mesh/markers.mz3?e=' + encodeURIComponent(JSON.stringify(list)), name: 'markers.mz3' });
  if (seq !== markerSeq) { if (mesh) nv.removeMesh(mesh); return; }
  if (markerMesh) nv.removeMesh(markerMesh);
  markerMesh = mesh; nv.drawScene();
}
async function capture(k, w) {
  let p = cursorMM().map(x => +x.toFixed(3)), note = '';
  if ($('snap').checked && S.ct) {
    const r = await (await fetch('api/snap?p=' + p.join(','))).json();
    if (r.snapped) { p = r.xyz; note = `moved ${r.shift_mm} mm onto the metal (CT ${r.value})`; }
    else note = `no metal within 1.5 mm of the cursor (CT ${r.value}, threshold ${r.threshold}): left where it was clicked`;
  }
  if (w === 'bend') { E[k].bends = (E[k].bends || []).concat([p]); if (E[k].deep && E[k].outer) E[k].bends = alongE(E[k]); } else E[k][w] = p;
  dirty = true; active = k; renderE(); msg(note, note.startsWith('no metal')); jump(p); showShaft(); await drawMarkers();
}
function addElectrode() { E.push({ name: '', n: null, deep: null, outer: null, manual: false, bends: [] }); active = E.length - 1; dirty = true; renderE(); showShaft();
  const el = document.querySelector(`.elec[data-k="${active}"] .e_name`); if (el) el.focus(); }
$('e_add').addEventListener('click', addElectrode);
$('electrodes').addEventListener('click', e => {
  const card = e.target.closest('.elec'); if (!card) return;
  const k = +card.dataset.k, t = e.target;
  if (t.classList.contains('e_set')) return busy('placing', () => capture(k, t.dataset.w));
  if (t.classList.contains('e_bend')) return busy('placing', () => capture(k, 'bend'));
  if (t.classList.contains('e_unbend')) { E[k].bends = []; dirty = true; renderE(); setActive(k); return drawMarkers(); }
  if (t.classList.contains('e_go')) { setActive(k); return jump(E[k][t.dataset.w]); }
  if (t.classList.contains('e_del')) { E.splice(k, 1); active = Math.min(active, E.length - 1); dirty = true; renderE(); showShaft(); return drawMarkers(); }
  setActive(k);
});
$('electrodes').addEventListener('input', e => {
  const card = e.target.closest('.elec'); if (!card) return;
  const k = +card.dataset.k;
  if (e.target.classList.contains('e_manual')) {
    E[k].manual = e.target.checked; if (!E[k].manual) { E[k].bends = []; E[k].surface = false; }
    dirty = true; renderE(); setActive(k); return drawMarkers();
  }
  if (e.target.classList.contains('e_surface')) {
    E[k].surface = e.target.checked; E[k].rows = E[k].rows || 1;
    dirty = true; renderE(); setActive(k); return;
  }
  if (e.target.classList.contains('e_rows')) {
    E[k].rows = Math.max(1, parseInt(e.target.value, 10) || 1);
    dirty = true; card.querySelector('.e_read').innerHTML = readout(E[k]); clearTimeout(shaftTimer); shaftTimer = setTimeout(showShaft, 400); return;
  }
  if (e.target.classList.contains('e_bnum')) {
    const b = E[k].bends[+e.target.dataset.j], v = parseInt(e.target.value, 10);
    b.length = 3; if (v >= 2) b.push(v);
    dirty = true; clearTimeout(shaftTimer); shaftTimer = setTimeout(showShaft, 400); return;
  }
  if (e.target.classList.contains('e_name')) E[k].name = e.target.value;
  if (e.target.classList.contains('e_n')) { E[k].n = parseInt(e.target.value, 10) || null; clearTimeout(shaftTimer); shaftTimer = setTimeout(showShaft, 400); }
  dirty = true; card.querySelector('.e_read').innerHTML = readout(E[k]);
});
$('e_save').addEventListener('click', () => busy('saving', async () => {
  const r = await fetch('api/leads', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ electrodes: E.map(e => ({ name: (e.name || '').trim(), n: e.n || null, deep: e.deep || null, outer: e.outer || null,
      manual: !!e.manual, bends: e.manual ? (e.bends || []) : [], surface: !!(e.manual && e.surface), rows: e.manual && e.surface ? (e.rows || 1) : 1 })) }) });
  const j = await r.json();
  if (j.error) return msg('Not saved. ' + j.error, true);
  dirty = false; $('e_saved').textContent = 'saved ' + j.time;
  msg(`${j.electrodes} electrodes written to ${j.path}` + (j.manual ? `; ${j.manual} placed by hand, in ${j.manual_path}` : '')
    + (j.kept ? `; the table that was there is kept as ${j.kept}` : ''));
  $('e_then').querySelector('pre').textContent = (await (await fetch('api/leads')).json()).then;
}));
document.addEventListener('keydown', e => {
  if (!namingOn || e.metaKey || e.ctrlKey || e.altKey || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (e.key === 'n') { addElectrode(); e.preventDefault(); }
  if ((e.key === 'd' || e.key === 'o') && active >= 0) { busy('placing', () => capture(active, e.key === 'd' ? 'deep' : 'outer')); e.preventDefault(); }
  if (e.key === 'b' && active >= 0 && E[active].manual) { busy('placing', () => capture(active, 'bend')); e.preventDefault(); }
});
window.addEventListener('beforeunload', e => { if (dirty) { e.preventDefault(); e.returnValue = ''; } });
function showTab(t) {
  namingOn = t === 'naming';
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.t === t));
  $('tab_list').style.display = namingOn ? 'none' : ''; $('tab_naming').style.display = namingOn ? '' : 'none';
  if (namingOn && S.ct && !$('ct_on').checked) $('ct_on').click();
  showShaft();
}
$('tabs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) showTab(b.dataset.t); });
const saved = await (await fetch('api/leads')).json();
E = saved.electrodes; active = E.length ? 0 : -1; $('e_then').querySelector('pre').textContent = saved.then;
if (saved.exists) $('e_saved').textContent = 'read from ' + saved.path.split('/').pop();
renderE(); await drawMarkers();
if (!S.contacts.length) showTab('naming');
window.naming = { get E() { return E; }, capture, addElectrode, jump, showTab };

// ---- the patient's space or MNI ---------------------------------------------------------------
// MNI: the template's brain in place of the T1, the contacts at their MNI coordinates, the MNI atlases.
// The CT, the patient's surfaces and the naming belong to the patient's space and are put away.
async function setSpace(sp) {
  if (sp === space || (sp === 'mni' && !S.mni.available)) return;
  space = sp;
  document.querySelectorAll('#spaces button').forEach(b => b.classList.toggle('on', b.dataset.s === sp));
  if (sp === 'mni') showTab('list');
  for (const m of [contactMesh, markerMesh, ...Object.values(surfaces)]) if (m) nv.removeMesh(m);
  contactMesh = markerMesh = null; Object.keys(surfaces).forEach(k => delete surfaces[k]);
  ct = atlas = null; atlasNames = {};
  density = null; $('dens').value = ''; densityOff();
  await nv.loadVolumes([background()]);
  $('ct_on').checked = false; $('ct_on').disabled = sp === 'mni' || !S.ct;
  document.querySelectorAll('#surfaces input').forEach(x => { x.checked = false; x.disabled = sp === 'mni'; });
  document.querySelector('#tabs button[data-t="naming"]').disabled = sp === 'mni';
  atlasOptions(); applyView();
  await drawContacts();
  if (sp === 'native') await drawMarkers();
  if (selected >= 0) select(selected, true);
}
$('spaces').addEventListener('click', e => { const b = e.target.closest('button'); if (b) busy(b.dataset.s === 'mni' ? 'loading the MNI template' : 'loading the T1', () => setSpace(b.dataset.s)); });
if (!S.mni.available) { const b = document.querySelector('#spaces button[data-s="mni"]'); b.disabled = true; b.title = 'No MNI coordinates for this subject yet (the anat step), or no template in FreeSurfer'; }
window.setSpace = setSpace;

// ---- density maps (MNI): where the contacts of the subject, or of the cohort, are --------------------
let density = null;
function densityOff() { nv.opts.isColorbar = false; $('dens_save').style.display = 'none'; $('dens_max').textContent = ''; $('dens').disabled = space !== 'mni'; }
async function drawDensity() {
  if (density) { nv.removeVolume(density); density = null; }
  const what = $('dens').value;
  if (!what || space !== 'mni') { densityOff(); nv.updateGLVolume(); return; }
  const url = `vol/mni/density.nii.gz?what=${what}&radius=${$('dens_r').value}`;
  density = await nv.addVolumeFromUrl({ url, name: 'density.nii.gz', colormap: 'viridis', opacity: +$('dens_op').value, cal_min: 0.5, cal_max: 1 });
  const top = Math.max(1, Math.round(density.global_max));
  density.cal_min = 0.5; density.cal_max = top;
  nv.volumes.forEach(v => { v.colorbarVisible = v === density; });
  nv.opts.isColorbar = true; nv.updateGLVolume();
  $('dens_save').href = url; $('dens_save').style.display = '';
  $('dens_max').textContent = what === 'subjects' ? `up to ${top} of ${S.cohort ? S.groups.length : 1} subjects` : `up to ${top} contacts`;
}
$('dens').addEventListener('change', () => busy('computing the density', drawDensity));
$('dens_r').addEventListener('input', () => { $('dens_r_v').textContent = $('dens_r').value + ' mm'; });
$('dens_r').addEventListener('change', () => busy('computing the density', drawDensity));
$('dens_op').addEventListener('input', () => { if (density) nv.setOpacity(nv.volumes.indexOf(density), +$('dens_op').value); });
densityOff();
if (!S.native) {               // a cohort: MNI alone
  for (const sel of ['#spaces button[data-s="native"]', '#tabs button[data-t="naming"]', '#ct_on', '#head3d']) document.querySelector(sel).disabled = true;
  document.querySelector('#spaces button[data-s="native"]').classList.remove('on');
  document.querySelector('#spaces button[data-s="mni"]').classList.add('on');
}
</script>
</body></html>
"""


def page(viewer, others=(), prefix=""):
    """`others`: [(title, address)] of the pages this server holds (the cohort and each subject), for the
    menu of the header; `prefix`: what leads from this page back to the server's root."""
    nav = ""
    if len(others) > 1:
        nav = '<select id="who" title="The cohort in MNI, or one subject">' + "".join(
            f'<option value="{html.escape(prefix + href)}"{" selected" if title == viewer.id else ""}>{html.escape(title)}</option>'
            for title, href in others) + "</select>"
    return PAGE % dict(subject=html.escape(viewer.id), css=PAGE_CSS, view_css=VIEW_CSS, wordmark=wordmark_svg(28),
                       version=html.escape(code_version()), nav=nav)


class Handler(BaseHTTPRequestHandler):
    viewer: Viewer = None           # what the root shows: the subject, or the cohort
    viewers: dict = {}              # subject -> Viewer, each at /s/<subject>/

    def route(self, path):
        """(viewer, path within it, what leads back to the root) of a request, or None."""
        m = re.match(r"^/s/([^/]+)(/.*)$", path)
        if not m:
            return self.viewer, path, ""
        return (self.viewers[m.group(1)], m.group(2), "../../") if m.group(1) in self.viewers else None

    def others(self):
        if len(self.viewers) < 2:
            return []
        return [(self.viewer.id, "")] + [(k, f"s/{urllib.parse.quote(k)}/") for k in self.viewers]

    def log_message(self, *args):
        pass

    def _send(self, body, content_type="application/json", status=200, encoding=None):
        data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        found = self.route(urllib.parse.unquote(url.path))
        if found is None:
            return self._send({"error": "not found"}, status=404)
        v, path, prefix = found
        binary = "application/octet-stream"
        try:
            if path == "/":
                self._send(page(v, self.others(), prefix), "text/html; charset=utf-8")
            elif path == "/niivue.js":
                js = v.kept("niivue", lambda: gzip.compress(open(niivue_path(), "rb").read(), compresslevel=6))
                self._send(js, "text/javascript; charset=utf-8", encoding="gzip")
            elif path == "/api/subject":
                self._send(v.describe())
            elif path == "/api/colours":
                colours, legend = v.colours(query.get("by", ["lead"])[0])
                self._send(dict(colours=colours, legend=legend))
            elif path == "/api/leads":
                self._send(dict(path=v.leads_path(), exists=os.path.exists(v.leads_path()), electrodes=v.read_leads(),
                                then=v.then()))
            elif path == "/api/snap":
                self._send(v.snap([float(x) for x in query["p"][0].split(",")]))
            elif path == "/api/shaft.png":
                a, b = ([float(x) for x in query[k][0].split(",")] for k in ("a", "b"))
                bends = [[float(x) for x in p.split(",")] for p in query.get("c", [""])[0].split(";") if p]
                bends = [b[:3] + [int(b[3])] if len(b) > 3 else b[:3] for b in bends]
                self._send(v.shaft_png(a, b, int(query.get("n", ["2"])[0]), query.get("name", [""])[0][:40], bends,
                                       rows=max(1, int(query.get("rows", ["1"])[0])), sheet=query.get("s", ["0"])[0] == "1"),
                           "image/png")
            elif path == "/mesh/markers.mz3":
                mesh = marker_mesh([(c, d, o, *rest) for c, d, o, *rest in json.loads(query["e"][0])
                                    if re.fullmatch(r"#[0-9a-fA-F]{6}", c)])
                self._send(mesh or b"", binary, status=200 if mesh else 404)
            elif path == "/vol/mni/density.nii.gz":
                what = query.get("what", ["subjects"])[0]
                radius = min(30.0, max(1.0, float(query.get("radius", ["5"])[0])))
                self._send(v.mni_density("contacts" if what == "contacts" else "subjects", radius), binary)
            elif path == "/vol/mni/t1.nii.gz":
                self._send(v.mni_t1(), binary)
            elif path.startswith("/vol/mni/atlas/") and path[len("/vol/mni/atlas/"):-len(".nii.gz")] in v.mni_atlas_names():
                self._send(v.mni_atlas(path[len("/vol/mni/atlas/"):-len(".nii.gz")])[0], binary)
            elif path.startswith("/lut/mni/") and path[len("/lut/mni/"):-len(".json")] in v.mni_atlas_names():
                self._send(v.mni_atlas(path[len("/lut/mni/"):-len(".json")])[1], "application/json")
            elif path == "/vol/t1.nii.gz":
                self._send(v.t1(), binary)
            elif path == "/vol/ct.nii.gz":
                self._send(v.ct(), binary)
            elif path.startswith("/vol/atlas/") and path[len("/vol/atlas/"):-len(".nii.gz")] in v.atlas_names():
                self._send(v.atlas(path[len("/vol/atlas/"):-len(".nii.gz")]), binary)
            elif path.startswith("/lut/") and path[len("/lut/"):-len(".json")] in v.atlas_names():
                self._send(v.atlas_lut(path[len("/lut/"):-len(".json")]), "application/json")
            elif path.startswith("/mesh/surf/") and path[len("/mesh/surf/"):-len(".mz3")] in [s[0] for s in SURFACES]:
                self._send(v.surface(path[len("/mesh/surf/"):-len(".mz3")]), binary)
            elif path == "/mesh/contacts.mz3":
                radius = min(5.0, max(0.2, float(query.get("radius", [CONTACT_RADIUS_MM])[0])))
                self._send(v.contact_mesh(query.get("by", ["lead"])[0], radius, query.get("space", ["native"])[0]), binary)
            else:
                self._send({"error": "not found"}, status=404)
        except (OSError, ValueError, KeyError, IndexError) as error:
            self._send({"error": f"{type(error).__name__}: {error}"}, status=500)

    def do_POST(self):
        # the one request that writes. Only from this page: a JSON body (which another site cannot send
        # without asking first) addressed to this very server by its local name
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost") or "application/json" not in self.headers.get("Content-Type", ""):
            return self._send({"error": "refused"}, status=403)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            found = self.route(urllib.parse.unquote(self.path))
            if found and found[1] == "/api/leads" and found[0].native:
                self._send(found[0].write_leads(body.get("electrodes", [])))
            else:
                self._send({"error": "not found"}, status=404)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._send({"error": str(error)}, status=400)


def serve(toml_paths, port=8766, open_browser=True, ready=None, extra_mni=None):
    """Serves one subject, or with several configurations the cohort in MNI and each subject under
    /s/<subject>/, on 127.0.0.1:`port` until Ctrl+C (port 0: a free one)."""
    paths = [toml_paths] if isinstance(toml_paths, str) else list(toml_paths)
    each = [Viewer(p, extra_mni) for p in paths]
    viewers = {v.id: v for v in each}
    if len(viewers) < len(each):
        raise ValueError("two configurations for the same subject")
    viewer = each[0] if len(each) == 1 else Cohort(each)
    niivue_path()
    server = ThreadingHTTPServer(("127.0.0.1", port), type("ViewHandler", (Handler,), {"viewer": viewer, "viewers": viewers}))
    url = f"http://127.0.0.1:{server.server_address[1]}"
    if ready is not None:
        ready(server, viewer)
    print(f"seegma localisation viewer, {viewer.id}: {url} (Ctrl+C stops it; on a server, reach it through ssh -L)", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def add_arguments(ap):
    """The arguments of `seegma-localise view` (and of `python -m seegma.localisation.view`)."""
    ap.add_argument("configs", nargs="+", help="<subject>_localisation.toml; several: the cohort in MNI, "
                                                "each subject in the header menu")
    ap.add_argument("--mni-atlas", action="append", default=[], metavar="NAME=VOLUME[:TABLE]",
                    help="an extra MNI152NLin2009cAsym label volume, with an optional table of `value name [r g b]` "
                         "lines; repeatable")
    ap.add_argument("--port", type=int, default=8766, help="port (default 8766; 0: any free one)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page (on a server: open it through the tunnel)")


def run(a):
    """Serves what the arguments of `add_arguments` ask for, until Ctrl+C."""
    extra = {}
    for spec in a.mni_atlas:
        name, _, files = spec.partition("=")
        vol, _, table = files.partition(":")
        if not name or not os.path.isfile(vol) or (table and not os.path.isfile(table)):
            raise SystemExit(f"--mni-atlas {spec}: expected NAME=VOLUME[:TABLE] with files that exist")
        extra[name] = (vol, table or None)
    serve(a.configs, port=a.port, open_browser=not a.no_browser, extra_mni=extra)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m seegma.localisation.view", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
