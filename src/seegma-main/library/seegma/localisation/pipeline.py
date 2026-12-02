"""pipeline.py — the steps, in order, with their files on disk.

Every step reads the previous steps' files and writes its own under
`<output_dir>/<subject>/`, so any step can be re-run alone and a finished step is
skipped unless `force=True`:

=============  =====================================  ===========================
step           writes                                 needs
=============  =====================================  ===========================
``inputs``     inputs.json                            images
``brainmask``  t1_brainmask.nii.gz                    FreeSurfer (no license)
``coregister`` ct_vox_to_t1.txt                       method-specific inputs
``detect``     peaks.tsv, detection.json              brain mask, coregistration
``shafts``     shafts.tsv, rejected_seeds.tsv         peaks
``name``       contacts.tsv, naming.tsv,              shafts; a naming reference
               naming.json, native_to_reference.txt   (optional)
``recon_all``  <subjects_dir>/<subject>/              FreeSurfer + license, 1-3 h
``hcp``        mri/HCPMMP1+aseg.mgz                   recon_all, fsaverage annotation
``anat``       <subject>_anat.csv                     contacts, recon_all
``qc``         qc/*.png, qc/index.html, qc/summary    everything available
``benchmark``  benchmark.json, benchmark_matched.tsv  contacts; a native reference
=============  =====================================  ===========================

Every step that runs records in steps.json the seegma that ran it (`seegma.version.code_version`) and when it
finished; a step skipped as done keeps the entry of the run that made it. The QC page shows them, and
warns when the steps were made by different versions.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import nibabel as nib
import numpy as np
import pandas as pd

from . import (anat_table, benchmark, config, coreg, detect, freesurfer, labels, mni, models, naming, qc,
               references, shafts, surface, tubes)
from ..version import code_version

STEPS = ["inputs", "brainmask", "coregister", "detect", "shafts", "name", "recon_all", "hcp", "anat", "qc",
         "benchmark"]


def pair_regrown(before, regrown, offset=0):
    """({seed shaft: regrown shaft + offset}, [regrown shafts left]): each shaft of `regrown` (the
    rescued seeds grown again, a DataFrame with shaft, x, y, z) paired with the seed of `before`
    ({shaft: (n, 3) contacts}) it came from - the nearest by the mean distance of its contacts -,
    each seed paired once: two regrown shafts nearest the same seed do not take it both, which
    would drop one of them from the names. The pairs are made closest first.

    >>> import numpy as np, pandas as pd
    >>> from seegma.localisation.pipeline import pair_regrown
    >>> before = {1: np.array([[0., 0, 0], [3, 0, 0]]), 2: np.array([[0., 10, 0], [3, 10, 0]])}
    >>> regrown = pd.DataFrame({"shaft": [1, 1, 2, 2], "x": [0., 3, 0, 3], "y": [0.5, 0.5, 2, 2], "z": 0.})
    >>> pair_regrown(before, regrown, offset=10)           # shaft 2 is nearer seed 1 too, which shaft 1 took
    ({1: 11, 2: 12}, [])
    """
    seeds = list(before)
    costs = []
    for sid, g in regrown.groupby("shaft"):
        X = g[["x", "y", "z"]].to_numpy()
        for seed in seeds:
            costs.append((float(np.linalg.norm(X[:, None] - before[seed][None], axis=2).min(1).mean()), seed, sid))
    remap, taken = {}, set()
    for _, seed, sid in sorted(costs):
        if seed in remap or sid in taken:
            continue
        remap[seed], taken = sid + offset, taken | {sid}
    return remap, sorted(set(regrown.shaft) - taken)


class Subject:
    def __init__(self, cfg):
        self.cfg = cfg
        self.id = cfg["subject"]
        self.dir = os.path.join(cfg["output_dir"], self.id)
        os.makedirs(self.dir, exist_ok=True)
        fs = cfg["freesurfer"]
        self.fs_home, self.subjects_dir, self.fs_subject = fs["home"], fs["subjects_dir"], fs["subject"]
        self.fs_dir = os.path.join(self.subjects_dir, self.fs_subject)

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def log(self, msg):
        print(f"[{self.id}] {msg}", flush=True)

    # ------------------------------------------------------------------ helpers
    def images(self):
        return nib.load(self.cfg["images"]["ct"]), nib.load(self.cfg["images"]["t1"])

    def reference(self):
        """The naming reference, without the leads every contact of which another lead holds
        (`surface.drop_aliases`: VERA lists a grid under two names; the recording's name is kept when
        `[naming] channels` gives it); those are in `self.aliases`."""
        n = self.cfg["naming"]
        ref = naming.read_reference(n["path"], n["reference"], n["workbook_subject"])
        # of two names for one lead, the one the recording uses
        prefer = set(naming.recorded_from_channels(n["channels"], leads=set(ref.shaft)) or {}) \
            if n["channels"] and ref is not None else set()
        ref, self.aliases = surface.drop_aliases(ref, prefer=prefer)
        return ref

    def threshold(self):
        return json.load(open(self.path("detection.json")))["threshold"]

    def ct_array(self):
        """The CT's voxels in float32, read once per step and shared by its samplers, each of which
        made its own copy before: three of them in `name`, ~4 GB for a 512x512x630 CT. `run` lets it
        go after each step, since a script keeps every subject's `Subject` alive."""
        if getattr(self, "_ct", None) is None:
            self._ct = np.asarray(nib.load(self.cfg["images"]["ct"]).dataobj, np.float32)
        return self._ct

    def area_sampler(self):
        vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
        return shafts.ct_area_sampler(self.ct_array(), np.linalg.inv(vox2t1), self.threshold())

    def offaxis_sampler(self):
        vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
        return shafts.ct_offaxis_sampler(self.ct_array(), np.linalg.inv(vox2t1), self.threshold())

    def peak_sampler(self):
        vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
        return shafts.ct_peak_sampler(self.ct_array(), np.linalg.inv(vox2t1))

    def axis_sampler(self):
        vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
        return shafts.ct_axis_sampler(self.ct_array(), np.linalg.inv(vox2t1))

    def depth(self):
        return shafts.brain_depth_sampler(nib.load(self.path("t1_brainmask.nii.gz")))

    def lead_model_names(self):
        """Lead -> electrode model name, from `[tubes] implantation` and `[tubes] models`
        (`tubes.lead_model_names`); {} without a `[tubes] catalogue` to read the models in."""
        tb = self.cfg["tubes"]
        return tubes.lead_model_names(tb["implantation"], tb["models"]) if tb["catalogue"] else {}

    # ------------------------------------------------------------------ steps
    def step_inputs(self):
        ct, t1 = self.images()
        mask = nib.load(self.path("t1_brainmask.nii.gz")) if os.path.exists(self.path("t1_brainmask.nii.gz")) else None
        report, warnings = qc.input_checks(ct, t1, mask, qc.t1_sequence(self.cfg["images"]["t1"]))
        json.dump(dict(report=report, warnings=warnings), open(self.path("inputs.json"), "w"), indent=2)
        for w in warnings:
            self.log(f"WARNING {w}")

    def step_brainmask(self):
        freesurfer.synthstrip(self.cfg["images"]["t1"], self.path("t1_brainmask.nii.gz"), self.fs_home)
        self.step_inputs()                       # re-run the checks now the FOV test is possible

    def step_coregister(self):
        c = self.cfg["coregistration"]
        ct, t1 = self.images()
        if c["method"] == "shared-grid":
            m = coreg.shared_grid(ct, t1)
        elif c["method"] == "brainvisa":
            m = coreg.from_brainvisa(c["brainvisa_dir"])
        elif c["method"] == "matrix":
            m = coreg.from_matrix(c["matrix"])
        else:
            m = coreg.with_mri_coreg(self.cfg["images"]["ct"], self.cfg["images"]["t1"], self.path("coreg"),
                                     self.fs_home, threads=self.cfg["freesurfer"]["threads"])
        np.savetxt(self.path("ct_vox_to_t1.txt"), coreg.homogeneous(m), fmt="%.8f")

    def step_detect(self):
        d = self.cfg["detection"]
        ct, _ = self.images()
        vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
        mask_img = nib.load(self.path("t1_brainmask.nii.gz"))
        data = np.asarray(ct.dataobj)
        zooms = np.array(ct.header.get_zooms()[:3], float)
        mask = detect.ct_brain_mask(np.asarray(mask_img.dataobj), mask_img.affine, data.shape, vox2t1, zooms,
                                    margin_mm=d["mask_margin_mm"])
        peaks, _, thr = detect.detect_peaks(data, mask, zooms, sigma_mm=d["sigma_mm"], min_sep_mm=d["min_sep_mm"],
                                            frac=d["frac"])
        pts = nib.affines.apply_affine(vox2t1, peaks) if len(peaks) else np.empty((0, 3))
        pd.DataFrame(pts, columns=["x", "y", "z"]).to_csv(self.path("peaks.tsv"), sep="\t", index=False,
                                                           float_format="%.3f")
        json.dump(dict(threshold=float(thr), n_peaks=len(pts)), open(self.path("detection.json"), "w"), indent=2)
        self.log(f"{len(pts)} candidate peaks (threshold {thr:.0f})")

    def step_shafts(self):
        s = self.cfg["shafts"]
        peaks = pd.read_csv(self.path("peaks.tsv"), sep="\t").to_numpy()
        depth, area = self.depth(), self.area_sampler()
        pitch_tol = s["pitch_tol_mm"] if s["pitch_tol_mm"] and s["pitch_tol_mm"] > 0 else None
        catalogue = models.load_catalogue(s["models"])
        if catalogue:
            for line in models.describe(catalogue):
                self.log(f"model {line}")
        lo, hi = s["pitch_range"]
        seeds = shafts.seed_shafts(peaks, pitches=np.arange(lo, hi + 1e-9, 0.05), models=catalogue or None)
        seed_depth = seeds.assign(d=depth(seeds[["x", "y", "z"]].to_numpy())).groupby("shaft").d.max()
        seeds[seeds.shaft.isin(seed_depth.index[seed_depth < s["min_depth_mm"]])].to_csv(
            self.path("rejected_seeds.tsv"), sep="\t", index=False)
        det = shafts.filter_shafts(seeds, depth, min_depth_mm=s["min_depth_mm"], pitch_tol_mm=pitch_tol)
        det = shafts.grow_shafts(det, peaks)
        det = shafts.finalise(det, peaks, depth, area=area)
        det = shafts.trim_outer(det, area)
        det = shafts.track_in_ct(det, area)
        det, faint = shafts.drop_faint_tips(det, self.peak_sampler(), self.threshold())
        if faint:
            self.log(f"deep-end peaks far fainter than their lead's contacts, not taken as contact 1: {faint} "
                     "(shaft: slots dropped)")
        # the count must describe the lead, not the bolt
        det = shafts.refit_models(det, catalogue, profile=self.axis_sampler() if catalogue else None)
        det.to_csv(self.path("shafts.tsv"), sep="\t", index=False)
        self.log(f"{det.shaft.nunique()} shafts, {len(det)} contacts, median pitch "
                 f"{det.groupby('shaft').pitch_mm.first().median():.2f} mm")
        if catalogue:
            chosen = det.groupby("shaft").model.first().value_counts().to_dict()
            self.log(f"models fitted: {chosen}")

    def step_name(self):
        n = self.cfg["naming"]
        det = shafts.read_shafts(self.path("shafts.tsv"))
        peaks = pd.read_csv(self.path("peaks.tsv"), sep="\t").to_numpy()
        ref = self.reference()
        # the reference's leads say where a lead's name ends in a channel name (L101: contact 1 of L1)
        recorded = naming.recorded_from_channels(
            n["channels"], leads=set(ref.shaft) if ref is not None else None) if n["channels"] else None
        if self.aliases:
            self.log(f"reference leads whose contacts another lead holds, left out: {self.aliases}")
        # grids and strips are placed on the CT from the reference (`surface`), not named among the shafts;
        # those placed by hand leave the depth naming too (a grid of 64 contacts is no lead to count)
        sf = self.cfg["surface"]
        manual = naming.read_manual_leads(n["manual"]) if n["manual"] else {}
        sheets = {k: v for k, v in manual.items() if v.surface}
        shapes = {k: v for k, v in surface.surface_leads(ref, sf["grids"], sf["leads"]).items() if k not in sheets}
        apart = set(shapes) | set(sheets)
        surface_ref = ref[ref.shaft.isin(apart)].reset_index(drop=True) if ref is not None and apart else None
        if surface_ref is not None and len(surface_ref):
            ref = ref[~ref.shaft.isin(apart)].reset_index(drop=True)
            ref = ref if len(ref) else None
        else:
            surface_ref = None
        absent = sorted(set(sf["leads"]) - set(shapes) - set(sheets))
        if absent:
            self.log(f"WARNING [surface] leads not in the naming reference: {absent}")
        every_model = []                         # what `apply_names` spaces an unevenly spaced lead with
        if ref is None:
            matches = pd.DataFrame(columns=["shaft", "ref_shaft", "mean_mm", "cos", "same_direction", "match_pass"])
            M, score = np.eye(4), float("nan")
            counts = {}
            deep_filled, tube_info, implantation_info, reference_info = {}, {}, {}, {}
            completed = {"split": {}, "joined": {}}
        else:
            matches, M, score = naming.name_shafts(det, ref, register=(n["frame"] != "native"))
            catalogue = models.load_catalogue(self.cfg["shafts"]["models"])
            every_model = list(catalogue) + [m for m in models.load_catalogue(self.cfg["tubes"]["catalogue"])
                                             if not any(m["name"] == c["name"] for c in catalogue)]
            if n["reference"] == "rosa" and catalogue:
                # the plan's contact count breaks the ties between models the CT fits equally
                planned = naming.rosa_counts(n["path"])
                hints = {sid: planned[r] for sid, r in zip(matches.shaft, matches.ref_shaft) if r in planned}
                det = shafts.refit_models(det, catalogue, profile=self.axis_sampler(), hints=hints)
            implantation_info, reference_info = {}, {}
            rejected = shafts.read_shafts(self.path("rejected_seeds.tsv"))
            if len(rejected):
                pitch = float(det.groupby("shaft").pitch_mm.first().median())
                rescued = naming.rescue_filtered(rejected, ref, M, matches, det[det.shaft.isin(matches.shaft)], pitch)
                if len(rescued):
                    depth, area = self.depth(), self.area_sampler()
                    extra = rejected[rejected.shaft.isin(rescued.shaft)]
                    before = {sid: g[["x", "y", "z"]].to_numpy() for sid, g in extra.groupby("shaft")}
                    extra = shafts.track_in_ct(shafts.trim_outer(
                        shafts.finalise(shafts.grow_shafts(extra, peaks), peaks, depth, area=area), area), area)
                    extra, _ = shafts.drop_faint_tips(extra, self.peak_sampler(), self.threshold())
                    remap, unpaired = pair_regrown(before, extra, offset=int(det.shaft.max()))
                    if unpaired:
                        self.log(f"rescued seeds regrown into more shafts than there were seeds: "
                                 f"{unpaired} left unnamed")
                    extra = extra.assign(shaft=extra.shaft + int(det.shaft.max()))
                    det = pd.concat([det, extra], ignore_index=True)
                    named = rescued[rescued.shaft.isin(remap)]
                    matches = pd.concat([matches, named.assign(shaft=named.shaft.map(remap))], ignore_index=True)
                    self.log(f"rescued superficial shafts: {rescued.ref_shaft.tolist()}")
            # before the counts: a lead in two pieces would otherwise be extended from one of them, and two
            # leads grown as one shaft would not be named at all. Only with a reference that places every
            # contact: a ROSA plan's points are its trajectories sampled every 3.5 mm, which say which lead
            # a piece lies on but not whether a contact lies in the gap between two pieces (UAB, a lead
            # whose pieces lie 1.5 pitches apart, numbered one contact apart with and without the join)
            completed = {"split": {}, "joined": {}}
            if n["reference"] in config.COUNTING_REFERENCES:
                det, matches, completed = naming.complete_from_reference(det, ref, M, matches, depth=self.depth())
            if completed["split"]:
                self.log(f"leads taken out of a shaft that also carried another lead's contacts: {completed['split']}")
            if completed["joined"]:
                self.log(f"pieces joined to the named lead the reference places them on: {completed['joined']}")
            if n["reverse"]:
                det, matches = naming.reverse_leads(det, matches, n["reverse"], set(ref.shaft))
                done = sorted(matches.ref_shaft[matches.reversed])
                self.log(f"numbered from their other end (naming.reverse): {done}"
                         + (f"; not matched in this run, so not reversed: {sorted(set(n['reverse']) - set(done))}"
                            if set(n["reverse"]) - set(done) else ""))
            counts = naming.reference_counts(ref, recorded, self.cfg["counts"]["source"])
            # a fitted electrode model knows how many contacts the lead has, which is what places the
            # ones inside the bolt. It never overrides a count the reference or the recording gives.
            if "model_n" in det:
                by_shaft = det.groupby("shaft").model_n.first()
                from_model = {n: int(by_shaft[sid]) for sid, n in zip(matches.shaft, matches.ref_shaft)
                              if sid in by_shaft.index and int(by_shaft[sid]) > 0 and not counts.get(n)}
                if from_model:
                    counts.update(from_model)
                    self.log(f"contact counts from the fitted electrode models: {len(from_model)} lead(s)")
            tube_info = {}
            if self.lead_model_names():
                det, matches, tube_info = self.tube_leads(det, matches, ref, M, counts)
            sid_counts = {sid: counts[r] for sid, r in zip(matches.shaft, matches.ref_shaft) if counts.get(r)}
            before = det.groupby("shaft").size()
            # a reference placing every contact says whose metal lies past a tip: two leads may meet there
            elsewhere = naming.belongs_elsewhere(ref, M, matches) if n["reference"] in config.COUNTING_REFERENCES \
                else None
            det = shafts.fill_deep(det, sid_counts, self.area_sampler(), offaxis=self.offaxis_sampler(),
                                   depth=self.depth(), value=self.peak_sampler(), threshold=self.threshold(),
                                   elsewhere=elsewhere)
            filled = (det.groupby("shaft").size() - before).loc[lambda x: x > 0]
            names_by_sid = dict(zip(matches.shaft, matches.ref_shaft))
            deep_filled = {names_by_sid[sid]: int(k) for sid, k in filled.items()}
            if deep_filled:
                self.log(f"contacts found past the deep end: {deep_filled}")
            # after the deep end is complete: the model is anchored on the contacts seen, and a lead whose
            # deepest contact only the fill finds would otherwise be laid out one contact too shallow
            if self.lead_model_names():
                det, implantation_info = self.implantation_models(det, matches, ref, M, catalogue, counts)
            # the variant of a clustered lead the CT cannot tell apart, from a reference that places every contact
            if n["reference"] in config.COUNTING_REFERENCES and catalogue:
                det, reference_info = self.reference_models(det, matches, ref, M, catalogue, counts,
                                                            skip=set(implantation_info))
            # the contacts just filled may already form an unnamed shaft of their own: the same
            # contacts twice, which the QC would report as a lead
            det, duplicates = shafts.drop_duplicate_shafts(det, set(matches.shaft))
            if duplicates:
                self.log(f"unnamed shafts made of a named lead's contacts, dropped: {duplicates}")
            if n["frame"] != "native":
                diag = naming.diagnose_unmatched(det, ref, M, matches, peaks)
                if len(diag):                    # nothing unmatched: no file rather than an empty one
                    diag.to_csv(self.path("naming_unmatched.tsv"), sep="\t", index=False)
                elif os.path.exists(self.path("naming_unmatched.tsv")):
                    os.remove(self.path("naming_unmatched.tsv"))
        contacts = naming.apply_names(det, matches, counts=counts, recorded=recorded,
                                      external_max=config.external_max(self.cfg), models=every_model)
        surface_info, surface_hand = {}, {}
        full_native = None                       # every lead of the reference, in native mm
        if ref is not None or surface_ref is not None:
            full_native = pd.concat([r for r in (ref, surface_ref) if r is not None], ignore_index=True)
            full_native[["x", "y", "z"]] = naming._apply(np.linalg.inv(M), full_native[["x", "y", "z"]].to_numpy(float))
        if shapes:
            vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
            contacts, surface_info = surface.place_surface(contacts, full_native[full_native.shaft.isin(shapes)],
                                                           shapes, self.ct_array(), vox2t1, self.threshold(),
                                                           gate=sf["gate"])
            self.log("grids and strips placed on the CT's metal ([surface]): "
                     + "; ".join(f"{k} ({v['shape']}, {v['on_metal']}/{v['contacts']} on metal, moved "
                                 f"{v['moved_mm']} mm)" for k, v in surface_info.items()))
        placed = {}
        if n["manual"]:
            # leads the detection missed or got wrong, placed from the clicks of the viewer
            contacts, placed, replaced = naming.place_by_hand(
                contacts, {k: v for k, v in manual.items() if not v.surface})
            if sheets:
                vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
                contacts, surface_hand = surface.place_surface_by_hand(
                    contacts, sheets, full_native, self.ct_array(), vox2t1, self.threshold(), gate=sf["gate"])
                placed.update({k: int(v.n) for k, v in sheets.items()})
                surface_info = {k: v for k, v in surface_info.items() if k not in sheets}
                replaced.update({k: v["replaced"] for k, v in surface_hand.items() if v.get("replaced")})
            matches = matches[~matches.ref_shaft.isin(placed)]        # what the detection made of them is gone
            # and so is what it reported of them: a model refused, a tube, contacts filled past the deep end
            tube_info, implantation_info, reference_info, deep_filled = (
                {k: v for k, v in d.items() if k not in placed}
                for d in (tube_info, implantation_info, reference_info, deep_filled))
            completed = {k: {lead: v for lead, v in d.items() if lead not in placed} for k, d in completed.items()}
            self.log(f"placed by hand ([naming] manual): {placed}"
                     + (f"; unnamed shafts along them dropped: {replaced}" if replaced else ""))
        if ref is not None:
            # the numbering as it now stands: the flag of the matching describes the shaft as it was matched
            matches = naming.directions_from_contacts(contacts, ref, M, matches)
        contacts["depth_mm"] = self.depth()(contacts[["x", "y", "z"]].to_numpy())
        contacts.to_csv(self.path("contacts.tsv"), sep="\t", index=False, float_format="%.3f")
        matches.to_csv(self.path("naming.tsv"), sep="\t", index=False)
        np.savetxt(self.path("native_to_reference.txt"), M, fmt="%.8f")
        info = dict(reference=n["reference"], registration_score=score, named=int(len(matches)),
                    shafts=int(det.shaft.nunique()))
        if ref is not None:
            info["reference_unmatched"] = sorted(set(ref.shaft) - set(matches.ref_shaft) - set(placed))
            info["direction_agrees"] = f"{int(matches.same_direction.sum())}/{len(matches)}"
            if [lead for lead in n["reverse"] if lead not in placed]:
                info["reversed_by_configuration"] = [lead for lead in n["reverse"] if lead not in placed]
        if placed:
            info["placed_by_hand"] = placed
        if surface_info:
            info["surface"] = surface_info
        if surface_hand:
            info["surface_by_hand"] = surface_hand
        if self.aliases:
            info["reference_aliases"] = self.aliases
        if ref is not None and info["reference_unmatched"]:
            # a strip looks like a depth lead to the reference: one no shaft matched, spaced as strips are
            wide = {lead: round(surface.spacing(ref[ref.shaft == lead][["x", "y", "z"]].to_numpy(float)), 1)
                    for lead in info["reference_unmatched"]}
            wide = {k: v for k, v in wide.items() if v >= 8.0}
            if wide:
                info["unmatched_wide"] = wide
        if ref is not None and completed["split"]:
            info["split_by_reference"] = completed["split"]
        if ref is not None and completed["joined"]:
            info["joined_by_reference"] = completed["joined"]
        if ref is not None and deep_filled:
            info["deep_filled"] = deep_filled
        if ref is not None and tube_info:
            info["tubes"] = tube_info
        if implantation_info:
            info["implantation_models"] = implantation_info
        if reference_info:
            info["reference_models"] = reference_info
        if "external" in set(contacts.kind):
            info["external_candidates"] = int((contacts.kind == "external").sum())
        if recorded:
            want = {f"{s}{k}" for s, ks in recorded.items() for k in ks}
            info["recorded_localised"] = f"{len(want & set(contacts.name))}/{len(want)}"
        json.dump(info, open(self.path("naming.json"), "w"), indent=2, default=str)
        self.log(f"naming: {info}")

    def implantation_models(self, det, matches, ref, M, catalogue, counts):
        """Named shafts laid out on the electrode model the implantation file (or `[tubes] models`) gives their
        lead (`shafts.lay_out_model`), when that model is in a catalogue (`[shafts] models` or
        `[tubes] catalogue`) and its geometry differs from the fitted model's. Leads spaced under
        `pitch_range[0]` are left to `tube_leads`. Returns (det, info), `info` per lead: the model, what
        was done, and the contacts seen that it dropped.

        Not laid out, with the reason in `info`: a model of the same geometry under another name
        (Alcis 2069-EPC-15C-35 and Dixi D08-15AM are both 15 contacts 3.5 mm apart), a model of the same
        spacing with more or fewer contacts than the fit (the count comes from the reference and the
        extrapolation places the rest; laying the lead out again would only move contacts seen in the CT),
        and a model whose contact count is not the reference's for that lead (`counts`): the implantation
        file and the export then disagree, and the export, made from the implantation as it was localised,
        is the one to believe (Gre_2025_QZAd V and V', 6 contacts in the export, a 15-contact model in the
        file; Gre_2025_QZAi V, 9 against 15).

        With a reference in the native frame, a lead the file gives no model for, or a model the reference
        contradicts, is laid out on the catalogue model whose contacts reproduce the reference's own
        (`shafts.model_from_reference`; `source` "reference" in `info`, with the file's model if any): the
        export holds the model the lead was localised on (QZAd V, V': MM08-06B51D12; B, B': MM08-06B40D12)."""
        tb = self.cfg["tubes"]
        both = list(catalogue or []) + [m for m in models.load_catalogue(tb["catalogue"])
                                        if not any(m["name"] == c["name"] for c in (catalogue or []))]
        by_lead, _ = tubes.lead_models(self.lead_model_names(), both, sorted(set(ref.shaft)))
        fine = tubes.unresolved_leads(by_lead, float(self.cfg["shafts"]["pitch_range"][0]))
        by_lead = {lead: m for lead, m in by_lead.items() if lead not in fine}
        if not by_lead:
            return det, {}
        ref_n = ref.copy()
        if self.cfg["naming"]["frame"] != "native":
            ref_n[["x", "y", "z"]] = naming._apply(np.linalg.inv(M), ref[["x", "y", "z"]].to_numpy(float))
        profile = self.axis_sampler()
        native = self.cfg["naming"]["frame"] == "native"
        sid_of = dict(zip(matches.ref_shaft, matches.shaft))
        info, out = {}, []
        fitted = {m["name"]: m for m in both}
        for sid, g in det.groupby("shaft", sort=True):
            lead = next((r for r, s in sid_of.items() if s == sid), None)
            if lead is None:
                out.append(g)
                continue
            m, fitted_name, n_ref = by_lead.get(lead), str(g.model.iloc[0]), counts.get(lead)
            in_file = m
            h = ref_n[ref_n.shaft == lead].sort_values("num")
            P = g[g.kind.isin(["detected", "axial", "tracked"])][["x", "y", "z"]].to_numpy(float)
            P = P if len(P) >= 2 else g[["x", "y", "z"]].to_numpy(float)
            c, u = shafts._line_fit(P)
            if (P[-1] - P[0]) @ u < 0:
                u = -u
            t_ref = (h[["x", "y", "z"]].to_numpy(float) - c) @ u
            disagree = None
            if m is not None and n_ref and int(n_ref) != int(m["n"]):
                disagree = (f"not laid out: the reference has {int(n_ref)} contacts on this lead, the implantation "
                            f"file's model {int(m['n'])}")
                m = None
            if m is None and native and len(h) >= 2 and (not n_ref or int(n_ref) == len(h)):
                m = shafts.model_from_reference(t_ref, both)
            if m is None or tubes.model_key(m["name"]) == tubes.model_key(fitted_name):
                if disagree:
                    info[lead] = dict(model=in_file["name"], fitted=fitted_name, status=disagree)
                out.append(g)
                continue
            source = "implantation" if m is in_file else "reference"
            f = fitted.get(fitted_name)
            if f is not None and shafts.same_spacing(f["offsets"], m["offsets"]):
                if source == "implantation":
                    info[lead] = dict(model=m["name"], fitted=fitted_name, status="not laid out: the same spacing "
                                      "as the fitted model, the count from the reference")
                elif disagree:
                    info[lead] = dict(model=in_file["name"], fitted=fitted_name, status=disagree)
                out.append(g)
                continue
            from_file = {} if source == "implantation" else dict(file_model=in_file["name"] if in_file else None)
            laid = shafts.lay_out_model(g, m, profile=profile, t_ref1=float(t_ref[0]) if len(h) else None)
            if laid is None:
                info[lead] = dict(model=m["name"], fitted=fitted_name, source=source, status="refused: contacts "
                                  "seen beyond the model, the fitted model kept", **from_file)
                out.append(g)
                continue
            frame, dropped, note = laid
            info[lead] = dict(model=m["name"], fitted=fitted_name, source=source, status="laid out",
                              dropped=dropped, note=note, **from_file)
            out.append(frame)
        det = pd.concat(out, ignore_index=True)
        done = {k: v["model"] for k, v in info.items() if v["status"] == "laid out" and v["source"] == "implantation"}
        if done:
            self.log(f"electrode models from the implantation file, laid out in place of the fitted ones: {done}")
        from_ref = {k: f"{v['model']} (file: {v['file_model']})" for k, v in info.items()
                    if v["status"] == "laid out" and v["source"] == "reference"}
        if from_ref:
            self.log(f"electrode models the reference's contacts describe, laid out in place of the fitted ones: "
                     f"{from_ref}")
        if done or from_ref:
            for k, v in info.items():
                if v.get("dropped"):
                    self.log(f"{k}: {v['note']}")
        refused = {k: v["model"] for k, v in info.items() if v["status"].startswith("refused")}
        if refused:
            self.log(f"electrode models the CT contradicts (contacts seen beyond them), fitted models kept: "
                     f"{refused}")
        disagree = {k: v["status"].split(": ", 1)[1] for k, v in info.items() if v["status"].startswith("not laid out: the reference")}
        if disagree:
            self.log(f"implantation models not used, the reference counting otherwise: {disagree}")
        return det, info

    def reference_models(self, det, matches, ref, M, catalogue, counts, skip=()):
        """Named shafts laid out (`shafts.lay_out_model`) on the catalogue model that the reference's own
        contacts describe, when that model or the fitted one is unevenly spaced and their geometries
        differ, or when it is the fitted one, unevenly spaced, and the layout gives a contact seen in the CT
        another number (the lead numbered off its own model). For a reference that places every contact, and a lead
        it gives as many contacts as it counts. Returns (det, info), `info` per lead acted on: the model,
        the fitted one, the fit (`err_mm`, `scale`), and what was done.

        Ad-Tech's thalamic leads have 4, 6 or 8 contacts 3 mm apart, then 5 mm (RD16R-SP47X, SP48X,
        SP49X). Where the CT does not resolve that group, the fit cannot tell the three apart, and chose
        the wrong one with a contact interpolated where none is (UAB ans028 04_RAI, 06_LOpMegI; ans026
        RPI, RSTG-post), numbering the lead one or two off. UAB's VERA tables place each lead's contacts
        on the model it was implanted with, so their spacing names it: the model of `reference_model_fit`
        within 1 mm of the reference's distances (leaving out its contacts more than 1 mm past the lead's last
        metal in the CT, inside the bolt), at a scale of 0.94 to 1.06 (a registered reference keeps
        a little of its own frame's size, and a lead runs up to 2 % longer in the CT than on its data
        sheet), and 0.5 mm better than any model of another geometry; it is laid out at that scale, then moved and
        scaled within 5 % to the beads it falls on (`shafts.lay_out_model`). A
        reference in the native frame (IntrAnat) is held to `model_from_reference`'s 0.5 mm at scale 1.
        The QC names these leads: their benchmark is not independent of the reference. `skip`: leads
        `implantation_models` handled."""
        native = self.cfg["naming"]["frame"] == "native"
        ref_n = ref.copy()
        if not native:
            ref_n[["x", "y", "z"]] = naming._apply(np.linalg.inv(M), ref[["x", "y", "z"]].to_numpy(float))
        scales, tol, margin = ((1.0,), 0.5, 0.5) if native else (np.arange(0.94, 1.0601, 0.005), 1.0, 0.5)
        uneven = lambda m: len(m["offsets"]) > 2 and np.ptp(np.diff(m["offsets"])) > 0.01      # noqa: E731
        same = lambda a, b: len(a["offsets"]) == len(b["offsets"]) and \
            np.allclose(a["offsets"], b["offsets"], atol=0.01)                                  # noqa: E731
        by_name = {m["name"]: m for m in catalogue}
        lead_of = dict(zip(matches.shaft, matches.ref_shaft))
        profile = None
        info, out = {}, []
        for sid, g in det.groupby("shaft", sort=True):
            lead = lead_of.get(sid)
            h = ref_n[ref_n.shaft == lead].sort_values("num") if lead is not None else ref_n.iloc[:0]
            if lead is None or lead in skip or len(h) < 3 or int(counts.get(lead) or 0) != len(h):
                out.append(g)
                continue
            R = h[["x", "y", "z"]].to_numpy(float)
            w = np.linalg.svd(R - R.mean(0), full_matrices=False)[2][0]
            w = w if (R[-1] - R[0]) @ w > 0 else -w
            P = g[g.kind.isin(["detected", "axial", "tracked"])][["x", "y", "z"]].to_numpy(float)
            P = P if len(P) >= 2 else g.sort_values("slot")[["x", "y", "z"]].to_numpy(float)
            # the reference's contacts past the lead's metal in the CT are inside the bolt, where nothing shows a
            # contact and their spacing is no evidence of the model (ans028 07_RpMFG: VERA's last two steps 4.3
            # and 3.9 mm, its contact 16 3.4 mm past the lead's last metal, 1.9 mm off the model it names)
            t_ref = (R - R[0]) @ w
            inside = t_ref <= float(((P - R[0]) @ w).max()) + 1.0
            k = len(t_ref) if inside.all() else int(np.argmin(inside))
            if k < 3:
                out.append(g)
                continue
            fit = shafts.reference_model_fit(t_ref[:k], catalogue, scales, n=len(R))
            fitted = by_name.get(str(g.model.iloc[0]))
            if not fit or fit[0][0] > tol:
                out.append(g)
                continue
            err, scale, m = fit[0]
            rival = [e for e, _, o in fit[1:] if not same(o, m)]
            # the fit's own model is laid out too: the deep end filled at the lead's longer spacing can still number
            # it off (below), and the layout is kept only where it renumbers a contact seen in the CT
            own = fitted is not None and same(fitted, m)
            if (rival and rival[0] < err + margin) or not (uneven(m) or (fitted is not None and uneven(fitted))) \
                    or (fitted is not None and not own and shafts.same_spacing(fitted["offsets"], m["offsets"])):
                out.append(g)
                continue
            c, u = shafts._line_fit(P)
            if (P[-1] - P[0]) @ u < 0:
                u = -u
            profile = profile or self.axis_sampler()
            # at the reference's scale: a lead runs a little longer in the CT than on its data sheet (ans028 04_RAI,
            # 1.7 %: its contact 15 seen 1.1 mm past the sheet's, and the model refused for it)
            stretched = dict(m, offsets=np.asarray(m["offsets"], float) * scale)
            t_ref1 = float((R[0] - c) @ u)
            laid = shafts.lay_out_model(g, stretched, profile=profile, t_ref1=t_ref1, starts=[t_ref1])
            entry = dict(model=m["name"], fitted=str(g.model.iloc[0]), source="reference", err_mm=round(err, 2),
                         scale=round(scale, 3))
            if k < len(R):
                entry["reference_contacts_fitted"] = f"1-{k} of {len(R)}"
            if laid is None and own:
                out.append(g)
                continue
            if laid is None:
                info[lead] = dict(entry, status="refused: contacts seen beyond the model, the fitted model kept")
                out.append(g)
                continue
            frame, dropped, note = laid
            if own:
                # kept only when a contact the CT shows changes number (UAB ans024 RAH-BF, Behnke-Fried, 3 mm then 5.5:
                # contacts 1 and 2 one blob in the CT, a fainter peak past contact 8 taken as a contact, the deep end
                # filled one 5.5 mm step in, onto contact 2, every name one off). A layout that only lets go of a
                # peak 1.2-1.4 mm off the model at the reference's scale (the outermost, on seven leads of 19 runs)
                # changes nothing a name rests on
                seen = g[g.kind.isin(["detected", "axial", "tracked"])]
                key = lambda d: [tuple(p) for p in np.round(d[["x", "y", "z"]].to_numpy(float), 4)]  # noqa: E731
                was = dict(zip(key(seen), seen.slot))
                if all(was[p] == s for p, s in zip(key(frame), frame.slot) if p in was):
                    out.append(g)
                    continue
            info[lead] = dict(entry, status="laid out", dropped=dropped, note=note)
            out.append(frame)
        det = pd.concat(out, ignore_index=True)
        done = {k: f"{v['model']} (fitted {v['fitted'] or 'none'})" for k, v in info.items()
                if v["status"] == "laid out" and v["model"] != v["fitted"]}
        if done:
            self.log(f"electrode models the reference's contacts describe, laid out in place of the fitted ones: {done}")
        again = sorted(k for k, v in info.items() if v["status"] == "laid out" and v["model"] == v["fitted"])
        if again:
            self.log(f"laid out again on the model the fit chose and the reference's contacts describe, its contacts "
                     f"as found lying off it: {again}")
        refused = {k: v["model"] for k, v in info.items() if v["status"].startswith("refused")}
        if refused:
            self.log(f"electrode models the reference describes that the CT contradicts, fitted models kept: {refused}")
        return det, info

    def tube_leads(self, det, matches, ref, M, counts):
        """Leads whose model spaces contacts closer than the peak search resolves, localised from
        their metal tube (`tubes`). Returns (det, matches, info)."""
        tb = self.cfg["tubes"]
        catalogue = models.load_catalogue(tb["catalogue"])
        by_lead, missing = tubes.lead_models(self.lead_model_names(), catalogue, sorted(set(ref.shaft)))
        if missing:
            self.log(f"tubes: models not in the catalogue, leads left to the peak search: {missing}")
        unres = tubes.unresolved_leads(by_lead, float(self.cfg["shafts"]["pitch_range"][0]))
        if not unres:
            return det, matches, {}
        sampler = tubes.MetalSampler(self.ct_array(), np.loadtxt(self.path("ct_vox_to_t1.txt")), self.threshold())
        depth = self.depth()
        # the reference in the native frame, only to say which tube is which lead
        ref_n = ref.copy()
        if self.cfg["naming"]["frame"] != "native":
            ref_n[["x", "y", "z"]] = naming._apply(np.linalg.inv(M), ref[["x", "y", "z"]].to_numpy(float))
        sid_of = dict(zip(matches.ref_shaft, matches.shaft))
        tube_sids = {sid_of[lead] for lead in unres if lead in sid_of}
        # resolved shafts: explain metal, and calibrate the tip-to-contact-1 offset
        n_det = det[det.kind == "detected"].groupby("shaft").size()
        resolved = [sid for sid in n_det.index[n_det >= 6] if sid not in tube_sids]
        explained = det[det.shaft.isin(resolved)][["x", "y", "z"]].to_numpy(float)
        first_detected = {}
        for sid in resolved:
            g = det[det.shaft == sid].sort_values("slot")
            if g.kind.iloc[0] == "detected":
                first_detected[sid] = g[g.kind == "detected"][["x", "y", "z"]].to_numpy(float)
        measured = tubes.tip_offset_from_resolved(sampler, first_detected)
        seeds, seed_from = {}, {}
        for lead in unres:
            sid = sid_of.get(lead)
            if sid is not None:
                g = det[det.shaft == sid]
                P = g[g.kind == "detected"][["x", "y", "z"]].to_numpy(float)
                P = P if len(P) >= 2 else g[["x", "y", "z"]].to_numpy(float)
                seeds[lead], seed_from[lead] = shafts._line_fit(P), "matched shaft"
        todo = [lead for lead in unres if lead not in seeds]
        if todo:
            comps = tubes.tube_components(sampler, depth, explained)
            found = tubes.assign_components(comps, ref_n, todo)
            seeds.update(found)
            seed_from.update(dict.fromkeys(found, "metal component"))
        # last: the reference lead's own line, the axis then refitted on the metal like any other seed
        for lead in [lead for lead in unres if lead not in seeds]:
            line = tubes.reference_seed(ref_n, lead)
            if line is not None:
                seeds[lead], seed_from[lead] = line, "reference line"
        placed, info, pitch, model_name = {}, {}, {}, {}
        counting = self.cfg["naming"]["reference"] in config.COUNTING_REFERENCES
        for lead, m in sorted(unres.items()):
            if lead not in seeds:
                info[lead] = "no tube found"
                continue
            off = m["contact_length"] / 2 if m.get("contact_length") else measured
            if off is None:
                info[lead] = "no tip offset: give the model a contact_length"
                continue
            R = ref_n[ref_n.shaft == lead].sort_values("num")[["x", "y", "z"]].to_numpy(float)
            # a reference that places every contact numbers the tube from its contact 1 (a plan's samples do not)
            toward = (R[0], R[-1]) if counting and len(R) >= 2 else None
            res = tubes.localise_tube(sampler, depth, *seeds[lead], m, counts.get(lead) or m["n"], off, toward=toward)
            if res is None:
                info[lead] = "tube lost while refitting its axis"
                continue
            if seed_from[lead] == "reference line":
                # held to the test a metal component passes: the axis must still follow the reference lead
                R = ref_n[ref_n.shaft == lead][["x", "y", "z"]].to_numpy(float)
                mean_mm, cos = tubes.axis_to_reference(R, np.asarray(res[1]["tip"]), np.asarray(res[1]["direction"]))
                if mean_mm > 5.0 or cos < 0.9:
                    info[lead] = (f"tube seeded from the reference line strays from it (mean {mean_mm:.1f} mm, "
                                  f"cos {cos:.2f}): not placed")
                    continue
            placed[lead], diag = res
            diag.update(model=m["name"], seed=seed_from[lead],
                        tip_offset_from="model" if m.get("contact_length") else "resolved leads")
            info[lead] = diag
            pitch[lead] = float(np.median(np.diff(m["offsets"])))
            model_name[lead] = m["name"]
        det, matches = tubes.replace_with_tubes(det, matches, placed, pitch, model_name)
        # unnamed shafts lying inside a tube are pieces of it
        named = set(matches.shaft)
        drop = []
        for sid, g in det[~det.shaft.isin(named)].groupby("shaft"):
            X = g[["x", "y", "z"]].to_numpy(float)
            for pts in placed.values():
                c, u = shafts._line_fit(pts)
                if np.median(np.linalg.norm((X - c) - np.outer((X - c) @ u, u), axis=1)) < 1.5:
                    drop.append(sid)
                    break
        det = det[~det.shaft.isin(drop)]
        self.log(f"tubes: {info}" + (f"; dropped unnamed pieces {drop}" if drop else ""))
        against = [lead for lead, d in info.items() if isinstance(d, dict) and d.get("depth_agrees") is False]
        if against:
            self.log(f"tubes numbered from the end of the reference's contact 1, the other end lying deeper: {against}")
        return det, matches, info

    def step_recon_all(self):
        freesurfer.recon_all(self.cfg["images"]["t1"], self.fs_subject, self.subjects_dir, self.fs_home,
                             threads=self.cfg["freesurfer"]["threads"])

    JULICH = "JulichBrain31"            # name of the annotation made from the EBRAINS fsaverage files

    def step_hcp(self):
        d, j = self.cfg["freesurfer"]["hcp_mmp1_annot_dir"], self.cfg["atlases"]["julich_brain"]
        if not d and not j:
            self.log("no hcp_mmp1_annot_dir and no atlases.julich_brain: skipped")
            return
        if d:
            freesurfer.project_fsaverage_annot(self.fs_subject, self.subjects_dir, self.fs_home, d)
        if j:
            annot_dir = labels.julich_fsaverage_to_annot(j, self.path("julich_fsaverage"), self.JULICH)
            freesurfer.project_fsaverage_annot(self.fs_subject, self.subjects_dir, self.fs_home, annot_dir,
                                               annot=self.JULICH)

    def mni_atlases(self):
        a = self.cfg["atlases"]
        out = labels.load_nilearn_atlases(a["nilearn_data"]) if a["nilearn_data"] else {}
        if a["aal3"]:
            out["MNI-AAL3"] = labels.load_aal3(a["aal3"])
        if a["hcp_mmp1_volume"]:
            out["MNI-HCP-MMP1"] = labels.load_hcp_mmp1_volume(a["hcp_mmp1_volume"])
        if a["julich_brain"]:
            out["MNI-Julich-Brain"] = labels.load_julich_mpm(a["julich_brain"])
        return out

    def segmentations(self, lut):
        """The `[segmentations]` of the configuration: column -> (label image, names). A volume that
        is configured but absent stops the step: a column of N/A would pass for 'no nucleus here'."""
        out = {}
        if self.cfg["atlases"]["julich_brain"]:
            out["Julich-Brain-deep"] = labels.julich_deep_in_native(self.cfg["atlases"]["julich_brain"], self.fs_dir,
                                                                    self.path("julich_deep.nii.gz"))
        for col, spec in self.cfg["segmentations"].items():
            vol = spec["volume"].replace(config.FS_DIR, self.fs_dir)
            if not os.path.isfile(vol):
                raise FileNotFoundError(f"segmentations.{col}: {vol} does not exist - make it (it is not a "
                                        "step of this pipeline), then run the anat step again")
            names = labels.read_lut_file(spec["lut"]) if spec.get("lut") else lut
            out[col] = labels.load_segmentation(vol, names)
        return out

    def step_anat(self):
        contacts = pd.read_csv(self.path("contacts.tsv"), sep="\t", keep_default_na=False)
        if self.cfg["naming"]["reference"] != "none":
            # a shaft no lead of the reference matched is an anchor bolt, a screw, a row of bone
            # peaks (UAB ans907: three on the skull base): not a lead to record from. It stays in
            # contacts.tsv and the lead figure, and the QC names it (a lead the plan lacks shows so)
            unnamed = contacts.shaft_name == ""
            if unnamed.any():
                self.log(f"left out of the anatomy file, matched to no lead of the reference: "
                         f"{sorted(contacts[unnamed].name.str.split('_').str[0].unique())}")
                contacts = contacts[~unnamed]
        if self.cfg["surface"]["project"]:
            contacts = self.project_sheets(contacts)
        lut = labels.read_lut(self.fs_home)
        table = anat_table.anatomy_table(contacts, self.fs_dir, lut, self.mni_atlases(),
                                         segmentations=self.segmentations(lut),
                                         julich_annot=self.JULICH if self.cfg["atlases"]["julich_brain"] else None)
        anat_table.write_intranat_csv(table, self.path(f"{self.id}_anat.csv"),
                                      {"Source": "seegma.localisation", "Naming": self.cfg["naming"]["reference"],
                                       "MNI": "MNI152NLin2009cAsym (FreeSurfer 8 SynthMorph)"})
        # The BIDS *_electrodes.tsv are not written any more: they repeated this very table in
        # another shape, and a BIDS dataset gets its own from the anatomy file (preprocessing,
        # step04). One is produced on demand with anat_table.write_bids_electrodes - see docs/localisation/reference.md.

    def project_sheets(self, contacts):
        """`contacts` with each contact of a grid or strip (`surface` and `surface_by_hand` of naming.json)
        moved onto the brain's envelope (`surface.project_to_envelope`) and the distance in `projected_mm`:
        the T1 is taken before the implantation and the brain sinks under a grid, so the metal lies inside the
        T1's cortex. contacts.tsv keeps the metal's positions."""
        info = json.load(open(self.path("naming.json"))) if os.path.exists(self.path("naming.json")) else {}
        sheets = set(info.get("surface", {})) | set(info.get("surface_by_hand", {}))
        sel = contacts.shaft_name.astype(str).isin(sheets).to_numpy()
        if not sel.any():
            return contacts
        sdf, affine = surface.envelope_sdf(nib.load(os.path.join(self.fs_dir, "mri", "aparc+aseg.mgz")))
        moved, dist = surface.project_to_envelope(contacts.loc[sel, ["x", "y", "z"]].to_numpy(float), sdf, affine)
        out = contacts.copy()
        out[["x", "y", "z"]] = out[["x", "y", "z"]].astype(float)
        out.loc[sel, ["x", "y", "z"]] = moved
        out["projected_mm"] = np.where(sel, 0.0, np.nan)
        out.loc[sel, "projected_mm"] = np.round(dist, 2)
        self.log(f"grids and strips labelled at their projection onto the brain's envelope ([surface] project): "
                 f"{int(sel.sum())} contacts, moved a median {np.median(dist):.1f} mm (max {dist.max():.1f})")
        return out

    def step_qc(self):
        qdir = self.path("qc")
        os.makedirs(qdir, exist_ok=True)
        ct, t1 = self.images()
        vox2t1 = np.loadtxt(self.path("ct_vox_to_t1.txt"))
        thr = self.threshold()
        warnings = list(json.load(open(self.path("inputs.json")))["warnings"]) if os.path.exists(
            self.path("inputs.json")) else []
        if self.cfg["naming"]["warning"]:             # written by generate_anatomy_file.py: copies of the reference differ
            warnings.insert(0, f"naming reference: {self.cfg['naming']['warning']}")
        summary = {"seegma": code_version()}
        qc.fig_coregistration(os.path.join(qdir, "coregistration.png"), t1, ct, vox2t1, thr)
        named_info = json.load(open(self.path("naming.json"))) if os.path.exists(self.path("naming.json")) else {}
        if os.path.exists(self.path("contacts.tsv")):
            contacts = pd.read_csv(self.path("contacts.tsv"), sep="\t", keep_default_na=False,
                                   na_values={"shaft_name": [""], "match_mm": [""], "model_fill": [""]})
            ref_native = None
            ref = self.reference()
            if ref is not None:
                M = np.loadtxt(self.path("native_to_reference.txt"))
                ref_native = ref.copy()
                ref_native[["x", "y", "z"]] = nib.affines.apply_affine(np.linalg.inv(M), ref[["x", "y", "z"]].to_numpy())
            qc.fig_leads(os.path.join(qdir, "leads.png"), contacts, t1, ct, vox2t1, thr, ref_native,
                         title=f"{self.id}: each shaft along its axis, through the CT — the metal of the image "
                               "in grey (red outline: the metal threshold), ours (pink x; squares = placed by "
                               "the lead model), reference (cyan rings)")
            # the metal check needs the reference's own contact positions: a registered plan or workbook
            # (frame "other") lands a few mm off, and every lead would be reported
            native = ref is not None and self.cfg["naming"]["frame"] == "native"
            metal = qc.Volume(ct.dataobj, np.linalg.inv(vox2t1)) if native else None
            uneven = {m["name"]: m["offsets"] for path in (self.cfg["shafts"]["models"], self.cfg["tubes"]["catalogue"])
                      if path for m in models.load_catalogue(path) if np.ptp(np.diff(m["offsets"])) > 0.01}
            from_ref = {k for d in (named_info.get("reference_models", {}), named_info.get("implantation_models", {}))
                        for k, v in d.items() if v.get("status") == "laid out" and v.get("source") == "reference"}
            warnings += qc.lead_checks(contacts, ref_native, metal=metal, threshold=thr if native else None,
                                       uneven_models=uneven, from_reference=from_ref)
            warnings += qc.projection_warnings(self.path(f"{self.id}_anat.csv"))
            matches = pd.read_csv(self.path("naming.tsv"), sep="\t")
            summary["spacing_outside_20pct"] = qc.fig_naming(os.path.join(qdir, "naming.png"), matches, contacts)
            if os.path.exists(self.path("naming.json")):
                summary["naming"] = json.load(open(self.path("naming.json")))
                warnings += qc.naming_warnings(summary["naming"], matches if ref is not None else None)
            if freesurfer.recon_all_done(self.subjects_dir, self.fs_subject):
                summary["freesurfer_stats"], w = qc.freesurfer_stats_check(self.fs_dir)
                warnings += w
                pts = contacts[["x", "y", "z"]].to_numpy(float)
                mni_pts = mni.native_to_mni(pts, self.fs_dir)
                qc.fig_glass(os.path.join(qdir, "glass_mni.png"), {self.id: mni_pts}, f"{self.id} (MNI)")
                tissue, w = qc.mni_tissue_check(pts, mni_pts, self.fs_dir, self.fs_home, labels.read_lut(self.fs_home))
                summary["mni_tissue_check"] = tissue
                warnings += w
        # which seegma made each step's output; this page is made now, by this one
        steps = self.step_versions()
        steps["qc"] = dict(seegma=code_version(), finished=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        summary["steps"] = steps
        warnings += qc.step_version_warnings(steps)
        json.dump(dict(summary=summary, warnings=warnings), open(os.path.join(qdir, "summary.json"), "w"),
                  indent=2, default=str)
        qc.write_index(qdir, self.id, summary, warnings)
        self.log(f"QC written to {qdir}/index.html ({len(warnings)} warnings)")

    def step_benchmark(self):
        refp = self.cfg["benchmark"]["reference"]
        if not refp:
            self.log("no benchmark.reference: skipped")
            return
        kind = references.reference_type(refp)
        if kind not in references.BENCHMARK_REFERENCES:
            self.log(f"benchmark.reference is read as {kind!r}, whose positions are not the patient's own "
                     f"({', '.join(references.BENCHMARK_REFERENCES)} are): skipped")
            return
        ref = naming.read_reference(refp, kind)
        # read as step_qc reads it: keep_default_na=False alone leaves an empty match_mm as the
        # string '', and the lead figure asks whether that value is finite
        contacts = pd.read_csv(self.path("contacts.tsv"), sep="\t", keep_default_na=False,
                               na_values={"shaft_name": [""], "match_mm": [""], "model_fill": [""]})
        peaks = pd.read_csv(self.path("peaks.tsv"), sep="\t").to_numpy()
        res, matched = benchmark.score_contacts(contacts, ref)
        res["peaks"] = benchmark.score_peaks(peaks, ref)
        res["seegma"] = code_version()
        json.dump(res, open(self.path("benchmark.json"), "w"), indent=2, default=str)
        matched.to_csv(self.path("benchmark_matched.tsv"), sep="\t", index=False)
        os.makedirs(self.path("qc"), exist_ok=True)
        qc.fig_benchmark(self.path("qc", "benchmark.png"), matched, ref=ref, contacts=contacts,
                         title=f"{self.id} vs reference: recall {res['recall']:.3f}, precision {res['precision']:.3f}, "
                         f"{res['shafts_recovered']}/{res['reference_shafts']} shafts, numbering "
                         f"{res['numbering_exact']:.3f}")
        ct, t1 = self.images()
        qc.fig_benchmark_leads(self.path("qc", "benchmark_leads.png"), contacts, ref, matched, t1, ct,
                               np.loadtxt(self.path("ct_vox_to_t1.txt")), self.threshold(),
                               title=f"{self.id}: our contacts (pink) and the benchmark reference "
                                     f"(cyan rings), each lead resliced through the CT")
        self.log(f"benchmark ({kind}): recall {res['recall']:.3f} precision {res['precision']:.3f} shafts "
                 f"{res['shafts_recovered']}/{res['reference_shafts']}")

    # ------------------------------------------------------------------ driver
    DONE = {"inputs": "inputs.json", "brainmask": "t1_brainmask.nii.gz", "coregister": "ct_vox_to_t1.txt",
            "detect": "peaks.tsv", "shafts": "shafts.tsv", "name": "contacts.tsv", "anat": "{id}_anat.csv",
            "qc": "qc/index.html", "benchmark": "benchmark.json"}

    def is_done(self, step):
        if step == "recon_all":
            return freesurfer.recon_all_done(self.subjects_dir, self.fs_subject)
        if step == "hcp":
            want = ["HCPMMP1"] * bool(self.cfg["freesurfer"]["hcp_mmp1_annot_dir"]) + \
                   [self.JULICH] * bool(self.cfg["atlases"]["julich_brain"])
            return all(os.path.exists(os.path.join(self.fs_dir, "mri", f"{a}+aseg.mgz")) for a in want or ["HCPMMP1"])
        return os.path.exists(self.path(self.DONE[step].format(id=self.id)))

    def run(self, steps=None, force=False, skip=()):
        for step in steps or STEPS:
            if step in skip:
                continue
            if step in ("anat", "hcp") and not freesurfer.recon_all_done(self.subjects_dir, self.fs_subject):
                self.log(f"{step}: waiting for recon-all ({self.fs_dir}); skipped")
                continue
            # qc and benchmark read what the other steps wrote and take seconds: they are always
            # recomputed, so that a figure follows the results it describes without force=True
            if not force and self.is_done(step) and step not in ("qc", "benchmark"):
                self.log(f"{step}: done")
                continue
            self.log(f"{step} ...")
            try:
                getattr(self, f"step_{step}")()
                self.record_step(step)
            finally:
                self._ct = None

    def record_step(self, step):
        """steps.json: `step` was just made by this seegma (`code_version`), at this time. The entries of
        the other steps stay as their runs left them."""
        path = self.path("steps.json")
        steps = json.load(open(path)) if os.path.exists(path) else {}
        steps[step] = dict(seegma=code_version(), finished=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({s: steps[s] for s in STEPS if s in steps}, f, indent=2)
        os.replace(tmp, path)

    def step_versions(self):
        """{step: entry of steps.json, or None for a step whose output is there but no run recorded
        (made before steps.json existed)}, for every step done, in order."""
        path = self.path("steps.json")
        steps = json.load(open(path)) if os.path.exists(path) else {}
        out = {}
        for s in STEPS:
            if s in steps or self.is_done(s):
                out[s] = steps.get(s)
        return out
