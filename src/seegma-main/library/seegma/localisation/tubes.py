"""tubes.py — leads whose contacts the CT cannot separate, localised from their metal tube.

Peak detection needs an insulating gap between contacts that the CT resolves. A
lead whose contacts sit closer than that — Alcis 2069-EPC-18E-20 in Grenoble patient P4,
18 contacts about 2 mm apart — shows as one continuous tube of saturated metal: no
peaks for `shafts.seed_shafts` to find (P4's Y was never found at all), or three
stray maxima that a lattice fits at twice the true pitch and then extrapolates
through the skull (P4's X and Z).

What the CT does show is where the tube is and where it ends. So for a lead whose
electrode model spaces its contacts closer than the smallest pitch the peak search
is asked to resolve (`[shafts] pitch_range`), the pipeline does not look for
contacts at all:

1. **Axis.** Metal voxels in or near the brain (depth > -5 mm) near a seed line, refitted by principal axis at shrinking
   radii (3, 2, 1.5, 1.2 mm), so the axis follows the metal and not the seed. The
   seed is the shaft already matched to that lead when there is one (its few peaks
   give a poor line, but one inside the tube); otherwise a straight, thin connected
   component of metal that no resolved shaft explains, assigned to the lead the way
   naming assigns shafts, by distance to the reference lead; otherwise the reference
   lead's own line (Gre_2026_QZAk' L': short, half outside the brain, its contacts
   partly separated, so its metal in the brain is blobs of a few mm, no component). The
   reference only says *which* tube is the lead; every position comes from the CT, and
   an axis seeded from the reference that ends up away from it (`axis_to_reference`)
   is refused.
2. **Orientation.** The run of metal along the axis is followed both ways, across gaps
   shorter than the model's centre-to-centre distance (the CT may separate contacts in
   part). With a reference that places every contact, the tip is the end on the side of the
   reference's contact 1; otherwise the end that leaves the brain (the lead body going to the
   bolt) is outer. Depth along such a lead need not be monotonic — P4's Z rises from 21 mm at
   its tip to 32 mm mid-lead — so the depth of the two ends of the contact region is not used,
   and on GRE_2023_VILj X (44 mm of metal) the ends of the run gave the wrong one.
3. **Tip.** From the deep end, the first point where the cross-section reaches half
   the tube's contact-level area (the median over its deep 10 mm).
4. **Contacts.** Contact 1's centre lies `tip_offset_mm` inward of the tip, then the
   model's centre-to-centre distances, for as many contacts as the count gives
   (recording or reference) or else the model's. The tip offset is the model's half
   contact length when the catalogue gives one; otherwise it is measured on the same
   CT, as the median distance from the tip edge to detected contact 1 over the
   subject's resolved leads.

The end of the active part is visible too (the lead body past the last contact is
thinner), and on P4 it measures 2.08-2.09 mm per contact. It is not used to set the
spacing: blur and neighbouring metal at the outer end made it read 42 mm instead of
~36 on P4's X. The spacing comes from the model.

Every contact placed here has `kind = "tube"`: its position along the lead is the
model's, anchored on the tip the CT shows.
"""

from __future__ import annotations

import json

import numpy as np
import nibabel as nib
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from . import shafts as _shafts

STEP_MM = 0.1


def read_implantation(path):
    """Lead name -> electrode model name, from an IntrAnat `.elecimplant` (JSON with
    `electrodes: [{name, model, ...}]`). Names are returned as IntrAnat wrote them; lookups
    are case-insensitive (`lead_models`)."""
    if not path:
        return {}
    with open(path) as f:
        data = json.load(f)
    return {str(e["name"]): str(e["model"]) for e in data.get("electrodes", []) if e.get("name") and e.get("model")}


def lead_model_names(implantation="", models=None):
    """Lead name -> electrode model name: the IntrAnat `.elecimplant` (`read_implantation`), and over it
    `models`, the table `[tubes] models` of the subject's TOML. The table gives the model of a lead that no
    implantation file names, or names wrongly: GRE_2023_FERj and GRE_2023_VILj have no `.elecimplant`, and
    their 2 mm leads went unplaced. A lead of the table replaces the file's lead of the same `lead_key`.

    >>> lead_model_names("", {"K": "Alcis-2069-EPC-18E-20", "F'": "D08-15AM"})
    {'K': 'Alcis-2069-EPC-18E-20', "F'": 'D08-15AM'}
    """
    out = read_implantation(implantation)
    given = {str(k): str(v) for k, v in (models or {}).items()}
    keys = {lead_key(k) for k in given}
    out = {k: v for k, v in out.items() if lead_key(k) not in keys}
    out.update(given)
    return out


def lead_key(name):
    """A lead's name as `lead_models` compares it: lower case, a prime written `p`. IntrAnat
    writes F' in its `.elecimplant` and Fp in its CSV export (Gre_2026_QZAk), so neither side
    can be taken as it is.

    >>> from seegma.localisation.tubes import lead_key
    >>> lead_key("F'"), lead_key("Fp"), lead_key("Et'")
    ('fp', 'fp', 'etp')
    """
    return str(name).lower().replace("'", "p")


def model_key(name):
    """A model name as the catalogues compare it: lower case, `_` read as `-`.

    >>> model_key("Dixi_MM08-09A33D08")
    'dixi-mm08-09a33d08'
    """
    return str(name).strip().lower().replace("_", "-")


def catalogue_model(name, catalogue):
    """The catalogue model an implantation file's model name designates, or None. IntrAnat writes
    the maker in front (`Dixi-D08-15AM`, `Dixi_MM08-09A33D08`) where the catalogue says `D08-15AM`:
    the name matches when equal, or when it ends with the catalogue's name after a `-`.

    >>> cat = [{"name": "D08-15AM"}, {"name": "Alcis-2069-EPC-18E-20"}]
    >>> [catalogue_model(n, cat) for n in ("Dixi-D08-15AM", "d08-15am", "Alcis-2069-EPC-18E-20", "D08-15")]
    [{'name': 'D08-15AM'}, {'name': 'D08-15AM'}, {'name': 'Alcis-2069-EPC-18E-20'}, None]
    """
    key = model_key(name)
    for m in catalogue:
        k = model_key(m["name"])
        if key == k or key.endswith("-" + k):
            return m
    return None


def lead_models(implantation, catalogue, leads):
    """Reference lead name -> catalogue model, for the leads whose model is known.
    Matching is case-insensitive and reads a prime as `p` on both sides (`lead_key`): F' in
    the implantation names Fp in the reference, and the other way round; a model name is read
    with or without its maker in front (`catalogue_model`)."""
    imp = {lead_key(k): v for k, v in implantation.items()}
    out, missing = {}, set()
    for lead in leads:
        model = imp.get(lead_key(lead))
        if model is None:
            continue
        found = catalogue_model(model, catalogue)
        if found is not None:
            out[lead] = found
        else:
            missing.add(model)
    return out, sorted(missing)


def unresolved_leads(models_by_lead, min_pitch_mm):
    """The leads whose model puts two contacts closer than the peak search resolves."""
    return {lead: m for lead, m in models_by_lead.items()
            if len(m["offsets"]) > 1 and float(np.diff(m["offsets"]).min()) < min_pitch_mm}


class MetalSampler:
    """CT metal as points in T1 scanner mm, with the samplers the tube fit needs."""

    def __init__(self, ct_data, vox_to_t1, threshold):
        self.vol = np.asarray(ct_data, np.float32)
        self.M = np.asarray(vox_to_t1, float)
        self.threshold = float(threshold)
        ijk = np.argwhere(self.vol >= self.threshold)
        self.ijk = ijk
        self.xyz = nib.affines.apply_affine(self.M, ijk)
        self.area = _shafts.ct_area_sampler(self.vol, np.linalg.inv(self.M), self.threshold)

    def profile(self, c, u, half_len=80.0):
        t = np.arange(-half_len, half_len + 1e-9, STEP_MM)
        return t, np.array([self.area(c + ti * u, u) for ti in t])


def refit_axis(metal_xyz, c, u, radii=(3.0, 2.0, 1.5, 1.2), half_len=45.0):
    """Principal axis of the metal within shrinking radii of a line. Returns (c, u) or None."""
    c, u = np.asarray(c, float), np.asarray(u, float) / np.linalg.norm(u)
    tree_pts = metal_xyz
    for r in radii:
        t = (tree_pts - c) @ u
        perp = np.linalg.norm((tree_pts - c) - np.outer(t, u), axis=1)
        sel = tree_pts[(perp < r) & (np.abs(t) < half_len)]
        if len(sel) < 20:
            return None
        c = sel.mean(0)
        _, _, vt = np.linalg.svd(sel - c, full_matrices=False)
        u = vt[0] if vt[0] @ u > 0 else -vt[0]
    return c, u


def metal_run(t, a, i0, frac=0.3, bridge_mm=0.0):
    """Indices [lo, hi] of the contiguous run of metal through index i0. A gap of `bridge_mm`
    or less does not end the run: on a CT of 0.8 mm slices, contacts 2 mm apart are partly
    separated, and a run ending at the first such gap put the tip a whole number of contacts
    too far out (Gre_2026_QZAk: G' by 2, F' by 13).

    >>> import numpy as np
    >>> from seegma.localisation.tubes import metal_run
    >>> t = np.arange(0, 6, 0.1)
    >>> a = np.where((t % 2.0) < 1.5, 3.0, 0.0)       # 1.5 mm of metal, 0.5 mm of gap
    >>> metal_run(t, a, 45), metal_run(t, a, 45, bridge_mm=0.6)
    ((40, 54), (0, 54))
    """
    pos = a[a > 0]
    if not len(pos) or a[i0] <= 0:
        return None
    on = a > frac * np.median(pos)
    if bridge_mm > 0:
        k = int(round(bridge_mm / STEP_MM))
        idx = np.flatnonzero(on)
        for j0, j1 in zip(idx[:-1], idx[1:]):
            if 1 < j1 - j0 <= k + 1:
                on[j0:j1] = True
    if not on[i0]:
        return None
    lo = hi = i0
    while lo > 0 and on[lo - 1]:
        lo -= 1
    while hi < len(a) - 1 and on[hi + 1]:
        hi += 1
    return lo, hi


def tip_along(t, a, lo, hi, deep_first, level_mm=10.0, frac=0.5):
    """Tip position (t) at the deep end of the run lo..hi, and the contact-level area."""
    idx = np.arange(lo, hi + 1)
    if not deep_first:
        idx = idx[::-1]
    n = max(1, int(round(level_mm / STEP_MM)))
    level = float(np.median(a[idx[:n]]))
    k = int(np.argmax(a[idx] >= frac * level))
    return float(t[idx[k]]), level


def orient_and_tip(sampler, depth, c, u, half_len=80.0, bridge_mm=0.0, toward=None, min_sep_mm=5.0):
    """(tip xyz, outward unit vector, run length mm, contact level, orientation) for the tube through c.

    Outer is the end of the metal run that lies further outside the brain. Gaps of `bridge_mm`
    or less stay inside the run (`metal_run`).

    `toward`, (contact 1, last contact) of a reference that places every contact: the tip is then the end
    of the run on contact 1's side, when the two lie at least `min_sep_mm` apart along the axis. Depth
    cannot always tell: GRE_2023_VILj X, 44 mm of metal, was numbered from its outer end, every contact
    18 mm (median) from IntrAnat's of the same number, 0.57 mm when numbered from the reference's
    contact 1. `orientation` says which cue decided ("reference" or "depth") and whether depth agreed
    (None when it alone decided)."""
    t, a = sampler.profile(c, u, half_len)
    i0 = int(np.argmin(np.abs(t)))
    # start from the strongest point near the centre, in case the centre falls on a gap
    near = np.where(np.abs(t) <= 3.0)[0]
    i0 = int(near[np.argmax(a[near])])
    run = metal_run(t, a, i0, bridge_mm=bridge_mm)
    if run is None:
        return None
    lo, hi = run
    p_lo, p_hi = c + t[lo] * u, c + t[hi] * u
    d_lo, d_hi = depth(np.vstack([p_lo, p_hi]))
    deep_is_lo = by_depth = bool(d_lo >= d_hi)
    orientation = dict(oriented_by="depth", depth_agrees=None)
    if toward is not None:
        t1, tn = (np.asarray(toward, float) - c) @ u
        if abs(tn - t1) >= min_sep_mm:
            deep_is_lo = bool(t1 < tn)
            orientation = dict(oriented_by="reference", depth_agrees=deep_is_lo == by_depth)
    tip_t, level = tip_along(t, a, lo, hi, deep_first=deep_is_lo)
    out = u if deep_is_lo else -u
    return c + tip_t * u, out, float(t[hi] - t[lo]), level, orientation


def tube_components(sampler, depth, explained_xyz, exclude_mm=2.5, min_len_mm=15.0, max_width_mm=1.5,
                    min_volume_mm3=15.0):
    """Straight, thin connected components of in-brain metal that no resolved shaft explains.
    Returns [(centre, unit direction, length)]."""
    xyz, ijk = sampler.xyz, sampler.ijk
    keep = depth(xyz) > 0
    if len(explained_xyz):
        keep &= cKDTree(explained_xyz).query(xyz)[0] > exclude_mm
    ijk, xyz = ijk[keep], xyz[keep]
    if not len(ijk):
        return []
    vol = np.zeros(sampler.vol.shape, np.uint8)
    vol[tuple(ijk.T)] = 1
    lab, n = ndimage.label(vol, structure=np.ones((3, 3, 3)))
    labels = lab[tuple(ijk.T)]
    vox_mm3 = abs(np.linalg.det(sampler.M[:3, :3]))
    out = []
    for k in range(1, n + 1):
        p = xyz[labels == k]
        if len(p) * vox_mm3 < min_volume_mm3:
            continue
        c = p.mean(0)
        _, sv, vt = np.linalg.svd(p - c, full_matrices=False)
        t = (p - c) @ vt[0]
        if t.max() - t.min() < min_len_mm or sv[1] / np.sqrt(len(p)) > max_width_mm:
            continue
        out.append((c, vt[0], float(t.max() - t.min())))
    return out


def tip_offset_from_resolved(sampler, contacts_by_lead, min_detected=6):
    """Median distance from the tube tip edge to detected contact 1, over resolved leads.

    `contacts_by_lead`: lead -> (N, 3) contacts ordered from contact 1, all detected."""
    offs = []
    for P in contacts_by_lead.values():
        if len(P) < min_detected:
            continue
        c, u = _shafts._line_fit(P)
        if (P[-1] - P[0]) @ u < 0:
            u = -u                                             # u points outward
        t, a = sampler.profile(P[0], u, 12.0)
        i0 = int(np.argmin(np.abs(t)))
        run = metal_run(t, a, i0)
        if run is None:
            continue
        lo, _ = run
        # the level is contact 1's own cross-section: a resolved lead has gaps past it
        tip_t, _ = tip_along(t, a, lo, len(t) - 1, deep_first=True, level_mm=1.5)
        offs.append(-tip_t)                                    # contact 1 lies this far outward of the tip
    return float(np.median(offs)) if offs else None


def localise_tube(sampler, depth, seed_c, seed_u, model, count, tip_offset_mm, toward=None):
    """Contacts of one unresolved lead: [(xyz)], plus a diagnostics dict; None when no tube is found.
    `toward`: the reference's contact 1 and last contact, which orient the tube (`orient_and_tip`)."""
    # bolts, skull and wire outside the brain would pull the axis: fit on metal in or near the brain
    metal = sampler.xyz[depth(sampler.xyz) > -5.0]
    ax = refit_axis(metal, seed_c, seed_u)
    if ax is None:
        return None
    c, u = ax
    offsets = np.asarray(model["offsets"], float)
    # the metal between two contacts is never missing for longer than their centre-to-centre distance
    bridge = float(np.diff(offsets).max()) if len(offsets) > 1 else 0.0
    ot = orient_and_tip(sampler, depth, c, u, bridge_mm=bridge, toward=toward)
    if ot is None:
        return None
    tip, out, run_len, level, orientation = ot
    n = int(count) if count else len(offsets)
    if n > len(offsets):
        step = float(np.diff(offsets)[-1]) if len(offsets) > 1 else 0.0
        offsets = np.concatenate([offsets, offsets[-1] + step * np.arange(1, n - len(offsets) + 1)])
    pts = tip + (tip_offset_mm + offsets[:n])[:, None] * out
    return pts, dict(run_mm=round(run_len, 1), level_mm2=round(level, 2), tip=np.round(tip, 2).tolist(),
                     direction=np.round(out, 4).tolist(), tip_offset_mm=round(tip_offset_mm, 2), **orientation)


def axis_to_reference(R, c, u):
    """(mean distance of the reference contacts R to the line c + t u, |cos| between the line and
    R's own axis): how well an axis follows a reference lead.

    >>> import numpy as np
    >>> from seegma.localisation.tubes import axis_to_reference
    >>> R = np.array([[0., 0, 0], [2, 0, 0], [4, 0, 0]])
    >>> mean_mm, cos = axis_to_reference(R, np.array([0., 1, 0]), np.array([-1., 0, 0]))
    >>> round(float(mean_mm), 3), round(float(cos), 3)
    (1.0, 1.0)
    """
    _, ru = _shafts._line_fit(R)
    u = np.asarray(u, float) / np.linalg.norm(u)
    return np.linalg.norm((R - c) - np.outer((R - c) @ u, u), axis=1).mean(), abs(ru @ u)


def reference_seed(ref, lead):
    """(c, u), the line of the reference lead, or None when it has fewer than two contacts: the seed
    of a lead no matched shaft and no metal component gives one to."""
    R = ref[ref.shaft == lead][["x", "y", "z"]].to_numpy(float)
    return _shafts._line_fit(R) if len(R) >= 2 else None


def assign_components(components, ref, leads, max_mean_mm=5.0, min_cos=0.9):
    """Lead -> component (c, u) for unmatched unresolved leads, by the reference lead's mean
    distance to the component axis (the naming criterion). One component per lead, closest first."""
    cand = []
    for lead in leads:
        R = ref[ref.shaft == lead][["x", "y", "z"]].to_numpy(float)
        if len(R) < 2:
            continue
        for j, (c, u, _) in enumerate(components):
            d, cos = axis_to_reference(R, c, u)
            if d <= max_mean_mm and cos >= min_cos:
                cand.append((d, lead, j))
    out, used = {}, set()
    for d, lead, j in sorted(cand):
        if lead in out or j in used:
            continue
        out[lead] = components[j][:2]
        used.add(j)
    return out


def replace_with_tubes(det, matches, tube_contacts, pitch_by_lead, model_by_lead):
    """det rows for the tube leads replaced by their tube contacts (kind "tube"); a lead without
    a matched shaft gets a new shaft id and a matches row. Returns (det, matches)."""
    det = det.copy()
    matches = matches.copy()
    next_id = int(det.shaft.max()) + 1 if len(det) else 1
    by_ref = dict(zip(matches.ref_shaft, matches.shaft))
    rows = []
    for lead, pts in tube_contacts.items():
        sid = by_ref.get(lead)
        if sid is None:
            sid = next_id
            next_id += 1
            matches = pd.concat([matches, pd.DataFrame([dict(shaft=sid, ref_shaft=lead, mean_mm=np.nan, cos=np.nan,
                                                            same_direction=True, match_pass=4)])],
                                ignore_index=True)
        det = det[det.shaft != sid]
        for k, p in enumerate(pts, start=1):
            rows.append(dict(shaft=sid, slot=k, x=p[0], y=p[1], z=p[2], kind="tube", interpolated=False,
                             n_peaks=0, pitch_mm=pitch_by_lead[lead], peak_ids="",
                             model=model_by_lead[lead], model_n=len(pts)))
    if rows:
        det = pd.concat([det, pd.DataFrame(rows)], ignore_index=True)[_shafts.COLUMNS]
    return det.sort_values(["shaft", "slot"]).reset_index(drop=True), matches
