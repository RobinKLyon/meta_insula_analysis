"""shafts.py — group CT contact candidates into electrode shafts.

Detection (`detect.py`) finds nearly every contact but also many peaks that are
not contacts: anchor bolts, wire, and several maxima on one saturated contact.
What separates contacts from all of that is geometry the leads impose: contacts
follow the lead at a fixed pitch. Grouping runs in stages, each of which exists
because the one before it failed on a benchmark subject:

1. `seed_shafts` — sequential RANSAC over straight lines whose inliers fall on
   a regular lattice. The pitch is *estimated*, not assumed: DIXI's 3.5 mm is
   measured for Grenoble, but nothing has confirmed Brno's leads. A seed owns
   only the peaks it uses. An earlier version also retired every peak near its
   line, and in patient P2 that handed two of Cp's contacts to Kp, which converges on
   it 2.5 mm away, and left Cp's outer half too few peaks to be found at all.
2. `filter_shafts` — drop lines that never enter the brain (see below).
3. `grow_shafts` — extend each shaft one pitch at a time along its *local*
   direction, so a lead that bends is followed rather than split. A peak held
   by another shaft's end slot goes to whichever shaft predicts it better, and a
   shaft that runs into the end of a collinear, same-pitch shaft absorbs it.
4. `trim_outer` — drop slots at the outer end that the anchor bolt's tip
   produced. Seeds and tracking both appended them: on the benchmark, 108 of
   the 114 detected slots matching no IntrAnat contact lay past a shaft's true
   outer contact (1-2 on 54 shafts, median depth -2.5 mm). A real contact is
   separated from its neighbour by an insulating gap, so the metal
   cross-section dips between them; bolt metal does not. A slot is trimmed
   when the cross-section between it and its inner neighbour never falls below
   0.8 of the smaller of the two, working inward and stopping at the first slot
   that has a dip. An outer slot more than 1.5 pitches from its inner neighbour,
   with no slot between them, goes before the dip is looked at: the dip test
   then samples the missing contacts themselves and finds their gaps (gonl M':
   a bolt maximum 9.6 mm past contact 6 of a 3.5 mm lead was kept as contact 7,
   and the count extended the lead from it, 6 mm too far out).
4b. `drop_faint_tips` — a deep-end peak far dimmer than the lead's contacts is not
   contact 1. A peak needs only to clear the metal threshold, which on a CT clipped at
   3071 lies in the skull (~1250); a blob of skull-base bone one pitch past a lead's tip
   (CT ~1550, its contacts 3071) joined the lattice as contact 1, and every name was one
   off the reference (UAB ans023 ABT, ans018 LTP; ans026 LTP-MEG two off, with the
   interpolated slot between the blob and the tip). Measured as the share of the way from
   the threshold to the median of the lead's other detected contacts that the CT's highest
   value within 1 mm reaches: 0.24 to 0.29 on those three, 0.51 or more on every other
   first slot of 530 shafts with at least 4 detected contacts (31 UAB, Grenoble and Brno
   subjects; 0.4 is the cut). The tips of a CT that is not clipped vary more (down to 0.77
   there). `fill_deep` holds its slots to the same test.
5. `track_in_ct` — past the last peak, add a contact only where the CT still
   shows one: the metal cross-section must dip between the previous contact and
   the new one, and must not be as wide as a bolt. Detection only looks inside a
   dilated brain mask, so contacts in bone have no peak, and in saturated scans
   intensity is flat along the whole lead; the cross-sectional area is not.
   Outer end only: tracking past contact 1 invents a slot 0 and shifts every
   number (it did, in P5 and P2).
5b. `fill_deep` — once a shaft is named and its contact count known, the
   contacts it lacks are looked for past the deep end *before* any go into the
   bolt. Otherwise a lead whose deepest contacts were missed (a crossing lead
   or two fused contacts break the peak lattice there) gets its count filled
   outward, and every name shifts by the number missed: P15 Fp by 3, P16 H by
   6, 10-21 mm by name. A slot is filled only where the CT holds metal centred
   on the lead's own axis, and filling stops at the first empty slot. Tracking
   does not do this: its dip and bolt-width tests stop at exactly those
   crossings and fused pairs. The count is what makes going deep safe, and the
   axis test is what keeps a neighbouring lead's metal from becoming a slot 0.
6. `extend_to_count` — contacts inside the anchor bolt have *no* image evidence:
   the bolt is a wide saturated sleeve with no contact-to-contact modulation
   (P17 T 6-10, P18 Q 8-10). Their positions can only come from the lead
   model, extending the lattice to a known contact count, and are flagged
   `extrapolated`. IntrAnat must do the same, since it places them. The count
   comes from the recording's channel list once a shaft is named, or from a set
   of candidate lead lengths.
7. `finalise` — orient and number from the deep end (`_deep_end`). It runs
   once, after 3: stages 4-6 act on the outer end and must not re-decide it.

Every row carries `kind`: detected | axial | interpolated | tracked | extrapolated
(`axial`: a maximum of the CT along the lead below the metal threshold, `refit_models`).

Orientation. No single cue orients every shaft. On the 108 benchmark shafts,
distance to the brain's centre, depth inside the brain mask, and how much brain
the line crosses past each end each get 103-104 right, failing on shafts whose
two ends are both deep. Depth is wrong only when the ends' depths differ by
<= 8.7 mm, so depth decides at >= 15 mm (chosen on those shafts) and a second
cue decides otherwise.

That second cue was first the anchor bolt as *detected peaks* beyond each end.
It got Grenoble 108/108 and then failed its first independent test: 4 of 9
shafts in Brno patient P6, checked against the workbook's numbering. Brno's CT is
cropped and unsaturated, so no bolt peaks exist past the outer end (peaks are
only sought inside the dilated brain mask), while the densely implanted
midline puts other leads' peaks past the deep end. It is replaced by what the
bolt cue was a proxy for: a lead *ends* at contact 1 but its body continues
through the skull past the outer contact. `_deep_end` measures the fraction of
4-15 mm past each end where the CT cross-section still holds >= 0.3 of the
shaft's own contact area, straight from the CT, with no mask. Alone it gets
Grenoble 108/109 (one tie) and P6 8/9; after the depth rule, 109/109 and
9/9. The peak version remains only as a fallback when no CT is supplied.

A first rule now precedes both: if exactly one end lies outside the brain mask,
that end is the outer one. Across 177 shafts (109 Grenoble, 68 named Brno) no
true deep end was ever outside the brain, and exactly one end was outside for
124 of them. It fixed lead P' of patient P11, whose depth profile is not monotonic (entry
at -5.3 mm, 13 mm mid-shaft, tip back at 7.7 mm near a medial surface), so the
depth difference fell under 15 mm and the continuation cue decided on a thin
margin (0.22 vs 0.30) and got it wrong. Outside-end -> depth -> continuation:
Grenoble 109/109, Brno 68/68, checked against the workbook's numbering.

Filtering. The lattice test alone produced 429 spurious shafts beside 109 real
ones -- four or more roughly regular peaks on bone, bolts and scalp wire inside
the mask's dilation margin. Every real shaft reaches >= 8.4 mm inside the mask
and 424 of the 429 spurious ones never enter it (`min_depth_mm=5`, chosen on
the same subjects, with a wide margin on both sides). Requiring a shaft's pitch
to agree with the subject's other shafts removes the last few, but it is off by
default: it would drop a genuinely different lead model.

A caveat on the benchmark itself: IntrAnat's contacts are exactly collinear on
every shaft (0.0 mm deviation) -- it models a lead as a straight line at fixed
pitch. A lead that really bends therefore scores as an *error* against it
wherever tracking follows the metal.

Nothing here knows a contact's name.
"""

from __future__ import annotations

import numpy as np
import nibabel as nib
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

COLUMNS = ["shaft", "slot", "x", "y", "z", "kind", "interpolated", "n_peaks", "pitch_mm", "peak_ids",
           "model", "model_n", "model_fill"]
# how far `fit_model` stretches an evenly spaced model that may replace an uneven one it chose
STRETCH = tuple(round(0.97 + 0.005 * k, 3) for k in range(13))     # 0.970 to 1.030


# ---------------------------------------------------------------------------
# samplers
# ---------------------------------------------------------------------------

def brain_depth_sampler(mask_img):
    """Signed depth (mm) inside a brain mask, sampled at scanner-mm points:
    positive inside, negative outside."""
    m = np.asarray(mask_img.dataobj) > 0
    z = mask_img.header.get_zooms()[:3]
    depth = ndimage.distance_transform_edt(m, sampling=z) - ndimage.distance_transform_edt(~m, sampling=z)
    inv = np.linalg.inv(mask_img.affine)

    def sample(xyz):
        v = np.rint(nib.affines.apply_affine(inv, np.atleast_2d(xyz))).astype(int)
        v = np.clip(v, 0, np.array(m.shape) - 1)
        return depth[tuple(v.T)]
    return sample


def centre_depth(centre):
    """Depth proxy for synthetic data: closer to `centre` is deeper."""
    c = np.asarray(centre, float)
    return lambda xyz: -np.linalg.norm(np.atleast_2d(xyz) - c, axis=1)


def ct_area_sampler(ct_data, scanner_to_voxel, threshold, radius_mm=3.0, step_mm=0.25):
    """Cross-sectional metal area (mm^2 >= threshold) in the plane through a
    point perpendicular to a direction, from a CT volume."""
    ct = np.asarray(ct_data, np.float32)
    rr = np.arange(-radius_mm, radius_mm + 1e-9, step_mm)
    A, B = np.meshgrid(rr, rr)
    disc = (A ** 2 + B ** 2) <= radius_mm ** 2
    A, B = A[disc], B[disc]

    def area(x, d):
        d = np.asarray(d, float) / np.linalg.norm(d)
        a = np.cross(d, [1.0, 0, 0])
        if np.linalg.norm(a) < 0.1:
            a = np.cross(d, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        pts = np.asarray(x, float) + np.outer(A, a) + np.outer(B, b)
        v = ndimage.map_coordinates(ct, nib.affines.apply_affine(scanner_to_voxel, pts).T,
                                    order=1, mode="constant", cval=0)
        return float((v >= threshold).sum() * step_mm ** 2)
    return area


def ct_offaxis_sampler(ct_data, scanner_to_voxel, threshold, radius_mm=3.0, step_mm=0.25):
    """Distance (mm) from a point to the centroid of the metal in the plane through it
    perpendicular to a direction, within `radius_mm`; inf when there is no metal, or
    when the point itself is not metal. A contact of the lead itself sits on its axis,
    metal at its centre; a neighbour's does not. The second test is the one that
    caught P5's U: a neighbour's metal centred 1.2 mm off the axis, and a CT value of
    475 on the axis itself against that subject's metal threshold of 1698."""
    ct = np.asarray(ct_data, np.float32)
    rr = np.arange(-radius_mm, radius_mm + 1e-9, step_mm)
    A, B = np.meshgrid(rr, rr)
    disc = (A ** 2 + B ** 2) <= radius_mm ** 2
    A, B = A[disc], B[disc]
    centre = int(np.argmin(A ** 2 + B ** 2))

    def offset(x, d):
        d = np.asarray(d, float) / np.linalg.norm(d)
        a = np.cross(d, [1.0, 0, 0])
        if np.linalg.norm(a) < 0.1:
            a = np.cross(d, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        pts = np.asarray(x, float) + np.outer(A, a) + np.outer(B, b)
        v = ndimage.map_coordinates(ct, nib.affines.apply_affine(scanner_to_voxel, pts).T,
                                    order=1, mode="constant", cval=0)
        m = v >= threshold
        if not m[centre]:
            return np.inf
        return float(np.linalg.norm(np.array([A[m].mean(), B[m].mean()])))
    return offset


def ct_peak_sampler(ct_data, scanner_to_voxel, radius_mm=1.0):
    """f(points) -> the CT's highest value within `radius_mm` of each point (scanner mm), NaN outside the
    image: what a contact reaches, wherever the peak search put its centre (`drop_faint_tips`)."""
    vol = np.asarray(ct_data)
    S = np.asarray(scanner_to_voxel, float)
    V = np.linalg.inv(S)[:3, :3]                                    # voxel step -> mm
    r = np.ceil(radius_mm / np.linalg.norm(V, axis=0)).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in r], indexing="ij"), -1).reshape(-1, 3)
    g = g[np.linalg.norm(g @ V.T, axis=1) <= radius_mm]

    def sample(points):
        P = np.atleast_2d(np.asarray(points, float))
        out = np.full(len(P), np.nan)
        for i, v0 in enumerate(np.rint(nib.affines.apply_affine(S, P)).astype(int)):
            v = v0 + g
            ok = np.all((v >= 0) & (v < vol.shape), axis=1)
            if ok.any():
                out[i] = float(vol[tuple(v[ok].T)].max())
        return out
    return sample


def drop_faint_tips(det, value, threshold, min_contrast=0.4, min_keep=4):
    """(det, dropped): `det` without the deep-end slots that are no contact, and {shaft: slots dropped}.

    Slot 1, when `detected`, is dropped if the CT's value there (`value`, a `ct_peak_sampler`) reaches
    less than `min_contrast` of the way from `threshold` (the metal threshold of `detect_peaks`) to the
    median of the shaft's other detected slots, and so is any `interpolated` slot it leaves at the deep
    end; then the new slot 1 is judged the same way. A shaft keeps at least `min_keep` detected slots.
    Expects oriented shafts (`finalise`): slot 1 is the deep end. See the module docstring, 4b.
    """
    out, dropped = [], {}
    for sid, g in det.groupby("shaft", sort=False):
        g = g.sort_values("slot")
        kinds = g.kind.to_numpy()
        seen = np.flatnonzero(kinds == "detected")
        k = 0
        if len(seen) > min_keep:
            vals = value(g[["x", "y", "z"]].to_numpy(float))
            while k < len(g) and kinds[k] == "detected":
                rest = seen[seen > k]
                level = float(np.nanmedian(vals[rest])) - threshold if len(rest) >= min_keep else np.nan
                if not level > 0 or not vals[k] - threshold < min_contrast * level:
                    break
                k += 1
                while k < len(g) and kinds[k] == "interpolated":
                    k += 1
        if k:
            dropped[sid] = k
            g = g.iloc[k:].assign(slot=np.arange(1, len(g) - k + 1))
        out.append(g)
    if not dropped:
        return det, dropped
    return pd.concat(out, ignore_index=True)[COLUMNS], dropped


def ct_axis_sampler(ct_data, scanner_to_voxel, radius_mm=0.75, step_mm=0.25):
    """Mean CT value over a small disc perpendicular to a line, at positions `t` (mm) along it:
    the lead's intensity profile, with no threshold. `profile(c, u, t)`."""
    ct = np.asarray(ct_data, np.float32)
    rr = np.arange(-radius_mm, radius_mm + 1e-9, step_mm)
    A, B = np.meshgrid(rr, rr)
    disc = (A ** 2 + B ** 2) <= radius_mm ** 2
    A, B = A[disc], B[disc]

    def profile(c, u, t):
        u = np.asarray(u, float) / np.linalg.norm(u)
        a = np.cross(u, [1.0, 0, 0])
        if np.linalg.norm(a) < 0.1:
            a = np.cross(u, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        pts = (np.asarray(c, float) + np.outer(t, u))[:, None, :] + A[None, :, None] * a + B[None, :, None] * b
        v = ndimage.map_coordinates(ct, nib.affines.apply_affine(scanner_to_voxel, pts.reshape(-1, 3)).T,
                                    order=1, mode="constant", cval=0)
        return v.reshape(len(t), -1).mean(1)
    return profile


def axial_maxima(profile, c, u, t_nodes, min_prominence=0.3, margin_mm=1.0, step_mm=0.25, span=None):
    """Positions (mm along c + t*u) of the contacts the lead's CT profile shows between and just past
    `t_nodes`, the positions of its contacts seen as peaks (or over `span` = (t_lo, t_hi) when given:
    `lay_out_model` looks as far as its model reaches).

    Contacts a few tenths below the metal threshold leave no peak but still a maximum on the lead's
    axis: the 3 mm cluster of an Ad-Tech RD16R-SP48X in UAB ans906 (LSTG-PI 2-6, 6 500-7 300 in the
    smoothed CT against a threshold of 7 865). Without them only the 20 mm from contact 1 to contact 7
    is seen, which a 14-contact 5 mm lead explains as well. A maximum counts when its prominence is at
    least `min_prominence` of the median profile at the peaks: the plateau of a saturated contact has
    two maxima 0.1-0.15 apart, a contact against its insulating gap 0.8 or more. Its position is the
    centre of its width at half prominence, not its highest sample, which wanders over a plateau."""
    from scipy.signal import find_peaks

    t_nodes = np.sort(np.asarray(t_nodes, float))
    lo, hi = (t_nodes[0] - margin_mm, t_nodes[-1] + margin_mm) if span is None else span
    ts = np.arange(lo, hi + 1e-9, step_mm)
    v = profile(c, u, ts)
    ref = np.median(np.interp(t_nodes, ts, v))
    if not ref > 0:
        return np.empty(0)
    pk, props = find_peaks(v, prominence=min_prominence * ref, width=0, rel_height=0.5)
    centre = (props["left_ips"] + props["right_ips"]) / 2
    return np.interp(centre, np.arange(len(ts)), ts)


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _line_fit(pts):
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def _perp_dist(pts, c, u):
    d = pts - c
    return np.linalg.norm(d - np.outer(d @ u, u), axis=1)


def fit_lattice(t, pitches, tol):
    """Best (pitch, phase) for 1-D positions `t`: most points within `tol` of a
    lattice node. Ties go to the larger pitch, so a half-pitch harmonic that fits
    the same points does not win."""
    best = (-1, 0.0, 0.0)
    for p in pitches:
        ph = np.mod(t, p)
        r = np.abs(np.mod(t[None, :] - ph[:, None] + p / 2, p) - p / 2)
        counts = (r <= tol).sum(1)
        i = int(np.argmax(counts))
        if counts[i] > best[0] or (counts[i] == best[0] and p > best[1]):
            best = (int(counts[i]), float(p), float(ph[i]))
    return best


def fit_model(t, models, tol, n_hint=None, stretch=()):
    """Best electrode model and placement for 1-D positions `t` along a line.

    Returns `(score, positions, model)` — `positions` being the model's contacts in
    `t`'s own coordinate — or None when no model matches at least two positions.
    Every peak is tried against every contact of every model, in both directions,
    which is the whole search: a model has no free parameter but its offset.

    `score` is `(matched, fill)`, compared in that order. `matched` is how many of
    the model's contacts carry a peak, less the peaks lying between its first and
    last contact on none of them; `fill` is the contacts carrying a peak over the
    model's contacts lying within the observed span. Each term undoes one harmonic.
    A model at half the true spacing explains the same peaks, and only its empty
    contacts give it away (fill 0.5 against 1.0): that is what makes 5 mm win over
    2.5 mm, which the pitch search of `fit_lattice` could not do — it scored peaks
    alone. A model at twice the spacing fills every one of its contacts with one
    peak in two, and only the peaks it leaves between them give it away: UAB ans911
    PUL, 16 contacts 3.5 mm apart, came out as two interleaved 7 mm leads. A stray
    peak of another lead costs every model the same.

    Models still tied go to the one with `n_hint` contacts, the count the implantation plan gives
    (ROSA's NElectrodes, typed by hand, so it decides nothing else), then to the shortest.

    With `stretch` (`refit_models` passes `STRETCH`), a model with uneven spacing that wins gets one
    more test: the evenly spaced models, stretched by each factor of `stretch`, replace it when one of
    them carries a peak on more contacts and leaves none of its own empty. A lead's spacing in the CT departs from its data sheet's by up to a few
    percent (FaceDuration, 263 leads: 0.980 to 1.017 of it for 90%) and the error adds up along a
    long lead: UAB ans906 LPOF, 16 contacts 5.13 mm apart, put only 10 of them within `tol` of a
    5 mm model, and went to one with a 3 mm section, which placed a contact where none was. The
    stretch is not offered to every fit: let loose, it fitted longer models to bolt peaks
    (Gre_2025_QZAl Y, an 18-contact lead three contacts out) and swapped one clustered model for
    another (ans906 M); and only the refit asks for it, once a lead is whole with the axial maxima
    of its profile, since a seed lacking its cluster's contacts looks evenly spaced (Gre_2026_QZAf
    M, a 15BM seed lost, and the lead with it).
    """
    ts = np.sort(np.asarray(t, float))
    if len(ts) < 2:
        return None

    def search(cands, factors):
        best = None
        for m in cands:
            for s in factors:
                for sign in (1.0, -1.0):
                    o = sign * s * np.asarray(m["offsets"], float)
                    shifts = (ts[:, None] - o[None, :]).ravel()          # each peak on each contact
                    pos = o[None, :] + shifts[:, None]                   # (S, N)
                    filled = np.searchsorted(ts, pos + tol) > np.searchsorted(ts, pos - tol)
                    covered = ((pos >= ts[0] - tol) & (pos <= ts[-1] + tol)).sum(1)
                    fill = filled.sum(1) / np.maximum(covered, 1)
                    inside = (ts[None, :] >= pos.min(1)[:, None] - tol) & (ts[None, :] <= pos.max(1)[:, None] + tol)
                    on = (np.abs(ts[None, :, None] - pos[:, None, :]) <= tol).any(2)
                    matched = filled.sum(1) - (inside & ~on).sum(1)    # less the peaks it leaves between its contacts
                    k = int(np.lexsort((fill, matched))[-1])             # most matched, then best filled
                    # the last term prefers the shortest lead among models that fit the peaks equally: the
                    # contacts hidden in the bolt are invisible, so nothing here can tell a 10- from a
                    # 12-contact lead of the same spacing, and inventing the extra ones is the worse error
                    score = (int(matched[k]), float(fill[k]), -round(abs(s - 1.0), 4), int(m["n"]) == n_hint,
                             -int(m["n"]))
                    if score[0] >= 2 and (best is None or score > best[0]):
                        best = (score, np.sort(pos[k]), m)
        return best

    even = lambda m: np.ptp(np.diff(np.asarray(m["offsets"], float))) <= 0.01
    best = search(models, (1.0,))
    if best is not None and not even(best[2]) and stretch:
        alt = search([m for m in models if even(m)], stretch)
        if alt is not None and alt[0][0] > best[0][0] and alt[0][1] >= 1.0:
            best = alt
    return (best[0][:2], best[1], best[2]) if best else None


def _longest_run(slots, max_missing):
    """Longest stretch of sorted unique slot indices with gaps <= max_missing."""
    u = np.unique(slots)
    if len(u) == 0:
        return u
    breaks = np.where(np.diff(u) > max_missing + 1)[0]
    runs = np.split(u, breaks + 1)
    return max(runs, key=len)


def _continuation(area, p0, w, ref, window=(4.0, 15.0), step=0.5, frac=0.3):
    """Fraction of the window past p0 (direction w) where the CT still shows lead metal."""
    s = np.arange(window[0], window[1] + 1e-9, step)
    return float(np.mean([area(p0 + si * w, w) >= frac * ref for si in s]))


def _deep_end(a, b, peaks, depth, depth_margin_mm=15.0, bolt_range=(5.0, 80.0), bolt_perp=1.5,
              area=None, nodes=None):
    """True if end `a` (not `b`) is the deep end of the segment a-b. See module docstring.

    With `area` (a `ct_area_sampler`) the second cue is CT continuation past each
    end, referenced to the median area over `nodes` (the shaft's contacts);
    without it, the older peak-based bolt cue."""
    da, db = depth(a)[0], depth(b)[0]
    if (da < 0) != (db < 0):               # a lead's tip is never outside the brain
        return db < 0
    if abs(da - db) >= depth_margin_mm:
        return da > db
    u = (b - a) / np.linalg.norm(b - a)
    if area is not None:
        pts = np.asarray(nodes if nodes is not None else [a, b], float)
        ref = np.median([area(x, u) for x in pts])
        if ref > 0:
            ca, cb = _continuation(area, a, -u, ref), _continuation(area, b, u, ref)
            if ca != cb:
                return ca < cb
        return da >= db

    def beyond(p0, w):
        d = peaks - p0
        t = d @ w
        r = np.linalg.norm(d - np.outer(t, w), axis=1)
        return int(((t > bolt_range[0]) & (t < bolt_range[1]) & (r <= bolt_perp + 0.02 * t)).sum())
    na, nb = beyond(a, -u), beyond(b, u)
    if na != nb:
        return na < nb
    return da >= db


# ---------------------------------------------------------------------------
# internal representation: a shaft is an ordered list of nodes along the lead
# ---------------------------------------------------------------------------

def _node(xyz, kind, peak_ids=()):
    return {"xyz": np.asarray(xyz, float), "kind": kind, "peaks": tuple(int(i) for i in peak_ids)}


def _to_frame(shafts_list):
    rows = []
    for sid, sh in enumerate(shafts_list, start=1):
        for k, nd in enumerate(sh["nodes"], start=1):
            rows.append(dict(shaft=sid, slot=k, x=nd["xyz"][0], y=nd["xyz"][1], z=nd["xyz"][2],
                             kind=nd["kind"], interpolated=nd["kind"] == "interpolated",
                             n_peaks=len(nd["peaks"]), pitch_mm=sh["pitch"],
                             peak_ids=";".join(map(str, nd["peaks"])),
                             model=sh.get("model", ""), model_n=int(sh.get("model_n", 0)),
                             model_fill=float(sh.get("model_fill", float("nan")))))
    return pd.DataFrame(rows, columns=COLUMNS)


def read_shafts(path):
    r"""Read a shaft table written by `to_csv` (shafts.tsv, rejected_seeds.tsv).

    `model` stays a string, empty where no model was fitted, and `model_fill` comes back as a
    number: without a catalogue every one of its cells is empty, and read as text the column
    would be the string '' that `float` refuses.

    >>> import io
    >>> t = read_shafts(io.StringIO("shaft\tmodel\tmodel_fill\n1\t\t\n"))
    >>> t.model[0], float(t.model_fill[0])
    ('', nan)
    """
    return pd.read_csv(path, sep="\t", keep_default_na=False, na_values={"model_fill": [""]})


def _from_frame(det):
    out = []
    for _, g in det.sort_values(["shaft", "slot"]).groupby("shaft", sort=True):
        nodes = []
        for r in g.itertuples():
            ids = [int(i) for i in str(r.peak_ids).split(";") if i not in ("", "nan")]
            nodes.append(_node([r.x, r.y, r.z], r.kind, ids))
        out.append({"nodes": nodes, "pitch": float(g.pitch_mm.iloc[0]),
                    "model": str(g.model.iloc[0]) if "model" in g else "",
                    "model_n": int(g.model_n.iloc[0]) if "model_n" in g else 0,
                    "model_fill": float(g.model_fill.iloc[0]) if "model_fill" in g else float("nan")})
    return out


def _end_direction(nodes, at_end, k=4):
    """Outward unit direction at one end, from the last `k` non-interpolated nodes."""
    seq = nodes if at_end else nodes[::-1]
    real = [n["xyz"] for n in seq if n["kind"] != "interpolated"][-k:]
    if len(real) < 2:
        real = [n["xyz"] for n in seq][-k:]
    real = np.array(real)
    _, u = _line_fit(real)
    if (real[-1] - real[0]) @ u < 0:
        u = -u
    return u


# ---------------------------------------------------------------------------
# 1. seeds
# ---------------------------------------------------------------------------

def seed_shafts(peaks, perp_tol=1.0, lattice_tol=0.7, pitches=np.arange(2.5, 6.01, 0.05),
                min_contacts=4, max_missing=1, pair_range=(2.5, 12.0), max_pairs=6000, seed=0,
                models=None):
    """Sequential RANSAC for regularly spaced collinear contacts. Returns a
    DataFrame in lattice order (not yet oriented; see `finalise`).

    With `models` (a catalogue read by `models.load_catalogue`), each candidate line
    is fitted to the leads that centre actually implants (`fit_model`) instead of to
    a free pitch: the contacts then land where the model says, a lead that is not
    evenly spaced is described at all, and the lead's contact count is known.
    Without it — the default — nothing changes."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(peaks, float)
    alive = np.ones(len(pts), bool)
    out = []
    while alive.sum() >= min_contacts:
        idx = np.flatnonzero(alive)
        P = pts[idx]
        pairs = cKDTree(P).query_pairs(pair_range[1], output_type="ndarray")
        if len(pairs) == 0:
            break
        dd = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1)
        pairs = pairs[dd >= pair_range[0]]
        if len(pairs) > max_pairs:
            pairs = pairs[rng.choice(len(pairs), max_pairs, replace=False)]
        if len(pairs) == 0:
            break
        # cheap pre-score: perpendicular inlier count; lattice only for the top hypotheses
        U = P[pairs[:, 1]] - P[pairs[:, 0]]
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        scores = np.array([(_perp_dist(P, P[a], u) <= perp_tol).sum() for (a, _), u in zip(pairs, U)])
        best = None
        for k in np.argsort(scores)[::-1][:40]:
            a = pairs[k, 0]
            inl = np.flatnonzero(_perp_dist(P, P[a], U[k]) <= perp_tol)
            if len(inl) < min_contacts:
                continue
            c, u = _line_fit(P[inl])                   # refit, then re-collect once
            inl = np.flatnonzero(_perp_dist(P, c, u) <= perp_tol)
            t = (P[inl] - c) @ u
            if models:
                fit = fit_model(t, models, lattice_tol)
                if fit is not None and (best is None or fit[0] > best[0]):
                    best = (fit[0], c, u, fit[1], fit[2], inl)
                continue
            _, p, ph = fit_lattice(t, pitches, lattice_tol)
            slots = np.rint((t - ph) / p).astype(int)
            on = np.abs(t - ph - slots * p) <= lattice_tol
            run = _longest_run(slots[on], max_missing)
            if best is None or len(run) > best[0]:
                best = (len(run), c, u, p, ph, inl, slots, on, run)
        if best is None or (best[0][0] if models else best[0]) < min_contacts:
            break
        if models:
            (_, _), c, u, pos, model, inl = best
            t = (P[inl] - c) @ u
            node_of = np.abs(t[:, None] - pos[None, :]).argmin(1)     # nearest contact of the model
            on = np.abs(t - pos[node_of]) <= lattice_tol
            used = inl[on]
            nodes = []
            for node in range(int(node_of[on].min()), int(node_of[on].max()) + 1):
                m = on & (node_of == node)
                if m.any():
                    nodes.append(_node(P[inl][m].mean(0), "detected", idx[inl[m]]))
                else:
                    nodes.append(_node(c + pos[node] * u, "interpolated"))
            steps = np.diff(pos[int(node_of[on].min()):int(node_of[on].max()) + 1])
            out.append({"nodes": nodes, "pitch": float(np.median(steps)) if len(steps) else float("nan"),
                        "model": model["name"], "model_n": int(model["n"]),
                        "model_fill": float(best[0][1])})
        else:
            _, c, u, p, ph, inl, slots, on, run = best
            used = inl[on & np.isin(slots, run)]
            c, u = _line_fit(P[used])
            t = (P[used] - c) @ u
            _, p, ph = fit_lattice(t, [p], lattice_tol)
            s = np.rint((t - ph) / p).astype(int)
            if len(np.unique(s)) >= 2:                 # grid step -> least squares
                p, ph = np.polyfit(s, t, 1)
            nodes = []
            for node in range(s.min(), s.max() + 1):
                m = s == node
                if m.any():
                    nodes.append(_node(P[used][m].mean(0), "detected", idx[used[m]]))
                else:
                    nodes.append(_node(c + (ph + node * p) * u, "interpolated"))
            out.append({"nodes": nodes, "pitch": float(p)})
        # a saturated contact's extra maxima must not seed a second copy of it,
        # but only peaks *on* a used contact are retired -- not everything near the line
        near_used = cKDTree(P[used]).query(P)[0] <= 1.0
        alive[idx[near_used]] = False
    return _to_frame(out)


# ---------------------------------------------------------------------------
# 2. filter
# ---------------------------------------------------------------------------

def filter_shafts(det, depth, min_depth_mm=5.0, pitch_tol_mm=None, min_slots_for_pitch=8):
    """Drop shafts that never enter the brain; optionally, off-pitch shafts.

    Renumbers the survivors 1..K. The pitch
    reference is the median over surviving shafts with >= `min_slots_for_pitch`
    slots, so it is estimated from the subject, never assumed.
    """
    if det.empty:
        return det.assign(max_depth_mm=[])
    det = det.copy()
    det["depth_mm"] = depth(det[["x", "y", "z"]].to_numpy())
    det["max_depth_mm"] = det.groupby("shaft").depth_mm.transform("max")
    det = det[det.max_depth_mm >= min_depth_mm].copy()
    if pitch_tol_mm is not None and not det.empty:
        per = det.groupby("shaft").agg(n=("slot", "size"), pitch=("pitch_mm", "first"))
        ref = per[per.n >= min_slots_for_pitch].pitch.median()
        if np.isfinite(ref):
            keep = per.index[(per.pitch - ref).abs() <= pitch_tol_mm]
            det = det[det.shaft.isin(keep)].copy()
    det["shaft"] = pd.factorize(det["shaft"], sort=True)[0] + 1
    return det.drop(columns=["depth_mm", "max_depth_mm"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. grow along peaks
# ---------------------------------------------------------------------------

def grow_shafts(det, peaks, radius_mm=1.5, max_angle_deg=25.0, merge_pitch_tol=0.25,
                max_missing=1, max_rounds=10, strip_gap=True):
    """Extend shafts end by end along their local direction, with competition
    for contested peaks and merging of collinear segments.

    A shaft that loses its end peak to another loses with it the interpolated slots that led to that
    peak (`strip_gap`): they bridged a gap to a contact that was the other lead's, and left at the end
    of the shaft, the deep one when it is that end, such a slot is numbered as its contact 1 and shifts
    every name by one. `strip_gap=False` leaves them, as before 2026-11-10."""
    pts = np.asarray(peaks, float)
    sh = _from_frame(det)
    tree = cKDTree(pts)
    cos_max = np.cos(np.deg2rad(max_angle_deg))

    def owners():
        own = {}
        for si, s in enumerate(sh):
            if s is None:
                continue
            last = len(s["nodes"]) - 1
            for ni, nd in enumerate(s["nodes"]):
                for pid in nd["peaks"]:
                    own[pid] = (si, ni, ni in (0, last))
        return own

    def prediction_error(si, at_end, pid):
        """How far shaft si's remaining nodes predict its own end node from `pid`."""
        nodes = sh[si]["nodes"]
        rest = nodes[:-1] if at_end else nodes[1:]
        if len(rest) < 2:
            return np.inf
        u = _end_direction(rest, at_end)
        q = (rest[-1] if at_end else rest[0])["xyz"] + sh[si]["pitch"] * u
        return float(np.linalg.norm(pts[pid] - q))

    changed, rounds = True, 0
    while changed and rounds < max_rounds:
        changed, rounds = False, rounds + 1
        for si in range(len(sh)):
            for at_end in (True, False):
                while sh[si] is not None:
                    s = sh[si]
                    nodes, p = s["nodes"], s["pitch"]
                    u = _end_direction(nodes, at_end)
                    last = (nodes[-1] if at_end else nodes[0])["xyz"]
                    own = owners()
                    took = False
                    for step in range(1, max_missing + 2):
                        q = last + step * p * u
                        cands = [c for c in tree.query_ball_point(q, radius_mm)
                                 if own.get(c, (None,))[0] != si]
                        cands = [c for c in cands
                                 if ((pts[c] - last) @ u) / (np.linalg.norm(pts[c] - last) + 1e-9) >= cos_max]
                        cands.sort(key=lambda c: np.linalg.norm(pts[c] - q))
                        for c in cands:
                            d_ours = float(np.linalg.norm(pts[c] - q))
                            gap = [_node(last + k * p * u, "interpolated") for k in range(1, step)]
                            if c in own:
                                oi, oni, is_end = own[c]
                                if not is_end:
                                    continue
                                o = sh[oi]
                                o_at_end = oni == len(o["nodes"]) - 1
                                # merge: we ran into the end of a collinear, same-pitch shaft
                                o_dir_in = -_end_direction(o["nodes"], o_at_end)
                                if (len(o["nodes"]) >= 2 and u @ o_dir_in >= cos_max
                                        and abs(o["pitch"] - p) <= merge_pitch_tol):
                                    tail = o["nodes"][::-1] if o_at_end else o["nodes"]
                                    s["pitch"] = float(np.average([p, o["pitch"]],
                                                                  weights=[len(nodes), len(o["nodes"])]))
                                    s["nodes"] = (nodes + gap + tail) if at_end else (tail[::-1] + gap[::-1] + nodes)
                                    sh[oi] = None
                                    took = True
                                    break
                                if d_ours >= prediction_error(oi, o_at_end, c):
                                    continue
                                stolen = o["nodes"].pop(-1 if o_at_end else 0)
                                while (strip_gap and o["nodes"]
                                       and o["nodes"][-1 if o_at_end else 0]["kind"] == "interpolated"):
                                    o["nodes"].pop(-1 if o_at_end else 0)
                                if not o["nodes"]:
                                    sh[oi] = None
                                ids = stolen["peaks"]
                            else:
                                # absorb unowned maxima lying on the same contact
                                ids = (c,) + tuple(e for e in tree.query_ball_point(pts[c], 1.0)
                                                   if e not in own and e != c)
                            new = _node(pts[list(ids)].mean(0), "detected", ids)
                            s["nodes"] = (nodes + gap + [new]) if at_end else ([new] + gap[::-1] + nodes)
                            took = True
                            break
                        if took:
                            break
                    if not took:
                        break
                    changed = True
    sh = [s for s in sh if s is not None and sum(n["kind"] == "detected" for n in s["nodes"]) >= 2]
    return _to_frame(sh)


# ---------------------------------------------------------------------------
# 4. track in the CT past the last peak
# ---------------------------------------------------------------------------

def _dip(area, a, b, u):
    """Minimum cross-section between a and b relative to the smaller end."""
    mid = min(area(a + f * (b - a), u) for f in (0.4, 0.5, 0.6))
    return mid / max(min(area(a, u), area(b, u)), 1e-6)


def trim_outer(det, area, dip_max=0.8, min_keep=4, max_gap=1.5):
    """Drop outer-end slots with no gap dip to their inner neighbour (bolt tip), and outer slots
    more than `max_gap` pitches past it, which no contact of the lead can be (`grow_shafts` fills a
    missed contact with an interpolated slot, so only a bolt maximum taken in by the seed is left
    that far out). Expects oriented shafts (`finalise`): the last node is the outer end."""
    sh = _from_frame(det)
    for s in sh:
        nodes = s["nodes"]
        u = _end_direction(nodes, True, k=len(nodes))
        while len(nodes) > min_keep:
            if nodes[-1]["kind"] == "interpolated":
                nodes.pop()
                continue
            inner = nodes[-2]["xyz"]
            if np.linalg.norm(nodes[-1]["xyz"] - inner) > max_gap * s["pitch"]:
                nodes.pop()
                continue
            if _dip(area, inner, nodes[-1]["xyz"], u) > dip_max:
                nodes.pop()
            else:
                break
    return _to_frame(sh)


def track_in_ct(det, area, dip_ratio=0.7, bolt_ratio=2.0, min_ratio=0.3, refine_mm=0.8,
                max_steps=6, ends=("outer",)):
    """Add contacts beyond each end while the CT cross-section still shows the
    contact/gap modulation of a lead and not the flat width of a bolt.

    `area(x, d)` is `ct_area_sampler`. The reference area is the shaft's own
    median over its detected nodes, so no absolute scale is assumed. With the
    default `ends=("outer",)` the input must be oriented (`finalise`).
    """
    sh = _from_frame(det)
    for s in sh:
        p = s["pitch"]
        u_all = _end_direction(s["nodes"], True, k=len(s["nodes"]))
        ref = np.median([area(n["xyz"], u_all) for n in s["nodes"] if n["kind"] == "detected"] or [0.0])
        if ref <= 0:
            continue
        for at_end in [{"outer": True, "deep": False}[e] for e in ends]:
            for _ in range(max_steps):
                nodes = s["nodes"]
                u = _end_direction(nodes, at_end)
                last = (nodes[-1] if at_end else nodes[0])["xyz"]
                offs = np.arange(-refine_mm, refine_mm + 1e-9, 0.1)
                areas = np.array([area(last + (p + o) * u, u) for o in offs])
                # a contact's cross-section is a plateau: take its centre, not its first sample
                a_q = areas.max()
                top = offs[areas >= 0.9 * a_q] if a_q > 0 else offs[[len(offs) // 2]]
                q = last + (p + top.mean()) * u
                if not (min_ratio * ref <= a_q <= bolt_ratio * ref
                        and _dip(area, last, q, u) <= dip_ratio):
                    break
                new = _node(q, "tracked")
                s["nodes"] = nodes + [new] if at_end else [new] + nodes
    return _to_frame(sh)


def fill_deep(det, counts, area, offaxis=None, depth=None, min_ratio=0.5, max_offaxis_mm=1.2,
              refine_mm=0.8, value=None, threshold=None, min_contrast=0.4, elsewhere=None):
    """Fill slots past each shaft's deep end, up to its contact count, where the CT holds its metal.

    `counts` maps shaft id -> contact count (only named shafts have one); a shaft
    already at its count is left alone. Each step tries one pitch past the
    current deep end, within +-`refine_mm`, and takes the offset where the metal
    cross-section is largest. The slot is filled when that area is at least
    `min_ratio` of the shaft's median contact area, the metal is centred within
    `max_offaxis_mm` of the axis with metal on the axis itself (`ct_offaxis_sampler`)
    and, with `depth`, the
    point is inside the brain. There is deliberately no upper bound on the area
    and no dip test: two fused contacts or a crossing lead are still contacts.
    The first slot that fails ends the shaft; what is left of the count goes to
    `extend_to_count`, into the bolt.

    The budget is the count minus the contacts actually seen (detected or
    interpolated), not minus every slot: P15 Fp reached this step with a tracked
    slot in the bone past its true last contact, which left room for 2 of its 3
    missing deep contacts. A shaft left longer than its count is cut back from the
    outer end by `extend_to_count`.

    Chosen on 18 Grenoble subjects (284 named leads) against IntrAnat: 19 of the
    26 deep contacts missed are recovered and no slot is invented. The metal of
    every correct slot lay within 1.05 mm of the axis and that of every invented
    one (a neighbour's contact, found on 4 leads without the axis test) at 1.38 mm
    or more, so the 1.2 mm threshold sits in a narrow, in-sample gap.

    With `value` (a `ct_peak_sampler`) and `threshold`, a slot must also be as bright as `drop_faint_tips`
    asks of a deep contact: it would otherwise put back the blob of bone that function took off the lead.

    With `elsewhere(point, shaft) -> bool` (`naming.belongs_elsewhere`), a slot the reference gives to
    another lead ends the shaft: two leads aimed at each other, the metal one pitch past one's tip is the
    other's tip, on the axis (UAB ans024 RMC took LMC's contact 1, 1.1 mm away; ans026 ROP took RTPO's).

    Shaft ids are kept. Expects oriented shafts (`finalise`): slot 1 is the deep end.
    """
    out = []
    for sid, g in det.groupby("shaft", sort=True):
        target = counts.get(sid)
        g = g.sort_values("slot")
        # the budget counts only contacts seen in the CT (and the gaps between them): an outer slot
        # added by tracking can be the bolt tip, and extend_to_count cuts any excess from that end
        seen = int(g.kind.isin(["detected", "axial", "interpolated"]).sum())
        if not target or target <= seen:
            out.append(g)
            continue
        s = _from_frame(g)[0]
        p = s["pitch"]
        u_all = _end_direction(s["nodes"], True, k=len(s["nodes"]))
        ref = np.median([area(n["xyz"], u_all) for n in s["nodes"] if n["kind"] == "detected"] or [0.0])
        bright = None
        if value is not None and threshold is not None:
            lit = [n["xyz"] for n in s["nodes"] if n["kind"] == "detected"]
            bright = float(np.nanmedian(value(np.array(lit)))) - threshold if lit else np.nan
        offs = np.arange(-refine_mm, refine_mm + 1e-9, 0.1)
        for _ in range(target - seen):
            if ref <= 0:
                break
            u = _end_direction(s["nodes"], False)             # pointing past the deep end
            last = s["nodes"][0]["xyz"]
            areas = np.array([area(last + (p + o) * u, u) for o in offs])
            if areas.max() < min_ratio * ref:
                break
            q = last + (p + offs[areas >= 0.9 * areas.max()].mean()) * u
            if offaxis is not None and offaxis(q, u) > max_offaxis_mm:
                break
            if depth is not None and depth(q[None])[0] <= 0:
                break
            if bright is not None and bright > 0 and value(q[None])[0] - threshold < min_contrast * bright:
                break
            if elsewhere is not None and elsewhere(q, sid):
                break
            s["nodes"] = [_node(q, "tracked")] + s["nodes"]
        out.append(_to_frame([s]).assign(shaft=sid))
    if not out:
        return det
    return pd.concat(out, ignore_index=True)[COLUMNS]


def drop_duplicate_shafts(det, named, tol_mm=1.0):
    """(det, dropped): `det` without the shafts not in `named` whose every contact lies within `tol_mm`
    of a contact of a named shaft, and the ids of those dropped.

    `fill_deep` extends a named lead past its deep end onto the metal of the CT; when the deepest
    contacts had already been grouped into a short shaft of their own, that shaft is the same contacts
    a second time. patient P16: H's four deepest contacts were filled on its axis and also
    kept as shaft unnamed16, 0.1-0.3 mm away, which the QC then reported as a separate lead. A shaft
    only partly made of a named lead's contacts is kept: its other contacts may be real.

    >>> import pandas as pd
    >>> rows = [dict(shaft=1, slot=k, x=3.5 * k, y=0.0, z=0.0) for k in range(1, 9)]
    >>> rows += [dict(shaft=2, slot=k, x=3.5 * k + 0.2, y=0.1, z=0.0) for k in range(1, 4)]
    >>> rows += [dict(shaft=3, slot=k, x=3.5 * k, y=20.0, z=0.0) for k in range(1, 4)]
    >>> out, dropped = drop_duplicate_shafts(pd.DataFrame(rows), named={1})
    >>> dropped, sorted(out.shaft.unique().tolist())
    ([2], [1, 3])
    """
    from scipy.spatial import cKDTree

    named = set(named)
    is_named = det.shaft.isin(named)
    if not is_named.any() or is_named.all():
        return det, []
    tree = cKDTree(det.loc[is_named, ["x", "y", "z"]].to_numpy(float))
    dropped = []
    for sid, g in det[~is_named].groupby("shaft", sort=True):
        dist, _ = tree.query(g[["x", "y", "z"]].to_numpy(float))
        if (dist <= tol_mm).all():
            dropped.append(int(sid))
    return det[~det.shaft.isin(dropped)], dropped


# ---------------------------------------------------------------------------
# 5. extrapolate into the bolt to a contact count
# ---------------------------------------------------------------------------

def model_steps(xyz, model, k, tol=0.6):
    """The `k` distances (mm) from a shaft's last slot to the slots added past it, read on its electrode
    model, or None when the model does not describe the shaft's own spacing.

    `xyz` holds the shaft's slots in order, slot 1 (the deep end) first. The model is laid along them
    tip first, its contact 1 on slot 1 or further in, where the distances between its contacts are
    closest to the distances between the slots (mean difference, at most `tol` mm; among placements that
    fit alike, slot 1 on contact 1: the slot number is the contact number). The distances that follow
    are the model's next ones, and its last one repeated past its last contact, which is where the
    `external` candidates of a whole lead go.

    The model is never laid the other way round, its contact 1 towards the bolt, although `fit_model`
    may have fitted it so: a lead's cluster of closer contacts is at its tip. Six leads of UAB ans907,
    ans914, ans915 and ans916, spaced 5 mm with one or three short steps near the skull, had been
    fitted as an RD16R-SP47X turned round; reading the distances on it put their contacts in the bolt
    3 mm apart, where the pitch has them 5 mm apart. Such a lead gets None, and the pitch.

    >>> xyz = np.c_[np.r_[0, 3, 6, 9, 14, 19.], np.zeros(6), np.zeros(6)]        # 4 contacts 3 mm apart, then 5 mm
    >>> model = {"offsets": np.r_[0, 3, 6, 9, 14, 19, 24, 29.]}
    >>> model_steps(xyz, model, 3), model_steps(xyz[:3], model, 2), model_steps(xyz * 2, model, 2)
    ([5.0, 5.0, 5.0], [3.0, 5.0], None)
    >>> model_steps(xyz[3:], model, 2), model_steps(xyz[::-1], model, 2)       # the 5 mm part alone; turned round
    ([5.0, 5.0], None)
    """
    seen = np.linalg.norm(np.diff(np.asarray(xyz, float), axis=0), axis=1)
    g = np.diff(np.asarray(model["offsets"], float))
    if len(seen) == 0 or len(g) == 0:
        return None
    best = None
    for j in range(max(len(g) - len(seen), 0) + 1):
        n = min(len(seen), len(g) - j)
        err = float(np.abs(seen[:n] - g[j:j + n]).mean())
        key = (round(err / 0.25), j != 0, err)
        if err <= tol and (best is None or key < best[0]):
            best = (key, j)
    if best is None:
        return None
    after = g[best[1] + len(seen):]
    return [float(after[i]) if i < len(after) else float(g[-1]) for i in range(k)]


def extend_to_count(det, counts, kind="extrapolated", models=None):
    """Extend each shaft's *outer* end along its lattice to a contact count.

    With `models` (a catalogue), a shaft whose model is in it and is not evenly spaced is extended by
    that model's own distances (`model_steps`), not by the shaft's `pitch_mm`, which is the median
    spacing of the contacts seen: an Ad-Tech RD16R-SP49X (8 contacts 3 mm apart, then 8 at 5 mm) seen
    up to contact 14 has a median of 3 mm, and its contacts 15 and 16 went 2 and 4 mm short; a Dixi
    D08-15CM seen up to contact 10 had its third group 9.5 mm short. An evenly spaced model, a model
    that does not fit the shaft's spacing, or no `models` (the behaviour before 2026-11-10): the pitch.
    So is a model whose contact count is not the lead's: the count asked for when the contacts added are
    the lead's own (`extrapolated`), the slots it has when they are candidates past its end. A reference
    that counts 18 contacts on a lead fitted as a 15-contact D08-15BM says the model is not that lead's
    (GRE_2023_QZAm Z), and its distances would only move the contacts it cannot place.


    Expects shafts oriented by `finalise` *before* trimming and tracking, and does
    not re-orient: the orientation rule was validated on the grown shafts' ends,
    and re-deciding it after trimming moved those ends flipped a benchmark shaft.
    `counts` maps shaft id -> contact count, or is a callable
    (contacts found -> target) such as `next_lead_length`. `kind` marks the nodes
    added ("external" for contacts that may or may not exist, see
    `naming.apply_names`).

    A known count (a mapping, e.g. from the recording's channel list) also cuts
    a shaft that is too long from its outer end: trimming misses some bolt tips
    (20 of 109 benchmark shafts kept 1-3 extra slots). A callable only extends,
    since rounding a length guess down would cut real contacts.
    """
    sh = _from_frame(det)
    uneven = {m["name"]: m for m in models or [] if np.ptp(np.diff(np.asarray(m["offsets"], float))) > 0.01}
    for sid, s in enumerate(sh, start=1):
        n = len(s["nodes"])
        target = counts(n) if callable(counts) else counts.get(sid)
        if target is None:
            continue
        if target < n and not callable(counts):
            del s["nodes"][target:]
            continue
        if target <= n:
            continue
        u = _end_direction(s["nodes"], True)           # oriented: the last node is outer
        last = s["nodes"][-1]["xyz"]
        steps = None
        model = uneven.get(s.get("model", ""))
        if model is not None and int(model["n"]) != (target if kind == "extrapolated" else n):
            model = None                               # the lead's count contradicts the model
        if model is not None:
            steps = model_steps([nd["xyz"] for nd in s["nodes"]], model, target - n)
        if steps is None:
            steps = [s["pitch"]] * (target - n)
        for t in np.cumsum(steps):
            s["nodes"].append(_node(last + t * u, kind))
    return _to_frame(sh)


def _place_model(g, seen, c, u, t, extra, pos, model, tol):
    """Shaft `g`'s slots laid out on a fitted model, or None when a contact seen (`seen`, at `t` along
    c + t*u) falls on none of the model's contacts (the model would then contradict the CT, and the
    shaft is left as it is). A model contact keeps the slot seen there, else gets the axial maximum
    there (`axial`), else the model's own position (`interpolated`), from the first contact seen to
    the last."""
    obs = np.r_[t, extra]
    near = np.abs(obs[:, None] - pos[None, :])
    if not (near[:len(t)].min(1) <= tol).all():
        return None
    hit = near.min(0) <= tol
    js = np.flatnonzero(hit)
    rows = []
    for j in range(js.min(), js.max() + 1):
        i = int(near[:, j].argmin())
        if hit[j] and i < len(t):
            r = seen.iloc[i].to_dict()
        else:
            x = c + (obs[i] if hit[j] else pos[j]) * u
            r = dict(x=x[0], y=x[1], z=x[2], kind="axial" if hit[j] else "interpolated", n_peaks=0, peak_ids="")
        rows.append(r)
    out = pd.DataFrame(rows).assign(shaft=g.shaft.iloc[0], model=model["name"], model_n=int(model["n"]))
    out["slot"] = np.arange(1, len(out) + 1)
    out["interpolated"] = out.kind == "interpolated"
    out["pitch_mm"] = float(np.median(np.diff(pos[js.min():js.max() + 1])))
    return out


def refit_models(det, models, tol=0.7, min_fill=0.8, profile=None, hints=None):
    """Choose each shaft's model again, once its bolt tip has been trimmed and the CT tracked.

    The fit uses the contacts seen in the CT (`detected`, `axial`, `tracked`) and, with `profile`
    (`ct_axis_sampler`), the maxima of the lead's axial profile the peak search missed
    (`axial_maxima`): the spacing between them is what tells the models apart. An `interpolated` slot
    is NOT used: it is where the earlier fit put a contact, and counted as one it voted for the model
    that placed it (ans906 LSTG-PI: a 14-contact 5 mm lead filled 14/14, over the true 3 mm cluster).
    `hints` maps shaft id -> the contact count of its plan (`fit_model`'s `n_hint`).

    When the chosen model uses an axial maximum, or is not the model the shaft had, its slots are laid
    out again on the model (`_place_model`): the contacts seen stay where they are, the slots between
    them move to the model's positions.

    Two passes. The first fits every shaft to the whole catalogue. The second takes the shafts the
    catalogue fits POORLY - fewer than `min_fill` of the chosen model's contacts on a peak - and tries
    again with only the models the rest of the subject fitted well: a centre implants a handful of
    references in one patient, so a lead that fits nothing well is more likely one of those than an
    exotic reference that happens to explain its noise. The new fit is kept only if it explains the
    shaft better. This is the elimination a reader does by eye when one lead comes out odd while
    eleven others agree.

    Seeding picks a model from the peaks it has, which at that point still include the anchor bolt's
    own maxima: a 10-contact lead with two bolt peaks past its end is offered a 12-contact model, and
    the count would then place two contacts that do not exist. Re-fitting the trimmed shaft is how the
    count gets to describe the lead rather than the bolt.
    """
    if not models or not len(det):
        return det
    hints = hints or {}

    def observed(g):
        g = g.sort_values("slot")
        seen = g[g.kind.isin(["detected", "axial", "tracked"])]
        seen = seen if len(seen) >= 2 else g
        P = seen[["x", "y", "z"]].to_numpy(float)
        if len(P) < 2:
            return None
        c, u = _line_fit(P)
        if (P[-1] - P[0]) @ u < 0:                           # t grows with the slot number
            u = -u
        t = (P - c) @ u
        extra = axial_maxima(profile, c, u, t) if profile is not None else np.empty(0)
        if len(extra):
            # a tracked slot counts when the profile has a maximum there: tracking also steps into
            # the bolt, a flat sleeve without one (ans910 LAH: a 13th slot 5 mm past contact 12,
            # which made the lead a 14-contact model)
            tracked = (seen.kind == "tracked").to_numpy()
            off = np.abs(t[:, None] - extra[None, :]).min(1) > tol
            seen, t = seen[~(tracked & off)], t[~(tracked & off)]
            extra = extra[np.abs(extra[:, None] - t[None, :]).min(1) > 1.5]
        return c, u, t, extra, seen

    def best(sid, catalogue):
        if obs[sid] is None:
            return None
        _, _, t, extra, _ = obs[sid]
        return fit_model(np.r_[t, extra], catalogue, tol, hints.get(sid), stretch=STRETCH)

    groups = dict(tuple(det.groupby("shaft")))
    obs = {sid: observed(g) for sid, g in groups.items()}
    fits = {sid: f for sid in groups if (f := best(sid, models)) is not None}
    repertoire = [m for m in models if any(f[2]["name"] == m["name"] and f[0][1] >= min_fill
                                           for f in fits.values())]
    if repertoire and len(repertoire) < len(models):
        for sid, fit in list(fits.items()):
            if fit[0][1] >= min_fill:
                continue
            again = best(sid, repertoire)
            if again is not None and again[0] > fit[0]:      # (contacts matched, then fill)
                fits[sid] = again

    out = []
    for sid, g in groups.items():
        g = g.sort_values("slot").copy()
        if sid not in fits:
            out.append(g)
            continue
        (_, fill), pos, model = fits[sid]
        c, u, t, extra, seen = obs[sid]
        uses_extra = len(extra) and (np.abs(extra[:, None] - pos[None, :]).min(1) <= tol).any()
        placed = None
        if uses_extra or model["name"] != str(g.model.iloc[0]):
            placed = _place_model(g, seen, c, u, t, extra, pos, model, tol)
        if placed is not None:
            g = placed
        g["model"], g["model_n"], g["model_fill"] = model["name"], int(model["n"]), float(fill)
        out.append(g)
    return pd.concat(out, ignore_index=True)[COLUMNS]


def same_spacing(offsets_a, offsets_b, tol=0.2):
    """True when two models are evenly spaced at the same pitch (within `tol` mm), whatever their
    contact counts: the shorter is the longer cut short, and nothing but the count tells them apart.

    >>> same_spacing([0, 3.5, 7], [0, 3.5, 7, 10.5]), same_spacing([0, 4, 8, 40], [0, 4, 8, 12])
    (True, False)
    """
    a, b = np.diff(np.asarray(offsets_a, float)), np.diff(np.asarray(offsets_b, float))
    if len(a) == 0 or len(b) == 0:
        return False
    return bool(np.ptp(a) <= tol and np.ptp(b) <= tol and abs(a.mean() - b.mean()) <= tol)


def reference_model_fit(t_ref, models, scales=(1.0,), n=None):
    """[(error, scale, model)] for the models of `models` with as many contacts as `t_ref` (where a
    reference puts a lead's contacts along its axis, in contact order), best first: the largest distance,
    in mm, between the model's offsets times `scale` and the reference's distances from its contact 1, at
    the best of `scales`. A scale stands for what a registered reference keeps of its own frame's size
    (UAB's VERA tables, carried into the native frame: 0.98 to 1.055 over 265 leads it matches).

    With `n`, `t_ref` is the reference's first contacts of a lead of `n`: the models of `n` contacts are
    compared on their first `len(t_ref)` (`pipeline.reference_models` leaves out the ones inside the bolt).

    >>> cat = [{"name": "c", "offsets": [0, 3, 6, 11], "n": 4}, {"name": "e", "offsets": [0, 5, 10, 15], "n": 4}]
    >>> fit = reference_model_fit([0, 3.1, 6.2, 11.3], cat, scales=np.arange(0.94, 1.0601, 0.005))
    >>> [(m["name"], round(e, 2)) for e, _, m in fit]
    [('c', 0.03), ('e', 3.2)]
    >>> [(m["name"], round(e, 2)) for e, _, m in reference_model_fit([0, 3.1, 6.2], cat, n=4)]
    [('c', 0.2), ('e', 3.8)]
    """
    t = np.asarray(t_ref, float)
    off = np.abs(t - t[0])
    n = len(off) if n is None else int(n)
    out = []
    for m in models or []:
        if int(m["n"]) != n or len(off) > n:
            continue
        o = np.asarray(m["offsets"], float)[:len(off)]
        err, scale = min((float(np.abs(o * sc - off).max()), float(sc)) for sc in scales)
        out.append((err, scale, m))
    return sorted(out, key=lambda e: e[0])


def model_from_reference(t_ref, models, tol=0.5):
    """The model of `models` whose contacts reproduce a reference's own contacts of one lead, or None.

    `t_ref` is where the reference puts the lead's contacts along its axis, in contact order. A model
    qualifies with as many contacts, and offsets within `tol` mm everywhere of the reference's distances
    from its contact 1; the closest wins. IntrAnat places a lead's contacts on the model it was told, so
    its export reproduces that model exactly, whatever the implantation file says (Gre_2025_QZAd V and V':
    an MM08-06B51D12 in the export, a D08-15AM in the file). `tol` stays under the gap between neighbouring
    data sheets (MM08-09A33D08 at 3.9 mm against a reference spaced 4.0 mm drifts 0.8 mm over nine
    contacts).

    >>> cat = [{"name": "B51", "offsets": np.array([0, 4, 8, 40, 44, 48.]), "n": 6},
    ...        {"name": "A33", "offsets": np.arange(6) * 3.9, "n": 6}]
    >>> model_from_reference([10, 14.1, 18, 50, 54, 58.2], cat)["name"], model_from_reference(np.arange(6) * 4.2, cat)
    ('B51', None)
    """
    t = np.asarray(t_ref, float)
    off = np.abs(t - t[0])
    best = None
    for m in models or []:
        if int(m["n"]) != len(off):
            continue
        err = float(np.abs(np.asarray(m["offsets"], float) - off).max())
        if err <= tol and (best is None or err < best[0]):
            best = (err, m)
    return None if best is None else best[1]


def lay_out_model(g, model, profile=None, tol=1.0, t_ref1=None, margin_mm=2.0, snap_mm=1.2, starts=()):
    """Shaft `g` laid out on `model`, the lead's known reference (from the implantation file), with
    contact 1 where the model explains most of the metal along the shaft's axis.

    Returns `(frame, dropped, note)`: the shaft's new slots in `COLUMNS`, the number of contacts
    seen in the CT that lie on no contact of the model and are dropped, and a line for the log; or
    None when the model contradicts the CT: a contact seen deeper than its contact 1, or two farther out
    than its last, which means the lead is not that model (the implantation sheet is typed by hand). A
    single one past the last contact is the lead's end or its bolt, and is dropped: Gre_2026_QZAe F' and
    Gre_2025_QZAd B and B' (MM08-06B40D12) each show one 1-5 mm past contact 6, and were refused for it.

    Why a model has to be given rather than fitted: a Dixi MM08-06B lead (3 contacts, a gap of 16 to
    32 mm, 3 contacts) shows a row of weaker blobs along its body between the two triplets, at the
    contact spacing. `fit_model` explains the tip triplet and those blobs with a 9-contact model of
    that spacing, and the lead's contacts 4-6 end up on the body, 12-28 mm from the second triplet,
    which is left as an unnamed shaft (Gre_2025_QZAd V', Gre_2026_QZAa B and C, Gre_2026_QZAe G').
    With the model known, only its offset along the axis is free, and the second triplet is where
    the CT shows metal 16-32 mm on.

    The axis is the line through the contacts seen (`detected`, `axial`, `tracked`), oriented with
    the slots (1 deep). The candidates for a contact are those, plus the maxima of the CT's axial
    profile (`axial_maxima`, with `profile`) over the model's reach on both sides: a lead whose tip
    contacts were grouped into another shaft, or whose outer contacts sit in the bone below the
    peak threshold, is still placed whole. Contact 1 goes to the candidate from which the model's
    contacts fall on most candidates; among equals, the one nearest `t_ref1` (the reference's own
    contact 1 along the axis, the reference deciding numbering and nothing else) or, without it, the
    deepest. The model is then moved and scaled (within 5 %) to the candidates its contacts fall on, by least
    squares. A model contact then keeps the slot seen within `snap_mm` of it (a lead's spacing
    jitters by up to a millimetre around the data sheet's, and a contact seen in the CT is where the
    contact is), else takes the axial maximum there (`axial`), else the model's own position
    (`interpolated`). `pitch_mm` is the median spacing of the model; `model_fill` is left N/A, the
    model being given rather than fitted (the QC's poor-fit check is about fitted ones).

    `starts` (positions along the axis) are tried for contact 1 as well, scored on the candidates like the
    others: a lead whose deepest contact the CT does not show as a peak (UAB ans028 06_LOpMegI, its contact
    1 3.4 mm deeper than its deepest peak) is laid out from the reference's contact 1 when that explains
    more of the metal (`pipeline.reference_models`).
    """
    g = g.sort_values("slot")
    seen = g[g.kind.isin(["detected", "axial", "tracked"])]
    seen = seen if len(seen) >= 2 else g
    P = seen[["x", "y", "z"]].to_numpy(float)
    if len(P) < 2:
        return None
    c, u = _line_fit(P)
    if (P[-1] - P[0]) @ u < 0:
        u = -u
    t = (P - c) @ u
    offsets = np.asarray(model["offsets"], float)
    reach = offsets[-1] + margin_mm
    extra = np.empty(0)
    if profile is not None:
        extra = axial_maxima(profile, c, u, t, span=(t.min() - reach, t.max() + reach))
        extra = extra[np.abs(extra[:, None] - t[None, :]).min(1) > tol]
    cand = np.sort(np.r_[t, extra])
    best = None
    for t0 in np.r_[cand, np.asarray(starts, float)]:
        pos = t0 + offsets
        hits = int((np.abs(cand[:, None] - pos[None, :]).min(0) <= tol).sum())
        tie = -abs(t0 - t_ref1) if t_ref1 is not None else -t0
        if best is None or (hits, tie) > best[:2]:
            best = (hits, tie, t0)
    if best is None or best[0] < 2:
        return None
    pos = best[2] + offsets
    # the model where its matched contacts say, not hung from contact 1: least squares on them, the scale within 5 %
    # of the one given (UAB ans024 RAI-ANT: laid out at the 1.03 of VERA's worst contact, where the CT's beads run
    # 5.45-5.5 mm apart, contacts 7 and 8 fell 1.2-1.5 mm off their beads and became interpolated)
    d = np.abs(cand[:, None] - pos[None, :])
    on = d.min(0) <= tol
    if on.sum() >= 3:
        (a, s), *_ = np.linalg.lstsq(np.c_[np.ones(on.sum()), offsets[on]], cand[d.argmin(0)][on], rcond=None)
        if 0.95 <= s <= 1.05:
            pos = a + s * offsets
    detected = t[(seen.kind == "detected").to_numpy()] if "kind" in seen else t
    if len(detected) and (detected.min() < pos[0] - tol or (detected > pos[-1] + tol).sum() > 1):
        return None
    past = int((t > pos[-1] + tol).sum())
    on_contact = np.abs(t[:, None] - pos[None, :]).min(1) <= snap_mm
    rows = []
    for j, pj in enumerate(pos):
        d_seen = np.abs(t - pj)
        d_extra = np.abs(extra - pj) if len(extra) else np.empty(0)
        if len(d_seen) and d_seen.min() <= snap_mm:
            r = seen.iloc[int(d_seen.argmin())].to_dict()
        elif len(d_extra) and d_extra.min() <= tol:
            x = c + extra[int(d_extra.argmin())] * u
            r = dict(x=x[0], y=x[1], z=x[2], kind="axial", n_peaks=0, peak_ids="")
        else:
            x = c + pj * u
            r = dict(x=x[0], y=x[1], z=x[2], kind="interpolated", n_peaks=0, peak_ids="")
        rows.append(r)
    out = pd.DataFrame(rows)
    out["shaft"], out["slot"] = int(g.shaft.iloc[0]), np.arange(1, len(out) + 1)
    out["interpolated"] = out.kind == "interpolated"
    out["pitch_mm"] = float(np.median(np.diff(offsets)))
    out["model"], out["model_n"] = model["name"], int(model["n"])
    out["model_fill"] = np.nan
    dropped = int((~on_contact).sum())
    placed = int((out.kind == "interpolated").sum())
    note = (f"{model['name']}: {len(out) - placed} of {len(out)} contacts on metal"
            + (f", {dropped - past} seen between its contacts dropped" if dropped - past else "")
            + (f", {past} seen past its last contact dropped" if past else ""))
    return out[COLUMNS], dropped, note


def next_lead_length(lengths):
    """Counts rule for `extend_to_count`: the smallest available lead length
    that is >= the contacts already found."""
    lengths = sorted(lengths)

    def rule(n):
        bigger = [L for L in lengths if L >= n]
        return bigger[0] if bigger else None
    return rule


# ---------------------------------------------------------------------------
# 6. orient and number
# ---------------------------------------------------------------------------

def finalise(det, peaks, depth, depth_margin_mm=15.0, area=None):
    """Orient every shaft so slot 1 is the deep end, and renumber slots.
    Pass `area` whenever a CT is available (see `_deep_end`)."""
    pts = np.asarray(peaks, float)
    sh = _from_frame(det)
    for s in sh:
        a, b = s["nodes"][0]["xyz"], s["nodes"][-1]["xyz"]
        nodes = [n["xyz"] for n in s["nodes"] if n["kind"] == "detected"]
        if len(s["nodes"]) >= 2 and not _deep_end(a, b, pts, depth, depth_margin_mm,
                                                   area=area, nodes=nodes):
            s["nodes"] = s["nodes"][::-1]
    return _to_frame(sh)


def group_shafts(peaks, depth, depth_margin_mm=15.0, **seed_kw):
    """Straight-line seeds only, oriented. The full pipeline is `localise_shafts`."""
    return finalise(seed_shafts(peaks, **seed_kw), peaks, depth, depth_margin_mm)


def localise_shafts(peaks, depth, area=None, counts=None, min_depth_mm=5.0, pitch_tol_mm=None,
                    grow=True, trim=True, track=True, depth_margin_mm=15.0, **seed_kw):
    """seed -> filter -> grow -> orient -> trim bolt tip -> track in CT -> extend to count.

    `trim` and `track` need `area`; without it they are skipped."""
    det = seed_shafts(peaks, **seed_kw)
    det = filter_shafts(det, depth, min_depth_mm=min_depth_mm, pitch_tol_mm=pitch_tol_mm)
    if grow:
        det = grow_shafts(det, peaks)
    det = finalise(det, peaks, depth, depth_margin_mm, area=area)
    if area is not None and trim:
        det = trim_outer(det, area)
    if area is not None and track:
        det = track_in_ct(det, area)
    if counts is not None:
        det = extend_to_count(det, counts)
    return det
