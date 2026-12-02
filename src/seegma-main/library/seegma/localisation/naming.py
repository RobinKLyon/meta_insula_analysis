"""naming.py — give detected shafts their clinical names from a reference layout.

Geometry cannot name a shaft. A name has to come from something that already
knows which lead is "B'": a *reference* table of named contact positions. What
counts as a reference differs by site, and so does the frame it is in:

====================  ======================================  ==================
reader                source                                  frame
====================  ======================================  ==================
``read_intranat``     IntrAnat `<sub>_anat.csv`               native (T1 scanner)
``read_preproc_anat`` create_anatomy_file_from_vera.py `<sub>_anat.csv` native (T1 scanner)
``read_brno_workbook``Brno `SEEG - kontakty - sab.xls`        roughly native,
                                                              template-scaled
``read_uab_mapping``  UAB `03_electrode_mapping_MNI_*.csv`    MNI
``read_contact_table``any CSV/TSV: contact, x, y, z           declared by user
``read_rosa``         ROSA plan (VERA `Import_ROSA_File`)     ROSA planning
====================  ======================================  ==================

When the reference is in the native frame, detected shafts are matched to it
directly (`register=False`). Otherwise it is *registered* to the detected shafts
first, because a layout that is right up to a global affine is exactly what
naming needs and no more:

1. a global similarity (reflections allowed, scale bounded to 0.8-1.3) from a
   search over the 48 signed axis permutations, refined by trimmed ICP between
   detected and reference contacts, scored symmetrically. Unbounded, the scale
   collapsed on one Brno subject until every point sat near every other, which
   scored a perfect 1.0 and named 1 shaft of 11;
2. shafts matched one-to-one (Hungarian) on mean contact-to-segment distance plus
   a direction term;
3. an affine refit on matched shafts, then 2-3 repeated;
4. `second_pass`: leftovers, only when mutual and unambiguous (`match_pass=2`);
5. `rescue_filtered`: depth-filtered seeds an otherwise unmatched reference shaft
   vouches for (`match_pass=3`) — superficial leads the Grenoble-tuned depth
   filter drops;
6. `complete_from_reference`: an unnamed shaft that carries the contacts of two
   unmatched reference leads (two leads aimed at each other across the midline,
   grown as one lattice) is split between them (`match_pass=4`), and an unnamed
   piece the reference places on a named lead is joined to it (a lead detached
   past missed contacts, or seen in two pieces).

On Brno (six subjects, workbook reference): 70 of 74 workbook shafts named,
numbering direction agreeing with the workbook on all 70. Deliberately left
unnamed: two names on one trajectory (B/Bm, plausibly macro contacts and a
microwire bundle) and a reference shaft with no metal under it.

Nothing here moves a detected contact: the reference decides names, direction
checks and counts, never positions.
"""

from __future__ import annotations

import itertools
import os
import re
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

_NAME_RE = re.compile(r"^(?P<shaft>.*?)(?P<num>\d+)$")
_INTRANAT_RE = re.compile(r"^(?P<shaft>.+?)(?P<num>\d{2})$")    # IntrAnat: the contact number on two digits
MAX_CONTACTS = 24       # no depth lead has more (Dixi and Alcis stop at 18, Ad-Tech at 16): a reference count
                        # above it is a contact name read wrong, not a lead


def _similarity(A, B, allow_reflection=True):
    """s, R, t minimising |s R A + t - B| (Umeyama)."""
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
    D = np.eye(3)
    if not allow_reflection and np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / A0.var(0).sum()
    return s, R, mb - s * R @ ma


def _apply(M, X):
    return X @ M[:3, :3].T + M[:3, 3]


def _mat(s, R, t):
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    return M


def _icp_similarity(D, R_pts, M0, iters=40, trim=0.8, scale_bounds=(0.8, 1.3)):
    """Trimmed ICP for a similarity. The scale is bounded: unbounded, it can
    shrink until every detected contact sits within a few mm of *some*
    reference contact -- a collapsed fit that scored a perfect 1.0 on patient P9
    and named 1 shaft of 11."""
    tree = cKDTree(R_pts)
    M = M0
    for _ in range(iters):
        dist, idx = tree.query(_apply(M, D))
        keep = dist <= np.quantile(dist, trim)
        s, R, t = _similarity(D[keep], R_pts[idx[keep]])
        if not scale_bounds[0] <= s <= scale_bounds[1]:
            s = float(np.clip(s, *scale_bounds))
            A = _apply(_mat(s, R, np.zeros(3)), D[keep])
            t = R_pts[idx[keep]].mean(0) - A.mean(0)
        M = _mat(s, R, t)
    dist = tree.query(_apply(M, D))[0]
    return M, dist


def _symmetric_score(M, D, R_pts, tol=3.0):
    """Fraction within tol, the worse of detected->reference and reference->detected."""
    X = _apply(M, D)
    return min(np.mean(cKDTree(R_pts).query(X)[0] < tol), np.mean(cKDTree(X).query(R_pts)[0] < tol))


def global_registration(det_pts, ref_pts):
    """Best similarity (reflections allowed) from native contacts to the reference,
    scored symmetrically so a fit covering only part of either set cannot win."""
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R0 = np.zeros((3, 3))
            for i in range(3):
                R0[i, perm[i]] = signs[i]
            t0 = ref_pts.mean(0) - R0 @ det_pts.mean(0)
            M, _ = _icp_similarity(det_pts, ref_pts, _mat(1.0, R0, t0), iters=25)
            score = _symmetric_score(M, det_pts, ref_pts)
            if best is None or score > best[0]:
                best = (score, M)
    M, _ = _icp_similarity(det_pts, ref_pts, best[1], iters=60)
    return M, float(_symmetric_score(M, det_pts, ref_pts))


def _segment_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    proj = a + np.outer(t, ab)
    return np.linalg.norm(P - proj, axis=1), t, proj


def match_shafts(det, ref, M, max_mean_mm=5.0, angle_weight_mm=5.0):
    """One-to-one detected shaft -> reference shaft in the reference frame.

    Cost = mean contact-to-segment distance + angle_weight_mm * (1 - |cos angle|).
    Returns DataFrame: shaft, ref_shaft, mean_mm, cos, same_direction.
    """
    d_ids = sorted(det.shaft.unique())
    r_ids = sorted(ref.shaft.unique())
    cost = np.full((len(d_ids), len(r_ids)), 1e6)
    info = {}
    for i, sid in enumerate(d_ids):
        g = det[det.shaft == sid].sort_values("slot")
        P = _apply(M, g[g.kind != "interpolated"][["x", "y", "z"]].to_numpy())
        if len(P) < 2:
            continue
        u = P[-1] - P[0]
        u /= np.linalg.norm(u)
        for j, rs in enumerate(r_ids):
            h = ref[ref.shaft == rs].sort_values("num")
            a, b = h[["x", "y", "z"]].to_numpy()[[0, -1]]
            if np.allclose(a, b):
                continue
            dist, t, _ = _segment_dist(P, a, b)
            w = (b - a) / np.linalg.norm(b - a)
            c = float(u @ w)
            cost[i, j] = dist.mean() + angle_weight_mm * (1 - abs(c))
            # slot order vs contact-number order along the reference segment
            same = np.corrcoef(np.arange(len(t)), t)[0, 1] > 0 if len(t) >= 3 and np.ptp(t) > 0 else c > 0
            info[(i, j)] = (float(dist.mean()), c, bool(same))
    r, c = linear_sum_assignment(cost)
    rows = []
    for i, j in zip(r, c):
        if (i, j) in info and info[(i, j)][0] <= max_mean_mm:
            mean_mm, cos, same = info[(i, j)]
            rows.append(dict(shaft=d_ids[i], ref_shaft=r_ids[j], mean_mm=mean_mm, cos=cos,
                             same_direction=same))
    return pd.DataFrame(rows, columns=["shaft", "ref_shaft", "mean_mm", "cos", "same_direction"])


def refine_affine(det, ref, matches, M):
    """Least-squares affine from each matched detected contact to its projection
    on the matched reference segment (projections recomputed under M)."""
    src, dst = [], []
    for r in matches.itertuples():
        g = det[(det.shaft == r.shaft) & (det.kind != "interpolated")]
        P = g[["x", "y", "z"]].to_numpy()
        h = ref[ref.shaft == r.ref_shaft].sort_values("num")
        a, b = h[["x", "y", "z"]].to_numpy()[[0, -1]]
        _, _, proj = _segment_dist(_apply(M, P), a, b)
        src.append(P)
        dst.append(proj)
    src, dst = np.vstack(src), np.vstack(dst)
    if len(src) < 12:
        return M
    X = np.c_[src, np.ones(len(src))]
    W, *_ = np.linalg.lstsq(X, dst, rcond=None)
    A = np.eye(4)
    A[:3, :] = W.T
    return A


def second_pass(det, ref, M, matches, max_mean_mm=8.0, min_cos=0.95, ratio=1.5):
    """Match leftovers the strict pass refused, but only when unambiguous.

    A leftover detected shaft and a leftover reference shaft are paired when each
    is the other's best leftover candidate, the mean distance is <= max_mean_mm,
    they are near-parallel, the detected shaft is not longer than the reference
    lead, and the runner-up for either is at least `ratio` times farther. On
    patient P8 this is X' (6.7 mm from an unnamed 15-contact, 3.5 mm-pitch shaft);
    it must not pair P7's H or P, where the workbook itself is off.
    """
    d_left = sorted(set(det.shaft) - set(matches.shaft))
    r_left = sorted(set(ref.shaft) - set(matches.ref_shaft))
    if not d_left or not r_left:
        return matches.assign(match_pass=1)
    cost = np.full((len(d_left), len(r_left)), np.inf)
    info = {}
    for i, sid in enumerate(d_left):
        g = det[det.shaft == sid].sort_values("slot")
        P = _apply(M, g[g.kind != "interpolated"][["x", "y", "z"]].to_numpy())
        if len(P) < 4:
            continue
        u = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
        for j, rs in enumerate(r_left):
            h = ref[ref.shaft == rs].sort_values("num")
            if len(g) > h.num.max():
                continue
            a, b = h[["x", "y", "z"]].to_numpy()[[0, -1]]
            dist, t, _ = _segment_dist(P, a, b)
            c = float(u @ (b - a) / np.linalg.norm(b - a))
            if abs(c) < min_cos or dist.mean() > max_mean_mm:
                continue
            cost[i, j] = dist.mean()
            same = np.corrcoef(np.arange(len(t)), t)[0, 1] > 0 if np.ptp(t) > 0 else c > 0
            info[(i, j)] = (float(dist.mean()), c, bool(same))
    rows = []
    for (i, j), (mean_mm, c, same) in info.items():
        row, col = np.sort(cost[i, :]), np.sort(cost[:, j])
        if np.argmin(cost[i, :]) != j or np.argmin(cost[:, j]) != i:
            continue
        if (len(row) > 1 and row[1] < ratio * mean_mm) or (len(col) > 1 and col[1] < ratio * mean_mm):
            continue
        rows.append(dict(shaft=d_left[i], ref_shaft=r_left[j], mean_mm=mean_mm, cos=c,
                         same_direction=same, match_pass=2))
    return pd.concat([matches.assign(match_pass=1), pd.DataFrame(rows)], ignore_index=True) \
        if rows else matches.assign(match_pass=1)


def name_shafts(det, ref, n_iter=3, max_mean_mm=5.0, register=True):
    """Register (unless `register=False`), match, refine, then an unambiguous second pass.
    Returns (matches, M, global_score); M maps native mm to the reference frame, and
    `match_pass` marks which pass named each shaft."""
    D = det[det.kind != "interpolated"][["x", "y", "z"]].to_numpy()
    R = ref[["x", "y", "z"]].to_numpy()
    if register:
        M, score = global_registration(D, R)
    else:                                   # reference already in the native frame
        M, score = np.eye(4), float(_symmetric_score(np.eye(4), D, R))
    matches = match_shafts(det, ref, M, max_mean_mm=max_mean_mm)
    for _ in range(n_iter if register else 0):
        if len(matches) < 3:
            break
        M = refine_affine(det, ref, matches, M)
        matches = match_shafts(det, ref, M, max_mean_mm=max_mean_mm)
    return second_pass(det, ref, M, matches), M, score


def diagnose_unmatched(det, ref, M, matches, peaks):
    """For each unmatched reference shaft: the best detected candidate, its cost
    terms and current owner, and how much evidence lies along the reference
    segment carried into the native frame (peaks and detected slots within 2 mm)."""
    Minv = np.linalg.inv(M)
    owner = dict(zip(matches.shaft, matches.ref_shaft))
    rows = []
    for rs in sorted(set(ref.shaft) - set(matches.ref_shaft)):
        h = ref[ref.shaft == rs].sort_values("num")
        a, b = h[["x", "y", "z"]].to_numpy()[[0, -1]]
        w = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        best = (np.inf, None, np.nan)
        for sid, g in det.groupby("shaft"):
            P = _apply(M, g[g.kind != "interpolated"][["x", "y", "z"]].to_numpy())
            if len(P) < 2:
                continue
            dist, _, _ = _segment_dist(P, a, b)
            u = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
            if dist.mean() < best[0]:
                best = (float(dist.mean()), sid, float(u @ w))
        an, bn = _apply(Minv, np.array([a, b]))
        pk_d, _, _ = _segment_dist(np.asarray(peaks, float), an, bn)
        sl_d, _, _ = _segment_dist(det[["x", "y", "z"]].to_numpy(), an, bn)
        rows.append(dict(ref_shaft=rs, n_ref=len(h), best_shaft=best[1], best_mean_mm=best[0],
                         best_cos=best[2], best_shaft_owner=owner.get(best[1]),
                         best_shaft_slots=int((det.shaft == best[1]).sum()) if best[1] is not None else 0,
                         peaks_within_2mm=int((pk_d <= 2).sum()), slots_within_2mm=int((sl_d <= 2).sum())))
    return pd.DataFrame(rows)


def rescue_filtered(rejected, ref, M, matches, named_det, subject_pitch, max_mean_mm=5.0,
                    pitch_tol=0.2, min_detected=6, clearance_mm=2.0):
    """Name shafts the depth filter removed, when an unmatched reference shaft vouches for them.

    The depth filter (`shafts.filter_shafts`, >= 5 mm inside the brain mask) was set on
    Grenoble, where every real shaft reached >= 8.4 mm. patient P7's H is a superficial lead
    (deepest contact 4.7 mm): detection and seeding found all 11 contacts at 3.58 mm pitch,
    and the filter then dropped it. A rejected seed is rescued only if the strict matching
    rule pairs it with a reference shaft nothing else matched, its pitch agrees with the
    subject's, it has >= `min_detected` detected contacts, and none of them lies within
    `clearance_mm` of an already named shaft. Rescued rows get `match_pass=3`.
    """
    left = ref[~ref.shaft.isin(matches.ref_shaft)]
    if rejected.empty or left.empty:
        return pd.DataFrame(columns=list(matches.columns))
    cand = match_shafts(rejected, left, M, max_mean_mm=max_mean_mm)
    if cand.empty:
        return pd.DataFrame(columns=list(matches.columns))
    taken = named_det[["x", "y", "z"]].to_numpy()
    tree = cKDTree(taken) if len(taken) else None
    keep = []
    for r in cand.itertuples():
        g = rejected[rejected.shaft == r.shaft]
        det_pts = g[g.kind == "detected"][["x", "y", "z"]].to_numpy()
        if len(det_pts) < min_detected or abs(g.pitch_mm.iloc[0] - subject_pitch) > pitch_tol:
            continue
        if tree is not None and (tree.query(det_pts)[0] <= clearance_mm).any():
            continue
        keep.append(r.Index)
    return cand.loc[keep].assign(match_pass=3)


_KIND_RANK = {"detected": 0, "axial": 0, "interpolated": 1, "tracked": 2, "extrapolated": 3, "external": 4}


def _match_row(g, ref, M, lead, match_pass):
    """The `matches` row of shaft `g` (slots in order) named `lead`: mean distance to the reference lead's
    segment, cosine and numbering direction, as `match_shafts` computes them."""
    P = _apply(M, g[g.kind != "interpolated"][["x", "y", "z"]].to_numpy(float))
    h = ref[ref.shaft == lead].sort_values("num")
    a, b = h[["x", "y", "z"]].to_numpy(float)[[0, -1]]
    dist, t, _ = _segment_dist(P, a, b)
    u = (P[-1] - P[0]) / max(np.linalg.norm(P[-1] - P[0]), 1e-9)
    c = float(u @ (b - a) / max(np.linalg.norm(b - a), 1e-9))
    same = np.corrcoef(np.arange(len(t)), t)[0, 1] > 0 if len(t) >= 3 and np.ptp(t) > 0 else c > 0
    return dict(shaft=int(g.shaft.iloc[0]), ref_shaft=lead, mean_mm=float(dist.mean()), cos=c,
                same_direction=bool(same), match_pass=match_pass)


def complete_from_reference(det, ref, M, matches, depth=None, tol_mm=3.0, ambiguity=1.5, min_frac=0.6,
                            min_contacts=4):
    """Split and join detected shafts where the reference places one lead's contacts on several shafts,
    or two leads' contacts on one. Returns (det, matches, info).

    Each slot is given the lead of the nearest reference contact, carried into the native frame by `M`,
    when that contact lies within `tol_mm` and every other lead's contacts lie at least `ambiguity` times
    farther; the reference only says which lead a slot belongs to, and no slot moves. Which lead, not
    which contact: a registration that leaves a reference lead 2 to 2.6 mm off its 5 mm-pitch contacts
    (UAB, the right cingulate leads of one subject) still names the lead without doubt, while the slots
    between two tips at the midline belong to neither.

    - **Split.** A reference lead that matching left unnamed, with at least `min_frac` of its contacts
      (and at least `min_contacts`) found on unnamed shafts, takes those slots as a shaft of its own
      (`match_pass=4`); what the shafts keep of other leads, or of no lead, stays unnamed. Two leads
      aimed at each other across the midline, their tips one pitch apart, are grown as one lattice by
      `shafts.grow_shafts`, and the 23 to 27-slot shaft matched neither (four pairs of cingulate leads in
      three UAB subjects, all reported "not found" with every contact detected). Slots already on a named
      lead are never taken (a microwire bundle on its macro lead stays unnamed, as before).
    - **Join.** A named lead whose reference contacts include some its shaft has not seen (none, or only
      a `tracked` guess, within `tol_mm`) takes the slots of an unnamed shaft when at least `min_frac` of
      that shaft's slots lie on its contacts and at least two of those it has not seen hold a detected
      peak of that shaft: a lead detached past missed contacts (UAB: 7 contacts, 2
      missed, then 5, the outer 5 a shaft of their own) or seen in two pieces (UAB: 7 contacts deep, 8
      about 30 mm further out, named from the outer piece and then extended into empty space to its
      count of 16). Slots of the two shafts within half a pitch of each other are one contact, the one
      seen rather than tracked kept; the slots are ordered along the named shaft, so that slot 1 stays
      at its deep end. A join that would leave the lead with more contacts seen than the reference
      counts plus one is not made.

    A shaft that splits is oriented by `depth` (slot 1 the deepest, as `shafts.finalise` does), or by the
    reference's numbering when no `depth` is given. `info` lists what was split (lead -> source shaft and
    contacts) and joined (lead -> pieces and contacts added).

    >>> import pandas as pd
    >>> ref = pd.DataFrame(dict(shaft=["L"] * 4 + ["R"] * 4, num=[1, 2, 3, 4] * 2,
    ...                         x=[-2.5, -7.5, -12.5, -17.5, 2.5, 7.5, 12.5, 17.5], y=0.0, z=0.0))
    >>> det = pd.DataFrame(dict(shaft=1, slot=range(1, 9), x=[-17.5, -12.5, -7.5, -2.5, 2.5, 7.5, 12.5, 17.5],
    ...                         y=0.0, z=0.0, kind="detected", interpolated=False, n_peaks=1, pitch_mm=5.0,
    ...                         peak_ids="", model="", model_n=0, model_fill=float("nan")))
    >>> matches = pd.DataFrame(columns=["shaft", "ref_shaft", "mean_mm", "cos", "same_direction", "match_pass"])
    >>> d, m, info = complete_from_reference(det, ref, np.eye(4), matches, depth=lambda X: 50 - abs(X[:, 0]))
    >>> sorted(m.ref_shaft), sorted(info["split"])
    (['L', 'R'], ['L', 'R'])
    >>> d[d.shaft == m.shaft[m.ref_shaft == "L"].iloc[0]].sort_values("slot").x.tolist()   # slot 1 deepest
    [-2.5, -7.5, -12.5, -17.5]
    """
    info = {"split": {}, "joined": {}}
    if det.empty or ref is None or ref.empty:
        return det, matches, info
    cols = list(det.columns)
    Minv = np.linalg.inv(M)
    RP = _apply(Minv, ref[["x", "y", "z"]].to_numpy(float))
    rlead = ref.shaft.to_numpy()
    X = det[["x", "y", "z"]].to_numpy(float)
    # a slot's lead: that of its nearest reference contact, when another lead's nearest contact is at least
    # `ambiguity` times farther (between two tips at the midline, neither)
    dist, j = cKDTree(RP).query(X, k=min(8, len(RP)))
    dist, j = np.atleast_2d(dist.T).T, np.atleast_2d(j.T).T
    lead_of = []
    for dd, jj in zip(dist, j):
        other = [d for d, k in zip(dd[1:], jj[1:]) if rlead[k] != rlead[jj[0]]]
        clear = dd[0] <= tol_mm and (not other or other[0] >= ambiguity * dd[0])
        lead_of.append(rlead[jj[0]] if clear else None)
    det = det.reset_index(drop=True).assign(_lead=lead_of)
    named = dict(zip(matches.shaft, matches.ref_shaft))
    # the decisions to split are taken on the shafts as they came: each slot has one lead, so the leads
    # taken out of a shaft never share a slot
    slot_tree, lead0, shaft0 = cKDTree(X), det._lead.to_numpy(), det.shaft.to_numpy()

    def covered(lead, shafts_ok):
        """Contacts of `lead` with a slot of `shafts_ok` within tol_mm that the reference gives to `lead`."""
        n = 0
        for p in RP[rlead == lead]:
            if any(lead0[i] == lead and shaft0[i] in shafts_ok for i in slot_tree.query_ball_point(p, tol_mm)):
                n += 1
        return n

    def renumber(rows):
        """Slots 1..n again, in their order, within each shaft of `rows`."""
        if rows.empty:
            return rows
        return pd.concat([g.sort_values("slot").assign(slot=np.arange(1, len(g) + 1))
                          for _, g in rows.groupby("shaft")])

    def new_shaft(rows, sid, lead):
        g = rows.copy()
        h = ref[ref.shaft == lead].sort_values("num")
        P = _apply(Minv, h[["x", "y", "z"]].to_numpy(float))
        w = P[-1] - P[0]
        g = g.assign(_t=(g[["x", "y", "z"]].to_numpy(float) - P[0]) @ w).sort_values("_t")
        # an interpolated slot at either end was the fused lattice's guess at the junction, not a contact
        # (UAB: two between the tips at the midline, which became contact 1 of both leads)
        seen = np.flatnonzero(g.kind.to_numpy() != "interpolated")
        g = g.iloc[seen[0]:seen[-1] + 1] if len(seen) else g.iloc[:0]
        if depth is not None and len(g) > 1:
            ends = depth(g[["x", "y", "z"]].to_numpy(float)[[0, -1]])
            if ends[-1] > ends[0]:
                g = g.iloc[::-1]
        xyz = g[["x", "y", "z"]].to_numpy(float)
        step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        pitch = float(np.median(step)) if len(step) else float(g.pitch_mm.iloc[0])
        return g.drop(columns="_t").assign(shaft=sid, slot=np.arange(1, len(g) + 1), pitch_mm=pitch, model="",
                                           model_n=0, model_fill=float("nan"))

    # split: unmatched reference leads found on unnamed shafts
    unnamed = set(det.shaft) - set(named)
    next_id = int(det.shaft.max()) + 1
    new_rows, taken, pieces_out = [], [], []
    for lead in sorted(set(ref.shaft) - set(matches.ref_shaft)):
        n_ref = int((rlead == lead).sum())
        if covered(lead, unnamed) < max(min_contacts, int(np.ceil(min_frac * n_ref))):
            continue
        take = det[(det._lead == lead) & det.shaft.isin(unnamed)]
        g = new_shaft(take, next_id, lead)
        info["split"][lead] = dict(from_shafts=sorted(int(s) for s in take.shaft.unique()), contacts=len(g))
        taken.append(take.index)
        pieces_out.append(g)
        new_rows.append(_match_row(g, ref, M, lead, 4))
        next_id += 1
    if new_rows:
        out = det.index.isin(np.concatenate([np.asarray(t) for t in taken]))
        touched = set(det.shaft[out])
        rest = det[~out]
        left = rest[rest.shaft.isin(touched)]
        # what a split leaves of a shaft is kept unnamed, unless it is only interpolated slots: no contact
        left = left[left.groupby("shaft").kind.transform(lambda k: (k != "interpolated").any())]
        det = pd.concat([rest[~rest.shaft.isin(touched)], renumber(left), *pieces_out], ignore_index=True)
        matches = pd.concat([matches, pd.DataFrame(new_rows)], ignore_index=True)
        named = dict(zip(matches.shaft, matches.ref_shaft))

    # join: unnamed pieces the reference places on a named lead
    for sid, lead in sorted(named.items(), key=lambda kv: str(kv[1])):
        n_ref = int((rlead == lead).sum())
        a = det[det.shaft == sid].sort_values("slot")
        a_seen = a[a.kind.isin(["detected", "axial", "interpolated"])]
        if len(a_seen) < 2:
            continue
        # contacts the lead has not seen: a tracked slot is the lead's guess, which a piece's peaks replace
        seen_tree = cKDTree(a_seen[["x", "y", "z"]].to_numpy(float))
        lacking = [p for p in RP[rlead == lead] if not len(seen_tree.query_ball_point(p, tol_mm))]
        if len(lacking) < 2:
            continue
        lacking = np.array(lacking)
        pieces = []
        for bid in sorted(set(det.shaft) - set(named)):
            b = det[det.shaft == bid]
            if (b._lead == lead).mean() < min_frac:
                continue
            seen = b[(b._lead == lead) & b.kind.isin(["detected", "axial"])]
            d_b = cKDTree(seen[["x", "y", "z"]].to_numpy(float)).query(lacking)[0] if len(seen) else np.inf
            if int(np.sum(np.asarray(d_b) <= tol_mm)) >= 2:
                pieces.append(bid)
        if not pieces:
            continue
        add = det[det.shaft.isin(pieces) & (det._lead == lead)]
        allr = pd.concat([a, add])
        xyz = allr[["x", "y", "z"]].to_numpy(float)
        a_xyz = a[["x", "y", "z"]].to_numpy(float)
        u = (a_xyz[-1] - a_xyz[0]) / max(np.linalg.norm(a_xyz[-1] - a_xyz[0]), 1e-9)
        allr = allr.assign(_t=(xyz - a_xyz[0]) @ u, _rank=allr.kind.map(_KIND_RANK).fillna(5),
                           _own=~allr.index.isin(add.index)).sort_values("_t")
        pitch = float(a.pitch_mm.iloc[0])
        keep = []
        for idx, r in allr.iterrows():                    # slots within half a pitch are one contact
            if keep:
                k = keep[-1]
                close = np.linalg.norm(r[["x", "y", "z"]].to_numpy(float)
                                       - allr.loc[k, ["x", "y", "z"]].to_numpy(float)) < 0.5 * pitch
                if close:                                 # the contact seen rather than tracked, else the lead's own
                    if (r["_rank"], not r["_own"]) < (allr.at[k, "_rank"], not allr.at[k, "_own"]):
                        keep[-1] = idx
                    continue
            keep.append(idx)
        joined = allr.loc[keep]
        n_seen = int(joined.kind.isin(["detected", "axial", "interpolated"]).sum())
        if n_seen > n_ref + 1:
            info["joined"][lead] = dict(pieces=[int(p) for p in pieces], refused=f"{n_seen} contacts seen, "
                                                                                    f"the reference counts {n_ref}")
            continue
        # the named lead's electrode model describes the joined lead: a piece's own fit, of its few contacts,
        # would set the lead's count where no reference gives one (UAB, a 10-contact fit on a 16-contact lead)
        same = {c: a[c].iloc[0] for c in ("model", "model_n", "model_fill") if c in a}
        joined = joined.drop(columns=["_t", "_rank", "_own"]).assign(
            shaft=sid, slot=np.arange(1, len(joined) + 1), pitch_mm=pitch, **same)
        rest = renumber(det[det.shaft.isin(pieces) & ~det.index.isin(add.index)])
        det = pd.concat([det[~det.shaft.isin(pieces) & (det.shaft != sid)], joined, rest], ignore_index=True)
        info["joined"][lead] = dict(pieces=[int(p) for p in pieces], contacts_added=len(joined) - len(a))
    det = det.drop(columns="_lead").sort_values(["shaft", "slot"]).reset_index(drop=True)
    return det[cols], matches, info


# ---------------------------------------------------------------------------
# reference readers: all return columns shaft, num, x, y, z (+ contact)
# ---------------------------------------------------------------------------

def split_contact(name):
    """'B'12' -> ("B'", 12); 'LBT1' -> ("LBT", 1); None when there is no trailing number."""
    m = _NAME_RE.match(str(name).strip())
    return (m.group("shaft"), int(m.group("num"))) if m else None


def is_bipolar_name(name):
    """True for the name of a bipolar pair, two contacts of one lead joined by a hyphen (`B01-B02`), as
    opposed to a lead whose own name holds a hyphen (UAB's `LTP-Occ1`, `LPI-STN3`).

    >>> is_bipolar_name("B01-B02"), is_bipolar_name("Ap01-Ap02"), is_bipolar_name("LTP-Occ1"), is_bipolar_name("B01")
    (True, True, False, False)
    """
    halves = [split_contact(p) for p in str(name).split("-")]
    return len(halves) == 2 and all(halves) and halves[0][0] == halves[1][0]


def split_intranat_contact(name):
    """An IntrAnat contact name: the lead, then the contact number on TWO digits.

    IntrAnat writes `B01`, `B'12`, and for a lead whose own name ends with a digit (`L1`, `L2`...)
    `L101` ... `L115`, `L201` ...: read with `split_contact`, which takes every trailing digit, four
    such leads became one lead `L` with contacts 101 to 415 (Gre_2025_QZAi: 404 contacts
    extrapolated on it, three leads left unnamed). A name with a single trailing digit (not what
    IntrAnat writes, but a hand-edited file) falls back to `split_contact`.

    >>> split_intranat_contact("L101"), split_intranat_contact("B'12"), split_intranat_contact("B01")
    (('L1', 1), ("B'", 12), ('B', 1))
    >>> split_intranat_contact("A1"), split_intranat_contact("BmG")
    (('A', 1), None)
    """
    m = _INTRANAT_RE.match(str(name).strip())
    return (m.group("shaft"), int(m.group("num"))) if m else split_contact(name)


def contact_name(shaft, num, name_format="{shaft}{num}"):
    """The name of contact `num` of lead `shaft`: `name_format`, except that a lead whose name ends
    with a digit gets its number on two digits (`L1` + 1 -> `L101`, IntrAnat's own convention), since
    `L11` could be contact 11 of L or contact 1 of L1.

    >>> contact_name("B'", 3), contact_name("L1", 3), contact_name("L1", 12)
    ("B'3", 'L103', 'L112')
    """
    if str(shaft)[-1:].isdigit():
        return f"{shaft}{int(num):02d}"
    return name_format.format(shaft=shaft, num=num)


def reference_counts(ref, recorded=None, source="reference", max_contacts=MAX_CONTACTS):
    """Lead name -> contact count, from the reference's highest contact number (`source="reference"`,
    the larger of that and the recording's when both exist), the recording alone (`"channels"`), or
    nothing (`{}`). `recorded` is `recorded_from_channels`'s output.

    A count above `max_contacts` stops the run: it is a contact name read as the wrong lead (an
    IntrAnat export with leads `L1`... read as one lead `L` with contacts up to 415), and placing that
    many contacts by extrapolation is worse than stopping.

    >>> import pandas as pd
    >>> ref = pd.DataFrame(dict(shaft=["A", "A", "B"], num=[1, 12, 8]))
    >>> reference_counts(ref, {"B": {1, 2, 10}})
    {'A': 12, 'B': 10}
    >>> reference_counts(ref, {"B": {1, 2, 10}}, source="channels")
    {'B': 10}
    >>> reference_counts(pd.DataFrame(dict(shaft=["L"], num=[415])))
    Traceback (most recent call last):
    ...
    ValueError: lead L has 415 contacts in the naming reference, more than any depth lead (24): ...
    """
    ref_n = ref.groupby("shaft").num.max().to_dict() if ref is not None else {}
    rec_n = {k: max(v) for k, v in (recorded or {}).items()}
    if source == "reference":
        counts = {k: int(max(ref_n.get(k, 0), rec_n.get(k, 0))) for k in sorted(set(ref_n) | set(rec_n))}
    elif source == "channels":
        counts = {k: int(v) for k, v in rec_n.items()}
    else:
        counts = {}
    too_many = {k: v for k, v in counts.items() if v > max_contacts}
    if too_many:
        worst = max(too_many, key=too_many.get)
        raise ValueError(
            f"lead {worst} has {too_many[worst]} contacts in the naming reference, more than any depth lead "
            f"({max_contacts}): probably contact names read as the wrong lead (`L101`: lead L1, contact 01). "
            f"Check the names of {sorted(too_many)} in the reference before a run.")
    return counts


def _frame(names, xyz, split=split_contact):
    rows = []
    for n, p in zip(names, xyz):
        sp = split(n)
        if sp is None or not np.all(np.isfinite(p)):
            continue
        rows.append(dict(contact=str(n).strip(), shaft=sp[0], num=sp[1], x=p[0], y=p[1], z=p[2]))
    return pd.DataFrame(rows, columns=["contact", "shaft", "num", "x", "y", "z"])


def _parse_xyz(col):
    import ast
    out = []
    for s in col:
        try:
            v = ast.literal_eval(str(s))
            out.append(v if len(v) == 3 else [np.nan] * 3)
        except Exception:                                      # noqa: BLE001
            out.append([np.nan] * 3)
    return np.array(out, float)


def read_intranat(path, column="T1pre Scanner Based"):
    """IntrAnat `_anat.csv` (tab-separated, two preamble lines). Bipolar midpoint rows
    (`B01-B02`) are dropped, a lead whose own name holds a hyphen (`LTP-Occ1`) is kept
    (`is_bipolar_name`). `column` is the native frame by default; use "MNI" for MNI. Contact
    names are read with their number on two digits (`split_intranat_contact`): `L101` is lead `L1`."""
    df = pd.read_csv(path, sep="\t", header=2, keep_default_na=False)
    # a bipolar row joins two contacts of ONE lead; a hyphen alone may belong to the lead's name (UAB's
    # LTP-Occ1, in an anatomy file of ours given as the benchmark), and dropping on it lost the lead
    df = df[~df.contact.astype(str).map(is_bipolar_name)]
    return _frame(df.contact, _parse_xyz(df[column]), split=split_intranat_contact)


def read_brno_workbook(path, subject=None):
    """`kontakt` sheet: subject, contact, x, y, z with no header row. `subject` filters
    on the workbook's own code (`seeg-101` or `101`). Rows without a contact number
    (`BmG`) are dropped."""
    x = pd.read_excel(path, sheet_name="kontakt", header=None, names=["subject", "contact", "x", "y", "z"])
    x["subject"] = x.subject.astype(str).str.replace("seeg-", "", regex=False)
    if subject is not None:
        x = x[x.subject == str(subject).replace("seeg-", "").replace("sub-", "")]
    out = _frame(x.contact, x[["x", "y", "z"]].to_numpy(float))
    return out


def read_uab_mapping(path, contact_col="contact", coord_col="MNI"):
    """UAB `03_electrode_mapping_MNI_with_region.csv`: contact, "[x, y, z]" (MNI), labels. The
    contact column is found whatever its case (contact, Contact)."""
    df = pd.read_csv(path)
    column = next((c for c in df.columns if c.strip().lower() == contact_col.lower()), contact_col)
    return _frame(df[column], _parse_xyz(df[coord_col]))


def read_preproc_anat(path, contact_col="Contact", column=None):
    """The anatomy file of the preproc pipeline (`create_anatomy_file_from_vera.py`): comma-separated,
    columns `Contact` and `MRI` as "[x, y, z]", the coordinates in the patient's own MRI (T1 scanner
    mm), which is why it can score a localisation; contacts with no coordinates are dropped. A file
    the script wrote before 2026-10-23 holds the same coordinates under `MNI`, despite the name:
    `column` None reads `MRI`, else `MNI`. The lead of a contact is its `ElectrodeName` when the file has
    that column (VERA pads nothing: lead M1's contacts are M11, M12...), else read as IntrAnat writes it
    (`split_intranat_contact`: `L101` is lead `L1`)."""
    df = pd.read_csv(path, keep_default_na=False)
    column = column or ("MRI" if "MRI" in df.columns else "MNI")
    df = df[~df[contact_col].astype(str).map(is_bipolar_name)]       # midpoint rows (B01-B02) of a file
    if "ElectrodeName" in df.columns:                                 # that kept them (metachange)
        # VERA names its contacts without padding (M1, contacts M11 ... M112), and only the column says
        # where the lead's name ends (UAB ans906, lead M1 beside lead M)
        electrodes = df["ElectrodeName"].astype(str).str.strip()

        def split(name, electrode=None):
            name = str(name).strip()
            if electrode and name.startswith(electrode) and name[len(electrode):].isdigit():
                return electrode, int(name[len(electrode):])
            return split_contact(name)
        rows = []
        for n, e, p in zip(df[contact_col], electrodes, _parse_xyz(df[column])):
            sp = split(n, e)
            if sp is None or not np.all(np.isfinite(p)):
                continue
            rows.append(dict(contact=str(n).strip(), shaft=sp[0], num=sp[1], x=p[0], y=p[1], z=p[2]))
        return pd.DataFrame(rows, columns=["contact", "shaft", "num", "x", "y", "z"])
    # without the column, the names come from an IntrAnat export, the number on two digits
    return _frame(df[contact_col], _parse_xyz(df[column]), split=split_intranat_contact)


def read_contact_table(path, contact_col="contact", xyz_cols=("x", "y", "z")):
    """Any CSV/TSV with a contact name and three coordinate columns. A hand-made table
    with just the deepest and outermost contact of each lead (e.g. read off FSLeyes or
    Freeview on the T1) is enough to name shafts. Columns `lead` and `num`, when the table has
    them, give each contact's lead and number: a lead whose name ends with a digit (VERA's
    `STRIP1`, `references.vera_naming_table`) cannot be read off `STRIP11`."""
    sep = "\t" if str(path).endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(path, sep=sep)
    xyz = df[list(xyz_cols)].to_numpy(float)
    if {"lead", "num"} <= set(df.columns):
        num = pd.to_numeric(df["num"], errors="coerce")
        ok = (df["lead"].notna() & num.notna()).to_numpy() & np.isfinite(xyz).all(1)
        lead = df["lead"][ok].astype(str).str.strip().to_numpy()
        num = num[ok].astype(int).to_numpy()
        contact = df[contact_col][ok].astype(str).str.strip().to_numpy() if contact_col in df else \
            np.array([f"{a}{b}" for a, b in zip(lead, num)])
        return pd.DataFrame(dict(contact=contact, shaft=lead, num=num, x=xyz[ok, 0], y=xyz[ok, 1], z=xyz[ok, 2]),
                            columns=["contact", "shaft", "num", "x", "y", "z"])
    return _frame(df[contact_col], xyz)


MANUAL_POINTS = ("deepest", "bend", "outermost")
MANUAL_COLUMNS = ("detected_shaft", "number", "x", "y", "z", "kind", "shaft_name", "name")   # what a placed lead always has


class ManualLead(NamedTuple):
    """One lead of `<subject>_manual_leads.csv` (`read_manual_leads`)."""
    n: int                      # its contacts
    points: np.ndarray          # the clicks, T1 scanner mm, from the deepest (contact 1) to the outermost (contact n)
    nums: list                  # the contact each click sits on, None for a bend without number
    rows: int = 1               # a grid's rows, numbered row after row (1: a lead or a strip)
    surface: bool = False       # a grid or strip: placed by `surface.place_surface_by_hand`, onto the CT's metal


def read_manual_leads(path):
    """The leads placed by hand in the viewer (`<subject>_manual_leads.csv`, `[naming] manual`): lead ->
    `ManualLead` (n, points, nums, rows, surface), `points` the clicks in T1 scanner mm from the deepest
    contact through the bend points, in the file's order, to the outermost contact, and `nums` the contact
    each click sits on (1 and n for the two ends, None for a bend that only gives the lead's path).
    Columns: lead, n, point (deepest, bend, outermost), x, y, z, and the optional num, rows and surface
    (1 for a grid or a strip, whose clicks pin numbered contacts and whose other contacts move onto the
    CT's metal: `surface.place_surface_by_hand`). A grid needs three numbered clicks not in one row or
    column, its corners for instance; every click of a grid or strip carries its contact's number."""
    df = pd.read_csv(path)
    out = {}
    for lead, g in df.groupby("lead", sort=False):
        order = g["point"].map({p: k for k, p in enumerate(MANUAL_POINTS)})
        if order.isna().any() or (g["point"] == "deepest").sum() != 1 or (g["point"] == "outermost").sum() != 1:
            raise ValueError(f"{path}: lead {lead} needs one 'deepest' row, one 'outermost' row and 'bend' rows "
                             f"between them, got {g['point'].tolist()}")
        g = g.assign(_o=order).sort_values("_o", kind="stable")
        n = int(g["n"].iloc[0])
        given = g["num"].tolist() if "num" in g else [None] * len(g)
        nums = [1] + [int(v) if pd.notna(v) and str(v).strip() != "" else None for v in given[1:-1]] + [n]
        rows = int(g["rows"].iloc[0]) if "rows" in g and pd.notna(g["rows"].iloc[0]) and str(g["rows"].iloc[0]).strip() else 1
        surface = bool(int(g["surface"].iloc[0])) if "surface" in g and pd.notna(g["surface"].iloc[0]) \
            and str(g["surface"].iloc[0]).strip() else False
        surface = surface or rows > 1
        if surface and any(k is None for k in nums):
            raise ValueError(f"{path}: lead {lead} is a grid or strip, and every click of one carries the number "
                             f"of the contact it sits on")
        if rows > 1 and n % rows:
            raise ValueError(f"{path}: lead {lead}: {n} contacts cannot make {rows} rows of the same length")
        out[str(lead)] = ManualLead(n, g[["x", "y", "z"]].to_numpy(float), nums, rows, surface)
    return out


def along_clicks(points, n, nums=None):
    """`n` contacts along the path through `points` (by arc length), the first contact on the first point
    and the last on the last one, evenly spaced between the clicks whose contact number `nums` gives (the
    two ends at least; None for a point that only bends the path). With two points, the straight line.
    A numbered click puts its contact where it is: a lead whose contacts come in groups with a gap
    between them is placed by numbering the contacts on both sides of the gap.

    >>> along_clicks(np.array([[0., 0, 0], [10, 0, 0], [10, 10, 0]]), 5).round(1).tolist()
    [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 5.0, 0.0], [10.0, 10.0, 0.0]]
    >>> along_clicks(np.array([[0., 0, 0], [3, 0, 0], [20, 0, 0], [23, 0, 0]]), 4, [1, 2, 3, 4])[:, 0].tolist()
    [0.0, 3.0, 20.0, 23.0]
    """
    P = np.asarray(points, float)
    nums = [1] + [None] * (len(P) - 2) + [int(n)] if nums is None else list(nums)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]     # a point clicked twice
    P, nums = P[keep], [k for k, ok in zip(nums, keep) if ok]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    anchors = [(k, si) for k, si in zip(nums, s) if k is not None]
    knum, ks = np.array([a[0] for a in anchors], float), np.array([a[1] for a in anchors])
    if np.any(np.diff(knum) <= 0) or knum[0] != 1 or knum[-1] != int(n):
        raise ValueError(f"the numbered clicks must run from 1 to {n}, increasing along the lead: {knum.astype(int).tolist()}")
    t = np.interp(np.arange(1, int(n) + 1), knum, ks)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(3)])


def place_by_hand(contacts, manual, near_mm=2.0):
    """`contacts` (`apply_names`) with each lead of `manual` (`read_manual_leads`) placed from its clicks,
    `kind = "manual"`: its contacts spaced evenly along the clicks (`along_clicks`). Whatever the detection
    made of such a lead is replaced: the shaft named after it, with its external candidates, and an unnamed
    shaft lying along the clicks (median distance under `near_mm`). For a lead the CT detection misses or
    gets wrong (a lead that bends, contacts closer than the CT separates); positions are the clicks'.

    Returns (contacts, placed, replaced): placed = {lead: n}, replaced = {lead: [unnamed shafts dropped]}."""
    out = contacts.copy()
    unnamed = out.shaft_name.isna() | (out.shaft_name.astype(str) == "")
    new, placed, replaced = [], {}, {}
    next_id = int(pd.to_numeric(out.detected_shaft, errors="coerce").max()) + 1 if len(out) else 1
    for lead, (n, points, *rest) in manual.items():
        nums = rest[0] if rest else None
        path = along_clicks(points, max(2, int(np.ceil(np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / 0.25))))
        tree = cKDTree(path)
        gone = []
        for sid, g in out[unnamed].groupby("detected_shaft"):
            if np.median(tree.query(g[["x", "y", "z"]].to_numpy(float))[0]) < near_mm:
                gone.append(sid)
        drop = (out.shaft_name.astype(str) == lead) | (unnamed & out.detected_shaft.isin(gone))
        out, unnamed = out[~drop], unnamed[~drop]
        xyz = along_clicks(points, n, nums)
        values = dict(detected_shaft=next_id, number=np.arange(1, n + 1), x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                      kind="manual", interpolated=False, n_peaks=0, model="", model_n=0, shaft_name=lead,
                      name=[f"{lead}{k}" for k in range(1, n + 1)],
                      pitch_mm=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).mean()) if n > 1 else np.nan)
        columns = list(out.columns) + [c for c in MANUAL_COLUMNS if c not in out.columns]
        new.append(pd.DataFrame({c: values.get(c, np.nan) for c in columns}, index=range(n)))
        placed[lead], next_id = int(n), next_id + 1
        if gone:
            replaced[lead] = [int(s) for s in gone]
    if new:
        out = pd.concat([out] + new, ignore_index=True)
    return out, placed, replaced


def read_reference(path, kind, workbook_subject=None):
    """The reference of the kind `kind` (`config.REFERENCES`), read by the function above it.
    `kind` is what `references.reference_type` recognises a file as."""
    if kind == "none":
        return None
    if kind == "intranat":
        return read_intranat(path)
    if kind == "brno-workbook":
        return read_brno_workbook(path, workbook_subject)
    if kind == "uab-mapping":
        return read_uab_mapping(path)
    if kind == "preproc-anat":
        return read_preproc_anat(path)
    if kind == "rosa":
        return read_rosa(path)
    return read_contact_table(path)


ROSA_TRAJECTORY = "Trajectory.xml"
ROSA_DEFINITION = "ElectrodeDefinition.xml"


def rosa_files(path):
    """(Trajectory.xml, ElectrodeDefinition.xml) of a ROSA import: `path` is either of the two
    files or the folder holding both (VERA's `Import_ROSA_File/Data`)."""
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    return os.path.join(folder, ROSA_TRAJECTORY), os.path.join(folder, ROSA_DEFINITION)


def rosa_shaft_name(name):
    """Planning name -> lead name, by removing what the planning software added.

    The plan numbers its trajectories, and that number reaches the name in two shapes, both seen at
    UAB: separated by a caret ('10^RPH') or glued to it ('10pof', '1LTP-Occ'). Both go, and so do the
    carets that separate the parts of the name itself:

        '10^RPH' -> 'RPH'      'l^amy' -> 'lamy'      'l^ant^cg' -> 'lantcg'
        '10pof'  -> 'pof'      '8LA'   -> 'LA'        '1LTP-Occ' -> 'LTP-Occ'

    A leading number is only dropped when a LETTER follows, so a lead whose whole name is a number
    keeps it. Hyphens stay: the recordings keep them ('AIN-GP').
    """
    name = re.sub(r"[\^\s]", "", re.sub(r"^\d+\^", "", str(name).strip()))
    return re.sub(r"^\d+(?=[A-Za-z])", "", name)


def _vera_field(xml_path, tag):
    """A field of a VERA data file: JSON text inside <DataInformation><Data><tag>."""
    import json
    import xml.etree.ElementTree as ET
    node = ET.parse(xml_path).getroot().find(f"Data/{tag}")
    if node is None or not (node.text or "").strip():
        raise ValueError(f"{xml_path}: no <{tag}> in <Data>; not a VERA ROSA import?")
    return json.loads(node.text)


def read_rosa(path, step_mm=3.5):
    """ROSA implantation plan, as imported by VERA (`Import_ROSA_File/Data`): per lead, the planned
    target and entry point (`Trajectory.xml`: `Location` holds them in that order, `DefinitionIdentifier`
    says which lead each belongs to) and its name (`ElectrodeDefinition.xml`).

    A plan knows where each lead was aimed, not where its contacts are, so the lead is given as points
    every `step_mm` along the whole planned trajectory, target (num 1, the deepest) to entry: a dense
    line for the registration, which covers the contacts whatever their pitch. Its nums are therefore
    positions along the plan, not contact numbers - contact numbers come from the CT, and counts from
    the recording (counts.source "channels") or nowhere ("none"), never from this reference.

    Only the files' names and trajectories are used. VERA's ElectrodeDefinition also holds NElectrodes
    and Spacing, typed in VERA by its user (a .ros file has neither): they are ignored. VERA writes the
    .ros points rotated to RAS, and puts first the one closer to the ROSA origin as the target; on the
    UAB plans checked, that was contact 1 for every lead. Coordinates stay in the ROSA planning
    frame: frame "other".
    """
    traj, defs = rosa_files(path)
    ids = np.asarray(_vera_field(traj, "DefinitionIdentifier"), int).ravel()
    loc = np.asarray(_vera_field(traj, "Location"), float).reshape(-1, 3)
    leads = _vera_field(defs, "Definition")
    leads = [leads] if isinstance(leads, dict) else leads
    if len(ids) != len(loc):
        raise ValueError(f"{traj}: {len(ids)} identifiers for {len(loc)} points")
    names, xyz = [], []
    for k, lead in enumerate(leads, start=1):
        pts = loc[ids == k]
        if len(pts) != 2 or lead.get("Type", "Depth") != "Depth":
            continue                                   # grids/strips, or a lead without a trajectory
        target, entry = pts
        n = max(int(np.linalg.norm(entry - target) // step_mm) + 1, 2)
        shaft = rosa_shaft_name(lead["Name"])
        for i, p in enumerate(np.linspace(target, entry, n), start=1):
            names.append(f"{shaft}{i}")
            xyz.append(p)
    return _frame(names, np.array(xyz).reshape(-1, 3))


def rosa_counts(path):
    """{lead: NElectrodes} of a ROSA plan imported by VERA (`read_rosa`), leads named as there.

    The count is typed in VERA by its user, so it is not a contact count to place contacts with:
    it only breaks a tie between electrode models the CT fits equally (`shafts.fit_model`).
    """
    _, defs = rosa_files(path)
    leads = _vera_field(defs, "Definition")
    leads = [leads] if isinstance(leads, dict) else leads
    return {rosa_shaft_name(d["Name"]): int(d["NElectrodes"]) for d in leads
            if d.get("Type", "Depth") == "Depth" and d.get("NElectrodes")}


# ---------------------------------------------------------------------------
# names and counts onto the detected contacts
# ---------------------------------------------------------------------------

def reverse_leads(det, matches, leads, reference_leads=None):
    """Number the named `leads` from their other end: slot 1 becomes the contact that was last.

    For a lead the CT orients wrongly, typically one whose tip lies at the brain's surface (a
    temporal-pole target), so that the depth rule takes the tip for the outer end. Only the contacts
    seen in the CT (`detected`, `interpolated`) are kept: what `track_in_ct` followed past the old
    outer end lies at the new deep end, where it was bone rather than lead on the one patient met
    (UAB patient P14, LTP-Occ). `fill_deep` and the external candidates then work from the new ends.
    Returns (det, matches), `matches` with a `reversed` column. A lead of the reference that this
    run left unmatched is skipped (the QC lists it as NOT MATCHED); a name that is not a lead of
    `reference_leads` at all is an error, a typo in the configuration.

    >>> det = pd.DataFrame({"shaft": [1, 1, 1, 2], "slot": [1, 2, 3, 1],
    ...                     "kind": ["detected", "detected", "tracked", "detected"]})
    >>> m = pd.DataFrame({"shaft": [1, 2], "ref_shaft": ["A", "B"], "same_direction": [False, True]})
    >>> d, m2 = reverse_leads(det, m, ["A"])
    >>> d[d.shaft == 1].sort_values("slot").index.tolist(), m2.same_direction.tolist(), m2.reversed.tolist()
    ([1, 0], [True, True], [True, False])
    """
    leads = list(leads or [])
    matches = matches.assign(reversed=matches.ref_shaft.isin(leads))
    known = set(matches.ref_shaft) if reference_leads is None else set(reference_leads)
    unknown = sorted(set(leads) - known)
    if unknown:
        raise ValueError(f"naming.reverse: {unknown} not among the leads of the reference {sorted(known)}")
    sids = set(matches.shaft[matches.reversed])
    keep = ~det.shaft.isin(sids) | det.kind.isin(["detected", "axial", "interpolated"])
    det = det[keep].copy()
    for sid in sids:
        rows = det.index[det.shaft == sid]
        det.loc[rows, "slot"] = det.loc[rows, "slot"].rank(ascending=False, method="first").astype(int)
    matches.loc[matches.reversed, "same_direction"] = ~matches.loc[matches.reversed, "same_direction"].astype(bool)
    return det, matches


def belongs_elsewhere(ref, M, matches, tol_mm=3.0):
    """f(point, shaft) -> True when the reference, carried into the native frame by `M`, places no contact
    of the shaft's own lead (`matches`) within `tol_mm` of the point and a contact of another lead within
    it: a slot `shafts.fill_deep` must not add. Two leads that cross or meet keep their contacts near each
    other's (ans026: ROP's contact 2 lies 0.9 mm from RTPO's contact 4, 0.1 mm from the reference's
    ROP2), so only the reference's own contacts can say whose a slot is; the tolerance is
    `complete_from_reference`'s, which a registered reference stays within. A shaft no lead names: False.

    >>> ref = pd.DataFrame(dict(shaft=["A", "A", "B"], num=[1, 2, 1], x=[0.0, 5.0, -6.0], y=0.0, z=0.0))
    >>> f = belongs_elsewhere(ref, np.eye(4), pd.DataFrame(dict(shaft=[1, 2], ref_shaft=["A", "B"])))
    >>> f(np.array([-5.0, 0, 0]), 1), f(np.array([-2.0, 0, 0]), 1), f(np.array([-5.0, 0, 0]), 2)
    (True, False, False)
    """
    RP = _apply(np.linalg.inv(np.asarray(M, float)), ref[["x", "y", "z"]].to_numpy(float))
    rlead = ref.shaft.to_numpy()
    lead_of = dict(zip(matches.shaft, matches.ref_shaft))

    def elsewhere(point, shaft):
        lead = lead_of.get(shaft)
        if lead is None:
            return False
        d = np.linalg.norm(RP - np.asarray(point, float), axis=1)
        own, other = d[rlead == lead], d[rlead != lead]
        return bool((not len(own) or own.min() > tol_mm) and len(other) and other.min() <= tol_mm)
    return elsewhere


def directions_from_contacts(contacts, ref, M, matches):
    """`matches` with `same_direction` measured on the contacts as `name` leaves them (`apply_names`,
    after `place_by_hand`): True when a lead's contact numbers grow along the lead the way the reference's
    do. The flag `match_shafts` sets is the matched shaft's slot order at the time it was matched, which
    the later steps can turn round: a seed rescued from the depth filter (`rescue_filtered`) is grown
    and oriented again after it was matched (Brno sub-141 H: numbered as the workbook, flagged opposite;
    reversed by `naming.reverse`, flagged as agreeing), and a tube replaces the shaft.

    The contacts of a lead (`external` ones left out), carried into the reference frame by `M`, are
    projected on the reference lead's principal axis, oriented from its lowest number to its highest;
    the flag is the sign of the correlation between their numbers and those positions (of the two
    positions with two contacts). A lead with fewer than two contacts on either side keeps its flag.

    >>> ref = pd.DataFrame(dict(shaft="A", num=[1, 2, 3], x=[0.0, 3.5, 7.0], y=0.0, z=0.0))
    >>> m = pd.DataFrame(dict(shaft=[1], ref_shaft=["A"], same_direction=[False]))
    >>> c = pd.DataFrame(dict(shaft_name="A", number=[1, 2, 3], kind="detected", x=[0.2, 3.6, 7.1], y=0.0, z=0.0))
    >>> directions_from_contacts(c, ref, np.eye(4), m).same_direction.tolist()
    [True]
    >>> directions_from_contacts(c.assign(number=[3, 2, 1]), ref, np.eye(4), m).same_direction.tolist()
    [False]
    """
    out = matches.copy()
    if out.empty or ref is None or ref.empty or contacts.empty:
        return out
    named = contacts[(contacts.shaft_name.astype(str) != "") & (contacts.kind != "external")]
    flags = []
    for lead, old in zip(out.ref_shaft, out.same_direction):
        g = named[named.shaft_name.astype(str) == str(lead)].sort_values("number")
        h = ref[ref.shaft == lead].sort_values("num")
        R = h[["x", "y", "z"]].to_numpy(float)
        if len(g) < 2 or len(R) < 2 or np.allclose(R[0], R[-1]):
            flags.append(bool(old))
            continue
        w = np.linalg.svd(R - R.mean(0), full_matrices=False)[2][0]
        w = w if (R[-1] - R[0]) @ w > 0 else -w
        t = (_apply(np.asarray(M, float), g[["x", "y", "z"]].to_numpy(float)) - R[0]) @ w
        if len(t) >= 3 and np.ptp(t) > 0 and np.ptp(g.number.to_numpy(float)) > 0:
            flags.append(bool(np.corrcoef(g.number.to_numpy(float), t)[0, 1] > 0))
        else:
            flags.append(bool(t[-1] > t[0]))
    out["same_direction"] = flags
    return out


def apply_names(det, matches, counts=None, recorded=None, name_format="{shaft}{num}", external_max=0,
                models=None):
    """Named contact table from detected shafts and matches.

    `counts` maps reference shaft name -> contact count (e.g. the reference's own
    highest number, or the recording's); named shafts are extended into / cut back
    from the bolt to that count by `shafts.extend_to_count`. `recorded` maps shaft
    name -> set of recorded contact numbers, reported per contact. Unmatched shafts
    are kept, named `unnamed<id>_<slot>`.

    `external_max` adds that many contacts PAST the end of every named lead, marked
    `kind="external"`: CANDIDATES, in the bolt and the bone, where no contact is
    visible. Whoever reads the recording keeps the ones that were actually recorded
    and ignores the rest - they cost nothing to whoever does not need them.

    Past the end of WHAT depends on the lead. With no known count, past the last
    contact seen in the CT: nothing says where the lead ends, which is the usual
    case with a ROSA plan (trajectories, not counts). With a count - from a fitted
    electrode model, or from the recording - past that count, because the count can
    still be one size short: a model that fits the visible metal of a 12-contact
    lead as a 10-contact one of the same family places its two missing contacts
    exactly where these candidates go.

    `models` (the catalogue the shafts' `model` names come from) spaces the contacts added on a lead
    whose model is not evenly spaced as that model does (`shafts.extend_to_count`); without it they
    are spaced by the lead's `pitch_mm`.
    """
    from . import shafts as _shafts
    names = dict(zip(matches.shaft, matches.ref_shaft))
    if counts or external_max:
        # extend_to_count renumbers the shafts 1..N in this order, and is called twice below, so the
        # ids are translated once here and restored after - otherwise a det whose ids are not already
        # 1..N (the rescued shafts of pipeline.step_name) would come back with names on the wrong shaft
        ids = sorted(det.shaft.unique())
        fwd = {sid: i for i, sid in enumerate(ids, start=1)}
        det = det.assign(shaft=det.shaft.map(fwd))
        named = {fwd[sid]: n for sid, n in names.items() if sid in fwd}
        if counts:
            det = _shafts.extend_to_count(det, {sid: counts[n] for sid, n in named.items() if n in counts},
                                          models=models)
        if external_max:
            # after the count has been applied, so "past the end" means past the model's last
            # contact on a lead that has one, and past the last contact seen on a lead that has none
            found = det.groupby("shaft").size()
            det = _shafts.extend_to_count(det, {sid: int(found[sid]) + int(external_max)
                                                for sid in named},
                                          kind="external", models=models)
        det = det.assign(shaft=det.shaft.map({i: sid for sid, i in fwd.items()}))
    out = det.copy()
    out["shaft_name"] = out.shaft.map(names)
    out["name"] = [contact_name(n, k, name_format) if isinstance(n, str) else f"unnamed{s}_{k}"
                   for n, s, k in zip(out.shaft_name, out.shaft, out.slot)]
    if recorded is not None:
        out["recorded"] = [isinstance(n, str) and k in recorded.get(n, set())
                           for n, k in zip(out.shaft_name, out.slot)]
    fit = dict(zip(matches.shaft, matches.mean_mm))
    out["match_mm"] = out.shaft.map(fit)
    passes = dict(zip(matches.shaft, matches.match_pass)) if "match_pass" in matches else {}
    out["match_pass"] = out.shaft.map(passes)
    return out.rename(columns={"slot": "number", "shaft": "detected_shaft"})


def split_known_lead(name, leads):
    """A channel name split into (lead, contact number) knowing the leads there are: the lead is the
    longest of `leads` the name starts with, the rest being a contact number (1 to MAX_CONTACTS).
    A lead whose name ends with a digit is expected with its number on two digits, as `contact_name`
    writes it (`L101` is contact 1 of `L1`, `L11` contact 11 of `L` when both leads exist). A name no
    lead explains is read by `split_contact`.

    >>> leads = {"L", "L1", "B'"}
    >>> [split_known_lead(n, leads) for n in ("L101", "L11", "L112", "B'3", "ECG1")]
    [('L1', 1), ('L', 11), ('L1', 12), ("B'", 3), ('ECG', 1)]
    >>> split_known_lead("L11", {"L1"})
    ('L1', 1)
    """
    name = str(name).strip()
    hits = [(lead, name[len(lead):]) for lead in leads or ()
            if lead and name.startswith(lead) and name[len(lead):].isdigit()
            and 0 < int(name[len(lead):]) <= MAX_CONTACTS]
    if not hits:
        return split_contact(name)
    padded = [(lead, rest) for lead, rest in hits if not lead[-1].isdigit() or len(rest) == 2]
    lead, rest = max(padded or hits, key=lambda h: len(h[0]))
    return lead, int(rest)


def recorded_from_channels(path, leads=None):
    """shaft -> set of contact numbers, from a BIDS channels.tsv (SEEG/ECOG rows) or
    any one-column list of channel names. Bipolar names (`A1-A2`) contribute both.

    A name is a bipolar pair only when both halves are contacts of one lead: lead names may hold a
    hyphen themselves (UAB's `LTP-Occ1`), which a split on every hyphen read as lead `Occ`.

    `leads` (the lead names of the naming reference) says where a lead's name ends when it ends with
    a digit (`split_known_lead`): without it `L101`, contact 1 of `L1`, is read as contact 101 of a
    lead `L`, and the contact count of that lead then stopped the run as an error of the reference.

    >>> import io
    >>> recorded_from_channels(io.StringIO("name\\nLTP-Occ1\\nLTP-Occ2\\nA1-A2\\nB'3\\n"))
    {'LTP-Occ': {1, 2}, 'A': {1, 2}, "B'": {3}}
    >>> recorded_from_channels(io.StringIO("name\\nL101\\nL102-L103\\nL201\\n"), leads={"L1", "L2"})
    {'L1': {1, 2, 3}, 'L2': {1}}
    """
    split = (lambda n: split_known_lead(n, leads)) if leads else split_contact
    df = pd.read_csv(path, sep="\t")
    if "type" in df:
        df = df[df.type.astype(str).str.upper().isin(["SEEG", "ECOG"])]
    names = df["name"] if "name" in df else df.iloc[:, 0]
    out = {}
    for n in names.astype(str):
        parts = [split(p) for p in n.split("-")] if is_bipolar_name(n) else [split(n)]
        for sp in parts:
            if sp:
                out.setdefault(sp[0], set()).add(sp[1])
    return out
