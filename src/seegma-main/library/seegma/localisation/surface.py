"""surface.py — grids and strips: contacts laid on the cortex rather than pushed into it.

The depth pipeline finds a lead as a straight row of CT peaks (`shafts`), which a grid is not (a sheet of
contacts) and a strip seldom is (it follows the curve of the cortex). Both are placed here from a reference
that places every contact (a VERA project, a contact table), which also gives their names and numbers: the
reference's contacts are moved onto the metal of the CT near them.

How one lead is placed (`place_lead`):

1. the CT's local maxima above the run's metal threshold around the lead (`metal_peaks`), less those of
   the depth leads already named;
2. the reference's contacts moved by the translations that put most of them on a peak (each contact's
   offset to each peak near it is tried), then by the rigid fit to the peaks they land on; the few best
   translations go through step 3, and the one that pairs the most contacts is kept: a move needs half of
   them paired, and with fewer than three pairs the reference stays where it is, its contacts paired with
   the peaks right under them;
3. each contact paired with one peak at most, within `gate` x the lead's spacing (one peak per contact,
   `linear_sum_assignment`). The pairs bend the reference's layout: a thin-plate spline of their
   displacement, over the lead's own coordinates (the distance along a strip, the plane of a grid), moves
   the contacts without a peak with their neighbours. Repeated until the pairs stop changing;
4. a contact paired with a peak sits on it (`kind = "surface"`), the others where the bent layout puts
   them (`"surface-interpolated"`).

The positions of contacts.tsv are the metal's. The CT is taken after the implantation and the T1 before it:
under a grid the brain sinks, so in the T1's frame the metal lies inside the cortex (ang003: 53 and 81 % of the
two grids' contacts in cortex or white matter, VERA's projected positions 4.2-4.6 mm further out). The `anat`
step therefore labels a grid or strip contact, and places it in MNI, at its projection onto the brain's
envelope, the brain with its sulci filled where a grid rests on the gyral crowns (`project_to_envelope`;
`[surface] project`).

A grid or strip placed by hand (`[naming] manual` with `surface = 1`; a grid also with its `rows`) goes
through steps 3 and 4 with its numbered clicks as the first pairs: laid out as the reference's contacts
when the reference has the lead, on `rows` evenly spaced rows numbered row after row otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

SURFACE_KINDS = ("surface", "surface-interpolated")


def spacing(P):
    """Median distance from each contact to its nearest neighbour (NaN for fewer than two)."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return float("nan")
    return float(np.median(cKDTree(P).query(P, k=2)[0][:, 1]))


def lead_shape(P, slack=1.3, max_cos=0.5, min_corners=3):
    """'grid' when the contacts `P` (one lead of the reference, any order) form a sheet, else 'line'.

    A contact of a grid has two neighbours in directions at right angles (one in its row, one in its column);
    the neighbours of a contact of a lead or of a strip lie along it, however unevenly it is spaced (Ad-Tech's
    leads with their first contacts closer, UAB ans018) or however it bends. A neighbour is a contact within
    `slack` x the distance to the nearest one; two directions count when their cosine is under `max_cos`, and
    `min_corners` contacts must have such neighbours. A strip cannot be told from a depth lead this way, nor by
    its spacing (UAB implants depth leads spaced 10 mm, as strips are), nor by its depth under the brain
    mask's surface (ans018's basal temporal strip: 10.6 mm, a median): strips are named in `[surface] leads`.

    >>> g = np.array([[x, y, 0.] for y in (0, 10) for x in range(0, 40, 10)])
    >>> uneven = np.array([[0, 0, z] for z in (0, 3, 6, 11, 16, 21)], float)
    >>> lead_shape(g), lead_shape(g[:4]), lead_shape(uneven)
    ('grid', 'line', 'line')
    """
    P = np.asarray(P, float)
    if len(P) < 4:
        return "line"
    tree = cKDTree(P)
    d = tree.query(P, k=2)[0][:, 1]
    corners = 0
    for i, near in enumerate(tree.query_ball_point(P, slack * np.maximum(d, 1e-6))):
        v = P[[j for j in near if j != i]] - P[i]
        if len(v) < 2:
            continue
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        c = np.abs(v @ v.T)
        corners += bool((c[np.triu_indices(len(v), 1)] < max_cos).any())
    return "grid" if corners >= min_corners else "line"


def drop_aliases(ref, tol_mm=0.5, prefer=()):
    """`ref` without the leads every contact of which is another lead's: VERA lists a grid under two
    names (GRID-Gray and Ant-Inf-Grid), two strips again as one (STRIP), a depth lead under its model's
    name too. Of two leads with the same contacts the one the recording names (`prefer`, the leads of its
    channels) is kept, else the one listed first; a lead made of the contacts of several is dropped before
    them. Returns (ref, {dropped lead: [the leads holding its contacts]}).

    >>> r = pd.DataFrame(dict(shaft=list("AABBCCCCDD"), num=[1, 2, 1, 2, 1, 2, 3, 4, 1, 2],
    ...                       x=[0., 1, 5, 6, 0, 1, 5, 6, 5, 6], y=0., z=0.))
    >>> kept, dropped = drop_aliases(r)
    >>> sorted(kept.shaft.unique()), dropped
    (['A', 'B'], {'C': ['A', 'B'], 'D': ['B']})
    >>> drop_aliases(r, prefer={"D"})[1]
    {'C': ['A', 'D'], 'B': ['D']}
    """
    if ref is None or ref.empty:
        return ref, {}
    leads = list(dict.fromkeys(ref.shaft))
    xyz = {lead: ref.loc[ref.shaft == lead, ["x", "y", "z"]].to_numpy(float) for lead in leads}

    def holders(lead, among):
        pts = np.vstack([xyz[m] for m in among])
        owner = np.concatenate([[m] * len(xyz[m]) for m in among])
        d, i = cKDTree(pts).query(xyz[lead])
        return (d <= tol_mm).all(), {str(m) for m in owner[i]}

    kept, gone = list(leads), []
    prefer = set(prefer)
    for lead in sorted(leads, key=lambda k: (k in prefer, -len(xyz[k]), -leads.index(k))):
        others = [m for m in kept if m != lead]
        if others and holders(lead, others)[0]:
            kept.remove(lead)
            gone.append(lead)
    dropped = {str(lead): sorted(holders(lead, kept)[1], key=leads.index) for lead in gone}
    return ref[ref.shaft.isin(kept)].reset_index(drop=True), dropped


def surface_leads(ref, grids=True, leads=()):
    """Lead -> 'grid' or 'line' for the leads of `ref` placed on the cortex: every grid (`lead_shape`)
    when `grids`, and the leads named in `leads` (strips; a grid named there is a grid all the same).
    A name of `leads` the reference lacks is left to the caller to report."""
    if ref is None or ref.empty:
        return {}
    out = {}
    for lead, g in ref.groupby("shaft", sort=False):
        shape = lead_shape(g[["x", "y", "z"]].to_numpy(float))
        if (grids and shape == "grid") or lead in set(leads):
            out[lead] = shape
    return out


def layout(P, nums, shape):
    """The lead's own coordinates: the distance along the contacts in number order (a strip, a line),
    the two first principal axes (a grid). `P` in any frame, `nums` their numbers."""
    P = np.asarray(P, float)
    if shape == "grid":
        c = P - P.mean(0)
        return c @ np.linalg.svd(c, full_matrices=False)[2][:2].T
    order = np.argsort(nums)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[order], axis=0), axis=1))]
    u = np.empty(len(P))
    u[order] = s
    return u[:, None]


def grid_layout(n, rows):
    """(row, column) of contacts 1..n on `rows` rows numbered row after row, one unit apart: the layout
    of a grid placed by hand that the reference lacks. A single row is a strip (its contact numbers).

    >>> grid_layout(6, 2).tolist()
    [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
    """
    n, rows = int(n), max(int(rows), 1)
    if rows == 1:
        return np.arange(n, dtype=float)[:, None]
    if n % rows:
        raise ValueError(f"a grid of {n} contacts cannot have {rows} rows of the same length")
    k = np.arange(n)
    return np.column_stack([k // (n // rows), k % (n // rows)]).astype(float)


def bend(prior, u, anchors, smoothing=0.0):
    """`prior` (n x 3) moved by the displacement the anchors {index: position} give, spread over the
    lead's coordinates `u` (n x d) by a thin-plate spline with an affine part. Too few anchors for that
    (d + 1, not all in a line on a grid): moved by their mean displacement; none: `prior` itself."""
    prior, u = np.asarray(prior, float), np.asarray(u, float)
    if not anchors:
        return prior.copy()
    idx = np.array(sorted(anchors))
    disp = np.array([anchors[i] for i in idx], float) - prior[idx]
    A = np.column_stack([u[idx], np.ones(len(idx))])
    if len(idx) <= u.shape[1] or np.linalg.matrix_rank(A, tol=1e-6 * max(1.0, np.abs(u).max())) < u.shape[1] + 1:
        return prior + disp.mean(0)
    f = RBFInterpolator(u[idx], disp, kernel="thin_plate_spline", degree=1, smoothing=smoothing)
    return prior + f(u)


def _translations(R, P, radius, tol, normal=None, keep=5, apart=None):
    """The translations putting the most points of R within `tol` of a point of P (ties: the closer fit,
    then the shorter move), tried from every offset of a point of R to a point of P within `radius`; the
    best `keep`, each more than `apart` (default `tol`) from the better ones, the null translation first.
    With a grid's `normal`, distances along it count half: VERA projects a grid's contacts onto the pial
    surface, along the normal, while a shift by one row or column, the other fit a regular grid offers,
    lies in its plane."""
    W = np.eye(3) if normal is None else np.eye(3) - 0.5 * np.outer(normal, normal)
    tree = cKDTree(P @ W)
    tries = [P[j] - R[i] for i, near in enumerate(cKDTree(P).query_ball_point(R, radius)) for j in near]
    scored = []
    for t in tries:
        d = tree.query((R + t) @ W)[0]
        on = d <= tol
        scored.append(((int(on.sum()), -float(d[on].sum()), -float(np.linalg.norm(t))), t))
    scored.sort(key=lambda x: x[0], reverse=True)
    out, apart = [np.zeros(3)], tol if apart is None else apart
    for _, t in scored:
        if len(out) > keep:
            break
        if all(np.linalg.norm(t - o) > apart for o in out):
            out.append(t)
    return out


def _rigid(R, P, tol, iters=10):
    """R moved rigidly onto the points of P each of its points lies within `tol` of, refitted `iters` times."""
    from .naming import _similarity
    tree, X = cKDTree(P), R.copy()
    for _ in range(iters):
        d, j = tree.query(X)
        on = d <= tol
        if on.sum() < 3:
            break
        _, rot, _ = _similarity(R[on], P[j[on]], allow_reflection=False)
        X = R @ rot.T + (P[j[on]].mean(0) - R[on].mean(0) @ rot.T)
    return X


def _pair(X, P, gate):
    """{index of X: index of P}, one peak per contact, the pairs within `gate` that minimise the summed distance."""
    if not len(P) or not len(X):
        return {}
    D = np.linalg.norm(X[:, None, :] - P[None, :, :], axis=2)
    big = 1e6
    rows, cols = linear_sum_assignment(np.where(D <= gate, D, big))
    return {int(r): int(c) for r, c in zip(rows, cols) if D[r, c] <= gate}


def _off_sheet(u, i, point, pairs, peaks, unit, reach=1.6):
    """How far `point` lies from the plane (a grid) or the line (a strip) through the peaks of contact i's
    paired neighbours within `reach` layout steps; 0 when they are too few to say."""
    tree = cKDTree(u)
    near = [h for h in tree.query_ball_point(u[i], reach * unit) if h in pairs and h != i]
    d = u.shape[1]
    A = np.column_stack([u[near], np.ones(len(near))]) if near else np.empty((0, d + 1))
    if len(near) < d + 1 or np.linalg.matrix_rank(A, tol=1e-6 * unit) < d + 1:
        return 0.0
    Q = np.array([peaks[pairs[h]] for h in near])
    c = Q.mean(0)
    axes = np.linalg.svd(Q - c, full_matrices=False)[2][:d]
    r = point - c
    return float(np.linalg.norm(r - (r @ axes.T) @ axes))


def _odd_pairs(u, pairs, peaks, tol):
    """The pairs whose peak lies more than `tol` off the sheet (a grid) or the line (a strip) through the peaks
    of its paired neighbours: a contact the CT does not show paired with the bone a few mm over it."""
    unit = spacing(u)
    return {i for i, j in pairs.items() if _off_sheet(u, i, peaks[j], pairs, peaks, unit) > tol}


def _grow(u, X, pairs, peaks, tol, max_angle=45.0, slack=0.3):
    """`pairs` grown one step of the lead at a time, from its paired contacts to their unpaired neighbours on
    the layout `u`: a grid bulges between the contacts it was pinned by (three clicked corners leave its middle
    10 mm off the plane through them), which no displacement spread from its edges predicts. An unpaired
    contact j next to a paired contact i is looked for one step from i's peak: the step the lead takes from
    the paired contact on i's other side (straight on), else the step a plane fitted to i's paired
    neighbours gives, else that of the current positions `X`. Its peak is the free one each such step
    reaches within `max_angle` degrees and `slack` x its length, nearest the steps' ends, and no more than
    `tol` off the sheet of its paired neighbours (`_off_sheet`). The contacts with the most paired
    neighbours go first."""
    pairs, used = dict(pairs), set(pairs.values())
    unit = spacing(u)
    if not unit > 0 or not len(peaks):
        return pairs
    tree = cKDTree(u)
    tried = {}
    while True:
        best = None
        for j in range(len(u)):
            if j in pairs:
                continue
            nb = [i for i in tree.query_ball_point(u[j], 1.5 * unit) if i in pairs]
            if nb and tried.get(j, 0) < len(nb) and (best is None or len(nb) > len(best[1])):
                best = (j, nb)
        if best is None:
            return pairs
        j, nb = best
        tried[j] = len(nb)
        steps = []
        for i in nb:
            Pi = peaks[pairs[i]]
            back = [h for h in tree.query_ball_point(2 * u[i] - u[j], 0.25 * unit) if h in pairs]
            if back:
                step = Pi - peaks[pairs[back[0]]]
            else:
                near = [h for h in tree.query_ball_point(u[i], 2.5 * unit) if h in pairs]
                A = np.column_stack([u[near], np.ones(len(near))])
                if len(near) > u.shape[1] and np.linalg.matrix_rank(A, tol=1e-6 * unit) == u.shape[1] + 1:
                    J = np.linalg.lstsq(A, np.array([peaks[pairs[h]] for h in near]), rcond=None)[0][:-1]
                    step = (u[j] - u[i]) @ J
                else:
                    step = X[j] - X[i]
            steps.append((Pi, step))
        ok = np.ones(len(peaks), bool)
        ok[list(used)] = False
        cost = np.zeros(len(peaks))
        for Pi, step in steps:
            d = peaks - Pi
            length = np.linalg.norm(d, axis=1)
            L = np.linalg.norm(step)
            cos = (d @ step) / np.maximum(length * L, 1e-9)
            ok &= (np.abs(length - L) <= slack * L) & (cos >= np.cos(np.radians(max_angle)))
            cost += np.linalg.norm(peaks - (Pi + step), axis=1)
        for k in np.flatnonzero(ok)[np.argsort(cost[ok])][:3]:
            if _off_sheet(u, j, peaks[k], pairs, peaks, unit) <= tol:
                pairs[j] = int(k)
                used.add(int(k))
                break


def _settle(X, u, anchors, peaks, gate, tol, iters=8):
    """Pairs and positions from a first placement `X` (its own prior): each contact paired with a peak within
    `gate` (`_pair`), the pairs off the sheet of their neighbours dropped (`_odd_pairs`), the layout bent
    through the pairs and the `anchors` {index: clicked position} (`bend`), until the pairs stop changing;
    then grown one step at a time from the pairs (`_grow`) and settled again, three times at most."""
    pairs, prior = {}, X.copy()
    for _ in range(3):
        for _ in range(iters):
            new = _pair(X, peaks, gate)
            for i in _odd_pairs(u, new, peaks, tol):
                new.pop(i)
            if new == pairs:
                break
            pairs = new
            X = bend(prior, u, {**{i: p for i, p in anchors.items() if i not in pairs},
                                **{i: peaks[j] for i, j in pairs.items()}})
        grown = _grow(u, X, pairs, peaks, tol)
        if len(grown) == len(pairs):
            break
        pairs = grown
        X = bend(prior, u, {**{i: p for i, p in anchors.items() if i not in pairs},
                            **{i: peaks[j] for i, j in pairs.items()}})
    return pairs, X


def place_lead(R, nums, shape, peaks, values=None, gate=0.45, search_mm=20.0, iters=8, clicks=None, u=None,
               threshold=None):
    """Positions of one grid or strip and whether each lies on a peak.

    R: (n, 3) the reference's contacts in native mm (or, for a lead placed by hand that the reference
    lacks, any layout of its contacts: `clicks` then place it); nums: their numbers; shape: 'grid' or
    'line'; peaks: (m, 3) CT maxima in native mm, `values` their intensities, kept from halfway between the
    metal `threshold` and the brightest of them (both needed for that). `clicks` {number: position}
    are placed first (a lead placed by hand): they skip the search for a translation (step 2) and pair with
    the peak nearest them. `u`: the lead's coordinates, `layout(R, nums, shape)` by default.

    Returns (xyz (n, 3), on_peak (n,) bool, info dict)."""
    R = np.asarray(R, float)
    nums = np.asarray(nums)
    n = len(R)
    u = layout(R, nums, shape) if u is None else np.asarray(u, float)
    s = spacing(R) if clicks is None else float("nan")
    peaks = np.asarray(peaks, float).reshape(-1, 3)
    index = {int(k): i for i, k in enumerate(nums)}
    anchors = {index[int(k)]: np.asarray(p, float) for k, p in (clicks or {}).items() if int(k) in index}
    if anchors:
        X = bend(R, u, anchors)
        s = spacing(X)
    else:
        X = R.copy()
    g = gate * s
    if len(peaks) and values is not None and threshold is not None:
        # the contacts are the brightest metal around them: the bone a grid or strip lies on reaches the metal
        # threshold too (ang003, ans018: peaks of 1,300-1,700 under a threshold of 1,250, the contacts'
        # 2,500-2,800 on a CT clipped at 3,071). Halfway from the threshold to the box's brightest peaks
        values = np.asarray(values, float)
        floor = threshold + 0.5 * (float(np.percentile(values, 99)) - threshold)
        bright, faint = peaks[values >= floor], peaks[values < floor]
    else:
        bright, faint = peaks, np.empty((0, 3))
    tol = max(0.3 * s, 2.0)
    if len(bright) and not anchors:
        # several shifts are tried through the whole pairing: a regular grid whose reference is a little
        # stretched lines up as many contacts one column off as in place (ang003's Ant-Inf-Grid, 5 mm apart,
        # placed one column off: 28 of 32 on metal, against 32). The shift that pairs the most wins, the
        # smaller move on a tie. A move needs half of the contacts paired: ans018's LBT, with no metal of its
        # own along it, was moved 35 mm onto three peaks
        normal = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][2] if shape == "grid" else None
        need, best = max(3, int(np.ceil(n / 2))), None
        for t in _translations(X, bright, search_mm, max(0.3 * s, 1.0), normal, apart=0.5 * s):
            X0 = _rigid(X + t, bright, g) if np.any(t) else X.copy()
            pairs, Xs = _settle(X0, u, anchors, bright, g, tol, iters)
            key = (len(pairs), -float(np.linalg.norm(t)))
            if (not np.any(t) or len(pairs) >= need) and (best is None or key > best[0]):
                best = (key, pairs, Xs)
        pairs, X = best[1], best[2]
        if len(pairs) < 3:
            # too little to bend the layout on: the reference where it is, its contacts with a peak under them
            X = R.copy()
            pairs = _pair(X, bright, g)
    else:
        pairs, X = _settle(X, u, anchors, bright, g, tol, iters)
    # a disc between two slices peaks under the floor (a bead half a voxel off: 1,676 against 2,650): a
    # contact still without a peak takes a faint one where its paired neighbours put it, on their sheet
    pool = np.vstack([bright, faint])
    if len(faint) and len(pairs):
        tree, near = cKDTree(faint), max(0.3 * s, 1.0)
        taken = set()
        for i in sorted(set(range(n)) - set(pairs)):
            dd, kk = tree.query(X[i], k=min(3, len(faint)), distance_upper_bound=near)
            for d, k in zip(np.atleast_1d(dd), np.atleast_1d(kk)):
                if np.isfinite(d) and int(k) not in taken and _off_sheet(u, i, faint[k], pairs, pool, spacing(u)) <= tol:
                    pairs[i] = len(bright) + int(k)
                    taken.add(int(k))
                    break
    on = np.zeros(n, bool)
    for i, j in pairs.items():
        X[i], on[i] = pool[j], True
    info = dict(shape=shape, contacts=n, on_metal=int(on.sum()), spacing_mm=round(s, 2),
                moved_mm=round(float(np.median(np.linalg.norm(X - R, axis=1))), 2) if clicks is None else None)
    return X, on, info


def metal_peaks(ct, vox2t1, threshold, points, margin_mm=20.0, sigma_mm=0.5, min_sep_mm=1.5):
    """The CT's maxima above `threshold` within `margin_mm` of `points` (native mm), in native mm, with
    their intensities: `detect.detect_peaks` on the box around the points, without the brain mask (a
    grid lies under the bone, often outside the dilated mask)."""
    import nibabel as nib

    from .detect import detect_peaks
    P = np.asarray(points, float)
    v = nib.affines.apply_affine(np.linalg.inv(vox2t1), P)
    zooms = np.linalg.norm(np.asarray(vox2t1, float)[:3, :3], axis=0)
    lo = np.maximum(np.floor(v.min(0) - margin_mm / zooms).astype(int), 0)
    hi = np.minimum(np.ceil(v.max(0) + margin_mm / zooms).astype(int) + 1, ct.shape[:3])
    if np.any(hi - lo < 3):
        return np.empty((0, 3)), np.empty(0)
    box = np.asarray(ct[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], np.float32)
    coords, vals, _ = detect_peaks(box, np.ones(box.shape, bool), zooms, sigma_mm=sigma_mm, min_sep_mm=min_sep_mm,
                                   threshold=threshold)
    if not len(coords):
        return np.empty((0, 3)), np.empty(0)
    pts = nib.affines.apply_affine(vox2t1, coords + lo)
    keep = cKDTree(P).query(pts)[0] <= margin_mm
    return pts[keep], np.asarray(vals)[keep]


def _drop_along(contacts, lead, xyz, near_mm=2.0):
    """`contacts` without the lead's earlier contacts and without the unnamed shafts lying on `xyz` (a row
    of a grid the shaft step took for a lead), and the ids of those shafts."""
    unnamed = contacts.shaft_name.isna() | (contacts.shaft_name.astype(str) == "")
    tree, gone = cKDTree(xyz), []
    for sid, g in contacts[unnamed].groupby("detected_shaft"):
        if np.median(tree.query(g[["x", "y", "z"]].to_numpy(float))[0]) < near_mm:
            gone.append(sid)
    drop = (contacts.shaft_name.astype(str) == lead) | (unnamed & contacts.detected_shaft.isin(gone))
    return contacts[~drop], [int(s) for s in gone]


def _rows(contacts, lead, nums, xyz, kinds, on, next_id):
    from .naming import MANUAL_COLUMNS
    order = np.argsort(nums)
    kinds = np.asarray(kinds)[order]
    values = dict(detected_shaft=next_id, number=np.asarray(nums)[order], x=xyz[order, 0], y=xyz[order, 1],
                  z=xyz[order, 2], kind=kinds, interpolated=kinds == "surface-interpolated",
                  n_peaks=np.asarray(on, int)[order], model="", model_n=0, shaft_name=lead,
                  name=[f"{lead}{int(k)}" for k in np.asarray(nums)[order]], pitch_mm=spacing(xyz))
    columns = list(contacts.columns) + [c for c in MANUAL_COLUMNS if c not in contacts.columns]
    return pd.DataFrame({c: values.get(c, np.nan) for c in columns}, index=range(len(nums)))


def _taken(contacts, radius_mm=2.0):
    """The contacts of the named leads, whose peaks no grid or strip may take."""
    named = contacts[contacts.shaft_name.notna() & (contacts.shaft_name.astype(str) != "")
                     & (contacts.kind != "external")]
    return named[["x", "y", "z"]].to_numpy(float)


def _free(peaks, values, taken, radius_mm=2.0):
    if not len(peaks) or not len(taken):
        return peaks, values
    keep = cKDTree(taken).query(peaks)[0] > radius_mm
    return peaks[keep], values[keep]


def place_surface(contacts, ref_native, shapes, ct, vox2t1, threshold, gate=0.45):
    """`contacts` (`naming.apply_names`) with each lead of `shapes` (`surface_leads`) placed on the CT
    (`place_lead`) from `ref_native`, the reference's contacts in native mm. Peaks of the named depth
    leads and of the grids and strips already placed are left to them.

    Returns (contacts, info): info = {lead: {shape, contacts, on_metal, spacing_mm, moved_mm, replaced}}."""
    out, info = contacts.copy(), {}
    next_id = int(pd.to_numeric(out.detected_shaft, errors="coerce").max()) + 1 if len(out) else 1
    for lead, shape in shapes.items():
        h = ref_native[ref_native.shaft == lead].sort_values("num")
        R, nums = h[["x", "y", "z"]].to_numpy(float), h.num.to_numpy()
        peaks, values = metal_peaks(ct, vox2t1, threshold, R, min_sep_mm=max(1.0, 0.3 * spacing(R)))
        peaks, values = _free(peaks, values, _taken(out))
        xyz, on, info[lead] = place_lead(R, nums, shape, peaks, values, gate=gate, threshold=threshold)
        out, gone = _drop_along(out, lead, xyz)
        if gone:
            info[lead]["replaced"] = gone
        kinds = np.where(on, "surface", "surface-interpolated")
        new = _rows(out, lead, nums, xyz, kinds, on, next_id)
        out = pd.concat([out, new], ignore_index=True) if len(out) else new
        next_id += 1
    return out, info


def place_surface_by_hand(contacts, manual, ref_native=None, ct=None, vox2t1=None, threshold=None, gate=0.45):
    """`contacts` with each grid or strip of `manual` (`naming.read_manual_leads`, `surface` set) placed
    from its numbered clicks (`place_lead` with `clicks`), `kind = "manual"`. Laid out as the reference's
    contacts of the lead when `ref_native` has it, on the lead's `rows` otherwise; with the CT, each
    contact moves onto the peak within `gate` x the lead's spacing (one peak per contact).

    Returns (contacts, {lead: {contacts, on_metal}})."""
    out, info = contacts.copy(), {}
    next_id = int(pd.to_numeric(out.detected_shaft, errors="coerce").max()) + 1 if len(out) else 1
    for lead, m in manual.items():
        clicks = {k: p for k, p in zip(m.nums, m.points) if k is not None}
        h = ref_native[ref_native.shaft == lead].sort_values("num") if ref_native is not None else None
        if h is not None and len(h) == m.n:
            R, nums = h[["x", "y", "z"]].to_numpy(float), h.num.to_numpy()
            shape = lead_shape(R)
            u = layout(R, nums, shape)
        else:
            nums = np.arange(1, m.n + 1)
            u = grid_layout(m.n, m.rows)
            shape = "grid" if u.shape[1] == 2 else "line"
            R = np.column_stack([u, np.zeros((m.n, 3 - u.shape[1]))])
        missing = sorted(set(clicks) - set(int(k) for k in nums))
        if missing:
            raise ValueError(f"{lead}: clicks numbered {missing}, past its {m.n} contacts")
        X = bend(R, u, {int(np.flatnonzero(nums == k)[0]): np.asarray(p, float) for k, p in clicks.items()})
        peaks = np.empty((0, 3))
        if ct is not None:
            peaks, values = metal_peaks(ct, vox2t1, threshold, X, margin_mm=20.0,
                                        min_sep_mm=max(1.0, 0.3 * spacing(X)))
            peaks, values = _free(peaks, values, _taken(out[out.shaft_name.astype(str) != lead]))
        else:
            values = None
        xyz, on, _ = place_lead(R, nums, shape, peaks, values, gate=gate, clicks=clicks, u=u, threshold=threshold)
        out, gone = _drop_along(out, lead, xyz)
        new = _rows(out, lead, nums, xyz, ["manual"] * len(nums), on, next_id)
        out = pd.concat([out, new], ignore_index=True) if len(out) else new
        info[lead] = dict(contacts=int(m.n), on_metal=int(on.sum()), **({"replaced": gone} if gone else {}))
        next_id += 1
    return out, info


def envelope_sdf(label_img, closing_mm=8.0):
    """The brain's envelope as a signed distance in mm (negative inside), on the grid of `label_img` (a
    FreeSurfer segmentation, every label but 0 the brain): the brain closed by a ball of `closing_mm`, which
    fills the sulci a grid bridges, and its holes filled. Closing by two distance transforms: the brain grown
    by `closing_mm`, then shrunk by as much."""
    from scipy import ndimage
    zooms = np.asarray(label_img.header.get_zooms()[:3], float)
    pad = int(np.ceil(closing_mm / zooms.min())) + 2
    brain = np.pad(np.asarray(label_img.dataobj) > 0, pad)
    grown = ndimage.distance_transform_edt(~brain, sampling=zooms) <= closing_mm
    closed = ndimage.binary_fill_holes(ndimage.distance_transform_edt(grown, sampling=zooms) > closing_mm)
    closed = closed[pad:-pad, pad:-pad, pad:-pad]
    # each side measured to the other side's voxel centres: half a voxel off on both, which leaves a step at
    # the surface that the projection would oscillate across
    half = 0.5 * zooms.min()
    sdf = np.where(closed, half - ndimage.distance_transform_edt(closed, sampling=zooms),
                   ndimage.distance_transform_edt(~closed, sampling=zooms) - half)
    return sdf.astype(np.float32), np.asarray(label_img.affine, float)


def project_to_envelope(points, sdf, affine, iters=6, h=0.5):
    """`points` (scanner mm) moved to the nearest point of the envelope `envelope_sdf` gives: each step goes
    the signed distance against the distance's gradient (sampled trilinearly, `h` mm either side). Returns
    (projected points, distance moved in mm).

    >>> import nibabel as nib
    >>> g = np.indices((40, 40, 40)).transpose(1, 2, 3, 0) - 19.5
    >>> ball = nib.Nifti1Image((np.linalg.norm(g, axis=-1) <= 12).astype(np.int16), np.eye(4))
    >>> sdf, aff = envelope_sdf(ball, closing_mm=3)
    >>> p, d = project_to_envelope(np.array([[19.5, 19.5, 19.5 + 8], [19.5 + 15, 19.5, 19.5]]), sdf, aff)
    >>> r = np.linalg.norm(p - 19.5, axis=1)           # the ball's surface: 12 mm out, between voxels 11.5 and 12.5
    >>> bool(np.all(np.abs(r - 12) < 0.2)), np.round(d, 1).tolist()
    (True, [4.0, 3.0])
    """
    from scipy import ndimage
    P0 = np.atleast_2d(np.asarray(points, float))
    to_vox = np.linalg.inv(affine)

    def at(Q):
        v = (Q @ to_vox[:3, :3].T + to_vox[:3, 3]).T
        return ndimage.map_coordinates(sdf, v, order=1, mode="nearest")
    P = P0.copy()
    for _ in range(iters):
        d = at(P)
        g = np.column_stack([(at(P + h * e) - at(P - h * e)) / (2 * h) for e in np.eye(3)])
        n = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        P = P - d[:, None] * n
    return P, np.linalg.norm(P - P0, axis=1)
