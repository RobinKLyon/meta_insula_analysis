"""benchmark.py — score localisation against a reference with native positions.

A reference here is anything with trustworthy native coordinates, typically an
IntrAnat export (`naming.read_intranat`). It is not a ground truth: IntrAnat
models every lead as a perfectly straight line at a fixed pitch (its contacts are
collinear to 0.0 mm), so sub-millimetre differences are at the measurement floor.

Reported (all one-to-one, within `tol_mm`, as many pairs as there can be: `match`):

* contact recall and precision, and precision per contact kind;
* shafts recovered (>= 80 % of a reference shaft's contacts in one detected
  shaft), split, merged, spurious;
* numbering: the fraction of matched contacts whose number equals the reference's;
* median position error, and the estimated pitch of recovered shafts.

Reference on seven Grenoble subjects (IntrAnat, true contact counts): 109/109
shafts, recall 99.4 %, precision 99.4 %, numbering 100 %, median error 0.39-0.56 mm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def match(a, b, tol, most_pairs=True):
    """One-to-one matches between point sets within `tol` mm: (ia, ib, dist).

    The pairing has as many pairs within `tol` as there can be, and among those the smallest total
    distance (`most_pairs`): every pair beyond `tol` costs the same, more than all the others together.
    Until 2026-11-10 (`most_pairs=False`) it minimised the total distance, pairs beyond `tol` included
    (up to 50 mm), which is another question: along a lead whose contacts are numbered one too far out,
    pairing each reference contact with our next one (3.5 mm, twelve times) costs less than pairing
    eleven of them at 0.3 mm and the twelfth with whatever is left 40 mm away, so a lead with eleven
    contacts on the reference's scored none. It could only lower recall and precision.

    >>> ref = np.c_[3.5 * np.arange(12), np.zeros(12), np.zeros(12)]
    >>> ours = ref[1:] + [0, 0.3, 0]                    # contact 1 missed, the others 0.3 mm away
    >>> ours = np.r_[ours, ours[-1:] + [3.5, 0, 0]]     # and one more past the last
    >>> len(match(ref, ours, 1.5)[0]), len(match(ref, ours, 1.5, most_pairs=False)[0])
    (11, 0)
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.array([], int), np.array([], int), np.array([])
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    if most_pairs:
        beyond = (tol + 1.0) * (min(cost.shape) + 1)          # one such pair costs more than every pair within tol
        r, c = linear_sum_assignment(np.where(cost <= tol, cost, beyond))
    else:
        r, c = linear_sum_assignment(np.minimum(cost, 50.0))
    ok = cost[r, c] <= tol
    return r[ok], c[ok], cost[r, c][ok]


def score_peaks(peaks, ref, tol_mm=1.5):
    ri, pi, err = match(ref[["x", "y", "z"]].to_numpy(), peaks, tol_mm)
    return dict(n_reference=len(ref), n_peaks=len(peaks), recall=len(ri) / max(len(ref), 1),
                precision=len(pi) / max(len(peaks), 1), median_err_mm=float(np.median(err)) if len(err) else np.nan)


def score_contacts(contacts, ref, tol_mm=1.5):
    """contacts: `naming.apply_names` output (detected_shaft, number, x, y, z, kind)."""
    ri, ci, err = match(ref[["x", "y", "z"]].to_numpy(), contacts[["x", "y", "z"]].to_numpy(), tol_mm)
    kind = contacts["kind"].to_numpy() if "kind" in contacts else np.array(["detected"] * len(contacts))
    m = pd.DataFrame(dict(rshaft=ref.shaft.to_numpy()[ri], rnum=ref.num.to_numpy()[ri],
                          dshaft=contacts.detected_shaft.to_numpy()[ci], num=contacts.number.to_numpy()[ci],
                          kind=kind[ci], err=err))
    n_ref = ref.shaft.value_counts()
    ct = pd.crosstab(m.rshaft, m.dshaft)
    recovered = [g for g in n_ref.index if g in ct.index and ct.loc[g].max() >= 0.8 * n_ref[g]]
    split = [g for g in n_ref.index if g in ct.index and (ct.loc[g] >= 2).sum() >= 2]
    merged = int(((ct >= 2).sum(0) >= 2).sum()) if len(ct) else 0
    slots = contacts.detected_shaft.value_counts()
    spurious = int((m.dshaft.value_counts().reindex(slots.index, fill_value=0) < 0.5 * slots).sum())
    exact = n_num = 0
    pitches = []
    for g in recovered:
        sm = m[m.rshaft == g]
        sm = sm[sm.dshaft == sm.dshaft.mode().iloc[0]]
        exact += int((sm.num == sm.rnum).sum())
        n_num += len(sm)
        if "pitch_mm" in contacts:
            pitches.append(float(contacts[contacts.detected_shaft == sm.dshaft.iloc[0]].pitch_mm.iloc[0]))
    res = dict(n_reference=len(ref), n_contacts=len(contacts), reference_shafts=int(len(n_ref)),
               detected_shafts=int(slots.size), recall=len(ri) / max(len(ref), 1),
               precision=len(ci) / max(len(contacts), 1), median_err_mm=float(np.median(err)) if len(err) else np.nan,
               shafts_recovered=len(recovered), shafts_split=len(split), shafts_merged=merged,
               shafts_spurious=spurious, numbering_exact=exact / max(n_num, 1),
               pitch_median_mm=float(np.median(pitches)) if pitches else np.nan,
               not_recovered=[g for g in n_ref.index if g not in recovered])
    for k in ["detected", "axial", "interpolated", "tracked", "extrapolated", "tube"]:
        n = int((kind == k).sum())
        res[f"n_{k}"] = n
        res[f"precision_{k}"] = float((m.kind == k).sum() / n) if n else np.nan
    return res, m
