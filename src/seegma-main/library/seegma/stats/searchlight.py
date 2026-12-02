"""
A searchlight over channel positions, tested across patients.

Every recorded channel is a centre. Around each centre, each patient's channels within `radius` mm
are averaged (one value per patient who has any), and the patients' values are tested against zero
with a t whose standard deviation is floored: ``mean / (sqrt(sd**2 + s0**2) / sqrt(n))``, with s0
the median standard deviation across centres by default (the "fudge" of SAM-type statistics).
Without the floor, a centre whose few patients happen to agree closely would dominate the maximum
over centres, under the null as well as in the data. Only centres with at least `min_subjects`
patients enter.

The family-wise p-value of a centre comes from sign flips of whole patients, shared by all the
centres, with the largest |t| over the centres as the null (:func:`searchlight_signflip`): the
patient is the exchangeable unit, as in :func:`seegma.stats.signflip_fwe`. The same statistic can
then be evaluated anywhere, on a grid in a plane for a map (:func:`searchlight_t`,
:func:`seegma.viz.searchlight_slice`): a point of the grid is significant when its |t| reaches the
smallest |t| of a significant centre (``SearchlightResult.t_crit``).

It needs no regions and no atlas: it answers "where", at the scale of `radius`, for an effect
measured on every channel (one row per channel, MNI positions in mm). Fold the hemispheres before
calling it (``x = abs(x)``) when left and right are to be pooled.

Provenance: ``pink_absence`` ``analysis/ieeg/consolidate_q1q2.py`` (``searchlight``) and
``analysis/figures/searchlight_maps.py`` (the statistic on a plane).
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np

COLUMNS = ("subject", "x", "y", "z", "effect")


@dataclass
class SearchlightResult:
    """What :func:`searchlight_signflip` returns.

    ``centres`` has one row per centre: ``x``, ``y``, ``z``, ``n_subjects``, ``mean`` (of the
    patients' values), ``t`` and ``p_fwe``. ``sd_floor`` is the s0 of the t, to be reused when the
    statistic is evaluated elsewhere; ``t_crit`` is the smallest |t| of a centre with
    ``p_fwe < alpha``, infinite when none is; ``null_max`` holds the largest |t| over the centres
    under each sign pattern (empty without permutations).
    """
    centres: object
    sd_floor: float
    t_crit: float
    null_max: np.ndarray = field(repr=False)
    radius: float = 15.0
    min_subjects: int = 8
    alpha: float = 0.05
    exact: bool = False


def _table(effects):
    """The rows with a position and an effect, x/y/z/effect as floats."""
    import pandas as pd
    missing = [c for c in COLUMNS if c not in effects.columns]
    if missing:
        raise ValueError(f"effects: missing column(s) {missing}; one row per channel with "
                         f"{', '.join(COLUMNS)} (and optionally channel)")
    E = effects.copy()
    for c in ("x", "y", "z", "effect"):
        E[c] = pd.to_numeric(E[c], errors="coerce")
    return E[np.isfinite(E[["x", "y", "z", "effect"]].to_numpy(float)).all(1)]


def subject_means(effects, points, radius=15.0, subjects=None, chunk=4096):
    """``(n_subjects, n_points)``: each subject's mean effect over its channels within `radius` mm
    of each point, NaN where it has none. `subjects` sets the rows (default: the table's, sorted).

    >>> import pandas as pd
    >>> from seegma.stats.searchlight import subject_means
    >>> E = pd.DataFrame(dict(subject=["a", "a", "b"], x=[0.0, 10.0, 0.0], y=0.0, z=0.0, effect=[1.0, 3.0, 5.0]))
    >>> subject_means(E, [[0, 0, 0], [30, 0, 0]], radius=12).tolist()
    [[2.0, nan], [5.0, nan]]
    """
    E = _table(effects)
    pts = np.asarray(points, float).reshape(-1, 3)
    subjects = sorted(E.subject.unique()) if subjects is None else list(subjects)
    M = np.full((len(subjects), len(pts)), np.nan)
    for i, s in enumerate(subjects):
        g = E[E.subject == s]
        if not len(g):
            continue
        X = g[["x", "y", "z"]].to_numpy(float)
        e = g.effect.to_numpy(float)
        for a in range(0, len(pts), chunk):
            P = pts[a:a + chunk]
            W = np.sqrt(((P[:, None, :] - X[None]) ** 2).sum(-1)) <= radius
            k = W.sum(1)
            with np.errstate(invalid="ignore"):
                M[i, a:a + chunk] = np.where(k > 0, (W * e[None]).sum(1) / np.maximum(k, 1), np.nan)
    return M


def floored_t(M, sd_floor=0.0):
    """t of the columns of `M` (subjects x points) against zero, ignoring NaN, with the standard
    deviation floored at `sd_floor`; returns ``(t, n)``, n the subjects counted per point."""
    M = np.asarray(M, float)
    n = np.isfinite(M).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # columns with 0 or 1 subject: NaN
        sd = np.nanstd(M, 0, ddof=1) if M.shape[0] > 1 else np.full(M.shape[1], np.nan)
        t = np.nanmean(M, 0) / (np.sqrt(sd ** 2 + sd_floor ** 2) / np.sqrt(n))
    return t, n


def _centres(E):
    keys = ["subject", "channel"] if "channel" in E.columns else None
    C = E.drop_duplicates(keys) if keys else E
    return C[["x", "y", "z"]].to_numpy(float)


def searchlight_signflip(effects, radius=15.0, min_subjects=8, sd_floor="median", n_perms=5000,
                         seed=0, alpha=0.05, subjects=None):
    """The searchlight at every channel, family-wise corrected over the centres by sign flips.

    `effects` has one row per channel: ``subject``, ``x``, ``y``, ``z`` (MNI, mm), ``effect``, and
    ``channel`` (a channel recorded twice in the table is one centre). Rows lacking a position or an
    effect are left out. `sd_floor` is ``"median"`` (the median standard deviation across the
    centres kept), a number, or 0 for a plain t. Each sign pattern flips every channel of a patient
    at once and is shared by all the centres; with ``2 ** n_subjects <= n_perms`` every pattern is
    enumerated and the p-value is exact, otherwise `n_perms` patterns are drawn with `seed` and
    ``p = (1 + count) / (1 + n_perms)``. ``n_perms=0`` gives the statistic only (p NaN).
    `subjects` fixes the order of the patients the patterns are drawn for (default: the table's,
    sorted), so that a sub-table drawn with the whole study's list gets the same patterns.

    >>> import numpy as np, pandas as pd
    >>> from seegma.stats import searchlight_signflip
    >>> rng = np.random.default_rng(0)
    >>> E = pd.DataFrame([dict(subject=f"P{s}", channel=f"C{c}", x=rng.uniform(30, 60),
    ...                        y=rng.uniform(-40, 20), z=rng.uniform(-5, 20))
    ...                   for s in range(12) for c in range(25)])
    >>> E["effect"] = np.exp(-((E.x - 50) ** 2 + (E.y + 25) ** 2) / 200) + rng.normal(0, 0.4, len(E))
    >>> res = searchlight_signflip(E, n_perms=500, seed=0)
    >>> len(res.centres), bool(res.centres.p_fwe.min() < 0.05), round(res.t_crit, 2)
    (300, True, 3.49)
    >>> near = res.centres[res.centres.p_fwe < 0.05]
    >>> bool(np.hypot(near.x - 50, near.y + 25).median() < 15)        # the significant centres sit on the effect
    True
    """
    import pandas as pd
    E = _table(effects)
    subjects = sorted(E.subject.unique()) if subjects is None else list(subjects)
    cen = _centres(E)
    M = subject_means(E, cen, radius, subjects)
    keep = np.isfinite(M).sum(0) >= min_subjects
    M, cen = M[:, keep], cen[keep]
    if not len(cen):
        raise ValueError(f"no centre has {min_subjects} subjects within {radius} mm")
    if isinstance(sd_floor, str):
        if sd_floor != "median":
            raise ValueError(f"sd_floor: 'median' or a number, not {sd_floor!r}")
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            s0 = float(np.nanmedian(np.nanstd(M, 0, ddof=1)))
    else:
        s0 = float(sd_floor)
    t_obs, n = floored_t(M, s0)

    exact = n_perms > 0 and 2 ** len(subjects) <= n_perms
    if n_perms <= 0:
        null = np.array([])
        p = np.full(len(t_obs), np.nan)
    else:
        if exact:
            patterns = np.array(list(itertools.product([1.0, -1.0], repeat=len(subjects))))
        else:
            patterns = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perms, len(subjects)))
        null = np.array([np.nanmax(np.abs(floored_t(M * f[:, None], s0)[0])) for f in patterns])
        count = (null[None, :] >= np.abs(t_obs)[:, None]).sum(1)
        p = count / len(null) if exact else (1 + count) / (1 + n_perms)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(M, 0)
    centres = pd.DataFrame(dict(x=cen[:, 0], y=cen[:, 1], z=cen[:, 2], n_subjects=n, mean=mean, t=t_obs,
                                p_fwe=p))
    sig = centres[centres.p_fwe < alpha]
    t_crit = float(sig.t.abs().min()) if len(sig) else np.inf
    return SearchlightResult(centres=centres, sd_floor=s0, t_crit=t_crit, null_max=null, radius=radius,
                             min_subjects=min_subjects, alpha=alpha, exact=exact)


def searchlight_t(effects, points, radius=15.0, sd_floor=0.0, min_subjects=8):
    """The searchlight statistic at arbitrary points (a grid in a plane, say): ``(t, n)``, t NaN
    where fewer than `min_subjects` subjects have a channel within `radius`. Pass the
    ``sd_floor`` of :func:`searchlight_signflip` so that the values compare with its centres and
    its ``t_crit``.

    >>> import pandas as pd
    >>> from seegma.stats import searchlight_t
    >>> E = pd.DataFrame(dict(subject=list("abcd"), x=0.0, y=0.0, z=0.0, effect=[1.0, 2.0, 3.0, 2.0]))
    >>> t, n = searchlight_t(E, [[0, 0, 0], [5, 0, 0], [40, 0, 0]], radius=10, min_subjects=3)
    >>> t.round(2).tolist(), n.tolist()
    ([4.9, 4.9, nan], [4, 4, 0])
    """
    pts = np.asarray(points, float)
    M = subject_means(effects, pts.reshape(-1, 3), radius)
    t, n = floored_t(M, sd_floor)
    t[n < min_subjects] = np.nan
    return t.reshape(pts.shape[:-1]), n.reshape(pts.shape[:-1])
