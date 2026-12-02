"""Crossnobis RDMs and regression of a neural RDM on model RDMs.

Extracted from ``perithr_hug_sleep`` (``06ac_bifurcation_update.py``), where it
asked whether a tactile response codes stimulus intensity in a graded or an
all-or-none geometry. The estimator was unchanged between that script and the
exploratory version it superseded, which is the usual sign that a piece has
stopped moving and can be lifted.

Generalised on the way in: the source hard-coded exactly two model RDMs and a
perceptual threshold of 1.0. Here :func:`rdm_regression` takes any set of named
models, and the two the source used are built by :func:`graded_rdm` and
:func:`categorical_rdm`.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from ..stats.splits import split_halves


def crossnobis_rdm(X, labels, n_splits=20, seed=0, groups=None):
    """Cross-validated Mahalanobis (crossnobis) distances between conditions.

    ``X`` is (n_trials, n_features) — typically contacts, or contacts x time
    flattened — and ``labels`` assigns each trial to a condition. Returns
    ``(D, conditions)`` with ``D`` the (K, K) distance matrix and
    ``conditions`` the sorted unique labels.

    Distances are cross-validated across independent split halves, so they are
    unbiased: the expectation under no difference is zero and negative values
    are ordinary noise, not an error. That is the property an uncrossvalidated
    RDM lacks — squared distances there are positively biased by noise, so
    every condition looks distinguishable from every other given enough
    channels, and the bias grows with the feature count.

    Whitening uses a Ledoit-Wolf estimate of the noise covariance taken from
    the within-condition residuals, which is what makes the metric Mahalanobis
    rather than Euclidean.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.rsa import crossnobis_rdm
    >>> rng = np.random.default_rng(0)
    >>> X = np.vstack([rng.normal(loc=m, size=(50, 10)) for m in (0.0, 1.0, 4.0)])
    >>> labels = np.repeat([0, 1, 2], 50)
    >>> D, conditions = crossnobis_rdm(X, labels)
    >>> conditions.tolist()
    [0, 1, 2]
    >>> bool(D[0, 2] > D[0, 1] > 0)          # further apart, larger distance
    True

    With no real difference the distances sit around zero rather than above it,
    which is what an uncrossvalidated RDM cannot do:

    >>> D0, _ = crossnobis_rdm(rng.normal(size=(150, 10)), labels)
    >>> bool(abs(D0[0, 1]) < D[0, 1])
    True

    `groups` (the run or block of each trial) makes the halves independent
    runs: each split puts half of the groups on one side, the rest on the
    other, and the noise covariance is taken from the residuals within each
    condition and group. Without it, the two halves of a split share every run,
    so a pattern common to the trials of one run and condition (drift, a state
    that lasted the run) adds to the distance as if it were a difference
    between conditions. With groups, splits where a condition misses one side
    are drawn again; two groups at least.

    >>> runs = np.tile(np.repeat([1, 2, 3, 4], 5), 3)          # 4 runs x 5 trials per condition
    >>> labels = np.repeat([0, 1, 2], 20)
    >>> Dg, _ = crossnobis_rdm(X[np.r_[0:20, 50:70, 100:120]], labels, groups=runs)
    >>> bool(Dg[0, 2] > Dg[0, 1] > 0)
    True
    """
    from sklearn.covariance import LedoitWolf

    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if X.ndim != 2:
        raise ValueError(f"X must be (n_trials, n_features), got shape {X.shape}")
    if len(labels) != len(X):
        raise ValueError(f"labels ({len(labels)}) and X ({len(X)}) disagree on trial count")

    conditions = np.unique(labels)
    counts = {c: int(np.sum(labels == c)) for c in conditions}
    thin = {c: n for c, n in counts.items() if n < 2}
    if thin:
        raise ValueError(
            f"crossnobis needs >=2 trials per condition to split; got {thin}")
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(X):
            raise ValueError(f"groups ({len(groups)}) and X ({len(X)}) disagree on trial count")
        if np.unique(groups).size < 2:
            raise ValueError("crossnobis across groups needs two groups at least")

    rng = np.random.default_rng(seed)
    K = len(conditions)
    cells = ([labels == c for c in conditions] if groups is None else
             [(labels == c) & (groups == g) for c in conditions for g in np.unique(groups)])
    resid = np.vstack([X[m] - X[m].mean(0) for m in cells if m.any()])
    precision = np.linalg.pinv(LedoitWolf().fit(resid).covariance_)

    D = np.zeros((K, K))
    done = tries = 0
    while done < n_splits:
        tries += 1
        if tries > 100 * n_splits:
            raise ValueError("no split of the groups puts every condition on both sides")
        sides = split_halves(labels, conditions, groups, rng)   # the two sets of trials, per condition
        if sides is None:
            continue
        A = np.asarray([X[a].mean(0) for a, _ in sides])
        B = np.asarray([X[b].mean(0) for _, b in sides])
        for i in range(K):
            for j in range(i + 1, K):
                d = float((A[i] - A[j]) @ precision @ (B[i] - B[j]))
                D[i, j] += d
                D[j, i] += d
        done += 1
    return D / n_splits, conditions


def rdm_vector(M):
    """The lower triangle of a square RDM, excluding the diagonal.

    >>> import numpy as np
    >>> from seegma.rsa import graded_rdm, rdm_vector
    >>> rdm_vector(graded_rdm([0.0, 0.5, 2.0])).tolist()         # the pairs (1, 0), (2, 0), (2, 1)
    [0.5, 2.0, 1.5]
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {M.shape}")
    return M[np.tril_indices_from(M, k=-1)]


def graded_rdm(values):
    """Model RDM for a continuous variable: ``|value_i - value_j|``.

    >>> from seegma.rsa import graded_rdm
    >>> graded_rdm([0.0, 0.5, 2.0]).tolist()
    [[0.0, 0.5, 2.0], [0.5, 0.0, 1.5], [2.0, 1.5, 0.0]]
    """
    v = np.asarray(values, dtype=float)
    return np.abs(v[:, None] - v[None, :])


def categorical_rdm(groups):
    """Model RDM for a grouping: 0 within a group, 1 between groups.

    >>> from seegma.rsa import categorical_rdm
    >>> categorical_rdm(["face", "face", "house"]).tolist()
    [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
    """
    g = np.asarray(groups)
    return (g[:, None] != g[None, :]).astype(float)


def rdm_regression(neural, models):
    """Regress a neural RDM on named model RDMs.

    ``models`` maps a name to a model RDM of the same shape as ``neural``.
    Returns a flat dict with ``beta_<name>`` (standardised partial regression
    coefficient, all models fitted jointly) and ``r_<name>`` (Spearman
    correlation of that model alone with the neural RDM).

    The two differ on purpose and should be read together: ``r`` ignores the
    other models, so correlated models each look strong, while ``beta`` asks
    what each model explains that the others do not. Report both, because a
    model can have a high ``r`` and a near-zero ``beta`` simply by resembling a
    better one.

    Examples
    --------
    >>> from seegma.rsa import categorical_rdm, graded_rdm, rdm_regression
    >>> intensities = [0.25, 0.5, 1.0, 2.0, 4.0]
    >>> models = {"graded": graded_rdm(intensities),
    ...           "categ": categorical_rdm([i >= 1.0 for i in intensities])}
    >>> fit = rdm_regression(models["graded"], models)
    >>> bool(fit["beta_graded"] > fit["beta_categ"])
    True

    The categorical model still correlates with a purely graded geometry,
    because the two models resemble each other — which is why the partial beta
    is the number that separates them:

    >>> bool(fit["r_categ"] > 0)
    True
    """
    if not models:
        raise ValueError("models is empty")
    y = rdm_vector(neural)
    names = list(models)
    for name in names:
        if np.shape(models[name]) != np.shape(neural):
            raise ValueError(
                f"model {name!r} has shape {np.shape(models[name])}, "
                f"neural RDM has {np.shape(neural)}")
    columns = [rdm_vector(models[name]) for name in names]

    def z(v):
        sd = v.std()
        if sd == 0:
            raise ValueError("an RDM is constant, so it cannot be standardised")
        return (v - v.mean()) / sd

    beta, *_ = np.linalg.lstsq(np.column_stack([z(c) for c in columns]), z(y), rcond=None)
    out = {f"beta_{name}": float(b) for name, b in zip(names, beta)}
    out.update({f"r_{name}": float(spearmanr(y, c).statistic)
                for name, c in zip(names, columns)})
    return out
