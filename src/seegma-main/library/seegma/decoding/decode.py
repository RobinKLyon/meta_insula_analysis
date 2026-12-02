"""
Multivariate decoding for intracranial data with few trials.

A univariate contrast asks whether any *single* channel separates two
conditions. A decoder asks whether the channels *jointly* do, which is a
different and strictly weaker requirement: a signature distributed across many
contacts, none individually significant, is exactly what channel-count tests are
worst at and this is best at.

The design choices here all follow from trial scarcity — typically tens of
informative trials per patient:

*Shrinkage LDA, not plain LDA.* Channels per region routinely exceed the trial
count, and unregularised LDA overfits without complaint. Ledoit-Wolf shrinkage
is the default and costs nothing.

*AUC, not accuracy.* Classes are usually imbalanced, and accuracy rewards
predicting the majority class. AUC is invariant to the base rate.

*A permutation null, not the nominal 0.5.* With few trials and
cross-validation, the null distribution of AUC is neither centred at 0.5 nor
symmetric. Score against labels permuted within the same cross-validation, which
also makes a state whose decoder is intrinsically insensitive read as
insensitive rather than as a null.

*Transfer scored as a correlation, not accuracy.* When a frozen decoder is
applied to data with no labels — another vigilance state, another session — the
readout is the correlation between the decoder's continuous output and whatever
continuous variable should drive it. The same applies whenever a class is nearly
empty at one end of a range, where accuracy is undefined in practice.

Provenance: ``pink_absence/analysis/ieeg/decoding.py`` and ``roi_decoding.py``;
the transfer-as-correlation readout follows the ``conscious_nap`` analysis plan.
"""

from __future__ import annotations

import numpy as np

from ..stats.splits import folds, permute_within


def make_classifier(shrinkage="auto"):
    """Shrinkage LDA (Ledoit-Wolf by default), as an sklearn estimator.

    >>> from seegma.decoding import make_classifier
    >>> clf = make_classifier()
    >>> type(clf).__name__, clf.solver, clf.shrinkage
    ('LinearDiscriminantAnalysis', 'lsqr', 'auto')
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage)


def binary_labels(y):
    """Two-class labels as 0/1, the second class (in sorted order) as 1.

    The decoders score the class coded 1, so with labels ``[1, 2]`` or
    ``["seen", "unseen"]`` the AUC is that of the second one against the first.
    Raises when `y` does not hold exactly two classes.

    >>> from seegma.decoding import binary_labels
    >>> binary_labels(["seen", "unseen", "seen"]).tolist()
    [0, 1, 0]
    """
    classes, coded = np.unique(np.asarray(y), return_inverse=True)
    if classes.size != 2:
        raise ValueError(f"expected two classes, got {classes.size}: {classes.tolist()[:10]}")
    return coded.astype(int)


def _n_splits(n_splits, y, groups=None):
    """Folds that each can hold both classes (and, with groups, one group at least)."""
    n = min(n_splits, np.bincount(y).min())
    if groups is not None:
        n = min(n, np.unique(np.asarray(groups)).size)
    return int(n)


def window_features(epochs, times, window):
    """Average an epoch array over a time window -> ``(n_trials, n_channels)``.

    >>> from seegma.decoding import window_features
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.2, 0.6, 9)                       # 9 time points, every 100 ms
    >>> y = np.repeat([0, 1], 30)
    >>> epochs = rng.normal(0, 1.0, (60, 5, 9))                 # trials x channels x times
    >>> epochs[y == 1, :2, 4:] += 1.2                           # the classes differ from 0.2 s on
    >>> X = window_features(epochs, times, (0.2, 0.6))
    >>> X.shape, bool(X[y == 1, 0].mean() > X[y == 0, 0].mean() + 0.8)
    ((60, 5), True)
    """
    epochs = np.asarray(epochs, float)
    mask = (np.asarray(times) >= window[0]) & (np.asarray(times) <= window[1])
    if mask.sum() == 0:
        raise ValueError(f"window {window} selects no samples")
    return epochs[:, :, mask].mean(axis=2)


def cv_auc(X, y, n_splits=5, seed=0, groups=None, clf=None):
    """Cross-validated AUC from out-of-fold continuous predictions.

    Scoring one AUC on the pooled out-of-fold scores, rather than averaging
    per-fold AUCs, is deliberate: with a handful of trials per fold a per-fold
    AUC is extremely noisy and can be undefined when a fold contains one class.

    `groups` keeps related trials together across folds — pass a block or run id
    when trials are not exchangeable; the folds are then stratified over the groups
    (StratifiedGroupKFold), shuffled by `seed` as without them. `y` holds two classes, coded any way
    (:func:`binary_labels`); the AUC is that of the second in sorted order.
    Returns ``(nan, nan scores)`` when a class has fewer than two trials (or
    there are fewer than two groups), as no cross-validation is possible then.

    >>> from seegma.decoding import cv_auc
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = np.repeat([0, 1], 40)                               # 80 trials, two classes
    >>> X = rng.normal(0, 1.0, (80, 6))                         # 6 channels
    >>> X[y == 1, :2] += 1.0                                    # two of them tell the classes apart
    >>> auc, scores = cv_auc(X, y)
    >>> bool(auc > 0.8), scores.shape
    (True, (80,))
    >>> bool(abs(cv_auc(rng.normal(0, 1.0, (80, 6)), y)[0] - 0.5) < 0.2)       # noise: about 0.5
    True
    """
    from sklearn.metrics import roc_auc_score

    X, y = np.asarray(X, float), binary_labels(y)
    clf = clf if clf is not None else make_classifier()
    n_splits = _n_splits(n_splits, y, groups)
    if n_splits < 2:
        return np.nan, np.full(y.size, np.nan)

    cv = folds(n_splits, seed, groups)
    scores = np.full(y.size, np.nan)
    for tr, te in cv.split(X, y, groups):
        f = clf.fit(X[tr], y[tr])
        scores[te] = (f.decision_function(X[te]) if hasattr(f, "decision_function")
                      else f.predict_proba(X[te])[:, 1])
    return float(roc_auc_score(y, scores)), scores


def decode(X, y, n_perms=200, n_splits=5, seed=0, groups=None, clf=None, n_jobs=1):
    """Cross-validated AUC with a label-permutation null.

    Labels are permuted (within `groups` when given) and the *entire*
    cross-validation is re-run for each permutation, so the null carries the
    same optimism the observed value does.

    `n_jobs` permutations are cross-validated in parallel (joblib; 1 stays in this process). The
    labels are permuted first, in one process and in order, so the result does not depend on it.
    Give the number of cores you decided to use, not -1, on a shared server (docs/server.md).

    Returns a dict with ``auc``, ``p_perm`` (the permutation p-value, uncorrected), ``null``
    and the out-of-fold ``scores``.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.decoding import decode
    >>> rng = np.random.default_rng(0)
    >>> y = np.repeat([0, 1], 50)
    >>> X = rng.normal(size=(100, 12))
    >>> X[y == 1] += 1.0                             # a separable difference
    >>> res = decode(X, y, n_perms=100, seed=0)
    >>> bool(res["auc"] > 0.8), bool(res["p_perm"] < 0.05)
    (True, True)

    With no difference the AUC sits near chance and the permutation p-value
    says so, which a cross-validated AUC alone does not:

    >>> null_res = decode(rng.normal(size=(100, 12)), y, n_perms=100, seed=0)
    >>> bool(null_res["p_perm"] > 0.05)
    True
    """
    X, y = np.asarray(X, float), binary_labels(y)
    auc, scores = cv_auc(X, y, n_splits=n_splits, seed=seed, groups=groups, clf=clf)

    rng = np.random.default_rng(seed)
    from joblib import Parallel, delayed

    labels = [permute_within(y, groups, rng) for _ in range(n_perms)]
    null = np.array([a for a, _ in Parallel(n_jobs=n_jobs)(
        delayed(cv_auc)(X, yp, n_splits=n_splits, seed=seed, groups=groups, clf=clf)
        for yp in labels)], float)

    ok = np.isfinite(null)
    p = ((1 + np.sum(null[ok] >= auc)) / (ok.sum() + 1)) if ok.any() else np.nan
    return {"auc": auc, "p_perm": float(p), "null": null, "scores": scores}


def time_resolved_auc(epochs, times, y, n_splits=5, seed=0, groups=None,
                      clf=None, window_len=None):
    """AUC at each time point (or in each sliding window).

    Returns ``(aucs, centres)``. With `window_len` in seconds the features are
    averaged over a sliding window of that length, which is usually more stable
    than single samples.

    >>> import numpy as np
    >>> from seegma.decoding import time_resolved_auc
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.2, 0.6, 9)                       # 9 time points, every 100 ms
    >>> y = np.repeat([0, 1], 60)
    >>> epochs = rng.normal(0, 1.0, (120, 5, 9))                # trials x channels x times
    >>> epochs[y == 1, :2, 4:] += 1.5                           # the classes differ from 0.2 s on
    >>> aucs, centres = time_resolved_auc(epochs, times, y)
    >>> aucs.shape, bool(aucs[:4].max() < 0.7), bool(aucs[4:].min() > 0.8)   # near 0.5 before 0.2 s, high after
    ((9,), True, True)
    """
    epochs = np.asarray(epochs, float)
    times = np.asarray(times, float)
    y = binary_labels(y)
    if window_len is None:
        centres = times
        feats = [epochs[:, :, i] for i in range(times.size)]
    else:
        half = window_len / 2.0
        centres = times
        feats = [epochs[:, :, (times >= c - half) & (times <= c + half)].mean(axis=2)
                 for c in centres]
    aucs = np.array([cv_auc(f, y, n_splits=n_splits, seed=seed,
                            groups=groups, clf=clf)[0] for f in feats])
    return aucs, centres


def time_resolved_auc_null(epochs, times, y, n_perms=100, n_splits=5, seed=0, groups=None,
                           clf=None, window_len=None, n_jobs=1):
    """The AUC time course under shuffled labels: ``(n_perms, n_times)``.

    Each row is :func:`time_resolved_auc` on labels permuted (within `groups` when given) and
    run through the same cross-validation, so it carries the same optimism as the observed time
    course. One subject's null for the group test :func:`seegma.stats.permutation_cluster_nulls`,
    which needs a hundred permutations or more; each costs a full time course. `n_jobs`
    permutations run in parallel, as in :func:`decode`.

    >>> import numpy as np
    >>> from seegma.decoding import time_resolved_auc_null
    >>> rng = np.random.default_rng(0)
    >>> epochs, times = rng.normal(size=(40, 3, 6)), np.arange(6) / 10
    >>> time_resolved_auc_null(epochs, times, np.repeat([0, 1], 20), n_perms=4).shape
    (4, 6)
    """
    from joblib import Parallel, delayed

    y = binary_labels(y)
    rng = np.random.default_rng(seed)
    labels = [permute_within(y, groups, rng) for _ in range(n_perms)]
    return np.array([a for a, _ in Parallel(n_jobs=n_jobs)(
        delayed(time_resolved_auc)(epochs, times, yp, n_splits=n_splits, seed=seed, groups=groups,
                                   clf=clf, window_len=window_len) for yp in labels)])


def fit_frozen(X, y, clf=None):
    """Fit once on all the training data and return the frozen classifier.

    >>> import numpy as np
    >>> from seegma.decoding import fit_frozen
    >>> rng = np.random.default_rng(0)
    >>> y = np.repeat([0, 1], 40)                               # 80 trials, two classes
    >>> X = rng.normal(0, 1.0, (80, 6))                         # 6 channels
    >>> X[y == 1, :2] += 2.0                                    # two of them tell the classes apart
    >>> clf = fit_frozen(X, y)                                  # every trial is used: no cross-validation here
    >>> new = rng.normal(0, 1.0, (40, 6))                       # 40 other trials, the last 20 of class 1
    >>> new[20:, :2] += 2.0
    >>> bool(np.mean(clf.predict(new) == np.repeat([0, 1], 20)) > 0.8)
    True
    """
    clf = clf if clf is not None else make_classifier()
    return clf.fit(np.asarray(X, float), np.asarray(y))


def transfer_correlation(clf, X, continuous, method="spearman"):
    """Apply a frozen decoder to unlabelled data and score it as a correlation.

    The readout is the association between the decoder's continuous output and a
    variable that should drive it — stimulus intensity, say. Use this wherever
    labels do not exist, and wherever a class is nearly empty so that accuracy
    is undefined in practice.

    Returns ``(rho, p, scores)``.

    >>> from seegma.decoding import fit_frozen, transfer_correlation
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = np.repeat([0, 1], 40)                               # 80 trials, two classes
    >>> X = rng.normal(0, 1.0, (80, 6))                         # 6 channels
    >>> X[y == 1, :2] += 1.0                                    # two of them tell the classes apart
    >>> clf = fit_frozen(X, y)
    >>> intensity = rng.uniform(0, 1, 60)                       # other trials, without labels, of graded intensity
    >>> other = rng.normal(0, 1.0, (60, 6))
    >>> other[:, :2] += intensity[:, None] * 2
    >>> rho, p, scores = transfer_correlation(clf, other, intensity)
    >>> bool(rho > 0.3), bool(p < 0.01), scores.shape
    (True, True, (60,))
    """
    from scipy import stats

    X = np.asarray(X, float)
    scores = (clf.decision_function(X) if hasattr(clf, "decision_function")
              else clf.predict_proba(X)[:, 1])
    fn = stats.spearmanr if method == "spearman" else stats.pearsonr
    r = fn(scores, np.asarray(continuous, float))
    return float(r[0]), float(r[1]), scores


def generalisation_matrix(epochs, times, y, n_splits=5, seed=0, clf=None):
    """Train at each time point, test at every other: a temporal generalisation matrix.

    ``out[i, j]`` is the AUC of a decoder trained at ``times[i]`` and tested at
    ``times[j]``. A diagonal-only pattern indicates a sequence of transient
    codes; a square one indicates a code that is sustained.

    >>> from seegma.decoding import generalisation_matrix
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.2, 0.6, 9)                       # 9 time points, every 100 ms
    >>> y = np.repeat([0, 1], 30)
    >>> epochs = rng.normal(0, 1.0, (60, 5, 9))                 # trials x channels x times
    >>> epochs[y == 1, :2, 4:] += 1.2                           # the classes differ from 0.2 s on
    >>> matrix = generalisation_matrix(epochs, times, y)
    >>> matrix.shape, bool(matrix[5:, 5:].min() > 0.7), bool(matrix[5:, :3].max() < 0.7)   # a sustained code: trained late, tested late
    ((9, 9), True, True)
    """
    from sklearn.metrics import roc_auc_score

    epochs, y = np.asarray(epochs, float), binary_labels(y)
    n_t = len(times)
    clf = clf if clf is not None else make_classifier()
    n_splits = _n_splits(n_splits, y)
    if n_splits < 2:
        return np.full((n_t, n_t), np.nan)

    cv = folds(n_splits, seed)
    acc = np.zeros((n_t, n_t))
    scores = np.full((n_t, n_t, y.size), np.nan)
    for tr, te in cv.split(epochs[:, :, 0], y):
        for i in range(n_t):
            f = clf.fit(epochs[tr][:, :, i], y[tr])
            for j in range(n_t):
                Xj = epochs[te][:, :, j]
                scores[i, j, te] = (f.decision_function(Xj)
                                    if hasattr(f, "decision_function")
                                    else f.predict_proba(Xj)[:, 1])
    for i in range(n_t):
        for j in range(n_t):
            acc[i, j] = roc_auc_score(y, scores[i, j])
    return acc


def generalisation_matrix_null(epochs, times, y, n_perms=100, n_splits=5, seed=0, clf=None,
                               n_jobs=1):
    """The generalisation matrix under shuffled labels: ``(n_perms, n_times, n_times)``.

    One subject's null for :func:`seegma.stats.permutation_cluster_nulls`, with
    ``ch_adjacency=chain_adjacency(n_times)``. Each permutation costs a whole matrix
    (``n_times ** 2`` test sets per fold): thin the time axis first (windows of 50 to 100 ms).
    `n_jobs` permutations run in parallel, as in :func:`decode`.

    >>> from seegma.decoding import generalisation_matrix_null
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.2, 0.6, 9)                       # 9 time points, every 100 ms
    >>> y = np.repeat([0, 1], 30)
    >>> epochs = rng.normal(0, 1.0, (60, 5, 9))                 # trials x channels x times
    >>> epochs[y == 1, :2, 4:] += 1.2                           # the classes differ from 0.2 s on
    >>> null = generalisation_matrix_null(epochs, times, y, n_perms=5)
    >>> null.shape, bool(abs(null.mean() - 0.5) < 0.1)           # one matrix per permutation, around 0.5
    ((5, 9, 9), True)
    """
    from joblib import Parallel, delayed

    y = binary_labels(y)
    rng = np.random.default_rng(seed)
    labels = [permute_within(y, None, rng) for _ in range(n_perms)]
    return np.array(Parallel(n_jobs=n_jobs)(
        delayed(generalisation_matrix)(epochs, times, yp, n_splits=n_splits, seed=seed, clf=clf)
        for yp in labels))
