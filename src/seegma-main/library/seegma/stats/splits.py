"""
How the trials are resampled when some of them belong together: the folds of a cross-validation,
the labels permuted, the two halves of a split, each respecting the `groups` (the run or the block
of each trial) when given. One rule for the decoders (:mod:`seegma.decoding`) and the RDMs
(:mod:`seegma.rsa`), so that a permutation null shuffles exactly what the observed value was
cross-validated or split on.

:func:`folds`
    the splitter of a cross-validation: stratified folds, shuffled by a seed; with groups, whole
    groups go to one fold (StratifiedGroupKFold).
:func:`permute_within`
    the labels shuffled, within each group when given: the null of a decoder keeps the groups'
    class balance.
:func:`split_halves`
    two sets of trials per condition for a split-half estimate (crossnobis): halves of each
    condition's trials, or, with groups, half of the groups on each side.
"""

from __future__ import annotations

import numpy as np


def folds(n_splits, seed, groups=None):
    """The cross-validation of the decoders: stratified folds, shuffled by `seed`; with `groups`,
    whole groups go to one fold (StratifiedGroupKFold), the classes kept as balanced as the groups
    allow. Returns a scikit-learn splitter: ``for train, test in folds(5, 0, groups).split(X, y, groups)``.

    >>> import numpy as np
    >>> from seegma.stats.splits import folds
    >>> y, groups = np.repeat([0, 1], 20), np.repeat(np.arange(8), 5)
    >>> cv = folds(4, 0, groups)
    >>> all(not set(groups[tr]) & set(groups[te]) for tr, te in cv.split(np.zeros((40, 1)), y, groups))
    True
    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    if groups is not None:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def permute_within(values, groups, rng):
    """`values` shuffled by `rng` (a Generator), within each group of `groups` when given: a run keeps
    its own labels, in another order. Returns a new array.

    >>> import numpy as np
    >>> from seegma.stats.splits import permute_within
    >>> y, groups = np.array([0, 0, 1, 1, 0, 1]), np.array([1, 1, 1, 2, 2, 2])
    >>> yp = permute_within(y, groups, np.random.default_rng(0))
    >>> sorted(yp[:3].tolist()), sorted(yp[3:].tolist())             # each run keeps its two classes
    ([0, 0, 1], [0, 1, 1])
    """
    out = np.array(values, copy=True)
    if groups is None:
        return rng.permutation(out)
    g = np.asarray(groups)
    for gg in np.unique(g):
        m = g == gg
        out[m] = rng.permutation(out[m])
    return out


def split_halves(labels, conditions, groups, rng):
    """The two sets of trial indices of one split-half, per condition of `conditions`: a list of
    ``(a, b)`` index arrays, or None when a side lacks a condition.

    Without `groups`, each condition's trials are shuffled and cut in two equal halves (one trial
    left out when their number is odd). With `groups`, half of the groups (shuffled) go to one
    side and the rest to the other, every condition then split along the same groups, so that the
    two halves share no run; a split that leaves a condition absent from one side is None, for the
    caller to draw again.

    >>> import numpy as np
    >>> from seegma.stats.splits import split_halves
    >>> labels, groups = np.repeat([0, 1], 8), np.tile(np.repeat([1, 2, 3, 4], 2), 2)
    >>> sides = split_halves(labels, np.array([0, 1]), groups, np.random.default_rng(0))
    >>> [(a.size, b.size) for a, b in sides], bool(set(groups[sides[0][0]]).isdisjoint(groups[sides[0][1]]))
    ([(4, 4), (4, 4)], True)
    """
    labels = np.asarray(labels)
    if groups is None:
        sides = []
        for c in conditions:
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            h = len(idx) // 2
            sides.append((idx[:h], idx[h:2 * h]))
        return sides
    groups = np.asarray(groups)
    names = rng.permutation(np.unique(groups))
    in_a = np.isin(groups, names[:names.size // 2])
    sides = [(np.flatnonzero((labels == c) & in_a), np.flatnonzero((labels == c) & ~in_a))
             for c in conditions]
    return sides if all(a.size and b.size for a, b in sides) else None
