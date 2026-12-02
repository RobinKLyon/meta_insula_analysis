"""
Multiple-comparison helpers.

Small module, one real point: hand-rolled Benjamini-Hochberg is usually wrong in
the same way. ``p * m / rank`` is the adjustment, but BH is a *step-up*
procedure and needs the cumulative minimum enforced from the largest p-value
downward. Without it the adjusted values are not monotone in p, so a channel can
end up with a smaller adjusted p than one that was more significant. Both
``pink_absence`` and ``conscious_nap`` shipped the unmonotone version at some
point.

Use :func:`fdr_bh` here or ``statsmodels.stats.multitest.multipletests``; they
agree.

On *what* to correct across: adjacent time points of a smoothed envelope at
64 Hz are strongly dependent, and BH assumes independence or positive
dependence. Correcting over time is at best conservative and at worst
meaningless — that is the cluster test's job (:mod:`seegma.stats.cluster`).
Correct across channels, within an analysis family, and say so.
"""

from __future__ import annotations

import numpy as np


def fdr_bh(pvals, alpha=0.05):
    """Benjamini-Hochberg, with the step-up monotonicity enforced.

    Returns ``(reject, pvals_adjusted)``. NaNs propagate: a NaN p-value is never
    rejected and stays NaN, and is excluded from the count `m`.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.stats import fdr_bh
    >>> reject, adj = fdr_bh([0.001, 0.01, 0.2, 0.7])
    >>> reject.tolist()
    [True, True, False, False]

    Adjusted values stay monotone in p, which is the step-up property a
    hand-rolled ``p * m / rank`` drops:

    >>> bool(np.all(np.diff(adj) >= 0))
    True
    """
    p = np.asarray(pvals, float)
    flat = p.ravel()
    ok = np.isfinite(flat)
    adj = np.full(flat.shape, np.nan)
    rej = np.zeros(flat.shape, bool)

    q = flat[ok]
    m = q.size
    if m:
        order = np.argsort(q)
        ranked = q[order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]   # step-up
        out = np.empty(m)
        out[order] = np.minimum(ranked, 1.0)
        adj[ok] = out
        rej[ok] = out <= alpha

    return rej.reshape(p.shape), adj.reshape(p.shape)


def maxstat_p(observed, null):
    """Permutation p-values against a max-statistic null.

    `observed` is ``(n_tests,)``; `null` is ``(n_perms, n_tests)``. The null is
    reduced to its per-permutation maximum, which controls the family-wise error
    rate across the tests by construction. Uses the ``(1 + count) / (1 + n)``
    estimator so a p-value is never exactly zero.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.stats import maxstat_p
    >>> rng = np.random.default_rng(0)
    >>> null = rng.normal(size=(500, 3))
    >>> p = maxstat_p([5.0, 2.0, 0.1], null)
    >>> bool(p[0] < 0.05), bool(p[2] > 0.5)
    (True, True)
    """
    observed = np.asarray(observed, float)
    null = np.asarray(null, float)
    gmax = null.max(axis=1)
    n = null.shape[0]
    return (1 + (gmax[:, None] >= observed[None, :]).sum(0)) / (n + 1)
