"""
Continuous FIR (lagged) encoding models.

Epoching assumes events are far enough apart that their responses do not
overlap. When they are not — fast designs, or a sensory event reliably followed
by a motor one — the epoched average of one event contains part of the other. A
lagged encoding model fits all event families jointly against the continuous
signal, so overlapping responses are separated rather than averaged together.

The model is

    y(t) = sum_f sum_l  beta[f, l] * x_f(t - l)  + confounds

with one *kernel* ``beta[f, :]`` per event family `f`, evaluated at lags `l`.
The kernel is the family's response shape, in the units of `y`.

**Check identifiability before fitting anything.** Whether two families can be
separated depends only on event *timing*, not on the neural data, so it can and
should be checked first — from the metadata alone, before touching a single
sample. :func:`vif` and :func:`contrast_efficiency` do that. If a motor event
always follows a sensory one at a fixed delay, the two kernels are one column in
disguise and no amount of data will separate them; the design must change, or
the jitter in the delay must be large enough to break the collinearity.

Provenance: ``pink_absence/analysis/ieeg/fir_design_vif.py``, ``fir_encoding.py``
and ``fir_kernels.py``.
"""

from __future__ import annotations

import numpy as np


def lag_range(tmin, tmax, sfreq):
    """Integer lags spanning ``[tmin, tmax]`` seconds, and their times.

    >>> from seegma.fir import lag_range
    >>> lags, seconds = lag_range(-0.02, 0.03, 100.0)
    >>> lags.tolist(), seconds.tolist()
    ([-2, -1, 0, 1, 2, 3], [-0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
    """
    lo, hi = int(round(tmin * sfreq)), int(round(tmax * sfreq))
    lags = np.arange(lo, hi + 1)
    return lags, lags / sfreq


def build_design(events, n_samples, sfreq, tmin=-0.2, tmax=1.0,
                 families=None, confounds=None):
    """Lagged design matrix from event onsets.

    Parameters
    ----------
    events : mapping ``{family_name: onsets_in_samples}``, or a DataFrame with
        columns ``family`` and ``onset_sample``. A family may carry a
        ``weight`` column (or a ``(onsets, weights)`` tuple) for a parametric
        regressor — amplitude, intensity — instead of a plain indicator.
    n_samples : length of the continuous recording.
    sfreq : sampling rate.
    tmin, tmax : kernel extent in seconds.
    families : optional order of families; defaults to sorted keys.
    confounds : optional ``(n_samples, k)`` array appended unlagged.

    Returns
    -------
    X : ``(n_samples, n_columns)`` design matrix, with an intercept last.
    names : column names, ``"<family>@<lag_seconds>"``.
    col_family, col_lag : arrays labelling each column.

    >>> import numpy as np
    >>> from seegma.fir import build_design, fit_kernels, kernel_of
    >>> sfreq, n = 100.0, 3000
    >>> onsets = np.arange(100, 2800, 45)                      # 60 events, in samples
    >>> X, names, family, lag = build_design({"stim": onsets}, n, sfreq, tmin=0.0, tmax=0.3)
    >>> X.shape, names[0], names[30], names[-1]                # 31 lags, then the intercept
    ((3000, 32), 'stim@+0.000', 'stim@+0.300', 'intercept')
    >>> int(X[:, 0].sum()), int(X[onsets[0] + 5, 5])               # column k is the events shifted by k samples
    (60, 1)
    """
    if hasattr(events, "columns"):
        ev = {f: (d["onset_sample"].to_numpy(int),
                  d["weight"].to_numpy(float) if "weight" in d else None)
              for f, d in events.groupby("family")}
    else:
        ev = {}
        for f, v in events.items():
            if isinstance(v, tuple):
                ev[f] = (np.asarray(v[0], int), np.asarray(v[1], float))
            else:
                ev[f] = (np.asarray(v, int), None)

    families = list(families) if families is not None else sorted(ev)
    lags, lag_s = lag_range(tmin, tmax, sfreq)

    cols, names, col_family, col_lag = [], [], [], []
    for f in families:
        onsets, weights = ev[f]
        stick = np.zeros(n_samples)
        if weights is None:
            np.add.at(stick, onsets[(onsets >= 0) & (onsets < n_samples)], 1.0)
        else:
            ok = (onsets >= 0) & (onsets < n_samples)
            np.add.at(stick, onsets[ok], weights[ok])
        for l, ls in zip(lags, lag_s):
            c = np.zeros(n_samples)
            if l >= 0:
                c[l:] = stick[:n_samples - l] if l else stick
            else:
                c[:n_samples + l] = stick[-l:]
            cols.append(c)
            names.append(f"{f}@{ls:+.3f}")
            col_family.append(f)
            col_lag.append(ls)

    if confounds is not None:
        conf = np.asarray(confounds, float).reshape(n_samples, -1)
        for k in range(conf.shape[1]):
            cols.append(conf[:, k])
            names.append(f"confound{k}")
            col_family.append("confound")
            col_lag.append(np.nan)

    cols.append(np.ones(n_samples))
    names.append("intercept")
    col_family.append("intercept")
    col_lag.append(np.nan)

    return (np.column_stack(cols), names,
            np.asarray(col_family), np.asarray(col_lag, float))


def centred_gram(X):
    """Correlation-scaled Gram matrix of a design, ignoring the intercept.

    >>> import numpy as np
    >>> from seegma.fir import centred_gram
    >>> a = np.random.default_rng(0).normal(size=200)
    >>> X = np.column_stack([a, 2 * a + 1, np.ones(200)])       # a column, a copy of it rescaled, the intercept
    >>> np.round(centred_gram(X)[:2, :2], 3).tolist()            # their correlation; the intercept has none (NaN)
    [[1.0, 1.0], [1.0, 1.0]]
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0)
    sd = np.where(sd == 0, np.nan, sd)
    Z = Xc / sd
    return (Z.T @ Z) / X.shape[0]


def vif(X, names=None, tol=1e-10):
    """Variance inflation factor per column.

    ``VIF_j = 1 / (1 - R2_j)`` with ``R2_j`` from regressing column *j* on all
    the others, so an exactly redundant column returns ``inf`` rather than a
    finite number. This is computed column by column rather than from the
    inverse Gram matrix on purpose: ``np.linalg.pinv`` on a singular Gram
    returns a minimum-norm pseudo-inverse whose diagonal looks like a VIF of
    about 1, which silently hides exactly the condition VIF exists to detect.

    Above about 5 a coefficient's standard error is more than doubled by
    collinearity with the rest of the design; above 10 the column is barely
    identified; ``inf`` means it is not identified at all and the design must
    change. A constant column (the intercept) gets ``nan`` and is left out of
    the regressions of the others, so it does not change their VIF.

    Returns a Series named ``"vif"``, one value per column of `X` in order,
    indexed by `names` (0, 1, ... without them): ``vif(X, names)["a"]``,
    ``vif(X, names).to_dict()``, and ``dict(zip(names, vif(X, names)))`` all
    pair each name with its own value.

    Cost is one least-squares solve per column, which is fine for the few
    hundred columns a typical FIR design has and slow for thousands.

    >>> import numpy as np
    >>> from seegma.fir import vif
    >>> rng = np.random.default_rng(0)
    >>> a, b = rng.normal(size=(2, 50))
    >>> X = np.column_stack([np.ones(50), a, b, a + b])     # intercept, then a redundant column
    >>> vif(X, ["Intercept", "a", "b", "a+b"]).to_dict()
    {'Intercept': nan, 'a': inf, 'b': inf, 'a+b': inf}
    """
    import pandas as pd

    X = np.asarray(X, float)
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0)
    out = np.full(X.shape[1], np.nan)
    idx = np.flatnonzero(sd > 0)

    for j in idx:
        others = idx[idx != j]
        if others.size == 0:
            continue
        A = Xc[:, others]
        beta, *_ = np.linalg.lstsq(A, Xc[:, j], rcond=None)
        resid = Xc[:, j] - A @ beta
        ss_tot = float(Xc[:, j] @ Xc[:, j])
        r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 1.0
        out[j] = np.inf if r2 >= 1.0 - tol else 1.0 / (1.0 - r2)

    if names is not None and len(names) != X.shape[1]:
        raise ValueError(f"{len(names)} names for {X.shape[1]} columns")
    return pd.Series(out, index=list(names) if names is not None else np.arange(X.shape[1]),
                     name="vif")


def contrast_efficiency(X, contrast, tol=1e-8):
    """Efficiency of a contrast: ``1 / (c' (X'X)^- c)``, or 0 when not estimable.

    Higher is better, and the number is only ever meaningful *relative* to
    another design or another contrast on the same data. Use it to compare
    candidate designs before collecting or fitting anything.

    A contrast is estimable only if ``c`` lies in the row space of ``X``. When
    it does not — which is what a perfectly yoked pair of event families
    produces — there is no unbiased estimator and the efficiency is reported as
    ``0.0``. Taking a pseudo-inverse instead would return a large finite number
    and rank the unidentifiable design as the better one.

    Two regressors that vary independently, then two that never part: their difference cannot be
    estimated.

    >>> import numpy as np
    >>> from seegma.fir import contrast_efficiency
    >>> rng = np.random.default_rng(0)
    >>> a, b = rng.normal(size=200), rng.normal(size=200)
    >>> independent = np.column_stack([a, b])
    >>> yoked = np.column_stack([a, a])                        # the two regressors always together
    >>> round(contrast_efficiency(independent, [1, -1]), 1), contrast_efficiency(yoked, [1, -1])
    (105.2, 0.0)
    """
    c = np.asarray(contrast, float).ravel()
    XtX = np.asarray(X, float).T @ np.asarray(X, float)
    sol, *_ = np.linalg.lstsq(XtX, c, rcond=None)
    resid = c - XtX @ sol
    scale = np.linalg.norm(c)
    if scale > 0 and np.linalg.norm(resid) > tol * scale:
        return 0.0                                     # not estimable
    denom = float(c @ sol)
    return float("inf") if denom <= 0 else 1.0 / denom


def fit_kernels(X, y):
    """Least-squares fit of a lagged design to continuous data.

    `y` is ``(n_channels, n_samples)``. Returns ``(beta, resid_var)`` with beta
    of shape ``(n_columns, n_channels)``. Use :func:`seegma.stats.ols.ols_tvals`
    when you also want t and p.

    >>> import numpy as np
    >>> from seegma.fir import build_design, fit_kernels, kernel_of
    >>> sfreq, n = 100.0, 3000
    >>> onsets = np.arange(100, 2800, 45)                      # 60 events, in samples
    >>> X, names, family, lag = build_design({"stim": onsets}, n, sfreq, tmin=0.0, tmax=0.3)
    >>> y = np.zeros((1, n))                                  # one channel: a ramp over 0.3 s after each event
    >>> for onset in onsets:
    ...     y[0, onset:onset + 31] += np.linspace(0.0, 1.0, 31)
    >>> beta, resid_var = fit_kernels(X, y)
    >>> beta.shape, bool(resid_var[0] < 1e-20)                   # the ramp is recovered exactly
    ((32, 1), True)
    >>> (np.round(beta[[0, 15, 30], 0], 3) + 0.0).tolist()     # + 0.0: a zero that LAPACK leaves at -0.0 prints as 0.0
    [0.0, 0.5, 1.0]
    """
    X = np.asarray(X, float)
    Y = np.asarray(y, float).T                       # (n_samples, n_channels)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"design has {X.shape[0]} samples, data {Y.shape[0]}")
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    dof = max(X.shape[0] - np.linalg.matrix_rank(X), 1)
    return beta, (resid ** 2).sum(axis=0) / dof


def kernel_of(beta, col_family, col_lag, family):
    """Pull one family's kernel out of a fitted beta: ``(lags, values)``.

    `values` is ``(n_lags, n_channels)``.

    >>> import numpy as np
    >>> from seegma.fir import build_design, fit_kernels, kernel_of
    >>> sfreq, n = 100.0, 3000
    >>> onsets = np.arange(100, 2800, 45)                      # 60 events, in samples
    >>> X, names, family, lag = build_design({"stim": onsets}, n, sfreq, tmin=0.0, tmax=0.3)
    >>> y = np.zeros((1, n))                                  # one channel: a ramp over 0.3 s after each event
    >>> for onset in onsets:
    ...     y[0, onset:onset + 31] += np.linspace(0.0, 1.0, 31)
    >>> beta, resid_var = fit_kernels(X, y)
    >>> lags, values = kernel_of(beta, family, lag, "stim")
    >>> lags[[0, -1]].tolist(), values.shape, (np.round(values[[0, 15, 30], 0], 3) + 0.0).tolist()
    ([0.0, 0.3], (31, 1), [0.0, 0.5, 1.0])
    """
    m = col_family == family
    if not m.any():
        raise KeyError(f"no columns for family {family!r}")
    lags = col_lag[m]
    order = np.argsort(lags)
    return lags[order], np.asarray(beta)[m][order]


def window_mean(lags, values, window):
    """Mean of a kernel over a lag window — the usual summary statistic.

    >>> import numpy as np
    >>> from seegma.fir import window_mean, window_slope
    >>> lags = np.linspace(0.0, 0.3, 31)
    >>> ramp, step = lags / 0.3, np.full(31, 0.5)                # two kernels of the same mean
    >>> round(float(window_mean(lags, ramp, (0.0, 0.3))), 3), float(window_mean(lags, step, (0.0, 0.3)))
    (0.5, 0.5)
    >>> window_mean(lags, np.column_stack([ramp, step]), (0.2, 0.3)).round(3).tolist()    # one value per channel
    [0.833, 0.5]
    """
    m = (lags >= window[0]) & (lags <= window[1])
    if not m.any():
        raise ValueError(f"window {window} selects no lags")
    return np.asarray(values)[m].mean(axis=0)


def window_slope(lags, values, window):
    """Least-squares slope of a kernel over a lag window, per second.

    A ramping response and a step response can have the same mean; the slope
    separates them.

    >>> import numpy as np
    >>> from seegma.fir import window_mean, window_slope
    >>> lags = np.linspace(0.0, 0.3, 31)
    >>> ramp, step = lags / 0.3, np.full(31, 0.5)                # two kernels of the same mean
    >>> round(float(window_slope(lags, ramp, (0.0, 0.3))), 3), round(float(window_slope(lags, step, (0.0, 0.3))), 3)
    (3.333, 0.0)
    """
    m = (lags >= window[0]) & (lags <= window[1])
    if m.sum() < 2:
        raise ValueError(f"window {window} selects {m.sum()} lags")
    x = lags[m] - lags[m].mean()
    v = np.asarray(values)[m]
    return (x @ (v - v.mean(axis=0))) / (x @ x)


def sliding_windows(lo, hi, length, step):
    """Sliding ``(start, end)`` windows covering ``[lo, hi]``.

    >>> from seegma.fir import sliding_windows
    >>> sliding_windows(0.0, 1.0, 0.5, 0.25)
    [(0.0, 0.5), (0.25, 0.75), (0.5, 1.0)]
    """
    starts = np.arange(lo, hi - length + 1e-9, step)
    return [(float(s), float(s + length)) for s in starts]
