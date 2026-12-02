"""Crossnobis RDMs over time, and model fits over time.

The source (``perithr_hug_sleep/06ac_bifurcation_update.py``) ran its RDM at a
single early window and again in a loop over time; the loop is what lives here.

The pattern at each window is the response across *channels*, averaged within
the window. Channels are the features; time is not. Flattening channels by
samples instead would multiply the feature count by the window length without
adding independent information, and crossnobis has to estimate a noise
covariance over those features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rdm import crossnobis_rdm, rdm_regression


def _windows(n_times, window, step):
    if window < 1 or step < 1:
        raise ValueError(f"window and step must be >= 1, got {window} and {step}")
    if window > n_times:
        raise ValueError(
            f"window ({window} samples) is longer than the epoch ({n_times} samples)")
    return [(s, s + window) for s in range(0, n_times - window + 1, step)]


def crossnobis_timecourse(X, labels, window=1, step=1, times=None, n_splits=20,
                          seed=0, groups=None):
    """Crossnobis RDM in a sliding window.

    Parameters
    ----------
    X : (n_trials, n_channels, n_times)
        Single-trial responses.
    labels : (n_trials,)
        Condition of each trial.
    window, step : int
        Window length and hop, in samples. The default computes one RDM per
        sample.
    times : (n_times,), optional
        Sample times. When given, the returned centres are in those units
        rather than sample indices.
    groups : (n_trials,), optional
        Run or block of each trial: the halves of every split are then made of
        different runs (:func:`seegma.rsa.crossnobis_rdm`).

    Returns
    -------
    rdms : (n_windows, K, K)
    centres : (n_windows,)
        Window midpoints, in ``times`` units if given, else sample indices.
    conditions : (K,)
        Sorted unique labels, the row/column order of every RDM.

    Notes
    -----
    Every window is estimated independently, so neighbouring windows are
    correlated only through the data, not through the estimator. They are *not*
    independent tests: correcting across time with FDR is the wrong tool, for
    the reason :mod:`seegma.stats.multitest` gives. Use the cluster test, or
    treat the time course as descriptive.

    The same ``seed`` is used for every window, so the split-half draws are
    common across time. That makes the time course smoother than independent
    draws would, and it is deliberate: it keeps a bump in the curve from being
    an artifact of which trials happened to land in which half at that window.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.rsa import crossnobis_timecourse
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(60, 8, 50))
    >>> labels = np.repeat([0, 1, 2], 20)
    >>> X[labels == 2, :, 20:30] += 3.0            # a late, condition-2 response
    >>> rdms, centres, conds = crossnobis_timecourse(X, labels, window=5, step=5)
    >>> rdms.shape, conds.tolist()
    ((10, 3, 3), [0, 1, 2])
    >>> bool(rdms[:, 0, 2].argmax() in (4, 5))     # peak separation is late
    True
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError(
            f"X must be (n_trials, n_channels, n_times), got shape {X.shape}")
    if times is not None and len(times) != X.shape[2]:
        raise ValueError(
            f"times has {len(times)} entries but X has {X.shape[2]} samples")

    bounds = _windows(X.shape[2], int(window), int(step))
    rdms, centres = [], []
    conditions = None
    for lo, hi in bounds:
        D, conditions = crossnobis_rdm(X[:, :, lo:hi].mean(axis=2), labels,
                                       n_splits=n_splits, seed=seed, groups=groups)
        rdms.append(D)
        mid = (lo + hi - 1) / 2.0
        centres.append(np.interp(mid, np.arange(len(times)), times)
                       if times is not None else mid)
    return np.asarray(rdms), np.asarray(centres), conditions


def rsa_timecourse(rdms, models, centres=None):
    """Regress each RDM in a time course on the same model RDMs.

    ``rdms`` is (n_windows, K, K), typically from
    :func:`crossnobis_timecourse`; ``models`` maps a name to a (K, K) model RDM.
    Returns a long DataFrame with columns ``window, centre, model, beta, r`` —
    ``beta`` the standardised partial coefficient with all models fitted
    jointly, ``r`` that model's marginal Spearman correlation. See
    :func:`seegma.rsa.rdm_regression` for why both are reported.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.rsa import graded_rdm, rsa_timecourse
    >>> graded = graded_rdm([0.0, 1.0, 2.0])
    >>> rdms = np.stack([graded * w for w in (0.1, 1.0)])
    >>> out = rsa_timecourse(rdms, {"graded": graded})
    >>> out.model.tolist(), out.window.tolist()
    (['graded', 'graded'], [0, 1])
    """
    rdms = np.asarray(rdms, dtype=float)
    if rdms.ndim != 3:
        raise ValueError(
            f"rdms must be (n_windows, K, K), got shape {rdms.shape}")
    if centres is not None and len(centres) != len(rdms):
        raise ValueError(
            f"centres has {len(centres)} entries but rdms has {len(rdms)} windows")

    rows = []
    for w, D in enumerate(rdms):
        fit = rdm_regression(D, models)
        for name in models:
            rows.append(dict(window=w,
                             centre=centres[w] if centres is not None else w,
                             model=name,
                             beta=fit[f"beta_{name}"],
                             r=fit[f"r_{name}"]))
    return pd.DataFrame(rows, columns=["window", "centre", "model", "beta", "r"])
