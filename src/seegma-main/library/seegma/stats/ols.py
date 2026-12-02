"""
Exact ordinary least squares for every channel and time point at once.

The design matrix in a per-channel, per-timepoint mass-univariate analysis
depends only on the trial metadata, so it is identical for every channel and
every time point; only the right-hand side changes. Fitting it once per cell —
the usual pattern — re-parses the formula and rebuilds the design hundreds of
thousands of times. Solving it once turns hours into seconds, which is what
makes permutation testing affordable.

Results are identical to ``statsmodels.formula.api.glm(..., family=Gaussian())``
to machine precision: measured agreement is 4e-15 on coefficients, 2e-14 on
t-values and 4e-15 on p-values. p-values use the normal distribution, matching
statsmodels' GLM default (``use_t=False``); pass ``use_t=True`` for the t
distribution, which is what ``smf.ols`` reports.

Two guards are deliberate. A rank-deficient design raises rather than being
pinv-solved into meaningless coefficients — the failure mode of a regressor that
is constant within the subset you are fitting. And non-finite values raise
rather than propagating, since a NaN regressor is the usual symptom of a
metadata join gone wrong.

Provenance: ``conscious_nap/data_analysis/analysis_utils.py``.
"""

from __future__ import annotations

import numpy as np


def design_matrix(formula_rhs, data):
    """Build a design matrix from a patsy right-hand side.

    ``design_matrix("detected * intensity_db", df)`` returns
    ``(X, column_names)``. ``NA_action="raise"`` so that a missing value fails
    loudly instead of having patsy silently drop those rows, which would
    desynchronise the design from the data.

    >>> from seegma.stats import design_matrix
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> trials = pd.DataFrame({"detected": np.tile([-0.5, 0.5], 50), "intensity": rng.uniform(0, 10, 100)})
    >>> X, names = design_matrix("detected * intensity", trials)
    >>> X.shape, names
    ((100, 4), ['Intercept', 'detected', 'intensity', 'detected:intensity'])
    """
    import patsy

    X = patsy.dmatrix(formula_rhs, data, return_type="dataframe", NA_action="raise")
    return X.to_numpy(float), list(X.columns)


def ols_points(X, Yf, Bf=None, sigma=0.0):
    """OLS of every column of `Yf` ``(n_obs, n_points)`` on `X`, with optional covariates per column.

    `Bf` (same shape as `Yf`) is a covariate that differs between columns, such as each channel's
    own baseline level: column ``j`` of `Yf` is regressed on ``[X, Bf[:, j]]``. Several of them are
    stacked, ``(n_covariates, n_obs, n_points)``: column ``j`` is regressed on ``[X, Bf[0][:, j],
    Bf[1][:, j], ...]``. It is solved for all columns at once by partialling `X` out of both
    (Frisch-Waugh), and their coefficients are returned as the last rows, in the order given. A
    column whose covariates are not identified (one of them constant, or a combination of `X` and
    the others) gets NaN. `sigma` regularises the residual variance as MNE's "hat" adjustment
    does: the variance of every column is increased by ``sigma`` times the largest one, so that a
    point whose variance happens to be tiny cannot give a huge t (0, the default, is plain OLS).

    Returns ``(beta, se, dof)``: ``beta`` and ``se`` are ``(n_coefficients, n_points)``, with
    ``n_coefficients = n_predictors + n_covariates``.
    """
    n = X.shape[0]
    rank = np.linalg.matrix_rank(X)
    XtXi = np.linalg.pinv(X.T @ X)
    A = XtXi @ X.T
    bY = A @ Yf
    Yr = Yf - X @ bY
    if Bf is None:
        dof = n - rank
        scale = (Yr ** 2).sum(axis=0) / dof
        if sigma:
            scale = scale + sigma * scale.max()
        return bY, np.sqrt(np.outer(np.diag(XtXi), scale)), dof
    Bf = np.asarray(Bf, float)
    if Bf.ndim == 2:
        Bf = Bf[None]
    k = Bf.shape[0]
    bB = A @ Bf                                            # (k, n_predictors, n_points)
    Br = Bf - X @ bB                                       # (k, n_obs, n_points)
    G = np.einsum("knp,lnp->pkl", Br, Br)                  # the covariates' cross-products, per point
    rhs = np.einsum("knp,np->pk", Br, Yr)
    diag = np.einsum("pkk->pk", G)
    # not identified: |G| is 0 next to the product of its diagonal (Hadamard's bound)
    singular = ~(np.linalg.det(G) > 1e-10 * diag.prod(axis=1))
    G[singular] = np.eye(k)
    Gi = np.linalg.inv(G)
    Gi[singular] = np.nan
    g = np.einsum("pkl,pl->kp", Gi, rhs)                   # (k, n_points)
    resid = Yr - np.einsum("kp,knp->np", g, Br)
    dof = n - rank - k
    scale = (resid ** 2).sum(axis=0) / dof
    if sigma:
        scale = scale + sigma * np.nanmax(scale)
    var_x = scale * (np.diag(XtXi)[:, None] + np.einsum("kip,pkl,lip->ip", bB, Gi, bB))
    var_g = scale * np.einsum("pkk->kp", Gi)
    return (np.vstack([bY - np.einsum("kp,kip->ip", g, bB), g]),
            np.sqrt(np.vstack([var_x, var_g])), dof)


def ols_tvals(X, Y, use_t=False, covariate=None):
    """Exact OLS for every channel x time point.

    Parameters
    ----------
    X : ``(n_trials, n_predictors)`` design matrix.
    Y : ``(n_trials, n_channels, n_times)`` data.
    use_t : p-values from the t distribution instead of the normal.
    covariate : ``(n_trials, n_channels)`` or ``(n_trials, n_channels, n_times)``, a covariate that
        differs between channels, such as each trial's baseline level in each channel
        (:func:`seegma.preprocess.baseline_level`, with epochs of ``mode="log"``). It enters each
        channel's model as one more regressor; its coefficient is returned last. A list or tuple
        of such arrays gives several (the baseline level, and each trial's count of discharges
        on the channel): one more regressor each, their coefficients last, in the order given.

    Returns
    -------
    beta, tvals, pvals : each ``(n_predictors, n_channels, n_times)``, or
    ``(n_predictors + n_covariates, ...)`` with `covariate`, the covariates' coefficients last.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from seegma.stats import design_matrix, ols_tvals
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"cond": rng.choice([-0.5, 0.5], 100)})
    >>> Y = rng.normal(size=(100, 4, 20))
    >>> Y[:, 1, 10:] += 3.0 * df["cond"].to_numpy()[:, None]    # channel 1 responds
    >>> X, names = design_matrix("cond", df)
    >>> beta, t, p = ols_tvals(X, Y)
    >>> t.shape, names
    ((2, 4, 20), ['Intercept', 'cond'])
    >>> bool(t[1, 1, 15] > 5) and bool(abs(t[1, 0, 15]) < 3)
    True

    Every channel and time point is solved in one pass, which is what makes
    this usable inside a permutation loop.

    With the baseline as a covariate instead of subtracted: the epochs in dB with nothing
    subtracted, and each trial's baseline level in each channel as the covariate. Its slope (last
    row of ``beta``) says how much of the baseline the data want removed; subtraction is the case of
    a slope fixed at 1.

    >>> from seegma.preprocess import baseline_level_from_db
    >>> times = np.linspace(-0.5, 1.0, 20)
    >>> base = baseline_level_from_db(Y, times, baseline=(-0.5, -0.1))     # (100, 4)
    >>> beta, t, p = ols_tvals(X, Y, covariate=base)
    >>> t.shape
    (3, 4, 20)

    A second covariate of the channels, here a made-up count per trial and channel:

    >>> load = rng.poisson(1.0, size=(100, 4)).astype(float)
    >>> ols_tvals(X, Y, covariate=[base, load])[1].shape
    (4, 4, 20)
    """
    from scipy import stats

    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    n, p = X.shape
    if Y.ndim != 3:
        raise ValueError(f"expected (n_trials, n_channels, n_times), got {Y.shape}")
    if Y.shape[0] != n:
        raise ValueError(f"X has {n} rows but Y has {Y.shape[0]}")
    if not np.all(np.isfinite(X)):
        raise ValueError("design matrix contains non-finite values "
                         "(a NaN regressor is the usual cause)")
    if not np.all(np.isfinite(Y)):
        raise ValueError("data contains non-finite values")

    rank = np.linalg.matrix_rank(X)
    if rank < p:
        raise ValueError(f"design matrix is rank deficient ({rank} < {p}): a "
                         "regressor is constant or collinear, so its coefficient "
                         "is not identified")

    shape = Y.shape[1:]
    Yf = Y.reshape(n, -1)
    Bf = None
    if covariate is not None:
        Bf = _stack_covariates(covariate, Y)
    beta, se, dof = ols_points(X, Yf, Bf)
    tvals = beta / se
    pvals = (2 * stats.t.sf(np.abs(tvals), dof) if use_t
             else 2 * stats.norm.sf(np.abs(tvals)))
    k = beta.shape[0]
    return (beta.reshape(k, *shape), tvals.reshape(k, *shape),
            pvals.reshape(k, *shape))


def _broadcast_covariate(covariate, Y):
    """A per-channel covariate ``(n, n_ch)`` or ``(n, n_ch, n_t)`` as Y's shape, checked."""
    B = np.asarray(covariate, float)
    if B.ndim == 2:
        B = B[:, :, None]
    if B.shape[:2] != Y.shape[:2] or B.shape[2] not in (1, Y.shape[2]):
        raise ValueError(f"covariate has shape {np.shape(covariate)}; expected (n_trials, n_channels) "
                         f"or (n_trials, n_channels, n_times) of the data {Y.shape}")
    if not np.all(np.isfinite(B)):
        raise ValueError("covariate contains non-finite values")
    return np.broadcast_to(B, Y.shape)


def _stack_covariates(covariate, Y):
    """The per-channel covariates of `Y` ``(n, n_ch, n_t)`` as ``(n_covariates, n, n_ch * n_t)``,
    what :func:`ols_points` takes: `covariate` is one array (:func:`_broadcast_covariate`) or a
    list or tuple of them."""
    several = covariate if isinstance(covariate, (list, tuple)) else [covariate]
    if not several:
        raise ValueError("covariate is an empty list: give None for no covariate")
    return np.stack([_broadcast_covariate(c, Y).reshape(Y.shape[0], -1) for c in several])


def fit_formula(formula_rhs, data, Y, use_t=False, covariate=None, covariate_name="baseline"):
    """Convenience wrapper: build the design, fit, and label the output.

    Returns ``(results, column_names)`` where `results` is a dict of
    ``{"beta": ..., "t": ..., "p": ...}``, each ``(n_predictors, n_channels,
    n_times)`` in the order of `column_names`. With `covariate` (see :func:`ols_tvals`) its
    coefficient comes last, named `covariate_name`; with a list of covariates, `covariate_name`
    is the list of their names.

    >>> from seegma.stats import fit_formula
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> trials = pd.DataFrame({"detected": np.tile([-0.5, 0.5], 50), "intensity": rng.uniform(0, 10, 100)})
    >>> Y = rng.normal(0, 1.0, (100, 3, 20))                    # trials x channels x times
    >>> Y[:, 0, 10:] += 2.0 * trials["detected"].to_numpy()[:, None]      # channel 0 follows detection, from sample 10
    >>> res, names = fit_formula("detected + intensity", trials, Y)
    >>> names, res["beta"].shape
    (['Intercept', 'detected', 'intensity'], (3, 3, 20))
    >>> j = names.index("detected")
    >>> round(float(res["beta"][j, 0, 10:].mean()), 1), bool(np.abs(res["t"][j, 0, 10:]).min() > 4), bool(np.abs(res["t"][j, 1:]).max() < 4)
    (2.0, True, True)
    """
    X, names = design_matrix(formula_rhs, data)
    if isinstance(covariate, (list, tuple)):
        if isinstance(covariate_name, str) or len(covariate_name) != len(covariate):
            raise ValueError(f"{len(covariate)} covariates: covariate_name must list a name for each")
        covariate_name = list(covariate_name)
    else:
        covariate_name = [covariate_name]
    beta, t, p = ols_tvals(X, Y, use_t=use_t, covariate=covariate)
    if covariate is not None:
        names = names + covariate_name
    return {"beta": beta, "t": t, "p": p}, names


def marginal_effect_centring(data, moderator):
    """Centre a moderator on its sample mean, so an interaction model's main
    effect becomes the *average marginal effect*.

    In ``y ~ a * m`` the coefficient on ``a`` is the simple effect of ``a`` at
    ``m == 0``. The simple effect is linear in the moderator, so its average
    over the sample is the effect at ``mean(m)``. Centring `moderator` on its
    own mean therefore turns that coefficient into the marginal effect, without
    refitting anything else. Centring it on a *level* instead (e.g. a perceptual
    threshold) gives the simple effect at that level. Same model either way —
    only the interpretation of one coefficient changes.

    >>> from seegma.stats import design_matrix, marginal_effect_centring
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> trials = pd.DataFrame({"detected": np.tile([-0.5, 0.5], 50), "intensity": rng.uniform(0, 10, 100)})
    >>> centred = marginal_effect_centring(trials, "intensity")
    >>> round(float(trials["intensity"].mean()), 2), round(abs(float(centred["intensity"].mean())), 6)
    (5.48, 0.0)
    >>> X, names = design_matrix("detected * intensity", centred)         # "detected" is now its effect at the mean intensity
    """
    x = np.asarray(data[moderator], float)
    out = data.copy()
    out[moderator] = x - np.nanmean(x)
    return out
