"""
Checks of a fitted mixed model: did it converge, is it identified, do the residuals fit.

Two parts.

**Simulation-based scaled residuals, for any model** (the approach of the R package DHARMa,
Hartig). Simulate responses from the fitted model; the scaled residual of an observation is where
it falls among its own simulations (the share below it). If the model is right these are uniform
on (0, 1) whatever the distribution, the link or the random effects, so one set of tests serves
every model: :func:`scaled_residuals`, :func:`residual_uniformity`, :func:`residual_dispersion`,
:func:`residual_outliers`, :func:`residual_trend`, together in :func:`residual_checks`. They need
only an ``(n_obs, n_sim)`` matrix of simulated responses, wherever it comes from (statsmodels,
lme4 through rpy2, a Bayesian posterior predictive).

**Checks of a statsmodels MixedLM fit**: :func:`fit_checks` (convergence, singular random
effects, finite standard errors, gradient), :func:`refit_optimisers` (lme4's ``allFit``: does the
answer depend on the optimiser?), :func:`simulate_mixed` and :func:`mixed_residual_checks`.

How the responses are simulated changes the verdict. Redrawing the random effects in every
simulation (DHARMa's default) tests the whole model, random effects included, but with few
patients the simulated spread between patients is so wide that every observation falls in the
middle of it: on meta_rdk, models that fitted acceptably given their patients (dispersion 1.02)
looked grossly underdispersed that way (0.12). Keeping the predicted random effects and redrawing
only the noise tests the distribution of the residuals given the patients.
:func:`mixed_residual_checks` reports both.

Provenance: ``meta_rdk_seegma/analysis/mm_diagnostics.py``.
"""

from __future__ import annotations

import warnings

import numpy as np

# --------------------------------------------------------------------------- scaled residuals


def scaled_residuals(observed, simulated, seed=0):
    """Scaled (quantile) residuals: for each observation, the share of its simulations below it.

    `observed` ``(n_obs,)``, `simulated` ``(n_obs, n_sim)``. Ties, which discrete responses
    produce, are broken at random between the share strictly below and the share at or below, so
    that the residuals of a correct model of counts or binary data are uniform too (the PIT
    residuals of DHARMa from 0.4).

    >>> import numpy as np
    >>> from seegma.stats import scaled_residuals
    >>> rng = np.random.default_rng(0)
    >>> r = scaled_residuals(rng.normal(0, 1, 500), rng.normal(0, 1, (500, 250)))
    >>> bool(0.45 < r.mean() < 0.55)
    True
    """
    y = np.asarray(observed, float)
    sim = np.asarray(simulated, float)
    if sim.ndim != 2 or sim.shape[0] != y.size:
        raise ValueError(f"simulated must be (n_obs, n_sim) with n_obs = {y.size}, got {sim.shape}")
    low = (sim < y[:, None]).mean(axis=1)
    high = (sim <= y[:, None]).mean(axis=1)
    tie = high > low
    r = low.copy()
    r[tie] = np.random.default_rng(seed).uniform(low[tie], high[tie])
    return r


def residual_uniformity(residuals):
    """Kolmogorov-Smirnov test of the scaled residuals against the uniform: ``(D, p)``.

    With thousands of observations the p-value rejects departures too small to matter: read D, the
    largest gap between the two distributions (0.05 is small).
    """
    from scipy import stats

    res = stats.kstest(np.asarray(residuals, float), "uniform", method="asymp")   # as R's ks.test
    return float(res.statistic), float(res.pvalue)


def _two_sided_p(null, observed):
    """Simulation p-value as DHARMa's ``getP``: twice the smaller tail share, at most 1."""
    null = np.asarray(null, float)
    return float(min(1.0, 2 * min(np.mean(null <= observed), np.mean(null >= observed))))


def residual_dispersion(observed, simulated, fitted):
    """Is the spread of the data that of the model? ``(ratio, p)``, DHARMa's default dispersion test.

    The standard deviation of the raw residuals, ``observed - fitted``, is compared with the same
    quantity in every simulated data set. The ratio is the observed variance over the mean
    simulated one: above 1 the data vary more than the model allows (overdispersion), below 1
    less. `fitted` is the model's prediction of each observation; for a mixed model, conditional
    on the random effects.
    """
    y, sim, f = (np.asarray(a, float) for a in (observed, simulated, fitted))
    obs = np.std(y - f, ddof=1)
    null = np.std(sim - f[:, None], axis=0, ddof=1)
    return float(obs ** 2 / np.mean(null ** 2)), _two_sided_p(null, obs)


def residual_outliers(residuals, n_sim):
    """Observations outside all their simulations: ``(share, expected share, binomial p)``.

    A scaled residual of exactly 0 or 1 is an observation below or above every simulation; under a
    correct model each tail has probability ``1 / (n_sim + 1)``.
    """
    from scipy import stats

    r = np.asarray(residuals, float)
    k = int(np.sum((r == 0) | (r == 1)))
    expected = 2 / (n_sim + 1)
    return k / r.size, expected, float(stats.binomtest(k, r.size, expected).pvalue)


def residual_trend(residuals, predictor, n_bins=10):
    """Do the scaled residuals depend on a predictor, or on the fitted values?

    Returns a dict: the Spearman correlation (``rho``, ``p_rho``), and a chi-square test of the
    residuals' quartiles across quantile bins of the predictor (``chi2``, ``p_bins``), which sees
    a mean or a variance that is wrong in part of the range (residuals piling up near 0 or 1 in
    some bins). DHARMa uses quantile regression for this; the binned test needs only scipy.
    """
    import pandas as pd
    from scipy import stats

    r = np.asarray(residuals, float)
    x = np.asarray(predictor, float)
    if np.ptp(x) == 0:                                # nothing to follow
        return {"rho": np.nan, "p_rho": np.nan, "chi2": np.nan, "p_bins": np.nan}
    rho, p_rho = stats.spearmanr(r, x)
    bins = pd.qcut(pd.Series(x).rank(method="first"), q=min(n_bins, len(np.unique(x))), labels=False)
    cells = pd.crosstab(bins, np.minimum((r * 4).astype(int), 3))
    chi2, p_bins, _, _ = stats.chi2_contingency(cells)
    return {"rho": float(rho), "p_rho": float(p_rho), "chi2": float(chi2), "p_bins": float(p_bins)}


def residual_checks(observed, simulated, fitted, predictors=None, trend_fitted=None, seed=0):
    """All the residual checks of one model: ``(one-row DataFrame, scaled residuals)``.

    The row holds the uniformity (``ks_d``, ``ks_p``), the dispersion (``dispersion``,
    ``dispersion_p``), the outliers (``outliers``, ``outliers_expected``, ``outliers_p``), and
    the trend against the fitted values (``fitted_rho``...) and against each of `predictors`
    (a dict of name to values: ``<name>_rho``...).

    `fitted` serves the dispersion test. The trend is tested against `trend_fitted` when given:
    with simulations that redraw the random effects, pass the prediction from the fixed effects
    alone there, because such residuals correlate with predictions that contain the predicted
    random effects even when the model is right.

    Examples
    --------
    Data with a variance that grows with the predictor, modelled with a constant one: the
    residuals are too spread where `x` is large.

    >>> import numpy as np
    >>> from seegma.stats import residual_checks
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0, 1, 2000)
    >>> y = rng.normal(0, 0.2 + 2 * x)
    >>> row, r = residual_checks(y, rng.normal(0, y.std(), (2000, 250)), np.zeros(2000), {"x": x})
    >>> bool(row["x_p_bins"][0] < 0.001), bool(row["ks_d"][0] > 0.05)
    (True, True)
    """
    import pandas as pd

    r = scaled_residuals(observed, simulated, seed=seed)
    ks_d, ks_p = residual_uniformity(r)
    dispersion, dispersion_p = residual_dispersion(observed, simulated, fitted)
    share, expected, outliers_p = residual_outliers(r, np.asarray(simulated).shape[1])
    row = {"ks_d": ks_d, "ks_p": ks_p, "dispersion": dispersion, "dispersion_p": dispersion_p,
           "outliers": share, "outliers_expected": expected, "outliers_p": outliers_p}
    trend = residual_trend(r, fitted if trend_fitted is None else trend_fitted)
    row.update({f"fitted_{k}": v for k, v in trend.items()})
    for name, values in (predictors or {}).items():
        row.update({f"{name}_{k}": v for k, v in residual_trend(r, values).items()})
    return pd.DataFrame([row]), r


# --------------------------------------------------------------------------- statsmodels MixedLM

def fit_checks(result, messages=(), tol_singular=1e-6):
    """Convergence and identifiability of a statsmodels MixedLM fit, as lme4 checks its own.

    Returns a dict:

    ``converged``
        the optimiser's own flag.
    ``singular``
        a random-effects covariance with an eigenvalue at zero (below `tol_singular` times its
        largest), a random effect whose standard deviation is below 1e-4 of the residual's (which
        the eigenvalues miss when there is one random effect), a variance component at zero, or a
        correlation of ±1 (lme4's ``isSingular``):
        the data do not identify the structure, most often a random slope whose variance cannot
        be told from zero with few groups. An optimiser can also leave such a variance just above
        these thresholds: :func:`seegma.stats.satterthwaite` recognises it from the likelihood
        (``boundary``), and :func:`seegma.stats.group_lmm` counts it as singular.
    ``se_finite``
        all the standard errors statsmodels gives the fixed effects are finite (they are not when
        its Hessian is not positive definite, as at a variance of zero; :func:`satterthwaite`
        computes its own).
    ``gradient_norm``
        the norm of the score at the estimates, near zero at a proper maximum (NaN when
        statsmodels cannot give it).
    ``min_eigen_re``
        the smallest eigenvalue of the random-effects covariance.
    ``warnings``
        `messages` joined: what statsmodels warned during the fit, when the caller kept it
        (:func:`seegma.stats.group_lmm` does). "MLE may be on the boundary" alone is often a
        false alarm; :func:`refit_optimisers` tells.

    >>> from seegma.stats import fit_checks, fit_mixedlm
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> subject = np.repeat([f"s{i}" for i in range(8)], 12)
    >>> df = pd.DataFrame({"subject": subject, "effect": 0.5 + np.repeat(rng.normal(0, 0.5, 8), 12) + rng.normal(0, 1.0, 96)})
    >>> checks = fit_checks(fit_mixedlm(df))                      # effect ~ 1 + (1 | subject)
    >>> sorted(checks)
    ['converged', 'gradient_norm', 'min_eigen_re', 'se_finite', 'singular', 'warnings']
    >>> checks["converged"], checks["singular"], checks["se_finite"]
    (True, False, True)
    """
    k_re = result.model.k_re
    cov = np.asarray(result.cov_re, float).reshape(k_re, k_re)
    eigen = np.linalg.eigvalsh(cov) if k_re else np.array([1.0])
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(sd, sd) if k_re > 1 and np.all(sd > 0) else np.eye(k_re)
    vcomp = np.asarray(result.vcomp, float).ravel()
    ref = max(float(result.scale), float(eigen.max()), *vcomp.tolist(), 1e-300)
    singular = bool(eigen.min() <= tol_singular * max(eigen.max(), 1e-300)
                    or np.any(sd < 1e-4 * np.sqrt(result.scale))
                    or np.any(vcomp <= tol_singular * ref)
                    or np.any(np.abs(corr[np.triu_indices(k_re, 1)]) > 1 - 1e-6))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gradient = float(np.linalg.norm(result.model.score(result.params_object)))
    except Exception:
        gradient = np.nan
    with np.errstate(invalid="ignore"):
        se_finite = bool(np.all(np.isfinite(np.asarray(result.bse_fe, float))))
    return {"converged": bool(result.converged), "singular": singular, "se_finite": se_finite,
            "gradient_norm": gradient, "min_eigen_re": float(eigen.min()),
            "warnings": " | ".join(messages)}


def refit_optimisers(df, formula, groups="subject", re_formula="~ 1", vc_formula=None,
                     methods=("lbfgs", "bfgs", "cg", "powell", "nm")):
    """Refit one model with several optimisers (lme4's ``allFit``): one row per optimiser.

    Each row holds the REML log-likelihood (``llf``), the fixed effects (``fe_<name>``) and
    :func:`fit_checks`. If the optimisers that reach the highest log-likelihood agree on the fixed
    effects, a warning from one of them is a false alarm; if the log-likelihoods differ, the
    lower ones stopped short and their estimates are wrong, whatever they report; if the best
    ones disagree on the estimates, the model is not identified by the data. An optimiser that
    fails outright gets a row with its ``error``: with statsmodels 0.15, ``"lbfgs"`` stops on a
    singular matrix for most random-intercept models on Linux where it converges on macOS, the
    same versions of numpy and scipy otherwise.

    >>> from seegma.stats import refit_optimisers
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> subject = np.repeat([f"s{i}" for i in range(8)], 12)
    >>> df = pd.DataFrame({"subject": subject, "effect": 0.5 + np.repeat(rng.normal(0, 0.5, 8), 12) + rng.normal(0, 1.0, 96)})
    >>> table = refit_optimisers(df, "effect ~ 1", methods=("bfgs", "powell", "nm"))
    >>> list(table.columns)
    ['method', 'llf', 'fe_Intercept', 'converged', 'singular', 'se_finite', 'gradient_norm', 'min_eigen_re', 'warnings']
    >>> bool(np.ptp(table["llf"]) < 1e-3), bool(np.ptp(table["fe_Intercept"]) < 1e-3)     # the three agree: the fit can be trusted
    (True, True)
    """
    import pandas as pd

    from .group import _fit_best

    rows = []
    for method in methods:
        try:
            result, messages = _fit_best(df, formula, groups, re_formula, vc_formula, [method])
            rows.append({"method": method, "llf": float(result.llf),
                         **{f"fe_{k}": float(v) for k, v in result.fe_params.items()},
                         **fit_checks(result, messages[:-1])})
        except Exception as exc:                       # some optimisers fail outright
            rows.append({"method": method, "error": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows)


def _conditional_fitted(result):
    """Predictions given the predicted random effects, also when a variance is zero.

    statsmodels' ``fittedvalues`` inverts the random-effects covariance and refuses a singular
    one. The predicted effects ``u = (s2 I + D U'U)^-1 D U'(y - X beta)`` need no inverse of D.
    """
    from .lmm import _blocks, _group_cov, _theta

    model = result.model
    theta, k_re, _ = _theta(result)
    beta = np.asarray(result.fe_params, float)
    fitted = model.exog @ beta
    for b in _blocks(model):
        D = _group_cov(theta, k_re, b["sizes"])
        u = np.linalg.solve(theta[-1] * np.eye(len(D)) + D @ b["UtU"],
                            D @ (b["Uty"] - b["UtX"] @ beta))
        fitted[b["rows"]] += b["U"] @ u
    return fitted


def simulate_mixed(result, n_sim=250, conditional=False, seed=0):
    """Responses simulated from a fitted statsmodels MixedLM: ``(n_obs, n_sim)``, rows as the data.

    ``conditional=False``: new random effects in every simulation, drawn from the estimated
    covariance and variance components, plus noise of the residual variance: the whole model, as
    DHARMa simulates from lme4 by default. ``conditional=True``: the predicted random effects are
    kept and only the noise is redrawn: the residual distribution given the groups.
    """
    from .lmm import _blocks, _group_cov, _theta

    model = result.model
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, np.sqrt(result.scale), size=(model.endog.size, n_sim))
    if conditional:
        return _conditional_fitted(result)[:, None] + noise
    theta, k_re, _ = _theta(result)
    sims = np.repeat((model.exog @ np.asarray(result.fe_params, float))[:, None], n_sim, axis=1)
    for b in _blocks(model):
        D = _group_cov(theta, k_re, b["sizes"])
        if len(D):
            u = rng.multivariate_normal(np.zeros(len(D)), D, size=n_sim, method="eigh").T
            sims[b["rows"]] += b["U"] @ u
    return sims + noise


def mixed_residual_checks(result, predictors=None, n_sim=250, seed=0):
    """The residual checks of a fitted statsmodels MixedLM, simulated both ways.

    Returns a DataFrame with two rows (:func:`residual_checks`), indexed by how the responses
    were simulated:

    ``"conditional"``
        the predicted random effects kept, the noise redrawn: are the residuals Gaussian with one
        variance, given the patients and channels? This is the row to read for the family
        (log power or not) and for a variance that changes with a predictor.
    ``"unconditional"``
        the random effects redrawn (DHARMa's default): the model as a whole. With few groups the
        dispersion of this row falls far below 1 for a model that is right, because the simulated
        groups spread more than the few observed ones; its trend is tested against the prediction
        of the fixed effects alone.

    `predictors` is a dict of name to values (one per row of the data) to test trends against,
    usually the tested regressor.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from seegma.stats import fit_mixedlm, mixed_residual_checks
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"subject": np.repeat(np.arange(8), 100), "x": rng.normal(0, 1, 800)})
    >>> df["y"] = rng.normal(0, 1, 8)[df["subject"]] + 0.3 * df["x"] + rng.normal(0, 1, 800)
    >>> checks = mixed_residual_checks(fit_mixedlm(df, "y ~ x"), {"x": df["x"]})
    >>> bool(0.9 < checks.loc["conditional", "dispersion"] < 1.1)
    True
    """
    import pandas as pd

    model = result.model
    conditional = _conditional_fitted(result)
    marginal = model.exog @ np.asarray(result.fe_params, float)
    rows = {}
    for name, trend in (("conditional", conditional), ("unconditional", marginal)):
        sims = simulate_mixed(result, n_sim=n_sim, conditional=name == "conditional", seed=seed)
        rows[name] = residual_checks(model.endog, sims, conditional, predictors,
                                     trend_fitted=trend, seed=seed)[0].iloc[0]
    return pd.DataFrame(rows).T.rename_axis("simulation")
