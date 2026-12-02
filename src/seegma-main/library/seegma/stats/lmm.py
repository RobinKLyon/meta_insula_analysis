"""
Trial-level mixed models across patients: a patient random slope, Satterthwaite tests, calibration.

:mod:`seegma.stats.group` works on one row per channel: each channel's effect has been estimated
within its patient, and the group test flips the sign of whole patients. This module works one
level down, on one row per trial and channel, and tests a regressor that varies over trials
(decision time, confidence, intensity) in a single model of all patients:

    y ~ x + (1 | patient) + (0 + x | patient) + (1 | patient:channel)

The term that matters is ``(0 + x | patient)``, the random slope: it says that the relation
between `x` and the signal differs from one patient to the next, and puts that difference in the
error of the fixed effect. Without it the model tests the relation against the trials, of which
there are thousands, and not against the patients, of which there are few. On meta_rdk (52 region
tables, Gaussian models of log high gamma, false positives at 0.05 under a regressor shuffled
within patients / under a random sign of each patient's relation):

    intercepts only                             0.11 / 0.44
    patient slope, correlated, always kept      0.03 / 0.08
    patient slope, uncorrelated, always kept    0.07 / 0.12     (0.05 / 0.05 from 7 patients)
    slope kept if the data support it           0.10 / 0.23     (the "parsimonious" rule)

So :func:`group_lmm` keeps the patient slope whatever the fit says, tests the fixed effect with
Satterthwaite's degrees of freedom (as R's lmerTest; statsmodels alone gives a Wald z), and warns
below seven patients. Those rates were measured on one data set: :func:`calibrate_group_lmm`
measures them on yours, and the model is the group test only where it holds its level there.
Otherwise the sign-flip test of :mod:`seegma.stats.group` stays the group test.

The response is taken as Gaussian: model log power (dB, or epochs of ``mode="log"``), not power.

Provenance: ``meta_rdk_seegma/analysis/group_lmm.py``.
"""

from __future__ import annotations

import warnings

import numpy as np

from .group import _fit_best

#: Optimisers every model is fitted with; the fit of highest REML log-likelihood is kept. One alone
#: is not enough: on meta_rdk statsmodels' default (L-BFGS) stopped short of the optimum that lme4
#: reaches on about a third of the tables, while reporting convergence.
BEST_OF = ("lbfgs", "powell", "nm", "cg")

#: Fewest patients for which the default model held its level on meta_rdk (:func:`group_lmm` warns
#: below).
MIN_GROUPS = 7

#: The random-effects structures :func:`group_lmm` fits, as ``(lme4 notation, statsmodels
#: re_formula, variance components)``; ``g`` the patient, ``c`` the channel, ``x`` the tested term.
_STRUCTURES = {
    "maximal": ("(1 + {x} | {g}) + (1 | {g}:{c}) + (0 + {x} | {g}:{c})", "1 + _x",
                ("channel", "channel_slope")),
    "uncorrelated": ("(1 | {g}) + (0 + {x} | {g}) + (1 | {g}:{c}) + (0 + {x} | {g}:{c})", "1",
                     ("slope", "channel", "channel_slope")),
    "slope_correlated": ("(1 + {x} | {g}) + (1 | {g}:{c})", "1 + _x", ("channel",)),
    "slope": ("(1 | {g}) + (0 + {x} | {g}) + (1 | {g}:{c})", "1", ("slope", "channel")),
    "intercept": ("(1 | {g}) + (1 | {g}:{c})", "1", ("channel",)),
}
_VC = {"slope": "0 + _x", "channel": "0 + C(_ch)", "channel_slope": "0 + C(_ch):_x"}


# --------------------------------------------------------------------------- REML, rebuilt

def _blocks(model):
    """Per group, the cross-products the REML log-likelihood needs, computed once.

    With ``U = [Z, M_1, ...]`` (the random-effects design of the group, then the design of each
    variance component): ``U'U``, ``U'X``, ``U'y``, ``X'X``, ``X'y``, ``y'y``, the number of rows
    and the number of columns of each variance component.
    """
    out = []
    for g, group in enumerate(model.group_labels):
        rows = model.row_indices[group]
        y, X = model.endog[rows], model.exog[rows]
        parts = [np.asarray(model.exog_re_li[g], float)] if model.k_re else []
        sizes = []
        for mats in model.exog_vc.mats:
            M = mats[g]
            M = np.asarray(M.todense() if hasattr(M, "todense") else M, float)
            parts.append(M)
            sizes.append(M.shape[1])
        U = np.column_stack(parts) if parts else np.zeros((len(y), 0))
        out.append(dict(n=len(y), sizes=sizes, UtU=U.T @ U, UtX=U.T @ X, Uty=U.T @ y,
                        XtX=X.T @ X, Xty=X.T @ y, yty=float(y @ y), U=U, rows=rows))
    return out


def _theta(result):
    """The variance parameters of a fit as one vector: the lower triangle of the random-effects
    covariance, the variance components, the residual variance. Returns ``(theta, k_re, k_vc)``."""
    k_re = result.model.k_re
    cov = np.asarray(result.cov_re, float).reshape(k_re, k_re)
    vcomp = np.asarray(result.vcomp, float).ravel()
    return np.concatenate([cov[np.tril_indices(k_re)], vcomp, [result.scale]]), k_re, vcomp.size


def _group_cov(theta, k_re, sizes):
    """The covariance of one group's random effects: block-diagonal of G and of each component."""
    n_cov = k_re * (k_re + 1) // 2
    q = k_re + sum(sizes)
    D = np.zeros((q, q))
    G = np.zeros((k_re, k_re))
    G[np.tril_indices(k_re)] = theta[:n_cov]
    D[:k_re, :k_re] = G + G.T - np.diag(np.diag(G))
    pos = k_re
    for k, m in enumerate(sizes):
        D[pos:pos + m, pos:pos + m] = theta[n_cov + k] * np.eye(m)
        pos += m
    return D


def _reml(theta, blocks, k_re):
    """REML log-likelihood (up to a constant), fixed effects and their covariance at `theta`.

    The covariance of a group is ``V = s2 I + U D U'``. Its inverse and determinant are taken
    through the ``q x q`` matrix ``K = I + D U'U / s2`` (q random effects in the group):
    ``V^-1 = (I - U K^-1 D U' / s2) / s2`` and ``log|V| = n log s2 + log|K|``, which hold when D is
    singular (a variance at zero) and cost nothing more with thousands of rows per patient.
    """
    s2 = theta[-1]
    if s2 <= 0:
        return -np.inf, None, None
    XtVX, XtVy, yVy, logdet = 0.0, 0.0, 0.0, 0.0
    for b in blocks:
        D = _group_cov(theta, k_re, b["sizes"])
        K = np.eye(len(D)) + D @ b["UtU"] / s2
        sign, ld = np.linalg.slogdet(K)
        if sign <= 0:
            return -np.inf, None, None
        W = np.linalg.solve(K, D) / s2
        logdet += b["n"] * np.log(s2) + ld
        XtVX = XtVX + (b["XtX"] - b["UtX"].T @ W @ b["UtX"]) / s2
        XtVy = XtVy + (b["Xty"] - b["UtX"].T @ W @ b["Uty"]) / s2
        yVy += (b["yty"] - b["Uty"] @ W @ b["Uty"]) / s2
    sign, ld = np.linalg.slogdet(XtVX)
    if sign <= 0:
        return -np.inf, None, None
    C = np.linalg.inv(XtVX)
    beta = C @ XtVy
    return -0.5 * (logdet + ld + yVy - float(beta @ XtVy)), beta, C


def _gradient(f, x, free, h):
    g = np.zeros(len(x))
    for i in free:
        e = np.zeros(len(x))
        e[i] = h[i]
        g[i] = (f(x + e) - f(x - e)) / (2 * h[i])
    return g


def _hessian(f, x, free, h):
    H = np.zeros((len(x), len(x)))
    for a in free:
        for b in free:
            if b < a:
                continue
            ea, eb = np.zeros(len(x)), np.zeros(len(x))
            ea[a], eb[b] = h[a], h[b]
            H[a, b] = H[b, a] = (f(x + ea + eb) - f(x + ea - eb) - f(x - ea + eb)
                                 + f(x - ea - eb)) / (4 * h[a] * h[b])
    return H


def _boundary(theta, blocks, k_re, k_vc):
    """`theta` with the variances that are zero in effect set to zero: ``(theta, zero)``.

    statsmodels' optimisers stop just above a variance of zero (seen on meta_rdk: a slope sd of
    1e-4 to 2e-4 residual sd), where lme4 returns zero. The curvature there gives no degrees of
    freedom, or fewer than one. A variance below 1e-4 of the residual variance is therefore set to
    zero, with the covariances of its effect, when the REML log-likelihood is the same there.
    `zero` lists the positions in `theta` of the variances at zero.
    """
    n_cov = k_re * (k_re + 1) // 2
    tril = list(zip(*np.tril_indices(k_re)))
    diagonal = {r: i for i, (r, c) in enumerate(tril) if r == c}
    variances = list(diagonal.values()) + list(range(n_cov, n_cov + k_vc))
    ref = max(abs(theta[-1]), 1e-12)
    theta = theta.copy()
    ll = _reml(theta, blocks, k_re)[0]
    for i in variances:
        if 0 < theta[i] <= 1e-4 * ref:
            at_zero = theta.copy()
            at_zero[i] = 0.0
            for q, (r, c) in enumerate(tril):
                if r != c and i in (diagonal[r], diagonal[c]):
                    at_zero[q] = 0.0
            ll_zero = _reml(at_zero, blocks, k_re)[0]
            if ll_zero >= ll - 1e-6:
                theta, ll = at_zero, ll_zero
    return theta, [i for i in variances if theta[i] <= 1e-8 * ref]


def satterthwaite(result, term, rel_step=1e-3):
    """Satterthwaite t test of one fixed effect of a REML fit of ``statsmodels.MixedLM``.

    statsmodels reports a Wald z, which treats the variances as known and is anticonservative with
    few groups. Here the variance of the estimate, ``v(theta)``, is taken as a function of the
    variance parameters ``theta``; with ``A`` the covariance of their estimates (the inverse of
    minus the Hessian of the REML log-likelihood), the degrees of freedom are
    ``2 v ** 2 / (grad v' A grad v)`` (Satterthwaite 1946, as R's lmerTest). The log-likelihood is
    rebuilt from the model's design and the derivatives are numerical. A variance estimated at
    zero, or left just above it by the optimiser, is held fixed, with the covariances of its
    effect: the degrees of freedom are then those of the variances that remain, usually the
    residual's, and the test is that of a model without that random effect.

    Returns a dict: ``estimate``, ``se``, ``df``, ``t``, ``p_satterthwaite``, ``boundary`` (True
    when a variance is at zero: a singular fit, see above), and ``reml_short``, how much the rebuilt log-likelihood could still rise from the estimates (half the Newton
    decrement, or the gain of leaving a variance held at zero). Above about 0.01 the optimiser
    stopped short and the degrees of freedom are not those of the optimum: refit with ``best_of``
    (:func:`seegma.stats.fit_mixedlm`). A negative value, or NaN for ``df`` and the p, means that
    the curvature at the estimates is not that of a maximum.

    Checked against lmerTest 3.1-3 (tests/test_stats_lmm.py); on 13 meta_rdk tables the prototype
    agreed with it to four digits on estimate, df and p for uncorrelated slopes and intercepts,
    singular fits included. With a correlated slope whose correlation is estimated at ±1 the two
    implementations give different df and neither is to be trusted.

    Examples
    --------
    Six patients, forty trials each, the same trials for all: the test of the slope is then the
    one-sample t test of the six patients' slopes, with five degrees of freedom.

    >>> import numpy as np, pandas as pd
    >>> from seegma.stats import fit_mixedlm, satterthwaite
    >>> from seegma.stats.lmm import BEST_OF
    >>> rng = np.random.default_rng(0)
    >>> x = np.tile(np.linspace(-1, 1, 40), 6)
    >>> sub = np.repeat(np.arange(6), 40)
    >>> y = (0.5 + rng.normal(0, 0.3, 6)[sub]) * x + rng.normal(0, 1, 6)[sub] + rng.normal(0, 1, 240)
    >>> df = pd.DataFrame({"subject": sub, "x": x, "y": y})
    >>> m = fit_mixedlm(df, "y ~ x", vc_formula={"slope": "0 + x"}, best_of=BEST_OF)
    >>> round(satterthwaite(m, "x")["df"], 1)
    5.0
    """
    from scipy import stats

    model = result.model
    if not getattr(model, "reml", True):
        raise ValueError("satterthwaite needs a REML fit (reml=True)")
    names = list(model.exog_names)
    if term not in names:
        raise ValueError(f"{term!r} is not a fixed effect of the model: {names}")
    j = names.index(term)
    blocks = _blocks(model)
    theta, k_re, k_vc = _theta(result)
    theta, zero = _boundary(theta, blocks, k_re, k_vc)
    tril = list(zip(*np.tril_indices(k_re)))
    diagonal = {r: i for i, (r, c) in enumerate(tril) if r == c}
    ref = max(abs(theta[-1]), 1e-12)
    fixed = set(zero) | {i for i, (r, c) in enumerate(tril)
                         if r != c and (diagonal[r] in zero or diagonal[c] in zero)}
    free = [i for i in range(len(theta)) if i not in fixed]
    h = np.maximum(np.abs(theta) * rel_step, 1e-6 * ref)

    _, beta, C = _reml(theta, blocks, k_re)
    score = _gradient(lambda th: _reml(th, blocks, k_re)[0], theta, free, h)[free]
    H = _hessian(lambda th: _reml(th, blocks, k_re)[0], theta, free, h)[np.ix_(free, free)]
    A = np.linalg.pinv(-H)
    g = _gradient(lambda th: _reml(th, blocks, k_re)[2][j, j], theta, free, h)[free]
    v = C[j, j]
    denom = float(g @ A @ g)
    df = 2 * v ** 2 / denom if np.isfinite(denom) and denom > 0 else np.nan
    t = beta[j] / np.sqrt(v)
    short = 0.5 * float(score @ A @ score)
    ll0 = _reml(theta, blocks, k_re)[0]
    for i in zero:                                    # a variance held at zero that should not be
        up = theta.copy()
        up[i] = 1e-3 * ref
        short = max(short, _reml(up, blocks, k_re)[0] - ll0)
    return {"estimate": float(beta[j]), "se": float(np.sqrt(v)), "df": float(df), "t": float(t),
            "p_satterthwaite": float(2 * stats.t.sf(abs(t), df)) if np.isfinite(df) else np.nan,
            "boundary": bool(zero), "reml_short": short if np.isfinite(short) else np.nan}


# --------------------------------------------------------------------------- the group model

def _prepare(df, formula, term, groups, nested):
    """The table the models are fitted on, and the name of the tested term."""
    import pandas as pd
    import patsy

    if "~" not in formula:
        raise ValueError(f"formula {formula!r} has no '~'")
    rhs = patsy.ModelDesc.from_formula(formula).rhs_termlist
    fixed = [t.name() for t in rhs if t.name() != "Intercept"]
    if term is None:
        if len(fixed) != 1:
            raise ValueError(f"{formula!r} has several fixed effects {fixed}: name the tested one "
                             f"with term=")
        term = fixed[0]
    if term not in df or not pd.api.types.is_numeric_dtype(df[term]) \
            or pd.api.types.is_bool_dtype(df[term]):
        raise ValueError(f"the tested term {term!r} must be a numeric column of the table (code a "
                         f"contrast as 0/1 or -0.5/0.5): its random slope is fitted on that column")
    if term not in fixed:
        raise ValueError(f"the tested term {term!r} is not a fixed effect of {formula!r}")
    for col in [groups] + ([nested] if nested else []):
        if col not in df:
            raise ValueError(f"table has no {col!r} column")
    d = df.reset_index(drop=True).copy()            # statsmodels splits the groups by index label
    d["_x"] = d[term].astype(float)
    try:
        patsy.dmatrices(formula, d, NA_action="raise")
    except patsy.PatsyError as exc:
        raise ValueError(f"the variables of {formula!r} cannot be read from the table ({exc}); "
                         f"rows with a missing value must be dropped first") from None
    if d[groups].isna().any() or (nested and d[nested].isna().any()):
        raise ValueError(f"missing values in {groups!r} or {nested!r}")
    if d.groupby(groups)["_x"].nunique().min() < 2:
        raise ValueError(f"{term!r} does not vary within some {groups}: a slope cannot be "
                         f"estimated there")
    if nested:
        d["_ch"] = d[nested].astype(str)
        if d.groupby(groups)["_ch"].nunique().max() < 2:
            nested = None           # one channel per patient: not separable from the patient
    return d, term, nested


def _fit_structure(d, formula, groups, nested, name):
    """One structure of ``_STRUCTURES``: ``(result, checks)``; result None if no optimiser fits."""
    from .diagnostics import fit_checks

    _, re_formula, components = _STRUCTURES[name]
    vc = {k: _VC[k] for k in components if nested or not k.startswith("channel")}
    try:
        result, messages = _fit_best(d, formula, groups, re_formula, vc or None, BEST_OF)
    except Exception as exc:
        return None, {"converged": False, "singular": None, "se_finite": False,
                      "warnings": f"{type(exc).__name__}: {exc}"}
    return result, fit_checks(result, messages)


def _describe(name, term, groups, nested):
    text = _STRUCTURES[name][0].format(x=term, g=groups, c=nested)
    if not nested:
        text = " + ".join(p for p in text.split(" + ") if ":None" not in p)
    return text


def _n_parameters(result):
    k_re = result.model.k_re
    return k_re * (k_re + 1) // 2 + len(result.vcomp)


def _parsimonious(d, formula, groups, nested, term, alpha_lrt):
    """Backward selection (Matuschek et al. 2017): ``(name, result, checks, steps)``."""
    import pandas as pd
    from scipy import stats

    names = (["maximal", "uncorrelated", "slope", "intercept"] if nested
             else ["slope_correlated", "slope", "intercept"])
    fits = {name: _fit_structure(d, formula, groups, nested, name) for name in names}

    def usable(name):
        result, checks = fits[name]
        return (result is not None and checks["converged"] and not checks["singular"]
                and checks["se_finite"])

    steps, k = [], 0
    while True:
        result, checks = fits[names[k]]
        step = {"random": names[k], "structure": _describe(names[k], term, groups, nested),
                "llf": getattr(result, "llf", np.nan), "usable": usable(names[k]),
                "singular": checks["singular"], "warnings": checks["warnings"], "p_lrt": np.nan}
        steps.append(step)
        if k == len(names) - 1:
            break
        simpler = fits[names[k + 1]][0]
        if result is not None and simpler is not None:
            n = max(_n_parameters(result) - _n_parameters(simpler), 1)
            step["p_lrt"] = float(stats.chi2.sf(max(2 * (result.llf - simpler.llf), 0.0), n))
        if step["usable"] and step["p_lrt"] < alpha_lrt:
            break                                   # the fuller structure is supported: keep it
        k += 1
    return names[k], *fits[names[k]], pd.DataFrame(steps)


def group_lmm(df, formula="effect ~ x", term=None, groups="subject", nested="channel",
              random="slope", alpha_lrt=0.2, min_subjects=MIN_GROUPS):
    """Test a trial-level regressor across patients, in one mixed model of all their trials.

    `df` has one row per trial and channel (or per trial, with ``nested=None``, when each patient
    brings one signal): the response and the fixed effects of `formula`, the patient (`groups`)
    and the channel (`nested`; its labels may repeat across patients). `term` is the fixed effect
    that is tested, a numeric column (a contrast coded 0/1 or -0.5/0.5); it may be left out when
    `formula` has only one. The other fixed effects are covariates. The response is modelled as
    Gaussian: give log power.

    `random` chooses the random effects, in lme4's notation:

    ``"slope"`` (default)
        ``(1 | patient) + (0 + x | patient) + (1 | patient:channel)``: every patient has their own
        level and their own slope of `term`, every channel its own level. The slope is kept even
        when its variance is estimated at zero. On meta_rdk this held its level from 7 patients.
    ``"slope_correlated"``
        ``(1 + x | patient) + (1 | patient:channel)``: the same with a correlation between a
        patient's level and slope. It held its level from 5 patients on meta_rdk, fitted there
        with lme4 and lmerTest. Here it agrees with lmerTest only when the fit is not singular;
        with few patients the correlation is usually estimated at ±1 (``checks["singular"]``), and
        the degrees of freedom are then smaller than lmerTest's, or NaN. Calibrate it before use.
    ``"parsimonious"``
        backward selection from the fullest structure (channel slopes included), each term dropped
        when a likelihood-ratio test gives ``p >= alpha_lrt`` or the fit is singular (Matuschek et
        al. 2017). With fewer than about 10 patients it ends on intercepts only and inherits their
        false positives: only with :func:`calibrate_group_lmm`. ``steps`` lists the reductions.
    ``"intercept"``
        ``(1 | patient) + (1 | patient:channel)``. Not a group test: it has no patient-level
        variability of the slope in its error (11 % and 44 % of false positives on meta_rdk). It is
        here to reproduce published analyses and to be measured by :func:`calibrate_group_lmm`.

    Returns a dict: ``term``, ``estimate``, ``se``, ``df``, ``t``, ``p_satterthwaite``
    (:func:`satterthwaite`; uncorrected, one test), ``boundary``, ``reml_short``, ``random`` and
    ``structure``
    (the structure fitted, after selection if any), ``n_groups``, ``n_nested``, ``n_obs``,
    ``slope_sd`` (the standard deviation of the patients' slopes, NaN without a slope),
    ``checks`` (:func:`seegma.stats.fit_checks`), ``steps`` (the selection, or None) and
    ``result`` (the statsmodels fit, for :func:`seegma.stats.mixed_residual_checks`).

    It warns when there are fewer than `min_subjects` patients, when the slope variance is estimated
    at zero (the test is then the intercepts-only one), and when no optimiser reached the optimum
    (``reml_short`` beyond ±0.01, or no degrees of freedom). In those cases, and where
    :func:`calibrate_group_lmm` shows more false positives than its `alpha`, test each channel's
    slope within its patient and use :func:`seegma.stats.group_signflip`.

    Examples
    --------
    Eight patients, three channels each, sixty trials; the slope of `x` is 0.4 on average and
    differs between patients.

    >>> import numpy as np, pandas as pd
    >>> from seegma.stats import group_lmm
    >>> rng = np.random.default_rng(1)
    >>> rows = []
    >>> for s in range(8):
    ...     x, slope, level = rng.normal(0, 1, 60), 0.4 + rng.normal(0, 0.15), rng.normal(0, 0.5)
    ...     for c in range(3):
    ...         y = level + rng.normal(0, 0.3) + slope * x + rng.normal(0, 1, 60)
    ...         rows.append(pd.DataFrame({"subject": s, "channel": f"A{c}-A{c + 1}", "x": x, "effect": y}))
    >>> out = group_lmm(pd.concat(rows))
    >>> out["structure"]
    '(1 | subject) + (0 + x | subject) + (1 | subject:channel)'
    >>> bool(out["p_satterthwaite"] < 0.01), bool(5 < out["df"] < 9)
    (True, True)
    """
    if random not in ("slope", "slope_correlated", "parsimonious", "intercept"):
        raise ValueError(f"random must be 'slope', 'slope_correlated', 'parsimonious' or "
                         f"'intercept', got {random!r}")
    d, term, nested_used = _prepare(df, formula, term, groups, nested)
    steps = None
    if random == "parsimonious":
        name, result, checks, steps = _parsimonious(d, formula, groups, nested_used, term, alpha_lrt)
    else:
        name = random
        result, checks = _fit_structure(d, formula, groups, nested_used, name)
    if result is None:
        raise RuntimeError(f"group_lmm: the model could not be fitted ({checks['warnings']})")

    test = satterthwaite(result, term)
    # a variance the optimiser left just above zero is singular too, as lme4 reports it
    checks = {**checks, "singular": bool(checks["singular"] or test["boundary"])}
    out = {"term": term, **test, "random": name,
           "structure": _describe(name, term, groups, nested_used),
           "n_groups": int(d[groups].nunique()),
           "n_nested": int(d.groupby(groups)["_ch"].nunique().sum()) if nested_used else 0,
           "n_obs": len(d), "slope_sd": _slope_sd(result), "checks": checks, "steps": steps,
           "result": result}

    if out["n_groups"] < min_subjects:
        warnings.warn(f"group_lmm: {out['n_groups']} {groups}s. On meta_rdk no mixed model held "
                      f"its false-positive rate with so few (the default one from {MIN_GROUPS}): "
                      f"check it with calibrate_group_lmm, or test the patients' slopes with "
                      f"group_signflip", stacklevel=2)
    if name == "intercept":
        warnings.warn("group_lmm: intercepts only. The slope is tested against the trials, not "
                      "against the patients; this is not a test of the population (11 % and 44 % of "
                      "false positives on meta_rdk)", stacklevel=2)
    elif out["slope_sd"] == 0:
        warnings.warn(f"group_lmm: the variance of the {groups}s' slopes is estimated at zero, so "
                      f"the test is that of an intercepts-only model (df = {out['df']:.0f}), "
                      f"whose false positives are inflated; check with calibrate_group_lmm, or "
                      f"use group_signflip", stacklevel=2)
    elif result.model.k_re > 1 and checks["singular"]:
        warnings.warn("group_lmm: the correlated slope is singular (a correlation of ±1 or a "
                      "variance at zero). Its degrees of freedom differ from lmerTest's and "
                      "neither is to be trusted: use random='slope'", stacklevel=2)
    if not np.isfinite(out["df"]) or not abs(out["reml_short"]) <= 0.01:
        warnings.warn(f"group_lmm: no optimiser reached the optimum (reml_short = "
                      f"{out['reml_short']:.3g}, df = {out['df']:.3g}; {checks['warnings']}): the "
                      f"test is not to be trusted, see refit_optimisers", stacklevel=2)
    return out


def _slope_sd(result):
    """Standard deviation of the groups' slopes of the tested term (column ``_x``); NaN if none,
    0 when the variance is at the boundary (as :func:`satterthwaite` reads it)."""
    theta, k_re, k_vc = _theta(result)
    theta, zero = _boundary(theta, _blocks(result.model), k_re, k_vc)
    names = list(result.model.exog_vc.names)
    if "slope" in names:
        i = k_re * (k_re + 1) // 2 + names.index("slope")
    elif k_re > 1:
        i = 2                                         # (1, 1) of the lower triangle
    else:
        return np.nan
    return 0.0 if i in zero else float(np.sqrt(theta[i]))


# --------------------------------------------------------------------------- calibration

def null_regressor(df, term, groups="subject", trial=None, null="sharp", seed=0):
    """The tested regressor under one of the two nulls of :func:`calibrate_group_lmm`.

    ``"sharp"``
        `term` shuffled across the trials of each patient: no relation in anybody. With several
        channels per trial, `trial` names the column that identifies a patient's trials, and all
        the channels of a trial keep the same value.
    ``"population"``
        each patient's `term` reflected about its mean (``2 * mean - x``) with probability 1/2:
        every patient keeps the size of their own relation, with a random sign, so there is none
        on average in the population. A model that ignores how much patients differ fails here.

    Returns the new values, one per row.

    >>> import pandas as pd
    >>> from seegma.stats import null_regressor
    >>> df = pd.DataFrame({"subject": list("aaaabbbb"), "trial": [0, 0, 1, 1] * 2,
    ...                    "x": [1.0, 1.0, 3.0, 3.0, 5.0, 5.0, 6.0, 6.0]})
    >>> null_regressor(df, "x", trial="trial", null="population", seed=0).tolist()
    [1.0, 1.0, 3.0, 3.0, 6.0, 6.0, 5.0, 5.0]
    """
    import pandas as pd

    if null not in ("sharp", "population"):
        raise ValueError(f"null must be 'sharp' or 'population', got {null!r}")
    rng = np.random.default_rng(seed)
    x = df[term].to_numpy(float)
    out = x.copy()
    for _, idx in sorted(df.groupby(groups).indices.items(), key=lambda kv: str(kv[0])):
        codes = (np.arange(len(idx)) if trial is None
                 else pd.factorize(df[trial].to_numpy()[idx])[0])
        per_trial = np.full(codes.max() + 1, np.nan)
        per_trial[codes] = x[idx]
        if trial is not None and not np.array_equal(per_trial[codes], x[idx]):
            raise ValueError(f"{term!r} differs between rows of the same {trial!r} in "
                             f"{groups} {df[groups].to_numpy()[idx[0]]!r}")
        if null == "sharp":
            out[idx] = rng.permutation(per_trial)[codes]
        elif rng.random() < 0.5:
            out[idx] = 2 * per_trial.mean() - x[idx]
    return out


def calibrate_group_lmm(df, formula="effect ~ x", term=None, groups="subject", nested="channel",
                          trial="trial", random="slope", n_null=100, nulls=("sharp", "population"),
                          alpha=0.05, alpha_lrt=0.2, seed=0):
    """False-positive rate of :func:`group_lmm` on null data made from your own table.

    The whole procedure (the selection of the structure, if any, then the test) is rerun on
    `n_null` data sets per null, in which the tested regressor is replaced by
    :func:`null_regressor` and everything else is left as it is: the patients, their channels and
    trials, the response, the covariates. A group test must reject in about a share `alpha` of
    them. `random` is one structure or a list of them, compared on the same null data sets;
    `trial` names the column that identifies a patient's trials (None with one row per trial).

    Returns a dict:

    ``rates``
        one row per structure and null: ``n`` data sets, ``n_failed`` (no fit, or no degrees of
        freedom; counted as not rejecting), ``n_rejected`` and ``false_positive_rate`` (those with
        ``p <= alpha``), ``p_inflated`` (the exact binomial probability of that many rejections or
        more at a true rate of `alpha`), ``calibrated`` (``p_inflated >= 0.05``: at most 9
        rejections of 100, 62 of 1000), the shares of fits that are ``singular``,
        ``not_converged`` or whose slope variance is zero (``slope_zero``), and the rate of
        rejection among the latter and among the others (``rate_slope_zero``,
        ``rate_slope_positive``): on meta_rdk the false positives came almost entirely from the
        fits with a slope variance of zero (13 % against 0.7 %).
    ``fits``
        one row per fit, the observed data first (``null == "observed"``).
    ``observed``
        :func:`group_lmm` of the table, per structure.

    Use a structure as the group test only if it is calibrated under both nulls, and rerun this
    when the design changes (other windows, other channels, other patients). A hundred data sets
    separate 5 % from 12 % or more, not from 8 %. It costs ``2 * n_null`` fits per structure, each
    with four optimisers: minutes for a region of a few thousand rows.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from seegma.stats import calibrate_group_lmm
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for s in range(6):
    ...     x, slope = rng.normal(0, 1, 30), rng.normal(0, 0.5)
    ...     for c in range(2):
    ...         rows.append(pd.DataFrame({"subject": s, "channel": c, "trial": np.arange(30), "x": x,
    ...                                   "effect": slope * x + rng.normal(0, 1, 30)}))
    >>> cal = calibrate_group_lmm(pd.concat(rows), n_null=4, nulls=("population",))
    >>> cal["rates"][["random", "null", "n"]].values.tolist()
    [['slope', 'population', 4]]
    """
    import pandas as pd
    from scipy import stats

    structures = [random] if isinstance(random, str) else list(random)
    d, term, _ = _prepare(df, formula, term, groups, nested)
    d = d.drop(columns=["_x", "_ch"], errors="ignore")
    if trial is not None and trial not in d:
        raise ValueError(f"table has no {trial!r} column; pass trial=None if each row is a trial")
    seeds = np.random.SeedSequence(seed).generate_state(len(nulls) * n_null)
    jobs = [("observed", 0, d[term].to_numpy(float))]
    jobs += [(null, k + 1, null_regressor(d, term, groups, trial, null, seeds[i * n_null + k]))
             for i, null in enumerate(nulls) for k in range(n_null)]

    rows, observed = [], {}
    for null, k, x in jobs:
        dk = d.assign(**{term: x})
        for name in structures:
            row = {"random": name, "null": null, "draw": k}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out = group_lmm(dk, formula, term, groups, nested, random=name,
                                    alpha_lrt=alpha_lrt)
                row.update({key: out[key] for key in ("estimate", "se", "df", "t", "p_satterthwaite",
                                                      "slope_sd")},
                           selected=out["random"], singular=out["checks"]["singular"],
                           converged=out["checks"]["converged"])
                if null == "observed":
                    observed[name] = out
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    fits = pd.DataFrame(rows)
    for col in ("p_satterthwaite", "slope_sd", "singular", "converged"):
        if col not in fits:
            fits[col] = np.nan

    rates = []
    for (name, null), g in fits[fits["null"] != "observed"].groupby(["random", "null"], sort=False):
        p = g["p_satterthwaite"].to_numpy(float)
        hits = int(np.sum(p <= alpha))
        p_inflated = float(stats.binom.sf(hits - 1, len(g), alpha))
        zero = g["slope_sd"].to_numpy(float) == 0
        positive = g["slope_sd"].to_numpy(float) > 0
        rates.append({"random": name, "null": null, "n": len(g), "n_failed": int(np.isnan(p).sum()),
                      "n_rejected": hits, "false_positive_rate": hits / len(g),
                      "p_inflated": p_inflated, "calibrated": p_inflated >= 0.05,
                      "singular": float(np.mean(g["singular"] == True)),      # noqa: E712
                      "not_converged": float(np.mean(g["converged"] == False)),   # noqa: E712
                      "slope_zero": float(zero.mean()),
                      "rate_slope_zero": float(np.mean(p[zero] <= alpha)) if zero.any() else np.nan,
                      "rate_slope_positive": (float(np.mean(p[positive] <= alpha))
                                              if positive.any() else np.nan)})
    return {"rates": pd.DataFrame(rates), "fits": fits, "observed": observed}
