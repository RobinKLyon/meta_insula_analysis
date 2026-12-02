"""
Group-level models over channels, with a sign-flip null.

The common group test in intracranial work counts how many channels reached
significance and compares that count against a permutation null. It is exact and
assumption-free, but it throws away two things: the *size* of each channel's
effect and its *sign*. A region whose channels split evenly into strong positive
and strong negative effects counts the same as one where they all lean the same
way.

This tests the alternative. One row per channel — that channel's effect, averaged
over the tested window — and per region the mean of the subjects' means, tested
by flipping the sign of every channel of a subject together (:func:`signflip_p`,
:func:`group_signflip`). That respects the exchangeable unit, which is the subject,
not the channel.

The mixed model

    effect ~ 1 + (1 | subject)

estimates the same mean, its random intercept absorbing the fact that a subject's
channels share a montage, a reference and a brain (:func:`fit_mixedlm`, or
``group_signflip(wald=True)``). **Do not read its p-value when there are few
subjects.** With a handful of patients the asymptotics behind the Wald p-value do
not hold, and channels within a subject are spatially correlated in ways the
random intercept only partly absorbs: the sign flip gives the honest null.

Where a nuisance variable is available — per-channel responsiveness, signal-to-
noise, trial count — put it in the model. Two effect maps are both larger
wherever the recording is better, so without it a positive coefficient can mean
no more than "good channels show more of everything". In :func:`group_signflip` a
covariate enters the sign-flip null: it is centred within the region, and the
residuals of the effect on it are what is flipped (Freedman-Lane), so the
variance it explains leaves the null (and, with ``wald=True``, the model, whose
intercept stays the region's effect at the average covariate).

When the timing is the question, :func:`group_signflip_time` is the same sign-flip test on one
time course per patient, corrected over time.

Everything here starts from one number per channel. A regressor that varies over
trials can also be tested in one model of all the patients' trials, with a random
slope per patient: :mod:`seegma.stats.lmm`.

Provenance: ``pink_absence/analysis/ieeg/group_mixed.py``.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np

#: Optimisers of the mixed models, tried in turn until one converges. Not L-BFGS:
#: with statsmodels 0.15 it stops at an intercept of exactly 0 (Wald p = 1) in
#: about half of the fits of 8 subjects x 12 channels, reporting convergence,
#: while Powell and Nelder-Mead agree to 1e-4 on every one of them.
FIT_METHODS = ["powell", "nm"]


def channel_table(effects, subjects, channels, roi=None, **covariates):
    """Assemble the one-row-per-channel table the models below expect.

    `effects`, `subjects` and `channels` have one value per channel; `roi` and any covariate
    (``snr=...``) too. ``channel_uid`` joins the subject and the channel, since two patients can
    both have an ``A1-A2``.

    >>> import numpy as np
    >>> from seegma.stats import channel_table
    >>> rng = np.random.default_rng(0)
    >>> subjects = np.repeat([f"s{i}" for i in range(8)], 6)          # 8 patients, 6 channels each
    >>> channels = [f"{s}-ch{k}" for s in subjects[::6] for k in range(6)]
    >>> roi = np.tile(["insula"] * 3 + ["motor"] * 3, 8)
    >>> effect = rng.normal(0.0, 1.0, 48) + np.where(roi == "insula", 1.5, 0.0)
    >>> df = channel_table(effect, subjects, channels, roi=roi, snr=rng.normal(10, 2, 48))
    >>> list(df.columns), df.shape
    (['subject', 'channel', 'effect', 'roi', 'snr', 'channel_uid'], (48, 6))
    """
    import pandas as pd

    tab = pd.DataFrame({"subject": np.asarray(subjects),
                        "channel": np.asarray(channels),
                        "effect": np.asarray(effects, float)})
    if roi is not None:
        tab["roi"] = np.asarray(roi)
    for k, v in covariates.items():
        tab[k] = np.asarray(v)
    # Globally unique channel ids: lme4 and statsmodels both pool repeated
    # labels silently rather than erroring, and montage labels repeat across
    # patients almost by construction.
    tab["channel_uid"] = tab["subject"].astype(str) + "_" + tab["channel"].astype(str)
    if tab["channel_uid"].duplicated().any():
        raise ValueError("duplicate subject/channel pairs in the table")
    return tab


def fit_mixedlm(df, formula="effect ~ 1", groups="subject", re_formula="~ 1", vc_formula=None,
              best_of=None):
    """Fit one mixed model. Thin wrapper on ``statsmodels.MixedLM``.

    Returns the fitted results object. The p-value it reports is a Wald z-test
    and is anticonservative with few subjects — see :func:`signflip_p`.

    The default, a random intercept per subject, suits a table with one row per channel
    (:func:`channel_table`). It does not suit a table with one row per trial and channel: a
    regressor that varies over trials then needs a random slope per subject, or the model tests it
    against the trials and not against the subjects. On meta_rdk, intercepts-only models of such
    tables gave 11 % of false positives at 0.05 when the regressor was shuffled within patients and
    44 % when each patient's relation was given a random sign. For those tables use
    :func:`seegma.stats.group_lmm`.

    `vc_formula` passes variance components nested in the groups (statsmodels' ``vc_formula``).
    `best_of`, a sequence of optimisers (:data:`seegma.stats.lmm.BEST_OF`), fits with each and keeps
    the fit of highest log-likelihood, instead of taking the first of Powell and Nelder-Mead that
    converges: with random slopes or variance components one optimiser alone can stop short of the
    optimum while reporting convergence.

    >>> import numpy as np
    >>> from seegma.stats import channel_table, fit_mixedlm
    >>> rng = np.random.default_rng(0)
    >>> subjects = np.repeat([f"s{i}" for i in range(8)], 6)          # 8 patients, 6 channels each
    >>> channels = [f"{s}-ch{k}" for s in subjects[::6] for k in range(6)]
    >>> roi = np.tile(["insula"] * 3 + ["motor"] * 3, 8)
    >>> effect = rng.normal(0.0, 1.0, 48) + np.where(roi == "insula", 1.5, 0.0)
    >>> df = channel_table(effect, subjects, channels, roi=roi, snr=rng.normal(10, 2, 48))
    >>> fit = fit_mixedlm(df[df.roi == "insula"])                    # effect ~ 1 + (1 | subject)
    >>> round(float(fit.params["Intercept"]), 1)
    1.5
    """
    if best_of is not None:
        return _fit_best(df, formula, groups, re_formula, vc_formula, best_of)[0]
    import statsmodels.formula.api as smf

    return smf.mixedlm(formula, data=df, groups=df[groups], re_formula=re_formula,
                       vc_formula=vc_formula).fit(method=FIT_METHODS, maxiter=5000)


def _fit_best(df, formula, groups, re_formula, vc_formula, methods, reml=True):
    """Fit with each optimiser of `methods` and keep the highest log-likelihood.

    Returns ``(result, messages)``: the warnings statsmodels raised for the fit that is kept
    (convergence, boundary, Hessian), and the optimiser it came from. A fit whose log-likelihood
    is not finite is left out: L-BFGS can stop at a variance of zero with a log-likelihood of
    ``inf``, which would win every comparison (on meta_rdk such a fit gave p = 1e-9 where lmerTest
    gives 0.24).
    """
    import statsmodels.formula.api as smf

    best, best_messages, failure = None, [], ""
    for method in methods:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = smf.mixedlm(formula, data=df, groups=df[groups], re_formula=re_formula,
                                     vc_formula=vc_formula).fit(method=method, reml=reml,
                                                                maxiter=5000)
            except Exception as exc:                  # an optimiser that fails outright
                failure = f"{type(exc).__name__}: {exc}"
                continue
        if not np.isfinite(result.llf):
            continue
        if best is None or result.llf > best.llf + 1e-9:
            best = result
            best_messages = [str(w.message) for w in caught] + [f"optimizer: {method}"]
    if best is None:
        raise RuntimeError(f"no optimiser of {tuple(methods)} could fit {formula!r} ({failure})")
    return best, best_messages


def nuisance_design(df, formula="effect ~ 1", groups="subject", weights=None):
    """The covariates of `formula` as centred columns: ``(n_channels, k)`` DataFrame.

    The right-hand side of `formula` is expanded by patsy (a categorical
    covariate becomes its dummy columns), the intercept dropped, and each column
    centred on its mean of subject means — the weighting of the default
    statistic of :func:`signflip_p`, whose value on every column is then zero.
    With the covariates centred so, the intercept of ``effect ~ 1 + covariates``
    is the effect at the average covariate. Zero columns for ``"effect ~ 1"``. With `weights` (one
    per channel, see :func:`signflip_p`) the subject means are weighted, as the statistic is.

    >>> import pandas as pd
    >>> from seegma.stats.group import nuisance_design
    >>> df = pd.DataFrame({"subject": ["a", "a", "b"], "effect": [1.0, 2.0, 3.0],
    ...                    "snr": [1.0, 3.0, 4.0]})
    >>> nuisance_design(df, "effect ~ 1 + snr")["snr"].tolist()     # subject means 2 and 4
    [-2.0, 0.0, 1.0]
    >>> nuisance_design(df).shape
    (3, 0)
    """
    import patsy

    lhs, rhs = formula.split("~", 1)
    if lhs.strip() != "effect":
        raise ValueError(f"the response of {formula!r} must be 'effect'")
    Z = patsy.dmatrix(rhs, df, return_type="dataframe", NA_action="raise")
    Z = Z.drop(columns=[c for c in Z.columns if c == "Intercept"])
    if Z.shape[1]:
        Z = Z - _subject_mean(Z, df[groups].to_numpy(), _weights(df, weights)).mean()
    return Z.set_axis(df.index)


def _weights(df, weights):
    """Per-channel weights as an array: ones without `weights`, else the column or array given."""
    if weights is None:
        return np.ones(len(df))
    w = np.asarray(df[weights] if isinstance(weights, str) else weights, float)
    if w.shape != (len(df),) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("weights must be one positive finite value per channel")
    return w


def _subject_mean(values, subjects, w):
    """Weighted mean per subject of `values` (a Series or DataFrame with one row per channel)."""
    import pandas as pd

    v = values.to_frame() if isinstance(values, pd.Series) else values
    num = v.mul(w, axis=0).groupby(subjects).sum()
    out = num.div(pd.Series(w, index=v.index).groupby(subjects).sum(), axis=0)
    return out.iloc[:, 0] if isinstance(values, pd.Series) else out


def signflip_floor(n_subjects):
    """The smallest two-sided p-value :func:`signflip_p` can return with `n_subjects` subjects.

    Flipping whole subjects gives only ``2 ** n_subjects`` sign patterns, and for the default
    statistic a pattern and its mirror give the same absolute value, so the exact p-value
    (signflip_p enumerates the patterns when there are few) cannot fall below
    ``2 / 2 ** n_subjects``. With three subjects that is 0.25: the test cannot reject at 0.05
    whatever the data, and a large p_signflip there says the test is blind, not that there is no
    effect. Six subjects are the fewest that can reach 0.05 (0.031).

    >>> from seegma.stats import signflip_floor
    >>> signflip_floor(3), signflip_floor(6)
    (0.25, 0.03125)
    """
    return 2.0 ** (1 - int(n_subjects))


def _freedman_lane(df, nuisance):
    """The effect split into ``(residual, fitted)`` on the nuisance covariates.

    The residual is what a sign flip may flip; the fitted part is added back unflipped
    (Freedman-Lane). Without covariates the residual is the effect itself and the fitted part 0.
    """
    y = df["effect"].to_numpy(float)
    fitted = np.zeros_like(y)
    if nuisance is not None and np.shape(nuisance)[1]:
        Z = np.asarray(nuisance, float)
        gamma, *_ = np.linalg.lstsq(Z, y, rcond=None)
        fitted = Z @ gamma
    return y - fitted, fitted


def _studentised(subject_means):
    """One-sample t of subject means along the last axis; 0 where they do not vary."""
    m = np.asarray(subject_means, float)
    sd = m.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = m.mean(axis=-1) / (sd / np.sqrt(m.shape[-1]))
    return np.where(sd > 0, t, 0.0)


def signflip_fwe(regions, n_perms=5000, seed=0):
    """Family-wise p-values across regions, from one set of sign flips shared by all of them.

    `regions` maps a region name to ``(subjects, resid, fitted)`` or ``(subjects, resid, fitted,
    weights)``: for each channel of that region its subject, its effect split into residual and
    fitted part (:func:`_freedman_lane`), and optionally its weight in its subject's mean.
    Each pattern of signs is drawn once for all the subjects of the study and applied to every
    region, so the regions share their subjects' signs, as they share their subjects. The
    statistic of a region is the t of its subject means, which makes regions with different
    spread comparable; the null of a pattern is the largest |t| over the regions, and the p-value
    of a region is the share of patterns whose largest |t| reaches its own (the max-statistic
    control of the family-wise error).

    With covariates, the subject means are those of the residuals, in the observed t as in every
    pattern: what :func:`signflip_p` flips. The fitted part must average to zero over the subject
    means (covariates centred by :func:`nuisance_design`), so that the mean tested is still the
    region's effect; its spread is what the covariates leave. A pattern and its mirror then give
    the same |t|, and for a region taken alone the p-value is that of :func:`signflip_p`: the t
    orders the patterns as the mean does. (Until 2026-10-12 the fitted part was added back
    unflipped before the t, which broke that symmetry: ``p_fwe`` could fall to ``1 / 2 ** n``,
    below the region's own ``p_signflip``.)

    Unlike Benjamini-Hochberg or Bonferroni, this does not multiply the floor by the number of
    regions: a region cannot go below ``2 / 2 ** n`` for its ``n`` subjects, whatever the number
    of regions tested alongside it (:func:`signflip_floor`), nor below its own
    :func:`signflip_p` - exactly when every pattern is enumerated (``2 ** n_subjects <= n_perms``
    over the subjects of all regions), up to the error of the random draws otherwise. Returns
    ``{region: (t, p_fwe)}``.
    """
    names = list(regions)
    all_subjects = np.unique(np.concatenate([np.asarray(regions[r][0]).astype(str) for r in names]))
    rng = np.random.default_rng(seed)
    exact = 2 ** all_subjects.size <= n_perms
    if exact:
        patterns = np.array(list(itertools.product([1.0, -1.0], repeat=all_subjects.size)))
    else:
        patterns = rng.choice([-1.0, 1.0], size=(n_perms, all_subjects.size))

    observed, null = {}, []
    for r in names:
        subjects, resid, fitted = regions[r][:3]
        w = np.asarray(regions[r][3], float) if len(regions[r]) > 3 else np.ones(len(resid))
        subjects = np.asarray(subjects).astype(str)
        own = np.unique(subjects)
        mr = np.array([np.average(resid[subjects == s], weights=w[subjects == s]) for s in own])
        mf = np.array([np.average(fitted[subjects == s], weights=w[subjects == s]) for s in own])
        cols = np.searchsorted(all_subjects, own)
        if abs(mf.mean()) > 1e-8 * max(1.0, np.abs(mr).max(), np.abs(mf).max()):
            raise ValueError(f"region {r!r}: the fitted part does not average to zero over the "
                             f"subject means; centre the covariates with nuisance_design")
        observed[r] = float(_studentised(mr))
        null.append(np.abs(_studentised(patterns[:, cols] * mr)))
    top = np.max(null, axis=0)                      # largest |t| over the regions, per pattern
    out = {}
    for r in names:
        reached = np.sum(top >= abs(observed[r]) - 1e-12 * max(1.0, abs(observed[r])))
        out[r] = (observed[r], float(reached / len(top) if exact else (1 + reached) / (n_perms + 1)))
    return out


def signflip_p(df, statistic=None, n_perms=5000, seed=0, groups="subject",
                nuisance=None, weights=None):
    """Permutation p-value for a group effect, flipping whole subjects.

    The exchangeable unit is the subject: under the null, a subject's whole set
    of channel effects could equally have come out with the opposite sign. Every
    channel of a subject is therefore flipped together, which is what keeps the
    within-subject spatial correlation intact under the null.

    `statistic` is a callable ``df -> float``; the default is the mean effect
    over channels of the subject means, which is robust to unequal channel
    counts. Returns ``(observed, p_two_sided, null)``.

    `weights` (a column name or one value per channel) weights the channels in their subject's mean,
    for example by their precision, ``1 / se ** 2``: a channel estimated from 200 trials then counts
    more than one estimated from 20. The subjects keep equal weight, and the null is unchanged: whole
    subjects are flipped. The weights must not depend on the sign of the effects (a standard error or
    a trial count does not; a weight computed from the effects themselves would). Tested on
    simulations only (docs/analysis/sensitivity.md).

    `nuisance`: covariates, ``(n_channels, k)`` centred so that the statistic
    of each column is zero (:func:`nuisance_design` does it for the default
    statistic). The effect is then regressed on them, and what is flipped is the
    residual, the fitted part added back unflipped (Freedman-Lane): the null
    keeps only the variance the covariates do not explain. The observed value is
    unchanged, as the statistic of the fitted part is zero.

    When the subjects give no more sign patterns than `n_perms`
    (``2 ** n_subjects <= n_perms``), every pattern is enumerated instead of
    drawn: the null has ``2 ** n_subjects`` values and the p-value is exact. It
    then cannot fall below :func:`signflip_floor` of the number of subjects;
    report that floor with the p-value when there are few subjects. (Drawn at
    random, the estimate could land below it by chance.)

    Examples
    --------
    Channels whose effect follows their signal-to-noise, around no mean effect:
    the covariate narrows the null, but cannot make the null effect significant.

    >>> import numpy as np, pandas as pd
    >>> from seegma.stats.group import nuisance_design, signflip_p
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"subject": np.repeat(list("abcdefgh"), 10),
    ...                    "snr": rng.uniform(0, 2, 80)})
    >>> df["effect"] = 2 * (df["snr"] - 1) + rng.normal(0, 0.3, 80)
    >>> Z = nuisance_design(df, "effect ~ 1 + snr")
    >>> _, p, null_cov = signflip_p(df, nuisance=Z, n_perms=500)
    >>> _, _, null_raw = signflip_p(df, n_perms=500)
    >>> bool(p > 0.05), bool(null_cov.std() < null_raw.std())
    (True, True)
    """
    default = statistic is None
    if default:
        w = _weights(df, weights)

        def statistic(d):
            return float(_subject_mean(d["effect"], d[groups].to_numpy(), w).mean())

    rng = np.random.default_rng(seed)
    obs = statistic(df)
    resid, fitted = _freedman_lane(df, nuisance)
    subs = df[groups].unique()
    exact = 2 ** subs.size <= n_perms
    if exact:                       # every sign pattern, the observed one (all +1) included
        patterns = np.array(list(itertools.product([1.0, -1.0], repeat=subs.size)))
    else:
        patterns = rng.choice([-1.0, 1.0], size=(n_perms, subs.size))
    if default:
        # the mean of the subject means is linear in the signs: a subject's mean of
        # resid * sign + fitted is sign * its mean of resid + its mean of fitted, so the whole
        # null is one product (the loop below took a copy of the table and a groupby per pattern)
        import pandas as pd

        index = pd.Index(subs)
        mr = _subject_mean(pd.Series(resid, index=df.index), df[groups].to_numpy(), w).reindex(index)
        mf = _subject_mean(pd.Series(fitted, index=df.index), df[groups].to_numpy(), w).reindex(index)
        null = (patterns @ mr.to_numpy(float) + mf.to_numpy(float).sum()) / subs.size
    else:
        null = np.empty(len(patterns))
        for i, pattern in enumerate(patterns):
            signs = dict(zip(subs, pattern))
            d = df.copy()
            d["effect"] = resid * d[groups].map(signs).to_numpy() + fitted
            null[i] = statistic(d)
    # the observed pattern and its mirror must count however the sums were rounded
    hits = np.sum(np.abs(null) >= abs(obs) - 1e-12 * max(1.0, abs(obs)))
    p = hits / len(null) if exact else (1 + hits) / (n_perms + 1)
    return obs, float(p), null


def group_signflip(df, formula="effect ~ 1", n_perms=5000, seed=0, alpha=0.05,
                   groups="subject", min_channels=5, min_subjects=3, correction="fwe", weights=None,
                   wald=False):
    """Test each region by sign flips of whole subjects, and correct across regions.

    Returns a table with, per ROI: the number of subjects and channels, the mean of the subjects'
    means (``estimate_signflip``, the statistic tested), the sign-flip p of that region alone
    (``p_signflip``, uncorrected), the smallest value it could take (``p_signflip_min``,
    :func:`signflip_floor`), and its two corrections across regions:

    ``p_fdr``
        Benjamini-Hochberg of ``p_signflip`` across the tested regions: the share of false
        discoveries among the regions called significant.
    ``p_fwe``
        the family-wise error across the tested regions (:func:`signflip_fwe`): the chance of
        calling any region significant when none has an effect. It comes from sign flips shared
        by all regions, on the t of each region's subject means (``t_signflip``; with covariates
        in `formula`, the means of what they leave of the effect). Never below ``p_signflip``
        nor ``p_signflip_min``, up to the error of random draws when the patterns are too many
        to enumerate.

    `correction` (``"fwe"``, the default, or ``"fdr"``) chooses which of the two ``significant``
    follows (``p <= alpha``); both columns are always returned. ``"fwe"`` is the default because it
    is the less strict of the two in the usual case, few patients and a few declared regions: with
    six patients and three to five regions, one of them with an effect, it called that region in 25
    to 30 % of simulated data sets against 0 to 4 % for ``"fdr"``, at a family-wise error of 5 %
    or less. It is not the less strict everywhere: with eight patients and an effect in three
    regions of five, ``"fdr"`` called 79 % of those regions and ``"fwe"`` 66 %
    (docs/analysis/corrections.py). Choose before
    looking, and say which in the methods. Regions with fewer than `min_channels` channels or `min_subjects` subjects
    are reported as not tested rather than as an underpowered null: 51 channels from 2 subjects
    give a null of four sign patterns.

    A tested region whose ``p_signflip_min`` exceeds `alpha` cannot come out significant whatever
    its effect; a warning names those regions. Their p_signflip says the test cannot reject at
    that number of subjects, not that there is no effect. ``p_fdr`` multiplies the smallest p by
    the number of regions, so with few subjects it can never reach `alpha` however large the
    effect; ``p_fwe`` keeps each region's own floor whatever the number of regions.

    `weights` names a column of per-channel weights, typically the precision ``1 / se ** 2`` of each
    channel's effect (:func:`signflip_p`): the sign-flip statistics (``estimate_signflip``,
    ``t_signflip``) and all the p-values from flips then use weighted subject means. Tested on
    simulations only.

    Covariates of `formula` (``"effect ~ 1 + snr"``) are centred within each region
    (:func:`nuisance_design`) and enter the sign-flip null (:func:`signflip_p`, `nuisance`): what
    is flipped is what they leave of the effect.

    `wald=True` also fits the mixed model ``effect ~ 1 + covariates + (1 | subject)`` in each region
    (:func:`fit_mixedlm`) and adds its intercept (``estimate``: the region's effect at its average
    covariate; not weighted) and its Wald p (``p_wald``). That p is asymptotic and not to be
    trusted with few subjects, which is why the fit is off by default: it takes most of the time,
    warns of convergence on small tables, and changes no other column.

    Eight patients, three channels each in two regions, an effect of 1.5 in the insula only. With
    eight patients the 256 sign patterns are enumerated, and no p-value goes below 2/256:

    >>> import numpy as np
    >>> from seegma.stats import channel_table, group_signflip
    >>> rng = np.random.default_rng(0)
    >>> subjects = np.repeat([f"s{i}" for i in range(8)], 6)          # 8 patients, 6 channels each
    >>> channels = [f"{s}-ch{k}" for s in subjects[::6] for k in range(6)]
    >>> roi = np.tile(["insula"] * 3 + ["motor"] * 3, 8)
    >>> effect = rng.normal(0.0, 1.0, 48) + np.where(roi == "insula", 1.5, 0.0)
    >>> df = channel_table(effect, subjects, channels, roi=roi, snr=rng.normal(10, 2, 48))
    >>> out = group_signflip(df, n_perms=1000)
    >>> cols = ["roi", "n_subjects", "p_signflip", "p_signflip_min", "p_fdr", "p_fwe", "significant"]
    >>> print(out[cols].round(3).to_string(index=False))            # doctest: +NORMALIZE_WHITESPACE
       roi  n_subjects  p_signflip  p_signflip_min  p_fdr  p_fwe  significant
    insula           8       0.008           0.008  0.016  0.008         True
     motor           8       0.664           0.008  0.664  0.883        False
    """
    import pandas as pd

    from .multitest import fdr_bh

    if correction not in ("fdr", "fwe"):
        raise ValueError(f"correction must be 'fdr' or 'fwe', got {correction!r}")
    if "roi" not in df:
        raise ValueError("table has no 'roi' column")

    rows, parts = [], {}
    for roi, d in df.groupby("roi"):
        row = {"roi": roi, "n_channels": len(d), "n_subjects": d[groups].nunique()}
        if len(d) < min_channels or row["n_subjects"] < max(min_subjects, 2):
            row["tested"] = False
            rows.append(row)
            continue
        row["tested"] = True
        Z = nuisance_design(d, formula, groups, weights=weights)
        names = [f"_cov{k}" for k in range(Z.shape[1])]
        d = d.assign(**dict(zip(names, Z.to_numpy().T)))
        if wald:
            try:
                m = fit_mixedlm(d, formula=" + ".join(["effect ~ 1", *names]), groups=groups)
                row["estimate"] = float(m.params.get("Intercept", np.nan))
                row["p_wald"] = float(m.pvalues.get("Intercept", np.nan))
            except Exception as exc:                      # convergence, singular fit
                row["estimate"] = float(d.groupby(groups)["effect"].mean().mean())
                row["p_wald"] = np.nan
                row["note"] = f"{type(exc).__name__}: {exc}"
        obs, p, _ = signflip_p(d, n_perms=n_perms, seed=seed, groups=groups, nuisance=Z,
                                weights=weights)
        row["estimate_signflip"] = obs
        row["p_signflip"] = p
        resid, fitted = _freedman_lane(d, Z)
        parts[roi] = (d[groups].to_numpy(), resid, fitted, _weights(d, weights))
        rows.append(row)

    out = pd.DataFrame(rows)
    tested = out["tested"].to_numpy(bool)
    q = np.full(len(out), np.nan)
    t = np.full(len(out), np.nan)
    p_fwe = np.full(len(out), np.nan)
    if tested.any():
        _, q[tested] = fdr_bh(out.loc[tested, "p_signflip"].to_numpy(float), alpha=alpha)
        joint = signflip_fwe(parts, n_perms=n_perms, seed=seed)
        for k, roi in enumerate(out["roi"]):
            if roi in joint:
                t[k], p_fwe[k] = joint[roi]
    floor = out["n_subjects"].map(signflip_floor)
    out.insert(out.columns.get_loc("p_signflip") + 1 if "p_signflip" in out else len(out.columns),
               "p_signflip_min", floor)
    out["t_signflip"] = t
    out["p_fdr"] = q
    out["p_fwe"] = p_fwe
    out["significant"] = out["p_" + correction] <= alpha
    blind = out.loc[tested & (out["p_signflip_min"] > alpha).to_numpy(), "roi"].tolist()
    if blind:
        warnings.warn(f"group_signflip: {blind} have too few subjects for p_signflip to reach "
                      f"alpha = {alpha} (see p_signflip_min): a p_signflip above alpha there "
                      f"does not mean no effect", stacklevel=2)
    return out.sort_values("roi").reset_index(drop=True)


def correspondence(df, x, y, covariates=(), n_perms=5000, seed=0,
                   groups="subject", strata=None):
    """Does the channel-wise size of one effect predict another?

    Fits ``y ~ x + covariates`` with a random intercept by subject and gets the
    null by permuting `x` **within subject**, and optionally within a stratum
    (e.g. deciles of responsiveness), which controls the shared topography and
    the shared signal-to-noise rather than only the mean level of them.

    This replaces counting how many channels are significant in both maps.
    Overlap of two thresholded maps is not a test: there is no null attached to
    it, the sparser map caps it, and non-overlap is uninterpretable without a
    per-channel sensitivity statement.

    One caveat to state in any methods section that uses this: `x` is measured
    with error, which attenuates the coefficient toward zero. A significant
    positive result is therefore safe and conservative, while a null is
    ambiguous between no correspondence and a predictor too noisy to detect one.

    Returns ``{"coef", "p_perm", "null", "formula"}``.

    >>> import numpy as np
    >>> from seegma.stats import channel_table, correspondence
    >>> rng = np.random.default_rng(0)
    >>> subjects = np.repeat([f"s{i}" for i in range(8)], 6)
    >>> channels = [f"{s}-ch{k}" for s in subjects[::6] for k in range(6)]
    >>> a = rng.normal(0, 1, 48)                                     # one effect per channel
    >>> b = 0.8 * a + rng.normal(0, 1, 48)                           # another, larger where a is
    >>> df = channel_table(a, subjects, channels, b=b)
    >>> res = correspondence(df, x="effect", y="b", n_perms=500)
    >>> round(res["coef"], 1), res["p_perm"] < 0.01                  # 0.8 planted
    (1.0, True)
    """
    import statsmodels.formula.api as smf

    rhs = " + ".join([x, *covariates]) if covariates else x
    formula = f"{y} ~ {rhs}"

    def coef(d):
        m = smf.mixedlm(formula, data=d, groups=d[groups]).fit(method=FIT_METHODS, maxiter=5000)
        return float(m.params[x])

    obs = coef(df)
    rng = np.random.default_rng(seed)
    by = [groups] + ([strata] if strata else [])
    null = np.empty(n_perms)
    for i in range(n_perms):
        d = df.copy()
        d[x] = d.groupby(by)[x].transform(lambda s: rng.permutation(s.to_numpy()))
        null[i] = coef(d)
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perms + 1)
    return {"coef": obs, "p_perm": float(p), "null": null, "formula": formula}


def group_signflip_time(timecourses, n_perms=5000, seed=0, alpha=0.05, **kwargs):
    """The group sign-flip test over time: one time course per patient, corrected over time.

    :func:`seegma.stats.group_signflip` tests one number per channel, in a window chosen in
    advance. This is the same test when the timing is the question: `timecourses`
    ``(n_patients, n_times)`` holds, for each patient, the effect over time in one region (the
    mean of that patient's channels there), whole patients are flipped in sign, and the clusters
    over time are compared with the largest of each sign pattern. It is
    :func:`permutation_cluster_1samp` with the patients as observations and one channel;
    `kwargs` (``t_crit``, ``tfce``, ``sigma``) go to it.

    Returns a dict without a channel axis: ``p_fwe`` (the smallest p of the time course, corrected
    over time), ``significant`` (``p_fwe <= alpha``), ``p_signflip_min`` (the floor of the test,
    :func:`seegma.stats.signflip_floor`), ``p_fwe_map``, ``tmap`` and ``score_map`` (n_times),
    ``observed`` and ``null``. The points of ``p_fwe_map`` at or below `alpha` are a period of
    effect with approximate edges, not an onset. Across several regions, correct ``p_fwe`` with
    :func:`seegma.stats.fdr_bh`.

    >>> import numpy as np
    >>> from seegma.stats import group_signflip_time
    >>> six = np.random.default_rng(1).normal(0.0, 0.3, size=(6, 40))     # six patients, one region
    >>> six[:, 10:25] += 1.0
    >>> res = group_signflip_time(six)
    >>> res["p_fwe"], res["p_signflip_min"], res["p_fwe_map"].shape     # 64 patterns: the floor
    (0.03125, 0.03125, (40,))
    >>> bool((res["p_fwe_map"][10:25] <= 0.05).all())
    True
    """
    from .cluster import permutation_cluster_1samp

    x = np.asarray(timecourses, float)
    if x.ndim != 2:
        raise ValueError(f"expected one time course per patient, (n_patients, n_times); got "
                         f"{x.shape}")
    res = permutation_cluster_1samp(x[:, None, :], None, n_perms=n_perms, seed=seed, alpha=alpha,
                                    **kwargs)
    return {"p_fwe": float(res["p_fwe"][0]), "significant": bool(res["significant"][0]),
            "p_signflip_min": signflip_floor(x.shape[0]), "p_fwe_map": res["p_fwe_map"][0],
            "tmap": res["tmap"][0], "score_map": res["score_map"][0],
            "observed": float(res["observed"][0]), "null": res["null"][:, 0]}
