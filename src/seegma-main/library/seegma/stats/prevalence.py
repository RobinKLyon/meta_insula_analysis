"""
Prevalence inference: in what share of the population is there an effect?

A group test on the mean (:mod:`seegma.stats.group`), or a t-test of the per-patient accuracies of
a decoder against chance, answers "is the average different from zero?". For a statistic that
cannot fall below its chance level (an accuracy, an AUC, a cluster mass) that null is really "no
patient has any effect", so a significant result shows that the effect exists in somebody, not
that it is typical. The question about individuals is a different one: **in what share of the
population does the effect exist?**

:func:`prevalence_inference` implements the permutation-based prevalence inference of Allefeld,
Görgen and Haynes (2016, NeuroImage 141: 378-392, doi:10.1016/j.neuroimage.2016.07.040). Each patient
brings their statistic and its permutation null from their own data. The second level combines one
permutation per patient, many times, and takes the *smallest* statistic across patients as the test
statistic: it is large only if every patient's statistic is. Under the hypothesis that at most a share
``gamma0`` of the population has the effect, the chance of a minimum that large has a closed form in
the chance under no effect (their Eq. 18-19); inverting it gives the largest ``gamma0`` that can be
rejected, a one-sided confidence bound on the prevalence (Eq. 20). Over several tests (regions,
bands, time points) the maximum of the minimum statistic gives the extended version (Eq. 21-23, 25-27).
"""

from __future__ import annotations

import itertools

import numpy as np


def prevalence_inference(observed, null, gamma0=0.5, alpha=0.05, n_draws=10000, seed=0):
    """Permutation-based prevalence inference across patients (Allefeld et al. 2016).

    Parameters
    ----------
    observed : ``(n_subjects,)`` or ``(n_subjects, n_tests)``. One statistic per patient (and
        test), **larger meaning more evidence of the effect**: an AUC, a cluster mass, an F. For
        a two-sided statistic pass its absolute value. A statistic that takes few distinct values
        (an accuracy on a few trials) ties often, and ties inflate the p-values (they count as
        "at least as large"); prefer a continuous one.
    null : ``(n_subjects, n_perms)`` or ``(n_subjects, n_perms, n_tests)``. The same statistic
        under permuted labels, from each patient's own data, **without** the observed value (it is
        added as the neutral permutation). `n_perms` of 100 or more; the smallest p-value that
        can be reached is ``1 / (n_perms + 1) ** n_subjects`` or ``1 / n_draws``, whichever is
        larger. ``decode(...)["null"]`` or the ``"null"`` of a cluster test (reduced to
        one value per permutation, e.g. its maximum over the channels of a region) are such nulls.
    gamma0 : the prevalence tested against, 0 to 1. ``0`` is the **existence** test (the effect
        is in nobody against in somebody) and ``0.5`` the test that it is present in **more than
        half** of the population, the usual "typical".
    alpha : level of the test and of the confidence bound (``1 - alpha``).
    n_draws : second-level permutations (combinations of one first-level permutation per patient),
        the neutral one included. All of them are enumerated when ``(n_perms + 1) ** n_subjects``
        does not exceed it; otherwise they are drawn at random.

    Returns
    -------
    dict of arrays of length ``n_tests`` (1 for a single test):

    ``min_statistic``
        the smallest statistic over patients.
    ``p_exist``, ``p_exist_fwe``
        p-value of "no patient has the effect" (Eq. 24), and corrected for the ``n_tests`` by the
        maximum over tests (Eq. 26).
    ``p_prev``, ``p_prev_fwe``
        p-value of "at most `gamma0` of the population has the effect" (Eq. 19), and its version
        corrected over the tests (Eq. 21).
    ``prevalence_lower``, ``prevalence_lower_fwe``
        the largest prevalence that can still be rejected at `alpha` (Eq. 20 and 23): with
        confidence ``1 - alpha`` the prevalence is above it. It is not an estimate of the prevalence,
        and it is 0 when even the existence test fails.
    ``significant``
        ``p_prev_fwe <= alpha``.

    and ``prevalence_max``, ``prevalence_max_fwe`` (the largest bounds this many draws could give,
    Eq. 27), ``n_subjects``, ``n_draws``, ``exact``, ``gamma0``, ``alpha``.

    The patients must be a random sample of the population you speak about, and independent. The
    corrected versions test the null that the effect has prevalence at most `gamma0` in a few
    of the tests and none in the others, the situation of an effect confined to a few regions.

    Examples
    --------
    Eight patients, each with an AUC well above their own permutation null:

    >>> import numpy as np
    >>> from seegma.stats import prevalence_inference
    >>> rng = np.random.default_rng(0)
    >>> null = rng.normal(0.5, 0.05, size=(8, 200))
    >>> observed = np.full(8, 0.75)
    >>> res = prevalence_inference(observed, null, gamma0=0.5, n_draws=100000)
    >>> bool(res["p_exist"][0] < 0.001), bool(res["p_prev"][0] < 0.05)
    (True, True)
    >>> bool(0.3 < res["prevalence_lower"][0] <= res["prevalence_max"])
    True
    """
    obs = np.asarray(observed, float)
    nul = np.asarray(null, float)
    if obs.ndim == 1:
        obs, nul = obs[:, None], nul[:, :, None]
    if obs.ndim != 2 or nul.ndim != 3 or nul.shape[0] != obs.shape[0] or nul.shape[2] != obs.shape[1]:
        raise ValueError(f"observed {np.shape(observed)} and null {np.shape(null)} do not match: "
                         f"expected (n_subjects[, n_tests]) and (n_subjects, n_perms[, n_tests])")
    if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(nul))):
        raise ValueError("observed or null contains non-finite values")
    if not (0 <= gamma0 < 1 and 0 < alpha < 1):
        raise ValueError("gamma0 must be in [0, 1) and alpha in (0, 1)")
    k, n_tests = obs.shape
    if k < 2:
        raise ValueError("prevalence needs at least two patients")
    allp = np.concatenate([obs[:, None, :], nul], axis=1)       # permutation 0 is the neutral one
    p1 = allp.shape[1]
    if p1 < 3:
        raise ValueError("need permutations: a null of at least two values per patient")

    rng = np.random.default_rng(seed)
    exact = p1 ** k <= n_draws
    if exact:
        combos = np.array(list(itertools.product(range(p1), repeat=k)))   # row 0: all neutral
    else:
        combos = np.vstack([np.zeros((1, k), int), rng.integers(0, p1, size=(n_draws - 1, k))])
    n_draws = len(combos)

    who = np.arange(k)[None, :]
    chunk = max(1, int(2e7 // (k * n_tests)))
    mins = np.concatenate([allp[who, combos[i:i + chunk]].min(axis=1)
                           for i in range(0, n_draws, chunk)])      # (n_draws, n_tests)
    m_obs = mins[0]
    p_exist = (m_obs[None, :] <= mins).mean(axis=0)                  # Eq. 24
    p_exist_fwe = (m_obs[None, :] <= mins.max(axis=1)[:, None]).mean(axis=0)   # Eq. 25-26

    def prevalence_p(p_n):                                           # Eq. 19
        return ((1.0 - gamma0) * p_n ** (1.0 / k) + gamma0) ** k

    def bound(level, p_n):                                           # Eq. 20, 23, 27
        q = p_n ** (1.0 / k)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (np.asarray(level, float) ** (1.0 / k) - q) / (1.0 - q)
        return np.where((np.asarray(level) > 0) & (q < 1), np.clip(g, 0.0, 1.0), 0.0)

    p_prev = prevalence_p(p_exist)
    p_prev_fwe = p_exist_fwe + (1.0 - p_exist_fwe) * p_prev          # Eq. 21
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha_star = (alpha - p_exist_fwe) / (1.0 - p_exist_fwe)     # Eq. 22
    floor = 1.0 / n_draws
    return {"min_statistic": m_obs,
            "p_exist": p_exist, "p_exist_fwe": p_exist_fwe,
            "p_prev": p_prev, "p_prev_fwe": p_prev_fwe,
            "prevalence_lower": bound(alpha, p_exist),
            "prevalence_lower_fwe": bound(alpha_star, p_exist),
            "significant": p_prev_fwe <= alpha,
            "prevalence_max": float(bound(alpha, floor)),
            "prevalence_max_fwe": float(bound((alpha - floor) / (1.0 - floor), floor)),
            "n_subjects": k, "n_draws": n_draws, "exact": bool(exact),
            "gamma0": gamma0, "alpha": alpha}
