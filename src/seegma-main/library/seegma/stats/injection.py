"""
Signal injection: turning a null into a bound.

A failure to find an effect has no ground truth behind it. Injection supplies
one: add a scaled copy of a known response into the *real* data, re-run the
identical test, and report the smallest amplitude the pipeline recovers at a
given power. That converts "we found nothing" into "anything above X dB would
have been detected", which is the only form in which a null is worth reporting.

**Gain variability.** Planting the same template into every trial is too easy
to detect: a constant added to every trial has no trial-to-trial variance, so a
one-sample statistic grows without bound and the "bound" comes out meaninglessly
small. The injected response should carry the trial-to-trial variability of the
real one. Following ``perithr_hug_sleep/analysis_final/06u_injection_sensitivity.py``:
the template M is the measured mean response; each measured trial's gain is its
projection on M, ``h_i = <x_i, M> / <M, M>`` (:func:`projection_gains`; mean ~1,
wide spread); a planted trial receives ``alpha * h_r * M`` with ``r`` drawn at
random from those gains. ``alpha = 1`` then means "the response, at its own
trial-to-trial variability"; ``alpha = 0.3``, at 30 % of its amplitude.

**Continuous (FIR) models.** An FIR encoding model fitted by least squares is
linear in the data, and its design depends on event timings alone. Adding
``alpha * g_i * M(t - t_i)`` at events ``i`` therefore changes any contrast ``c``
of the fitted kernels by exactly ``alpha * sum_i g_i w_i``, with
``w_i = <u, M placed at t_i>`` and ``u = X (X'X)^-1 c``
(:func:`fir_event_weights`). A power curve then needs no refit at all:
:func:`fir_injection_curve` draws gains, adds the change to each subject's
observed contrast, and re-runs the group test. This holds for OLS only; a ridge
penalty chosen from the data would break it.

Tools here.

:func:`injection_curve` sweeps amplitude and reports detection rate at each
level, then :func:`detection_threshold` interpolates the amplitude at which the
rate crosses (by default) 0.8. Noise comes from the real recording, so the 1/f
structure, the artefacts and the trial counts are whatever they actually are.

:func:`subsample_power` answers a different and frequently confused question:
when contrast A is significant and its restricted companion B is not, is that
because B removed the effect or because B removed the trials? It subsamples A
down to B's trial count, preserving B's condition proportions, and reports how
often A still passes.

Provenance: ``pink_absence/analysis/ieeg/simulate_selection.py`` (the ``plant``
idea) and ``subsample_power.py``.
"""

from __future__ import annotations

import numpy as np


def projection_gains(trials, template):
    """Single-trial gains: each trial's projection on the template, ``<x_i, M> / <M, M>``.

    `trials` has the trial axis first and the template's shape after it, e.g.
    ``(n_trials, n_times)`` with a ``(n_times,)`` template, or
    ``(n_trials, n_channels, n_times)`` with a ``(n_channels, n_times)`` one.
    Reference the trials the way the tested quantity is referenced (same baseline),
    so a gain of 1 adds exactly the template to what the test measures. The mean
    gain over the trials that made the template is 1 by construction when M is
    their mean.
    """
    x = np.asarray(trials, float)
    m = np.asarray(template, float)
    if x.shape[1:] != m.shape:
        raise ValueError(f"trials {x.shape} do not match template {m.shape} after the trial axis")
    denom = float((m * m).sum())
    if denom <= 0:
        raise ValueError("template is zero")
    return (x.reshape(len(x), -1) @ m.ravel()) / denom


def plant(data, template, trials, channels, amplitude, gains=None, rng=None):
    """Add ``amplitude * template`` into selected trials and channels.

    With `gains`, each planted trial receives ``amplitude * g * template`` with ``g``
    drawn at random (with replacement) from `gains` -- see the module docstring for
    why a constant injection is not a fair test. `rng` is a Generator or a seed.

    Parameters
    ----------
    data : ``(n_trials, n_channels, n_times)``, modified on a copy.
    template : ``(n_times,)`` response shape, or ``(n_channels, n_times)`` for a
        channel-specific one. Scale it however you like; `amplitude` multiplies it,
        so if the template peaks at 1 then `amplitude` is the peak in data units.
    trials : boolean mask or index array of the trials to plant into. For a
        detection contrast this is typically the "present"/"hit" trials.
    channels : boolean mask or index array of channels to plant into.
    amplitude : scalar multiplier.

    Returns a new array; `data` is not modified.
    """
    out = np.array(data, float, copy=True)
    tmpl = np.asarray(template, float)
    tr = np.flatnonzero(trials) if np.asarray(trials).dtype == bool else np.asarray(trials)
    ch = np.flatnonzero(channels) if np.asarray(channels).dtype == bool else np.asarray(channels)

    if tmpl.ndim == 1:
        add = tmpl[None, None, :]
    elif tmpl.ndim == 2:
        add = tmpl[None, ch, :]
    else:
        raise ValueError(f"template must be 1-D or 2-D, got {tmpl.shape}")
    if gains is None:
        g = np.full(len(tr), float(amplitude))
    else:
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        g = amplitude * rng.choice(np.asarray(gains, float), size=len(tr), replace=True)
    out[np.ix_(tr, ch)] += g[:, None, None] * add
    return out


def injection_curve(data, template, trials, channels, test, amplitudes,
                    n_reps=50, seed=0, gains=None):
    """Detection rate as a function of injected amplitude.

    `test` is a callable ``(data, rng) -> bool``, applied to the planted data,
    True when the effect is detected. `rng` is the sweep's own
    :class:`numpy.random.Generator`, for a test that is itself stochastic
    (permutation, cross-validation); a deterministic test ignores it. A test that
    returns a p-value must threshold it itself: the result is read as a bool. It
    must be the *identical* test used on the real data, including any channel
    selection and multiple-comparison correction — the point is to characterise
    the pipeline, not an idealised version of it.

    `n_reps` repetitions matter whenever `test` or the planting is stochastic
    (random trial assignment, cross-validation, permutation, or `gains`, which
    are redrawn every repetition). With a fully deterministic test and no gains,
    one repetition suffices.

    Returns a table with, per amplitude, the detection rate and its binomial
    standard error.

    >>> import numpy as np
    >>> from seegma.stats import detection_threshold, injection_curve
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(0, 3.0, (60, 4, 50))                  # trials x channels x times, no effect in it
    >>> template = np.r_[np.zeros(20), np.ones(30)]             # the shape of the response to plant: a step
    >>> def test(planted, rng):                                 # the analysis, as run on the real data
    ...     mean = planted[:30, 0, 20:].mean(axis=1)
    ...     return abs(mean.mean()) / (mean.std(ddof=1) / np.sqrt(30)) > 3.5
    >>> curve = injection_curve(data, template, trials=np.arange(30), channels=[0], test=test,
    ...                         amplitudes=[0.0, 0.05, 0.1, 0.2, 0.4], n_reps=1)
    >>> list(curve.columns)
    ['amplitude', 'n_reps', 'detected', 'rate', 'se']
    >>> curve["rate"].tolist()                                   # per amplitude: was the step found?
    [0.0, 0.0, 0.0, 1.0, 1.0]
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for a in amplitudes:
        hits = 0
        for _ in range(n_reps):
            planted = plant(data, template, trials, channels, a, gains=gains, rng=rng)
            hits += bool(test(planted, rng))
        rate = hits / n_reps
        rows.append({"amplitude": a, "n_reps": n_reps, "detected": hits,
                     "rate": rate,
                     "se": float(np.sqrt(max(rate * (1 - rate), 0) / n_reps))})
    return pd.DataFrame(rows)


def template_weights(u, template, event_samples, lag0=0):
    """``w_i = <u, template placed at event i>`` for a precomputed contrast footprint ``u``.

    ``u = X (X'X)^-1 c`` depends on the design and the contrast only, so a fitting
    program can save it once and the weights for any template follow from it
    (`fir_event_weights` computes it from `X`). Samples outside ``u`` are dropped.
    """
    u = np.asarray(u, float)
    m = np.asarray(template, float)
    n = len(u)
    w = np.empty(len(event_samples))
    for k, e in enumerate(np.asarray(event_samples, int)):
        idx = e - lag0 + np.arange(len(m))
        ok = (idx >= 0) & (idx < n)
        w[k] = float(u[idx[ok]] @ m[ok])
    return w


def fir_event_weights(X, contrast, template, event_samples, lag0=0):
    """Per-event weights ``w_i`` such that planting ``g_i * template`` at the events
    changes ``contrast @ beta`` by ``sum_i g_i w_i``, for ``beta`` the OLS fit on `X`.

    Parameters
    ----------
    X : (n_samples, n_columns) design of the fitted model (all columns, nuisance
        included, exactly as fitted).
    contrast : (n_columns,) weights defining the tested quantity from the betas,
        e.g. +1/n on one family's lags in the window and -1/n on another's.
    template : (n_lags,) the response to plant, sampled at the design's rate.
    event_samples : sample index of each event receiving the template.
    lag0 : index into `template` of lag 0 (the template may start before the event).

    Samples of a placed template that fall outside the design are dropped, as the
    fitted model never saw them.
    """
    X = np.asarray(X, float)
    u = X @ np.linalg.solve(X.T @ X, np.asarray(contrast, float))   # the contrast's footprint in time
    return template_weights(u, template, event_samples, lag0)


def fir_injection_curve(observed, weights, gains, test, amplitudes, n_reps=1000, seed=0,
                        center=False, bootstrap=False):
    """Power of a group test when ``amplitude * g * template`` is added at each subject's events.

    Parameters
    ----------
    observed : (n_subjects,) each subject's measured contrast (the real data).
    weights : list of per-subject arrays from :func:`fir_event_weights` (one weight
        per event receiving the injection). A subject whose effect combines several
        runs or model terms can pass the combined weights: the change is linear.
    gains : a 1-D array shared by every subject, or a list of per-subject arrays,
        of single-trial gains (:func:`projection_gains`); redrawn every repetition.
        ``None`` injects a constant (not recommended; see the module docstring).
    test : callable ``(n_subjects,) -> bool`` -- the paper's own group test.
    amplitudes : the alphas to sweep.
    center : subtract the observed group mean first (each subject keeps its deviation).
    bootstrap : resample subjects with replacement in every repetition.

    **Use ``center=True, bootstrap=True`` for a minimum detectable effect.** At the group
    level the only variability is the fixed real data: with ~20 subjects the drawn gains
    barely vary each subject's injected change, so without resampling the "power" is a step
    function of where the observed mean happens to sit, and injecting on top of it makes the
    bound depend on the direction the null leaned. On pink_absence (2026-09-25) a miss - hit
    null already at +0.042 dB (p = 0.24) became "80 % power at 0.04 dB", the power jumping
    from 0 to 0.98 between 0.02 and 0.04 dB. Centring removes the lean; resampling subjects
    puts sampling variability back. The defaults keep the as-observed reading, which is what
    06u (a test across trials, where the gains do carry the variance) computes.

    Returns a table with the detection rate per amplitude, as :func:`injection_curve`.
    """
    import pandas as pd

    obs = np.asarray(observed, float)
    if center:
        obs = obs - obs.mean()
    if len(weights) != len(obs):
        raise ValueError("one weight array per subject")
    per_sub = isinstance(gains, (list, tuple))
    rng = np.random.default_rng(seed)
    rows = []
    for a in amplitudes:
        hits = 0
        for _ in range(n_reps):
            delta = np.empty(len(obs))
            for s, w in enumerate(weights):
                w = np.asarray(w, float)
                if gains is None:
                    g = np.ones(len(w))
                else:
                    pool = np.asarray(gains[s] if per_sub else gains, float)
                    g = rng.choice(pool, size=len(w), replace=True)
                delta[s] = a * float(g @ w)
            v = obs + delta
            if bootstrap:
                v = v[rng.integers(0, len(v), len(v))]
            hits += bool(test(v))
        rate = hits / n_reps
        rows.append({"amplitude": a, "n_reps": n_reps, "detected": hits, "rate": rate,
                     "se": float(np.sqrt(max(rate * (1 - rate), 0) / n_reps))})
    return pd.DataFrame(rows)


def detection_threshold(curve, power=0.8):
    """Amplitude at which the detection rate first reaches `power`.

    Linear interpolation between the bracketing amplitudes. Returns ``nan`` when
    the curve never reaches `power`, which is itself the answer: the pipeline
    could not have recovered anything in the range tested, and the null is
    uninformative rather than a bound.

    >>> import numpy as np
    >>> from seegma.stats import detection_threshold, injection_curve
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(0, 3.0, (60, 4, 50))                  # trials x channels x times, no effect in it
    >>> template = np.r_[np.zeros(20), np.ones(30)]             # the shape of the response to plant: a step
    >>> def test(planted, rng):                                 # the analysis, as run on the real data
    ...     mean = planted[:30, 0, 20:].mean(axis=1)
    ...     return abs(mean.mean()) / (mean.std(ddof=1) / np.sqrt(30)) > 3.5
    >>> curve = injection_curve(data, template, trials=np.arange(30), channels=[0], test=test,
    ...                         amplitudes=[0.0, 0.05, 0.1, 0.2, 0.4], n_reps=1)
    >>> curve["rate"].tolist()
    [0.0, 0.0, 0.0, 1.0, 1.0]
    >>> round(detection_threshold(curve, power=0.8), 2)             # between the last amplitude missed and the first found
    0.18
    """
    a = np.asarray(curve["amplitude"], float)
    r = np.asarray(curve["rate"], float)
    order = np.argsort(a)
    a, r = a[order], r[order]
    above = np.flatnonzero(r >= power)
    if above.size == 0:
        return float("nan")
    i = above[0]
    if i == 0:
        return float(a[0])
    x0, x1, y0, y1 = a[i - 1], a[i], r[i - 1], r[i]
    return float(x0 if y1 == y0 else x0 + (power - y0) * (x1 - x0) / (y1 - y0))


def subsample_power(labels, test, target_n, n_draws=500, seed=0, strata=None):
    """Is a null a null, or just fewer trials?

    Repeatedly draws `target_n` trials from the full set, preserving the
    proportions in `strata` (or in `labels` when `strata` is None), runs `test`
    on the drawn indices, and reports how often it still passes.

    Parameters
    ----------
    labels : ``(n_trials,)`` condition labels for the full contrast.
    test : callable ``indices -> bool``.
    target_n : the restricted contrast's trial count.
    strata : optional ``(n_trials,)`` labels whose proportions must be preserved
        in each draw; defaults to `labels`.

    Notes
    -----
    Returns a dict with the pass rate and the draws that were used.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.stats import subsample_power
    >>> rng = np.random.default_rng(0)
    >>> labels = np.repeat([0, 1], 100)                         # the full contrast: 100 trials against 100
    >>> x = rng.normal(0, 1.0, 200) + 0.6 * labels              # with an effect of 0.6 SD
    >>> def test(idx):
    ...     a, b = x[idx][labels[idx] == 1], x[idx][labels[idx] == 0]
    ...     return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size) > 2
    >>> bool(test(np.arange(200)))
    True
    >>> out = subsample_power(labels, test, target_n=30, n_draws=200)        # would 30 trials have shown it?
    >>> sorted(out)
    ['n_draws', 'pass_rate', 'strata', 'target_n']
    >>> bool(out['pass_rate'] < 0.7)
    True
    """
    labels = np.asarray(labels)
    strata = labels if strata is None else np.asarray(strata)
    n = labels.size
    if target_n > n:
        raise ValueError(f"target_n={target_n} exceeds {n} available trials")

    rng = np.random.default_rng(seed)
    levels, counts = np.unique(strata, return_counts=True)
    want = np.round(counts / n * target_n).astype(int)
    want[-1] = target_n - want[:-1].sum()
    if (want < 0).any():
        raise ValueError("cannot preserve strata proportions at this target_n")

    passes = 0
    for _ in range(n_draws):
        idx = np.concatenate([
            rng.choice(np.flatnonzero(strata == lv), size=k, replace=False)
            for lv, k in zip(levels, want) if k > 0])
        passes += bool(test(np.sort(idx)))
    return {"target_n": int(target_n), "n_draws": n_draws,
            "pass_rate": passes / n_draws,
            "strata": dict(zip(levels.tolist(), want.tolist()))}
