"""
Cluster-based permutation tests over channels x time, with TFCE.

Wraps MNE's cluster machinery so that clusters form over the (channel, time)
graph rather than over time within each channel separately. Adjacent contacts on
a shaft then pool their evidence exactly as adjacent timepoints already do; see
:mod:`seegma.stats.adjacency` for how neighbours are defined.

Two corrections come out of one permutation run, because each permutation is
reduced to *the largest cluster mass touching each channel*:

``p_fwe``
    against the montage-wide maximum of that vector: the family-wise error over
    channels and time together, the strict correction. One value per channel, each
    already corrected for every channel and time point tested.

``p_fwe_time``
    against that channel's own column: corrected for time within the channel
    (family-wise over time), uncorrected across channels. With a channel adjacency
    the mass touching a channel includes its neighbours' clusters, so a channel next
    to an effect passes it far more often than `alpha`: use it descriptively. For a
    claim about each channel, run the test again with ``ch_adjacency=None``
    (``channel_adjacency(names, mode="none")``), whose ``p_fwe_time`` is then one
    p-value per channel to feed to :func:`seegma.stats.fdr_bh` across channels.

The names say what is controlled: ``fwe`` is the family-wise error rate, and ``_time`` narrows
the family to the time points of one channel. A bare ``p`` anywhere in seegma is uncorrected.

Both also come per point, ``p_fwe_map`` and ``p_fwe_time_map`` (n_channels, n_times), to say
*where and when* an effect is: each point's own score (``score_map``) against the same nulls. The
p of a channel is the smallest of its points. What a point's p means depends on the score. With
TFCE every point has its own score and its own p: the points at or below `alpha` are where the
effect is detected, corrected over channels and time. The score of a point borrows from its
neighbours (that is what makes TFCE sensitive), so the edges of that span are approximate: a
point just outside a strong effect is helped by it, and a weak start is missed. With a fixed
threshold the score of a point is the mass of its cluster: every point of a cluster carries the
cluster's p, which says the cluster as a whole is larger than chance gives, not that the effect
is present at each of its points. In both cases the span is where the effect is detected, to be
reported as a period: its first and last points are not a tested onset and offset.

:func:`permutation_cluster_1samp` flips signs, the null of a one-sample contrast (post against
baseline, or per-channel effects at the group stage). Flipping a trial's sign is no null for a
difference between trials (hits against misses) or a regressor: :func:`permutation_cluster_glm`
permutes the column of interest instead, within strata when it is correlated with a covariate.

TFCE is available as an alternative to a fixed cluster-forming threshold and is
usually the better default when effect extent is unknown: there is no threshold
to choose, every point carries an enhanced score, and broad-but-weak effects are
not discarded for failing to cross a line.

Provenance: ``pink_absence/analysis/ieeg/spatiotemporal_cluster.py``, itself
following ``perithr_hug_sleep/analysis_final/06b_detect_responses.py``.
"""

from __future__ import annotations

import numpy as np

#: Sensible TFCE defaults: extent 0.5, height 2 is MNE's usual starting point.
TFCE_DEFAULT = dict(start=0.0, step=0.2, e=0.5, h=2.0)


def combined_graph(ch_adjacency, n_times, n_channels):
    """The (time x channel) lattice MNE clusters over.

    MNE ravels the statistic as ``(n_times, n_channels)``, i.e. index
    ``t * n_ch + c``. When `ch_adjacency` is ``None`` the channels are left
    unlinked, which makes the clusters exactly the runs of the time-only test.

    The graph is coerced to ``coo_matrix`` before it reaches MNE. SciPy's newer
    sparse *array* types (``coo_array``, what :mod:`seegma.stats.adjacency`
    builds) are rejected by ``combine_adjacency`` before MNE 1.8 with a
    ``TypeError``; ``coo_matrix`` is accepted by every version in use.
    """
    from mne.stats import combine_adjacency
    from scipy import sparse

    if ch_adjacency is None:
        ch_adjacency = sparse.coo_matrix((n_channels, n_channels), dtype=bool)
    else:
        ch_adjacency = sparse.coo_matrix(ch_adjacency)
    return combine_adjacency(n_times, ch_adjacency)


def cluster_point_scores(tmap, graph, t_crit=None, tfce=None):
    """The score each point of a map is judged on, ``(n_channels, n_times)`` like `tmap`.

    With `tfce` (a dict of TFCE parameters), the absolute TFCE score of the point. With `t_crit`
    (a fixed cluster-forming threshold), the absolute mass of the cluster the point belongs to,
    zero outside any cluster. Pass one of the two, not both.

    >>> import numpy as np
    >>> from seegma.stats.cluster import cluster_point_scores, combined_graph
    >>> tmap = np.array([[0.0, 3.0, 4.0, 0.0, -2.5, 0.0]])            # one channel, two clusters
    >>> cluster_point_scores(tmap, combined_graph(None, 6, 1), t_crit=2.0).tolist()
    [[0.0, 7.0, 7.0, 0.0, 2.5, 0.0]]
    """
    from mne.stats.cluster_level import _find_clusters

    if (t_crit is None) == (tfce is None):
        raise ValueError("pass exactly one of t_crit, tfce")
    tmap = np.asarray(tmap, float)
    n_ch, n_t = tmap.shape
    x = tmap.T.ravel()                                    # time-major

    if tfce is not None:
        _, scores = _find_clusters(x, threshold=tfce, tail=0, adjacency=graph)
        return np.abs(np.asarray(scores).reshape(n_t, n_ch)).T

    clusters, sums = _find_clusters(x, threshold=t_crit, tail=0, adjacency=graph)
    out = np.zeros(x.size)
    for cl, s in zip(clusters, sums):
        out[cl] = abs(float(s))
    return out.reshape(n_t, n_ch).T


def cluster_channel_max(tmap, graph, t_crit=None, tfce=None):
    """Largest |cluster mass| touching each channel.

    `tmap` is ``(n_channels, n_times)``; the return is ``(n_channels,)``, zero
    where a channel is in no cluster: the largest of the channel's scores
    (:func:`cluster_point_scores`). Reducing each permutation to this vector
    is what lets one run serve both corrections without storing every
    permutation's cluster masks.

    Pass either `t_crit` (fixed cluster-forming threshold) or `tfce` (a dict of
    TFCE parameters), not both.
    """
    return cluster_point_scores(tmap, graph, t_crit=t_crit, tfce=tfce).max(axis=1)


def _corrected_p(score_map, null, exact=False):
    """The p-values of a map of scores ``(n_channels, n_times)`` against the null of the channel
    maxima ``(n_perms, n_channels)``: per point, against the largest maximum of each permutation
    (``p_fwe_map``) and against the maximum of its own channel (``p_fwe_time_map``), and per
    channel the smallest of its points (``p_fwe``, ``p_fwe_time``: those of its largest score).
    `exact`: the null holds every permutation, the observed one included, and the p is the share
    of them; otherwise the observed one is counted in addition."""
    n = len(null)

    def reached(sorted_null, scores):                     # how many null values >= each score
        return n - np.searchsorted(sorted_null, scores, side="left")

    hits_fwe = reached(np.sort(null.max(axis=1)), score_map)
    hits_time = np.stack([reached(np.sort(null[:, c]), score_map[c])
                          for c in range(score_map.shape[0])])
    if exact:
        p_map, p_time_map = hits_fwe / n, hits_time / n
    else:
        p_map, p_time_map = (1 + hits_fwe) / (n + 1), (1 + hits_time) / (n + 1)
    return {"p_fwe": p_map.min(axis=1), "p_fwe_time": p_time_map.min(axis=1),
            "p_fwe_map": p_map, "p_fwe_time_map": p_time_map}


def _flat_points(x):
    """``(n_ch, n_times)``: the points where ``(n_obs, n_ch, n_times)`` `x` does not vary across
    observations. Rounding leaves a constant a variance of ~1e-32 rather than 0, which would give a
    t of ~1e16 (and a TFCE that tries to step up to it), so a spread below 1e-10 of the values'
    own size counts as none."""
    return x.std(axis=0) <= 1e-10 * np.abs(x).max(axis=0)


def _channels_of(points):
    """The channel indices of a ``(n_ch, n_times)`` mask, for a message."""
    return np.flatnonzero(points.any(axis=1)).tolist()


def _tstat(x, sigma=0.0):
    """One-sample t across the first axis, for ``(n_obs, n_ch, n_times)``.

    `sigma` > 0 adds ``sigma`` times the largest variance of the map to every variance (MNE's
    "hat" regularisation), so that a point whose variance is tiny by chance cannot give a huge t.
    A point that does not vary at all (:func:`_flat_points`) has no variance, and without `sigma`
    a t of NaN.
    """
    n = x.shape[0]
    var = np.where(_flat_points(x), 0.0, x.var(axis=0, ddof=1))
    if sigma:
        var = var + sigma * var.max()
    sd = np.sqrt(var)
    return x.mean(axis=0) / np.where(sd == 0, np.nan, sd / np.sqrt(n))


def permutation_cluster_1samp(data, ch_adjacency=None, n_perms=1000,
                              t_crit=None, tfce=None, seed=0, alpha=0.05, sigma=0.0, n_jobs=1):
    """Sign-flip cluster permutation test over channels x time.

    Parameters
    ----------
    data : ``(n_observations, n_channels, n_times)``. Observations are whatever
        the null flips the sign of: trials for a within-channel contrast, or
        per-channel effect estimates for a group stage.
    ch_adjacency : sparse graph from :mod:`seegma.stats.adjacency`, or None.
    t_crit : fixed cluster-forming threshold, or ``"auto"`` (the two-sided
        t of `alpha`). Give it or `tfce`, not both: both raise a ValueError.
    tfce : dict of TFCE parameters, e.g. :data:`TFCE_DEFAULT`. When neither is
        given, TFCE is used.
    alpha : only used to derive a default `t_crit` if you pass ``t_crit="auto"``.
    sigma : variance regularisation of the t ("hat", as MNE's ``sigma``): every point's variance
        is increased by `sigma` times the largest of the map, in the data and in every permutation
        alike, so the test stays exact. With few observations (patients at the group stage) a point
        whose variance is small by chance otherwise gets a large t and can seed a spurious cluster
        or dilute a real one. 0 (default) is the plain t. MNE suggests 1e-3, which changed nothing
        in a simulation of six patients; 0.01 to 0.1 raised the power from 0.07 to 0.28 and 0.49 there, at an
        unchanged error rate. Choose it before looking at the result. Tested on simulations only
        (docs/analysis/sensitivity.md).

        A point that does not vary across observations has no t: all zeros, it is NaN in ``tmap``
        and scores 0; the same non-zero value in every observation (a flat or clipped contact) has
        an infinite t, and raises a ValueError naming its channels unless `sigma` > 0.

    n_perms : random sign flips. When ``2 ** n_observations <= n_perms`` (up to nine patients with
        the default), every sign pattern is enumerated instead, the observed one included, and the
        p-values are exact: never below ``2 / 2 ** n_observations`` for a two-sided effect
        (:func:`signflip_floor`), as in :func:`seegma.stats.group_signflip`. Drawn at random, the
        estimate could fall slightly below that floor.
    n_jobs : permutations computed in parallel (joblib); 1 (default) stays in this process. The
        draws are made first, in one process and in the same order, so the result does not depend
        on it. Give the number of cores you decided to use, not -1, on a shared server
        (docs/server.md).

    Returns
    -------
    dict with ``tmap`` (n_channels, n_times), ``observed`` (n_channels),
    ``null`` (n_perms, or 2 ** n_observations when enumerated, x n_channels), ``p_fwe`` and
    ``p_fwe_time`` (both n_channels), and ``significant`` at `alpha` under ``p_fwe``; and per
    point (n_channels, n_times) ``score_map`` (:func:`cluster_point_scores`; ``observed`` is its
    largest value in each channel), ``p_fwe_map`` and ``p_fwe_time_map``.

    >>> import numpy as np
    >>> from seegma.stats import permutation_cluster_1samp
    >>> six = np.random.default_rng(1).normal(1.0, 0.3, size=(6, 1, 40))   # six patients, one ROI
    >>> r = permutation_cluster_1samp(six, None, n_perms=1000)
    >>> len(r["null"]), float(r["p_fwe"][0])                                # 64 patterns, the floor 2/64
    (64, 0.03125)

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.stats import channel_adjacency, permutation_cluster_1samp
    >>> rng = np.random.default_rng(0)
    >>> names = [f"A{i}-A{i+1}" for i in range(1, 6)]
    >>> data = rng.normal(size=(20, 5, 30))          # subjects x channels x time
    >>> data[:, 1:3, 10:20] += 2.0                   # a response on two neighbours
    >>> adj = channel_adjacency(names, mode="shaft")
    >>> res = permutation_cluster_1samp(data, adj, n_perms=200, seed=0)
    >>> sorted(res)                                  # doctest: +NORMALIZE_WHITESPACE
    ['null', 'observed', 'p_fwe', 'p_fwe_map', 'p_fwe_time', 'p_fwe_time_map', 'score_map',
     'significant', 'tmap']
    >>> res["significant"][1:3].all()
    np.True_

    Note that ``p_fwe`` is one value *per channel*, not a single number for
    the map: it is that channel's p against the max-statistic null, so it is
    already family-wise corrected across channels.

    >>> res["p_fwe"].shape
    (5,)
    >>> bool(res["p_fwe"][1] < 0.05), bool(res["p_fwe"][0] > 0.05)
    (True, True)

    One run yields the family-wise correction over channels and time (``p_fwe``)
    and ``p_fwe_time``. With an adjacency, ``p_fwe_time`` borrows from the
    neighbours' clusters: a claim about each channel takes a second run without
    adjacency (``ch_adjacency=None``).

    *When* the response is detected: the points of ``p_fwe_map`` at or below `alpha`. With TFCE
    (the default) each point has its own score and p, corrected over channels and time; here most
    of the planted window and no other channel. With `t_crit` every point of a cluster carries the
    p of the cluster. Either way it is a period with approximate edges, not an onset and an offset
    (see the top of this module).

    >>> when = res["p_fwe_map"] <= 0.05
    >>> bool(when[1:3, 10:20].mean() > 0.8), bool(when[[0, 3, 4]].any())
    (True, False)
    >>> bool((res["p_fwe_map"].min(axis=1) == res["p_fwe"]).all())
    True
    """
    x = np.asarray(data, float)
    if x.ndim != 3:
        raise ValueError(f"expected (n_obs, n_channels, n_times), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("data contains non-finite values")

    if t_crit == "auto":
        from scipy import stats as sst
        t_crit = float(sst.t.ppf(1 - alpha / 2, x.shape[0] - 1))
    if t_crit is None and tfce is None:
        tfce = dict(TFCE_DEFAULT)

    n_obs, n_ch, n_t = x.shape
    flat = _flat_points(x)
    if not sigma and (flat & (x.mean(axis=0) != 0)).any():
        raise ValueError(
            f"channel(s) {_channels_of(flat & (x.mean(axis=0) != 0))} hold the same non-zero value in "
            f"every observation at some time points: their t is infinite. Leave them out (a flat or "
            f"clipped contact), or regularise the variance with sigma > 0")
    graph = combined_graph(ch_adjacency, n_t, n_ch)
    tmap = _tstat(x, sigma)
    # a point that does not vary (all zeros) has t NaN in tmap and scores as 0, here and in every
    # permutation alike
    score_map = cluster_point_scores(np.nan_to_num(tmap), graph, t_crit=t_crit, tfce=tfce)

    exact = 2 ** n_obs <= n_perms
    if exact:                       # every sign pattern, the observed one (all +1) included
        import itertools
        flips = np.array(list(itertools.product([1.0, -1.0], repeat=n_obs)))
    else:
        flips = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perms, n_obs))
    from joblib import Parallel, delayed

    def one(flip):
        return cluster_channel_max(np.nan_to_num(_tstat(x * flip[:, None, None], sigma)), graph,
                                   t_crit=t_crit, tfce=tfce)

    null = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(flip) for flip in flips))

    p = _corrected_p(score_map, null, exact)
    return {"tmap": tmap, "observed": score_map.max(axis=1), "null": null, **p,
            "score_map": score_map, "significant": p["p_fwe"] <= alpha}


def _tcol(X, Yf, col, Bf=None, sigma=0.0, flat=None):
    """OLS t of column `col` of X for every column of Yf ``(n_obs, n_points)``, with the
    per-point covariates `Bf` and the variance regularisation `sigma` of :func:`ols_points`.
    `flat` (``(n_points,)``): the columns of Yf that do not vary, where no regressor has an effect:
    their t is 0, not the ratio of two rounding errors."""
    from .ols import ols_points

    beta, se, _ = ols_points(X, Yf, Bf, sigma=sigma)
    t = beta[col] / np.where(se[col] == 0, np.nan, se[col])
    if flat is not None:
        t[flat] = 0.0
    return t


def permutation_cluster_glm(X, Y, col, ch_adjacency=None, n_perms=1000, t_crit=None,
                            tfce=None, seed=0, alpha=0.05, names=None, strata=None,
                            covariate=None, sigma=0.0, n_jobs=1):
    """Cluster permutation test of one regressor of a linear model, over channels x time.

    The statistic is the OLS t of column `col` of the design `X` (the other columns are
    covariates), clustered over the (channel, time) graph as :func:`permutation_cluster_1samp`
    does; the null permutes the rows of that column, leaving the data and the covariates in place.
    This is the null of a two-group contrast (`col` coding hits against misses) or of a
    regressor, for which a sign flip is not one.

    `strata` (one label per row) restricts the permutation to rows sharing a label. Use it when the
    regressor is correlated with a covariate (detection with stimulus intensity): an unrestricted
    shuffle breaks that correlation, so the permuted designs are less collinear than the observed
    one, the null is too narrow for the observed t and the test is conservative. Permuting within
    levels (or bins) of the covariate keeps the correlation in every permuted design. Rows that
    must stay together for another reason (trials of one session) can be given one stratum per
    session x covariate level.

    Parameters
    ----------
    X : ``(n_obs, n_predictors)`` design, e.g. from :func:`seegma.stats.design_matrix`.
    Y : ``(n_obs, n_channels, n_times)``.
    col : the column tested, by index or, with `names`, by name.
    t_crit, tfce, ch_adjacency, alpha : as in :func:`permutation_cluster_1samp`; ``t_crit="auto"``
        is the two-sided t of `alpha` at the residual degrees of freedom.
    covariate : ``(n_obs, n_channels)`` or ``(n_obs, n_channels, n_times)``, a covariate that differs
        between channels, typically each trial's baseline level with epochs of ``mode="log"``
        (:func:`seegma.preprocess.baseline_level_from_db`). It stays with its row in every permutation.
        A list or tuple of such arrays gives several covariates of the channels, as in
        :func:`seegma.stats.ols_tvals`.
    sigma : variance regularisation of the t, as in :func:`permutation_cluster_1samp`.
    n_jobs : permutations computed in parallel (joblib); 1 (default) stays in this process. The
        draws are made first, in one process and in the same order, so the result does not depend
        on it. Give the number of cores you decided to use, not -1, on a shared server
        (docs/server.md).

    Notes
    -----
    A point of `Y` that does not vary across observations (a flat contact) cannot depend on any
    regressor: its t is 0, in the data and in every permutation, with a warning naming its channels.

    Returns
    -------
    The dict of :func:`permutation_cluster_1samp`: ``tmap``, ``observed``, ``null``,
    ``p_fwe``, ``p_fwe_time``, ``significant``, and per point ``score_map``, ``p_fwe_map`` and
    ``p_fwe_time_map``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from seegma.stats import channel_adjacency, design_matrix, permutation_cluster_glm
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"hit": rng.integers(0, 2, 120), "intensity": rng.normal(size=120)})
    >>> Y = rng.normal(size=(120, 5, 30))
    >>> Y[:, 2:4, 10:20] += 1.0 * df["hit"].to_numpy()[:, None, None]   # hits respond more
    >>> X, names = design_matrix("hit + intensity", df)
    >>> adj = channel_adjacency([f"A{i}-A{i+1}" for i in range(1, 6)], mode="shaft")
    >>> res = permutation_cluster_glm(X, Y, "hit", adj, n_perms=200, names=names)
    >>> bool(res["significant"][2:4].all()), bool(res["significant"][[0, 4]].any())
    (True, False)
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if Y.ndim != 3:
        raise ValueError(f"expected (n_obs, n_channels, n_times), got {Y.shape}")
    n_obs, n_ch, n_t = Y.shape
    if X.ndim != 2 or X.shape[0] != n_obs:
        raise ValueError(f"X has shape {X.shape}, Y has {n_obs} rows")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("X or Y contains non-finite values")
    Bf = None
    if covariate is not None:
        from .ols import _stack_covariates
        Bf = _stack_covariates(covariate, Y)
    if isinstance(col, str):
        if names is None or col not in list(names):
            raise ValueError(f"column {col!r} not among names {names}")
        col = list(names).index(col)
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        raise ValueError(f"design matrix is rank deficient ({rank} < {X.shape[1]})")
    if np.ptp(X[:, col]) == 0:
        raise ValueError("the column tested is constant")

    if strata is None:
        blocks = [np.arange(n_obs)]
    else:
        strata = np.asarray(strata)
        if strata.shape != (n_obs,):
            raise ValueError(f"strata must give one label per row ({n_obs}), got {strata.shape}")
        blocks = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        if not any(np.ptp(X[b, col]) > 0 for b in blocks if b.size > 1):
            raise ValueError("no stratum holds two different values of the column tested: "
                             "the permutation would leave it unchanged")

    if t_crit == "auto":
        from scipy import stats as sst
        t_crit = float(sst.t.ppf(1 - alpha / 2, n_obs - X.shape[1] - (0 if Bf is None else len(Bf))))
    if t_crit is None and tfce is None:
        tfce = dict(TFCE_DEFAULT)

    flat = _flat_points(Y)
    if flat.any():
        import warnings
        warnings.warn(f"channel(s) {_channels_of(flat)} do not vary across observations at some time "
                      f"points: no regressor can have an effect there, their t is 0", stacklevel=2)
    graph = combined_graph(ch_adjacency, n_t, n_ch)
    Yf = Y.reshape(n_obs, -1)
    flat = flat.ravel()
    tmap = _tcol(X, Yf, col, Bf, sigma, flat).reshape(n_ch, n_t)
    score_map = cluster_point_scores(np.nan_to_num(tmap), graph, t_crit=t_crit, tfce=tfce)

    rng = np.random.default_rng(seed)
    order = np.arange(n_obs)
    columns = np.empty((n_perms, n_obs))                  # the permuted column, drawn here, in order
    for i in range(n_perms):
        for b in blocks:
            order[b] = rng.permutation(b)
        columns[i] = X[order, col]

    from joblib import Parallel, delayed

    def one(column):
        Xp = X.copy()
        Xp[:, col] = column
        t = _tcol(Xp, Yf, col, Bf, sigma, flat).reshape(n_ch, n_t)
        return cluster_channel_max(np.nan_to_num(t), graph, t_crit=t_crit, tfce=tfce)

    null = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(column) for column in columns))

    p = _corrected_p(score_map, null)
    return {"tmap": tmap, "observed": score_map.max(axis=1), "null": null, **p,
            "score_map": score_map, "significant": p["p_fwe"] <= alpha}


def responsive_channels(Y, ch_adjacency=None, n_perms=1000, alpha=0.05, select="fdr", seed=0,
                        sigma=0.0, tfce=None, t_crit=None, n_jobs=1):
    """A localiser: the channels that respond on average over all trials, whatever the condition.

    Testing a contrast (hits against misses) on every channel spends the correction on channels
    that do not respond at all. Restricting the test to the channels that respond makes the family
    smaller. It stays valid **only** if the selection cannot know the labels of the contrast. Here
    it uses the data `Y` alone, pooled over all trials: the response of each channel against 0
    (``permutation_cluster_1samp`` over trials), so `Y` must be in a unit where 0 is "no response"
    (``mode="db"``). A test that then permutes the tested regressor and leaves `Y` in place
    (:func:`permutation_cluster_glm`) sees the same selection in every permutation, and its p-values
    are exact on the selected channels.

    Not valid: selecting on the contrast itself, on one condition's trials, on anything computed with
    the labels, or then testing the pooled response that selected the channels (the localiser's own
    question). With conditions of unequal sizes the pooled response leans towards the larger
    condition; the selection is still label-free and the test still exact, but a channel that
    responds to only the smaller condition is less likely to be selected.

    `select`: ``"fdr"`` keeps the channels whose ``p_fwe_time`` survives Benjamini-Hochberg across
    channels, ``"fwe"`` those whose ``p_fwe`` is at most `alpha`. Benjamini-Hochberg needs p-values
    below ``alpha * k / n_channels``, so ``"fdr"`` needs many permutations (a warning says when there
    are too few to select anything); ``"fwe"`` works with a few hundred. Returns ``(mask, result)``,
    `result` being the localiser's cluster test. Tested on simulations only
    (docs/analysis/sensitivity.md): it gains when few channels respond, and costs nothing in
    validity. `n_jobs` is that of :func:`permutation_cluster_1samp`.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.stats import responsive_channels
    >>> rng = np.random.default_rng(0)
    >>> Y = rng.normal(size=(60, 10, 20))
    >>> Y[:, :3, 8:14] += 1.0                         # three channels respond to every trial
    >>> mask, _ = responsive_channels(Y, n_perms=200)
    >>> np.flatnonzero(mask).tolist()
    [0, 1, 2]
    """
    import warnings

    from .multitest import fdr_bh

    if select not in ("fdr", "fwe"):
        raise ValueError(f"select must be 'fdr' or 'fwe', got {select!r}")
    n_ch = np.shape(Y)[1]
    if select == "fdr" and 1.0 / (n_perms + 1) > alpha / n_ch:
        warnings.warn(f"with {n_perms} permutations no p-value goes below {1 / (n_perms + 1):.4f}, "
                      f"and Benjamini-Hochberg over {n_ch} channels needs {alpha / n_ch:.4f} to keep "
                      f"a single channel: use more permutations (at least {int(np.ceil(n_ch / alpha))}) "
                      f"or select='fwe'", stacklevel=2)
    res = permutation_cluster_1samp(Y, ch_adjacency, n_perms=n_perms, seed=seed, alpha=alpha,
                                    sigma=sigma, tfce=tfce, t_crit=t_crit, n_jobs=n_jobs)
    if select == "fwe":
        mask = res["p_fwe"] <= alpha
    else:
        mask, _ = fdr_bh(res["p_fwe_time"], alpha=alpha)
    return np.asarray(mask, bool), res


def permutation_cluster_nulls(observed, null, ch_adjacency=None, n_draws=1000, t_crit=None,
                              tfce=None, seed=0, alpha=0.05, n_jobs=1):
    """Group cluster test from each subject's own permutation null.

    For statistics whose null is not centred on a known value, such as a cross-validated AUC (not
    0.5 with few trials, :func:`seegma.decoding.decode`) or a representational-similarity beta. A
    sign flip around a fixed value is then no null. Instead each subject brings a null of their own,
    obtained by permuting their labels and recomputing the statistic (``time_resolved_auc_null``);
    the group null averages one random draw per subject, many times (the subjects stay
    independent, as they are).

    The group statistic is the mean over subjects, standardised at every point by the mean and
    spread its null must have (the sum of the subjects' null means and variances), then clustered
    over the (channel, time) graph as :func:`permutation_cluster_1samp` does. The p-values are those
    of that function (``p_fwe`` over the whole map, ``p_fwe_time`` over time per channel), from
    `n_draws` random draws, so they cannot fall below ``1 / (n_draws + 1)``.

    Parameters
    ----------
    observed : ``(n_subjects, n_channels, n_times)``, or ``(n_subjects, n_times)`` for a single
        time course (a decoding time course), or ``(n_subjects, n_train, n_test)`` for a
        generalisation matrix with ``ch_adjacency=chain_adjacency(n_train)``.
    null : ``(n_subjects, n_perms) + observed.shape[1:]``: each subject's statistic under permuted
        labels. A hundred permutations or more per subject: their mean and spread standardise the map.
    t_crit, tfce, ch_adjacency, alpha, n_jobs : as in :func:`permutation_cluster_1samp` (TFCE by
        default; `n_jobs` parallelises the draws).

    Returns
    -------
    dict with ``zmap`` (the standardised group statistic, shaped like one subject's), ``observed``,
    ``null`` (n_draws, n_channels), ``p_fwe``, ``p_fwe_time``, ``significant``, and per point
    ``score_map``, ``p_fwe_map`` and ``p_fwe_time_map`` (n_channels, n_times; one channel for a
    single time course).

    Examples
    --------
    Eight subjects whose statistic sits at 0.45 under the null (not 0.5), with a planted rise:

    >>> import numpy as np
    >>> from seegma.stats import permutation_cluster_nulls
    >>> rng = np.random.default_rng(0)
    >>> null = 0.45 + 0.05 * rng.normal(size=(8, 200, 40))
    >>> observed = 0.45 + 0.05 * rng.normal(size=(8, 40))
    >>> observed[:, 15:25] += 0.08
    >>> res = permutation_cluster_nulls(observed, null, n_draws=300)
    >>> res["significant"].tolist()
    [True]
    >>> bool(res["zmap"][0, 20] > 3), bool(res["zmap"][0, 2] < 3)
    (True, True)
    """
    import warnings

    obs = np.asarray(observed, float)
    nul = np.asarray(null, float)
    if obs.ndim == 2:
        obs, nul = obs[:, None, :], nul[:, :, None, :]
    if obs.ndim != 3 or nul.ndim != 4 or nul.shape[0] != obs.shape[0] or nul.shape[2:] != obs.shape[1:]:
        raise ValueError(f"observed {np.shape(observed)} and null {np.shape(null)} do not match: "
                         f"expected (n_subjects, ...) and (n_subjects, n_perms, ...)")
    if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(nul))):
        raise ValueError("observed or null contains non-finite values")
    k, n_perms, n_ch, n_t = nul.shape
    if k < 2:
        raise ValueError("a group test needs at least two subjects")
    if n_perms < 100:
        warnings.warn(f"only {n_perms} permutations per subject: their mean and spread, which "
                      f"standardise the map, are poorly estimated", stacklevel=2)
    if t_crit == "auto":
        raise ValueError("t_crit='auto' is not defined here: give a z threshold (e.g. 1.96)")
    if t_crit is None and tfce is None:
        tfce = dict(TFCE_DEFAULT)

    centre = nul.mean(axis=1).mean(axis=0)
    spread = np.sqrt(nul.var(axis=1, ddof=1).sum(axis=0)) / k

    def z_of(group_mean):
        return np.nan_to_num((group_mean - centre) / np.where(spread == 0, np.nan, spread))

    graph = combined_graph(ch_adjacency, n_t, n_ch)
    zmap = z_of(obs.mean(axis=0))
    score_map = cluster_point_scores(zmap, graph, t_crit=t_crit, tfce=tfce)

    rng = np.random.default_rng(seed)
    who = np.arange(k)
    picks = [rng.integers(0, n_perms, size=k) for _ in range(n_draws)]   # drawn here, in order

    from joblib import Parallel, delayed

    def one(pick):
        return cluster_channel_max(z_of(nul[who, pick].mean(axis=0)), graph,
                                   t_crit=t_crit, tfce=tfce)

    draws = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(pick) for pick in picks))

    p = _corrected_p(score_map, draws)
    return {"zmap": zmap, "observed": score_map.max(axis=1), "null": draws, **p,
            "score_map": score_map, "significant": p["p_fwe"] <= alpha}
