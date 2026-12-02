"""A null for connectivity, by misaligning target epochs against seed epochs.

A coherence of 0.4 is not a finding. Two independent signals produce a
positive coherence whose size depends on how many epochs went into the
estimate, so the number has to be read against a null built from the same
amount of data. That is what this module supplies.

The surrogate permutes the epoch order of the *target* channels while leaving
the seed channels in place. Each channel keeps its own spectrum and its own
autocorrelation exactly; all that is destroyed is the epoch-by-epoch alignment
between seed and target, which is the thing every one of these estimators
measures. Target channels are permuted together, so target-to-target structure
survives and only the seed-target relationship is broken.

What this null does and does not ask
------------------------------------
It asks whether the coupling is *specific to the pairing of epochs*, not
whether the two channels share power in the band. The distinction decides how
the p-value reads, and it cuts both ways.

A component that is perfectly stationary — a shared 50 Hz line artifact, a
pure tone, anything whose phase difference is the same in every epoch —
survives the shuffle untouched, because reordering epochs does not change a
constant. Its surrogate coherence is as high as its observed coherence, so it
comes back non-significant. For a line artifact leaking into two contacts that
is the answer you want: it is a shared reference, not connectivity. For a
genuinely stationary oscillator it is a false negative, and no surrogate that
preserves each channel's spectrum can do better, because the coupling *is* in
the spectrum.

Neural coupling in practice is transient and its phase wanders, so the
alignment between a seed epoch and its own target epoch carries information
that a shuffled pairing does not. That is the regime this test has power in.

If you need to detect stationary coupling, this is the wrong null, and the
honest move is a design contrast — the same pair across two conditions or
states — rather than a surrogate.
"""
from __future__ import annotations

import numpy as np

from .spectral import estimate, prepare, to_table


def connectivity_permutation(data, sfreq, seed, target, metrics=("coh",), bands=None,
                             n_perms=200, epoch_dur=3.0, ch_names=None,
                             random_state=0):
    """Observed connectivity with an epoch-shuffled surrogate null.

    Parameters are those of
    :func:`seegma.connectivity.spectral_connectivity`, plus ``n_perms``
    surrogates and ``random_state``.

    Returns
    -------
    table : DataFrame
        The observed table with ``null_mean``, ``null_sd``, ``z`` and ``p_surrogate``
        added. ``p_surrogate`` is uncorrected.
    null : ndarray, (n_perms, n_rows)
        The surrogate statistics, aligned to ``table``'s row order.

    Notes
    -----
    The test is two-sided on the magnitude. Undirected metrics are already
    magnitudes, so this is the usual one-sided "above chance"; ``psi`` is
    signed, and taking the magnitude asks whether either channel leads the
    other, which is the question that estimator is usually put to.

    ``p_surrogate`` is uncorrected across pairs and bands. For family-wise control across
    the rows of one metric, pass ``null`` to
    :func:`seegma.stats.maxstat_p`; for FDR, pass ``table["p_surrogate"]`` to
    :func:`seegma.stats.fdr_bh`. Correct within one metric, not across
    metrics computed from the same cross-spectrum — those are near-duplicates of
    each other, and correcting across them is neither independent nor
    interpretable.

    ``z`` is a descriptive standardisation against the null, useful for ranking
    pairs. It assumes a roughly Gaussian null, which the p-value does not, so
    where the two disagree the p-value is the one to report.

    Cost is ``n_perms`` full recomputations. The epoching, validation and pair
    indexing happen once, but the cross-spectral density does not, so this is
    minutes rather than seconds on a long recording with many pairs.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.signal import butter, filtfilt
    >>> from seegma.connectivity import connectivity_permutation
    >>> rng = np.random.default_rng(0)
    >>> sfreq, n = 256.0, 256 * 120
    >>> b, a = butter(4, [8 / (sfreq / 2), 13 / (sfreq / 2)], btype="band")
    >>> drive = filtfilt(b, a, rng.normal(size=n))      # phase wanders, as real alpha does
    >>> drive /= drive.std()
    >>> data = np.vstack([drive + rng.normal(size=n),
    ...                   drive + rng.normal(size=n),
    ...                   rng.normal(size=n)])
    >>> table, null = connectivity_permutation(
    ...     data, sfreq, seed=[0], target=[1, 2],
    ...     bands={"alpha": (8.0, 13.0)}, n_perms=50)
    >>> list(table.columns)
    ['metric', 'band', 'seed', 'target', 'value', 'null_mean', 'null_sd', 'z', 'p_surrogate']
    >>> bool(table.p_surrogate[0] < table.p_surrogate[1])          # the coupled pair, against the null
    True
    """
    if n_perms < 1:
        raise ValueError(f"n_perms must be >= 1, got {n_perms}")

    ctx = prepare(data, sfreq, seed, target, metrics, bands, epoch_dur, ch_names)
    epochs, rows = ctx["epochs"], ctx["target_rows"]
    n_epochs = epochs.shape[0]

    table = to_table(estimate(epochs, sfreq, ctx), ctx)

    rng = np.random.default_rng(random_state)
    null = np.empty((n_perms, len(table)))
    shuffled = epochs.copy()
    for k in range(n_perms):
        order = rng.permutation(n_epochs)
        # Reorder target channels' epochs; seed channels stay put.
        shuffled[:, rows, :] = epochs[np.ix_(order, rows)]
        null[k] = to_table(estimate(shuffled, sfreq, ctx), ctx)["value"].to_numpy()

    observed = np.abs(table["value"].to_numpy())
    null_abs = np.abs(null)
    table = table.assign(
        null_mean=null_abs.mean(axis=0),
        null_sd=null_abs.std(axis=0, ddof=1) if n_perms > 1 else np.nan,
        p_surrogate=(1 + (null_abs >= observed[None, :]).sum(axis=0)) / (n_perms + 1),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        table["z"] = (observed - table["null_mean"]) / table["null_sd"]
    return table[["metric", "band", "seed", "target", "value",
                  "null_mean", "null_sd", "z", "p_surrogate"]], null_abs
