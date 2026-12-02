"""Seed-to-target spectral connectivity, band-averaged, as a tidy table.

Extracted from ``anesth_uab`` (``group_analysis/features.py``), where it
produced the thalamo-cortical coherence of the anaesthesia group pipeline.

The estimators are ``mne_connectivity``'s; what is worth keeping from the source
is the surrounding convention — seed/target pair indexing, one CSD pass for all
bands rather than one per band, and a long-format result that goes straight into
a group model. The original took an ``mne.io.Raw`` and built ``Epochs``; this
takes arrays and cuts fixed-length epochs with numpy.

A connectivity value on its own has no null attached to it, so this module pairs
with :mod:`seegma.connectivity.permutation`, which supplies one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..spectral.psd import SPECTRAL_BANDS

#: Undirected estimators, computed in a single cross-spectral-density pass.
#: Reported as magnitudes, so they are non-negative.
SPECTRAL_METRICS = ("coh", "imcoh", "pli", "wpli", "wpli2_debiased", "dpli")
#: Directed; positive means seed leads target. Signed, and handled by its own call.
DIRECTED_METRICS = ("psi",)

TABLE_COLUMNS = ["metric", "band", "seed", "target", "value"]


def _resolve(picks, ch_names, what):
    """Channel names or integer indices -> integer indices."""
    out = []
    for p in picks:
        if isinstance(p, (int, np.integer)):
            out.append(int(p))
        elif ch_names is None:
            raise ValueError(f"{what} given as names but ch_names was not provided")
        elif p not in ch_names:
            raise ValueError(f"{what} channel {p!r} not in ch_names")
        else:
            out.append(ch_names.index(p))
    return out


def _fixed_length_epochs(data, sfreq, epoch_dur):
    """(n_channels, n_times) -> (n_epochs, n_channels, n_samples), dropping the tail."""
    n_samp = int(round(epoch_dur * sfreq))
    n_epochs = data.shape[-1] // n_samp
    if n_epochs == 0:
        raise ValueError(
            f"segment is shorter than one {epoch_dur}s epoch "
            f"({data.shape[-1]} samples at {sfreq} Hz)")
    trimmed = data[:, :n_epochs * n_samp]
    return trimmed.reshape(data.shape[0], n_epochs, n_samp).transpose(1, 0, 2)


def prepare(data, sfreq, seed, target, metrics, bands, epoch_dur, ch_names):
    """Validate inputs once and return everything the estimator needs.

    Shared by :func:`spectral_connectivity` and the permutation test so that the
    epoching, the pair indexing and the validation cannot drift apart.
    """
    bands = SPECTRAL_BANDS if bands is None else bands
    metrics = list(metrics)
    unknown = set(metrics) - set(SPECTRAL_METRICS) - set(DIRECTED_METRICS)
    if unknown:
        raise ValueError(
            f"unknown metrics: {sorted(unknown)}. "
            f"Available: {sorted(SPECTRAL_METRICS + DIRECTED_METRICS)}")

    data = np.asarray(data, dtype=float)
    if data.ndim == 2:
        epochs = _fixed_length_epochs(data, sfreq, epoch_dur)
    elif data.ndim == 3:
        epochs = data
    else:
        raise ValueError(
            f"data must be (n_channels, n_times) or (n_epochs, n_channels, n_times), "
            f"got shape {data.shape}")
    if epochs.shape[0] < 2:
        raise ValueError(
            f"connectivity needs at least 2 epochs, got {epochs.shape[0]}. "
            "Lengthen the segment or shorten epoch_dur.")

    ch_names = list(ch_names) if ch_names is not None else None
    s_idx = _resolve(seed, ch_names, "seed")
    t_idx = _resolve(target, ch_names, "target")

    overlap = sorted(set(s_idx) & set(t_idx))
    if overlap:
        shown = [ch_names[i] for i in overlap] if ch_names else overlap
        raise ValueError(
            f"channels appear in both seed and target: {shown}. "
            "A channel paired with itself has coherence 1 by construction.")

    nyquist = sfreq / 2
    above = {b: tuple(e) for b, e in bands.items() if e[1] > nyquist}
    if above:
        # as seegma.spectral.welch_psd: mne_connectivity would average what lies below Nyquist and
        # return it under the name of the whole band
        raise ValueError(
            f"bands above the Nyquist frequency ({nyquist:g} Hz at {sfreq:g} Hz): {above}. They would "
            "be silently truncated: pass the bands the recording can hold.")

    label = (lambda i: ch_names[i]) if ch_names is not None else (lambda i: i)
    band_names = list(bands)
    return dict(
        epochs=epochs, metrics=metrics, band_names=band_names,
        indices=(np.repeat(s_idx, len(t_idx)), np.tile(t_idx, len(s_idx))),
        target_rows=np.asarray(t_idx),
        pairs=[(label(s), label(t)) for s in s_idx for t in t_idx],
        fmins=tuple(float(bands[b][0]) for b in band_names),
        fmaxs=tuple(float(bands[b][1]) for b in band_names),
    )


def estimate(epochs, sfreq, ctx):
    """Connectivity for one epoch array. Returns ``{metric: (n_pairs, n_bands)}``.

    ``ctx`` is a :func:`prepare` result. Undirected metrics come back as
    magnitudes; ``psi`` keeps its sign.
    """
    from mne_connectivity import phase_slope_index, spectral_connectivity_epochs

    out = {}
    undirected = [m for m in ctx["metrics"] if m in SPECTRAL_METRICS]
    if undirected:
        con = spectral_connectivity_epochs(
            epochs, method=undirected, indices=ctx["indices"], sfreq=sfreq,
            fmin=ctx["fmins"], fmax=ctx["fmaxs"], faverage=True, verbose=False)
        for name, c in zip(undirected, con if isinstance(con, list) else [con]):
            out[name] = np.abs(np.asarray(c.get_data()))

    if "psi" in ctx["metrics"]:
        psi = phase_slope_index(
            epochs, indices=ctx["indices"], sfreq=sfreq,
            fmin=ctx["fmins"], fmax=ctx["fmaxs"], verbose=False)
        out["psi"] = np.asarray(psi.get_data())
    return out


def to_table(values, ctx):
    """``{metric: (n_pairs, n_bands)}`` -> long DataFrame, in a fixed row order."""
    rows = []
    for metric in ctx["metrics"]:                    # fixed order, not dict order
        block = values[metric]
        for bi, band in enumerate(ctx["band_names"]):
            for (s, t), v in zip(ctx["pairs"], block[:, bi]):
                rows.append(dict(metric=metric, band=band, seed=s, target=t,
                                 value=float(v)))
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def spectral_connectivity(data, sfreq, seed, target, metrics=("coh",), bands=None,
                          epoch_dur=3.0, ch_names=None):
    """Per-pair, per-band connectivity between seed and target channels.

    Parameters
    ----------
    data
        Continuous ``(n_channels, n_times)``, which is cut into ``epoch_dur``
        epochs, or already epoched ``(n_epochs, n_channels, n_times)``.
    sfreq
        Sampling frequency in Hz.
    seed, target
        Channel names (which requires ``ch_names``) or integer indices into
        ``data``. Every seed is paired with every target. The two sets must not
        overlap.
    metrics
        Any of ``coh, imcoh, pli, wpli, wpli2_debiased, dpli`` (undirected,
        reported as magnitudes) and ``psi`` (directed seed->target, positive
        meaning seed leads).
    bands
        ``{name: (low, high)}``. Defaults to
        :data:`seegma.spectral.SPECTRAL_BANDS`, which reach 150 Hz: a band above the Nyquist
        frequency of the recording raises, as in :func:`seegma.spectral.welch_psd`, rather than
        being averaged over what lies below it and returned under its whole name.
    epoch_dur
        Length (s) of the epochs a continuous recording is cut into. An estimate needs about five
        cycles of the lowest frequency in an epoch: the default of 3 s holds only three at 1 Hz, the
        lower edge of the default delta band, and ``mne_connectivity`` warns of it. Take 5 s or
        more for a band starting at 1 Hz, or start the band at ``5 / epoch_dur``.

    Returns
    -------
    DataFrame
        Columns ``metric, band, seed, target, value``; one row per
        (metric, band, pair).

    Notes
    -----
    All bands are averaged inside a single cross-spectral-density pass rather
    than one call per band, which is where the time goes on a long recording.

    The value alone says nothing about whether the coupling exceeds chance;
    :func:`seegma.connectivity.connectivity_permutation` attaches a null.

    Which metric to choose is a real decision, not a default. ``coh`` responds
    to zero-lag coupling, which volume conduction and a shared reference also
    produce; ``imcoh``, ``pli`` and ``wpli`` discard the zero-lag component and
    so are the conservative choices when a common reference is plausible. On
    bipolar sEEG the concern is smaller than on scalp EEG but does not vanish.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.connectivity import spectral_connectivity
    >>> rng = np.random.default_rng(0)
    >>> sfreq, n = 256.0, 256 * 60
    >>> drive = np.sin(2 * np.pi * 10 * np.arange(n) / sfreq)
    >>> data = np.vstack([drive + rng.normal(size=n),
    ...                   drive + rng.normal(size=n),
    ...                   rng.normal(size=n)])
    >>> df = spectral_connectivity(data, sfreq, seed=[0], target=[1, 2],
    ...                            bands={"alpha": (8.0, 13.0)})
    >>> bool(df.value[0] > df.value[1])       # coupled pair scores higher
    True
    """
    ctx = prepare(data, sfreq, seed, target, metrics, bands, epoch_dur, ch_names)
    return to_table(estimate(ctx["epochs"], sfreq, ctx), ctx)
