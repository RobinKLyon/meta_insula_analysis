"""
Plotting helpers for per-channel time courses and group maps.

Deliberately small. The aim is not a plotting library but the two or three
figures that every one of these projects redraws, plus one rule that is easy to
get wrong:

**Plot the same thing you tested.** The commonest figure bug in this family of
analyses is a curve showing a raw split by condition with significance markers
taken from a model that was fit on different trials, or that estimated a
different quantity. In ``y ~ a * m`` the coefficient on ``a`` is the simple
effect at ``m == 0``, not the marginal effect, so a raw two-group average is not
what the p-value refers to. :func:`model_timecourse` plots the model's own
predictions so the two cannot diverge; :func:`condition_timecourse` is for when
the tested statistic really is a raw split.

All functions take an ``ax`` and return it, so they compose.
"""

from __future__ import annotations

import numpy as np


def _sem(x, axis=0):
    from scipy import stats
    return stats.sem(np.asarray(x, float), axis=axis, nan_policy="omit")


def condition_timecourse(times, data, labels, ax=None, colors=None,
                         sig_mask=None, ylabel="HGA (dB)", title=None):
    """Mean +- SEM per condition, with an optional significance bar.

    Parameters
    ----------
    data : ``(n_trials, n_times)`` for one channel.
    labels : ``(n_trials,)`` condition labels.
    sig_mask : ``(n_times,)`` boolean, drawn as a bar along the bottom. It must
        come from a test on *these* trials and *this* contrast.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import condition_timecourse
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.5, 1.0, 151)
    >>> data = rng.normal(0, 1.0, (80, 151))                    # trials x times, one channel
    >>> labels = np.repeat(["miss", "hit"], 40)
    >>> data[labels == "hit", 60:] += 1.0
    >>> ax = condition_timecourse(times, data, labels, sig_mask=times > 0.1)
    >>> len(ax.lines) >= 2                                      # a curve per condition, their SEM shaded, the bar of sig_mask
    True
    >>> plt.close(ax.figure)
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    data, labels = np.asarray(data, float), np.asarray(labels)
    lo = np.inf
    for i, lv in enumerate(np.unique(labels)):
        d = data[labels == lv]
        m, e = np.nanmean(d, axis=0), _sem(d)
        c = None if colors is None else colors[i % len(colors)]
        ax.fill_between(times, m - e, m + e, alpha=0.25, color=c, linewidth=0)
        ax.plot(times, m, label=f"{lv} (n={len(d)})", color=c)
        lo = min(lo, np.nanmin(m - e))

    if sig_mask is not None and np.any(sig_mask):
        ax.plot(np.asarray(times)[np.asarray(sig_mask, bool)],
                np.full(int(np.sum(sig_mask)), lo), ".", color="k", markersize=3)

    ax.axvline(0, color="k", lw=0.8, alpha=0.4)
    ax.axhline(0, color="k", lw=0.8, alpha=0.2)
    ax.set(xlabel="time (s)", ylabel=ylabel, title=title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize="small")
    return ax


def model_timecourse(times, predictions, ax=None, sig_mask=None,
                     ylabel="predicted (dB)", title=None):
    """Plot fitted predictions, one line per condition.

    `predictions` is a mapping ``{label: (mean, sem)}`` or ``{label: mean}``,
    each ``(n_times,)``. Because the curves come from the model, they and the
    significance markers are the same quantity by construction.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import model_timecourse
    >>> times = np.linspace(-0.5, 1.0, 151)
    >>> hit, miss = np.where(times > 0, 1.0, 0.0), np.zeros(151)
    >>> fig, ax = plt.subplots()
    >>> ax = model_timecourse(times, {"hit": (hit, np.full(151, 0.1)), "miss": miss}, ax=ax)    # (mean, sem), or the mean alone
    >>> [line.get_label() for line in ax.lines][:2]
    ['hit', 'miss']
    >>> plt.close(ax.figure)
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    lo = np.inf
    for lv, v in predictions.items():
        m, e = (v if isinstance(v, tuple) else (v, None))
        line, = ax.plot(times, m, label=str(lv))
        if e is not None:
            ax.fill_between(times, m - e, m + e, alpha=0.25,
                            color=line.get_color(), linewidth=0)
            lo = min(lo, np.nanmin(m - e))
        else:
            lo = min(lo, np.nanmin(m))

    if sig_mask is not None and np.any(sig_mask):
        ax.plot(np.asarray(times)[np.asarray(sig_mask, bool)],
                np.full(int(np.sum(sig_mask)), lo), ".", color="k", markersize=3)

    ax.axvline(0, color="k", lw=0.8, alpha=0.4)
    ax.set(xlabel="time (s)", ylabel=ylabel, title=title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize="small")
    return ax


def channel_time_image(times, tmap, ch_names=None, ax=None, sig=None,
                       cmap="RdBu_r", vlim=None, cbar_label="t"):
    """Channels x time image of a statistic, with significant cells outlined.

    The natural companion to :mod:`seegma.stats.cluster`: `sig` is a boolean
    array of the same shape, drawn as a contour so the underlying values stay
    visible rather than being masked away.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import channel_time_image
    >>> rng = np.random.default_rng(0)
    >>> times = np.linspace(-0.5, 1.0, 151)
    >>> tmap = rng.normal(0, 1.0, (6, 151))                     # channels x times
    >>> tmap[2, 70:110] += 5.0
    >>> names = [f"A{k}-A{k + 1}" for k in range(1, 7)]
    >>> ax = channel_time_image(times, tmap, ch_names=names, sig=np.abs(tmap) > 4)
    >>> [tick.get_text() for tick in ax.get_yticklabels()][:2]
    ['A1-A2', 'A2-A3']
    >>> plt.close(ax.figure)
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    tmap = np.asarray(tmap, float)
    v = vlim if vlim is not None else np.nanpercentile(np.abs(tmap), 99)
    im = ax.imshow(tmap, aspect="auto", origin="lower", cmap=cmap,
                   vmin=-v, vmax=v,
                   extent=[times[0], times[-1], -0.5, tmap.shape[0] - 0.5])
    if sig is not None and np.any(sig):
        ax.contour(np.asarray(sig, float), levels=[0.5], colors="k",
                   linewidths=0.8,
                   extent=[times[0], times[-1], -0.5, tmap.shape[0] - 0.5])
    if ch_names is not None and len(ch_names) <= 40:
        ax.set_yticks(range(len(ch_names)), ch_names, fontsize="x-small")
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="time (s)", ylabel="channel")
    plt.colorbar(im, ax=ax, label=cbar_label)
    return ax


def effect_scatter(x, y, subjects=None, ax=None, xlabel="effect A",
                   ylabel="effect B", annotate=None):
    """One point per channel, coloured by subject — the correspondence figure.

    The companion to :func:`seegma.stats.group.correspondence`. Colouring by
    subject is not decoration: it is how you see whether an apparent association
    is carried by every patient or by one, which the pooled coefficient cannot
    tell you.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from seegma.viz import effect_scatter
    >>> rng = np.random.default_rng(0)
    >>> a = rng.normal(0, 1.0, 40)                              # one effect per channel
    >>> b = 0.8 * a + rng.normal(0, 0.5, 40)                    # another
    >>> ax = effect_scatter(a, b, subjects=np.repeat(["s1", "s2", "s3", "s4"], 10), xlabel="detection", ylabel="confidence")
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('detection', 'confidence')
    >>> plt.close(ax.figure)
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    x, y = np.asarray(x, float), np.asarray(y, float)
    if subjects is None:
        ax.scatter(x, y, s=12, alpha=0.6)
    else:
        subjects = np.asarray(subjects)
        for s in np.unique(subjects):
            m = subjects == s
            ax.scatter(x[m], y[m], s=12, alpha=0.7, label=str(s))
        ax.legend(frameon=False, fontsize="x-small", ncol=2)

    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() > 2:
        b = np.polyfit(x[ok], y[ok], 1)
        xs = np.linspace(np.nanmin(x), np.nanmax(x), 50)
        ax.plot(xs, np.polyval(b, xs), "k-", lw=1)
    if annotate:
        ax.set_title(annotate, fontsize="small")
    ax.axhline(0, color="k", lw=0.6, alpha=0.3)
    ax.axvline(0, color="k", lw=0.6, alpha=0.3)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
