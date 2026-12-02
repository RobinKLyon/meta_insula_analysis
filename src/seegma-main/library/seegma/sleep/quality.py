"""
The control of a scored night: what step05_A draws to judge its scoring.

    epochs_psd          the spectrum of each epoch of a signal, in dB
    stage_psd           the mean spectrum of each stage, its standard error, its number of epochs
    channel_regions     the bipolar channels of each region of an anatomy file
    stage_confidence    how sure SleepSEEG is of the stage of each epoch, N1 included
    plot_stage_psd      a panel per channel or region, a line per stage
    plot_stage_probabilities    one point per epoch: its stage, how sure the method is of it
    channel_agreement   how often each bipolar channel, scored alone, gives the stage of the night
    plot_channel_agreement      the stage of each channel alone, epoch by epoch, and its agreement
    hourly_stability    hour by hour: the confidence of each method, their agreement, the channels'
    plot_stability      the hypnodensity of each method and those hourly curves, on one time axis
    plot_epoch_spectrogram      the spectrum of each epoch over the night, the hypnogram above it
    yasa_hypnogram      a scoring as a yasa.Hypnogram (its probabilities with it), for YASA's tools
    sleep_statistics    the epochs, minutes and share of each stage, the onset of sleep and the
                        latencies of N2 and REM from it; the statistics of YASA beside

Each plot_ function returns a matplotlib Figure, which the caller saves and closes. The time axis of
the figures of the whole night is that of the epochs put end to end (hours from the first), as YASA
draws a night: the gaps between runs are not shown, their boundaries are (dashed lines).
"""
import numpy as np
import pandas as pd

from .sleepseeg import EPOCH_SEC, STAGES

__all__ = ["PSD_FMIN", "PSD_FMAX", "epochs_psd", "stage_psd", "channel_regions", "stage_confidence",
           "plot_stage_psd", "plot_stage_probabilities", "channel_agreement", "plot_channel_agreement",
           "hourly_stability", "plot_stability", "plot_epoch_spectrogram", "yasa_hypnogram", "sleep_statistics"]

PSD_FMIN, PSD_FMAX = 0.5, 40.0      # the band the spectra are drawn on (Hz)
_ORDER = ("wake", "N1", "N2", "N3", "REM")
_COLOURS = {"wake": (0, 0, 0), "N1": (.3, .7, .9), "N2": (0, .2, .9), "N3": (0, .1, .5), "REM": (1, 0, 0)}


def epochs_psd(signal, sfreq, starts, lengths, fmin=PSD_FMIN, fmax=PSD_FMAX):
    """(spectra, freqs): the Welch spectrum of each epoch of `signal` (n_times,), in dB (10 log10 of
    its unit squared per Hz), segments of 2 s (0.5 Hz); spectra (n_epochs, n_freqs), float32, NaN for
    an epoch past the end of the signal, or flat. `starts`, `lengths`: the first sample and the number
    of samples of each epoch.

    >>> import numpy as np
    >>> t = np.arange(256 * 90) / 256
    >>> spectra, freqs = epochs_psd(np.sin(2 * np.pi * 10 * t), 256, [0, 7680, 15360], [7680] * 3)
    >>> spectra.shape, float(freqs[spectra[0].argmax()])
    ((3, 80), 10.0)
    """
    from ..spectral import welch_psd

    signal = np.asarray(signal, dtype=np.float64)
    starts = np.asarray(starts, dtype=int)
    lengths = np.broadcast_to(np.asarray(lengths, dtype=int), starts.shape)
    freqs = welch_psd(np.zeros(int(2 * sfreq)), sfreq, fmin, fmax)[1]
    spectra = np.full((len(starts), len(freqs)), np.nan, dtype=np.float32)
    for length in np.unique(lengths):
        rows = np.flatnonzero((lengths == length) & (starts >= 0) & (starts + lengths <= len(signal)))
        if not rows.size or length < 2 * sfreq:
            continue
        windows = np.stack([signal[starts[i]:starts[i] + length] for i in rows])
        psd, _ = welch_psd(windows, sfreq, fmin, fmax)
        with np.errstate(divide="ignore"):
            db = 10 * np.log10(psd)
        spectra[rows] = np.where(np.isfinite(db), db, np.nan)
    return spectra, freqs


def stage_psd(spectra, stages, min_epochs=1):
    """{stage: (mean, sem, n)}: the mean spectrum (dB) of the epochs of each stage of `stages` (one
    label per epoch: wake, N1, N2, N3, REM; any other left out), the standard error of that mean and
    the number of epochs, over the epochs with a spectrum. `spectra` (n_epochs, n_freqs); a stage
    with fewer than `min_epochs` epochs is left out.

    >>> import numpy as np
    >>> out = stage_psd(np.array([[1., 2.], [3., 4.], [5., 6.]]), ['N2', 'N2', 'wake'])
    >>> out['N2'][0].tolist(), out['N2'][2], sorted(out)
    ([2.0, 3.0], 2, ['N2', 'wake'])
    """
    spectra = np.asarray(spectra, dtype=np.float64)
    stages = np.asarray(stages, dtype=object)
    out = {}
    for stage in _ORDER:
        rows = spectra[(stages == stage) & np.isfinite(spectra).all(axis=1)]
        if len(rows) < max(int(min_epochs), 1):
            continue
        sem = rows.std(axis=0, ddof=1) / np.sqrt(len(rows)) if len(rows) > 1 else np.zeros(rows.shape[1])
        out[stage] = (rows.mean(axis=0), sem, len(rows))
    return out


def channel_regions(channels, regions_of_contacts, key=None):
    """({region: [channels]}, straddling, unknown): the bipolar `channels` ('A1-A2') of each region,
    a channel in a region when its two contacts are in it. `regions_of_contacts`: {contact: region}
    of the anatomy file; `key`: how a contact name is compared (None: as it is) - the same for both.
    straddling: the channels whose contacts are in two regions; unknown: those with a contact the
    file does not have.

    >>> groups, straddling, unknown = channel_regions(['A1-A2', 'A2-A3', 'B1-B2'],
    ...                                               {'A1': 'hippocampus', 'A2': 'hippocampus', 'A3': 'amygdala'})
    >>> groups, straddling, unknown
    ({'hippocampus': ['A1-A2']}, ['A2-A3'], ['B1-B2'])
    """
    key = key or (lambda name: name)
    region = {key(contact): label for contact, label in regions_of_contacts.items()}
    groups, straddling, unknown = {}, [], []
    for channel in channels:
        labels = [region.get(key(contact)) for contact in str(channel).split("-")]
        if None in labels:
            unknown.append(channel)
        elif len(set(labels)) == 1:
            groups.setdefault(labels[0], []).append(channel)
        else:
            straddling.append(channel)
    return groups, straddling, unknown


def stage_confidence(table):
    """How sure SleepSEEG is of the stage of each epoch (the table of step05_A, its posteriors
    post_SEEG_*): the posterior of the stage its first classifier found among wake, N2, N3 and REM
    (probStage_SEEG); for an epoch it then found N1, the probability of N1 the two-class classifier of
    that stage gave (post_SEEG_N1_vs_<stage>: wake, N2 or REM - an epoch found N3 is never tested).
    NaN where it did not score.

    >>> import pandas as pd
    >>> t = pd.DataFrame({'stage_SEEG': [0, 1, 1], 'probStage_SEEG': [.8, .6, .4], 'post_SEEG_wake': [.8, .6, .3],
    ...                   'post_SEEG_N2': [.1, .2, .4], 'post_SEEG_N3': [0., 0., .1], 'post_SEEG_REM': [.1, .2, .2],
    ...                   'post_SEEG_N1_vs_wake': [.2, .7, .1], 'post_SEEG_N1_vs_N2': [0., 0., .65],
    ...                   'post_SEEG_N1_vs_REM': [0., 0., 0.]})
    >>> stage_confidence(t).tolist()                    # an N1 found wake, then one found N2
    [0.8, 0.7, 0.65]
    """
    stage = table["stage_SEEG"].to_numpy(dtype=float, na_value=np.nan)
    out = table["probStage_SEEG"].to_numpy(dtype=float, na_value=np.nan).copy()
    names = ("wake", "N2", "N3", "REM")
    four = np.column_stack([table[f"post_SEEG_{n}"].to_numpy(dtype=float, na_value=np.nan) for n in names])
    tests = np.column_stack([table[f"post_SEEG_N1_vs_{n}"].to_numpy(dtype=float, na_value=np.nan)
                             if n != "N3" else np.full(len(table), np.nan) for n in names])
    found = np.argmax(np.where(np.isnan(four), -np.inf, four), axis=1)     # the stage of the first classifier
    n1 = stage == 1
    out[n1] = tests[np.flatnonzero(n1), found[n1]]
    out[np.isnan(stage)] = np.nan
    return out


def plot_stage_psd(groups, freqs, title="", ylabel="power (dB)", ncols=4):
    """A panel per group (`groups` {name: {stage: (mean, sem, n)}}, stage_psd), a line per stage, its
    standard error shaded, the number of its epochs in the legend; the panels share their axes."""
    import matplotlib.pyplot as plt

    names = list(groups)
    ncols = max(1, min(ncols, len(names)))
    nrows = max(1, int(np.ceil(len(names) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows + .6), sharex=True, sharey=True,
                             squeeze=False)
    for ax, name in zip(axes.flat, names):
        for stage in _ORDER:
            if stage not in groups[name]:
                continue
            mean, sem, n = groups[name][stage]
            ax.plot(freqs, mean, color=_COLOURS[stage], linewidth=1.2, label=f"{stage} ({n})")
            ax.fill_between(freqs, mean - sem, mean + sem, color=_COLOURS[stage], alpha=.2, linewidth=0)
        ax.set_title(str(name), fontsize=9)
        ax.legend(fontsize=6, frameon=False)
        ax.grid(alpha=.3)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("frequency (Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_stage_probabilities(panels, title="", seed=0):
    """A panel per method (`panels` [(name, stages, probabilities, agrees)]): one point per epoch, at
    its stage (x, jittered) and the probability the method gives it (y); `agrees` (bool per epoch, or
    None) colours the points where another scoring says the same stage, NaN where it has none. The
    median of each stage marked, the share of its epochs below 0.5 written under it."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (name, stages, probs, agrees) in zip(axes[0], panels):
        stages = np.asarray(stages, dtype=object)
        probs = np.asarray(probs, dtype=float)
        agrees = None if agrees is None else np.asarray(agrees, dtype=float)
        for x, stage in enumerate(_ORDER):
            rows = np.flatnonzero((stages == stage) & np.isfinite(probs))
            if not rows.size:
                continue
            xs = x + rng.uniform(-.3, .3, rows.size)
            if agrees is None:
                ax.scatter(xs, probs[rows], s=5, color=_COLOURS[stage], alpha=.5, linewidths=0)
            else:
                for value, colour, label in ((1.0, (.1, .6, .2), "the other agrees"),
                                             (0.0, (.85, .3, .1), "the other differs"),
                                             (np.nan, (.6, .6, .6), "the other has no stage")):
                    keep = np.isnan(agrees[rows]) if np.isnan(value) else agrees[rows] == value
                    ax.scatter(xs[keep], probs[rows][keep], s=5, color=colour, alpha=.5, linewidths=0, label=label)
            ax.hlines(np.median(probs[rows]), x - .35, x + .35, color="k", linewidth=1.5)
        # under each stage: its number of epochs, the share of them below 0.5
        ticks = []
        for stage in _ORDER:
            values = probs[(stages == stage) & np.isfinite(probs)]
            ticks.append(f"{stage}\n{values.size} epochs" + (f"\n{np.mean(values < .5):.0%} < 0.5" if values.size else ""))
        ax.axhline(.5, color=(.5, .5, .5), linestyle="--", linewidth=.8)
        ax.set_xticks(range(len(_ORDER)), ticks, fontsize=8)
        ax.set_xlim(-.6, len(_ORDER) - .4)
        ax.set_ylim(0, 1.02)
        ax.set_title(name, fontsize=9, pad=22)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            unique = dict(zip(labels, handles))     # one entry per colour, whatever the stages
            ax.legend(unique.values(), unique.keys(), fontsize=7, frameon=False, loc="lower center",
                      bbox_to_anchor=(.5, 1.0), ncol=3, markerscale=3)
    axes[0, 0].set_ylabel("probability of the stage")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


# ======================================================================
# The night, epoch by epoch
# ======================================================================

_CODES = {name: code for code, name in STAGES.items()}
_YASA_LABELS = {"wake": "WAKE", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "REM", "artefact": "ART"}


def _hours(n_epochs):
    """The start of each epoch put end to end, in hours from the first."""
    return np.arange(n_epochs) * EPOCH_SEC / 3600


def _boundaries(ax, runs):
    """Dashed vertical lines where a run starts (`runs` the run of each epoch), the first left out."""
    runs = np.asarray(runs, dtype=object)
    for i in np.flatnonzero(runs[1:] != runs[:-1]) + 1:
        ax.axvline(i * EPOCH_SEC / 3600, color=(.4, .4, .4), linestyle="--", linewidth=.8)


def _hypnogram_row(ax, stages):
    """The stage of each epoch as a band of colours (`stages` text; any other, white)."""
    from matplotlib.colors import ListedColormap
    codes = np.array([_CODES.get(s, np.nan) for s in np.asarray(stages, dtype=object)], dtype=float)
    cmap = ListedColormap([_COLOURS[STAGES[c]] for c in range(5)])
    ax.imshow(codes[None, :], aspect="auto", cmap=cmap, vmin=-.5, vmax=4.5, interpolation="nearest",
              extent=(0, len(codes) * EPOCH_SEC / 3600, 0, 1))
    ax.set_yticks([])


def channel_agreement(consensus, own, names, bad=()):
    """A table, one row per bipolar channel (`names`, `own` (n_channels, n_epochs) the stage codes
    each gives scored alone, NaN where it scored nothing): n_scored, agreement - the share of the
    epochs both it and `consensus` (codes of the night, NaN unscored) scored on which it gives the
    stage of the night -, agree_<stage> the same within the epochs of that stage of the night, bad
    (a channel of `bad`, left out of the stages of the night). The least agreeing first.

    >>> import numpy as np
    >>> t = channel_agreement([0, 2, 2, 4], np.array([[0, 2, 2, 4], [0, 0, 2, np.nan]]), ['A1-A2', 'B1-B2'])
    >>> t[['channel', 'n_scored', 'agreement']].values.tolist()
    [['B1-B2', 3, 0.6666666666666666], ['A1-A2', 4, 1.0]]
    """
    consensus = np.asarray(consensus, dtype=float)
    own = np.asarray(own, dtype=float)
    rows = []
    for name, stages in zip(names, own):
        both = np.isfinite(stages) & np.isfinite(consensus)
        row = {"channel": name, "bad": name in set(bad), "n_scored": int(both.sum()),
               "agreement": float(np.mean(stages[both] == consensus[both])) if both.any() else np.nan}
        for code, stage in STAGES.items():
            within = both & (consensus == code)
            row[f"agree_{stage}"] = float(np.mean(stages[within] == code)) if within.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("agreement", kind="stable", na_position="first").reset_index(drop=True)


def plot_channel_agreement(consensus, own, names, runs, bad=(), title="", threshold=.5):
    """The stage of each bipolar channel scored alone, epoch by epoch (a row per channel, `names` in
    the order given, those of `bad` marked *), the stage of the night above them (`consensus`,
    codes); on the right, the share of the epochs on which each gives the stage of the night, those
    below `threshold` in orange. `runs`: the run of each epoch."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    consensus = np.asarray(consensus, dtype=float)
    own = np.asarray(own, dtype=float)
    table = channel_agreement(consensus, own, names, bad).set_index("channel")
    n = len(names)
    hours = len(consensus) * EPOCH_SEC / 3600
    fig = plt.figure(figsize=(13, 2 + .16 * n))
    grid = fig.add_gridspec(2, 2, width_ratios=(5, 1), height_ratios=(.6, max(n * .16, 1)), hspace=.05, wspace=.03)
    top, heat, bars = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    _hypnogram_row(top, [STAGES.get(int(c)) if np.isfinite(c) else None for c in consensus])
    top.set_xlim(0, hours)
    top.set_xticks([])
    top.set_ylabel("night", rotation=0, ha="right", va="center", fontsize=8)
    cmap = ListedColormap([_COLOURS[STAGES[c]] for c in range(5)])
    cmap.set_bad((1, 1, 1))
    heat.imshow(np.ma.masked_invalid(own), aspect="auto", cmap=cmap, vmin=-.5, vmax=4.5, interpolation="nearest",
                extent=(0, hours, n, 0))
    labels = [f"{name}{' *' if name in set(bad) else ''}" for name in names]
    heat.set_yticks(np.arange(n) + .5, labels, fontsize=max(4, min(8, 300 / max(n, 1))))
    heat.set_xlabel("hours (the epochs end to end)")
    _boundaries(heat, runs)
    share = table.loc[list(names), "agreement"].to_numpy(dtype=float)
    colours = [(.85, .3, .1) if s < threshold else (.3, .3, .3) for s in np.nan_to_num(share)]
    bars.barh(np.arange(n) + .5, share, color=colours, height=.8)
    bars.set_ylim(n, 0)
    bars.set_xlim(0, 1)
    bars.axvline(threshold, color=(.5, .5, .5), linestyle="--", linewidth=.8)
    bars.set_yticks([])
    bars.set_xlabel("agrees with the night")
    handles = [plt.Rectangle((0, 0), 1, 1, color=_COLOURS[s]) for s in _ORDER]
    top.legend(handles, _ORDER, ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0))
    fig.suptitle(title + (" - * a bad channel, left out of the stages of the night" if len(bad) else ""),
                 fontsize=10, y=.995)
    return fig


def hourly_stability(runs, confidence, agree_methods=None, agree_channels=None, hours=1.0):
    """A table, one row per `hours` of the night (the epochs end to end, from the first): its
    epochs, the median confidence of each method (`confidence` {method: per epoch}), the share of
    the epochs both methods scored on which they agree (`agree_methods`, 1/0/NaN per epoch) and the
    mean share of the bipolar channels that give the stage of the night (`agree_channels`, per
    epoch). A drift of the scoring through the night shows as a slope.

    >>> import numpy as np
    >>> t = hourly_stability(['01'] * 240, {'sleepseeg': np.r_[np.full(120, .8), np.full(120, .6)]})
    >>> t[['hour', 'n_epochs', 'confidence_sleepseeg']].values.tolist()
    [[0.0, 120.0, 0.8], [1.0, 120.0, 0.6]]
    """
    n = len(runs)
    block = np.floor(_hours(n) / float(hours)).astype(int)
    rows = []
    for b in np.unique(block):
        mask = block == b
        row = {"hour": b * float(hours),
               # the middle of its epochs: where its point is drawn (a last hour may be short)
               "hour_mid": float(_hours(n)[mask].mean() + EPOCH_SEC / 7200),
               "n_epochs": int(mask.sum()), "runs": ";".join(sorted(set(np.asarray(runs)[mask])))}
        for method, values in confidence.items():
            values = np.asarray(values, dtype=float)[mask]
            row[f"confidence_{method}"] = float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan
        for name, values in (("agreement_methods", agree_methods), ("agreement_channels", agree_channels)):
            if values is not None:
                values = np.asarray(values, dtype=float)[mask]
                row[name] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_stability(table, runs, seeg=None, yasa=None, title=""):
    """The control of the scoring over the night, on one time axis (the epochs end to end):

        SleepSEEG   the posteriors of its first classifier stacked (wake, N2, N3, REM), the stage it
                    gives above them (N1 included, decided after) - `seeg` (stages, (n, 4) array
                    of the posteriors of wake, N2, N3, REM)
        YASA        its hypnodensity, drawn by YASA (yasa.Hypnogram.plot_hypnodensity) - `yasa` a
                    yasa.Hypnogram with its probabilities
        hourly      `table` (hourly_stability): the confidence of each method, their agreement,
                    the channels' - a drift through the night as a slope"""
    import matplotlib.pyplot as plt

    rows = [r for r in ("seeg", "yasa") if {"seeg": seeg, "yasa": yasa}[r] is not None]
    heights = [x for r in rows for x in (.35, 1.4)] + [1.6]
    fig, axes = plt.subplots(len(heights), 1, figsize=(13, .8 + 1.25 * sum(heights)), sharex=True,
                             gridspec_kw={"height_ratios": heights, "hspace": .12})
    fig.subplots_adjust(top=.93, bottom=.07)
    hours = len(runs) * EPOCH_SEC / 3600
    k = 0
    for row in rows:
        band, main = axes[k], axes[k + 1]
        k += 2
        if row == "seeg":
            stages, post = seeg
            _hypnogram_row(band, stages)
            band.set_ylabel("SleepSEEG", rotation=0, ha="right", va="center", fontsize=8)
            post = np.nan_to_num(np.asarray(post, dtype=float))
            x = _hours(len(post))
            main.stackplot(np.append(x, hours), *[np.append(post[:, i], post[-1, i]) for i in range(4)],
                           colors=[_COLOURS[s] for s in ("wake", "N2", "N3", "REM")], step="post",
                           labels=["wake", "N2", "N3", "REM"], alpha=.85)
            main.set_ylabel("SleepSEEG:\nwake, N2, N3, REM", fontsize=8)
            main.legend(fontsize=7, frameon=False, loc="upper right", ncol=4)
        else:
            _hypnogram_row(band, [ {"WAKE": "wake", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "REM"}.get(str(s))
                                   for s in yasa.hypno.to_numpy()])
            band.set_ylabel("YASA", rotation=0, ha="right", va="center", fontsize=8)
            # YASA's own drawing, in the colours of the stages of every other figure (not YASA's): in
            # hours past 90 min of epochs, in minutes below - put on hours there
            yasa.plot_hypnodensity(ax=main, palette={s.upper(): _COLOURS[s] for s in _ORDER})
            if hours * 60 <= 90:
                for artist in main.collections:
                    for path in artist.get_paths():
                        path.vertices[:, 0] = path.vertices[:, 0] / 60
            main.legend(fontsize=7, frameon=False, loc="upper right", ncol=5)
            main.set_xlabel("")
            main.set_ylabel("YASA:\nhypnodensity", fontsize=8)
        main.set_ylim(0, 1)
        _boundaries(main, runs)
    ax = axes[-1]
    for column, colour, label in (("confidence_sleepseeg", (0, .2, .9), "SleepSEEG: median confidence"),
                                  ("confidence_yasa", (.85, .3, .1), "YASA: median confidence"),
                                  ("agreement_methods", (.1, .6, .2), "SleepSEEG and YASA agree"),
                                  ("agreement_channels", (.4, .4, .4), "the channels agree with the night")):
        if column in table and table[column].notna().any():
            ax.plot(table["hour_mid"], table[column], marker="o", color=colour, label=label)
    ax.set_ylim(0, 1)
    ax.set_ylabel("hour by hour", fontsize=8)
    ax.set_xlabel("hours (the epochs end to end)")
    ax.legend(fontsize=7, frameon=False, loc="lower left", ncol=2)
    ax.grid(alpha=.3)
    _boundaries(ax, runs)
    ax.set_xlim(0, hours)
    fig.suptitle(title, fontsize=10)
    return fig


def plot_epoch_spectrogram(spectra, freqs, stages, runs, title="", vmin=None, vmax=None):
    """The spectrum of each epoch over the night (`spectra` (n_epochs, n_freqs), dB), as a
    time-frequency image, the stage of each epoch (`stages`, text) above it; the colour scale from
    the 2nd to the 98th percentile unless given."""
    import matplotlib.pyplot as plt

    spectra = np.asarray(spectra, dtype=float)
    fig, (band, ax) = plt.subplots(2, 1, figsize=(13, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": (.12, 1), "hspace": .05})
    _hypnogram_row(band, stages)
    hours = len(spectra) * EPOCH_SEC / 3600
    finite = spectra[np.isfinite(spectra)]
    low, high = (np.percentile(finite, [2, 98]) if finite.size else (0, 1))
    image = ax.imshow(spectra.T, aspect="auto", origin="lower", cmap="RdBu_r", interpolation="nearest",
                      extent=(0, hours, freqs[0], freqs[-1]), vmin=low if vmin is None else vmin,
                      vmax=high if vmax is None else vmax)
    _boundaries(ax, runs)
    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("hours (the epochs end to end)")
    fig.colorbar(image, ax=[band, ax], label="dB", fraction=.02, pad=.01)
    band.set_title(title, fontsize=10)
    return fig


def yasa_hypnogram(stages, proba=None):
    """The stages of a scoring (text: wake, N1, N2, N3, REM, artefact; any other unscored) as a
    yasa.Hypnogram of 30 s epochs, with the probability of each stage when given ((n_epochs, 5),
    wake, N1, N2, N3, REM; an epoch without them gets 0) - what YASA's tools read."""
    import yasa

    labels = [_YASA_LABELS.get(str(s), "UNS") for s in np.asarray(stages, dtype=object)]
    frame = None
    if proba is not None:
        frame = pd.DataFrame(np.nan_to_num(np.asarray(proba, dtype=float)),
                             columns=["WAKE", "N1", "N2", "N3", "REM"])
    return yasa.Hypnogram(labels, n_stages=5, freq=f"{EPOCH_SEC}s", proba=frame)


def sleep_statistics(table, method, onset_row=None, with_yasa=True):
    """The statistics of the stages of `method` (the table of step05_A, its column stage_<method>),
    as rows (measure, value, unit):

        n_<stage>, min_<stage>, pct_<stage>   the epochs, minutes and share of the epochs with a
                                    stage, for wake, N1, N2, N3, REM; n_unscored the others
        onset                       the onset of sleep (`onset_row`, the row of the table:
                                    seegma.sleep.sleep_onset), its datetime and run
        latency_N2, latency_REM     from the onset to the first epoch of N2, of REM (minutes,
                                    on the clock of the night)
        yasa_<key>                  with `with_yasa`, YASA's statistics of the same stages
                                    (yasa.Hypnogram.sleep_statistics: TST, SOL, %N1... - from the
                                    start of the recording, the AASM's definitions)"""
    from .table import night_clock, stage_column

    stages = table[stage_column(method)].astype(object).to_numpy()
    rows = []
    known = np.isin(stages, list(_ORDER))
    durations = table["duration"].to_numpy(dtype=float) if "duration" in table else np.full(len(table), EPOCH_SEC)
    for stage in _ORDER:
        mask = stages == stage
        rows += [(f"n_{stage}", int(mask.sum()), "epochs"),
                 (f"min_{stage}", float(durations[mask].sum() / 60), "minutes"),
                 (f"pct_{stage}", float(100 * mask.sum() / known.sum()) if known.any() else np.nan,
                  "% of the epochs with a stage")]
    rows.append(("n_unscored", int((~known).sum()), "epochs without a stage (unscored, artefact, disagreement)"))
    if onset_row is not None:
        clock = night_clock(table)
        when = table["datetime"].iloc[onset_row] if "datetime" in table else None
        rows += [("onset", str(when) if when is not None and not pd.isna(when) else "", "datetime"),
                 ("onset_run", str(table["run"].iloc[onset_row]), "run"),
                 ("onset_s", float(table["onset"].iloc[onset_row]), "s from the start of its run")]
        for stage in ("N2", "REM"):
            after = np.flatnonzero((stages == stage) & (np.arange(len(table)) >= onset_row))
            rows.append((f"latency_{stage}", float((clock[after[0]] - clock[onset_row]) / 60) if after.size else np.nan,
                         "minutes from the onset of sleep"))
    else:
        rows.append(("onset", "", "no onset of sleep (seegma.sleep.sleep_onset)"))
    if with_yasa:
        try:
            stats = yasa_hypnogram(stages).sleep_statistics()
        except ModuleNotFoundError:
            stats = {}
        rows += [(f"yasa_{key}", float(value), "% (YASA)" if key.startswith("%") or key in ("SE", "SME") else
                  "minutes (YASA)") for key, value in stats.items() if key != "SFI"]
        if "SFI" in stats:
            rows.append(("yasa_SFI", float(stats["SFI"]), "transitions from sleep to wake per hour of sleep (YASA)"))
    return pd.DataFrame(rows, columns=["measure", "value", "unit"])
