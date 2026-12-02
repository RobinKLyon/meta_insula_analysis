"""Figures of the interictal epileptiform discharges (IEDs) of a recording, as step06 saves them
(preprocessing/functions/ied_detection.py): their rate per minute over the recording, and the
waveforms of the channels with the most, against the mean of as many random moments.

    plot_ied_rates          the IEDs per minute over the recording, in all and channel by channel
    plot_session_ied_rates  the same over a session of several runs, the runs side by side, a white
                            dotted line where each begins
    plot_ied_waveforms      the IEDs of the channels with the most, as recorded, their mean against
                            that of random moments
    plot_ied_stage_rates    the IEDs per minute in each state of vigilance over a night, in all and
                            channel by channel, before and after the epochs rejected for them

Moved from the pipeline, unchanged; matplotlib is imported where a figure is drawn.
"""
import numpy as np
from ..version import stamp

__all__ = ["plot_ied_rates", "plot_session_ied_rates", "plot_ied_waveforms", "plot_ied_stage_rates"]

# Bins of the figure of the rates: the rate it shows is per minute
IED_BIN_SEC = 60
# The figure of the rates per state of vigilance: a stage of fewer minutes is left blank, its rate too
# uncertain to compare
IED_STAGE_MIN_MINUTES = 2.0
# The figure of the IED waveforms: seconds of signal on each side of the peak; the channels drawn,
# those with the most; at most this many curves drawn in each (all of them in its mean), the colour
# of the mean
IED_WAVE_SEC = 0.25
# The largest deflection of the mean within this many seconds of the detection is given in the title
IED_PEAK_SEC = 0.02
IED_WAVE_CONTACTS = 6
IED_WAVE_MAX = 300
IED_COLOR_MEAN = '#D62728'
# The mean of as many moments drawn at random, this many times: the band the mean of the detections
# would fall in, were they no discharge
IED_NULL_DRAWS = 20
IED_COLOR_NULL = '#1F77B4'


def plot_ied_rates(spikes, channels, duration_s, title, path):
    """The IEDs per minute over the recording: in all, then channel by channel (those with any).
    `title`: what detected them, or how the bad contacts were decided."""
    n_bins = max(1, int(np.ceil(duration_s / IED_BIN_SEC)))
    bins = (spikes['time_s'] // IED_BIN_SEC).astype(int).clip(upper=n_bins - 1)
    minutes = np.arange(n_bins) * IED_BIN_SEC / 60
    total = np.bincount(bins, minlength=n_bins)
    with_ieds = set(spikes['channel'])
    shown = [ch for ch in channels if ch in with_ieds]
    counts = np.zeros((len(shown), n_bins))
    for i, ch in enumerate(shown):
        counts[i] = np.bincount(bins[spikes['channel'] == ch], minlength=n_bins)
    import matplotlib.pyplot as plt
    fig, (ax, ax_ch) = plt.subplots(2, 1, figsize=(14, 4 + 0.15 * max(len(shown), 10)), sharex=True,
                                    gridspec_kw={'height_ratios': [1, max(2, 0.08 * len(shown))]})
    ax.plot(minutes, total, linewidth=1.5)
    ax.set(ylabel='IEDs per minute, all channels', title='Interictal epileptiform discharges')
    ax.grid(True, alpha=0.3)
    if len(shown):
        im = ax_ch.imshow(counts, aspect='auto', origin='lower', interpolation='nearest',
                          extent=[0, n_bins * IED_BIN_SEC / 60, 0, len(shown)])
        ax_ch.set_yticks(np.arange(len(shown)) + 0.5, shown, fontsize=5)
        fig.colorbar(im, ax=ax_ch, label='IEDs per minute', orientation='horizontal', pad=0.15,
                     fraction=0.05)
    ax_ch.set(xlabel='time in the recording (min)', title=f'per channel ({title}, over the recording)')
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_session_ied_rates(runs, channels, title, path, origin=None):
    """plot_ied_rates for a session of several runs: `runs` [{'run': '01', 'begin_min': where it
    begins on the x axis (min), 'duration_s': its length, 'spikes': its detections (time_s from its
    first sample, channel), None when not looked for}], in order. The minutes binned run by run
    from its first sample, so that a bin never straddles two runs; a gap between two runs, and a
    run without detections, in light grey (no rate is known there, not none). A white dotted line
    where each run but the first begins, its name above. `origin`: the clock time of x = 0 (a
    pandas Timestamp), the x axis then read as HH:MM; else minutes from the start of the first run."""
    import pandas as pd
    import matplotlib.pyplot as plt
    with_ieds = set()
    for r in runs:
        if r['spikes'] is not None:
            with_ieds |= set(r['spikes']['channel'])
    shown = [ch for ch in channels if ch in with_ieds]
    edges, columns, totals = [], [], []
    for r in runs:
        n_bins = max(1, int(np.ceil(r['duration_s'] / IED_BIN_SEC)))
        x = r['begin_min'] + np.arange(n_bins + 1) * IED_BIN_SEC / 60
        x[-1] = r['begin_min'] + r['duration_s'] / 60
        if not edges:
            edges.extend(x)
        elif x[0] > edges[-1] + 1e-9:                  # a gap between two runs: a blank column
            columns.append(np.full((len(shown), 1), np.nan))
            edges.extend(x)
        else:                                          # end to end (or overlapping: clipped)
            edges.extend(np.maximum(x, edges[-1])[1:])
        counts = np.full((len(shown), n_bins), np.nan)
        if r['spikes'] is not None:
            spikes = r['spikes']
            bins = (spikes['time_s'] // IED_BIN_SEC).astype(int).clip(lower=0, upper=n_bins - 1)
            for i, ch in enumerate(shown):
                counts[i] = np.bincount(bins[spikes['channel'] == ch], minlength=n_bins)
            totals.append((x[:-1], np.bincount(bins, minlength=n_bins)))
        columns.append(counts)
    counts = np.concatenate(columns, axis=1) if columns else np.zeros((len(shown), 0))
    fig, (ax, ax_ch) = plt.subplots(2, 1, figsize=(14, 4 + 0.15 * max(len(shown), 10)), sharex=True,
                                    gridspec_kw={'height_ratios': [1, max(2, 0.08 * len(shown))]})
    for x, total in totals:                          # one line per run, none across a gap
        ax.plot(x, total, linewidth=1.5, color='C0')
    ax.set(ylabel='IEDs per minute, all channels', title='Interictal epileptiform discharges, whole session')
    ax.grid(True, alpha=0.3)
    if len(shown):
        cmap = plt.get_cmap().with_extremes(bad='0.85')     # no rate known: light grey
        im = ax_ch.pcolormesh(np.asarray(edges), np.arange(len(shown) + 1), np.ma.masked_invalid(counts),
                              cmap=cmap, shading='flat')
        ax_ch.set_yticks(np.arange(len(shown)) + 0.5, shown, fontsize=5)
        ax_ch.set_ylim(0, len(shown))
        fig.colorbar(im, ax=ax_ch, label='IEDs per minute', orientation='horizontal', pad=0.25,
                     fraction=0.05)
    for k, r in enumerate(runs):
        if k:
            ax.axvline(r['begin_min'], color='0.3', ls=':', lw=1.2)
            ax_ch.axvline(r['begin_min'], color='white', ls=':', lw=1.5)
        ax.text(r['begin_min'], 0.97, f" run-{r['run']}", transform=ax.get_xaxis_transform(), fontsize=8,
                color='0.3', ha='left', va='top')
    if edges:
        ax_ch.set_xlim(edges[0], edges[-1])
    if origin is not None:
        from matplotlib.ticker import FuncFormatter
        ax_ch.xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: (origin + pd.Timedelta(minutes=x)).strftime('%H:%M')))
        ax_ch.set_xlabel('time on the clock of the recording')
    else:
        ax_ch.set_xlabel('time from the start of the first run, the runs end to end (min)')
    ax_ch.set_title(f'per channel ({title})')
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _stage_rates(counts, minutes):
    """IEDs per minute of each channel in each stage; NaN for a stage of less than IED_STAGE_MIN_MINUTES."""
    m = minutes.reindex(counts.columns).to_numpy(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        rates = counts.to_numpy(float) / m
    rates[:, ~(m >= IED_STAGE_MIN_MINUTES)] = np.nan
    return rates


STAGE_RATE_LABELS = (('before the epochs rejected for their IEDs', 'after the decision (the epochs analysed)'),
                     ('before the epochs rejected for their IEDs', 'after the decision'))


def plot_ied_stage_rates(before, after, title, path, labels=None):
    """The IEDs per minute in each state of vigilance, over a whole night: in all (top), then
    channel by channel, before the epochs rejected for their IEDs are left out (left) and after the
    decision (right), on one colour scale.

    `before`, `after`: (counts, minutes) of :func:`seegma.preprocess.ied.ied_stage_counts`, the
    channels in the order drawn (those of an electrode together, a line between electrodes) -
    `before` without the epochs rejected for an artefact, `after` without every epoch rejected. A
    channel of `before` missing from `after` is drawn in grey on the right. A stage of less than
    IED_STAGE_MIN_MINUTES is left blank. `title`: what detected the IEDs, which decisions.
    `labels`: ((bars before, bars after), (panel before, panel after)) for another comparison than
    the epochs of step06 (benchmarks/ied_controls.py: every contact detected, those kept)."""
    import matplotlib.pyplot as plt
    from ..naming import electrode_of

    bars, panels = labels or STAGE_RATE_LABELS
    counts, minutes = before
    stages, channels = list(counts.columns), list(counts.index)
    rates = {'before': _stage_rates(*before), 'after': _stage_rates(after[0].reindex(index=channels,
                                                                                     columns=stages), after[1])}
    n = len(channels)
    fig = plt.figure(figsize=(11, 4.5 + 0.13 * max(n, 20)))
    grid = fig.add_gridspec(2, 2, height_ratios=[3.2, 0.13 * max(n, 20)], hspace=0.25, wspace=0.08)

    ax = fig.add_subplot(grid[0, :])
    x, width = np.arange(len(stages)), 0.38
    for k, (key, (c, m), color, label) in enumerate((
            ('before', before, '#4477AA', bars[0]), ('after', after, '#BBBBBB', bars[1]))):
        m = m.reindex(stages).to_numpy(float)
        total = c.reindex(columns=stages).to_numpy(float).sum(axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            rate = np.where(m >= IED_STAGE_MIN_MINUTES, total / m, np.nan)
        ax.bar(x + (k - 0.5) * width, np.nan_to_num(rate), width, color=color, label=label)
        for xi, r, mi in zip(x + (k - 0.5) * width, rate, m):
            ax.text(xi, np.nan_to_num(r), f'{mi:.0f} min' if np.isfinite(r) else f'{mi:.0f} min\nnot shown',
                    ha='center', va='bottom', fontsize=7, color='0.3')
    ax.set_xticks(x, stages)
    ax.set(ylabel='IEDs per minute, all channels', title=f'IEDs per state of vigilance - {title}')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, axis='y', alpha=0.3)

    finite = np.concatenate([r[np.isfinite(r)] for r in rates.values()])
    vmax = max(float(np.percentile(finite, 98)) if finite.size else 0.0, 1e-3)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('0.88')
    electrodes = [electrode_of(str(ch).split('-')[0]) for ch in channels]
    breaks = [i for i in range(1, n) if electrodes[i] != electrodes[i - 1]]
    for col, (key, name) in enumerate((('before', panels[0]), ('after', panels[1]))):
        a = fig.add_subplot(grid[1, col])
        im = a.imshow(np.ma.masked_invalid(rates[key]), aspect='auto', interpolation='nearest', cmap=cmap,
                      vmin=0, vmax=vmax, extent=[-0.5, len(stages) - 0.5, n, 0])
        for b in breaks:
            a.axhline(b, color='white', lw=0.8)
        a.set_xticks(range(len(stages)), stages)
        a.set_yticks(np.arange(n) + 0.5, channels if col == 0 else [], fontsize=max(3, min(8, 600 / max(n, 1))))
        a.set_title(f'per channel, {name}', fontsize=9)
    fig.colorbar(im, ax=fig.axes[1:], label='IEDs per minute', orientation='horizontal', pad=0.04,
                 fraction=0.03, extend='max' if finite.size and finite.max() > vmax else 'neither')
    stamp(fig)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_ied_waveforms(raw, spikes, rates, chunks, path, detector='', exclude=(), montage=None,
                       contacts=None, selection=''):
    """The discharges of the IED_WAVE_CONTACTS channels with the most - not those of `exclude` -, one
    panel each: at most IED_WAVE_MAX of them in grey, at random, around their detection (time_s: 0 ms),
    in uV, minus the median of each curve, as recorded (not turned: a focus gives a bipolar channel
    the same polarity at each discharge); their mean, over all of them, in red; in blue, where the
    mean of as many moments drawn at random in the same chunks falls (IED_NULL_DRAWS draws). Real
    discharges, the same from one to the next, give a mean out of that band; false detections, of
    either polarity, a mean inside it. The title gives the largest deflection of the mean within
    IED_PEAK_SEC of 0, and that of the random means.

    The signal is that of `raw` as it is, or, with `montage` ('cmr', 'car'), its `contacts` re-referenced
    as the detector saw them (the former detection of step03). The chunks holding one are read again
    (`chunks`: those of the detection); a discharge closer than IED_WAVE_SEC to the start or the end
    of the recording is left out. `detector` (what detected them) goes into the title, and `selection`
    when `spikes` are some of the detections only (step06: 'in the 12 epochs proposed for their
    IEDs'), `rates` then counted over the time they were taken from."""
    import matplotlib.pyplot as plt

    from ..preprocess.ied import apply_montage
    excluded = set(exclude)
    top = [ch for ch, n in zip(rates['channel'], rates['n']) if ch not in excluded and n > 0][:IED_WAVE_CONTACTS]
    n_cols = min(3, max(1, len(top)))
    n_rows = max(1, int(np.ceil(len(top) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(max(8.0, 4.2 * n_cols), 3.2 * n_rows + 0.9),
                             squeeze=False)
    if not top:
        axes[0, 0].text(0.5, 0.5, 'No IED detected on a channel kept', ha='center', va='center',
                        transform=axes[0, 0].transAxes)
        axes[0, 0].set_axis_off()
    else:
        sfreq = raw.info['sfreq']
        half = int(round(IED_WAVE_SEC * sfreq))
        edge = max(1, int(round(IED_PEAK_SEC * sfreq)))
        ms = np.arange(-half, half + 1) / sfreq * 1000
        offsets = np.arange(-half, half + 1)
        rng = np.random.default_rng(0)

        def cut(row, centres):   # the curves around `centres` (samples of `row`), minus each median
            w = row[centres[:, None] + offsets]
            return w - np.median(w, axis=1, keepdims=True)

        peaks = {}
        for ch in top:
            p = np.round(spikes['time_s'][spikes['channel'] == ch].to_numpy(float) * sfreq).astype(int)
            peaks[ch] = p[(p >= half) & (p + half < raw.n_times)]
        waves = {ch: [] for ch in top}
        # the same number of moments drawn at random in the same chunks, IED_NULL_DRAWS times: the
        # mean of each draw is what the mean of the detections would be, were they no discharge
        null_sum = {ch: np.zeros((IED_NULL_DRAWS, len(offsets))) for ch in top}
        for chunk in chunks:
            here = {ch: p[(p >= chunk.start) & (p < chunk.stop)] for ch, p in peaks.items()}
            if not any(len(p) for p in here.values()):
                continue
            start, stop = max(0, chunk.start - half), min(raw.n_times, chunk.stop + half + 1)
            lo, hi = max(chunk.start, half), min(chunk.stop, raw.n_times - half)
            picks = list(contacts) if montage else top
            data = raw.get_data(picks=picks, start=start, stop=stop) * 1e6   # V -> uV
            signal = apply_montage(data, picks, montage)[0] if montage else data
            del data
            for ch, p in here.items():
                if not len(p):
                    continue
                row = signal[picks.index(ch)]
                # not turned: a focus gives a bipolar channel the same polarity at each discharge, so
                # their mean keeps it, while the mean of curves each turned peak up has a peak at 0
                # whatever was detected
                waves[ch].append(cut(row, p - start))
                drawn = rng.integers(lo, hi, size=(IED_NULL_DRAWS, len(p))) - start
                null_sum[ch] += cut(row, drawn.ravel()).reshape(IED_NULL_DRAWS, len(p), -1).sum(axis=1)
            del signal
        per_min = dict(zip(rates['channel'], rates['per_min']))
        for ax, ch in zip(axes.flat, top):
            w = np.concatenate(waves[ch]) if waves[ch] else np.empty((0, len(offsets)))
            title = f'{ch}: {len(w)} IEDs ({per_min[ch]:.1f} per minute)'
            if len(w):
                null = null_sum[ch] / len(w)
                ax.fill_between(ms, null.min(axis=0), null.max(axis=0), color=IED_COLOR_NULL, alpha=0.35,
                                linewidth=0, zorder=3, label=f'mean of random moments ({IED_NULL_DRAWS} draws)')
                shown = w[rng.choice(len(w), min(len(w), IED_WAVE_MAX), replace=False)]
                ax.plot(ms, shown.T, color='0.4', linewidth=0.4, alpha=0.25)
                mean = w.mean(axis=0)
                ax.plot(ms, mean, color=IED_COLOR_MEAN, linewidth=2, zorder=4, label='mean of the IEDs')
                span = np.percentile(np.abs(shown), 99) or 1.0
                ax.set_ylim(-1.1 * span, 1.1 * span)
                near = slice(half - edge, half + edge + 1)
                title += (f'\nmean at 0: {np.abs(mean[near]).max():.0f} uV, random: up to '
                          f'{np.abs(null[:, near]).max():.0f} uV')
            ax.axvline(0, color='0.6', linewidth=0.6, linestyle=':', zorder=0)
            ax.set_title(title, fontsize=9)
            ax.spines[['top', 'right']].set_visible(False)
        axes.flat[0].legend(fontsize=7, loc='lower left', frameon=False)
        for ax in axes[-1]:
            ax.set_xlabel('time from the detection (ms)')
        for ax in axes[:, 0]:
            ax.set_ylabel('uV (minus each median)')
        fig.suptitle(f'IEDs of the {len(top)} channel(s) kept with the most'
                     + (f' {selection}' if selection else '') + f' - detector {detector}'
                     + (f', montage {montage}' if montage else '')
                     + '\nas recorded, not turned; in red, their mean: the same discharge from one to the '
                       'next stands out of the blue band, the mean of as many random moments',
                     fontsize=10)
    for ax in list(axes.flat)[len(top):] if top else []:
        ax.set_axis_off()
    fig.tight_layout()
    stamp(fig)
    fig.savefig(path, dpi=150)
    plt.close(fig)
