"""
The figures of step03's channel quality, split from data_quality.py: the measures of the rejection
contact by contact along the shafts (save_channel_metrics: 'metrics', and the share of each band,
'bands') and the PSD of the channels kept (save_psd, psd_picks). Saved, never shown. Imported from
seegma.preprocess.data_quality as before.
"""
import logging
import os
import re

import numpy as np
import pandas as pd

from ..chunking import channel_groups, chunk_bounds
from ..naming import CONTACT_TYPES, INTRACRANIAL_TYPES, SCALP_TYPES, electrode_of
from .data_quality import BANDS, BANDS_TOTAL, ChannelSpectra
from ..version import stamp

logger = logging.getLogger('seegma.preprocess.data_quality')

__all__ = ["save_channel_metrics", "save_psd", "save_session_psd", "psd_picks", "PSD_TYPES", "METRIC_FIGURES"]


# ======================================================================
# The measures of the rejection, contact by contact
# ======================================================================

# The panels of the figures of the contacts (save_channel_metrics): the column of
# *_bad_channels.tsv, its label, its scale, and how far from the median of the contacts a kept one
# must be to be named, besides METRIC_OUTLIER_Z - in decades on a log scale (log10(2): twice or half
# the median), in log(1 + rate) for the IEDs, in the measure itself otherwise: in a recording whose
# contacts are all alike the MAD is tiny, and the z alone would name contacts for differences no one
# would look at
METRIC_PANELS = (('noise_x_median', 'HF noise\n(x median)', 'log', np.log10(2)),
                 ('amp_x_median', 'amplitude 1-40 Hz\n(x median)', 'log', np.log10(2)),
                 ('line_x_median', 'line noise\n(x median)', 'log', np.log10(3)),
                 ('slope', '1/f slope', 'linear', 0.3),
                 ('corr_neighbour', 'r with shaft\nneighbour (max)', 'linear', 0.2),
                 ('psd_distance_db', 'PSD shape: distance\nto the median (dB)', 'linear', 2.0),
                 ('ied_per_min', 'IEDs / min', 'symlog', 1.0))
BAND_PANELS = tuple((f'rel_{band}', f'{band} {low}-{high} Hz\n(share of {BANDS_TOTAL[0]}-{BANDS_TOTAL[1]} Hz)',
                     'log', np.log10(1.5)) for band, low, high in BANDS)
# The figures of the contacts: what save_channel_metrics draws for each `kind`
METRIC_FIGURES = ('metrics', 'bands')
# The colour of a rejected contact, by the first word of its reason; any other reason takes the last
REASON_COLORS = {'hf noise': '#2a78d6', 'line noise': '#1baf9f', 'dead': '#eb6834', 'loud': '#b5179e',
                 'flat': '#eda100', 'NaN': '#eda100', 'ied': '#e87ba4'}
REASON_OTHER_COLOR = '#008300'
KEPT_COLOR = '#9a9a9a'
ELECTRODE_SEPARATOR_COLOR = '0.55'   # the vertical line between two shafts
# A contact whose robust z (of the log, on a log panel) is beyond this is named on its panel: it
# differs from the others without being rejected - to look at on the PSD and in the browser. The
# contacts within it are drawn as a band, around their median
METRIC_OUTLIER_Z = 3.5
NORMAL_ZONE_COLOR = '#2a78d6'


def _robust_spread(values, min_distance):
    """(median, spread) of the finite `values`: spread is 1.4826 MAD - the SD of a normal sample - but
    at least `min_distance` / METRIC_OUTLIER_Z, so that median +/- METRIC_OUTLIER_Z spread bounds the
    values that do not stand out; (NaN, NaN) when there is none."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    median = np.median(values)
    return median, max(1.4826 * np.median(np.abs(values - median)), min_distance / METRIC_OUTLIER_Z)


def _on_scale(values, scale):
    """`values` as the axis spaces them: log10 on a log scale, log(1 + x) on a symlog one."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log10(values) if scale == 'log' else np.log1p(values) if scale == 'symlog' else values


def _from_scale(values, scale):
    """The inverse of _on_scale: back to the values of the measure."""
    return 10.0 ** values if scale == 'log' else np.expm1(values) if scale == 'symlog' else values


def _contact_number(ch):
    """The number at the end of a contact name, 0 when there is none."""
    found = re.search(r'(\d+)\s*$', str(ch))
    return int(found.group(1)) if found else 0


def _contacts(table):
    """The sEEG and ECoG contacts of `table`, shaft after shaft and along each by number, and how they are
    drawn: (seeg, names, bad, reasons, word - the first word of the reason -, colors, partly - kept
    but bad in some chunks)."""
    seeg = table[table['type'].isin(CONTACT_TYPES)]
    first = {}
    for ch in seeg.index:
        first.setdefault(electrode_of(ch), len(first))
    seeg = seeg.loc[sorted(seeg.index, key=lambda ch: (first[electrode_of(ch)], _contact_number(ch), ch))]
    names = np.array([str(ch) for ch in seeg.index], dtype=object)
    bad = (seeg['bad'].astype(str) == 'True').to_numpy()
    reasons = (seeg['reason'].astype(str) if 'reason' in seeg.columns
               else pd.Series('', index=seeg.index)).to_numpy(dtype=object)
    word = np.array([r.split(' + ')[0] for r in reasons], dtype=object)
    colors = np.array([REASON_COLORS.get(w, REASON_OTHER_COLOR) if b else KEPT_COLOR
                       for w, b in zip(word, bad)], dtype=object)
    fraction = (pd.to_numeric(seeg['bad_fraction'], errors='coerce').fillna(0).to_numpy()
                if 'bad_fraction' in seeg.columns else np.zeros(len(seeg)))
    return seeg, names, bad, reasons, word, colors, ~bad & (fraction > 0)


def _scatter_contacts(ax, x, y, bad, partly, colors):
    """The points of the contacts on `ax`: kept grey, hollow when bad in some chunks, rejected coloured
    by their reason."""
    m = ~bad & ~partly
    ax.scatter(x[m], y[m], s=16, c=KEPT_COLOR, linewidths=0, zorder=3)
    ax.scatter(x[partly], y[partly], s=16, facecolors='none', edgecolors='0.3', linewidths=0.8, zorder=3)
    ax.scatter(x[bad], y[bad], s=22, c=list(colors[bad]), edgecolors='white', linewidths=0.6, zorder=4)


def _name_contacts(ax, x, y, names, bad, named):
    """The names of the `named` contacts by their point: dark for a rejected one, grey for a kept one."""
    for k in np.flatnonzero(named):
        ax.annotate(names[k], (x[k], y[k]), xytext=(3, 3), textcoords='offset points',
                    fontsize=6, color='0.15' if bad[k] else '0.45', rotation=30)


def _legend(fig, word, bad, zone):
    """The legend below the figure: the points, the median line and the `zone` (its label) of the
    contacts that do not stand out."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Line2D([], [], ls='', marker='o', color=KEPT_COLOR, label='kept'),
               Line2D([], [], ls='', marker='o', mfc='none', mec='0.3', label='kept, bad in some chunks')]
    for w in dict.fromkeys(word[bad]):
        handles.append(Line2D([], [], ls='', marker='o', color=REASON_COLORS.get(w, REASON_OTHER_COLOR),
                              label=f'bad: {w}' if w else 'bad'))
    handles += [Line2D([], [], color=NORMAL_ZONE_COLOR, lw=1, label='median'),
                Patch(facecolor=NORMAL_ZONE_COLOR, alpha=0.15, edgecolor=NORMAL_ZONE_COLOR, ls='--',
                      label=zone)]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), fontsize=8, frameon=False)


def _zone_1d(ax, values, scale, min_distance):
    """The median of `values` (on the scale of the axis: _on_scale) and the band of METRIC_OUTLIER_Z
    robust spreads around it, on `ax`; returns (median, spread)."""
    median, spread = _robust_spread(values, min_distance)
    if np.isfinite(median):
        low, high = _from_scale(np.array([median - METRIC_OUTLIER_Z * spread,
                                          median + METRIC_OUTLIER_Z * spread]), scale)
        ax.axhspan(low, high, color=NORMAL_ZONE_COLOR, alpha=0.08, lw=0, zorder=0)
        ax.axhline(_from_scale(median, scale), color=NORMAL_ZONE_COLOR, lw=0.9, alpha=0.7, zorder=1)
    return median, spread


def _draw_panels(table, panels, thresholds=None):
    """One panel per measure of `panels`, the contacts along the x axis shaft after shaft: the
    figure, or None when there is nothing to draw."""
    import matplotlib.pyplot as plt

    seeg, names, bad, reasons, word, colors, partly = _contacts(table)
    panels = [p for p in panels if p[0] in seeg.columns
              and pd.to_numeric(seeg[p[0]], errors='coerce').notna().any()]
    if seeg.empty or not panels:
        return None
    x = np.arange(len(seeg))
    electrodes = [electrode_of(ch) for ch in seeg.index]
    starts = [k for k in range(len(electrodes)) if k == 0 or electrodes[k] != electrodes[k - 1]]
    bounds = starts + [len(electrodes)]

    fig, axes = plt.subplots(len(panels), 1, sharex=True, squeeze=False, layout='constrained',
                             figsize=(max(11, 0.07 * len(seeg)), 1.9 * len(panels) + 1))
    for ax, (col, label, scale, min_distance) in zip(axes[:, 0], panels):
        y = pd.to_numeric(seeg[col], errors='coerce').to_numpy(float)
        shown = np.isfinite(y) & ((y > 0) if scale == 'log' else True)
        # the shafts apart: a measure compared along one shaft (the neighbours' correlation above
        # all) must not be read across the junction of two
        for k in starts[1:]:
            ax.axvline(k - 0.5, color=ELECTRODE_SEPARATOR_COLOR, lw=0.9, zorder=1)
        # the median of the contacts kept and the band of those that do not stand out (the bad ones
        # left out: a contact marked is not the norm)
        v = _on_scale(np.where(shown, y, np.nan), scale)
        median, spread = _zone_1d(ax, v[~bad], scale, min_distance)
        out = np.abs(np.nan_to_num(v - median)) > METRIC_OUTLIER_Z * spread
        _scatter_contacts(ax, x[shown], y[shown], bad[shown], partly[shown], colors[shown])
        lines = (thresholds or {}).get(col, [])
        for value, what in ([lines] if isinstance(lines, tuple) else lines):     # one line, or several
            ax.axhline(value, color='0.25', lw=1, ls=':' if 'not rejected' in what else '--')
            ax.annotate(what, xy=(1, value), xycoords=('axes fraction', 'data'), xytext=(-2, 2),
                        textcoords='offset points', ha='right', va='bottom', fontsize=7, color='0.25')
        ax.set_yscale(scale, **({'linthresh': 1} if scale == 'symlog' else {}))
        ax.margins(y=0.12)   # room for the names above the highest point
        ax.set_ylabel(label, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis='y', color='0.92', lw=0.6)
        ax.set_axisbelow(True)
        # the names: every bad contact, and the kept ones out of the band
        _name_contacts(ax, x, y, names, bad, shown & (bad | out))
    ax = axes[-1, 0]
    ax.set_xticks([(a + b - 1) / 2 for a, b in zip(bounds[:-1], bounds[1:])],
                  [electrodes[a] for a in bounds[:-1]], fontsize=7, rotation=90)
    ax.set_xlim(-1, len(seeg))
    ax.set_xlabel('contacts, shaft after shaft')
    _legend(fig, word, bad, f'within {METRIC_OUTLIER_Z} robust SD of the median')
    return fig


def _draw_contacts(table, kind, thresholds=None, hide=()):
    """The figure of the contacts `kind` (METRIC_FIGURES), the channels `hide` left out, with its
    title, or None."""
    hidden = table.index.isin(list(hide)) & table['type'].isin(CONTACT_TYPES)
    table = table[~hidden]
    kinds = table.loc[table['type'].isin(CONTACT_TYPES), 'type'].value_counts()
    n = int(kinds.sum())
    if kind == 'metrics':
        drawn = _draw_panels(table, METRIC_PANELS, thresholds)
        title = 'measures of the rejection, median over the chunks'
    elif kind == 'bands':
        drawn = _draw_panels(table, BAND_PANELS)
        title = 'share of each band in the mean PSD over the recording'
    else:
        raise ValueError(f'kind = {kind!r}: expected one of {METRIC_FIGURES}')
    if drawn is not None:
        bad = int((table.loc[table['type'].isin(CONTACT_TYPES), 'bad'].astype(str) == 'True').sum())
        what = ', '.join(f'{k} {t}' for t, k in kinds.items())
        drawn.suptitle(f'{n} contacts ({what})' + (f' ({int(hidden.sum())} bad ones left out)' if hidden.any()
                                                      else '') + (f', {bad} bad' if bad else '')
                       + f' - {title}; named: those out of the blue zone (grey) and the bad (dark)',
                       fontsize=9)
    return drawn


def save_channel_metrics(table, path, thresholds=None, kind='metrics', hide=()):
    """A figure of the sEEG contacts, one point each, to see which differ from the others; `kind`:

      'metrics'  one panel per measure of the rejection (METRIC_PANELS), the contacts along the x axis
                 shaft after shaft (along each by number, the electrodes named below and parted by a
                 vertical line), the median over the chunks on the y axis;
      'bands'    the same for the share of each band in the mean PSD (BAND_PANELS, spectral_shape).

    `table` is that of *_bad_channels.tsv (reject_channels_by_chunk), indexed by channel, with
    `bad` and, when there is one, `reason`; a measure it lacks is left out, and so are the channels
    of `hide` (those the automatic rejection already marked, say). A bad contact is coloured by its
    reason (REASON_COLORS) and named; a kept one is grey, hollow when bad in some chunks (not enough
    to be rejected). The median of the kept contacts is drawn, and the zone of those that do not stand
    out: within METRIC_OUTLIER_Z robust SD (1.4826 MAD, at least a minimum distance: METRIC_PANELS)
    of it, a band on each panel. A kept contact out of it is named. `thresholds`
    ({column: (value, label)}, or a list of them for several lines) draws a horizontal line on a
    panel of 'metrics': dashed for a threshold of the rejection, dotted when the label says 'not
    rejected'.

    A failure never stops the pipeline: the figure is a check, not a product.
    """
    import matplotlib.pyplot as plt

    try:
        fig = _draw_contacts(table, kind, thresholds, hide=hide)
        if fig is None:
            logger.info(f'No sEEG contact measured: no figure of the contacts ({kind})')
            return
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        stamp(fig)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info(f'Figure of the contacts ({kind}) saved in {path}')
    except Exception as e:
        plt.close('all')
        logger.warning(f'Could not save the figure of the contacts ({kind}; {type(e).__name__}: {e})')


# ======================================================================
# The spectrum of the channels kept
# ======================================================================

# Types drawn on the PSD figure (save_psd): the scalp EEG above the intracranial contacts
PSD_TYPES = ('eeg',) + INTRACRANIAL_TYPES


def psd_picks(raw):
    """The channels the PSD figure can draw, bad ones included: the scalp EEG and the intracranial
    contacts - as mne's picks='data' - not the eog / emg / ecg, which the inspection window shows but
    whose spectrum says nothing about the recording quality."""
    return [i for i, t in enumerate(raw.get_channel_types()) if t in PSD_TYPES]


def save_psd(raw, psd_path, spectra=None, spectra_path=None):
    """Save the power spectrum of every data channel EXCEPT the bad ones, as a sanity check.

    Written here, in step03, rather than after the BIDS dataset (where it used to be): the point of
    the figure is to spot the channel whose spectrum stands out from the others - one that should
    have been marked bad and was not - and that has to be seen BEFORE the recording goes to BIDS,
    while the inspection window can still be reopened. The channels already marked bad are left OUT,
    so what remains on the figure is what the analysis will actually use.

    One subplot per channel TYPE (the scalp EEG above the sEEG contacts), and within a subplot one
    COLOUR PER ELECTRODE, taken from the contact names rather than from the contact positions: an
    outlying trace is then read directly as 'this electrode', and no anatomy file is needed - which
    matters in the pipeline, which draws it before the anatomy is used. The legend names each electrode.

    Computed over the WHOLE recording (the experimental blocs only, for a task: what step03 judges),
    so that a channel broken during part of it cannot pass for good because the broken part was not
    looked at. Never in memory at once - a sleep night is 157 channels x 66 million samples, 78 GB:
    the spectra come from `spectra` (ChannelSpectra), gathered while the automatic
    rejection reads the recording chunk by chunk, and the channels it did not read - all of them when
    it did not run - are read here, in chunks sized against the available RAM
    (seegma.chunking.chunk_bounds).
    A mean over hours still dilutes a short failure, a dead stretch above all: the verdict of every
    channel in every chunk (*_bad_channels.tsv) is what says WHEN a channel failed.

    `spectra_path`: where the spectra of the channels kept are also written (.npz, ChannelSpectra.save),
    for the PSD of the whole session (save_session_psd). Not written when the figure fails.
    `psd_path` None: the spectra only, no figure (the pipeline's step03 draws the PSD of the session
    alone, on the channels its decision keeps: it writes the spectra of every channel, none bad).

    A failure never stops the pipeline: the figure is a check, not a product.
    """
    import matplotlib.pyplot as plt

    if spectra_path is not None and os.path.isfile(spectra_path):
        os.remove(spectra_path)   # those of an earlier check, never left beside a figure that failed
    try:
        if spectra is None:
            spectra = ChannelSpectra(raw.info['sfreq'], raw.n_times)
        kept = _psd_of_kept(raw, spectra)
        if kept is None:
            return
        if spectra_path is not None:
            spectra.save(spectra_path, kept[0], kept[1])
        if psd_path is None:
            logger.info(f'Spectra of the {len(kept[0])} channels saved in {spectra_path}', extra={'to_console': False})
            return
        fig = _draw_psd(*kept)
        # The bad channels are counted, not listed: a recording with many of them would push the
        # title off the figure, and their names are written to the bad-channels text file anyway.
        fig.suptitle(f"PSD of the channels kept - {len(raw.info['bads'])} bad channel(s) excluded")
        stamp(fig)
        fig.savefig(psd_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f'PSD of the {len(kept[0])} channels kept (bad channels excluded: '
                    f"{raw.info['bads'] or 'none'}), coloured per electrode, saved in {psd_path}")
    except Exception as e:
        plt.close('all')
        logger.warning(f'Could not compute or save the PSD figure ({type(e).__name__}: {e})')


def save_session_psd(spectra_paths, bads, psd_path, label='session'):
    """Save the power spectrum of every channel of a session EXCEPT `bads` - the channels bad in at
    least one of its runs, left out of all of them - as the PSD figure of a run (save_psd) shows one.

    `spectra_paths`: the spectra of its runs (save_psd's `spectra_path`), added up
    (ChannelSpectra.combine): the mean over the whole session, each run weighing by its length,
    exactly as if its runs had been read one after the other - nothing is read again. The channels
    are those kept in at least one run, minus `bads`. A channel kept in all runs but abnormal over
    the whole session stands out here; one abnormal in a run only is already in `bads`.

    Returns True when the figure is saved. A failure never stops the pipeline (a check, not a product).
    """
    import matplotlib.pyplot as plt

    try:
        spectra, types = ChannelSpectra.combine(spectra_paths)
        if spectra is None:
            logger.warning('No spectrum of any run: no PSD of the session')
            return False
        bads = set(bads)
        ch_names = [ch for ch in types if ch not in bads]
        if not ch_names:
            logger.warning('No channel left to draw the PSD of the session')
            return False
        ch_types = [types[ch] for ch in ch_names]
        freqs, psds = spectra.get(ch_names)
        fig = _draw_psd(ch_names, ch_types, freqs, 10 * np.log10(np.maximum(psds, 1e-30)))
        fig.suptitle(f'PSD of the {label} ({len(spectra_paths)} run(s)) - {len(bads)} channel(s) bad '
                     f'for the session excluded')
        stamp(fig)
        fig.savefig(psd_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f'PSD of the {label}, over its {len(spectra_paths)} run(s), of the {len(ch_names)} '
                    f'channels kept, saved in {psd_path}')
        return True
    except Exception as e:
        plt.close('all')
        logger.warning(f'Could not compute or save the PSD of the {label} ({type(e).__name__}: {e})')
        return False


def _psd_of_kept(raw, spectra=None):
    """(ch_names, ch_types, freqs, psds_db) of the data channels of `raw` minus its bad ones, or None
    when none is left. The spectra are taken from `spectra` (ChannelSpectra), which is fed here with
    the channels it lacks."""
    types = raw.get_channel_types()
    idx = [i for i in psd_picks(raw) if raw.ch_names[i] not in raw.info['bads']]
    if not idx:
        logger.warning('No data channel left to draw the PSD of')
        return None
    ch_names = [raw.ch_names[i] for i in idx]
    ch_types = [types[i] for i in idx]
    sfreq = raw.info['sfreq']
    if spectra is None:
        spectra = ChannelSpectra(sfreq, raw.n_times)
    elif spectra.error:
        logger.warning(f'The spectra gathered during the automatic rejection were lost '
                       f'({spectra.error}): the recording is read again for the PSD')
        spectra.error = None   # add() emptied it: gathered again from nothing
    missing = spectra.missing(ch_names)
    if missing:
        picks = [raw.ch_names.index(ch) for ch in missing]
        chunks = chunk_bounds(raw.n_times, sfreq, None, n_channels=len(picks))
        logger.info(f'PSD of {len(missing)} channel(s) the automatic rejection did not read: the '
                    f'recording read in {len(chunks)} chunk(s)')
        for chunk in chunks:
            data = raw.get_data(picks=picks, start=chunk.start, stop=chunk.stop)
            spectra.add(missing, data)
            del data
        if spectra.error:
            raise RuntimeError(spectra.error)
    freqs, psds = spectra.get(ch_names)
    logger.info(f'PSD averaged over the whole recording ({raw.n_times / sfreq:.0f}s, '
                f'{len(ch_names)} channels)', extra={'to_console': False})
    # dB, as mne's own PSD plot shows it. The floor keeps a flat (all-zero) channel from taking
    # the whole axis down to -inf and flattening every other trace.
    return ch_names, ch_types, freqs, 10 * np.log10(np.maximum(psds, 1e-30))


def _draw_psd(ch_names, ch_types, freqs, psds_db):
    """The PSD figure: one axes per channel type (the scalp EEG above the contacts), one colour per
    electrode."""
    import matplotlib.pyplot as plt

    # One axes per type, the scalp EEG first (above), then the intracranial contacts
    types_present = [t for t in PSD_TYPES if t in ch_types]
    # constrained layout rather than tight_layout: it is applied when the figure is drawn, and
    # leaves room for the per-electrode legend placed outside the axes.
    fig, axes = plt.subplots(len(types_present), 1, figsize=(11, 4 * len(types_present)),
                             squeeze=False, layout='constrained')
    for ax, ch_type in zip(axes[:, 0], types_present):
        idx = [i for i, t in enumerate(ch_types) if t == ch_type]
        electrodes = sorted({electrode_of(ch_names[i], ch_type) for i in idx})
        cmap = plt.get_cmap('tab20' if len(electrodes) <= 20 else 'turbo')
        colors = {e: cmap(k % 20 if len(electrodes) <= 20 else k / max(1, len(electrodes) - 1))
                  for k, e in enumerate(electrodes)}
        drawn = set()
        for i in idx:
            electrode = electrode_of(ch_names[i], ch_type)
            # one legend entry per electrode, not per contact
            ax.plot(freqs, psds_db[i], color=colors[electrode], linewidth=0.7,
                    label=electrode if electrode not in drawn else None)
            drawn.add(electrode)
        grouped = '' if ch_type in SCALP_TYPES else f', {len(electrodes)} electrodes'
        ax.set(title=f'{ch_type} - {len(idx)} channels{grouped}',
               xlabel='Frequency (Hz)', ylabel='Power (dB)')
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize='small',
                  ncol=max(1, len(electrodes) // 25 + 1),
                  title='channel' if ch_type in SCALP_TYPES else 'electrode')
    return fig
