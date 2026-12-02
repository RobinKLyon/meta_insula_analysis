"""
The quality of a recording's channels, judged over the WHOLE recording chunk by chunk: which are
broken, and the spectrum of those kept.

    reject_channels_by_chunk  the pipeline's step03 rejection: pyprep's high-frequency noisiness and
                              flat / NaN / dead / loud / line-noise contacts against the median of
                              their type, a contact rejected when bad in more than a share of the
                              chunks; the scalp EEG / EOG each on its own (flat, saturated, dead,
                              loud; an EEG's trace too thick or its bursts, window of 5 s by window of
                              5 s; an EOG's slow amplitude or noise, chunk by chunk), rejected when bad
                              over more than a share of the recording; settings in a ChunkRejectConfig
    eeg_window_measures       what a scalp EEG is judged on in each window of 5 s: its amplitude,
                              its thickness, its share of samples held, its amplitude against the
                              other EEG
    ChannelSpectra            the Welch PSD of each channel over the whole recording, fed by that
                              same reading, for save_psd, the figure of the channels kept
    inspect_channels          the channels in mne's browser, to mark the bad ones by hand (the
                              mne-qt browser where Qt runs: pip install seegma[gui])
    window_metrics            amplitude, line-noise ratio and 1/f slope of one window
    shaft_neighbours          the contacts next to each other on one shaft
    spectral_shape            the share of each band, the distance to the median spectrum and the
                              1/f fit of each contact's mean PSD
    save_channel_metrics      the measures of the rejection, contact by contact along the shafts
                              ('metrics'), and the share of each band ('bands'), to see the
                              contacts that differ

The figures (save_channel_metrics, save_psd) are in data_quality_figures.py and the browser
(inspect_channels) in data_quality_inspect.py; all are imported from here.

Not the only channel rejection of seegma: seegma.preprocess.channels holds another
(detect_bad_channels: robust z over windows; its hf_noise_channels: pyprep over windows), for arrays
outside the pipeline. The two have not been compared on recordings whose bad contacts are known.

Provenance: preprocessing/functions/channel_quality.py (reject_channels and its helpers,
ChannelSpectra, _window_metrics) and bids.py (_save_psd, _psd_picks, channels_visual_inspection - now inspect_channels, which returns the
marks instead of writing the pipeline's bad-channels file), by Flore Boscher. What changed
on the way: no log_path (the ``seegma.preprocess.data_quality`` logger); the cfg fields are those
of ChunkRejectConfig, of the same names, so the log names them config.<field>; reject_eog is
checked by check_reject_eog, and the required fields are refused when None (they were when absent from
cfg); _channel_groups is seegma.chunking.channel_groups, _hhmm seegma.log.hhmm; matplotlib
is imported where the figure is drawn. What stayed in the pipeline: check_data_quality (step03's sequence, its files
and dialogs).
"""
import logging
import os
import re
import warnings
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import welch

import mne

from ..chunking import channel_groups, chunk_bounds
from ..log import hhmm
from ..naming import CONTACT_TYPES, electrode_of

try:
    # pyprep's own pieces of NoisyChannels.find_bad_by_hfnoise, so that the noise criterion of
    # reject_channels_by_chunk is pyprep's, computed channel group by channel group (_contact_noise)
    from pyprep.removeTrend import removeTrend
    from pyprep.utils import _filter_design, _mad
except ImportError:
    removeTrend = None

__all__ = ["reject_channels_by_chunk", "ChunkRejectConfig", "check_reject_eog", "ChannelSpectra",
           "window_metrics", "psd_picks", "save_psd", "save_session_psd", "REJECT_FIELDS", "SCALP_REJECT_FIELDS",
           "EEG_REJECT_FIELDS",
           "SCALP_REJECT_TYPES", "SCALP_TABLE_COLUMNS", "PSD_TYPES",
           "inspect_channels", "add_quality_panel", "shaft_neighbours", "save_channel_metrics",
           "spectral_shape", "METRIC_FIGURES", "eeg_window_measures", "held_samples", "EEG_WINDOW_SEC"]

logger = logging.getLogger(__name__)

WINDOW_SEC = 10           # length of each window
WELCH_SEC = 4             # Welch segment: 0.25 Hz resolution, enough to isolate the line frequency
AMPLITUDE_BAND = 1.0      # Hz: the amplitude is taken above it, so a slow drift does not make it


def window_metrics(data, sfreq, line_freq, fit_range, lowpass=None):
    """Amplitude, line-noise ratio and 1/f slope of every channel of one window.

    `lowpass` (Hz) leaves the power above it out of the amplitude: the amplitude of the signal
    low-passed at that frequency, without a filtering pass (and so without its edge effects on a
    window of a few seconds). The PSD is Welch's, segments of WELCH_SEC; the amplitude is taken above
    AMPLITUDE_BAND; the line ratio is the power at line_freq over that 3-8 Hz around it; the slope is
    fitted over `fit_range` (Hz), the line frequency and its harmonics left out.

    >>> import numpy as np
    >>> from seegma.preprocess.data_quality import window_metrics
    >>> t = np.arange(5000) / 500.0
    >>> data = np.vstack([np.random.default_rng(0).standard_normal(5000),
    ...                   np.random.default_rng(1).standard_normal(5000) + 5 * np.sin(2 * np.pi * 50 * t)])
    >>> amplitude, line_ratio, slope = window_metrics(data, 500.0, 50.0, (2, 40))
    >>> bool(line_ratio[1] > 100 * line_ratio[0]), bool(abs(slope[0]) < 0.5)
    (True, True)
    """
    nperseg = int(min(data.shape[1], round(WELCH_SEC * sfreq)))
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
    df = freqs[1] - freqs[0]
    nyquist = sfreq / 2

    # amplitude of the band-limited signal, from the spectrum itself: no filtering pass needed,
    # and the slow drift below AMPLITUDE_BAND does not count
    top = 0.9 * nyquist if lowpass is None else min(lowpass, 0.9 * nyquist)
    band = (freqs >= AMPLITUDE_BAND) & (freqs <= top)
    amplitude = np.sqrt(psd[:, band].sum(axis=1) * df)

    def mean_power(lo, hi):
        m = (freqs >= lo) & (freqs <= hi)
        return psd[:, m].mean(axis=1) if m.any() else np.full(len(psd), np.nan)

    if line_freq + 8 < nyquist:
        at_line = mean_power(line_freq - 1, line_freq + 1)
        around = 0.5 * (mean_power(line_freq - 8, line_freq - 3) + mean_power(line_freq + 3, line_freq + 8))
        with np.errstate(divide='ignore', invalid='ignore'):
            line_ratio = np.where(around > 0, at_line / around, np.nan)
    else:
        line_ratio = np.full(len(psd), np.nan)

    # 1/f slope, the line frequency and its harmonics left out of the fit
    low, high = fit_range
    fit = (freqs >= low) & (freqs <= min(high, 0.9 * nyquist))
    for k in range(1, int(high // line_freq) + 1):
        fit &= np.abs(freqs - k * line_freq) > 2
    if fit.sum() >= 3:
        x = np.log10(freqs[fit])
        y = np.log10(np.maximum(psd[:, fit], np.finfo(float).tiny))
        slope = np.polyfit(x, y.T, 1)[0]
    else:
        slope = np.full(len(psd), np.nan)
    return amplitude, line_ratio, slope


# The automatic rejection of step03 judges the WHOLE recording, chunk by chunk: a channel can degrade
# (or recover) during a night, which windows sampled here and there could miss. Each chunk is judged on
# its own, and a channel is rejected when it is bad in more than config.bad_chunk_fraction of them.
# The chunk duration is the time resolution of that verdict: it is the SAME for every recording
# (config.bad_chunk_sec, this by default), never adapted to the machine. A recording shorter than about
# one chunk is judged in one piece.
REJECT_CHUNK_SEC = 300

# Memory: what depends on the machine is only HOW MANY channels are processed at once, which leaves the
# verdict unchanged (the noisiness of a contact depends on that contact alone, see _contact_noise).
REJECT_MEMORY_FRACTION = 0.5  # share of the available RAM one channel group may occupy (chunking.channel_groups)
REJECT_COPIES = 7             # copies of a group's signal held at once (read, notched, filtered,
                              # difference, the MAD's temporaries)
HF_NOISE_MIN_SFREQ = 100      # Hz: pyprep computes no high-frequency noise at or below it
# Hz: the rate of the recordings config.thresh_noise_scalp was set on (the copies of step01 of
# sleep_Grenoble and sleep_UAB, both with cfg.down_freq = 512). The noisiness compares the signal above
# about 47 Hz with that below, and the part above runs up to the Nyquist frequency: the same signal
# reads higher at a higher rate (a 1/f signal: 0.55 at 512 Hz, 0.66 at 1024, 0.77 at 2048). The
# contacts are judged against their own median, which the rate moves with them; the EOG against this
# absolute threshold, which it does not
NOISE_SCALP_SFREQ = 512


class ChannelSpectra:
    """The Welch PSD of each channel averaged over the WHOLE recording, accumulated chunk by chunk.

    Fed by what already goes through the recording - reject_channels_by_chunk, chunk by chunk - so that the PSD
    figure of step03 (bids._save_psd) costs no second reading of the file: it reads only the channels
    nothing fed. Each chunk is cut into blocks of about WINDOW_SEC, so that welch's working copies stay
    small whatever the chunk, and a block's spectrum (Welch segments of WELCH_SEC) weighs by its length.

    Never raises: a failure is kept in `error` and what was accumulated is dropped, because the figure
    is a check and must not stop the rejection that feeds it.
    """

    def __init__(self, sfreq, n_times):
        self.sfreq = sfreq
        self.nperseg = int(max(1, min(round(WELCH_SEC * sfreq), n_times)))
        self.freqs, self.error = None, None
        self._sum, self._weight = {}, {}

    def add(self, names, data):
        """Add the samples `data` (n_channels x n_samples) of the channels `names`."""
        if self.error is not None:
            return
        try:
            for block in chunk_bounds(data.shape[1], self.sfreq, WINDOW_SEC, equal_sizes=True):
                n = block.stop - block.start
                if n < self.nperseg:      # a few samples at most: too short for one Welch segment
                    continue
                self.freqs, psd = welch(data[:, block.start:block.stop], fs=self.sfreq,
                                        nperseg=self.nperseg, axis=-1)
                for name, p in zip(names, psd):
                    self._sum[name] = self._sum.get(name, 0) + n * p
                    self._weight[name] = self._weight.get(name, 0) + n
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'
            self._sum, self._weight = {}, {}

    def missing(self, names):
        """Those of `names` with no spectrum yet."""
        return [ch for ch in names if ch not in self._sum]

    def get(self, names):
        """(freqs, psds): the mean PSD of each of `names`, in V^2/Hz, one row per channel."""
        return self.freqs, np.array([self._sum[ch] / self._weight[ch] for ch in names])

    def save(self, path, names, types):
        """Write the spectra of `names` (their channel `types` beside) to `path` (.npz): the SUMS and
        their weights, not the means, so that the spectra of several recordings add up exactly to
        what one ChannelSpectra fed with all of them would hold (ChannelSpectra.combine)."""
        np.savez(path, names=np.array(names, dtype=str), types=np.array(types, dtype=str),
                 sums=np.array([self._sum[ch] for ch in names]),
                 weights=np.array([self._weight[ch] for ch in names], dtype=float),
                 freqs=self.freqs, sfreq=self.sfreq, nperseg=self.nperseg)

    @classmethod
    def combine(cls, paths):
        """(spectra, types): the spectra written to `paths` (ChannelSpectra.save) added up, one
        ChannelSpectra; `types` {channel: type}. A channel missing from some of them weighs by the
        recordings it is in. Raises ValueError when they were not computed at the same frequencies
        (another sampling rate): their spectra cannot be added."""
        spectra, types = None, {}
        for path in paths:
            with np.load(path) as f:
                if spectra is None:
                    spectra = cls(float(f['sfreq']), int(f['nperseg']))
                    spectra.freqs = f['freqs']
                elif len(f['freqs']) != len(spectra.freqs) or not np.allclose(f['freqs'], spectra.freqs):
                    raise ValueError(f'{os.path.basename(path)}: spectra at other frequencies (sampling '
                                     f"rate {float(f['sfreq']):g} Hz, not {spectra.sfreq:g} Hz)")
                for name, ch_type, s, w in zip(f['names'], f['types'], f['sums'], f['weights']):
                    name = str(name)
                    spectra._sum[name] = spectra._sum.get(name, 0) + s
                    spectra._weight[name] = spectra._weight.get(name, 0) + float(w)
                    types[name] = str(ch_type)
        return spectra, types


# The cfg fields the rejection needs, and those the scalp channels add (config.reject_eeg / config.reject_eog).
# They have no neutral value, so none is guessed: a rejection asked for without them is refused.
REJECT_FIELDS = {'thresh_noise_ratio': "pyprep's high-frequency noisiness, in times the median of the "
                                       "contacts, from which a contact is bad (e.g. 3)",
                 'thresh_dead_ratio': 'amplitude, in times the median of the contacts, below which a '
                                      'contact is dead (e.g. 0.1)',
                 'bad_chunk_fraction': 'share of the chunks a contact must be bad in to be rejected'}
SCALP_REJECT_FIELDS = {
    'scalp_bad_fraction': 'share of the recording (of a run, of a session) a scalp channel must be bad '
                          'over to be rejected (e.g. 0.2)',
    'thresh_flat': 'amplitude (uV, 1-40 Hz) below which a scalp channel is flat (e.g. 0.5)',
    'thresh_clip_scalp': 'share of the samples (of a window of 5 s for an EEG, of a chunk for an EOG) '
                         'held at one value for 50 ms or more above which a scalp channel is saturated '
                         '(e.g. 0.05)',
    'thresh_dead_scalp': 'amplitude (1-40 Hz), in times the median of the scalp channels over the '
                         'recording, below which a scalp channel is dead (e.g. 0.1)',
    'thresh_loud_scalp': 'amplitude (1-40 Hz), in times the median of the scalp channels over the '
                         'recording, from which a scalp channel is too loud (e.g. 10)',
    'thresh_loud_scalp_uv': 'amplitude (uV, 1-40 Hz) from which a scalp channel is too loud whatever the '
                            'others (e.g. 500)',
    'thresh_slow_scalp': 'amplitude (uV, 0.3-5 Hz) above which a scalp channel is bad (e.g. 1200)',
    'thresh_noise_scalp': "pyprep's high-frequency noisiness above which an EOG is bad (e.g. 1)",
}
# Those the scalp EEG adds (config.reject_eeg): its trace too thick, its bursts (eeg_window_measures)
EEG_REJECT_FIELDS = {
    'thresh_thick_eeg': 'amplitude (uV) of 45-200 Hz, the mains included, above which a window of 5 s of '
                        'a scalp EEG is bad (e.g. 30)',
    'burst_ratio_eeg': 'how many times the median of the EEG a window of 5 s of one of them must be to be '
                       'a burst (e.g. 3)',
}
# The scalp types judged, each with its cfg flag (config.reject_eeg, config.reject_eog): every scalp channel
# is judged ON ITS OWN - the EEG window by window (_eeg_verdicts), the EOG chunk by chunk (_scalp_verdicts)
SCALP_REJECT_TYPES = ('eeg', 'eog')
# Saturated: a signal held at one value (the copy of step01 is quantised to 16 bits: exactly the same
# value) for at least this long. An amplifier saturated, or a signal beyond the range of the recording,
# stays at its limit for as long as it is there - seconds -, a recorded signal never for 50 ms. Its limit
# itself is not looked for: the resampling of step01 leaves a few samples beyond it, which the extremes of
# the recording then are (sleep_Grenoble: a plateau at 3200 uV, extremes at 3226 and -3414 uV)
STUCK_MIN_SEC = 0.05
# The slow amplitude of a scalp channel: the RMS of SCALP_SLOW_BAND, a median over windows of
# SCALP_SLOW_WINDOW_SEC (the eye movements, the slow waves, and what an electrode coming loose or sweat
# adds there)
SCALP_SLOW_BAND = (0.3, 5.0)   # Hz
SCALP_SLOW_WINDOW_SEC = 30
# The columns of the .tsv the scalp channels fill and their decimals: the median over the chunks, but
# for an EEG the thickness, the median over its windows, and `eeg_burst`, the share of its windows with
# a burst
SCALP_TABLE_COLUMNS = {'scalp_amp_uv': 1, 'scalp_amp_x': 2, 'scalp_slow_uv': 1, 'scalp_noise': 3,
                       'eeg_thick_uv': 1, 'eeg_burst': 3}
# Measured on the contacts for the log and the .tsv:
#   line ratio  power at config.line_freq over that of the neighbouring bands, over the median of the
#               channels of the same type in the chunk. Relative: the reference brings the same line
#               noise to every contact, one far above the others has an abnormal impedance. A contact
#               is rejected on it from config.thresh_line_ratio (None: not judged), the EEG never.
#   1/f slope   of log(PSD) against log(frequency) over CONTACT_FIT_RANGE, the line frequency and its
#               harmonics left out. Absolute: a brain signal decays, amplifier noise is flat (near 0).
#               Nothing is rejected on it until it is calibrated on recordings whose bad contacts are
#               known.
CONTACT_FIT_RANGE = (2, 40)  # Hz
CONTACT_AMPLITUDE_LOWPASS = 40  # Hz: the amplitude of the dead-contact criterion, from AMPLITUDE_BAND to
                                # here - below any line frequency, which a dead input still picks up
LINE_X_MEDIAN_SHOWN = 10     # the log lists the channels at least this many times the median line ratio
SLOPE_SHOWN = -0.5           # and those whose slope is above this: flatter than a brain signal
# The bands of spectral_shape, and the range their share of the power is taken of (Hz); the decimals
# of its measures in the .tsv
BANDS = (('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 40))
BANDS_TOTAL = (1, 40)
SHAPE_DECIMALS = {**{f'rel_{band}': 4 for band, _, _ in BANDS},
                  'psd_distance_db': 2, 'psd_slope': 2, 'psd_offset': 3}
# The correlation of each contact with its neighbours on the shaft (shaft_neighbours), for the .tsv and
# the figure only, nothing rejected on it: the highest of its two, over the chunk, in NEIGHBOUR_BAND.
# Two neighbours see much the same brain and the same reference: a contact uncorrelated with both is
# no longer recording it (broken wire), one at ~1 with a neighbour is bridged to it.
NEIGHBOUR_BAND = (1.0, 30.0)  # Hz: well below the line frequency (it leaks through the filter's
                              # slope), above the drift


@dataclass
class ChunkRejectConfig:
    """The settings of reject_channels_by_chunk, named after the pipeline's cfg fields (what each means:
    REJECT_FIELDS, SCALP_REJECT_FIELDS, EEG_REJECT_FIELDS). The thresholds have no neutral value: those
    a rejection needs are refused when left None, never guessed. LFfilt_eog and LFfilt_eog_bipolar
    judge nothing: the low-passes of the EOG shown at the visual inspection (inspect_channels).

    >>> from seegma.preprocess.data_quality import ChunkRejectConfig
    >>> ChunkRejectConfig.from_settings({'line_freq': 50, 'thresh_noise_ratio': 3, 'task': 'x'}).thresh_noise_ratio
    3
    """
    line_freq: float = None
    reject_eeg: bool = False
    reject_eog: bool = False              # True / False (check_reject_eog)
    bad_chunk_sec: float = None           # None: REJECT_CHUNK_SEC
    thresh_noise_ratio: float = None
    thresh_dead_ratio: float = None
    thresh_loud_ratio: float = None       # None: no contact is rejected for being too loud
    thresh_line_ratio: float = None       # None: no contact is rejected for its line noise
    bad_chunk_fraction: float = None
    scalp_bad_fraction: float = None
    thresh_flat: float = None
    thresh_clip_scalp: float = None
    thresh_dead_scalp: float = None
    thresh_loud_scalp: float = None
    thresh_loud_scalp_uv: float = None
    thresh_slow_scalp: float = None
    thresh_noise_scalp: float = None
    thresh_thick_eeg: float = None
    burst_ratio_eeg: float = None
    LFfilt_eog: float = None
    LFfilt_eog_bipolar: float = None

    @classmethod
    def from_settings(cls, settings):
        """From a mapping holding the fields by name, among others (the pipeline passes vars(cfg))."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(settings).items() if k in names})


def _require(config, needed, why):
    """Refuse a rejection whose `config` leaves one of the `needed` fields ({name: what}) None."""
    missing = {k: v for k, v in needed.items() if getattr(config, k, None) is None}
    if missing:
        listed = '\n'.join(f'    {k} = ...   # {v}' for k, v in missing.items())
        logger.error(f'{why} but the settings lack {list(missing)}')
        raise ValueError(f'{why} needs these values (in the pipeline, in cfg.py; they have no neutral '
                         f'value, none is guessed):\n{listed}')


def check_reject_eog(reject_eog):
    """`reject_eog` (cfg.reject_eog in the pipeline), checked: True (the EOG are judged, each on its
    own) or False.

    >>> from seegma.preprocess.data_quality import check_reject_eog
    >>> check_reject_eog(False), check_reject_eog(True)
    (False, True)
    """
    if isinstance(reject_eog, bool):
        return reject_eog
    logger.error(f'reject_eog = {reject_eog!r}')
    old = (" The modes 'monopolar' and 'bipolar' are gone: every EOG is judged on its own, and the "
           "two are no longer judged as a pair (step05_A reads their difference when both are kept, "
           "else the one left). Write reject_eog = True."
           if reject_eog in ('monopolar', 'bipolar') else '')
    raise ValueError(f'reject_eog = {reject_eog!r}: expected True (the EOG are judged, each on its own) '
                     f'or False.{old}')


def _contact_noise(data, sfreq, line_freq):
    """pyprep's per-channel measures, for the channels of one channel group of one chunk.

    Returns (nan, flat, noisiness): the channels holding a NaN, the flat ones, and the noisiness of
    each - the MAD of its part above about 47 Hz over the MAD of its part below (pyprep's low-pass keeps
    what is under 45 Hz and removes what is over 50 Hz, its cut-offs being fractions of Nyquist) - NaN for a NaN or flat
    channel, which pyprep leaves out of the z. These are the steps of NoisyChannels (detrending, then
    find_bad_by_nan_flat, then find_bad_by_hfnoise up to its z-score), with pyprep's own functions,
    applied channel by channel: none of them looks at another channel, so a group gives exactly what
    the whole montage would. The comparison with the other contacts is left to the caller.
    `data` is modified in place (detrended).

    Before the noisiness, `line_freq` and its harmonics below Nyquist are notched (as step05_B
    notches them, cleaning.notch_line_noise), as the PREP pipeline removes the line noise before
    NoisyChannels: otherwise the noisiness measures the line and its harmonics, which lie in its
    high-frequency part. On a recording quiet above 100 Hz (about 1 uV), a
    harmonic of 1 uV on one contact and 0.5 on the median doubles its noisiness: on sub-08 of
    sleep_Grenoble (run 01) 18 healthy contacts reached 3 times the median by the 100 Hz harmonic
    alone (rank correlation 0.86 with it, 0.17 with the power at 105-250 Hz), none once notched.
    """
    with mne.utils.use_log_level('ERROR'):     # mne would describe its filter at every chunk
        data = removeTrend(data, sfreq, copy=False)
    nan = np.isnan(np.sum(data, axis=1))
    flat = (_mad(data, axis=1) < 1e-15) | (np.std(data, axis=1) < 1e-15)   # pyprep's flat_threshold
    noisiness = np.full(len(data), np.nan)
    usable = ~(nan | flat)
    if sfreq > HF_NOISE_MIN_SFREQ and usable.any():
        clean = data[usable]
        harmonics = np.arange(line_freq, sfreq / 2, line_freq)
        if len(harmonics):
            clean = mne.filter.notch_filter(clean, sfreq, harmonics, verbose='ERROR')
        lowpass = _filter_design(N_order=100, amp=np.array([1, 1, 0, 0]),
                                 freq=np.array([0, 90 / sfreq, 100 / sfreq, 1]))
        filtered = signal.filtfilt(lowpass, 1, clean, axis=1)
        noisiness[usable] = _mad(clean - filtered, axis=1) / _mad(filtered, axis=1)
    return nan, flat, noisiness


def held_samples(data, sfreq):
    """Which samples of each channel of `data` (n_channels x n_samples) are held at one value for
    STUCK_MIN_SEC or more: those of a saturated amplifier (boolean, same shape). NaN is never held.

    >>> import numpy as np
    >>> from seegma.preprocess.data_quality import held_samples
    >>> x = np.sin(np.arange(1000) / 10.0)
    >>> x[200:300] = 1.0                                  # 100 samples at its limit
    >>> held = held_samples(x[None], 1000.0)               # 50 samples at 1000 Hz
    >>> int(held.sum()), bool(held[0, 200:300].all())
    (100, True)
    """
    data = np.asarray(data)
    min_run = max(2, int(round(STUCK_MIN_SEC * sfreq)))
    held = np.zeros(data.shape, bool)
    for c, x in enumerate(data):
        same = np.r_[False, x[1:] == x[:-1]]              # equal to the sample before
        edges = np.flatnonzero(np.diff(np.r_[0, same.astype(np.int8), 0]))
        starts, stops = edges[::2] - 1, edges[1::2]       # each stretch [start, stop) at one value
        long = stops - starts >= min_run
        delta = np.zeros(len(x) + 1, int)
        np.add.at(delta, starts[long], 1)
        np.add.at(delta, stops[long], -1)
        held[c] = np.cumsum(delta[:-1]) > 0
    return held


def _contact_spectrum(data, sfreq, line_freq):
    """The amplitude (from AMPLITUDE_BAND to CONTACT_AMPLITUDE_LOWPASS), line ratio and 1/f slope (see
    CONTACT_FIT_RANGE) of each channel of one chunk, as a median over its WINDOW_SEC windows. NaN for
    a channel holding a NaN."""
    amp, line, slope = (np.full(len(data), np.nan) for _ in range(3))
    ok = np.isfinite(data).all(axis=1)
    if ok.any():
        win = max(1, int(sfreq * WINDOW_SEC))
        amp_w, line_w, slope_w = [], [], []
        for start in range(0, max(1, data.shape[1] - win + 1), win):
            a, line_ratio, s = window_metrics(data[ok, start:start + win], sfreq,
                                               float(line_freq), CONTACT_FIT_RANGE,
                                               lowpass=CONTACT_AMPLITUDE_LOWPASS)
            amp_w.append(a)
            line_w.append(line_ratio)
            slope_w.append(s)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # line ratio unmeasurable at this rate
            amp[ok] = np.nanmedian(amp_w, axis=0)
            line[ok] = np.nanmedian(line_w, axis=0)
            slope[ok] = np.nanmedian(slope_w, axis=0)
    return amp, line, slope


def shaft_neighbours(names):
    """[(i, j)]: the indices in `names` of the contacts next to each other on one shaft - the same
    electrode (seegma.naming.electrode_of), numbers one apart - shaft after shaft, along each.

    >>> from seegma.preprocess.data_quality import shaft_neighbours
    >>> shaft_neighbours(['A01', 'A02', 'B1', 'A03', 'A05', 'B2'])
    [(0, 1), (1, 3), (2, 5)]
    """
    by_electrode = {}
    for i, ch in enumerate(names):
        number = re.search(r'(\d+)\s*$', str(ch))
        if number:
            by_electrode.setdefault(electrode_of(ch), []).append((int(number.group(1)), i))
    pairs = []
    for numbered in by_electrode.values():
        numbered.sort()
        pairs += [(i, j) for (n1, i), (n2, j) in zip(numbered, numbered[1:]) if n2 - n1 == 1]
    return pairs


def _neighbour_correlation(data, sfreq, pairs):
    """The highest correlation of each row of `data` (one chunk) with its shaft neighbours (`pairs`
    of rows, shaft after shaft as shaft_neighbours gives them), in NEIGHBOUR_BAND: NaN for a row
    with no neighbour, or holding a NaN or a constant signal. Two filtered rows at most are held at
    once: each pair shares a contact with the next along the shaft."""
    best = np.full(len(data), np.nan)
    if not pairs:
        return best
    sos = signal.butter(4, (NEIGHBOUR_BAND[0], min(NEIGHBOUR_BAND[1], 0.4 * sfreq)), 'bandpass',
                        fs=sfreq, output='sos')
    filtered = {}
    for a, b in pairs:
        for r in (a, b):
            if r not in filtered:
                x = data[r]
                y = signal.sosfiltfilt(sos, x - x.mean()) if np.isfinite(x).all() else None
                filtered[r] = y if y is not None and np.std(y) > 0 else None
        if filtered[a] is not None and filtered[b] is not None:
            r_ab = np.corrcoef(filtered[a], filtered[b])[0, 1]
            best[a], best[b] = np.fmax(best[a], r_ab), np.fmax(best[b], r_ab)
        filtered = {b: filtered[b]}
    return best


def spectral_shape(freqs, psds, line_freq):
    """The shape of the mean spectrum of each channel (`psds`, one row per channel, V^2/Hz, at
    `freqs`), compared with the others: a DataFrame, one row per channel, of

      rel_<band>       the power in each of BANDS over that from BANDS_TOTAL[0] to BANDS_TOTAL[1] Hz:
                       the share of each band, whatever the amplitude of the contact;
      psd_distance_db  how far its spectrum is from the median spectrum of the channels, in dB: the
                       RMS of their difference over CONTACT_FIT_RANGE, the line frequency and its
                       harmonics left out, once its mean is removed - the shape, not the level;
      psd_slope        the 1/f slope of log(PSD) against log(frequency) over that same range;
      psd_offset       the intercept of that fit (log10 of the power at 1 Hz), minus the median of
                       the channels: decades above (+) or below (-) them.

    NaN for a channel with no power. Nothing is rejected on them: they are drawn
    (save_channel_metrics), to see the contacts whose spectrum differs from the others.

    >>> import numpy as np
    >>> from seegma.preprocess.data_quality import spectral_shape
    >>> freqs = np.arange(0, 100, 0.25)
    >>> brain = 1 / np.maximum(freqs, 0.25) ** 2
    >>> shape = spectral_shape(freqs, np.vstack([brain, 2 * brain, brain, np.ones_like(freqs)]), 50.0)
    >>> shape['psd_distance_db'].round(1).tolist(), shape['psd_slope'].round(1).tolist()
    ([0.0, 0.0, 0.0, 6.2], [-2.0, -2.0, -2.0, 0.0])
    """
    freqs = np.asarray(freqs, float)
    psds = np.atleast_2d(np.asarray(psds, float))
    total = psds[:, (freqs >= BANDS_TOTAL[0]) & (freqs < BANDS_TOTAL[1])].sum(axis=1)
    ok = np.isfinite(total) & (total > 0)
    out = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        for band, low, high in BANDS:
            power = psds[:, (freqs >= low) & (freqs < high)].sum(axis=1)
            out[f'rel_{band}'] = np.where(ok, power / total, np.nan)
    fit = (freqs >= CONTACT_FIT_RANGE[0]) & (freqs <= CONTACT_FIT_RANGE[1])
    for k in range(1, int(CONTACT_FIT_RANGE[1] // line_freq) + 1):
        fit &= np.abs(freqs - k * line_freq) > 2
    slope, offset, distance = (np.full(len(psds), np.nan) for _ in range(3))
    if ok.any() and fit.sum() >= 3:
        log_psd = np.log10(np.maximum(psds[ok][:, fit], np.finfo(float).tiny))
        slope[ok], intercept = np.polyfit(np.log10(freqs[fit]), log_psd.T, 1)
        offset[ok] = intercept - np.median(intercept)
        difference = 10 * (log_psd - np.median(log_psd, axis=0))
        difference -= difference.mean(axis=1, keepdims=True)
        distance[ok] = np.sqrt(np.mean(difference ** 2, axis=1))
    out.update(psd_distance_db=distance, psd_slope=slope, psd_offset=offset)
    return pd.DataFrame(out)


def _times_median(values, usable):
    """`values` over their median among the `usable` channels (NaN when there is none)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # no usable channel
        median = np.nanmedian(np.where(usable, values, np.nan))
    with np.errstate(divide='ignore', invalid='ignore'):
        return values / median


# The measures of a scalp EEG, window of EEG_WINDOW_SEC by window (eeg_window_measures), and those that
# do not depend on its montage. A scalp EEG referenced to an intracranial contact carries that contact's
# signal, which dominates its amplitude below 40 Hz: a broken electrode then has the amplitude of a
# healthy one. Above 45 Hz a healthy scalp EEG holds a few uV whatever its reference, and a badly
# attached electrode (a high impedance) picks up the mains, its harmonics and broadband noise: its
# trace is thick. And an electrode coming loose for a few seconds is louder than the other EEG at the
# same moment, which a movement of the patient (on every channel at once) is not: a burst.
EEG_WINDOW_SEC = 5               # s: the unit a scalp EEG is judged in - a burst lasts a few seconds
EEG_WELCH_SEC = 1                # s: the Welch segments of the thickness of a window (1 Hz: its band is broad)
EEG_PAD_SEC = 10                 # s: read on each side of a chunk for the filter, then left out
EEG_THICK_BAND = (45.0, 200.0)   # Hz, the mains (50 or 60 Hz) and their harmonics included
EEG_THICK_MIN_TOP = 70.0         # Hz: a sampling rate whose band would stop below it judges nothing
EEG_AMPLITUDE_BAND = (1.0, 40.0)  # Hz: the band of the amplitude of a window (Butterworth, order 4)
EEG_BURST_MIN_CHANNELS = 3       # below, the median of the channels of a window is not a reference


def _epoch_rows(values, per):
    """`values` (n_channels x n), cut into rows of `per` along the last axis: n_channels x
    n_epochs x per, the remainder left out; the whole as one epoch when shorter than one."""
    k = values.shape[1] // per
    if k == 0:
        return values[:, None, :]
    return values[:, :k * per].reshape(len(values), k, per)


def eeg_window_measures(data, sfreq, lowpass=None, pad=(0, 0)):
    """What each scalp EEG of `data` (n_channels x n_samples, in V: the EEG of one chunk, `pad` samples
    read beyond it on each side for the filter) is judged on in each window of EEG_WINDOW_SEC of the
    chunk, the remainder of the chunk left out (one window when it is shorter than one):

      nan    the window holds a NaN
      amp    the standard deviation (uV) of its EEG_AMPLITUDE_BAND
      ratio  amp over the median amp of the EEG in that window: a burst when high (NaN with fewer than
             EEG_BURST_MIN_CHANNELS, whose median is not a reference)
      thick  the RMS (uV) of EEG_THICK_BAND, the mains included, from the Welch PSD of the window
             (segments of EEG_WELCH_SEC, whose band has sharp edges: a filter would weaken the mains at
             50 Hz, next to the edge at 45); the band stops at 0.45 x the sampling rate, or at `lowpass`
             (Hz, the low-pass the recording went through), and is all NaN below EEG_THICK_MIN_TOP
      held   the share of its samples held at one value (held_samples): saturated when high

    Returns (dict of n_channels x n_windows arrays, top of the thickness band in Hz).

    >>> import numpy as np
    >>> from seegma.preprocess.data_quality import eeg_window_measures
    >>> rng = np.random.default_rng(0)
    >>> t = np.arange(512 * 60) / 512
    >>> data = 10e-6 * rng.standard_normal((3, t.size))
    >>> data[1] += 40e-6 * np.sin(2 * np.pi * 50 * t)          # 40 uV of mains on the second
    >>> data[2, 512 * 20:512 * 23] *= 10                       # 3 s ten times louder on the third
    >>> m, top = eeg_window_measures(data, 512.0)
    >>> m['amp'].shape, top, bool(m['thick'][1].min() > 27 > m['thick'][0].max())   # 40 / sqrt(2) = 28.3
    ((3, 12), 200.0, True)
    >>> np.flatnonzero(m['ratio'][2] >= 3).tolist(), float(m['held'].max())
    ([4], 0.0)
    """
    data = np.asarray(data, dtype=float)
    a, b = pad
    inner = slice(a, data.shape[1] - b)
    win = max(1, int(round(EEG_WINDOW_SEC * sfreq)))
    nan = _epoch_rows(np.isnan(data[:, inner]), win).any(axis=2)
    clean = np.nan_to_num(data)
    sos = signal.butter(4, EEG_AMPLITUDE_BAND, btype='bandpass', fs=sfreq, output='sos')
    band = signal.sosfiltfilt(sos, clean, axis=1)[:, inner] * 1e6
    amp = _epoch_rows(band, win).std(axis=2)
    amp[nan] = np.nan
    ratio = np.full(amp.shape, np.nan)
    if len(data) >= EEG_BURST_MIN_CHANNELS:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # a window NaN everywhere
            reference = np.nanmedian(amp, axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(reference > 0, amp / reference, np.nan)
    low, top = EEG_THICK_BAND[0], min(EEG_THICK_BAND[1], 0.45 * sfreq)
    if lowpass is not None and np.isfinite(lowpass) and lowpass > 0:
        top = min(top, float(lowpass))
    windows = _epoch_rows(clean[:, inner] * 1e6, win)
    nperseg = int(min(windows.shape[2], round(EEG_WELCH_SEC * sfreq)))
    if top < EEG_THICK_MIN_TOP or nperseg < sfreq / low:
        thick = np.full(amp.shape, np.nan)
    else:
        freqs, psd = welch(windows, fs=sfreq, nperseg=nperseg, axis=-1)
        in_band = (freqs >= low) & (freqs <= top)
        thick = np.sqrt(psd[..., in_band].sum(axis=-1) * (freqs[1] - freqs[0]))
        thick[nan] = np.nan
    held = _epoch_rows(held_samples(data[:, inner], sfreq), win).mean(axis=2)
    return dict(nan=nan, amp=amp, ratio=ratio, thick=thick, held=held), top


def _scalp_measures(data, sfreq, line_freq):
    """What the scalp channels of one channel group of one chunk are judged on, each on its own: those
    of an EOG, and the amplitude of an EEG for the median of the scalp channels.

    Returns a dict of arrays, one value per channel: `nan` and `flat` (pyprep's, _contact_noise),
    `noise` (pyprep's high-frequency noisiness, the line noise notched, NaN at or below
    HF_NOISE_MIN_SFREQ), `amp` (uV: the RMS from AMPLITUDE_BAND to CONTACT_AMPLITUDE_LOWPASS, a
    median over the WINDOW_SEC windows, so that a few blinks or movements do not make the chunk bad),
    `slow` (uV: the RMS of SCALP_SLOW_BAND, a median over the SCALP_SLOW_WINDOW_SEC windows) and `clip`
    (the share of the samples held at one value, held_samples).
    """
    clip = held_samples(data, sfreq).mean(axis=1)
    win = max(1, int(sfreq * WINDOW_SEC))
    amp_w = [window_metrics(data[:, start:start + win], sfreq, float(line_freq), CONTACT_FIT_RANGE,
                            lowpass=CONTACT_AMPLITUDE_LOWPASS)[0]
             for start in range(0, max(1, data.shape[1] - win + 1), win)]
    slow = np.full(len(data), np.nan)
    low, high = SCALP_SLOW_BAND
    finite = np.isfinite(data).all(axis=1)
    if finite.any() and data.shape[1] > 3 * sfreq / low and high < sfreq / 2:
        sos = signal.butter(4, [low, high], btype='bandpass', fs=sfreq, output='sos')
        filtered = signal.sosfiltfilt(sos, data[finite], axis=1)
        n = max(1, min(filtered.shape[1], int(sfreq * SCALP_SLOW_WINDOW_SEC)))
        k = filtered.shape[1] // n
        slow[finite] = np.median(np.sqrt(np.mean(filtered[:, :k * n].reshape(len(filtered), k, n) ** 2,
                                                 axis=2)), axis=1) * 1e6
    nan, flat, noise = _contact_noise(data.copy(), sfreq, float(line_freq))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN channel
        amp = np.nanmedian(amp_w, axis=0) * 1e6
    return dict(nan=nan, flat=flat, noise=noise, amp=amp, slow=slow, clip=clip)


def _scalp_verdicts(measures, reference, config):
    """Why an EOG is bad in each chunk ('' when it is not), from its `measures` (lists over the chunks,
    _scalp_measures) and `reference`, the median amplitude of the scalp channels over the recording.
    The first criterion met is given:
      NaN / flat      a NaN, a constant signal (pyprep), or an amplitude below config.thresh_flat
      clipping        more than config.thresh_clip_scalp of the samples held at one value (held_samples)
      dead            amplitude below config.thresh_dead_scalp times `reference`
      loud            amplitude at least config.thresh_loud_scalp_uv (uV), whatever `reference`, or at
                      least config.thresh_loud_scalp times `reference`
      slow amplitude  RMS of SCALP_SLOW_BAND above config.thresh_slow_scalp (uV)
      hf noise        pyprep's noisiness above config.thresh_noise_scalp
    """
    out = []
    for nan, flat, amp, clip, slow, noise in zip(measures['nan'], measures['flat'], measures['amp'],
                                                 measures['clip'], measures['slow'], measures['noise']):
        out.append('NaN' if nan else
                   'flat' if flat or not np.isfinite(amp) or amp < config.thresh_flat else
                   'clipping' if clip > config.thresh_clip_scalp else
                   'dead' if amp < config.thresh_dead_scalp * reference else
                   'loud' if amp >= config.thresh_loud_scalp_uv else
                   'loud' if amp >= config.thresh_loud_scalp * reference else
                   'slow amplitude' if slow > config.thresh_slow_scalp else
                   'hf noise' if noise > config.thresh_noise_scalp else '')
    return out


def _eeg_verdicts(m, reference, config):
    """Why a scalp EEG is bad in each of its windows ('' when it is not), from its measures `m` (arrays
    over its windows, eeg_window_measures) and `reference`, the median amplitude of the scalp channels
    over the recording. The first criterion met is given:
      NaN / flat      a NaN, or an amplitude below config.thresh_flat
      clipping        more than config.thresh_clip_scalp of the samples held at one value
      dead            amplitude below config.thresh_dead_scalp times `reference`
      loud            amplitude at least config.thresh_loud_scalp_uv (uV)
      thick trace     its amplitude of EEG_THICK_BAND (uV, the mains included) above config.thresh_thick_eeg
      bursts          its amplitude at least config.burst_ratio_eeg times the median of the EEG in that window
    The amplitude of an EEG is not judged against `reference` for being loud: referenced to an
    intracranial contact, it carries that contact's large signal (~55 uV at Grenoble, ~10 uV with a
    scalp reference at UAB), which a broken EEG has too - it is judged on what does not depend on the
    reference, the thickness of its trace and its bursts. A NaN measure (not judged) is never above.
    """
    with np.errstate(invalid='ignore'):
        verdicts = np.select(
            [m['nan'], ~np.isfinite(m['amp']) | (m['amp'] < config.thresh_flat),
             m['held'] > config.thresh_clip_scalp, m['amp'] < config.thresh_dead_scalp * reference,
             m['amp'] >= config.thresh_loud_scalp_uv, m['thick'] > config.thresh_thick_eeg,
             m['ratio'] >= config.burst_ratio_eeg],
            ['NaN', 'flat', 'clipping', 'dead', 'loud', 'thick trace', 'bursts'], default='')
    return verdicts.astype(object)


def _true_stretches(values):
    """The (first, stop) of each stretch of consecutive True of `values`."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(values, dtype=np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _log_contact_spectrum(logger, table):
    """The line ratio and 1/f slope of the contacts / EEG, for the log: their spread per type, and
    the channels beyond LINE_X_MEDIAN_SHOWN or SLOPE_SHOWN, to compare with the visual inspection
    (the contacts are rejected on the line ratio from config.thresh_line_ratio, chunk by chunk)."""
    lines = []
    for ch_type, sub in table[table['slope'].notna() | table['line_x_median'].notna()].groupby('type'):
        for col, unit in (('line_x_median', 'x the median line ratio'), ('slope', '1/f slope')):
            q = sub[col].quantile([0.05, 0.5, 0.95])
            lines.append(f'    {ch_type:<5} {unit}: median {q[0.5]:.2f} (5-95%: {q[0.05]:.2f} to '
                         f'{q[0.95]:.2f})')
        loud = sub.index[sub['line_x_median'] >= LINE_X_MEDIAN_SHOWN]
        flat = sub.index[sub['slope'] > SLOPE_SHOWN]
        lines.append(f'    {ch_type:<5} line ratio >= {LINE_X_MEDIAN_SHOWN}x the median: '
                     + (', '.join(f"{ch} (x{sub.at[ch, 'line_x_median']:.0f})" for ch in loud) or 'none'))
        lines.append(f'    {ch_type:<5} slope > {SLOPE_SHOWN}: '
                     + (', '.join(f"{ch} ({sub.at[ch, 'slope']:.2f})" for ch in flat) or 'none'))
    logger.info('Line noise and 1/f slope, median over chunks - nothing rejected on the slope, the '
                'contacts on the line ratio from config.thresh_line_ratio (every channel in the '
                '.tsv):\n' + '\n'.join(lines))


def reject_channels_by_chunk(raw, config, path_table=None, psd=None, psd_picks=(), path_windows=None):
    """The bad channels of the whole recording, read chunk by chunk (config.bad_chunk_sec).

    `config` is a ChunkRejectConfig: its fields are named after the pipeline's cfg fields, which the
    text below names as config.<field>.

    In each chunk:
      - the sEEG and ECoG contacts (CONTACT_TYPES) that pyprep finds NaN or flat, and those
        with too much high-frequency noise by pyprep's measure (the noisiness of
        NoisyChannels.find_bad_by_hfnoise), the line frequency and its harmonics notched first -
        computed channel group by channel group (_contact_noise).
        A contact is noisy when its noisiness is at least config.thresh_noise_ratio times the median of
        the contacts of its type (the sEEG and the ECoG each against their own).
        A contact is dead too when its amplitude is below config.thresh_dead_ratio times the median of the
        contacts of its type: pyprep's flat is a constant signal only, a dead input still records the
        amplifier.
        And it is loud when that amplitude (1-40 Hz) is at least config.thresh_loud_ratio times the
        median (None: not judged): the noisiness is a ratio of high to low frequencies, so a contact
        too loud at every frequency - saturated, disconnected, picking up an artefact source - is not
        noisy by it. On 22 recordings of meta_rdk (3271 contacts) the loudest contact kept was at 4.4
        times the median and none reached 5, so 10, the pipeline's default, rejected none of them.
        And it has line noise when its line ratio (_contact_spectrum) is at least
        config.thresh_line_ratio times the median (None: not judged): a contact whose impedance is
        abnormal (floating, badly connected) picks up the mains far above the others, and the line
        and its harmonics are notched out of the noisiness. On AudioWake (UAB, sub-18 ses-02 and
        ses-03, sub-20), 10 of the 14 contacts found broken by eye that the notched noisiness missed
        were at 3300 to 63000 times the median (median over the chunks), nothing else wrong with
        them, the other 4 at 15 to 300; the healthy contacts of sleep_Grenoble sub-08 (run 01)
        reached 205, and the median contact of AudioWake is at 1. 1000, the pipeline's default, is
        taken in that gap, not calibrated on more recordings yet.
        Their 1/f slope is measured too (_contact_spectrum), and the correlation of each contact
        with its shaft neighbours (_neighbour_correlation), for the log, the .tsv and
        save_channel_metrics only;

    Why the contacts are not judged by pyprep's z-score: it compares a contact with the spread of the
    montage, and on a montage where nothing stands out a contact twice as noisy as the median - a few
    uV above 100 Hz, invisible - already reaches z = 5. Times the median means the same on every
    recording: on six labelled recordings, every broken contact was at 3.7 times the median or more,
    every good one at 2.6 or less (measured before the line noise was notched out of the noisiness,
    when it held the mains harmonics: to be measured again).
      - the scalp channels, the EEG with config.reject_eeg and the EOG with config.reject_eog, each
        on its own: NaN, flat, saturated (held at one value), dead against the median amplitude of
        the scalp channels over the recording, or too loud from config.thresh_loud_scalp_uv; then an
        EEG with too thick a trace (its amplitude above 45 Hz, the mains included) or a burst louder
        than the other EEG at the same moment, each EEG window of EEG_WINDOW_SEC by window
        (eeg_window_measures, _eeg_verdicts); an EOG too loud against that median, too large below
        5 Hz or too noisy above about 47 Hz, chunk by chunk (_scalp_measures, _scalp_verdicts). The
        thresholds were chosen experimentally: docs/preprocessing/constants.md.
    A contact is rejected when it is bad in more than config.bad_chunk_fraction of the chunks, a
    scalp channel when bad over more than config.scalp_bad_fraction of the recording (its windows for
    an EEG, its chunks for an EOG: `bad_fraction`). The log says, for every channel bad somewhere, in
    which share and when; `path_table` (a .tsv) gets the verdict of every channel in every chunk, to
    see WHEN a channel degrades - for an EEG the commonest reason of its bad windows in the chunk -,
    with the duration of the chunks (`chunk_sec`); `path_windows` (a .tsv) the measures and verdict
    of each EEG in each of its windows (onset_sec from the start of the recording), from which step03
    measures the share of a session each EEG is bad over, and its bad stretches.

    The whole recording goes through, never in memory at once: each chunk is read group of channels by
    group of channels (seegma.chunking.channel_groups - a single group whenever the chunk fits) and freed.

    `psd` (a ChannelSpectra), when given, is fed every chunk read on the way, for the channels
    judged and for those of `psd_picks` (indices into raw.ch_names) that are not: the PSD figure
    of step03 then needs no second reading of the file.
    """
    if removeTrend is None:
        logger.error('pyprep is not installed in this environment')
        raise ImportError('The automatic channel rejection uses pyprep: pip install pyprep')
    _require(config, {'line_freq': 'power line frequency (Hz)', **REJECT_FIELDS}, 'The automatic channel rejection')
    types = raw.get_channel_types()
    check_reject_eog(config.reject_eog)
    scalp_types = []
    for ch_type in SCALP_REJECT_TYPES:
        asked = getattr(config, f'reject_{ch_type}')
        if not asked:
            continue
        if ch_type not in types:
            logger.info(f'config.reject_{ch_type} = {asked!r}, but this recording has no {ch_type} channel')
            continue
        scalp_types.append(ch_type)
    if scalp_types:
        _require(config, SCALP_REJECT_FIELDS, ' / '.join(f'config.reject_{t} = True' for t in scalp_types))
    if 'eeg' in scalp_types:
        _require(config, EEG_REJECT_FIELDS, 'config.reject_eeg = True')
    picks = [i for i, t in enumerate(types) if t in CONTACT_TYPES or t in scalp_types]
    if not picks:
        found = {t: int(n) for t, n in pd.Series(types).value_counts().items()}
        logger.warning(f'Nothing to judge, nothing rejected: this recording holds {found}, but only contacts '
                       f'typed {list(CONTACT_TYPES)} are judged, plus the EEG / EOG asked for by '
                       f'config.reject_eeg / config.reject_eog. Type the contacts (an ECoG grid with '
                       f'cfg.ecog_electrodes) or set config.reject_eeg.')
        return []
    names = [raw.ch_names[i] for i in picks]
    pick_types = np.array([types[i] for i in picks])
    by_pyprep = np.isin(pick_types, CONTACT_TYPES)
    scalp = np.isin(pick_types, scalp_types)
    sfreq = raw.info['sfreq']
    chunk_sec = config.bad_chunk_sec or REJECT_CHUNK_SEC
    chunks = chunk_bounds(raw.n_times, sfreq, chunk_sec, equal_sizes=True)
    longest = max(c.stop - c.start for c in chunks)
    groups = channel_groups(len(picks), longest, REJECT_COPIES, REJECT_MEMORY_FRACTION)
    # the channels of the PSD figure that are not judged (the EEG without config.reject_eeg...): read in
    # the same chunks, for the spectra only
    extra = [i for i in psd_picks if i not in picks] if psd is not None else []
    extra_groups = channel_groups(len(extra), longest, REJECT_COPIES, REJECT_MEMORY_FRACTION) if extra else []
    logger.info(f'{len(names)} channels judged over the whole recording ({raw.n_times / sfreq:.0f}s), '
                f'in {len(chunks)} chunk(s) of {(chunks[0].stop - chunks[0].start) / sfreq:.0f}s '
                f'(config.bad_chunk_sec = {config.bad_chunk_sec}): '
                f'{ {t: int(c) for t, c in pd.Series(pick_types).value_counts().items()} }')
    if len(groups) > 1:
        logger.info(f'A chunk of all the channels does not fit in the available RAM: read in '
                    f'{len(groups)} groups of up to {len(groups[0])} channels (same verdict)')
    if (by_pyprep.any() or scalp.any()) and sfreq <= HF_NOISE_MIN_SFREQ:
        logger.warning(f'Sampling rate {sfreq} Hz: pyprep computes no high-frequency noise at or below '
                       f'{HF_NOISE_MIN_SFREQ} Hz, so no contact or scalp channel can be rejected for its '
                       f'noise. Raise config.down_freq to judge it.')
    if 'eog' in scalp_types and sfreq > HF_NOISE_MIN_SFREQ and round(sfreq) != NOISE_SCALP_SFREQ:
        logger.warning(f'Sampling rate {sfreq:g} Hz: config.thresh_noise_scalp ({config.thresh_noise_scalp}) '
                       f'was set on recordings at {NOISE_SCALP_SFREQ} Hz, and noisiness rises with the '
                       f'rate, so {"more" if sfreq > NOISE_SCALP_SFREQ else "fewer"} EOG are rejected for '
                       f'high-frequency noise. Set cfg.down_freq = {NOISE_SCALP_SFREQ} to judge them as '
                       f'calibrated.')

    verdicts = {ch: [] for ch in names}     # per channel, one entry per chunk: '' when good
    scalp_idx = np.flatnonzero(scalp)
    # the scalp channels: their measures per chunk (_scalp_measures), judged once every chunk is read
    measured = {names[j]: {key: [] for key in ('nan', 'flat', 'noise', 'amp', 'slow', 'clip')}
                for j in scalp_idx}
    # the scalp EEG: judged window by window, on all of them together (a burst compares each with the
    # others at the same moment), read again with EEG_PAD_SEC on each side of the chunk for the filter
    eeg_idx = [j for j in scalp_idx if pick_types[j] == 'eeg']
    eeg_windows = []    # per chunk: (onsets in s, its measures, n_eeg x n_windows)
    lowpass = raw.info.get('lowpass')
    thick_top = None
    pad = int(round(EEG_PAD_SEC * sfreq))
    # per chunk, for the log, the .tsv and the figure
    spectra = {names[j]: {'noise': [], 'amp': [], 'line': [], 'slope': [], 'corr': []}
               for j in np.flatnonzero(by_pyprep)}
    # the contacts' shaft neighbours, correlated within a channel group: a pair the RAM split between
    # two groups is not measured (rare, and its contacts keep their other neighbour)
    contact_idx = np.flatnonzero(np.isin(pick_types, CONTACT_TYPES))
    neighbours = [(contact_idx[a], contact_idx[b])
                  for a, b in shaft_neighbours([names[j] for j in contact_idx])]
    for k, chunk in enumerate(chunks):
        start, stop = chunk.start, chunk.stop
        nan, flat = np.zeros(len(picks), bool), np.zeros(len(picks), bool)
        noisiness = np.full(len(picks), np.nan)
        amp, line_ratio, slope, corr = (np.full(len(picks), np.nan) for _ in range(4))
        chunk_verdicts = [''] * len(picks)
        for group in groups:
            data = raw.get_data(picks=[picks[j] for j in group], start=int(start), stop=int(stop))
            if psd is not None:
                psd.add([names[j] for j in group], data)
            rows = [r for r, j in enumerate(group) if by_pyprep[j]]
            row_of = {j: r for r, j in enumerate(group)}
            pairs = [(row_of[a], row_of[b]) for a, b in neighbours if a in row_of and b in row_of]
            if pairs:
                corr[group] = _neighbour_correlation(data, sfreq, pairs)
            if rows:
                idx = [group[r] for r in rows]
                amp[idx], line_ratio[idx], slope[idx] = _contact_spectrum(data[rows], sfreq, config.line_freq)
                g_nan, g_flat, g_noise = _contact_noise(data[rows], sfreq, float(config.line_freq))
                nan[idx], flat[idx], noisiness[idx] = g_nan, g_flat, g_noise
            rows = [r for r, j in enumerate(group) if scalp[j]]
            if rows:
                for key, values in _scalp_measures(data[rows], sfreq, config.line_freq).items():
                    for r, value in zip(rows, values):
                        measured[names[group[r]]][key].append(value)
            del data
        if eeg_idx:
            first, last = max(0, int(start) - pad), min(raw.n_times, int(stop) + pad)
            stack = raw.get_data(picks=[picks[j] for j in eeg_idx], start=first, stop=last)
            m, thick_top = eeg_window_measures(stack, sfreq, lowpass=lowpass,
                                               pad=(int(start) - first, last - int(stop)))
            onsets = start / sfreq + EEG_WINDOW_SEC * np.arange(m['amp'].shape[1])
            eeg_windows.append((onsets, m))
            del stack
        for group in extra_groups:
            data = raw.get_data(picks=[extra[j] for j in group], start=int(start), stop=int(stop))
            psd.add([raw.ch_names[extra[j]] for j in group], data)
            del data
        for ch_type in CONTACT_TYPES:
            # each type of contact against the median of its own, once every group is in
            idx = np.flatnonzero(pick_types == ch_type)
            if not len(idx):
                continue
            usable = ~(nan[idx] | flat[idx])
            noise_x = _times_median(noisiness[idx], usable)
            amp_x = _times_median(amp[idx], usable)
            line_x = _times_median(line_ratio[idx], usable)
            no = np.zeros(len(idx), bool)
            hf = noise_x >= config.thresh_noise_ratio
            dead = amp_x < config.thresh_dead_ratio
            loud = amp_x >= config.thresh_loud_ratio if config.thresh_loud_ratio is not None else no
            # NaN (line frequency too close to Nyquist) is never >=: not judged
            line = line_x >= config.thresh_line_ratio if config.thresh_line_ratio is not None else no
            for j, x_n, x_a, x_l, s, r in zip(idx, noise_x, amp_x, line_x, slope[idx], corr[idx]):
                for key, value in (('noise', x_n), ('amp', x_a), ('line', x_l), ('slope', s), ('corr', r)):
                    spectra[names[j]][key].append(value)
            for j, bad_hf, is_dead, is_loud, bad_line in zip(idx, hf, dead, loud, line):
                chunk_verdicts[j] = ('NaN' if nan[j] else 'flat' if flat[j] else 'dead' if is_dead else
                                     'loud' if is_loud else 'line noise' if bad_line else
                                     'hf noise' if bad_hf else '')
        for ch, verdict in zip(names, chunk_verdicts):
            verdicts[ch].append(verdict)
        if (k + 1) % 10 == 0 or k + 1 == len(chunks):
            logger.info(f'{k + 1}/{len(chunks)} chunks judged')

    # the scalp channels, once every chunk is read: the amplitude of each against the median of all of
    # them over the recording (their NaN / flat chunks left out)
    reference = np.nan
    if measured:
        levels = [a for m in measured.values() for a, n, f in zip(m['amp'], m['nan'], m['flat'])
                  if np.isfinite(a) and not n and not f and a >= config.thresh_flat]
        reference = float(np.median(levels)) if levels else np.nan
        logger.info(f'Scalp channels {list(measured)}: median amplitude (1-{CONTACT_AMPLITUDE_LOWPASS} Hz) '
                    f'over the recording {reference:.1f} uV, the reference of the dead / loud criteria', extra={'to_console': False})
        for ch, m in measured.items():
            if ch not in [names[j] for j in eeg_idx]:
                verdicts[ch] = _scalp_verdicts(m, reference, config)
    # the scalp EEG: the verdict of each window, and of each chunk the commonest reason of its bad windows
    windows_table = None
    if eeg_idx:
        eeg_names = [names[j] for j in eeg_idx]
        per_chunk = []
        for ch in eeg_names:
            verdicts[ch] = []
        for onsets, m in eeg_windows:
            v = np.vstack([_eeg_verdicts({key: m[key][c] for key in m}, reference, config)
                           for c in range(len(eeg_names))])
            per_chunk.append(v)
            for c, ch in enumerate(eeg_names):
                bad = [x for x in v[c] if x]
                verdicts[ch].append(pd.Series(bad).value_counts().index[0] if bad else '')
        windows_table = pd.concat([pd.DataFrame({
            'channel': ch, 'onset_sec': np.round(onsets, 3), 'reason': v[c],
            'amp_uv': m['amp'][c].round(2), 'ratio': m['ratio'][c].round(3),
            'thick_uv': m['thick'][c].round(2), 'held': m['held'][c].round(4)})
            for (onsets, m), v in zip(eeg_windows, per_chunk) for c, ch in enumerate(eeg_names)],
            ignore_index=True).sort_values(['channel', 'onset_sec'], kind='stable', ignore_index=True)
        if path_windows:
            os.makedirs(os.path.dirname(path_windows), exist_ok=True)
            windows_table.to_csv(path_windows, sep='\t', index=False)
            logger.info(f'Measures and verdict of every scalp EEG in every window of {EEG_WINDOW_SEC} s '
                        f'written to {path_windows}', extra={'to_console': False})
    if eeg_idx:
        if thick_top is not None and thick_top < EEG_THICK_MIN_TOP:
            logger.warning(f'The scalp EEG are not judged on the thickness of their trace: its band '
                           f'({EEG_THICK_BAND[0]:g} Hz up) stops at {thick_top:g} Hz (sampling rate '
                           f'{sfreq:g} Hz, low-pass {lowpass} Hz), below {EEG_THICK_MIN_TOP:g}')
        else:
            logger.info(f'Scalp EEG: thickness of the trace from {EEG_THICK_BAND[0]:g} to {thick_top:g} Hz '
                        f'(config.thresh_thick_eeg = {config.thresh_thick_eeg} uV)', extra={'to_console': False})
        if len(eeg_idx) < EEG_BURST_MIN_CHANNELS:
            logger.warning(f'{len(eeg_idx)} scalp EEG: their bursts are not judged, which needs '
                           f'{EEG_BURST_MIN_CHANNELS} at least (each against the median of them all)')

    starts_sec = [c.start / sfreq for c in chunks]
    table = pd.DataFrame(verdicts, index=[hhmm(s) for s in starts_sec]).T
    n_bad = (table != '').sum(axis=1)
    fraction = n_bad / len(chunks)
    if windows_table is not None:      # an EEG: the share of its windows
        fraction.update(windows_table.groupby('channel')['reason'].agg(lambda r: (r != '').mean()))
    table.insert(0, 'type', pick_types)
    table.insert(1, 'bad_fraction', fraction.astype(float).round(3))
    table.insert(2, 'bad', table['bad_fraction'] > np.where(scalp, config.scalp_bad_fraction or 0,
                                                            config.bad_chunk_fraction))
    # nothing rejected on them: the median over chunks, to calibrate (and save_channel_metrics)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN
        spectrum = pd.DataFrame({ch: {'noise_x_median': np.nanmedian(v['noise']),
                                      'amp_x_median': np.nanmedian(v['amp']),
                                      'line_x_median': np.nanmedian(v['line']),
                                      'slope': np.nanmedian(v['slope']),
                                      'corr_neighbour': np.nanmedian(v['corr'])}
                                 for ch, v in spectra.items()}).T
    for k, (col, decimals) in enumerate((('noise_x_median', 2), ('amp_x_median', 2),
                                         ('line_x_median', 1), ('slope', 2), ('corr_neighbour', 3))):
        if len(spectrum):
            table.insert(3 + k, col, spectrum[col].reindex(table.index).round(decimals))
    # the shape of the mean spectrum of each contact over the recording (spectral_shape), from the
    # spectra gathered above for the PSD figure: one vector per channel, whatever the duration
    contacts = [ch for ch, t in zip(names, pick_types) if t in CONTACT_TYPES]
    if psd is not None and not psd.error and contacts and not psd.missing(contacts):
        # each type against the median spectrum of its own, as the noise and the amplitude are
        shapes = []
        for kind in CONTACT_TYPES:
            of_kind = [ch for ch, t in zip(names, pick_types) if t == kind]
            if of_kind:
                shapes.append(spectral_shape(*psd.get(of_kind), float(config.line_freq)).set_axis(of_kind))
        shape = pd.concat(shapes)
        position = 3 + (5 if len(spectrum) else 0)
        for k, col in enumerate(shape.columns):
            table.insert(position + k, col, shape[col].reindex(table.index).round(SHAPE_DECIMALS[col]))
    # the scalp channels: the median over the chunks of what they are judged on, to check the thresholds
    # on other montages (nothing for the contacts)
    if measured:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN
            medians = pd.DataFrame({ch: {'scalp_amp_uv': np.nanmedian(m['amp']),
                                         'scalp_amp_x': np.nanmedian(m['amp']) / reference,
                                         'scalp_slow_uv': np.nanmedian(m['slow']),
                                         'scalp_noise': np.nanmedian(m['noise']),
                                         'eeg_thick_uv': np.nan, 'eeg_burst': np.nan}
                                    for ch, m in measured.items()}).T
            if windows_table is not None:
                by_channel = windows_table.groupby('channel')
                medians.loc[list(by_channel.groups), 'eeg_thick_uv'] = by_channel['thick_uv'].median()
                # the share of its windows with a burst (those whose ratio could be measured)
                medians.loc[list(by_channel.groups), 'eeg_burst'] = by_channel['ratio'].agg(
                    lambda r: (r[r.notna()] >= config.burst_ratio_eeg).mean() if r.notna().any() else np.nan)
            medians = medians.astype(float)
        position = list(table.columns).index(hhmm(starts_sec[0]))
        for k, (col, decimals) in enumerate(SCALP_TABLE_COLUMNS.items()):
            table.insert(position + k, col, medians[col].reindex(table.index).round(decimals))
    # the duration of the chunks (all equal), for the bad periods of a channel and its share of a night
    table.insert(list(table.columns).index(hhmm(starts_sec[0])), 'chunk_sec',
                 round((chunks[0].stop - chunks[0].start) / sfreq, 3))
    if path_table:
        os.makedirs(os.path.dirname(path_table), exist_ok=True)
        table.to_csv(path_table, sep='\t', index_label='channel')
        logger.info(f'Verdict of every channel in every chunk written to {path_table}', extra={'to_console': False})

    def score(ch):
        """The median over chunks of what a channel is judged on, for the log."""
        if ch in measured and table.at[ch, 'type'] == 'eeg':
            return (f"   {table.at[ch, 'scalp_amp_uv']:.1f} uV (x{table.at[ch, 'scalp_amp_x']:.2f} the "
                    f"scalp median), trace {table.at[ch, 'eeg_thick_uv']:.1f} uV above "
                    f"{EEG_THICK_BAND[0]:g} Hz, bursts in {table.at[ch, 'eeg_burst']:.3f} of the windows")
        if ch in measured:
            return (f"   {table.at[ch, 'scalp_amp_uv']:.1f} uV (x{table.at[ch, 'scalp_amp_x']:.2f} the "
                    f"scalp median), {SCALP_SLOW_BAND[0]}-{SCALP_SLOW_BAND[1]:.0f} Hz "
                    f"{table.at[ch, 'scalp_slow_uv']:.1f} uV, hf noise {table.at[ch, 'scalp_noise']:.2f}")
        if ch in spectra:
            return (f"   noise x{table.at[ch, 'noise_x_median']:.1f}, "
                    f"amplitude x{table.at[ch, 'amp_x_median']:.2f}, "
                    f"line x{table.at[ch, 'line_x_median']:.1f}, slope {table.at[ch, 'slope']:.2f}")
        return ''

    eeg_rows = dict(tuple(windows_table.groupby('channel'))) if windows_table is not None else {}
    lines = []
    for ch in table.index[n_bad > 0]:
        if ch in eeg_rows:              # an EEG: its bad windows, the consecutive ones merged
            rows = eeg_rows[ch]
            bad = rows['reason'].to_numpy() != ''
            spans = [(rows['onset_sec'].iloc[a], rows['onset_sec'].iloc[b - 1] + EEG_WINDOW_SEC)
                     for a, b in _true_stretches(bad)]
            unit, reasons = f'of its {EEG_WINDOW_SEC} s windows', rows.loc[bad, 'reason'].value_counts()
        else:                           # consecutive bad chunks merged into one period
            bad = np.array([bool(v) for v in verdicts[ch]])
            spans = [(starts_sec[a], chunks[b - 1].stop / sfreq) for a, b in _true_stretches(bad)]
            unit, reasons = 'of the chunks', pd.Series([v for v in verdicts[ch] if v]).value_counts()
        periods = [f'{hhmm(a)}-{hhmm(b)}' for a, b in spans]
        shown = ', '.join(periods[:20]) + (f' and {len(periods) - 20} more' if len(periods) > 20 else '')
        lines.append(f'    {ch:<10} {table.at[ch, "type"]:<5} bad in '
                     f'{100 * table.at[ch, "bad_fraction"]:5.1f}% {unit}{score(ch)}   '
                     f'{ {r: int(c) for r, c in reasons.items()} }   {shown}'
                     + ('   -> REJECTED' if table.at[ch, 'bad'] else ''))
    for ch in measured:          # the scalp channels never bad: their measures, to check the thresholds
        if not n_bad[ch]:
            lines.append(f'    {ch:<10} {table.at[ch, "type"]:<5} never bad{score(ch)} (median over chunks)')
    if lines:
        logger.info(f'Channels bad somewhere (a contact rejected above config.bad_chunk_fraction = '
                    f'{config.bad_chunk_fraction} of the chunks, a scalp channel above '
                    f'config.scalp_bad_fraction = {config.scalp_bad_fraction} of the recording), with the '
                    f'median of what they are judged on:\n' + '\n'.join(lines))
    if len(spectrum):
        _log_contact_spectrum(logger, table)
    bads = list(table.index[table['bad']])
    logger.info(f'Rejected: {len(bads)} channel(s) {bads}', extra={'to_console': False})
    return bads


# The figures and the visual inspection, in modules of their own, imported from here as before
from .data_quality_figures import (METRIC_FIGURES, METRIC_OUTLIER_Z, PSD_TYPES, psd_picks,  # noqa: E402,F401
                                   save_channel_metrics, save_psd, save_session_psd)
from .data_quality_inspect import add_quality_panel, inspect_channels  # noqa: E402,F401
