"""
The signal the scoring reads: demeaned, the line noise notched, at 256 Hz.

    SCORING_RATE    256 Hz, the rate SleepSEEG's features are defined at
    notch_bands     the bands stopped: the line frequency and its first two harmonics, +/- 2 Hz
    prepare_signal         demean, notch, resample - what the scoring pipeline did to every channel
                    before SleepSEEG and YASA (step02 of seeg_automaticsleepscoring)
    lowpass         the low-pass of the artefact index of the scalp EEG (40 Hz)

The filters are FieldTrip's 'but' 'twopass': a Butterworth of the given order (band-stop: twice that
order, as MATLAB's butter), applied forward and backward, padded like MATLAB's filtfilt; the
resampling a polyphase filter (Kaiser window), as MATLAB's resample.

Provenance: seeg_automaticsleepscoring/matlabScripts/step02_preprocessing.m (J.-B. Eichenlaub,
F. Boscher) and the low-pass of its step03, with the harmonics notched at 2 and 3 times the line
frequency (cfg.bsfreq of the MATLAB code wrote [2f-2, f+2] for the second, corrected on 2026-07-24).
"""
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

__all__ = ["SCORING_RATE", "notch_bands", "prepare_signal", "lowpass"]

SCORING_RATE = 256


def notch_bands(line_freq, sfreq, n_harmonics=3, half_width=2.0):
    """The (low, high) Hz bands stopped: `line_freq` and its harmonics up to `n_harmonics` times it,
    +/- `half_width`, those reaching the Nyquist frequency of `sfreq` left out.

    >>> from seegma.sleep.signal import notch_bands
    >>> notch_bands(50, 512), notch_bands(60, 256)
    ([(48.0, 52.0), (98.0, 102.0), (148.0, 152.0)], [(58.0, 62.0), (118.0, 122.0)])
    """
    bands = [(k * line_freq - half_width, k * line_freq + half_width) for k in range(1, n_harmonics + 1)]
    return [(float(lo), float(hi)) for lo, hi in bands if hi < sfreq / 2]


def _filtfilt(sos, data):
    """Zero-phase filtering by second-order sections. In transfer-function form (b, a) the 4 Hz
    band-stop of prepare_signal loses its precision as the rate rises - against these sections, an
    error of 2e-6 of the signal at 1024 Hz, 7e-4 at 2048 Hz, and more than the signal itself at
    4096 Hz (measured on pink noise, 2026-11-10) -, as seegma.preprocess.envelope says of its
    band-pass. The padding is the one the (b, a) form had, MATLAB's: 3 (n - 1) samples, n the length
    of the filter (2 per section, plus one)."""
    return sosfiltfilt(sos, data, axis=-1, padlen=min(3 * 2 * len(sos), data.shape[-1] - 1))


def prepare_signal(data, sfreq, line_freq, rate=SCORING_RATE, order=4):
    """(data, rate): `data` (n_channels, n_times, or n_times) demeaned per channel, the bands of
    notch_bands(line_freq) stopped (Butterworth of `order`, zero phase), resampled to `rate`.

    >>> import numpy as np
    >>> from seegma.sleep.signal import prepare_signal
    >>> t = np.arange(512 * 60) / 512
    >>> x = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t) + 3
    >>> y, rate = prepare_signal(x, 512, 50)
    >>> rate, y.shape, round(float(np.abs(y.mean())), 3), round(float(y[2560:-2560].std()), 2)
    (256, (15360,), 0.0, 0.71)
    """
    data = np.asarray(data, dtype=np.float64)
    data = data - data.mean(axis=-1, keepdims=True)
    for lo, hi in notch_bands(line_freq, sfreq):
        data = _filtfilt(butter(order, [lo, hi], btype="bandstop", fs=sfreq, output="sos"), data)
    if rate != sfreq:
        ratio = Fraction(int(round(rate)), int(round(sfreq))).limit_denominator(10000)
        data = resample_poly(data, ratio.numerator, ratio.denominator, axis=-1)
    return data, rate


def lowpass(data, sfreq, freq=40.0, order=4):
    """`data` demeaned, then low-passed at `freq` Hz (Butterworth of `order`, zero phase).

    >>> import numpy as np
    >>> from seegma.sleep import lowpass
    >>> t = np.arange(2560) / 256.0
    >>> x = 5.0 + np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 80 * t)      # an offset, 10 Hz and 80 Hz
    >>> y = lowpass(x, 256.0)                                  # 40 Hz by default
    >>> round(abs(float(y.mean())), 3), round(float(y[256:-256].std()), 2)       # the offset and the 80 Hz are gone, the 10 Hz stays
    (0.0, 0.71)
    """
    data = np.asarray(data, dtype=np.float64)
    data = data - data.mean(axis=-1, keepdims=True)
    return _filtfilt(butter(order, freq, btype="low", fs=sfreq, output="sos"), data)
