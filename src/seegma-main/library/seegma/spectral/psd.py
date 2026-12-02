"""Welch spectra, band power, and 1/f-corrected spectral parameters.

Extracted from ``anesth_uab`` (``group_analysis/features.py``), where these were
the per-region features of the anaesthesia group pipeline. The originals took an
``mne.io.Raw`` and a channel list and cropped it themselves; here they take
arrays, which removes MNE from this module entirely — :func:`welch_psd` is
``scipy.signal.welch`` with the two-second window the original inherited from
``psd_array_welch``.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

# Single (lo, hi) edges for integrating a spectrum. Deliberately NOT
# ``preprocess.BANDS``, which maps each name to a *list* of overlapping
# sub-bands for Hilbert envelopes; passing one where the other is expected is a
# silent shape error, so the names are kept distinct.
SPECTRAL_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "lowGamma": (30.0, 50.0),
    "highGamma": (70.0, 150.0),
}

_FLOOR = 1e-30  # keeps log10 finite on exact zeros


def _as_2d(data):
    data = np.asarray(data, dtype=float)
    return data[None, :] if data.ndim == 1 else data


def _band_range(bands, fmin, fmax):
    """Resolve the spectrum range, and refuse bands it would not cover.

    ``fmin``/``fmax`` default to the span of the requested bands, so the
    defaults cannot silently exclude one. When given explicitly they are
    checked: a band outside the range yields an empty frequency mask, whose
    mean is NaN with a RuntimeWarning that is easy to miss in a batch run.
    """
    lo = min(e[0] for e in bands.values()) if fmin is None else fmin
    hi = max(e[1] for e in bands.values()) if fmax is None else fmax
    outside = {b: e for b, e in bands.items() if e[0] < lo or e[1] > hi}
    if outside:
        raise ValueError(
            f"bands outside the requested spectrum [{lo}, {hi}] Hz: {outside}. "
            "Widen fmin/fmax or drop these bands.")
    return lo, hi


def welch_psd(data, sfreq, fmin=0.5, fmax=80.0, n_per_seg=None):
    """Welch power spectral density, in linear units (V^2/Hz).

    ``data`` is (n_channels, n_times) or (n_times,). Returns
    ``(psd, freqs)`` with ``psd`` of shape (n_channels, n_freqs), restricted to
    ``[fmin, fmax]``. The default segment is two seconds, which sets the
    resolution to 0.5 Hz and is what the source pipeline used.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.spectral import welch_psd
    >>> sfreq, n = 256.0, 256 * 20
    >>> data = np.sin(2 * np.pi * 10 * np.arange(n) / sfreq)
    >>> psd, freqs = welch_psd(data, sfreq, fmin=1, fmax=80)
    >>> float(freqs[psd[0].argmax()])
    10.0
    """
    data = _as_2d(data)
    nyquist = sfreq / 2
    if fmax > nyquist:
        raise ValueError(
            f"fmax={fmax} Hz is above the Nyquist frequency ({nyquist} Hz at "
            f"{sfreq} Hz). The band would be silently truncated.")
    if n_per_seg is None:
        n_per_seg = int(round(2 * sfreq))
    n_per_seg = int(min(n_per_seg, data.shape[-1]))
    freqs, psd = welch(data, fs=sfreq, nperseg=n_per_seg, axis=-1)
    keep = (freqs >= fmin) & (freqs <= fmax)
    return psd[..., keep], freqs[keep]


def band_power(data, sfreq, bands=None, fmin=None, fmax=None, n_per_seg=None):
    """Band power per channel, in dB. Returns ``{band: (n_channels,)}``.

    Average across channels for a region value, which is what the source
    pipeline reported. ``fmin``/``fmax`` default to the span of ``bands``.

    The average within a band is taken *in dB*, i.e. it is the geometric mean of
    the power in the band's bins rather than the arithmetic one. This is what the
    source computed; it downweights narrow peaks relative to averaging linear
    power first, so the two differ whenever a band contains an oscillation.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.spectral import band_power
    >>> rng = np.random.default_rng(0)
    >>> sfreq, n = 256.0, 256 * 20
    >>> t = np.arange(n) / sfreq
    >>> data = np.vstack([5 * np.sin(2 * np.pi * 10 * t) + rng.normal(size=n),
    ...                   5 * np.sin(2 * np.pi * 20 * t) + rng.normal(size=n)])
    >>> bands = {"alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
    >>> power = band_power(data, sfreq, bands=bands)
    >>> bool(power["alpha"][0] > power["beta"][0])     # channel 0 is alpha
    True
    >>> bool(power["beta"][1] > power["alpha"][1])     # channel 1 is beta
    True

    A band the spectrum does not cover raises rather than returning NaN:

    >>> band_power(data, sfreq)                        # default bands reach 150 Hz
    Traceback (most recent call last):
        ...
    ValueError: fmax=150.0 Hz is above the Nyquist frequency (128.0 Hz at 256.0 Hz)...
    """
    bands = SPECTRAL_BANDS if bands is None else bands
    fmin, fmax = _band_range(bands, fmin, fmax)
    psd, freqs = welch_psd(data, sfreq, fmin=fmin, fmax=fmax, n_per_seg=n_per_seg)
    psd_db = 10 * np.log10(psd + _FLOOR)
    return {band: psd_db[..., (freqs >= lo) & (freqs <= hi)].mean(axis=-1)
            for band, (lo, hi) in bands.items()}


def _r_squared(fm):
    """Goodness of fit, across specparam versions.

    1.x exposes it as ``get_params("r_squared")``; 2.x moved it to
    ``get_metrics("gof", "rsquared")``. It is reported, never load-bearing, so a
    version that offers neither yields NaN instead of failing the fit.
    """
    for accessor in (lambda: fm.get_params("r_squared"),
                     lambda: fm.get_metrics("gof", "rsquared")):
        try:
            return float(accessor())
        except Exception:
            continue
    return np.nan


def spectral_parameters(data, sfreq, bands=None, fmin=None, fmax=None,
                        peak_width_limits=(1.0, 12.0), max_n_peaks=6,
                        n_per_seg=None):
    """Aperiodic exponent and offset, plus oscillation-corrected band power.

    Fits a ``specparam`` model to the channel-averaged spectrum over
    ``[fmin, fmax]``, which default to the span of ``bands``. Returns a flat
    dict::

        {"aperiodic_exponent": .., "aperiodic_offset": .., "r_squared": ..,
         "fit_ok": bool, "periodic_<band>": <summed peak power in band>, ...}

    ``periodic_<band>`` sums the power of fitted peaks whose centre frequency
    falls in the band, so it is oscillatory power with the 1/f background
    removed. This matters wherever the background itself moves: under
    anaesthesia (the source setting) and across vigilance states, the exponent
    shifts enough to drive raw band power on its own, so an uncorrected band
    change is not evidence of an oscillation.

    A failed fit returns NaNs with ``fit_ok=False`` and the reason in ``error``, rather than
    raising, so a batch over many patients survives one bad spectrum — check ``fit_ok`` and
    ``r_squared`` rather than assuming the numbers are good. Only the failure of the fit is
    caught (specparam's own errors, a numerical one): a missing ``specparam`` install, or a
    change in its API, *does* raise, as a configuration error rather than data.

    >>> import numpy as np
    >>> from seegma.spectral import spectral_parameters
    >>> rng = np.random.default_rng(0)
    >>> sfreq = 250.0
    >>> white = rng.normal(0, 1.0, (4, 60 * int(sfreq)))        # four channels, a minute
    >>> freqs = np.fft.rfftfreq(white.shape[1], 1 / sfreq)
    >>> pink = np.fft.irfft(np.fft.rfft(white) / np.maximum(freqs, 0.5) ** 0.75, white.shape[1])    # power in 1 / f ** 1.5
    >>> t = np.arange(white.shape[1]) / sfreq
    >>> data = pink + 0.1 * np.sin(2 * np.pi * 10 * t)                 # and an oscillation at 10 Hz
    >>> out = spectral_parameters(data, sfreq, bands={"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)})
    >>> out["fit_ok"], round(out["aperiodic_exponent"], 1), bool(out["periodic_alpha"] > 1)
    (True, 1.5, True)
    >>> float(out["periodic_theta"]), float(out["periodic_beta"])           # no peak fitted there: the 1/f alone
    (0.0, 0.0)
    """
    from specparam import SpectralModel  # hard error if absent, by design
    try:
        from specparam.modutils.errors import SpecParamError          # specparam 2
    except ImportError:                                               # pragma: no cover - specparam 1
        from specparam.core.errors import SpecParamError

    bands = SPECTRAL_BANDS if bands is None else bands
    fmin, fmax = _band_range(bands, fmin, fmax)
    psd, freqs = welch_psd(data, sfreq, fmin=fmin, fmax=fmax, n_per_seg=n_per_seg)
    spectrum = psd.mean(axis=0)

    out = {"aperiodic_exponent": np.nan, "aperiodic_offset": np.nan,
           "r_squared": np.nan, "fit_ok": False, "error": ""}
    out.update({f"periodic_{band}": np.nan for band in bands})

    try:
        fm = SpectralModel(peak_width_limits=list(peak_width_limits),
                           max_n_peaks=max_n_peaks, verbose=False)
        fm.fit(freqs, spectrum)
        out["aperiodic_exponent"] = float(fm.get_params("aperiodic", "exponent"))
        out["aperiodic_offset"] = float(fm.get_params("aperiodic", "offset"))
        out["r_squared"] = _r_squared(fm)
        peaks = np.atleast_2d(fm.get_params("peak"))
        usable = peaks.size and not np.isnan(peaks).all()
        for band, (lo, hi) in bands.items():
            out[f"periodic_{band}"] = float(sum(
                pw for cf, pw, _bw in peaks
                if not np.isnan(cf) and lo <= cf < hi)) if usable else 0.0
        out["fit_ok"] = True
    except (SpecParamError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out
