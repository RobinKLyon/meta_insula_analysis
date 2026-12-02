"""Morlet time-frequency power.

The reusable kernel of ``anesth_uab``'s ``epoch_spectrograms.py``, which was
otherwise a figure script with the anaesthesia paradigm's panel layout baked in.
The wavelet transform itself is MNE's; reimplementing one here would be worse
than using it.
"""
from __future__ import annotations

import numpy as np

_FLOOR = 1e-30


def morlet_tfr(data, sfreq, freqs, n_cycles=7.0, output="db", pad_s=0.0):
    """Morlet time-frequency power for continuous data.

    ``data`` is (n_channels, n_times) or (n_times,); ``freqs`` the frequencies
    to evaluate. Returns ``(power, keep)`` where ``power`` is
    (n_channels, n_freqs, n_times) and ``keep`` is the slice that drops the
    padding.

    ``pad_s`` seconds are taken from each end before the transform and reported
    back as ``keep`` rather than trimmed here, so that any smoothing happens
    *before* the trim: smoothing after trimming pulls edge artifacts inward,
    which is the bug the source function's signature exists to prevent.

    ``output`` is ``"db"`` (10*log10, the usual input to a baseline correction)
    or ``"power"``.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.spectral import morlet_tfr
    >>> sfreq, n = 256.0, 256 * 8
    >>> data = np.sin(2 * np.pi * 10 * np.arange(n) / sfreq)
    >>> freqs = np.array([8.0, 10.0, 12.0])
    >>> power, keep = morlet_tfr(data, sfreq, freqs, n_cycles=5.0, pad_s=1.0)
    >>> power.shape
    (1, 3, 2048)
    >>> float(freqs[power[0][:, keep].mean(axis=1).argmax()])
    10.0

    ``keep`` drops the padding. Smooth before applying it, not after, or the
    edge artifacts the padding exists to absorb get pulled back into the window.
    """
    from mne.time_frequency import tfr_array_morlet

    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[None, :]
    if output not in ("db", "power"):
        raise ValueError(f"output must be 'db' or 'power', got {output!r}")

    pad = int(round(pad_s * sfreq))
    n_times = data.shape[-1]
    if 2 * pad >= n_times:
        raise ValueError(
            f"pad_s={pad_s}s removes the whole segment ({n_times} samples at {sfreq} Hz)")

    power = tfr_array_morlet(data[:, None, :], sfreq=sfreq, freqs=np.asarray(freqs, float),
                             n_cycles=n_cycles, output="power", verbose=False)[:, 0]
    if output == "db":
        power = 10 * np.log10(power + _FLOOR)
    return power, slice(pad, n_times - pad if pad else None)
