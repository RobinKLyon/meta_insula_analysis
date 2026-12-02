"""
The features SleepSEEG scores an epoch on, one bipolar channel at a time.

    compute_features        24 wavelet-leader / multifractal features of a demeaned 8192-sample
                            epoch (32 s at 256 Hz)
    change_sampling_rate    an epoch brought to 256 Hz with SleepSEEG's own FIR filters, from
                            200, 256, 500, 512, 1000, 1024, 2000 or 2048 Hz

Both reproduce, sample for sample, the local functions of the same names in SleepSEEG_EDFHeader.m.

Provenance: seeg_automaticsleepscoring/pythonScripts/scoring/sleepseeg/features.py, port of SleepSEEG
v2.2 (N. von Ellenrieder, McGill, 2025), unchanged.

Licence: adapted from SleepSEEG v2.2, (c) Nicolás von Ellenrieder, McGill University, 2025
(https://doi.org/10.5281/zenodo.15065944), distributed under CC BY 4.0. This file stays under that
licence, not the MIT licence of seegma (licenses/sleepseeg-CC-BY-4.0.txt).
"""

import numpy as np
from scipy.signal import lfilter

__all__ = ["compute_features", "change_sampling_rate", "SUPPORTED_RATES"]

# The rates change_sampling_rate brings to 256 Hz
SUPPORTED_RATES = (200, 256, 500, 512, 1000, 1024, 2000, 2048)

# FIR resampling filters (identical to the hard-coded ones in the MATLAB file).
_OD5 = 54
_OD2 = 26
_OU2 = 34

_HD5 = np.array([
    -0.000413312132792, 0.000384910656353, 0.000895384486596, 0.001426584098180,
    0.001572675788393, 0.000956099017099, -0.000559378457343, -0.002678217568221,
    -0.004629975982837, -0.005358589238386, -0.003933117464092, -0.000059710059922,
    0.005521319363883, 0.010983495478404, 0.013840996082966, 0.011817315106321,
    0.003905283425021, -0.008768844009700, -0.022682212400564, -0.032498023687148,
    -0.032456772047175, -0.018225658085891, 0.011386634156651, 0.053456542440034,
    0.101168250947271, 0.145263694388270, 0.176384224234024, 0.187607302744229,
    0.176384224234024, 0.145263694388270, 0.101168250947271, 0.053456542440034,
    0.011386634156651, -0.018225658085891, -0.032456772047175, -0.032498023687148,
    -0.022682212400564, -0.008768844009700, 0.003905283425021, 0.011817315106321,
    0.013840996082966, 0.010983495478404, 0.005521319363883, -0.000059710059922,
    -0.003933117464092, -0.005358589238386, -0.004629975982837, -0.002678217568221,
    -0.000559378457343, 0.000956099017099, 0.001572675788393, 0.001426584098180,
    0.000895384486596, 0.000384910656353, -0.000413312132792,
])

_HD2 = np.array([
    0.001819877350937, 0.000000000000000, -0.005222562671417, -0.000000000000000,
    0.012064004143824, 0.000000000000000, -0.024375517671448, -0.000000000000001,
    0.046728257943321, 0.000000000000001, -0.095109546093322, -0.000000000000001,
    0.314496714630999, 0.500000000000001, 0.314496714630999, -0.000000000000001,
    -0.095109546093322, 0.000000000000001, 0.046728257943321, -0.000000000000001,
    -0.024375517671448, 0.000000000000000, 0.012064004143824, -0.000000000000000,
    -0.005222562671417, 0.000000000000000, 0.001819877350937,
])

_HU2 = np.array([
    -0.000436344318144, 0.000871220095338, 0.002323148230146, 0.002161775863027,
    -0.001491947315250, -0.006921578214988, -0.008225251275241, -0.000175549247298,
    0.014346107990165, 0.022307211309135, 0.009627222866552, -0.023067228777693,
    -0.052048618204333, -0.041386934088038, 0.030232588120746, 0.146540456844067,
    0.255673093905358, 0.300317753050023, 0.255673093905358, 0.146540456844067,
    0.030232588120746, -0.041386934088038, -0.052048618204333, -0.023067228777693,
    0.009627222866552, 0.022307211309135, 0.014346107990165, -0.000175549247298,
    -0.008225251275241, -0.006921578214988, -0.001491947315250, 0.002161775863027,
    0.002323148230146, 0.000871220095338, -0.000436344318144,
])


def _upsample(X, factor):
    """Insert (factor-1) zeros between samples and scale by `factor`
    (MATLAB: X = factor*reshape(permute(cat(3, X, 0*X, ...), [3 1 2]), ...))."""
    n, c = X.shape
    out = np.zeros((n * factor, c), dtype=X.dtype)
    out[::factor, :] = factor * X
    return out


def _fir_delaycomp(X, h, order):
    """MATLAB: X = filter(h,1,[X; z]); X(1:order/2,:) = [];  (zero-pad then drop
    the FIR group delay of order/2 samples)."""
    z = np.zeros((order // 2, X.shape[1]), dtype=X.dtype)
    y = lfilter(h, 1.0, np.vstack([X, z]), axis=0)
    return y[order // 2:, :]


def change_sampling_rate(X, fs):
    """Resample epoch X (samples x channels) to 256 Hz, matching SleepSEEG."""
    X = np.asarray(X, dtype=np.float64)
    fs = int(round(fs))

    if fs == 256:
        return X

    def down5_stage(Y):
        Y = _upsample(Y, 4)
        Y = _fir_delaycomp(Y, _HD5, _OD5)
        return Y[::5, :]

    def down2_stage(Y):
        Y = _fir_delaycomp(Y, _HD2, _OD2)
        return Y[::2, :]

    if fs == 200:
        X = _upsample(X, 2)
        X = _fir_delaycomp(X, _HU2, _OU2)
        X = down5_stage(X)
        X = down5_stage(X)
    elif fs == 500:
        X = down5_stage(X)
        X = down5_stage(X)
        X = down5_stage(X)
    elif fs == 512:
        X = down2_stage(X)
    elif fs == 1000:
        X = _upsample(X, 2)
        X = _fir_delaycomp(X, _HD5, _OD5)
        X = X[::5, :]
        X = down5_stage(X)
        X = down5_stage(X)
    elif fs == 1024:
        X = down2_stage(X)
        X = down2_stage(X)
    elif fs == 2000:
        X = _fir_delaycomp(X, _HD5, _OD5)
        X = X[::5, :]
        X = down5_stage(X)
        X = down5_stage(X)
    elif fs == 2048:
        X = down2_stage(X)
        X = down2_stage(X)
        X = down2_stage(X)
    else:
        raise ValueError(
            f"Input sampling rate of {fs} samples/s not supported. Supported: "
            "200, 256, 500, 512, 1000, 1024, 2000, 2048."
        )
    return X


# scaling / wavelet filters (Daubechies-like), as in compute_features
_L = np.array([0.22641898, 0.85394354, 1.02432694, 0.19576696, -0.34265671,
               -0.04560113, 0.10970265, -0.0088268, -0.01779187, 0.00471742793])
_ND = 5
_H = np.flipud(_L) * ((-1.0) ** np.arange(2 * _ND))


def compute_features(x):
    """Return the 24-element SleepSEEG feature vector for a single-channel epoch.

    Faithful port of the `compute_features` subfunction (wavelet-leader
    multifractal analysis). Input `x` is expected to be a demeaned 8192-sample
    (32 s @ 256 Hz) vector, but any length is truncated to a multiple of 256.
    """
    J = 8
    nd = _ND
    h = _H
    l = _L

    x = np.asarray(x, dtype=np.float64).ravel()
    n = (2 ** J) * (x.shape[0] // (2 ** J))
    x = x[:n]

    laa = np.zeros(x.shape[0] // 2)
    C = np.zeros((3, J))
    b = np.ones(J)
    mwc = np.zeros(3 * J)

    for jj in range(1, J + 1):
        d = lfilter(h, 1.0, x)
        lea = d[::2]
        x = lfilter(l, 1.0, x)[::2]

        k = int(np.ceil(256 / 2 ** jj))
        start = nd + k - 1
        stop = lea.shape[0] - max(k - nd, 0)
        mm = np.abs(lea[start:stop])
        mwc[jj - 1] = np.log(np.mean(mm))
        mwc[jj - 1 + J] = np.sum(mm ** 2)
        mwc[jj - 1 + 2 * J] = np.log(np.std(mm, ddof=1))

        lea = np.abs(np.concatenate(([0.0], lea, [0.0])))
        lea = np.maximum(np.maximum(lea[:-2], lea[1:-1]), lea[2:])
        lea = np.maximum(lea, laa)
        laa = np.maximum(lea[::2], lea[1::2])

        lea = lea[start:stop]
        le = np.log(lea)
        u1 = np.mean(le)
        u2 = np.mean(le ** 2)
        u3 = np.mean(le ** 3)
        C[:, jj - 1] = [u1, u2 - u1 ** 2, u3 - 3 * u1 * u2 + 2 * u1 ** 3]
        b[jj - 1] = lea.shape[0]

    sc = np.array([2, 3, 4, 5, 6], dtype=np.float64)   # selected scales
    Csel = C[:, 1:6]                                   # columns 2..6 (1-based)
    bsel = b[1:6]
    V0 = np.sum(bsel)
    V1 = np.dot(sc, bsel)
    V2 = np.dot(sc ** 2, bsel)
    w = bsel * ((V0 * sc - V1) / (V0 * V2 - V1 ** 2))

    f = np.concatenate([np.log2(np.e) * (Csel @ w), mwc])
    f = np.delete(f, [3, 4 + J - 1, 4 + 2 * J - 1])    # remove positions 4,12,20 (1-based)
    J = J - 1
    seg = f[J + 3: 2 * J + 3]                           # 1-based J+4 : 2J+3
    f[J + 3: 2 * J + 3] = np.log10(seg / np.sum(seg))
    return f
