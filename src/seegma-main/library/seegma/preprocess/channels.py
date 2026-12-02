"""
Automatic bad-channel detection for intracranial recordings.

Replaces the click-to-mark step that most sEEG pipelines inherit. Reproducing a
human's judgement exactly is not possible, but most of what a human marks falls
into a few measurable classes:

===================  ===================================================
flat / dead          near-zero variance
saturated / noisy    extreme variance or peak-to-peak amplitude
line-contaminated    disproportionate power at the line frequency
spiky / epileptic    frequent large excursions (IED proxy), high kurtosis
===================  ===================================================

Channels are compared against *the other channels of the same recording* with a
robust z (median/MAD), so nothing depends on recording gain or units. Where the
montage mixes regions whose signal differs by anatomy rather than by quality
(cortex and thalamus), ``groups=`` compares each channel with those of its own
region instead. Every
decision is recorded with the metric that triggered it — that auditability is
what replaces the visual inspection, and it is why the result is a table rather
than a list.

``detect_bad_channels`` deliberately uses neither ``pyprep.NoisyChannels`` nor
``autoreject``: both assume a scalp montage where neighbouring sensors see
overlapping sources, and both offer interpolation, which is meaningless for
depth contacts. The one pyprep detector that does not rest on that assumption,
the high-frequency noise one, is offered separately as ``hf_noise_channels``,
without interpolation (it needs the ``pyprep`` extra).

Three things worth knowing before you trust the output.

*Robust z degrades when a large fraction of the montage is bad.* It is a
comparison against the montage's own median, so as the outlier fraction
approaches a half the median shifts and the MAD inflates. Measured on one
dataset, a robust z of the log line-ratio caught 27 of 83 known-bad channels
because they were 34-40 % of the montage. The ``max_bad_fraction`` ceiling
exists to make that failure loud rather than silent.

*Line ratio is measured but not used to reject by default.* On depth electrodes
no fixed threshold separates cleanly — a perfectly good contact can sit at a
ratio of 20 — and the robust-z route fails for the reason above. It is reported
so you can look at it, and ``reject_on`` lets you opt in per dataset.

*A z across the whole montage reads anatomy as noise.* Thalamic bipolar contacts
carry far more relative high-frequency power than cortical pairs, and their
amplitude statistics differ too. On anesth_uab (sub-18, 187-195 bipolar channels,
16-20 thalamic) a global robust z of a 100-200 Hz / 1-40 Hz ratio put the
thalamic contacts at a median z of 22-35 against -0.7 for cortex and removed 70-94 %
of the thalamus; scored within their region, 0/20 and 1/16 were flagged, all dead or
bridged (issue #7). That ratio is not one of the metrics here, and the size of the
effect on ``log_std`` and ``ptp`` has not been measured. Pass ``groups=`` (a broad
region per channel, from the anatomy file) wherever deep and cortical contacts
are mixed.

Provenance: ``pink_absence/analysis/preprocessing/autoreject_channels.py``, with
the interictal-spike metric and the "flag in >= N runs" rule taken from
``perithr_hug_sleep/analysis_final/06_evoked_bands_by_stage.py::grid_quality``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Metrics eligible for rejection. ``line_ratio`` is computed but off by default.
METRICS = ("log_std", "ptp", "kurtosis", "spike_rate", "line_ratio")
ONE_SIDED = ("log_std", "ptp", "spike_rate", "line_ratio")


@dataclass
class ChannelRejectConfig:
    """Thresholds. Defaults are the consensus of the source projects.

    >>> from seegma.preprocess import ChannelRejectConfig, detect_bad_channels
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(0, 20e-6, (16, 20000))                # 16 channels, 20 s at 1000 Hz
    >>> data[2] = 0.0                                           # a flat one
    >>> data[4] *= 40.0                                         # a loud one
    >>> names = [f"A{k}" for k in range(1, 17)]
    >>> config = ChannelRejectConfig(reject_on=("log_std", "ptp"), max_bad_fraction=0.2)      # judge on the amplitude only
    >>> bad, table = detect_bad_channels(data, 1000.0, ch_names=names, config=config)
    >>> bad
    ['A3', 'A5']
    >>> ChannelRejectConfig().z_thresh, ChannelRejectConfig().reject_on                # the defaults
    (5.0, ('log_std', 'ptp', 'kurtosis', 'spike_rate'))
    """

    z_thresh: float = 5.0          #: robust z beyond which a metric flags
    flat_thresh: float = 1e-8      #: std below this (data units) -> dead channel
    spike_z: float = 6.0           #: per-sample |z| counting as a spike sample
    max_bad_fraction: float = 0.35  #: raise above this, rather than proceed
    reject_on: tuple = ("log_std", "ptp", "kurtosis", "spike_rate")
    line_freq: float = 50.0
    hp_freq: float | None = 0.5    #: high-pass before metrics; None to skip
    min_group_size: int = 4        #: with ``groups=``, smaller groups take the z across all channels


def robust_z(x, groups=None, min_group_size=4):
    """Median/MAD z-score, with a self-limiting fallback when the MAD is zero.

    With `groups` (one label per value), each value is scored against the values
    of its own group. A group of fewer than `min_group_size` values, and a value
    whose label is missing (None, NaN), takes the z across all the values instead:
    a median and a MAD of two or three values say little.

    When more than half the values are identical the MAD is zero and the
    standard deviation is used instead. That fallback is self-limiting — a lone
    outlier inflates the std it is divided by, so its z saturates around 4-5 —
    which is acceptable because the degenerate case only arises for metrics that
    are near-constant across channels, and dead channels are caught by the
    explicit flat test rather than by z.

    >>> import numpy as np
    >>> from seegma.preprocess import robust_z
    >>> robust_z(np.array([1.0, 1.1, 0.9, 1.0, 1.2, 8.0])).round(1).tolist()   # the median and the MAD ignore the outlier
    [-0.3, 0.3, -1.0, -0.3, 1.0, 46.9]

    Two regions of different level: across all values the whole second region is
    an outlier, within the regions only its last value is.

    >>> x = np.array([1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 1.1, 10.0, 11.0, 9.0, 30.0])
    >>> regions = ["ctx"] * 8 + ["thal"] * 4
    >>> robust_z(x).round(1).tolist()[8:]
    [40.0, 44.5, 35.5, 130.0]
    >>> robust_z(x, groups=regions).round(1).tolist()[8:]
    [-0.3, 0.3, -1.0, 13.2]
    """
    if groups is not None:
        return _robust_z_by_group(x, groups, min_group_size)
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if not np.isfinite(mad) or mad == 0:
        std = np.nanstd(x)
        if not np.isfinite(std) or std == 0:
            return np.zeros_like(x)
        return (x - med) / std
    return (x - med) / (1.4826 * mad)


def _group_labels(groups, n):
    """`groups` as an object array of `n` labels, None where a label is missing."""
    import pandas as pd

    labels = pd.Series(list(groups), dtype=object)
    if len(labels) != n:
        raise ValueError(f"groups has {len(labels)} labels for {n} channels")
    return np.array([None if pd.isna(g) else g for g in labels], dtype=object)


def _robust_z_by_group(x, groups, min_group_size):
    """:func:`robust_z` of `x` within each group of `groups`, across all of `x` for the groups smaller
    than `min_group_size` and the missing labels."""
    x = np.asarray(x, float)
    labels = _group_labels(groups, len(x))
    z = robust_z(x)
    for g in {g for g in labels if g is not None}:
        members = labels == g
        if members.sum() >= min_group_size:
            z[members] = robust_z(x[members])
    return z


def compute_metrics(data, sfreq, ch_names=None, line_freq=50.0, spike_z=6.0):
    """Per-channel quality metrics from a ``(n_channels, n_times)`` array.

    Returns a :class:`pandas.DataFrame`, one row per channel.

    The spike rate is the fraction of samples beyond `spike_z` of that channel's
    own distribution, an interictal-discharge proxy. It uses a median/MAD scale
    rather than mean/std: the discharges otherwise inflate the very scale they
    are measured against, so a heavily spiking contact raises its own denominator
    and its spikes go under-detected — worst exactly where detection matters
    most. (Both source projects used mean/std here; this is a deliberate change.)

    >>> from seegma.preprocess import compute_metrics
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(0, 20e-6, (16, 20000))                # 16 channels, 20 s at 1000 Hz
    >>> data[2] = 0.0                                           # a flat one
    >>> data[4] *= 40.0                                         # a loud one
    >>> names = [f"A{k}" for k in range(1, 17)]
    >>> metrics = compute_metrics(data, 1000.0, ch_names=names)
    >>> list(metrics.columns)
    ['channel', 'std', 'ptp', 'kurtosis', 'line_ratio', 'spike_rate', 'log_std']
    >>> metrics.loc[[2, 4], "channel"].tolist(), bool(metrics.loc[2, "std"] == 0), bool(metrics.loc[4, "std"] > 30 * metrics.loc[0, "std"])
    (['A3', 'A5'], True, True)
    """
    import pandas as pd
    from scipy import signal as sps
    from scipy import stats as sst

    data = np.asarray(data, float)
    if data.ndim != 2:
        raise ValueError(f"expected (n_channels, n_times), got {data.shape}")
    n_ch = data.shape[0]
    ch_names = list(ch_names) if ch_names is not None else [f"ch{i}" for i in range(n_ch)]

    std = np.nanstd(data, axis=1)
    ptp = np.nanmax(data, axis=1) - np.nanmin(data, axis=1)
    kurt = np.asarray(sst.kurtosis(data, axis=1, nan_policy="omit"), float)

    # Line contamination relative to two neighbouring bands, so that a
    # broadband-noisy channel is not penalised for being noisy everywhere.
    nper = int(min(data.shape[1], round(4 * sfreq)))
    if nper >= 32:
        freqs, psd = sps.welch(data, fs=sfreq, nperseg=nper, axis=-1)

        def band(lo, hi):
            m = (freqs >= lo) & (freqs <= hi)
            return psd[:, m].mean(axis=1) if m.any() else np.full(n_ch, np.nan)

        at_line = band(line_freq - 1, line_freq + 1)
        around = 0.5 * (band(line_freq - 8, line_freq - 3)
                        + band(line_freq + 3, line_freq + 8))
        with np.errstate(divide="ignore", invalid="ignore"):
            line_ratio = np.where(around > 0, at_line / around, np.nan)
    else:
        line_ratio = np.full(n_ch, np.nan)

    med = np.nanmedian(data, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(data - med), axis=1, keepdims=True)
    scale = np.where(mad > 0, 1.4826 * mad, np.nan)
    with np.errstate(invalid="ignore"):
        spike_rate = np.nanmean(np.abs((data - med) / scale) > spike_z, axis=1)

    return pd.DataFrame({
        "channel": ch_names, "std": std, "ptp": ptp, "kurtosis": kurt,
        "line_ratio": line_ratio, "spike_rate": spike_rate,
        "log_std": np.log(np.where(std > 0, std, np.nan)),
    })


def _highpass(data, sfreq, hp_freq):
    """`data` high-passed at `hp_freq` (Butterworth order 4, zero phase), so that a slow drift does
    not make a channel's std and peak-to-peak; unchanged when `hp_freq` is None."""
    if hp_freq is None:
        return data
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, hp_freq, btype="highpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, np.asarray(data, float), axis=-1)


def flag_channels(metrics, config=None, groups=None):
    """Add ``z_*``, ``bad`` and ``reason`` columns to a metric table.

    With `groups` (one label per row, e.g. a broad region of the anatomy file),
    each metric's robust z is computed within a group (:func:`robust_z`), and the
    table gains ``group`` (the label) and ``z_within_group`` (False for a group
    smaller than ``config.min_group_size`` or a missing label, which take the z
    across all channels). The flat test does not depend on it.

    >>> from seegma.preprocess import compute_metrics, flag_channels
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(0, 20e-6, (16, 20000))                # 16 channels, 20 s at 1000 Hz
    >>> data[2] = 0.0                                           # a flat one
    >>> data[4] *= 40.0                                         # a loud one
    >>> names = [f"A{k}" for k in range(1, 17)]
    >>> table = flag_channels(compute_metrics(data, 1000.0, ch_names=names))
    >>> table.loc[table["bad"], "channel"].tolist(), table.loc[2, "reason"], table.loc[4, "reason"].split("(")[0]
    (['A3', 'A5'], 'flat', 'log_std')

    Six deep contacts four times louder than the twelve cortical ones: across the
    montage they are all flagged, within their region none is.

    >>> data = rng.normal(0, 20e-6, (18, 20000))
    >>> data[12:] *= 4.0
    >>> regions = ["cortex"] * 12 + ["thalamus"] * 6
    >>> metrics = compute_metrics(data, 1000.0, ch_names=[f"B{k}" for k in range(1, 19)])
    >>> int(flag_channels(metrics)["bad"].sum()), int(flag_channels(metrics, groups=regions)["bad"].sum())
    (6, 0)
    """
    config = config or ChannelRejectConfig()
    tbl = metrics.copy()
    if groups is not None:
        labels = _group_labels(groups, len(tbl))
        sizes = {g: int((labels == g).sum()) for g in set(labels) if g is not None}
        tbl["group"] = labels
        tbl["z_within_group"] = [g is not None and sizes[g] >= config.min_group_size for g in labels]

    for m in METRICS:
        col = np.log10(np.where(tbl[m] > 0, tbl[m], np.nan)) if m == "line_ratio" \
            else tbl[m].to_numpy(float)
        tbl[f"z_{m}"] = robust_z(col, groups=groups, min_group_size=config.min_group_size)

    reasons = [[] for _ in range(len(tbl))]
    for i, s in enumerate(tbl["std"].to_numpy(float)):
        if not np.isfinite(s) or s < config.flat_thresh:
            reasons[i].append("flat")

    for m in config.reject_on:
        if m not in METRICS:
            raise ValueError(f"unknown metric {m!r}; expected from {METRICS}")
        z = tbl[f"z_{m}"].to_numpy(float)
        for i in np.flatnonzero(np.abs(z) > config.z_thresh):
            # A quiet channel is not necessarily bad, but a loud one is
            # suspicious; low-amplitude outliers are the flat test's business.
            if m in ONE_SIDED and z[i] < 0:
                continue
            reasons[i].append(f"{m}(z={z[i]:.1f})")

    tbl["reason"] = ["; ".join(r) for r in reasons]
    tbl["bad"] = tbl["reason"].astype(bool)
    return tbl


def detect_bad_channels(data, sfreq, ch_names=None, config=None, groups=None):
    """Score one recording and return ``(bad_names, table)``.

    `groups`, one label per channel (a broad region of the anatomy file: cortex,
    thalamus, hippocampus...), scores each channel against those of its own group
    rather than the whole montage (:func:`flag_channels`). None, the default,
    compares every channel with all the others.

    Raises if more than ``config.max_bad_fraction`` of channels are flagged: at
    that point the robust z is measuring the bad channels against each other and
    the result should be inspected rather than used.

    Examples
    --------
    >>> import numpy as np
    >>> from seegma.preprocess import detect_bad_channels
    >>> rng = np.random.default_rng(0)
    >>> sfreq, n = 256.0, 256 * 20
    >>> data = rng.normal(size=(6, n))
    >>> data[3] = 0.0                                  # a dead contact
    >>> ch_names = [f"A{i}-A{i+1}" for i in range(1, 7)]
    >>> bad, table = detect_bad_channels(data, sfreq, ch_names=ch_names)
    >>> "A4-A5" in bad
    True

    ``table`` carries the metric behind every decision and the reason it fired,
    so a rejection can be audited rather than taken on trust:

    >>> table.loc[table.bad, ["channel", "reason"]].to_dict("records")
    [{'channel': 'A4-A5', 'reason': 'flat'}]
    """
    config = config or ChannelRejectConfig()
    tbl = flag_channels(compute_metrics(_highpass(data, sfreq, config.hp_freq), sfreq, ch_names=ch_names,
                                        line_freq=config.line_freq,
                                        spike_z=config.spike_z), config, groups=groups)
    bad = tbl.loc[tbl["bad"], "channel"].tolist()
    frac = len(bad) / max(len(tbl), 1)
    if frac > config.max_bad_fraction:
        raise ValueError(
            f"{frac:.0%} of channels flagged bad ({len(bad)}/{len(tbl)}), above the "
            f"{config.max_bad_fraction:.0%} ceiling. Inspect the table before proceeding; "
            "robust z is unreliable once the outlier fraction approaches a half.")
    return bad, tbl


# ---------------------------------------------------------------------------
# pyprep's high-frequency-noise detector, on a bounded sample of the recording
# ---------------------------------------------------------------------------

def sample_windows(raw, n_windows=20, max_sec=600.0, min_sec=60.0, copies=4,
                   memory_fraction=0.25):
    """`raw` reduced to a few windows spread over it, concatenated, loaded in memory.

    Returns ``(raw_sampled, info)``. How much is read is bounded by the FREE RAM
    (`memory_fraction` of it, divided by the `copies` the caller will make of the
    signal), never more than `max_sec` and never less than `min_sec`: a detection
    run on the result then costs the same on a 3-minute task and on a 9-hour
    night. A recording that already fits is returned whole. Without psutil the
    free RAM is not known and `max_sec` applies.

    The windows are concatenated, so the joins are discontinuities. They are few
    and far apart: fine for per-channel amplitude or spectral ratios, not for
    anything that reads across them.

    ``info`` says what was read: ``n_windows``, ``window_sec``, ``seconds_read``,
    ``whole`` (True when the recording was taken entire) and ``memory_limited``
    (True when less than `min_sec` fitted in memory and `min_sec` was read anyway).

    >>> from seegma.preprocess import sample_windows
    >>> import mne
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> data = np.cumsum(rng.normal(0, 1e-6, (8, 60 * 512)), axis=1)       # 8 contacts, a minute at 512 Hz, 1/f-like
    >>> data[3] += rng.normal(0, 40e-6, 60 * 512)                           # contact A4: broadband noise on top
    >>> raw = mne.io.RawArray(data, mne.create_info([f"A{k}" for k in range(1, 9)], 512.0, "seeg"), verbose="error")
    >>> sampled, info = sample_windows(raw, n_windows=5, max_sec=20.0, min_sec=10.0)
    >>> sorted(info), round(sampled.times[-1])                  # 20 s kept of the 60, in 5 windows spread over the recording
    (['memory_limited', 'n_windows', 'seconds_read', 'whole', 'window_sec'], 20)
    """
    import mne

    sfreq = float(raw.info["sfreq"])
    n_channels = max(1, len(raw.ch_names))
    duration = raw.n_times / sfreq
    try:
        import psutil
        budget = psutil.virtual_memory().available * memory_fraction
        affordable = budget / (n_channels * sfreq * 8 * copies)
    except ImportError:
        affordable = max_sec
    total_sec = max(min_sec, min(max_sec, affordable))
    info = {"memory_limited": affordable < min_sec}
    if total_sec >= duration:
        info.update(n_windows=1, window_sec=duration, seconds_read=duration, whole=True)
        return raw.copy().load_data(), info

    window = max(1, int(sfreq * total_sec / n_windows))
    starts = np.unique(np.linspace(0, raw.n_times - window, n_windows).astype(int))
    data = np.hstack([raw.get_data(start=int(s), stop=int(s) + window) for s in starts])
    info.update(n_windows=len(starts), window_sec=window / sfreq,
                seconds_read=data.shape[1] / sfreq, whole=False)
    return mne.io.RawArray(data, raw.info.copy(), verbose="ERROR"), info


def hf_noise_channels(raw, hf_noise_z=5.0, picks="seeg", seed=8,
                    return_details=False, **window_kwargs):
    """The contacts with too much high-frequency noise, according to pyprep.

    Only ``NoisyChannels.find_bad_by_hfnoise`` is called, rather than
    ``find_all_bads``: the other detectors (correlation, SNR, RANSAC) cost time
    and assume a scalp montage. It is a complement to :func:`detect_bad_channels`,
    not a replacement, and nothing is interpolated. `hf_noise_z` is pyprep's
    HF_ZSCORE_THRESHOLD, passed here rather than edited inside pyprep, where an
    update would silently undo it.

    The channels are judged on windows spread over the recording
    (:func:`sample_windows`, `window_kwargs` passed on): ``NoisyChannels`` holds
    several copies of what it is given, and a sleep night cannot go in whole.

    Returns the list of bad channels. With ``return_details=True``, returns
    ``(bads, details)`` where ``details`` holds ``nan_flat`` - the NaN or flat
    channels pyprep's constructor found, which are NOT in ``bads`` - and
    ``sampling``, the ``info`` of :func:`sample_windows`.

    Requires pyprep (``pip install seegma[pyprep]``).

    >>> from seegma.preprocess import hf_noise_channels
    >>> import mne
    >>> import numpy as np
    >>> mne.set_log_level("ERROR")
    >>> rng = np.random.default_rng(0)
    >>> data = np.cumsum(rng.normal(0, 1e-6, (8, 60 * 512)), axis=1)       # 8 contacts, a minute at 512 Hz, 1/f-like
    >>> data[3] += rng.normal(0, 40e-6, 60 * 512)                           # contact A4: broadband noise on top
    >>> raw = mne.io.RawArray(data, mne.create_info([f"A{k}" for k in range(1, 9)], 512.0, "seeg"))
    >>> hf_noise_channels(raw)
    ['A4']
    """
    from pyprep import NoisyChannels

    raw_picked = raw.copy().pick(picks)
    sampled, sampling = sample_windows(raw_picked, **window_kwargs)
    # NoisyChannels keeps only the 'eeg' channels of what it is given, so sEEG contacts would leave it
    # nothing: they are labelled 'eeg' on this copy, which pyprep alone sees
    sampled.set_channel_types(dict.fromkeys(sampled.ch_names, "eeg"), verbose="ERROR")
    detector = NoisyChannels(sampled, random_state=seed)
    # pyprep's detectors return nothing: each writes its result in an attribute
    detector.find_bad_by_hfnoise(hf_noise_z)
    bads = list(detector.bad_by_hf_noise)
    if return_details:
        return bads, {"nan_flat": list(detector.bad_by_nan) + list(detector.bad_by_flat),
                      "sampling": sampling}
    return bads
