"""
Interictal epileptiform discharge (IED) detection.

Most pipelines handle IEDs implicitly — drop the worst contacts, reject trials
on amplitude. This makes them explicit, event-level objects detected once and
consumed by whatever needs them: sleep staging (flag contaminated epochs and
re-score without them), evoked analyses (drop trials overlapping an event), and
QC (rate across a night).

The primitive is the same as the ``spike_rate`` channel metric in
:mod:`seegma.preprocess.channels`: a sample whose amplitude exceeds
`spike_z` on a robust scale is a *spike sample*. What makes an event is spatial
synchrony — IEDs appear on several contacts at once, single-channel noise does
not — so an event is called only where at least `min_channels` contacts cross
simultaneously. Crossings within `merge_s` are one event.

Detection should run on **all** contacts, including those a later step drops
from the reference: you want to know when the brain spiked regardless of which
contact survives.

This detects; it does not repair. The events are an annotation, and no sample is
altered.

**For sEEG, use :func:`detect_ieds_seeg`** (Janca's or AiED's detector, on a bipolar, common
average or common median montage, reported on bipolar pairs), or the detectors directly:
:func:`detect_ieds_janca`, :func:`detect_ieds_aied`. The synchrony detector below was tried on the
pink_absence sEEG (2026-09-25) and is not usable there: on a referential montage it mostly finds
reference artefacts (events spanning 17-61 contacts on every lead at |z| 6-8); on a bipolar one,
three unrelated channels of a 90-160 channel montage cross |z| > 6 together by chance 23-26 times
a minute. :func:`detect_ieds_janca` runs Janca et al.'s (2015) validated single-channel detector
(:mod:`seegma.preprocess.ied_janca`) on every channel, then merges detections across channels
into events.

Provenance: ``perithr_hug_sleep/analysis_exploratory/02b_detect_ieds.py``. One
deliberate change: that implementation scaled by ``mean``/``std`` per contact
while calling the result a robust z. Discharges inflate the standard deviation
they are measured against, so a heavily spiking contact raises its own
denominator and its spikes go under-detected. This uses median/MAD.
"""

from __future__ import annotations

import numpy as np


# Shortest signal detect_ieds_janca accepts. Measured, and the same at 200, 512 and 1024 Hz,
# since the detector resamples to 200 Hz internally.
# The memory one worker process of detect_ieds_aied holds (its n_jobs): torch and the model, about
# 120 MB once imported, and 380-400 MB once it has scored a channel of 300 s at 2048 Hz (measured on
# Windows, 2026-11-10; it barely grows with the channels it is given, scored one at a time) - with a
# margin. What seegma.io.ondisk.plan_cores keeps the workers of an automatic n_jobs to.
AIED_WORKER_BYTES = 512 * 1024 ** 2

MIN_JANCA_SEC = 8.0

# What Janca's detector reads on each side of one of its own segments (ied_janca._janca_core: three
# of its 5 s windows), the filters and the background estimated window by window being wrong near the
# edge of a signal - and so what a caller cutting a recording into chunks reads on each side of a
# chunk and throws away.
JANCA_MARGIN_SEC = 15.0

# How ied_bad_channels decides which channels a rate of IEDs makes epileptic
IED_DECISIONS = ('absolute', 'share', 'relative')


def detect_ieds_synchronous(data, sfreq, spike_z=6.0, min_channels=3, merge_s=0.2,
                ch_names=None):
    """Detect spatially synchronous discharges.

    Parameters
    ----------
    data : (n_channels, n_times) referential (not bipolar) recording, ideally
        high-passed around 0.5 Hz so that slow drift does not dominate the scale.
    sfreq : sampling rate in Hz.
    spike_z : per-sample robust |z| counting as a spike sample.
    min_channels : contacts that must cross simultaneously to call an event.
    merge_s : crossings closer than this are one event (refractory period).
    ch_names : optional names, used to report which contacts took part.

    Returns
    -------
    :class:`pandas.DataFrame`, one row per event, with ``onset_sec``,
    ``dur_sec``, ``n_chan`` (peak number of simultaneous contacts), ``peak_z``
    and, when `ch_names` is given, ``channels``.

    >>> import numpy as np
    >>> from seegma.preprocess import detect_ieds_synchronous
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(0, 1.0, (6, 5000))                    # six contacts, 10 s at 500 Hz
    >>> data[:4, 2500:2510] += 12.0                             # four of them cross together at 5 s
    >>> data[5, 1000:1010] += 12.0                              # one alone at 2 s
    >>> events = detect_ieds_synchronous(data, 500.0, ch_names=["A1", "A2", "A3", "A4", "A5", "A6"])
    >>> events[["onset_sec", "n_chan"]].to_dict("records")
    [{'onset_sec': 5.0, 'n_chan': 4}]
    """
    import pandas as pd

    d = np.asarray(data, float)
    if d.ndim != 2:
        raise ValueError(f"expected (n_channels, n_times), got {d.shape}")
    if min_channels > d.shape[0]:
        raise ValueError(f"min_channels={min_channels} exceeds {d.shape[0]} channels")

    med = np.nanmedian(d, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(d - med), axis=1, keepdims=True)
    scale = np.where(mad > 0, 1.4826 * mad, np.inf)
    z = (d - med) / scale

    supra = np.abs(z) > spike_z                   # (n_ch, n_times)
    nch = supra.sum(0)
    idx = np.flatnonzero(nch >= min_channels)

    rows = []
    if idx.size:
        merge = max(int(round(merge_s * sfreq)), 1)
        for grp in np.split(idx, np.flatnonzero(np.diff(idx) > merge) + 1):
            i0, i1 = grp[0], grp[-1]
            row = {"onset_sec": i0 / sfreq,
                   "dur_sec": (i1 - i0 + 1) / sfreq,
                   "n_chan": int(nch[i0:i1 + 1].max()),
                   "peak_z": float(np.nanmax(np.abs(z[:, i0:i1 + 1])))}
            if ch_names is not None:
                taking = np.flatnonzero(supra[:, i0:i1 + 1].any(axis=1))
                row["channels"] = ";".join(str(ch_names[c]) for c in taking)
            rows.append(row)

    cols = ["onset_sec", "dur_sec", "n_chan", "peak_z"] + \
           (["channels"] if ch_names is not None else [])
    return pd.DataFrame(rows, columns=cols)


def ied_epoch_table(events, n_samples, sfreq, epoch_sec=30.0, contam_min=1):
    """Summarise events per fixed-length epoch, for staging or QC.

    Returns one row per epoch with ``ied_count``, ``ied_frac`` (fraction of the
    epoch covered by events) and ``ied_contaminated``.

    >>> import pandas as pd
    >>> from seegma.preprocess import ied_epoch_table
    >>> events = pd.DataFrame({"onset_sec": [5.0, 12.0, 70.0], "dur_sec": [0.5, 0.5, 1.0]})
    >>> table = ied_epoch_table(events, n_samples=90 * 256, sfreq=256.0)   # three epochs of 30 s
    >>> table[["ied_count", "ied_contaminated"]].to_dict("list")
    {'ied_count': [2, 0, 1], 'ied_contaminated': [True, False, True]}
    """
    import pandas as pd

    n_ep = int(n_samples // (epoch_sec * sfreq))
    counts = np.zeros(n_ep, int)
    cover = np.zeros(n_ep, float)
    for _, e in events.iterrows():
        k = int(e["onset_sec"] // epoch_sec)
        if 0 <= k < n_ep:
            counts[k] += 1
            cover[k] += e["dur_sec"] / epoch_sec
    return pd.DataFrame({"epoch": np.arange(n_ep), "ied_count": counts,
                         "ied_frac": np.minimum(cover, 1.0),
                         "ied_contaminated": counts >= contam_min})


def trials_overlapping_ieds(events, onsets_sec, window):
    """Boolean mask of trials whose analysis `window` overlaps any event.

    An IED is a whole-array event, so a trial flagged here should be rejected on
    *every* channel — unlike the per-channel amplitude rejection in
    :mod:`seegma.preprocess.epochs`.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from seegma.preprocess import trials_overlapping_ieds
    >>> events = pd.DataFrame({"onset_sec": [10.2, 31.0], "dur_sec": [0.1, 0.1]})
    >>> onsets = np.array([10.0, 20.0, 30.0])                    # three trials
    >>> trials_overlapping_ieds(events, onsets, window=(-0.5, 0.5)).tolist()    # a discharge 0.2 s after the first; 1 s after the third
    [True, False, False]
    """
    onsets = np.asarray(onsets_sec, float)
    lo, hi = onsets + window[0], onsets + window[1]
    bad = np.zeros(onsets.size, bool)
    if len(events) == 0:
        return bad
    e0 = events["onset_sec"].to_numpy(float)
    e1 = e0 + events["dur_sec"].to_numpy(float)
    for a, b in zip(e0, e1):
        bad |= (lo < b) & (hi > a)
    return bad


def detect_ieds_janca(data, sfreq, ch_names=None, union_s=0.12, n_jobs=1, **janca_kw):
    """Janca et al.'s (2015) spike detector on every channel, and events across channels.

    Parameters
    ----------
    data : (n_channels, n_times). Bipolar derivations are the usual input for sEEG: a
        discharge on a shared reference contact would otherwise appear on every channel.
    sfreq : sampling rate in Hz (any rate; resampled to 200 Hz internally).
    ch_names : optional channel names; default ``ch0``, ``ch1``, ...
    union_s : channel detections within this many seconds of each other form one event
        (default: the detector's own polyspike union time, 120 ms).
    n_jobs : channels processed in parallel (joblib).
    janca_kw : passed to :func:`seegma.preprocess.ied_janca.detect_spikes_janca`
        (``bandwidth``, ``line_freq``, ``k1``, ...); defaults are the published ones.

    Returns
    -------
    spikes : DataFrame, one row per channel detection: ``channel``, ``time_s``, ``env_amp``,
        ``amp``.
    events : DataFrame, one row per event: ``onset_sec``, ``dur_sec``, ``n_chan``,
        ``channels`` -- the columns :func:`trials_overlapping_ieds` reads.

    >>> from seegma.preprocess import detect_ieds_janca
    >>> import numpy as np
    >>> from scipy.signal import butter, sosfiltfilt
    >>> sfreq = 512
    >>> x = np.cumsum(np.random.default_rng(0).normal(0, 1, (4, 120 * sfreq)), axis=1)
    >>> x = 3 * sosfiltfilt(butter(2, 1.0, "high", fs=sfreq, output="sos"), x)        # four contacts, two minutes, in µV
    >>> spike = 400 * np.exp(-0.5 * (np.arange(-30, 31) / 5.0) ** 2)
    >>> for second in np.arange(5, 115, 5):                     # a sharp transient every 5 s on A1 and, inverted, A2
    ...     i = int(second * sfreq)
    ...     x[0, i - 30:i + 31] += spike
    ...     x[1, i - 30:i + 31] -= 0.5 * spike
    >>> names = ["A1", "A2", "A3", "A4"]
    >>> spikes, events = detect_ieds_janca(x, sfreq, ch_names=names)
    >>> spikes["channel"].value_counts().sort_index().to_dict(), len(events)      # 22 discharges, each on the two contacts
    ({'A1': 22, 'A2': 22}, 22)
    """
    import pandas as pd
    from joblib import Parallel, delayed

    from .ied_janca import detect_spikes_janca

    d = np.asarray(data, float)
    if d.ndim != 2:
        raise ValueError(f"expected (n_channels, n_times), got {d.shape}")
    # Below MIN_JANCA_SEC the detector has too few windows to estimate and smooth its background,
    # and fails inside the vendored core with a message that names none of this: a padlen
    # ValueError, a ZeroDivisionError or a TypeError, depending on how short. Say so here.
    if d.shape[1] < MIN_JANCA_SEC * sfreq:
        raise ValueError(f"detect_ieds_janca: {d.shape[1] / sfreq:.2f} s of signal, and the "
                         f"detector needs at least {MIN_JANCA_SEC} s to estimate its background. "
                         f"Chunk the recording with equal_sizes=True so that no chunk is a short "
                         f"remainder, or leave a segment this short out.")
    names = list(ch_names) if ch_names is not None else [f"ch{i}" for i in range(d.shape[0])]

    def one(x, name):
        return detect_spikes_janca(x, sfreq, **janca_kw).assign(channel=name)

    parts = Parallel(n_jobs=n_jobs)(delayed(one)(x, n) for x, n in zip(d, names))
    cols = ["channel", "time_s", "env_amp", "amp"]
    spikes = (pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)) \
        .sort_values("time_s", ignore_index=True)
    return spikes, ied_events(spikes, union_s)


def ied_events(spikes, union_s=0.12):
    """Channel detections within `union_s` of the previous one, across channels, form one event.

    Returns a DataFrame with ``onset_sec``, ``dur_sec``, ``n_chan`` and ``channels`` -- the columns
    :func:`trials_overlapping_ieds` reads. Chaining is transitive, so on a large montage with a high
    detection rate events can grow by chance; compare with the detections circularly shifted per
    channel before reading ``n_chan`` as spatial extent.

    >>> import pandas as pd
    >>> from seegma.preprocess import ied_events
    >>> spikes = pd.DataFrame({"channel": ["A1-A2", "A2-A3", "B1-B2", "A1-A2"], "time_s": [10.00, 10.05, 10.10, 30.00]})
    >>> events = ied_events(spikes)                             # detections within 120 ms of the previous one: one event
    >>> events[["onset_sec", "n_chan"]].to_dict("records")
    [{'onset_sec': 10.0, 'n_chan': 3}, {'onset_sec': 30.0, 'n_chan': 1}]
    """
    import pandas as pd

    rows = []
    if len(spikes):
        s = spikes.sort_values("time_s", kind="stable", ignore_index=True)
        t = s.time_s.to_numpy()
        grp = np.concatenate([[0], np.cumsum(np.diff(t) > union_s)])
        for _, g in s.groupby(grp):
            ch = sorted(set(g.channel))
            rows.append({"onset_sec": float(g.time_s.min()),
                         "dur_sec": float(g.time_s.max() - g.time_s.min()),
                         "n_chan": len(ch), "channels": ";".join(ch)})
    return pd.DataFrame(rows, columns=["onset_sec", "dur_sec", "n_chan", "channels"])


def detect_ieds_aied(data, sfreq, ch_names=None, union_s=0.12, n_jobs=1, line_freq=50.0, threshold=0.5,
                     model_path=None, classifier=None, return_candidates=False):
    """Quon et al.'s (2022) AiED on every channel, and events across channels.

    The montage-level counterpart of :func:`seegma.preprocess.ied_aied.detect_spikes_aied`, and
    the drop-in alternative to :func:`detect_ieds_janca`. Needs ``torch``, ``torchvision``,
    ``matplotlib`` and ``mne``; the weights are downloaded once (see
    :func:`seegma.preprocess.ied_aied.aied_weights`).

    Parameters
    ----------
    data : (n_channels, n_times), any montage (AiED was trained on common-average ECoG/sEEG).
    sfreq : sampling rate in Hz (resampled to 200 Hz internally).
    ch_names : optional channel names; default ``ch0``, ``ch1``, ...
    union_s : channel detections within this many seconds form one event (as Janca's, 120 ms).
    n_jobs : channels processed in parallel (joblib); image rendering is the cost.
    line_freq : mains frequency; the published notebook's is 60 Hz.
    threshold : P(IED) above which a candidate is a detection (0.5, the notebook's argmax); None:
        every candidate is one, with its ``p_ied``, for a threshold chosen afterwards (the costly
        part, the classifier, is then run once for any threshold).
    model_path, classifier : see :func:`~seegma.preprocess.ied_aied.detect_spikes_aied`.
    return_candidates : also return every template candidate with its ``p_ied``.

    Returns
    -------
    spikes : DataFrame, one row per detection: ``channel``, ``time_s`` (template centre), ``p_ied``.
    events : as :func:`detect_ieds_janca`.
    candidates : with `return_candidates`, every candidate: ``channel``, ``time_s``, ``p_ied``,
        ``detected``.

    `bipolar`: (n_channels, n_times). Not run by the test suite: it needs torch and torchvision, and
    fetches the 44 MB of the classifier's weights on first use.

    >>> from seegma.preprocess import detect_ieds_aied
    >>> spikes, events = detect_ieds_aied(bipolar, sfreq, ch_names=names, n_jobs=4)     # doctest: +SKIP
    >>> list(spikes.columns)                                                            # doctest: +SKIP
    ['channel', 'time_s', 'p_ied']
    """
    import pandas as pd
    from joblib import Parallel, delayed

    from .ied_aied import aied_preprocess, aied_weights, detect_spikes_aied

    d = np.asarray(data, float)
    if d.ndim != 2:
        raise ValueError(f"expected (n_channels, n_times), got {d.shape}")
    if classifier is None:
        aied_weights(model_path)                 # fetched and converted once here, before the workers (issue #25)
    names = list(ch_names) if ch_names is not None else [f"ch{i}" for i in range(d.shape[0])]
    y = aied_preprocess(d, sfreq, line_freq)

    def one(x, name):
        return detect_spikes_aied(x, 200, line_freq=line_freq, threshold=threshold, model_path=model_path,
                                  preprocessed=True, classifier=classifier).assign(channel=name)

    parts = Parallel(n_jobs=n_jobs)(delayed(one)(x, n) for x, n in zip(y, names))
    cols = ["channel", "time_s", "p_ied", "detected"]
    cand = (pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)) \
        .sort_values("time_s", kind="stable", ignore_index=True)
    spikes = cand[cand.detected.astype(bool)][["channel", "time_s", "p_ied"]].reset_index(drop=True)
    events = ied_events(spikes, union_s)
    return (spikes, events, cand) if return_candidates else (spikes, events)


MONTAGES = ("bipolar", "car", "cmr")
DETECTORS = ("janca", "aied")


def apply_montage(data, ch_names, montage, pairs=None):
    """Referential contacts -> the montage a detector runs on.

    ``bipolar``: ``data[a] - data[b]`` for each ``(a, b)`` in `pairs`, named ``"a-b"``.
    ``car`` / ``cmr``: every row of `data` minus the mean / median over all rows. The reference is
    computed over exactly the contacts passed, so pass clean ones: a mains-dominated or dead input
    enters a mean in full. The median cannot be moved by a minority of discharging contacts, which
    makes ``cmr`` the check that what ``car`` shows on many contacts at once is not the average
    carrying a large discharge to every channel.

    Returns ``(X, names)``.

    >>> import numpy as np
    >>> from seegma.preprocess import apply_montage
    >>> data = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [4.0, 0.0, 2.0]])     # three contacts, three samples
    >>> names = ["A1", "A2", "A3"]
    >>> X, labels = apply_montage(data, names, "bipolar", pairs=[("A1", "A2"), ("A2", "A3")])
    >>> labels, X.tolist()
    (['A1-A2', 'A2-A3'], [[0.0, 1.0, 2.0], [-3.0, 1.0, -1.0]])
    >>> X, labels = apply_montage(data, names, "cmr")                           # each contact minus the median of the three
    >>> labels, X[0].tolist()
    (['A1', 'A2', 'A3'], [0.0, 1.0, 1.0])
    """
    d = np.asarray(data, float)
    names = list(ch_names)
    if montage == "bipolar":
        if pairs is None:
            raise ValueError("montage='bipolar' needs pairs")
        idx = {c: i for i, c in enumerate(names)}
        missing = sorted({c for p in pairs for c in p} - set(idx))
        if missing:
            raise ValueError(f"pairs name contacts not in ch_names: {missing[:5]}")
        return np.stack([d[idx[a]] - d[idx[b]] for a, b in pairs]), [f"{a}-{b}" for a, b in pairs]
    if montage == "car":
        return d - d.mean(axis=0, keepdims=True), names
    if montage == "cmr":
        return d - np.median(d, axis=0, keepdims=True), names
    raise ValueError(f"montage must be one of {MONTAGES}, got {montage!r}")


def contacts_to_pairs(contact_spikes, pairs, union_s=0.12):
    """Contact detections -> detections on bipolar pairs.

    A pair's detections are the union of its two contacts', with detections within `union_s` of
    the previous one kept once (one discharge seen on both contacts counts once). Returns
    ``channel`` (``"a-b"``), ``time_s``, and ``p_ied`` when the contact detections have it
    (AiED): the highest of the detections kept once. A "pair" of one contact ``(a,)`` - a channel
    referenced to a common average, not to a neighbour - is reported under its name, ``"a"``.

    >>> import pandas as pd
    >>> from seegma.preprocess import contacts_to_pairs
    >>> contact_spikes = pd.DataFrame({"channel": ["A1", "A2", "A3"], "time_s": [10.00, 10.02, 50.00]})
    >>> pairs = contacts_to_pairs(contact_spikes, [("A1", "A2"), ("A2", "A3")])
    >>> pairs.to_dict("records")                               # seen on A1 and A2 at once: once on A1-A2
    [{'channel': 'A1-A2', 'time_s': 10.0}, {'channel': 'A2-A3', 'time_s': 10.02}, {'channel': 'A2-A3', 'time_s': 50.0}]
    >>> contact_spikes["p_ied"] = [0.6, 0.9, 0.7]                # AiED's: the highest of those kept once
    >>> contacts_to_pairs(contact_spikes, [("A1", "A2")]).to_dict("records")
    [{'channel': 'A1-A2', 'time_s': 10.0, 'p_ied': 0.9}]
    >>> contacts_to_pairs(contact_spikes, [("A3",)]).to_dict("records")       # a contact referenced to the average
    [{'channel': 'A3', 'time_s': 50.0, 'p_ied': 0.7}]
    """
    import pandas as pd

    with_p = "p_ied" in contact_spikes.columns
    columns = ["channel", "time_s"] + (["p_ied"] if with_p else [])
    by = {c: (g.time_s.to_numpy(float), g.p_ied.to_numpy(float) if with_p else np.full(len(g), np.nan))
          for c, g in contact_spikes.groupby("channel")}
    empty = (np.array([]), np.array([]))
    rows = []
    for pair in pairs:
        t = np.concatenate([by.get(c, empty)[0] for c in pair])
        p = np.concatenate([by.get(c, empty)[1] for c in pair])
        order = np.argsort(t, kind="stable")
        keep, best, last = [], [], -np.inf
        for x, q in zip(t[order], p[order]):
            if x - last > union_s:
                keep.append(x)
                best.append(q)
                last = x
            else:
                best[-1] = np.fmax(best[-1], q)
        part = {"channel": "-".join(pair), "time_s": np.array(keep, float)}
        if with_p:
            part["p_ied"] = np.array(best, float)
        rows.append(pd.DataFrame(part, columns=columns))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
    return out.sort_values("time_s", kind="stable", ignore_index=True)


def detect_ieds_seeg(data, sfreq, ch_names, pairs, montage="bipolar", detector="janca", union_s=0.12,
                     n_jobs=1, return_contacts=False, **detector_kw):
    """IEDs on a chosen montage with a chosen detector, reported on bipolar pairs.

    The montage a detector sees and the channels an analysis uses need not be the same. Bipolar
    detection answers whether a discharge contaminates the analysed bipolar signal, but it is the
    least sensitive montage to a discharge with a broad field (one reaching both contacts of a pair
    cancels). A question about the discharge as a neural event -- does it disrupt behaviour? --
    wants the more sensitive common average, with the detections brought back to the pairs.
    On pink_absence (27 patients, 2026-09-29) the two montages gave the same answers with either
    detector.

    Parameters
    ----------
    data : (n_contacts, n_times) referential recording, in the unit the detector expects (µV for
        Janca's amplitude columns; AiED is scale-free).
    sfreq : sampling rate in Hz.
    ch_names : contact names, one per row of `data`.
    pairs : ``(a, b)`` contact-name pairs: the bipolar channels to report on (and, for
        ``montage="bipolar"``, to detect on). With ``car``/``cmr``, a channel made of one contact
        (``(a,)``: a grid referenced to its average) is reported under the contact's name.
    montage : ``"bipolar"``, ``"car"`` or ``"cmr"`` (see :func:`apply_montage`).
    detector : ``"janca"`` (:func:`detect_ieds_janca`) or ``"aied"`` (:func:`detect_ieds_aied`).
    union_s : merge time for events, and for a pair's two contacts.
    n_jobs : channels in parallel.
    return_contacts : for ``car``/``cmr``, also return the contact-level detections.
    detector_kw : passed to the detector (e.g. ``line_freq``, ``k1``, ``threshold``, ``model_path``).

    Returns
    -------
    spikes : DataFrame on pairs: ``channel`` (``"a-b"``), ``time_s``, plus the detector's own
        columns when it ran on the pairs themselves (``bipolar``).
    events : :func:`ied_events` of `spikes`.
    contact_spikes : with `return_contacts` (``car``/``cmr`` only; None for ``bipolar``).

    Four contacts, two minutes, a sharp 400 µV transient every 5 s on A1 and, smaller and inverted,
    on A2: 22 discharges, each seen on the two pairs that hold A1 or A2.

    >>> import numpy as np
    >>> from scipy.signal import butter, sosfiltfilt
    >>> from seegma.preprocess import detect_ieds_seeg
    >>> sfreq = 512
    >>> x = np.cumsum(np.random.default_rng(0).normal(0, 1, (4, 120 * sfreq)), axis=1)
    >>> x = 3 * sosfiltfilt(butter(2, 1.0, "high", fs=sfreq, output="sos"), x)        # background, µV
    >>> spike = 400 * np.exp(-0.5 * (np.arange(-30, 31) / 5.0) ** 2)
    >>> for second in np.arange(5, 115, 5):
    ...     i = int(second * sfreq)
    ...     x[0, i - 30:i + 31] += spike
    ...     x[1, i - 30:i + 31] -= 0.5 * spike
    >>> pairs = [("A1", "A2"), ("A2", "A3"), ("A3", "A4")]
    >>> spikes, events = detect_ieds_seeg(x, sfreq, ["A1", "A2", "A3", "A4"], pairs)
    >>> len(events), spikes["channel"].value_counts().sort_index().to_dict()
    (22, {'A1-A2': 22, 'A2-A3': 22})
    """
    if montage not in MONTAGES:
        raise ValueError(f"montage must be one of {MONTAGES}, got {montage!r}")
    if detector not in DETECTORS:
        raise ValueError(f"detector must be one of {DETECTORS}, got {detector!r}")
    det = detect_ieds_janca if detector == "janca" else detect_ieds_aied
    pairs = [tuple(p) for p in pairs]
    X, names = apply_montage(data, ch_names, montage, pairs)
    if montage == "bipolar":
        spikes, events = det(X, sfreq, ch_names=names, union_s=union_s, n_jobs=n_jobs, **detector_kw)
        return (spikes, events, None) if return_contacts else (spikes, events)
    missing = sorted({c for p in pairs for c in p} - set(names))
    if missing:
        raise ValueError(f"pairs name contacts not in ch_names: {missing[:5]}")
    cspk, _ = det(X, sfreq, ch_names=names, union_s=union_s, n_jobs=n_jobs, **detector_kw)
    spikes = contacts_to_pairs(cspk, pairs, union_s)
    events = ied_events(spikes, union_s)
    return (spikes, events, cspk) if return_contacts else (spikes, events)


def ied_channel_rates(spikes, minutes, channels, threshold=None):
    """Detections per minute on every channel, zeros included.

    A montage-wide "was there a discharge anywhere" flag is useless on a large
    sEEG montage: summed over 100+ channels, a detector's per-channel rate makes
    events almost continuous (on pink_absence, 47-174 a minute, flagging 70-100 %
    of trials). The unit that carries information is the channel: most fire
    rarely, and a tail of high-rate channels marks the irritative zone.

    Parameters
    ----------
    spikes : DataFrame with a ``channel`` column (:func:`detect_ieds_janca`).
    minutes : recording length the detections were made on.
    channels : every channel the detector ran on, so silent ones count as 0.
    threshold : optional rate (per minute) above which a channel is marked
        ``high_rate``.

    Notes
    -----
    Returns a DataFrame: ``channel``, ``n``, ``per_min`` and, with `threshold`,
    ``high_rate``.

    Examples
    --------
    >>> import pandas as pd
    >>> from seegma.preprocess import ied_channel_rates
    >>> spikes = pd.DataFrame({"channel": ["A1-A2"] * 30 + ["A2-A3"] * 4, "time_s": 0.0})
    >>> rates = ied_channel_rates(spikes, minutes=2.0, channels=["A1-A2", "A2-A3", "A3-A4"], threshold=6.5)
    >>> rates.to_dict('records')
    [{'channel': 'A1-A2', 'n': 30, 'per_min': 15.0, 'high_rate': True}, {'channel': 'A2-A3', 'n': 4, 'per_min': 2.0, 'high_rate': False}, {'channel': 'A3-A4', 'n': 0, 'per_min': 0.0, 'high_rate': False}]
    """
    import pandas as pd

    counts = spikes.groupby("channel").size() if len(spikes) else pd.Series(dtype=int)
    n = np.array([int(counts.get(c, 0)) for c in channels])
    out = pd.DataFrame({"channel": list(channels), "n": n, "per_min": n / float(minutes)})
    if threshold is not None:
        out["high_rate"] = out["per_min"] > threshold
    return out


VIGILANCE_STAGES = ("wake", "N1", "N2", "N3", "REM")


def ied_stage_counts(spikes, epochs, channels, keep=None, stages=VIGILANCE_STAGES):
    """The detections of each channel in each stage, and the minutes of each stage: what the rate of
    IEDs per stage is made of, kept apart so that the runs of a night add up before dividing.

    Parameters
    ----------
    spikes : DataFrame with ``channel`` and ``time_s`` (s, on the clock of `epochs`).
    epochs : DataFrame with ``onset``, ``duration`` (s) and ``stage`` (a label of `stages`), one row
        per epoch, not overlapping (the 30 s epochs of a night).
    channels : every channel the detector ran on, in the order of the rows returned.
    keep : optional boolean per epoch: only these count, both their detections and their minutes.
    stages : the labels counted, in this order; an epoch of another label counts nowhere, nor does a
        detection outside every epoch.

    Returns
    -------
    counts : DataFrame, one row per channel, one column per stage, of detections (int).
    minutes : Series indexed by stage, the minutes of the epochs counted.

    The rate is ``counts / minutes`` (NaN for a stage of no minute).

    >>> import pandas as pd
    >>> from seegma.preprocess.ied import ied_stage_counts
    >>> epochs = pd.DataFrame({"onset": [0.0, 30.0, 60.0], "duration": 30.0, "stage": ["wake", "N2", "N2"]})
    >>> spikes = pd.DataFrame({"channel": ["A1-A2", "A1-A2", "A1-A2", "B1-B2"], "time_s": [10.0, 40.0, 70.0, 95.0]})
    >>> counts, minutes = ied_stage_counts(spikes, epochs, ["A1-A2", "B1-B2"], stages=("wake", "N2"))
    >>> counts.to_dict("index"), minutes.to_dict()           # 95 s: after the last epoch, counted nowhere
    ({'A1-A2': {'wake': 1, 'N2': 2}, 'B1-B2': {'wake': 0, 'N2': 0}}, {'wake': 0.5, 'N2': 1.0})
    >>> counts, minutes = ied_stage_counts(spikes, epochs, ["A1-A2", "B1-B2"], keep=[True, True, False],
    ...                                    stages=("wake", "N2"))
    >>> counts.loc["A1-A2"].tolist(), minutes.tolist()        # the third epoch left out, its discharge too
    ([1, 1], [0.5, 0.5])
    """
    import pandas as pd

    stages = list(stages)
    onset = epochs["onset"].to_numpy(float)
    end = onset + epochs["duration"].to_numpy(float)
    label = epochs["stage"].astype(str).to_numpy()
    counted = np.ones(len(epochs), bool) if keep is None else np.asarray(keep, bool)
    if counted.shape != (len(epochs),):
        raise ValueError(f"keep: one value per epoch expected ({len(epochs)}), got {counted.shape}")
    minutes = pd.Series([float((end - onset)[counted & (label == s)].sum()) / 60 for s in stages],
                        index=stages, name="minutes")
    counts = pd.DataFrame(0, index=pd.Index(list(channels), name="channel"), columns=stages)
    if len(spikes) and len(epochs):
        order = np.argsort(onset, kind="stable")
        t = spikes["time_s"].to_numpy(float)
        k = np.searchsorted(onset[order], t, "right") - 1
        epoch = order[np.clip(k, 0, None)]
        inside = (k >= 0) & (t < end[epoch]) & counted[epoch]
        found = pd.DataFrame({"channel": spikes["channel"].to_numpy()[inside], "stage": label[epoch[inside]]})
        found = found[found["stage"].isin(stages) & found["channel"].isin(counts.index)]
        if len(found):
            table = found.groupby(["channel", "stage"]).size().unstack(fill_value=0)
            counts = counts.add(table.reindex(index=counts.index, columns=stages, fill_value=0), fill_value=0)
    return counts.astype(int), minutes


def check_ied_decision(decision, max_share=0.25, mad_k=3.0):
    """Refuse a rule ied_bad_channels does not know, or a setting its rule cannot use (in the pipeline:
    cfg.ied_decision, cfg.ied_max_share, cfg.ied_mad_k).

    >>> from seegma.preprocess.ied import check_ied_decision
    >>> check_ied_decision('share', max_share=0.25)
    """
    if decision not in IED_DECISIONS:
        raise ValueError(f"IED decision {decision!r}: expected one of {IED_DECISIONS}")
    if decision == 'share' and not (isinstance(max_share, (int, float)) and 0 < max_share < 1):
        raise ValueError(f"IED decision 'share' with max_share = {max_share!r}: expected the share of "
                         f"the channels (between 0 and 1, excluded) above which none is marked bad")
    if decision == 'relative' and not (isinstance(mad_k, (int, float)) and mad_k > 0):
        raise ValueError(f"IED decision 'relative' with mad_k = {mad_k!r}: expected a number of "
                         f"scaled MADs above 0")


def ied_bad_channels(rates, threshold, decision='absolute', max_share=0.25, mad_k=3.0):
    """The channels a rate of IEDs marks as epileptic, by one of three rules (IED_DECISIONS), and what
    decided it.

    rates : DataFrame with ``channel`` and ``per_min`` (:func:`ied_channel_rates`), every channel
        judged, those with no IED included.
    threshold : IEDs per minute from which a channel is bad.
    decision :
        ``'absolute'``  bad from `threshold` per minute.
        ``'share'``     the same, unless more than `max_share` of the channels reach it: then none is
                        bad. An epileptic zone is focal; that many channels at that rate is more
                        likely the noise of the recording, which the detector cannot tell from
                        discharges. The recording is left to the visual inspection.
        ``'relative'``  bad from `threshold` AND above the rates of this recording: log(1 + rate)
                        more than `mad_k` scaled MADs (1.4826 MAD, a standard deviation for normal
                        data) above their median. The log because most channels have almost no IED
                        and a few many: on the rates themselves the MAD is near 0, and every channel
                        above the median would be an outlier. A recording where every channel's rate
                        is raised raises the cut-off with it.

    Returns (bad, summary): the bad channels, in the order of `rates`, and a dict - ``share`` of the
    channels at or above `threshold`, ``cutoff`` the rate from which a channel is bad (`threshold`,
    or the relative cut-off when it is higher; None when 'share' marked none) and ``kept_all``, True
    when 'share' marked none because too many channels reached `threshold`.

    >>> import pandas as pd
    >>> from seegma.preprocess.ied import ied_bad_channels
    >>> quiet = pd.DataFrame({'channel': list('ABCDEFGHIJ'),
    ...                       'per_min': [0, 0, 0.1, 0.2, 0.3, 0.5, 1, 2, 8, 20]})
    >>> [ied_bad_channels(quiet, 6.5, rule)[0] for rule in ('absolute', 'share', 'relative')]
    [['I', 'J'], ['I', 'J'], ['I', 'J']]
    >>> noisy = quiet.assign(per_min=[0.5, 1, 2, 3, 5, 7, 8, 9, 12, 40])
    >>> [ied_bad_channels(noisy, 6.5, rule)[0] for rule in ('absolute', 'share', 'relative')]
    [['F', 'G', 'H', 'I', 'J'], [], []]
    >>> round(ied_bad_channels(noisy, 6.5, 'relative')[1]['cutoff'], 1)
    94.3
    """
    check_ied_decision(decision, max_share, mad_k)
    per_min = np.asarray(rates["per_min"], float)
    channels = list(rates["channel"])
    above = per_min >= threshold
    share = float(above.mean()) if len(per_min) else 0.0
    summary = {"share": share, "cutoff": float(threshold), "kept_all": False}
    if decision == 'share' and share > max_share:
        summary.update(cutoff=None, kept_all=True)
        return [], summary
    if decision == 'relative' and len(per_min):
        x = np.log1p(per_min)
        median = np.median(x)
        mad = 1.4826 * np.median(np.abs(x - median))
        summary["cutoff"] = max(float(threshold), float(np.expm1(median + mad_k * mad)))
    bad = [ch for ch, rate in zip(channels, per_min) if rate >= summary["cutoff"]]
    return bad, summary
