"""
Read *only* the Micromed TRC header: sampling rate, trigger table, segment table.

No EEG sample is ever read. The header sits in the first `BOData` bytes of the
file (~650 kB for these recordings, against 0.2-1.9 GB of data), so a whole
cohort can be surveyed over a network share in seconds.

Offsets follow the System Plus Evolution "header type 4" layout, cross-checked
against micromed_io.in_out._read_header.

To read the SIGNAL of a .TRC in bounded memory, see :mod:`seegma.io.micromed`
(through micromed_io).

No patient-identifying field (name, surname, date of birth) is parsed here, by
design: the module is meant to be safe to run on a clinical share and to have
its output pasted into a report.
"""

import os
from struct import unpack

import numpy as np

N_ZONES = 15
ZONE_TABLE_OFFSET = 176  # first zone descriptor: 8-byte name, uint32 pos, uint32 len


def read_trc_header(path):
    """Return sfreq, geometry, trigger table and segment table of a TRC file.

    Returns a dict with:
        sfreq, n_chan, n_bytes, n_samples, duration_s
        trigger : structured array with fields ('sample' u4, 'code' u2)
        segments: structured array of the TRONCA zone, non-empty only if the
                  recording was truncated or paused - which would break any
                  sample-to-wall-clock mapping, so it must always be checked.

    Not run by the test suite, which has no Micromed file:

    >>> from seegma.io import read_trc_header, stim_pairs
    >>> header = read_trc_header("sub-01/ses-01/recording.TRC")   # doctest: +SKIP
    >>> sorted(header)                                            # doctest: +SKIP
    >>> onsets, durations, unpaired = stim_pairs(header)          # doctest: +SKIP
    """
    with open(path, "rb") as fh:
        head = fh.read(8192)
        i = 138
        bodata = unpack("I", head[i:i + 4])[0]; i += 4
        n_chan = unpack("H", head[i:i + 2])[0]; i += 2
        i += 2                                          # multiplexer
        s_freq = unpack("H", head[i:i + 2])[0]; i += 2
        n_bytes = unpack("H", head[i:i + 2])[0]
        fh.seek(0)
        buf = fh.read(bodata)                           # header only, no data

    zones, i = {}, ZONE_TABLE_OFFSET
    for _ in range(N_ZONES):
        name, pos, length = unpack("8sII", buf[i:i + 16]); i += 16
        zones[name.decode("iso-8859-1").strip()] = (pos, length)

    pos, length = zones["TRIGGER"]
    dt = np.dtype([("sample", "u4"), ("code", "u2")])
    trig = np.frombuffer(buf[pos:pos + length], dtype=dt, count=length // dt.itemsize)
    trig = trig[trig["sample"] != 0xFFFFFFFF]           # 0xFFFFFFFF pads the zone
    trig = np.sort(trig, order="sample")

    pos, length = zones["TRONCA"]
    dt = np.dtype([("time_in_samples", "u4"), ("sample", "u4")])
    seg = np.frombuffer(buf[pos:pos + length], dtype=dt, count=length // dt.itemsize)
    seg = seg[~((seg["time_in_samples"] == 0) & (seg["sample"] == 0))]

    n_samples = (os.path.getsize(path) - bodata) // (n_chan * n_bytes)
    return dict(path=path, sfreq=float(s_freq), n_chan=n_chan, n_bytes=n_bytes,
                n_samples=int(n_samples), duration_s=n_samples / float(s_freq),
                trigger=trig, segments=seg)


def stim_pairs(header, on_code=4, off_code=8):
    """Split the trigger stream into sound onsets, offsets, and leftovers.

    Returns (onsets, durations, unpaired_onsets) in seconds. `durations[k]` is
    NaN where onset k has no following offset before the next onset.

    The paradigm sends one onset and one offset per trial, but the psychometric
    recordings also contain the soundtest's intensity-change codes, and a few
    onsets in every patient are unpaired. Nothing here assumes the stream is
    regular: that assumption is exactly what breaks position-based matching.

    >>> import numpy as np
    >>> from seegma.io import stim_pairs
    >>> trigger = np.array([(512, 4), (768, 8), (2048, 4), (3072, 4), (3328, 8)], dtype=[("sample", int), ("code", int)])
    >>> header = {"sfreq": 512.0, "trigger": trigger}           # as read_trc_header returns them: code 4 onset, 8 offset
    >>> onsets, durations, unpaired = stim_pairs(header)
    >>> onsets.tolist(), durations.tolist(), unpaired.tolist()       # the second onset has no offset
    ([1.0, 4.0, 6.0], [0.5, nan, 0.5], [4.0])
    """
    t = header["trigger"]
    sec = t["sample"].astype(float) / header["sfreq"]
    code = t["code"]
    keep = (code == on_code) | (code == off_code)
    sec, code = sec[keep], code[keep]

    onsets, durs, unpaired = [], [], []
    i = 0
    while i < len(code):
        if code[i] != on_code:
            i += 1
            continue
        if i + 1 < len(code) and code[i + 1] == off_code:
            onsets.append(sec[i]); durs.append(sec[i + 1] - sec[i]); i += 2
        else:
            onsets.append(sec[i]); durs.append(np.nan); unpaired.append(sec[i]); i += 1
    return np.array(onsets), np.array(durs), np.array(unpaired)


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        h = read_trc_header(p)
        on, dur, unp = stim_pairs(h)
        codes = dict(zip(*[a.tolist() for a in np.unique(h["trigger"]["code"],
                                                         return_counts=True)]))
        print(f"{os.path.basename(p)}")
        print(f"   fs={h['sfreq']:.0f} Hz  n_chan={h['n_chan']}  "
              f"duration={h['duration_s'] / 60:.1f} min  TRONCA segments={len(h['segments'])}")
        print(f"   trigger codes={codes}")
        print(f"   sound onsets={len(on)}  of which unpaired={len(unp)}")
