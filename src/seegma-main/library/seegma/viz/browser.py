"""What mne's browser needs to show a recording readably: a display scale per channel type.

Provenance: preprocessing/functions/bids.py (_estimate_display_scalings; Flore Boscher), without
log_path (the ``seegma.viz.browser`` logger); mne is imported when it is called.
"""
import logging

import numpy as np

__all__ = ["DISPLAY_HIGHPASS", "estimate_display_scalings"]

logger = logging.getLogger(__name__)

# The browser displays the signal high-passed at this frequency. The SAME value is used to estimate
# the display scalings, so that the amplitude the scaling is computed on is the amplitude actually
# shown: a recording with slow drift (a nap, a night) has a raw amplitude several times larger than
# its high-passed one, and scaling on the raw signal flattens every trace.
DISPLAY_HIGHPASS = 1.0  # Hz


def estimate_display_scalings(raw, n_windows=20, win_sec=10, l_freq=DISPLAY_HIGHPASS):
    """Estimate a per-channel-type display scaling from a BOUNDED number of windows of the recording.

    Sampling a few windows (instead of reading the whole file) keeps memory and time bounded whatever
    the recording length — essential for long / heavy sleep and iEEG files. `raw` is an mne Raw,
    preloaded or not.

    Each window is high-passed at `l_freq` first, because that is what the viewer shows: without it
    the scale carries the slow drift that the display filters out, and every trace comes out flat.
    The scale of a type is then the MEDIAN over its channels of their 99th percentile of |signal|:
    the median makes it insensitive to the few very noisy channels the inspection is there to find,
    which a mean would let dominate the whole display. Channels already marked bad are left out for
    the same reason.

    Returns a {ch_type: scale} dict, or 'auto' if the estimation fails so that MNE falls back to its
    own (also memory-safe) automatic scaling.

    >>> import mne
    >>> import numpy as np
    >>> from seegma.viz import estimate_display_scalings
    >>> mne.set_log_level("ERROR")
    >>> rng = np.random.default_rng(0)
    >>> data = np.r_[rng.normal(0, 50e-6, (6, 60 * 256)), rng.normal(0, 10e-6, (2, 60 * 256))]      # 6 sEEG, 2 scalp EEG
    >>> info = mne.create_info([f"A{k}" for k in range(1, 7)] + ["Fz", "Cz"], 256.0, ["seeg"] * 6 + ["eeg"] * 2)
    >>> scalings = estimate_display_scalings(mne.io.RawArray(data, info), n_windows=5)
    >>> sorted(scalings), bool(scalings["seeg"] > 3 * scalings["eeg"])                 # one scale per type, for raw.plot(scalings=...)
    (['eeg', 'seeg'], True)
    """
    import mne

    try:
        win = max(1, int(raw.info['sfreq'] * win_sec))
        if raw.n_times <= win:
            starts = np.array([0])
        else:
            starts = np.unique(np.linspace(0, raw.n_times - win, n_windows).astype(int))
        scalings = {}
        all_types = raw.get_channel_types()
        bads = set(raw.info['bads'])
        for ch_type in sorted(set(all_types)):
            # every type actually displayed gets its own scale - eeg, eog and emg do not live at the
            # same amplitude as the intracranial contacts, and one scale for all would flatten them
            picks = [i for i, t in enumerate(all_types)
                     if t == ch_type and raw.ch_names[i] not in bads]
            if len(picks) == 0:
                continue
            per_window = []
            for start in starts:
                stop = min(int(start) + win, raw.n_times)
                data_chunk = raw.get_data(picks=picks, start=int(start), stop=stop)
                if l_freq:
                    data_chunk = mne.filter.filter_data(data_chunk, raw.info['sfreq'], l_freq=l_freq,
                                                        h_freq=None, verbose='ERROR')
                per_window.append(np.percentile(np.abs(data_chunk), 99, axis=1))  # one value per channel
                del data_chunk
            if not per_window:
                continue
            per_channel = np.mean(per_window, axis=0)
            alive = per_channel[per_channel > 0]  # a dead channel would scale everything to zero
            if not len(alive):
                continue
            # Which channel the scale is taken from. With MANY channels of a type, the median is
            # representative and the few that overflow their lane are exactly the ones the inspection
            # is looking for. With FEW - the scalp channels, 2 or 3 of them - there is no majority to
            # speak of: one bad channel drags the median with it and flattens the others (an EOG pair
            # of 6400 and 132 uV scales both at 3250, and the good one occupies 4% of its lane). The
            # quietest is taken instead, so every one of them is readable and the loud one overflows,
            # which is precisely what should catch the eye.
            scalings[ch_type] = float(alive.min() if len(alive) < 5 else np.median(alive))
            logger.info(f'{ch_type}: {len(alive)} channels, 99th percentile from '
                        f'{alive.min() * 1e6:.1f} to {alive.max() * 1e6:.1f} uV -> displayed at '
                        f'{scalings[ch_type] * 1e6:.1f} uV '
                        f'({"quietest" if len(alive) < 5 else "median"})', extra={'to_console': False})
        logger.info(f'Display scalings per channel type, on {len(starts)} x {win_sec}s windows '
                    f'{f"high-passed at {l_freq} Hz" if l_freq else "as filtered for the display"}: '
                    f'{scalings}')
        return scalings if scalings else 'auto'
    except Exception as e:  # MemoryError included — never let scaling estimation crash a run
        logger.warning(f"Could not estimate per-type scalings ({e}); using MNE automatic scaling ('auto')")
        return 'auto'
