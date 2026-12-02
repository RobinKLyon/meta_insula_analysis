"""
Triggers of a recording: read from its annotations, detected on its stimulus channels, and the
delays between the two measured.

    events_from_annotations       the triggers the recording file carries, named by a mapping
    events_from_stim_channels     the pulses of its analog stimulus channels (photodiode, trigger
                                  line, sound), made 0/1 by binarise_stim_channel
    analyse_triggers              every pair of trigger kinds compared: delay (one event, two
                                  sources: match_events_nearest) or interval (two moments of a
                                  trial: match_events_following), with tables and figures
    get_raw_task                  the experimental blocs of a recording, without what lies between

Provenance: preprocessing/functions/triggers.py (Flore Boscher). What changed on the way: no
log_path (the ``seegma.triggers`` logger); every cfg read is an argument - the trigger mapping,
the stimulus channels, the epoch window, the pairing tolerance (cfg.min_inter_events), the gap
between blocs; analyse_triggers no longer checks cfg.analyze_events_timings itself, its caller does;
_events_from_annotations and _events_from_stim_channels are public without their underscore;
matplotlib is imported where a figure is drawn. What stayed in the pipeline: get_events (which
joins the two sources under cfg), the choice of the epoching triggers, and the trial structure
(extract_good_trials, assign_trials), to be compared with seegma.io.align first.
"""
import itertools
import logging

import numpy as np
import pandas as pd

import mne
from .version import stamp

__all__ = ["events_from_annotations", "events_from_stim_channels", "binarise_stim_channel",
           "detect_stim_events", "analyse_triggers", "match_events_following",
           "match_events_nearest", "get_raw_task", "check_stim_options", "STIM_OPTIONS"]

logger = logging.getLogger(__name__)


# ======================================================================
# Where the triggers of a recording come from
# ======================================================================

def events_from_annotations(raw, mapping):
    """The triggers present as annotations of `raw` and named in `mapping` ({code: trigger name};
    cfg.original_mapping in the pipeline), as (events, {code: name}).

    The annotation DESCRIPTIONS do not have the same nature depending on the source format: step01
    writes the trigger NAME for a BCI2000 .dat (bci2000.read_dat_annotations) and the raw marker
    text - the trigger NUMBER - for a Micromed .trc (seegma.io.micromed.read_trc_annotations). Both
    conventions are tried here against `mapping`, so neither format is a special case for the caller.

    An empty result is not an error: a recording may carry its triggers only on stimulus channels.

    >>> import mne, numpy as np
    >>> from seegma.triggers import events_from_annotations
    >>> raw = mne.io.RawArray(np.zeros((1, 1000)), mne.create_info(['A1'], 100.0, 'seeg'), verbose=False)
    >>> _ = raw.set_annotations(mne.Annotations([1.0, 2.5, 4.0], 0.0, ['10', '20', '10']))
    >>> events, desc = events_from_annotations(raw, {10: 'stim', 20: 'response'})
    >>> events[:, [0, 2]].tolist(), desc
    ([[100, 10], [250, 20], [400, 10]], {10: 'stim', 20: 'response'})
    """
    if not mapping:
        logger.info("No trigger mapping (cfg.original_mapping): no trigger read from the annotations")
        return np.empty((0, 3), dtype=int), {}
    if len(raw.annotations) == 0:
        logger.info('The recording carries no annotation')
        return np.empty((0, 3), dtype=int), {}

    present = set(raw.annotations.description)
    by_number = {str(code): code for code in mapping}            # .trc: description = the number
    by_name = {str(name): code for code, name in mapping.items()}  # .dat: description = the name
    matched_number = present & set(by_number)
    matched_name = present & set(by_name)
    # A third convention: some formats store a marker TYPE alongside the description and mne joins
    # them, so a BrainVision 'stim_start' comes back as 'Comment/stim_start' and a stimulus marker as
    # 'Stimulus/S  1'. Matching on the part after the last '/' keeps ONE original_mapping working
    # whatever the file it was recorded in - which is the whole point of the registry.
    tail = {d: d.rsplit('/', 1)[-1].strip() for d in present if '/' in d}
    matched_tail = {d: by_name.get(t, by_number.get(t)) for d, t in tail.items()
                    if t in by_name or t in by_number}
    # Whichever convention this file uses; if both somehow match, the names are the explicit one
    if len(matched_name) >= len(matched_number) and matched_name:
        event_id = {d: by_name[d] for d in matched_name}
        logger.info(f'Annotations named after original_mapping: {sorted(matched_name)}', extra={'to_console': False})
    elif matched_number:
        event_id = {d: by_number[d] for d in matched_number}
        logger.info(f'Annotations numbered after original_mapping: {sorted(matched_number)}')
    elif matched_tail:
        event_id = matched_tail
        logger.info(f'Annotations carrying a marker type, matched on the part after the last "/": '
                    f'{sorted(matched_tail)}')
    else:
        logger.warning(f'The recording carries {len(raw.annotations)} annotations, none matching '
                       f'original_mapping (descriptions found: {sorted(present)[:10]}): no trigger '
                       f'read from them')
        return np.empty((0, 3), dtype=int), {}

    events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=False)
    desc = {code: mapping[code] for code in set(event_id.values())}
    logger.info(f'{len(events)} events read from the annotations: {desc}', extra={'to_console': False})
    return events, desc


def events_from_stim_channels(raw, stim_chans):
    """The triggers detected on the stimulus channels, as (events, {code: name}, details) - see
    detect_stim_events, and there for `stim_chans` (cfg.stim_chans in the pipeline).

    Skipped - with a log, not an error - when `stim_chans` is empty (no stimulus channel is recorded
    at this site) or when none of the channels it lists is present in this recording.
    """
    if not stim_chans:
        logger.info('No stimulus channel declared (cfg.stim_chans): no trigger detected on stimulus channels', extra={'to_console': False})
        return np.empty((0, 3), dtype=int), {}, {}
    listed = [ch for info in stim_chans.values() for ch in info['channel']]
    present = [ch for ch in listed if ch in raw.ch_names]
    if not present:
        logger.warning(f'None of the stimulus channels {listed} is present in this recording: '
                       f'no trigger detected on stimulus channels')
        return np.empty((0, 3), dtype=int), {}, {}
    logger.info(f'Detecting triggers on the stimulus channels {present}')
    events, desc, details = detect_stim_events(raw, stim_chans)
    if len(events) == 0:
        # The channels are there but flat (disconnected photodiode, unplugged trigger line): do not
        # declare codes that no event carries, or every consumer downstream would look for them.
        logger.warning(f'No trigger detected on the stimulus channels {present}: they are present '
                       f'in the recording but carry no usable pulse')
        return np.empty((0, 3), dtype=int), {}, {}
    return events, desc, details

# ======================================================================
# Stimulus channels
# ======================================================================

# An event this close (s) to the start or the end of the recording is reported as an edge, not a pulse
EDGE_EVENT_S = 0.1

# How an ANALOG stimulus channel (photodiode, trigger line, sound) is turned into pulses
STIM_ON_PERCENTILE = 99.9   # its "on" level: a pulse needs only 0.1 % of the recording to be found,
                            # and an artefact briefer than that does not move it
STIM_HYSTERESIS = (0.6, 0.4)  # a pulse starts above 60 % of the way from "off" to "on", ends below 40 %
STIM_GAP_S = 0.05           # a dip shorter than this inside a pulse (screen flicker) does not end it
STIM_MIN_S = 0.01           # a pulse shorter than this is a glitch
STIM_MIN_CONTRAST = 100     # "on" must stand this many baseline noise units above "off". A real
                            # pulse stands 1000+ above it; an unused line picking up a few uV of
                            # a neighbouring channel (crosstalk) stands 10-20 above it

# What an entry of `stim_chans` may set, beside 'channel' and 'event_value', to replace what
# binarise_stim_channel estimates - for a line the estimate gets wrong, such as a trigger line also
# carrying a sync wave (a 1 Hz square wave of +/-50 with 2-4 ms dips to -125 as the triggers: the
# percentiles then fall on the square wave, and STIM_MIN_S drops the dips)
STIM_OPTIONS = {
    'threshold': 'a fixed level, in the unit of the channel: a pulse is where the channel is beyond it',
    'polarity': "'positive' (pulses above the threshold or the resting level) or 'negative' (below)",
    'min_pulse_s': f'the shortest pulse kept, in seconds (default STIM_MIN_S = {STIM_MIN_S} s)',
}


def check_stim_options(name, info):
    """The options of one entry of `stim_chans` (STIM_OPTIONS), checked: ValueError naming what is
    wrong. A threshold needs its polarity: which side of it is a pulse.

    >>> from seegma.triggers import check_stim_options
    >>> check_stim_options("sound", {"channel": ["DC1"], "event_value": 4, "threshold": 2.5, "polarity": "positive"})
    >>> try:
    ...     check_stim_options("sound", {"channel": ["DC1"], "event_value": 4, "threshold": 2.5})
    ... except ValueError as error:
    ...     print("polarity" in str(error))
    True
    """
    unknown = sorted(set(info) - {'channel', 'event_value'} - set(STIM_OPTIONS))
    if unknown:
        raise ValueError(f'stim_chans[{name!r}]: unknown key(s) {unknown}. Possible: channel, '
                         f'event_value, ' + '; '.join(f'{k} ({v})' for k, v in STIM_OPTIONS.items()))
    polarity = info.get('polarity')
    if polarity not in (None, 'positive', 'negative'):
        raise ValueError(f"stim_chans[{name!r}]['polarity'] = {polarity!r}: expected 'positive' or "
                         f"'negative'")
    threshold = info.get('threshold')
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError(f"stim_chans[{name!r}]['threshold'] = {threshold!r}: expected a number")
        if polarity is None:
            raise ValueError(f"stim_chans[{name!r}]: a threshold needs its 'polarity' ('positive': "
                             f"pulses above it, 'negative': below)")
    min_s = info.get('min_pulse_s')
    if min_s is not None and (isinstance(min_s, bool) or not isinstance(min_s, (int, float))
                              or not min_s > 0):
        raise ValueError(f"stim_chans[{name!r}]['min_pulse_s'] = {min_s!r}: expected seconds, above 0")


def binarise_stim_channel(x, sfreq, threshold=None, polarity=None, min_pulse_s=None):
    """An analog stimulus channel as pulses: (0/1 array, description of the levels found).

    The two levels are estimated robustly - "off" is the median (the channel is off most of the
    time), "on" the STIM_ON_PERCENTILE-th percentile on the side the pulses go, which a few samples
    of artefact do not move, where the minimum and maximum would - and the threshold sits halfway,
    with hysteresis so that noise around it makes no extra edge. The side is the one that departs
    most from the median: a photodiode mounted the other way round gives negative pulses. Dips
    shorter than STIM_GAP_S inside a pulse are filled, pulses shorter than STIM_MIN_S dropped.
    All-zero when the channel holds no pulse (its "on" level is lost in its noise).

    What the estimate gets wrong can be set (STIM_OPTIONS, from the entry of stim_chans):
    `polarity` ('positive' or 'negative') the side of the pulses; `threshold` a fixed level - a
    pulse is wherever the channel is beyond it on that side, with no level estimated and no
    contrast required; `min_pulse_s` the shortest pulse kept, in place of STIM_MIN_S.

    >>> x = np.where(np.arange(1000) % 100 < 50, 50.0, -50.0)   # a 1 Hz square wave at 100 Hz...
    >>> x[[230, 630]] = -125.0                                  # ...and two 10 ms triggers below it
    >>> binary, levels = binarise_stim_channel(x, 100.0, threshold=-90, polarity='negative',
    ...                                        min_pulse_s=0.005)
    >>> np.flatnonzero(binary).tolist(), levels['polarity']
    ([230, 630], 'negative')

    >>> import numpy as np
    >>> from seegma.triggers import binarise_stim_channel
    >>> x = np.random.default_rng(0).standard_normal(1000) * 1e-6
    >>> x[200:250] += 1e-3; x[600:650] += 1e-3                # two 50-sample pulses
    >>> binary, levels = binarise_stim_channel(x, sfreq=100.0)
    >>> np.flatnonzero(np.diff(binary) == 1).tolist(), levels['polarity']
    ([199, 599], 'positive')
    """
    x = np.asarray(x, float)
    min_pulse_s = STIM_MIN_S if min_pulse_s is None else min_pulse_s
    if threshold is not None:
        # a level given: beyond it is a pulse, nothing estimated
        sign = 1.0 if polarity == 'positive' else -1.0
        binary = (sign * (x - threshold) > 0).astype(np.int64)
        info = {'off': np.median(x), 'on': threshold, 'polarity': polarity, 'contrast': np.inf,
                'threshold': threshold}
    else:
        off = np.median(x)
        high, low = np.percentile(x, STIM_ON_PERCENTILE), np.percentile(x, 100 - STIM_ON_PERCENTILE)
        if polarity is None:
            sign = 1.0 if high - off >= off - low else -1.0
        else:
            sign = 1.0 if polarity == 'positive' else -1.0
        y = sign * (x - off)                         # pulses upward, "off" at 0
        on = sign * ((high if sign > 0 else low) - off)
        noise = 1.4826 * np.median(np.abs(y))        # MAD of the channel, mostly its baseline
        info = {'off': off, 'on': off + sign * on, 'polarity': 'positive' if sign > 0 else 'negative',
                'contrast': on / noise if noise > 0 else np.inf}
        binary = np.zeros(len(y), dtype=np.int64)
        if not on > 0 or info['contrast'] < STIM_MIN_CONTRAST:
            return binary, info
        up, down = STIM_HYSTERESIS[0] * on, STIM_HYSTERESIS[1] * on
        # hysteresis: 1 above `up`, 0 below `down`, and in between the last state reached
        state = np.where(y > up, 1, np.where(y < down, 0, -1))
        last = np.where(state >= 0, np.arange(len(y)), 0)
        np.maximum.accumulate(last, out=last)
        binary = np.where(state[last] < 0, 0, state[last]).astype(np.int64)
    # fill the short dips inside a pulse, then drop the pulses too short to be one
    edges = np.diff(np.concatenate([[0], binary, [0]]))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    for stop, start in zip(stops[:-1], starts[1:]):
        if start - stop < STIM_GAP_S * sfreq:
            binary[stop:start] = 1
    edges = np.diff(np.concatenate([[0], binary, [0]]))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if stop - start < min_pulse_s * sfreq:
            binary[start:stop] = 0
    return binary, info


def detect_stim_events(raw, stim_chans_dict):
    """
    Detect events from a continuous channel using an adaptive quantile-based threshold method:
    each channel is made a 0/1 signal (binarise_stim_channel), whose rising edges mne.find_events
    reads as the onsets, and falling edges as the ends of the pulses.

        Args:
        -----
            raw: raw mne object
                Raw object obtained with load_data function
            stim_chans_dict: dict
                Dictionary where each key is a stimulus type (e.g., 'PD', 'trigs', 'sound')
                and each value is a dictionary with:
                - 'channel': list of str
                    List of possible channel names (e.g., ['C257', 'DC1']) from which events must be detected.
                - 'event_value': int
                    Event code to assign to this stimulus type.
                - optional, 'threshold', 'polarity', 'min_pulse_s': what binarise_stim_channel
                  would otherwise estimate (STIM_OPTIONS)
        Returns:
        --------
            (events, desc, details): the events array [onset, 0, code], {code: stimulus type},
            and {(onset sample, code): (channel, duration in s)} - the duration of each pulse,
            from its onset to the next falling edge, None when it is still up at the end.
    
    
    """

    ch_names = raw.ch_names
    for stim_type, stim_info in stim_chans_dict.items():
        check_stim_options(stim_type, stim_info)
    channel_to_info = {
        ch: (stim_type, stim_info['event_value'])
        for stim_type, stim_info in stim_chans_dict.items()
        for ch in stim_info['channel']
    }
    options = {ch: {k: stim_info[k] for k in STIM_OPTIONS if stim_info.get(k) is not None}
               for stim_info in stim_chans_dict.values() for ch in stim_info['channel']}
    stim_ch_names = [ch for ch in ch_names if ch in channel_to_info]
    if not stim_ch_names:
        logger.error('Could not find any channel corresponding to the stimulus channels declared (cfg.stim_chans)')
        raise ValueError('Could not find any channel corresponding to the stimulus channels declared (cfg.stim_chans)')
    # only the stimulus channels are read: the recording itself may be GBs of contacts
    data = raw.get_data(picks=stim_ch_names)

    events_all = np.empty((0,3), dtype=int) # Initialize events array 
    desc_all = {} # Itinitialize events description 
    details = {}  # (onset sample, code) -> (channel, duration in s)
    for ch in stim_ch_names:
        logger.info(f'Processing channel {ch}')
        stim_type, event_code = channel_to_info[ch]
        ind_ch = stim_ch_names.index(ch)
        sfreq = raw.info['sfreq']
        # The channel is ANALOG (a voltage that rises and falls with a slope, and noise): it is made
        # a clean 0/1 signal first - what mne.find_events is made for - rather than rescaled to its
        # minimum and maximum, which a single artefact would set (see binarise_stim_channel)
        binary, levels = binarise_stim_channel(data[ind_ch], sfreq, **options[ch])
        if 'threshold' in levels:
            logger.info(f"{ch}: pulses {levels['polarity']} of the threshold {levels['threshold']:g} "
                        f"given in stim_chans")
        else:
            logger.info(f"{ch}: off level {levels['off']:.3g}, on level {levels['on']:.3g} "
                        f"({levels['polarity']} pulses, {levels['contrast']:.0f} x its noise)")
        if not binary.any():
            logger.warning(f'{ch} ({stim_type}): no pulse stands out of its noise (on level only '
                           f"{levels['contrast']:.1f} x the noise, {STIM_MIN_CONTRAST} needed): no "
                           f'event detected on it')
            continue
        # first_samp MUST be carried over: a fresh RawArray starts at 0, so on a CROPPED recording
        # find_events would return samples counted from the crop, while events_from_annotations
        # counts from the start of the file (mne's convention, which mne.Epochs also expects).
        # Without this the two trigger sources are offset by first_samp and interleave wrongly.
        info = mne.create_info([ch], sfreq, 'stim')
        raw_ch = mne.io.RawArray(binary[np.newaxis].astype(float), info, first_samp=raw.first_samp,
                                 verbose=False)
        events = mne.find_events(raw_ch, stim_channel=ch, verbose=False)
        # Each pulse ends at its falling edge: how long it lasted (how long the screen really showed
        # the stimulus, for a photodiode). On a 0/1 signal there is exactly one per pulse.
        offsets = mne.find_events(raw_ch, stim_channel=ch, output='offset', verbose=False)[:, 0]
        for onset in events[:, 0]:
            after = offsets[offsets >= onset]
            details[(int(onset), int(event_code))] = (
                ch, float((after[0] - onset + 1) / sfreq) if len(after) else None)
        events[:, 2] = event_code
        logger.info(f'{len(events)} events detected on {ch} -> code {event_code} ({stim_type})')
        # A step at the very edge of the segment is the segment's edge, not a pulse: the channel
        # was already up where the copy starts (or ends). The event is kept, like every other one,
        # but named, so that it is not taken for a trigger
        margin = EDGE_EVENT_S * raw.info['sfreq']
        first, last = raw.first_samp, raw.first_samp + raw.n_times - 1
        at_edge = events[(events[:, 0] - first < margin) | (last - events[:, 0] < margin), 0]
        if len(at_edge):
            logger.warning(f'{len(at_edge)} event(s) of {ch} ({stim_type}) within {EDGE_EVENT_S} s of '
                           f'the recording start or end, at '
                           f'{[round(float(e - first) / raw.info["sfreq"], 3) for e in at_edge]} s: '
                           f'probably the channel already up at the edge of the period kept, not a '
                           f'trigger.')

        events_desc = {event_code: stim_type}
        events_all = np.concatenate((events_all, events),axis=0)
        desc_all = desc_all | events_desc
    
    events_all = events_all[events_all[:, 0].argsort()]

    return events_all, desc_all, details

# ======================================================================
# Timing of the triggers
# ======================================================================

def analyse_triggers(raw, events, event_desc, savepath, stim_chans, epoch_interval, tol):
    """Measure the delay between every pair of trigger sources the recording provides, and plot it.

    Three comparisons, each run only when the recording allows it - never dispatched on the
    acquisition site:
      - every STIMULUS CHANNEL against every ANNOTATION trigger: how long after the software's
        timestamp the screen (or the trigger line) really changed. An unrelated pair simply matches
        nothing, which the summary shows as 0 matched;
      - every PAIR of stimulus channels against each other;
      - the waveform of each stimulus channel around its own events, to check the pulse shape.

    Does nothing, with an info, when there is no stimulus channel: the annotations are then the only
    source and there is no delay to measure.

    The reference is deliberately NOT the trigger the analysis epochs on (cfg.trig_epochs in the
    pipeline), which for a UAB recording is a stimulus channel ('Photodiode'): it would leave the
    annotation triggers out of the comparison entirely. Every annotation trigger present is used.

    `events` and `event_desc` ({code: trigger name}) are the triggers of the recording (the pipeline's
    get_events); `stim_chans` declares its stimulus channels (detect_stim_events);
    `epoch_interval` (s) is the window of the waveform figures; `tol` (s) the tolerance of the
    'delay' pairing (match_events_nearest). The tables and figures are written beside `savepath`.

    A diagnostic of trigger quality, useful when a task is new and costly once it is known (a task
    with N trigger types makes N*(N-1)/2 comparisons and figures): the pipeline runs it only when
    cfg.analyze_events_timings is set.
    """
    import matplotlib.pyplot as plt
    sfreq = raw.info['sfreq']
    channel_to_info = {
        ch: (stim_type, stim_info['event_value'])
        for stim_type, stim_info in (stim_chans or {}).items()
        for ch in stim_info['channel']
    }
    stim_ch_names = [ch for ch in raw.ch_names if ch in channel_to_info]
    stim_codes = {channel_to_info[ch][1] for ch in stim_ch_names}
    present = sorted(int(c) for c in np.unique(events[:, 2]))
    if len(present) < 2:
        logger.info(f'Only one kind of trigger in this recording '
                    f'({[event_desc.get(c, c) for c in present]}): nothing to compare it against')
        return
    all_results = []
    res_summary = []

    # EVERY pair of triggers, whatever each one came from: a stimulus channel against an annotation
    # (how long after the software's timestamp the screen really changed), two stimulus channels
    # against each other, and two ANNOTATIONS against each other - which on a recording whose
    # triggers are only annotations, like a Micromed one, is the only comparison there is, and gives
    # for instance the distribution of stim_end - stim_start.
    logger.info(f'Comparing every pair of {[event_desc.get(c, c) for c in present]}')
    for code_a, code_b in itertools.combinations(present, 2):
        # Which question the pair asks. A stimulus channel records the SAME event as the annotation
        # it belongs to, so what matters there is the DELAY between the two - a few tens of ms, hence
        # the nearest match within `tol`. Two ANNOTATIONS are two different moments of
        # a trial (stim_start / stim_end), so what matters is the INTERVAL between them, which is
        # whatever the task makes it - 2 s here - and no tolerance would fit: each one is paired with
        # the next of the other kind.
        mode = 'delay' if (code_a in stim_codes or code_b in stim_codes) else 'interval'
        _compare_pair(events, event_desc, code_a, code_b, sfreq, savepath, all_results,
                      res_summary, mode, tol)

    # --- the pulse shape of each stimulus channel, around its own events
    for ch in stim_ch_names:
        stim_type, stim_code = channel_to_info[ch]
        events_ch = events[events[:, 2] == stim_code]
        if len(events_ch) == 0:
            logger.warning(f'No event on {ch} ({stim_type}): no waveform to plot')
            continue
        epoch = mne.Epochs(raw.copy().pick(ch), events_ch, tmin=epoch_interval[0],
                           tmax=epoch_interval[1], baseline=None, event_repeated='merge')
        epoch.drop_bad()        # an epoch running past either end of the recording is dropped here
        if len(epoch) == 0:
            # an empty figure (axes only) would look like a plotting failure: none is saved
            logger.warning(f'No waveform figure for {ch} ({stim_type}): none of its {len(events_ch)} '
                           f'event(s) has a complete epoch {epoch_interval} s inside the recording')
            continue
        plt.figure()
        for ep in epoch.get_data():
            plt.plot(epoch.times, ep.flatten())
        plt.axvline(0, linestyle=':', color='k')
        plt.title(f'{stim_type} ({ch}): {len(epoch)} of {len(events_ch)} events')
        stamp(plt.gcf())
        plt.savefig(savepath.replace('.csv', f'_{stim_type}.png'))
        plt.close()
        logger.info(f'Waveform of {ch} ({stim_type}) plotted over {len(epoch)} of its '
                    f'{len(events_ch)} events (those with a complete epoch)')

    detail = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame(
        columns=['comparison', 'mode', 'reference', 'other', 'status', 't_reference', 't_other',
                 'delay_ms'])
    detail.to_csv(savepath.replace('.csv', '_trigger_analysis.csv'), index=False)
    # Long, like the detailed table: one row per comparison, so a task with many triggers stays
    # readable instead of spreading 6 statistics x every pair across a single very wide row.
    summary_path = savepath.replace('.csv', '_delays_summary.csv')
    pd.DataFrame(res_summary, columns=['comparison', 'mode', 'reference', 'other', 'n_matched',
                                       'n_unmatched_reference', 'n_unmatched_other', 'median_ms',
                                       'mean_ms', 'std_ms', 'min_ms', 'max_ms', 'iqr_ms']
                 ).to_csv(summary_path, index=False)
    logger.info(f'{len(res_summary)} comparisons written to {summary_path}')


def _compare_pair(events, event_desc, code_a, code_b, sfreq, savepath, all_results,
                  res_summary, mode, tol):
    """One pair of triggers: statistics, a scatter plot, and every event appended to the detailed
    table. `mode` selects what is being measured - see analyse_triggers:
        'delay'    : the same event on two sources, paired by nearest match within
                     `tol` (s). An unrelated pair simply matches nothing.
        'interval' : two different moments of a trial, each paired with the NEXT event of the other
                     kind, with no tolerance - the interval is the measurement.
    """
    import matplotlib.pyplot as plt
    name_a = event_desc.get(code_a, str(code_a))
    name_b = event_desc.get(code_b, str(code_b))
    if mode == 'interval':
        delays, results_df = match_events_following(events, event_desc, code_a, code_b, sfreq)
    else:
        _, delays, results_df = match_events_nearest(events, event_desc, code_a, code_b,
                                                     sfreq, tol=tol)
    results_df['mode'] = mode
    all_results.append(results_df)

    delays_ms = np.array(delays) * 1000
    row = {'comparison': f'{name_b}_vs_{name_a}', 'mode': mode, 'reference': name_a,
           'other': name_b, 'n_matched': int(len(delays_ms)),
           'n_unmatched_reference': int((results_df.status == f'unmatched_{name_a}').sum()),
           'n_unmatched_other': int((results_df.status == f'unmatched_{name_b}').sum())}
    if len(delays_ms) == 0:
        logger.info(f'{name_b} vs {name_a} ({mode}): nothing paired - these two are unrelated, '
                    f'or one of them is missing')
        row.update(dict.fromkeys(('median_ms', 'mean_ms', 'std_ms', 'min_ms', 'max_ms', 'iqr_ms'),
                                 float('nan')))
        res_summary.append(row)
        return
    row.update(median_ms=float(np.nanmedian(delays_ms)), mean_ms=float(np.nanmean(delays_ms)),
               std_ms=float(np.nanstd(delays_ms)), min_ms=float(np.nanmin(delays_ms)),
               max_ms=float(np.nanmax(delays_ms)),
               iqr_ms=float(np.nanpercentile(delays_ms, 75)) - float(np.nanpercentile(delays_ms, 25)))
    res_summary.append(row)
    stats = row
    logger.info(f'{name_b} vs {name_a} ({mode}): {len(delays_ms)} paired, median '
                f'{stats["median_ms"]:.2f} ms, IQR {stats["iqr_ms"]:.2f} ms')

    plt.figure()
    plt.scatter(delays_ms, np.arange(len(delays_ms)), marker='+')
    plt.axvline(0, linestyle=':', color='k')
    plt.xlabel(f'{name_b} - {name_a} ({mode}, ms)')
    plt.ylabel('Trial index')
    plt.title(f'{name_b} vs {name_a}: median={stats["median_ms"]:.2f} ms, IQR={stats["iqr_ms"]:.2f} ms')
    stamp(plt.gcf())
    plt.savefig(savepath.replace('.csv', f'_{mode}_{name_b}_vs_{name_a}.png'))
    plt.close()


def match_events_following(events, event_desc, code_a, code_b, sfreq):
    """Pair each `code_a` event with the NEXT `code_b` event, for two different moments of a trial.

    Unlike match_events_nearest, there is no tolerance: the interval between stim_start and stim_end
    is the stimulus duration, whatever the task makes it - 2 s on consciousNap - so no fixed window
    could contain it. A code_a event whose next code_b comes after the FOLLOWING code_a is left
    unpaired: that trial has a start and no end, which is exactly what one wants to see rather than
    have bridged.

    Returns (intervals in seconds, the same long table match_events_nearest returns).

    >>> import numpy as np
    >>> from seegma.triggers import match_events_following
    >>> events = np.array([[100, 0, 1], [300, 0, 2], [500, 0, 1], [700, 0, 1], [900, 0, 2]])
    >>> intervals, table = match_events_following(events, {1: 'start', 2: 'end'}, 1, 2, sfreq=100.0)
    >>> [float(i) for i in intervals], table['status'].tolist()
    ([2.0, 2.0], ['matched', 'matched', 'unmatched_start'])
    """
    name_a = event_desc.get(code_a, str(code_a))
    name_b = event_desc.get(code_b, str(code_b))
    t_a = events[events[:, 2] == code_a, 0] / sfreq
    t_b = events[events[:, 2] == code_b, 0] / sfreq
    logger.info(f'match_events_following: {name_a}={code_a} -> {len(t_a)} events, '
                f'{name_b}={code_b} -> {len(t_b)} events')

    matched_a, matched_b, intervals = [], [], []
    used_b = set()
    for i, ta in enumerate(t_a):
        next_a = t_a[i + 1] if i + 1 < len(t_a) else np.inf
        after = np.where((t_b > ta) & (t_b < next_a))[0]
        after = [j for j in after if j not in used_b]
        if not after:
            continue
        j = after[0]
        matched_a.append(ta)
        matched_b.append(t_b[j])
        intervals.append(t_b[j] - ta)
        used_b.add(j)

    unmatched_a = [ta for ta in t_a if ta not in matched_a]
    unmatched_b = [t_b[j] for j in range(len(t_b)) if j not in used_b]
    logger.info(f'match_events_following: {len(matched_a)} paired, {len(unmatched_a)} {name_a} with '
                f'no following {name_b}, {len(unmatched_b)} {name_b} with no preceding {name_a}')

    comparison = f'{name_b}_vs_{name_a}'
    rows = [{'comparison': comparison, 'reference': name_a, 'other': name_b, 'status': 'matched',
             't_reference': ta, 't_other': tb, 'delay_ms': (tb - ta) * 1000}
            for ta, tb in zip(matched_a, matched_b)]
    rows += [{'comparison': comparison, 'reference': name_a, 'other': name_b,
              'status': f'unmatched_{name_a}', 't_reference': ta, 't_other': np.nan,
              'delay_ms': np.nan} for ta in unmatched_a]
    rows += [{'comparison': comparison, 'reference': name_a, 'other': name_b,
              'status': f'unmatched_{name_b}', 't_reference': np.nan, 't_other': tb,
              'delay_ms': np.nan} for tb in unmatched_b]
    results_df = pd.DataFrame(rows, columns=['comparison', 'reference', 'other', 'status',
                                             't_reference', 't_other', 'delay_ms'])
    return intervals, results_df


def match_events_nearest(events, event_desc, code_a, code_b, sfreq, tol):
    """Pair events from two stim channels by nearest-neighbour within tolerance.

    For each event in channel A, finds the temporally closest event in channel B
    within `tol` seconds. Returns a DataFrame with the matched latencies and the
    per-trial delay (B − A), plus a summary dict of unmatched counts.

    Parameters
    ----------
    events : np.ndarray, shape (N, 3)
        Combined events array (sample, 0, code) as returned by
        mne.events_from_annotations.
    event_desc : dict
        {code: trigger name}
    code_a, code_b : int
        Event codes for channels A and B respectively.
    sfreq : float
        Sampling frequency (Hz), used to convert sample indices to seconds.
    tol : float
        Matching tolerance in seconds.  Events further apart than this are
        treated as unmatched.

    Returns
    -------
    selected_events : np.ndarray
        The matched events of both triggers, sorted by sample.
    delays : list
        t_b - t_a, in seconds, for every matched pair.
    results_df : pd.DataFrame
        One row per event, in long format: ``comparison``, ``reference``, ``other``, ``status``
        (matched / unmatched_<name>), ``t_reference``, ``t_other``, ``delay_ms``. An unmatched event
        is one with no event of the other trigger within `tol` seconds.

    >>> import numpy as np
    >>> from seegma.triggers import match_events_nearest
    >>> events = np.array([[100, 0, 10], [102, 0, 30], [500, 0, 10], [900, 0, 30]])
    >>> _, delays, table = match_events_nearest(events, {10: 'stim', 30: 'PD'}, 10, 30, 100.0, tol=0.1)
    >>> [round(float(d), 3) for d in delays], table['status'].tolist()
    ([0.02], ['matched', 'unmatched_stim', 'unmatched_PD'])
    """

    events_a = events[events[:, 2] == code_a, :]
    events_b = events[events[:, 2] == code_b, :]
    t_a = events_a[:,0] / sfreq
    t_b = events_b[:,0] / sfreq
    val_a = event_desc.get(code_a, str(code_a))
    val_b = event_desc.get(code_b, str(code_b))
    logger.info(f'match_events_nearest: {val_a}={code_a} → {len(t_a)} events, '
                f'{val_b}={code_b} → {len(t_b)} events, maximal interval={tol} s')

    matched_a, matched_b, delays = [], [], []
    matched_events_a = np.empty((0, 3), dtype=int)
    matched_events_b = np.empty((0, 3), dtype=int)
    used_a, used_b = set(), set()

    for i, ta in enumerate(t_a):
        if len(t_b) == 0:
            break
        diffs = np.abs(t_b - ta)
        idx = int(np.argmin(diffs))  # Index of the minimal value in diffs
        if diffs[idx] <= tol and idx not in used_b:
            matched_a.append(ta)
            matched_b.append(t_b[idx])
            matched_events_a = np.vstack([matched_events_a, events_a[i, :]])
            matched_events_b = np.vstack([matched_events_b, events_b[idx, :]])
            delays.append(t_b[idx] - ta)
            used_a.add(i)
            used_b.add(idx)

    selected_events = np.concatenate((matched_events_a, matched_events_b), axis=0)
    selected_events = selected_events[selected_events[:, 0].argsort()]

    # Tracked by INDEX rather than by comparing times: two events can legitimately share a timestamp,
    # and matching floats by equality would drop them both.
    unmatched_a = [t_a[i] for i in range(len(t_a)) if i not in used_a]
    unmatched_b = [t_b[i] for i in range(len(t_b)) if i not in used_b]
    logger.info(f'match_events_nearest: {len(matched_a)} matched, '
                f'{len(unmatched_a)} unmatched {val_a}, {len(unmatched_b)} unmatched {val_b}')

    # LONG format: one row per event, every row carrying the comparison it belongs to. The previous
    # wide layout named its columns after the trigger ('t_Photodiode', 'unmatched_Audio_start'...),
    # so a trigger taking part in several comparisons had its column silently overwritten by the last
    # one - a column could end up empty while the comparison it seemed to describe had matched fine.
    comparison = f'{val_b}_vs_{val_a}'
    rows = [{'comparison': comparison, 'reference': val_a, 'other': val_b, 'status': 'matched',
             't_reference': ta, 't_other': tb, 'delay_ms': (tb - ta) * 1000}
            for ta, tb in zip(matched_a, matched_b)]
    rows += [{'comparison': comparison, 'reference': val_a, 'other': val_b,
              'status': f'unmatched_{val_a}', 't_reference': ta, 't_other': np.nan,
              'delay_ms': np.nan} for ta in unmatched_a]
    rows += [{'comparison': comparison, 'reference': val_a, 'other': val_b,
              'status': f'unmatched_{val_b}', 't_reference': np.nan, 't_other': tb,
              'delay_ms': np.nan} for tb in unmatched_b]
    results_df = pd.DataFrame(rows, columns=['comparison', 'reference', 'other', 'status',
                                             't_reference', 't_other', 'delay_ms'])

    return selected_events, delays, results_df

# ======================================================================
# Experimental blocs
# ======================================================================

def get_raw_task(raw, min_inter_bloc, margin=5):
    """Concatenate the experimental blocs (segments of annotations separated by more than
    `min_inter_bloc` seconds; cfg.min_inter_bloc in the pipeline), keeping a `margin` (5 s by default) of signal before/after the
    first/last trigger of each bloc. The margin keeps the concatenation 'boundary' marker in the
    padding rather than on top of a stimulus trigger, and never crops between triggers.
    """
    onsets = raw.annotations.onset
    if len(onsets) == 0:
        logger.warning('No annotations to define blocs; returning raw unchanged')
        return raw
    diff_onsets = np.diff(onsets)
    boundaries = np.where(diff_onsets > min_inter_bloc)[0]  # index of the last trigger of a bloc
    start_idx = np.insert(boundaries + 1, 0, 0)           # first trigger of each bloc
    end_idx = np.append(boundaries, len(onsets) - 1)      # last trigger of each bloc (incl. the last bloc)
    logger.info(f'{len(start_idx)} experimental block(s) found (gaps over {min_inter_bloc} s), kept '
                f'with {margin} s either side', extra={'to_console': False})
    task_blocs = []
    for ind_start, ind_end in zip(start_idx, end_idx):
        tmin = max(0.0, onsets[ind_start] - margin)
        tmax = min(raw.times[-1], onsets[ind_end] + margin)
        task_blocs.append(raw.copy().crop(tmin=tmin, tmax=tmax))
    raw_task = mne.concatenate_raws(task_blocs)
    return raw_task
