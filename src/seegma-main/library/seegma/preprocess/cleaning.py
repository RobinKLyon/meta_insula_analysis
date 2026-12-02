"""
Repairing the samples of a recording and handling its units, before it is written anywhere.

Not cosmetic: a .dat holding NaNs cannot be written to EDF at all, and - for every format, TRC
included - a single extreme sample inflates the channelwise physical range written in an EDF header,
which destroys the effective 16-bit resolution of that channel for the whole recording.

    interpolate_invalid_samples   NaNs, then |x| > thresh: linear interpolation of the valid
                                  neighbours, reported per channel (seegma.log)
    get_unit_factors              per-channel conversion to Volts, non-voltage channels kept as they are
    check_amplitude_plausible     the declared unit, checked against the amplitude of iEEG
    remove_aux_channels           channels left out of a recording before any signal is read
    notch_line_noise              the line frequency and its harmonics, on a whole mne Raw

Provenance: preprocessing/functions/cleaning.py (Flore Boscher), the step01 part that does not
depend on the pipeline's channel declarations. Moved without log_path arguments (the
``seegma.preprocess.cleaning`` logger instead), and cfg.thresh_extremes is now the `thresh`
argument of interpolate_invalid_samples. remove_aux_channels takes the list of channels to drop,
which the pipeline decides (its get_aux_channels stays there, with the channel declarations).
notch_line_noise comes from preprocessing/functions/epochs.py (step05), cfg.line_freq an argument.
"""
import logging
from collections import Counter

import numpy as np

from ..log import segments_report, write_report

__all__ = ["interpolate_invalid_samples", "replace_extremes", "interp_nans", "voltage_unit_factor",
           "get_unit_factors", "check_amplitude_plausible", "remove_aux_channels",
           "notch_line_noise"]

logger = logging.getLogger(__name__)


# ======================================================================
# Invalid sample repair (NaNs + extreme values)
# ======================================================================

def interpolate_invalid_samples(data, ch_names, thresh, path_nans, path_extremes, idx_offset=0,
                                nan_collector=None, extreme_collector=None, keep_range=None):
    """Repair the invalid samples of one chunk: NaNs first (interp_nans), then extreme values
    (replace_extremes, |x| > `thresh`). Both are replaced by a linear interpolation of their valid
    neighbours and reported per channel in a CSV (path_nans / path_extremes).

    `data` is (n_channels, n_samples), already in VOLTS, like `thresh` (the pipeline passes
    cfg.thresh_extremes; see get_unit_factors), and is repaired in place.

    idx_offset / nan_collector / extreme_collector / keep_range: chunked-reporting convention, see
    replace_extremes' docstring (used by the pipeline's chunked export).
    """
    data = interp_nans(data, ch_names, path_nans, idx_offset=idx_offset,
                       collector=nan_collector, keep_range=keep_range)
    return replace_extremes(data, ch_names, thresh, path_extremes,
                            idx_offset=idx_offset, collector=extreme_collector, keep_range=keep_range)


def replace_extremes(data, ch_names, thresh, savepath, idx_offset=0, collector=None, keep_range=None):
    """
    Replace extreme values in a data array by a linear interpolation between the surrounding values.
    A channel with fewer than a quarter of valid samples cannot be interpolated and is set to 0: the
    report then marks it (`zeroed`, see seegma.log.segments_report), which is how the channels.tsv of
    the BIDS dataset can say so.

    Args:
        data (np.ndarray): data array of shape (n_channels, n_samples)
        ch_names (list): the name of each channel, for the report
        thresh (float or array): absolute threshold (same unit as the data, i.e. V) for extreme values
            detection, or one per channel; np.inf leaves a channel alone (the export passes it for the
            channels not in a voltage unit, a SpO2 in '%' or a pulse in bpm, see get_unit_factors)
        savepath (str): the report (see seegma.log.write_report), when no collector is given
        idx_offset (int): added to reported indices to express them in global (whole-recording) sample
            coordinates. Used when data is a chunk of a larger recording (the pipeline's chunked export).
        collector (list or None): if given, the per-chunk report DataFrame is appended to this list
            instead of being written directly to savepath (the caller writes one combined CSV at the end).
        keep_range (tuple or None): (lo, hi) in local (chunk) sample coordinates. Only extremes whose
            local index falls in [lo, hi) are included in the report, so that the overlap padding shared
            between adjacent chunks isn't double-counted. The correction itself is still applied to the
            whole array regardless of keep_range.

    Returns:
        np.ndarray: corrected data array

    >>> import numpy as np
    >>> from seegma.preprocess.cleaning import replace_extremes
    >>> x = np.array([[0.0, 1e-5, 5.0, 3e-5, 4e-5]])        # one aberrant sample, in V
    >>> collected = []
    >>> replace_extremes(x, ["A1"], thresh=1e-3, savepath=None, collector=collected)
    array([[0.e+00, 1.e-05, 2.e-05, 3.e-05, 4.e-05]])
    >>> collected[0].to_dict("records")
    [{'Channel': 'A1', 'start': 2, 'stop': 2, 'n_samples': 1}]
    """
    thresh = np.asarray(thresh, dtype=float)
    extremes = abs(data) > (thresh[:, None] if thresh.ndim else thresh)
    if thresh.ndim:         # for the log: the voltage threshold, which the export applies to all of them
        thresh = np.min(thresh)
    extremes_count = np.sum(extremes)
    # With a collector the data is one chunk of a recording: what is said here would come once per
    # chunk and per pass (72 times for a channel invalid throughout), so it stays in the log file and
    # the export says it once, from the merged report (seegma.io.export)
    chunked = collector is not None
    say = (lambda msg: logger.info(msg, extra={'to_console': False})) if chunked else logger.warning
    if extremes_count == 0:
        logger.info(f'Data does not contain any extreme value (> {thresh} V)', extra={'to_console': not chunked})
        return data
    else:
        say(f'Found {extremes_count} extreme values (> {thresh} V) in the data.')
        idx_extremes = []
        nb_extremes = []
        zeroed = set()
        for ind_ch, ch in enumerate(ch_names):
            data_ch = data[ind_ch]
            extreme_ch = extremes[ind_ch]
            idx = np.where(extreme_ch)[0]
            if keep_range is not None:
                lo, hi = keep_range
                idx_report = idx[(idx >= lo) & (idx < hi)]
            else:
                idx_report = idx
            idx_report = idx_report + idx_offset
            nb_extremes.append(len(idx_report))
            idx_extremes.append(idx_report)
            if len(idx)==0:
                continue
            logger.info(f'Found {len(idx)} extreme values in {ch} at indices {idx}', extra={'to_console': False})
            data_ch[extreme_ch] = np.nan # replace extreme values by NaNs
            valid_idx = np.where(~np.isnan(data_ch))[0]
            if len(valid_idx) < len(data_ch)/4:
                say(f"Channel {ch} cannot be interpolated (more than 3/4 of extreme values): setting it to 0")
                data[ind_ch] = 0
                zeroed.add(ch)
                continue
            data[ind_ch] = np.interp(np.arange(len(data_ch)), valid_idx, data_ch[valid_idx])

        extreme_res = segments_report(ch_names, idx_extremes, zeroed=zeroed)
        if collector is not None:
            collector.append(extreme_res)
        else:
            write_report(extreme_res, savepath)
    return data


def interp_nans(data, ch_names, path_nans, idx_offset=0, collector=None, keep_range=None):
    """
    Interpolate NaNs in a data array of shape (n_channels, n_samples).

    idx_offset, collector, keep_range: see replace_extremes docstring (same chunked-reporting
    convention, used by the pipeline's chunked export).
    """
    n_channels = len(ch_names)
    # With a collector the data is one chunk of a recording: what is said here would come once per
    # chunk and per pass, so it stays in the log file (the export says the total once)
    chunked = collector is not None
    nan_count = np.sum(np.isnan(data))
    if nan_count > 0:
        logger.info(f'Found {nan_count} NaNs in data', extra={'to_console': not chunked})
        nb_nans = []
        idx_nans = []
        # Iterate over channels
        for ind_ch in range(n_channels):
            data_ch = data[ind_ch, :] # Data of the current channel
            nan_mask = np.isnan(data_ch) # True if NaN
            idx = np.where(nan_mask)[0] # Indices of NaNs in the current channel
            if keep_range is not None:
                lo, hi = keep_range
                idx_report = idx[(idx >= lo) & (idx < hi)]
            else:
                idx_report = idx
            idx_report = idx_report + idx_offset
            nb_nans.append(len(idx_report)) # Save number of NaNs for each channel (in the reported range)
            idx_nans.append(idx_report) # Save idx NaNs for each channel (global coordinates)
            logger.info(f'Found {len(idx)} NaNs in {ch_names[ind_ch]} at indices {idx}', extra={'to_console': False})
            # Interpolate NaNs for each channel
            if len(idx) > 0:
                valid_idx = np.where(~nan_mask)[0]
                if len(valid_idx) > 0:
                    data_ch[idx] = np.interp(idx, valid_idx, data_ch[valid_idx])
                else:
                    data_ch[idx] = 0

                data[ind_ch, :] = data_ch

        nan_res = segments_report(ch_names, idx_nans)
        if collector is not None:
            collector.append(nan_res)
        else:
            write_report(nan_res, path_nans)
    else:
        logger.info('No NaN in data', extra={'to_console': not chunked})
    return data


# ======================================================================
# Units
# ======================================================================

def voltage_unit_factor(data_unit):
    """(factor to Volts, human-readable name) if `data_unit` is a VOLTAGE unit, else None.

    `data_unit` may be a string coming from a .dat header or an EDF physical dimension ('muV'/'uV'
    = microvolts — 'mu' stands for the micro symbol µ —, 'mV', 'V') or an mne unit_mul integer
    (0 = V, -3 = mV, -6 = uV).

    >>> from seegma.preprocess.cleaning import voltage_unit_factor
    >>> voltage_unit_factor('muV'), voltage_unit_factor(-3), voltage_unit_factor('%')
    ((1e-06, 'microvolts (µV)'), (0.001, 'millivolts (mV)'), None)

    Returning None rather than raising is what lets a recording hold non-voltage channels (a SpO2
    sensor in '%', a pulse rate in bpm) alongside the sEEG ones: see get_unit_factors. The single
    source of truth for what counts as a voltage unit, used by get_unit_factors (which tolerates
    the others).
    """
    u = str(data_unit).strip().lower()
    if data_unit == -6 or u in ('1muv', 'muv', 'uv', 'µv', 'microvolt', 'microvolts'):
        return 1e-6, 'microvolts (µV)'
    if data_unit == -3 or u in ('1mv', 'mv', 'millivolt', 'millivolts'):
        return 1e-3, 'millivolts (mV)'
    if data_unit == 0 or u in ('1v', 'v', 'volt', 'volts'):
        return 1.0, 'volts (V)'
    return None


def get_unit_factors(units, ch_names):
    """Per-channel unit handling, for a recording that mixes physical dimensions.

    Returns (factors, out_scale, units_out, is_voltage), one entry per channel:
        factors    : multiplier applied on read. To Volts for a voltage channel (so that
                     the extreme-value threshold, expressed in V, means the same thing for all of them);
                     1.0 for a non-voltage channel, whose samples are kept exactly as recorded.
        out_scale  : multiplier applied after cleaning, to reach the unit written in the EDF copy.
                     1e6 for a voltage channel (V -> µV), 1.0 for the others.
        units_out  : the physical dimension to declare per channel in the EDF header ('uV', or the
                     source's own dimension, truncated to the 8 characters EDF allows).
        is_voltage : which channels are voltages, for the checks that only make sense on those.

    A channel whose unit is not a voltage (a UAB SpO2 sensor in '%', a pulse rate in bpm) is NOT a
    reason to abort: it is kept, unconverted, and declared with its true unit, so the EDF copy stays
    readable and honest. Only a WARNING is logged, naming the channels that differ from the majority.
    """
    factors, out_scale, units_out, is_voltage = [], [], [], []
    for unit in units:
        volt = voltage_unit_factor(unit)
        if volt is None:
            factors.append(1.0)
            out_scale.append(1.0)
            units_out.append(str(unit).strip()[:8])
            is_voltage.append(False)
        else:
            factors.append(volt[0])
            out_scale.append(1e6)  # cleaned in V, written in µV
            units_out.append('uV')
            is_voltage.append(True)

    is_voltage = np.array(is_voltage)
    counts = Counter(str(u).strip().lower() for u in units)
    majority = counts.most_common(1)[0][0]
    odd = [(ch, str(u).strip()) for ch, u in zip(ch_names, units)
           if str(u).strip().lower() != majority]
    if odd:
        logger.warning(f"Channels do not all share the same unit. Majority: '{majority}' "
                       f"({counts[majority]}/{len(units)} channels). Differing: {odd}. Each channel "
                       f"is converted with its own factor and declared with its own unit in the EDF "
                       f"copy; the non-voltage ones are kept unconverted.")
    else:
        logger.info(f"All {len(units)} channels are in '{majority}'", extra={'to_console': False})
    if not is_voltage.any():
        logger.warning('No voltage channel among those kept: nothing will be converted to Volts')
    return np.array(factors), np.array(out_scale), units_out, is_voltage


def check_amplitude_plausible(data_volts, unit_name='volts (V)'):
    """Sanity check on the declared unit: once expressed in Volts, the median absolute amplitude of
    the first channel should be physiologically plausible for iEEG (~1-1000 uV). Only warns — a
    single unusual channel is not a reason to abort a multi-hour conversion.
    """
    med_uV = float(np.nanmedian(np.abs(data_volts[0]))) * 1e6
    if not (0.1 < med_uV < 5000):
        logger.warning(f"CAREFUL: with unit {unit_name}, the first channel's median amplitude is "
                       f"{med_uV:.3g} uV, which is unusual for iEEG (~1-1000 uV). Check the data unit.")
    else:
        logger.info(f'First channel median amplitude ~{med_uV:.1f} uV: consistent with iEEG data', extra={'to_console': False})
    return med_uV

# ======================================================================
# Channel selection
# ======================================================================

def remove_aux_channels(source, to_drop):
    """Drop the channels named in `to_drop` from a recording opened by
    seegma.io.export.open_recording. Returns the same dict, narrowed in place.

    The pipeline decides which ones (functions/cleaning.get_aux_channels: everything the anatomy file
    does not describe and cfg.dict_chans / cfg.stim_chans do not declare).

    Only the channel SELECTION ('ch_indices' / 'ch_names') is narrowed: no signal has been read yet,
    so an auxiliary channel is simply never read.

    Channel TYPES are deliberately not set here: EDF does not store them, so they would be lost in
    the copy anyway - step03 and step04 set them on reload (the pipeline's channels.set_channel_types).

    >>> import numpy as np
    >>> from seegma.preprocess.cleaning import remove_aux_channels
    >>> source = {'filepath': 'x.trc', 'ch_names': ['A1', 'C1', 'A2'], 'ch_indices': np.array([0, 1, 2])}
    >>> source = remove_aux_channels(source, ['C1'])
    >>> source['ch_names'], source['ch_indices'].tolist()
    (['A1', 'A2'], [0, 2])
    """
    ch_names = source['ch_names']
    to_drop = set(to_drop)
    logger.info(f'Found {len(to_drop)} auxiliary channels out of {len(ch_names)}: '
                f'they will never be read {sorted(to_drop)}', extra={'to_console': False})
    keep = [i for i, ch in enumerate(ch_names) if ch not in to_drop]
    if not keep:
        logger.error(f"Every channel of {source['filepath']} was classified as auxiliary "
                     f"(none of them is kept)")
        raise ValueError(f"Every channel of {source['filepath']} was classified as auxiliary "
                         f"(none of them is kept)")
    source['ch_indices'] = source['ch_indices'][keep]
    source['ch_names'] = [ch_names[i] for i in keep]
    logger.info(f'{len(keep)} channels kept', extra={'to_console': False})
    return source

# ======================================================================
# Line noise
# ======================================================================

def notch_line_noise(raw, line_freq):
    """Notch the line frequency (`line_freq`, Hz; cfg.line_freq in the pipeline) and its harmonics
    below Nyquist, in place, on an mne Raw. Returns it."""
    nyquist = raw.info['sfreq'] / 2
    freqs = np.arange(line_freq, nyquist, line_freq)
    logger.info(f'Notch filter at {freqs.tolist()} Hz (line frequency {line_freq} and its '
                f'harmonics below the {nyquist:g} Hz Nyquist)')
    raw.notch_filter(freqs, verbose='error')
    return raw
