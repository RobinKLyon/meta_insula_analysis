"""Integrate TFR power in the frequency bands and analysis windows."""

import numpy as np
from scipy.integrate import trapezoid

from .parameters import BANDS


def integrate_frequency(data, freqs, bands=BANDS):
    # data : trials × times × freqs × channels
    data = np.asarray(data)
    result = {}
    for band, (fmin, fmax) in bands.items():
        mask = (freqs >= fmin) & (freqs <= fmax)
        if mask.sum() < 2:
            raise ValueError(f"Fréquences insuffisantes pour {band}")

        # Intégration fréquentielle : trials × times × channels
        try:
            result[band] = np.trapz(
                data[:, :, mask, :],
                x=np.asarray(freqs)[mask],
                axis=2,
            )/(fmax - fmin)  # Normalisation par la largeur de bande
        except AttributeError:
            result[band] = np.trapezoid(
                data[:, :, mask, :],
                x=np.asarray(freqs)[mask],
                axis=2,
            )/(fmax - fmin)  # Normalisation par la largeur de bande

    return result


def baseline_mask(times, t_min_baseline, t_max_baseline):
    return (times < t_max_baseline) & (times >= t_min_baseline)


def baseline_mean(data, times, t_min_baseline, t_max_baseline):
    baseline_times = baseline_mask(times, t_min_baseline, t_max_baseline)
    return np.mean(data[:, baseline_times, :, :], axis=1)


def baseline_std(data, times, t_min_baseline, t_max_baseline):
    baseline_times = baseline_mask(times, t_min_baseline, t_max_baseline)
    return np.std(data[:, baseline_times, :, :], axis=1)


def baseline_zscore(data, times, t_min_baseline, t_max_baseline):
    baseline_mean_values = baseline_mean(data, times, t_min_baseline, t_max_baseline)
    baseline_std_values = baseline_std(data, times, t_min_baseline, t_max_baseline)
    return (data - baseline_mean_values[:, np.newaxis, :, :]) / baseline_std_values[:, np.newaxis, :, :]


def baseline_div(data, times, t_min_baseline, t_max_baseline):
    baseline_mean_values = baseline_mean(data, times, t_min_baseline, t_max_baseline)
    return data / baseline_mean_values[:, np.newaxis, :, :]


def log_baseline_div(data, times, t_min_baseline, t_max_baseline):
    baseline_mean_values = baseline_mean(data, times, t_min_baseline, t_max_baseline)
    return np.log(data / baseline_mean_values[:, np.newaxis, :, :])


def get_baselined_data(data, times, t_baseline_min, t_baseline_max, baseline_type='div'):
    """
    Apply baseline correction to the data using the specified method.
    """
    if baseline_type == 'div':
        return baseline_div(data, times, t_baseline_min, t_baseline_max)
    elif baseline_type == 'zscore':
        return baseline_zscore(data, times, t_baseline_min, t_baseline_max)
    elif baseline_type == 'log_div':
        return log_baseline_div(data, times, t_baseline_min, t_baseline_max)
    elif baseline_type == 'raw':
        return data
    elif baseline_type == 'diff':
        baseline_mean_values = baseline_mean(data, times, t_baseline_min, t_baseline_max)
        return data - baseline_mean_values[:, np.newaxis, :, :]
    else:
        raise ValueError(f"Unknown baseline_type: {baseline_type}")


def integrate_trial_bands(cube, times, freqs, bands, target_times, baseline, baseline_min, baseline_max,
                          linear_ratio_from_db=False):
    """Integrate trial × time × frequency × channel power per trial and channel."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if linear_ratio_from_db and baseline in {"div", "log_div"}:
            cube = np.power(10., cube / 10.)
        cube = get_baselined_data(cube, times, baseline_min, baseline_max, baseline)
        signals = integrate_frequency(cube, freqs, bands)
    measures = {}
    for band, signal in signals.items():
        integral = trapezoid(signal[:, target_times], x=times[target_times], axis=1)
        integral[~np.isfinite(integral)] = np.nan
        measures[band] = integral
    return measures
