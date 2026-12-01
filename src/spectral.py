"""Historical DPSS multitaper using MNE windows at the requested time points."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from mne.time_frequency.multitaper import dpss_windows
from scipy.signal import firls


def grid(sfreq, start, n_samples, config):
    duration = n_samples / sfreq
    labels = config["first_frequency_hz"] * np.exp2(
        np.arange(config["frequency_points"]) * config["octave_step"]
    )
    frequencies = np.floor(labels * duration + 0.5) / duration
    if len(np.unique(frequencies)) != len(frequencies) or frequencies[-1] >= sfreq / 2:
        raise ValueError("Frequency grid has duplicate or above-Nyquist bins")
    step = config["time_step_samples"]
    centers = np.arange(0, n_samples, step)
    times = start + centers / sfreq
    keep = (times >= config["output_tmin"]) & (times <= config["output_tmax"])
    centers, times = centers[keep], times[keep]
    low = frequencies <= config["low_frequency_max_hz"]
    windows = np.where(low, config["low_cycles"] / frequencies, config["high_window_seconds"])
    smoothing = frequencies / config["smoothing_divisor"]
    high = ~low
    count = np.floor(2 * windows[high] * smoothing[high] - 1) + 1
    smoothing[high] = count / (2 * windows[high])
    return frequencies, times, centers, windows, smoothing


@dataclass
class KernelGroup:
    indices: np.ndarray
    weights: np.ndarray
    start_columns: np.ndarray
    counts: np.ndarray
    frequencies: list
    valid: np.ndarray


class Multitaper:
    def __init__(self, sfreq, start, n_samples, config):
        self.frequencies, self.times, centers, windows, smoothing = grid(sfreq, start, n_samples, config)
        self.power_db = config["power_db"]
        self.physical = config["input_scale"] == "physical_uv"
        self.demean = config["demean_epoch"]
        self.n_samples = n_samples
        self.centers = centers
        lengths = np.floor(windows * sfreq + 0.5).astype(int)
        by_length = defaultdict(list)
        self.taper_counts = []
        for index, (freq, win, half_band, length) in enumerate(zip(self.frequencies, windows, smoothing, lengths)):
            time_half_band = length * half_band / sfreq
            count = int(np.floor(2 * time_half_band + 0.5)) - 1
            if count < 1 or length > n_samples:
                raise ValueError(f"Invalid DPSS parameters at {freq:g} Hz")
            tapers, _ = dpss_windows(length, time_half_band, count, sym=True, low_bias=False)
            time = (np.arange(length) - (length - 1) / 2) / sfreq
            waves = tapers * np.exp(2j * np.pi * freq * time) * np.sqrt(2 / length)
            valid = (centers + 1 >= win * sfreq / 2) & (centers + 1 < n_samples - win * sfreq / 2)
            by_length[length].append((index, valid, waves[:, ::-1]))
            self.taper_counts.append(count)
        self.groups = []
        for length, group in by_length.items():
            ids, valid, waves = zip(*group)
            indices = centers[:, None] - (length - 1) // 2 + np.arange(length)
            cols = np.concatenate(waves, axis=0).T
            weights = np.hstack([cols.real, cols.imag]).astype(np.float32)
            counts = np.asarray([len(tapers) for tapers in waves], dtype=np.int32)
            self.groups.append(KernelGroup(
                np.clip(indices, 0, n_samples - 1), weights, np.r_[0, np.cumsum(counts[:-1])],
                counts, list(ids), np.asarray(valid).T,
            ))

    def __call__(self, data):
        """Return trial × channel × frequency × time."""
        shape = data.shape[:-1]
        data = np.asarray(data).reshape(-1, self.n_samples).astype(np.float32, copy=False)
        if self.demean:
            data = data - data.mean(axis=-1, dtype=np.float64, keepdims=True).astype(np.float32)
        power = np.full((*shape, len(self.frequencies), len(self.centers)), np.nan, dtype=np.float32)
        for group in self.groups:
            segments = data[:, group.indices].reshape(-1, group.indices.shape[-1])
            real, imag = np.split(segments @ group.weights, 2, axis=-1)
            mean = np.add.reduceat(real ** 2 + imag ** 2, group.start_columns, axis=-1) / group.counts.astype(np.float32)
            mean = mean.reshape(*shape, len(self.centers), -1)
            mean[..., ~group.valid] = np.nan
            if self.power_db:
                with np.errstate(divide="ignore", invalid="ignore"):
                    mean = 10 * np.log10(mean)
            elif self.physical:
                mean *= 1e-12  # µV² to V²
            power[..., group.frequencies, :] = mean.swapaxes(-1, -2)
        return power


@lru_cache(maxsize=8)
def resample_filter(up, down, half_length, beta):
    ratio = max(up, down)
    width = half_length * ratio
    cut = 1 / ratio
    fir = firls(2 * width + 1, [0, cut, cut, 1], [1, 1, 0, 0], fs=2) * np.kaiser(2 * width + 1, beta)
    return fir / fir.sum()
