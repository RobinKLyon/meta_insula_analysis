"""Call SEEGMA's spectral parametrization for the selected bipolar epochs."""

from functools import lru_cache
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from .common import fingerprint


BAND_POWER = "band_power"
FIT_COLUMNS = ("specparam_fit_ok", "specparam_r_squared")
APERIODIC = ("aperiodic_exponent", "aperiodic_offset")


def spectral_fields(options):
    return (*APERIODIC, *(f"periodic_{band}" for band in options["bands"]), *FIT_COLUMNS)


def band_power_source(config):
    source = config.get("intermediate", {}).get("band_power_source", "tfr")
    if source not in {"tfr", "seegma"}:
        raise ValueError("intermediate.band_power_source must be 'tfr' or 'seegma'")
    return source


def spectral_bands(config):
    settings = config.get("intermediate", {})
    bands = settings.get("specparam", {}).get("bands", {})
    with_band_power = BAND_POWER in settings.get("measures", [BAND_POWER])
    if with_band_power and (band_power_source(config) == "seegma" or settings.get("cache_band_peaks", False)):
        power_bands = config["integration"]["bands"]
        for name in bands.keys() & power_bands.keys():
            if bands[name] != power_bands[name]:
                raise ValueError(f"Band {name!r} has different bounds in integration.bands and intermediate.specparam.bands")
        return {**bands, **power_bands}
    return bands


def intermediate_measures(config):
    options = config.get("intermediate", {})
    sources = options.get("measures", [BAND_POWER])
    bands = config["integration"]["bands"]
    periodic = [f"periodic_{name}" for name in spectral_bands(config)]
    available = {BAND_POWER, *APERIODIC, *periodic}
    if not isinstance(sources, list) or not sources or len(set(sources)) != len(sources) or set(sources) - available:
        raise ValueError(f"intermediate.measures must select distinct values from {sorted(available)}")
    measures = [measure for source in sources for measure in (list(bands) if source == BAND_POWER else [source])]
    reserved = {"participant_id", "site_id", "trial_id", "sample", "outcome", "outcome_code", *FIT_COLUMNS}
    if not measures or len(set(measures)) != len(measures) or reserved.intersection(measures):
        raise ValueError("Intermediate measure names must be distinct and non-empty")
    return measures


def spectral_model(config):
    settings = config.get("intermediate", {})
    sources = settings.get("measures", [BAND_POWER])
    if sources == [BAND_POWER] and band_power_source(config) == "tfr" and not settings.get("cache_band_peaks", False):
        return None
    options = {
        "window": [0, 2], "fmin": 3, "fmax": 45, "segment_seconds": 2,
        "peak_width_limits": [1, 12], "max_n_peaks": 6,
        "min_r_squared": None,
        **settings.get("specparam", {}),
        "bands": spectral_bands(config),
    }
    epoch = config["epoch"]
    start, stop = options["window"]
    lo, hi = options["fmin"], options["fmax"]
    duration = options["segment_seconds"]
    if not epoch["tmin"] <= start < stop <= epoch["tmax"] or not 0 < duration <= stop - start:
        raise ValueError("The specparam window must be inside the epoch and at least as long as segment_seconds")
    if not 0 < lo < hi <= epoch["sfreq"] / 2 or (hi - lo) * duration < 3:
        raise ValueError("The specparam frequency range must fit the sampling rate and contain enough Welch bins")
    min_peak, max_peak = options["peak_width_limits"]
    if not 0 < min_peak <= max_peak or not isinstance(options["max_n_peaks"], int) or options["max_n_peaks"] < 0:
        raise ValueError("Invalid specparam peak widths or max_n_peaks")
    threshold = options["min_r_squared"]
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("specparam.min_r_squared must be between zero and one")
    for band, (low, high) in options["bands"].items():
        if not lo <= low < high <= hi or not band.replace("_", "").isalnum():
            raise ValueError(f"Specparam band {band!r} ({low:g}–{high:g} Hz) must be within {lo:g}–{hi:g} Hz "
                             "and use an alphanumeric name with optional underscores")
    return options


@lru_cache(maxsize=2)
def seegma_backend(source):
    if source:
        if source.is_file() and source.suffix.lower() == ".zip":
            with ZipFile(source) as archive:
                packages = [name for name in archive.namelist() if name.endswith("library/seegma/__init__.py")]
            if len(packages) != 1:
                raise ValueError(f"Expected a single SEEGMA library in {source}")
            library = source / packages[0].removesuffix("/seegma/__init__.py")
        elif (source / "library" / "seegma" / "__init__.py").is_file():
            library = source / "library"
        elif (source / "seegma" / "__init__.py").is_file():
            library = source
        else:
            raise FileNotFoundError(f"No SEEGMA library in {source}")
        sys.path.insert(0, str(library))
    try:
        import seegma
        import specparam
        from seegma.spectral import spectral_parameters
    except ImportError as exc:
        raise ImportError("Spectral measurements require SEEGMA and specparam in the TFR Python environment. "
                          "See configs/seegma/README.md.") from exc
    if source and not Path(seegma.__file__).is_relative_to(library):
        raise ValueError(f"A different SEEGMA package is already loaded: {seegma.__file__}")
    version = {"seegma": getattr(seegma, "__version__", "unknown"),
               "specparam": getattr(specparam, "__version__", "unknown"), "library": str(seegma.__file__)}
    identity = source if source and source.is_file() else Path(seegma.__file__).parent / "spectral" / "psd.py"
    if identity.is_file():
        stat = identity.stat()
        version.update(size=stat.st_size, modified_ns=stat.st_mtime_ns)
    return spectral_parameters, version


def model_signature(options, backend):
    return fingerprint({"options": options, "backend": backend, "method": "per_bipole_epoch_v1"})


def model_window(epochs, first_time, fs, options):
    start, stop = (round((time - first_time) * fs) for time in options["window"])
    return epochs[..., start:stop]


def fit_epochs(epochs, first_time, fs, native_fs, options, fit):
    """Use SEEGMA for the PSD and fit, with one spectrum per trial and bipole."""
    fields = spectral_fields(options)
    measurements = [name for name in fields if name not in FIT_COLUMNS]
    values = {name: np.full(epochs.shape[:2], np.nan, dtype=np.float32)
              for name in (*measurements, "specparam_r_squared")}
    values["specparam_fit_ok"] = np.zeros(epochs.shape[:2], dtype=bool)
    if options["fmax"] > native_fs / 2:
        return values
    windows = model_window(epochs, first_time, fs, options)
    kwargs = {key: options[key] for key in ("bands", "fmin", "fmax", "peak_width_limits", "max_n_peaks")}
    kwargs["n_per_seg"] = round(options["segment_seconds"] * fs)
    for index in np.ndindex(windows.shape[:2]):
        signal = windows[index]
        if not np.isfinite(signal).all() or not np.any(signal != signal[0]):
            continue
        result = fit(signal * 1e-6, fs, **kwargs)
        values["specparam_r_squared"][index] = result["r_squared"]
        threshold = options["min_r_squared"]
        if (not result["fit_ok"] or not np.isfinite(result["aperiodic_exponent"])
                or threshold is not None and not result["r_squared"] >= threshold):
            continue
        values["specparam_fit_ok"][index] = True
        for field in measurements:
            values[field][index] = result[field]
    return values
