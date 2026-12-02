"""6. Cache BIDS-aligned bipolar multitaper power once per recording."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from math import gcd

import h5py
import mne
import numpy as np
from scipy.signal import resample_poly

from .bids_inputs import open_raw
from .common import atomic_target, file_version, fingerprint, source_uri
from .spectral_features import fit_epochs, model_signature, seegma_backend, spectral_fields, spectral_model
from src.spectral import Multitaper, grid, resample_filter


ALGORITHM = "mne-dpss-pblt-2"


def spectral_parameters(config):
    spectral = {key: value for key, value in config["tfr"].items() if key not in {"workers", "batch_size"}}
    return {**spectral, "input_scale": "physical_uv"}


@lru_cache(maxsize=4)
def estimator(fs, start, length, settings):
    return Multitaper(fs, start, length, dict(settings))


def epoch_samples(epoch, native):
    return round(epoch["tmin"] * native), round(epoch["tmax"] * native) + 1


def bipolar_blocks(raw, native, epoch, samples, pairs, batch_size):
    """Extract the same bipolar epochs for TFR, spectral fitting and fit inspection."""
    start, stop = epoch_samples(epoch, native)
    fs = epoch["sfreq"]
    divisor = gcd(fs, native)
    up, down = fs // divisor, native // divisor
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    name_index = {name: index for index, name in enumerate(names)}
    positive, negative = ([name_index[pair[pole]] for pair in pairs] for pole in (0, 1))
    if up != down:
        window = resample_filter(up, down, epoch["resample_half_length"], epoch["resample_kaiser_beta"])
    for first in range(0, len(samples), batch_size):
        block = slice(first, first + batch_size)
        anchors = samples[block]
        begin, end = int(anchors.min() + start), int(anchors.max() + stop)
        if begin < 0 or end > raw.n_times:
            raise ValueError(f"Requested epochs are outside the signal in {raw.filenames[0]}")
        data = raw.get_data(picks=names, start=begin, stop=end) * 1e6
        bipolar = data[positive] - data[negative]
        epochs = np.stack([bipolar[:, sample + start - begin:sample + stop - begin] for sample in anchors])
        if up != down:
            epochs = resample_poly(epochs, up, down, axis=-1, window=window)
        yield block, epochs


def compute_run(run, selected, events, config, root):
    bids = config["paths"]["bids"]
    target = run.output(root, bids, "desc-pbltbipolar_tfr.h5")
    epoch, settings = config["epoch"], spectral_parameters(config)
    files = sorted(set([*run.sources, run.input("channels.tsv"), run.input("events.tsv")]))
    signature = fingerprint({
        "algorithm": ALGORITHM, "mne": mne.__version__, "epoch": epoch, "tfr": settings,
        "sources": [file_version(path, bids) for path in files],
        "trials": events[["trial_id", "sample", "outcome_code"]].to_dict("records"),
    })
    options = spectral_model(config)
    if options:
        fit, backend = seegma_backend(config["paths"].get("seegma"))
        spec_signature = model_signature(options, backend)
        fields = spectral_fields(options)
    cached, cached_fit = [], False
    if target.exists():
        try:
            with h5py.File(target) as previous:
                required = {"power", "time", "frequency", "site_id", "trial_id", "sample", "outcome", "outcome_code"}
                if (previous.attrs.get("signature") == signature and required <= previous.keys()
                        and np.array_equal(previous["outcome"][:], events["outcome"].to_numpy(int))):
                    cached = previous["site_id"].asstr()[:].tolist()
                    if options and (group := previous.get("specparam")) is not None:
                        cached_fit = (group.attrs.get("signature") == spec_signature and set(fields) <= group.keys())
                    if set(selected).issubset(cached) and (not options or cached_fit):
                        return target, "reused"
        except (OSError, KeyError, ValueError):
            cached, cached_fit = [], False

    fs, native = epoch["sfreq"], run.fs
    start, stop = epoch_samples(epoch, native)
    length = ((stop - start) * fs + native - 1) // native
    missing = sorted(set(selected) - set(cached))
    sites = cached + missing
    if missing:
        kernel = estimator(fs, start / native, length, tuple(sorted(settings.items())))
        times, frequencies = kernel.times, kernel.frequencies
        freqs, _, _, _, bandwidths = grid(fs, start / native, length, settings)
        unsupported = freqs + bandwidths >= native / 2 if fs > native else np.zeros(len(freqs), dtype=bool)
        if not len(times):
            raise ValueError("The requested TFR window contains no time points")
    else:
        with h5py.File(target) as previous:
            times, frequencies = previous["time"][:], previous["frequency"][:]

    power_start = len(cached)
    spec_start = power_start if cached_fit or not options else 0
    raw_start = min(power_start, spec_start)
    pairs = [tuple(run.contacts[key] for key in run.pairs[site]) for site in sites[raw_start:]]
    samples = events["sample"].to_numpy(int)
    batch_size = config["tfr"]["batch_size"]

    with atomic_target(target) as temporary, h5py.File(temporary, "w") as output:
        output.attrs["signature"] = signature
        output.attrs["algorithm"] = ALGORITHM
        output.attrs["participant_id"] = run.subject
        output.attrs["power_unit"] = "dB re 1 µV²" if settings["power_db"] else "V²"
        output.attrs["montage"] = "positive-minus-negative before spectral power"
        output.attrs["native_sampling_frequency"] = native
        output.attrs["axes"] = "trial,site,frequency,time"
        output.attrs["sources"] = [source_uri(path, bids) for path in files]
        strings = h5py.string_dtype("utf-8")
        output.create_dataset("site_id", data=np.asarray(sites, dtype=object), dtype=strings)
        output.create_dataset("trial_id", data=events["trial_id"].to_numpy(object), dtype=strings)
        for column in ("sample", "outcome"):
            output.create_dataset(column, data=events[column].to_numpy(int))
        codes = events["outcome_code"]
        if codes.dtype.kind in "iu":
            output.create_dataset("outcome_code", data=codes.to_numpy(int))
        else:
            output.create_dataset("outcome_code", data=codes.astype(str).to_numpy(object), dtype=strings)
        output.create_dataset("time", data=times)
        output.create_dataset("frequency", data=frequencies)
        dimensions = (len(samples), len(sites), len(frequencies), len(times))
        power = output.create_dataset("power", shape=dimensions, dtype="float32", fillvalue=np.nan,
                                      chunks=(min(batch_size, len(samples)), 1, *dimensions[2:]), compression="lzf")
        if options:
            spectral = output.create_group("specparam")
            spectral.attrs["signature"] = spec_signature
            spectral.attrs["backend"] = json.dumps(backend)
            for field in fields:
                is_ok = field == "specparam_fit_ok"
                spectral.create_dataset(field, shape=dimensions[:2], dtype=bool if is_ok else "float32",
                                        fillvalue=False if is_ok else np.nan)
        if cached:
            with h5py.File(target) as previous:
                for first in range(0, len(samples), batch_size):
                    sl = slice(first, first + batch_size)
                    power[sl, :len(cached)] = previous["power"][sl]
                    if cached_fit:
                        for field in fields:
                            spectral[field][sl, :len(cached)] = previous["specparam"][field][sl]
        with open_raw(run.path) as raw:
            for block, epochs in bipolar_blocks(raw, native, epoch, samples, pairs, batch_size):
                if missing:
                    values = kernel(epochs[:, power_start - raw_start:])
                    values[:, :, unsupported] = np.nan
                    power[block, power_start:] = values
                if options:
                    fitted = fit_epochs(epochs[:, spec_start - raw_start:], start / native, fs, native, options, fit)
                    for field, values in fitted.items():
                        spectral[field][block, spec_start:] = values #les calculs se font ici
    if options and not missing:
        return target, "spectral_features_added"
    return target, "extended" if cached else "computed"


def compute_tfr(runs, selections, trial_tables, config, root):
    cohort = set(selections["site_id"])
    jobs, audit = [], []
    for run in runs:
        selected = sorted(run.pairs.keys() & cohort)
        events = trial_tables[run.key]
        included = events.loc[events["included"]].sort_values("sample")
        report = {
            "recording": run.key, "participant_id": run.subject, "selected_sites": len(selected),
            "feedback_rows": len(events), "included_trials": len(included),
            "matched_behavior": int(included["behavior_match"].sum()),
            "excluded": events.loc[~events["included"], "exclusion"].value_counts().to_dict(),
        }
        audit.append(report)
        if selected and not included.empty:
            jobs.append((run, selected, included, config, root, report))
        else:
            report["status"] = "no_selected_sites" if not selected else "no_valid_trials"
    if not jobs:
        raise ValueError("No recordings contain both selected sites and valid task epochs")
    paths = []
    with ProcessPoolExecutor(max_workers=config["tfr"]["workers"]) as pool:
        futures = [(pool.submit(compute_run, *job[:-1]), job[-1]) for job in jobs]
        for index, (future, report) in enumerate(futures, 1):
            path, status = future.result()
            report.update(status=status, tfr=path.relative_to(root).as_posix())
            paths.append(path)
            if index % 10 == 0 or index == len(futures):
                print(f"TFR: {index}/{len(futures)} recordings", flush=True)
    return paths, audit
