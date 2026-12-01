"""6. Cache BIDS-aligned bipolar multitaper power once per recording."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import gcd

import h5py
import mne
import numpy as np
from scipy.signal import resample_poly

from .bids_inputs import open_raw
from .common import atomic_target, file_version, fingerprint, source_uri
from src.spectral import Multitaper, grid, resample_filter


ALGORITHM = "mne-dpss-pblt-2"


def spectral_parameters(config):
    spectral = {key: value for key, value in config["tfr"].items() if key not in {"workers", "batch_size"}}
    return {**spectral, "input_scale": "physical_uv"}


@lru_cache(maxsize=4)
def estimator(fs, start, length, settings):
    return Multitaper(fs, start, length, dict(settings))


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
    cached = []
    if target.exists():
        with h5py.File(target) as previous:
            if previous.attrs.get("signature") == signature:
                cached = previous["site_id"].asstr()[:].tolist()
                if set(selected).issubset(cached):
                    return target, "reused"

    fs, native = epoch["sfreq"], run.fs
    start, stop = round(epoch["tmin"] * native), round(epoch["tmax"] * native) + 1
    divisor = gcd(fs, native)
    up, down = fs // divisor, native // divisor
    length = ((stop - start) * up + down - 1) // down
    kernel = estimator(fs, start / native, length, tuple(sorted(settings.items())))
    freqs, _, _, _, bandwidths = grid(fs, start / native, length, settings)
    unsupported = freqs + bandwidths >= native / 2 if fs > native else np.zeros(len(freqs), dtype=bool)
    if not len(kernel.times):
        raise ValueError("The requested TFR window contains no time points")
    missing = sorted(set(selected) - set(cached))
    sites = cached + missing
    pairs = [run.pairs[key] for key in missing]
    names = list(dict.fromkeys(run.contacts[key] for pair in pairs for key in pair))
    name_index = {name: index for index, name in enumerate(names)}
    positive, negative = ([name_index[run.contacts[pair[pole]]] for pair in pairs] for pole in (0, 1))
    samples = events["sample"].to_numpy(int)
    batch_size = config["tfr"]["batch_size"]
    if up != down:
        window = resample_filter(up, down, epoch["resample_half_length"], epoch["resample_kaiser_beta"])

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
        for column in ("sample", "outcome", "outcome_code"):
            output.create_dataset(column, data=events[column].to_numpy(int))
        output.create_dataset("time", data=kernel.times)
        output.create_dataset("frequency", data=kernel.frequencies)
        dimensions = (len(samples), len(sites), len(kernel.frequencies), len(kernel.times))
        power = output.create_dataset("power", shape=dimensions, dtype="float32", fillvalue=np.nan,
                                      chunks=(min(batch_size, len(samples)), 1, *dimensions[2:]), compression="lzf")
        if cached:
            with h5py.File(target) as previous:
                for first in range(0, len(samples), batch_size):
                    sl = slice(first, first + batch_size)
                    power[sl, :len(cached)] = previous["power"][sl]
        with open_raw(run.path) as raw:
            for first in range(0, len(samples), batch_size):
                selected_samples = samples[first:first + batch_size]
                begin, end = selected_samples[0] + start, selected_samples[-1] + stop
                data = raw.get_data(picks=names, start=int(begin), stop=int(end)) * 1e6
                bipolar = data[positive] - data[negative]
                epochs = np.stack([bipolar[:, sample + start - begin:sample + stop - begin]
                                   for sample in selected_samples])
                if up != down:
                    epochs = resample_poly(epochs, up, down, axis=-1, window=window)
                values = kernel(epochs)
                values[:, :, unsupported] = np.nan
                power[first:first + len(epochs), len(cached):] = values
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
        raise ValueError("No recordings contain both selected sites and valid feedback epochs")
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
