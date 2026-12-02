"""Sign expensive analyses and publish their cache marker after the results."""

from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys

from .common import PROJECT, fingerprint, now, write_json
from src.bids_geometry import run_paths


def files_version(paths):
    versions = {}
    for path in sorted({Path(path).resolve() for path in paths}):
        try:
            stat = path.stat()
            versions[str(path)] = [stat.st_size, stat.st_mtime_ns] if path.is_file() else None
        except FileNotFoundError:
            versions[str(path)] = None
    return versions


def bids_inputs(bids, task, subjects=None):
    recordings = run_paths(bids, task)
    paths = set()
    for subject, runs in recordings.items():
        if subjects is not None and subject not in subjects:
            continue
        for raw in runs:
            stem = raw.stem.removesuffix("_ieeg")
            paths.update(raw.parent.glob(f"{raw.stem}.*"))
            if raw.suffix.lower() == ".vhdr":
                for line in raw.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                    key, _, name = line.partition("=")
                    if key.strip().casefold() in {"datafile", "markerfile"} and name.strip():
                        paths.add(raw.parent / name.strip())
            paths.update(raw.with_name(f"{stem}_{suffix}.tsv") for suffix in ("channels", "events", "beh"))
            paths.add(raw.with_suffix(".json"))
            paths.add(raw.parent.parent / "beh" / f"{stem}_beh.tsv")
    return paths


@lru_cache(maxsize=1)
def software_versions():
    result = {"python": sys.version.split()[0]}
    for package in ("numpy", "scipy", "pandas", "h5py", "mne", "statsmodels", "matplotlib", "specparam"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            continue
    return result


def analysis_signature(parameters, inputs, *code_dirs):
    code = {str(path.relative_to(PROJECT)): fingerprint(path.read_text(encoding="utf-8-sig"))
            for directory in ("src", *code_dirs) for path in (PROJECT / directory).glob("*.py")}
    return fingerprint({"parameters": parameters, "inputs": files_version(inputs),
                        "code": code, "software": software_versions()})


def surface_inputs(paths):
    assets = paths.get("surface_assets")
    inputs = [PROJECT / "src" / "julich_insula_labels_fslr_32k.npz"]
    if assets:
        inputs.extend(path for folder in ("regfusion", "fsLR") for path in (assets / folder).glob("*") if path.is_file())
    if paths.get("plot_python"):
        inputs.append(paths["plot_python"])
    if paths.get("insula_plotter"):
        inputs.extend((paths["insula_plotter"] / "insula_plotter").glob("*.py"))
    return inputs


@contextmanager
def output_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "write.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Cannot lock analysis outputs in {folder}") from error
        yield


def versions_in(folder):
    return files_version(path for path in folder.rglob("*")
                         if path.is_file() and ".cache" not in path.relative_to(folder).parts)


@contextmanager
def cached_analysis(folder, name, signature, *, outputs=None, extra=()):
    """Yield the signature for a cache miss and None for an intact cache hit."""
    marker = folder / ".cache" / f"{name}.json"
    location = str(folder.resolve())
    with output_lock(marker.parent):
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            saved = {}
        if (isinstance(saved, dict) and saved.get("folder") == location and saved.get("signature") == signature
                and isinstance(artifacts := saved.get("outputs"), dict) and artifacts
                and all(value is not None for value in artifacts.values())
                and files_version(artifacts) == artifacts):
            print(f"Reused {name}: {folder}", flush=True)
            yield None
            return
        before = ({**versions_in(folder), **files_version(extra)} if outputs is None else {})
        marker.unlink(missing_ok=True)
        yield signature
        if outputs is None:
            after = {**versions_in(folder), **files_version(extra)}
            artifacts = {path: value for path, value in after.items()
                         if value is not None and value != before.get(path)}
        else:
            artifacts = files_version(folder / path for path in outputs)
        if artifacts and all(value is not None for value in artifacts.values()):
            write_json(marker, {"signature": signature, "folder": location, "completed_at_utc": now(),
                                "outputs": artifacts})
