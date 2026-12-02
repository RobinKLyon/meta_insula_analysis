"""Paths and I/O shared by the two analysis commands."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import traceback

import pandas as pd
import yaml

from src.task_config import load_task


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "config.yaml"

DERIVATIVE = "pblt-insula"
VERSION = "2.0.0"
METHODS = ("julich", "excel", "julich_contact")
REGIONS = {"dorsal": "Dorsale", "ventral": "Ventrale", "posterior": "Postérieure"}


def merge_config(base, overrides):
    result = base.copy()
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    return result


def read_config(path, parents=()):
    if path in parents:
        raise ValueError(f"Circular YAML inheritance at {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    for settings in (config, *config.get("profiles", {}).values()):
        for key, value in settings.get("paths", {}).items():
            if value is not None:
                settings["paths"][key] = (path.parent / value).resolve()
        if settings.get("task_config"):
            settings["task_config"] = str((path.parent / settings["task_config"]).resolve())
    if parent := config.pop("extends", None):
        config = merge_config(read_config((path.parent / parent).resolve(), (*parents, path)), config)
    return config


def load_config(path, profile=None, *, use_profiles=True):
    path = Path(path).resolve()
    config = read_config(path)
    profiles = config.pop("profiles", {})
    default_profile = config.pop("profile", None)
    if use_profiles and (selected := profile or default_profile):
        if selected not in profiles:
            raise ValueError(f"Unknown profile {selected!r} in {path}. Available: {', '.join(profiles)}")
        config = merge_config(config, profiles[selected])
        config["profile"] = selected
    load_task(config, path)
    if folder := config.pop("derivative_subfolder", None):
        if Path(folder).name != folder or folder in {".", ".."}:
            raise ValueError("derivative_subfolder must be a single directory name")
        paths = config["paths"]
        root = derivative_root(paths["bids"], config["task"])
        paths.setdefault("intermediate_data", root / "intermediate_data" / folder)
        paths.setdefault("analysis_output", root / "group" / "analysis" / folder)
    return config


def derivative_root(bids, task="PBLT"):
    name = DERIVATIVE if task.casefold() == "pblt" else f"{DERIVATIVE}-task-{task.lower()}"
    return Path(bids) / "derivatives" / name


def description(bids, task="PBLT"):
    source = json.loads((bids / "dataset_description.json").read_text(encoding="utf-8-sig"))
    write_json(derivative_root(bids, task) / "dataset_description.json", {
        "Name": f"{task} insula derivatives", "BIDSVersion": source["BIDSVersion"],
        "DatasetType": "derivative", "GeneratedBy": [{"Name": DERIVATIVE, "Version": VERSION}],
        "DatasetLinks": {"raw": "../.."},
    })


def source_uri(path, bids):
    return "bids:raw:" + Path(path).relative_to(bids).as_posix()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def uses_legacy_pblt_events(config):
    # Manifests written before task JSONs stored outcomes using this fixed event mapping.
    return (config["task"].casefold() == "pblt"
            and fingerprint(config["task_definition"]["events"])
            == "3450e2d6dc91f3766f79a886b8cb481aad58b90ff284b3b083cce734b2ffcbc0")


def file_version(path, base):
    stat = path.stat()
    return [str(path.relative_to(base)), stat.st_size, stat.st_mtime_ns]


@contextmanager
def atomic_target(target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(target, value):
    with atomic_target(target) as temporary:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def write_table(target, table):
    with atomic_target(target) as temporary:
        table.to_csv(temporary, sep="\t", index=False, na_rep="n/a",
                     compression="gzip" if str(target).endswith(".gz") else None)


def write_csv(target, table, *, separator=",", encoding="utf-8"):
    with atomic_target(target) as temporary:
        table.to_csv(temporary, sep=separator, index=False, encoding=encoding)


def read_table(path, **kwargs):
    return pd.read_csv(path, sep="\t", keep_default_na=False, na_values=["n/a"], **kwargs)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def stage_log(target, parameters=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", buffering=1) as log:
        print(f"Started {now()}", file=log)
        if parameters is not None:
            print(json.dumps(parameters, ensure_ascii=False, default=str), file=log)
        with redirect_stdout(log), redirect_stderr(log):
            try:
                yield
            except BaseException:
                traceback.print_exc()
                print(f"Failed {now()}")
                raise
            else:
                print(f"Finished {now()}")
