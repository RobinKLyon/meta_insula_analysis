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


PROJECT = Path(__file__).resolve().parents[1]

DERIVATIVE = "pblt-insula"
VERSION = "2.0.0"
CONTRASTS = {"gain": (2, 0), "loss": (1, 3), "gain_vs_loss": (2, 1)}
CONTRAST_LABELS = {"gain": "+1 vs 0 · gain", "loss": "−1 vs 0 · perte", "gain_vs_loss": "+1 vs −1"}
OUTCOMES = {0: "gain_manque", 1: "perte", 2: "gain", 3: "perte_evitee"}
METHODS = ("julich", "excel", "julich_contact")
REGIONS = {"dorsal": "Dorsale", "ventral": "Ventrale", "posterior": "Postérieure"}


def load_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    for key, value in config.get("paths", {}).items():
        if value is not None:
            config["paths"][key] = (path.parent / value).resolve()
    return config


def derivative_root(bids):
    return Path(bids) / "derivatives" / DERIVATIVE


def description(bids):
    source = json.loads((bids / "dataset_description.json").read_text(encoding="utf-8-sig"))
    write_json(derivative_root(bids) / "dataset_description.json", {
        "Name": "PBLT insula derivatives", "BIDSVersion": source["BIDSVersion"],
        "DatasetType": "derivative", "GeneratedBy": [{"Name": DERIVATIVE, "Version": VERSION}],
        "DatasetLinks": {"raw": "../.."},
    })


def source_uri(path, bids):
    return "bids:raw:" + Path(path).relative_to(bids).as_posix()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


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
