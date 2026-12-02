"""Run the BIDS-only signal, site and TFR pipeline."""

import argparse
import json
from pathlib import Path
import sys

from .cache import analysis_signature, bids_inputs, files_version, output_lock
from .common import (
    DEFAULT_CONFIG, PROJECT, derivative_root, description, fingerprint, load_config, read_table,
    uses_legacy_pblt_events, write_json, write_table,
)
from .spectral_features import intermediate_measures, model_signature, seegma_backend, spectral_fields, spectral_model


def source_settings(config, *, legacy=False):
    keys = ("paths", "subjects", "task", "coordinates", "selection", "events", "epoch")
    settings = {key: config[key] for key in keys}
    analysis_paths = {"intermediate_data", "analysis_output", "plot_python", "surface_assets",
                      "insula_plotter", "fit_examples", "output", "responses"}
    settings["paths"] = {key: value for key, value in settings["paths"].items()
                         if key not in analysis_paths and (key != "seegma" or value is not None)}
    if prepared := config["paths"].get("prepared_localizations"):
        sys.path.insert(0, str(PROJECT.parent))
        from prepare_pblt_data_to_bidification.localizations import localization_fingerprint

        settings["localizations"] = localization_fingerprint(prepared)
    else:
        bids = config["paths"]["bids"]
        files = [path for suffix in ("*_electrodes.tsv", "*_electrodes.csv", "*_coordsystem.json")
                 for path in bids.glob(f"sub-*/**/{suffix}")]
        if (participants := bids / "participants.tsv").is_file():
            files.append(participants)
        settings["localizations"] = [(path.relative_to(bids).as_posix(), fingerprint(path.read_text(encoding="utf-8-sig")))
                                    for path in sorted(files)]
    settings["tfr"] = {key: value for key, value in config["tfr"].items() if key not in {"workers", "batch_size"}}
    if not legacy:
        settings["task_events"] = config["task_definition"]["events"]
        if model := spectral_model(config):
            settings["specparam"] = model
    return fingerprint(settings)


def load_saved_tfr(paths, model):
    import h5py

    required = {"power", "time", "frequency", "site_id", "trial_id", "sample", "outcome", "outcome_code"}
    for path in paths:
        with h5py.File(path) as saved:
            if not saved.attrs.get("signature") or not required <= saved.keys():
                raise ValueError(f"Incomplete TFR cache at {path}. Run without --from-derivatives.")
            if model:
                group = saved.get("specparam")
                if (group is None or not set(spectral_fields(model)) <= group.keys() or "backend" not in group.attrs
                        or model_signature(model, json.loads(group.attrs["backend"])) != group.attrs.get("signature")):
                    raise ValueError(f"Incompatible SEEGMA cache at {path}. Run without --from-derivatives.")


def run(config_path, through, from_derivatives, profile=None):
    config = load_config(config_path, profile)
    intermediate_measures(config)
    model = spectral_model(config)
    bids = config["paths"]["bids"]
    root = derivative_root(bids, config["task"])
    with output_lock(root / ".cache"):
        _run(config_path, config, model, through, from_derivatives, bids, root)


def _run(config_path, config, model, through, from_derivatives, bids, root):
    manifest_path = root / "tfr_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        manifest = {}
    settings_signature = source_settings(config)
    inputs = bids_inputs(bids, config["task"])
    inputs.update(path for key in ("roi_file", "roi_julich_fallback", "atlas_python")
                  if (path := config["paths"].get(key)) is not None)
    raw_signature = fingerprint(files_version(inputs))
    upstream_signature = None
    if not from_derivatives and through != "events":
        backend = seegma_backend(config["paths"].get("seegma"))[1] if model else None
        upstream_signature = analysis_signature({"stage": "upstream", "settings": settings_signature,
                                                 "raw": raw_signature, "backend": backend}, (), "bids_to_analysis_tfr")
    paths = [root / path for path in manifest.get("tfr_files", [])]
    selected_path = root / manifest.get("selected_sites", "selected_sites.tsv")
    derivatives_match = (bool(paths) and selected_path.is_file()
                         and manifest.get("derivatives_signature") == fingerprint(files_version([selected_path, *paths])))
    reuse = (upstream_signature is not None and upstream_signature == manifest.get("signature") and derivatives_match)
    if from_derivatives or reuse:
        if not paths:
            raise ValueError(f"No usable TFR manifest in {root}. Run without --from-derivatives.")
        if manifest["settings"] != settings_signature:
            legacy = (not model and "task_definition" not in manifest["config"] and uses_legacy_pblt_events(config)
                      and manifest["settings"] == source_settings(config, legacy=True))
            if not legacy:
                raise ValueError("Upstream configuration changed. Run without --from-derivatives to validate the cache.")
        if (("raw_signature" in manifest and manifest["raw_signature"] != raw_signature)
                or ("derivatives_signature" in manifest and not derivatives_match)):
            raise ValueError("BIDS sources or TFR derivatives changed. Run without --from-derivatives to validate the cache.")
        load_saved_tfr(paths, model)
        selected = read_table(selected_path)
        print(f"Reused TFR manifest: {manifest_path}", flush=True)
    else:
        from .bids_inputs import discover
        from .events import audit_events
        from .locations import coordinates
        from .parcellation import assign
        from .sites import select
        from .tfr import compute_tfr

        description(bids, config["task"])
        print("[1/8] BIDS inventory and SEEG checks", flush=True)
        runs = discover(config, root)
        print("[2/8] Bipolar and monopolar MNI positions", flush=True)
        locations = coordinates(runs, config)
        print("[3/8] Jülich parcellation", flush=True)
        labelled = assign(locations, config, config_path)
        print("[4/8] Anatomical selections", flush=True)
        selected = select(labelled, config, root)
        print("[5/8] Task epochs and behavior", flush=True)
        events = {run.key: audit_events(run, config, root) for run in runs}
        if through == "events":
            return
        print("[6/8] Bipolar multitaper power" + (" and SEEGMA spectral parametrization" if model else ""), flush=True)
        paths, audit = compute_tfr(runs, selected, events, config, root)
        selected_path = root / "selected_sites.tsv"
        write_table(selected_path, selected)
        selected = read_table(selected_path)
        write_json(manifest_path, {
            "signature": upstream_signature, "raw_signature": raw_signature,
            "derivatives_signature": fingerprint(files_version([selected_path, *paths])),
            "settings": settings_signature, "config": config, "selected_sites": selected_path.name,
            "tfr_files": [path.relative_to(root).as_posix() for path in paths], "runs": audit,
        })
    if through == "tfr":
        return
    from .intermediate import make_intermediate

    print("[7/8] Trial measures and intermediate data", flush=True)
    make_intermediate(paths, selected, config, root)
    if through == "analysis" and config["tfr_analysis"]["enabled"]:
        from .tfr_analysis import analyze_tfr

        print("[8/8] Time-frequency statistics", flush=True)
        analyze_tfr(paths, selected, config, root)
    print(root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", help="Override the profile selected in the YAML")
    parser.add_argument("--through", choices=["events", "tfr", "intermediate", "analysis"], default="analysis")
    parser.add_argument("--from-derivatives", action="store_true", help="Start at stage 7 using an existing manifest")
    args = parser.parse_args()
    if args.from_derivatives and args.through in {"events", "tfr"}:
        parser.error("--from-derivatives starts at stage 7")
    run(args.config.resolve(), args.through, args.from_derivatives, args.profile)


if __name__ == "__main__":
    main()
