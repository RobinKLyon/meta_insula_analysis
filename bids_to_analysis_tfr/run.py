"""Run the BIDS-only signal, site and TFR pipeline."""

import argparse
from pathlib import Path

from .common import (
    derivative_root, description, fingerprint, load_config, read_table, write_json, write_table,
)


def source_settings(config):
    keys = ("paths", "subjects", "task", "coordinates", "selection", "events", "epoch")
    settings = {key: config[key] for key in keys}
    settings["tfr"] = {key: value for key, value in config["tfr"].items() if key not in {"workers", "batch_size"}}
    return fingerprint(settings)


def run(config_path, through, from_derivatives):
    config = load_config(config_path)
    bids = config["paths"]["bids"]
    root = derivative_root(bids)
    manifest_path = root / "tfr_manifest.json"
    if from_derivatives:
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["settings"] != source_settings(config):
            raise ValueError("Upstream configuration changed. Run without --from-derivatives to validate the cache.")
        selected = read_table(root / manifest["selected_sites"])
        paths = [root / path for path in manifest["tfr_files"]]
    else:
        from .bids_inputs import discover
        from .events import audit_events
        from .locations import coordinates
        from .parcellation import assign
        from .sites import select
        from .tfr import compute_tfr

        description(bids)
        print("[1/8] BIDS inventory and SEEG checks", flush=True)
        runs = discover(config, root)
        print("[2/8] Bipolar and monopolar MNI positions", flush=True)
        locations = coordinates(runs, config)
        print("[3/8] Jülich parcellation", flush=True)
        labelled = assign(locations, config, config_path)
        print("[4/8] Anatomical selections", flush=True)
        selected = select(labelled, config, root)
        print("[5/8] Feedback epochs and behavior", flush=True)
        events = {run.key: audit_events(run, config, root) for run in runs}
        if through == "events":
            return
        print("[6/8] Bipolar multitaper power", flush=True)
        paths, audit = compute_tfr(runs, selected, events, config, root)
        selected_path = root / "selected_sites.tsv"
        write_table(selected_path, selected)
        write_json(manifest_path, {
            "settings": source_settings(config), "config": config, "selected_sites": selected_path.name,
            "tfr_files": [path.relative_to(root).as_posix() for path in paths], "runs": audit,
        })
    if through == "tfr":
        return
    from .intermediate import make_intermediate

    print("[7/8] Trial band integrals and intermediate data", flush=True)
    make_intermediate(paths, selected, config, root)
    if through == "analysis" and config["tfr_analysis"]["enabled"]:
        from .tfr_analysis import analyze_tfr

        print("[8/8] Time-frequency statistics", flush=True)
        analyze_tfr(paths, selected, config, root)
    print(root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--through", choices=["events", "tfr", "intermediate", "analysis"], default="analysis")
    parser.add_argument("--from-derivatives", action="store_true", help="Start at stage 7 using an existing manifest")
    args = parser.parse_args()
    if args.from_derivatives and args.through in {"events", "tfr"}:
        parser.error("--from-derivatives starts at stage 7")
    run(args.config.resolve(), args.through, args.from_derivatives)


if __name__ == "__main__":
    main()
