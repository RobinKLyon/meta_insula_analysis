"""Run both analysis stages with the selected YAML profile."""

import argparse
from pathlib import Path

from bids_to_analysis_tfr.common import DEFAULT_CONFIG, derivative_root, load_config
from bids_to_analysis_tfr.run import run as upstream
from intermediate_to_analysis.run import run as analyses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", help="Override the profile selected in the YAML")
    parser.add_argument("--tfr", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--analysis", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reuse-tfr", action="store_true", help="Start at stage 7 from the saved TFR manifest")
    args = parser.parse_args()
    tfr_path = (args.tfr or args.config).resolve()
    analysis_path = (args.analysis or args.config).resolve()
    configs = [load_config(path, args.profile) for path in (tfr_path, analysis_path)]
    if configs[0]["paths"]["bids"] != configs[1]["paths"]["bids"]:
        parser.error("The two YAML files must point to the same BIDS dataset")
    if (configs[0]["task"].casefold() != configs[1]["task"].casefold()
            or configs[0]["task_definition"]["events"] != configs[1]["task_definition"]["events"]):
        parser.error("The two YAML files must select the same task and event definitions")
    root = derivative_root(configs[0]["paths"]["bids"], configs[0]["task"])
    folders = [config["paths"].get("intermediate_data") or root / "intermediate_data" for config in configs]
    if folders[0] != folders[1]:
        parser.error("The two YAML files must use the same intermediate_data directory")
    upstream(tfr_path, "analysis", args.reuse_tfr, args.profile)
    analyses(analysis_path, "all", args.profile)


if __name__ == "__main__":
    main()
