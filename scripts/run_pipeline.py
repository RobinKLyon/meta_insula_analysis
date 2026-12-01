"""Run both YAML configurations from the standalone PBLT project."""

import argparse
from pathlib import Path

from bids_to_analysis_tfr.common import PROJECT, load_config
from bids_to_analysis_tfr.run import run as upstream
from intermediate_to_analysis.run import run as analyses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tfr", type=Path, default=PROJECT / "bids_to_analysis_tfr/config.yaml")
    parser.add_argument("--analysis", type=Path, default=PROJECT / "intermediate_to_analysis/config.yaml")
    parser.add_argument("--reuse-tfr", action="store_true", help="Start at stage 7 from the saved TFR manifest")
    args = parser.parse_args()
    configs = [load_config(path) for path in (args.tfr, args.analysis)]
    if configs[0]["paths"]["bids"] != configs[1]["paths"]["bids"]:
        parser.error("The two YAML files must point to the same BIDS dataset")
    upstream(args.tfr.resolve(), "analysis", args.reuse_tfr)
    analyses(args.analysis.resolve(), "all")


if __name__ == "__main__":
    main()
