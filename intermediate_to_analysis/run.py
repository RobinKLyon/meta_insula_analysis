"""Run the historical figure and table families from BIDS derivatives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys

from bids_to_analysis_tfr.common import (
    PROJECT, VERSION, derivative_root, fingerprint, load_config, now, read_table, stage_log, write_json, write_table,
)
from src.parameters import BANDS

from .responses import site_identity, site_responses


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def provenance(config, config_path, manifest, intermediate):
    software = {"python": sys.version.split()[0], "pipeline": VERSION}
    for package in ("numpy", "pandas", "scipy", "statsmodels", "matplotlib", "mne", "h5py"):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            continue
    integration = intermediate["integration"]
    return {
        "started_at_utc": now(),
        "config_path": config_path,
        "analysis": config,
        "bids_to_analysis_tfr": manifest["config"],
        "intermediate": intermediate,
        "parameters": {"tmin": integration["tmin"], "tmax": integration["tmax"], "alpha": config["alpha"],
                       "baseline_type": integration["baseline"], "baseline_min": integration["baseline_tmin"],
                       "baseline_max": integration["baseline_tmax"]},
        "bands": {band: dict(frequency_min_hz=lim[0], frequency_max_hz=lim[1])
                  for band, lim in integration["bands"].items()},
        "software": software,
    }


def run(config_path, only):
    config = load_config(config_path)
    root = derivative_root(config["paths"]["bids"])
    source = root / "intermediate_data"
    intermediate = read_json(source / "metadata.json")
    manifest = read_json(root / "tfr_manifest.json")
    integration = intermediate["integration"]
    paths = [root / path for path in intermediate["sources"]]
    target = root / "group" / "analysis"
    sites = read_table(source / "sites.tsv")
    methods = config["methods"]
    if not methods or set(methods) - set(sites["method"]):
        raise ValueError(f"Site selections unavailable: {set(methods) - set(sites['method'])}")
    sites = site_identity(sites.loc[sites["method"].isin(methods)])
    BANDS.clear()
    BANDS.update(integration["bands"])
    record = provenance(config, config_path, manifest, intermediate)

    response_key = fingerprint({
        "trial_table": (source / "trials.tsv.gz").stat().st_mtime_ns, "alpha": config["alpha"],
        "site_ids": sorted(sites["site_id"].unique()),
    })
    if only in {"all", "responses", "models"}:
        trials = read_table(source / "trials.tsv.gz")
        trials = trials.loc[trials["site_id"].isin(sites["site_id"])]
    if only == "all":
        write_json(target / "config.json", record)
    for method, cohort in sites.groupby("method", sort=False):
        path = target / method / "config.json"
        effective = read_json(path) if path.exists() and only != "all" else {}
        effective.setdefault("runs", {})[only] = {
            "started_at_utc": record["started_at_utc"], "analysis": config, "software": record["software"],
        }
        write_json(path, {**effective, **record, "method": method, "sites": len(cohort),
                          "patients": cohort["patient"].nunique()})

    if only in {"all", "responses"}:
        from .comparisons import comparisons
        from .reports import response_reports

        print("Site comparisons, Fisher barplots and CSVs", flush=True)
        responses = site_responses(trials, integration, config["alpha"])
        write_table(target / "site_responses.tsv", responses)
        write_json(target / "response_source.json", {"signature": response_key})
        for method, cohort in sites.groupby("method", sort=False):
            with stage_log(target / method / "logs" / "02_03_responses_barplots.log", config["barplots"]):
                response_reports(target / method, cohort, responses, config)
        if config["comparisons"]["enabled"]:
            with stage_log(target / "comparisons/logs/desaccords.log", config["comparisons"]):
                comparisons(target, sites, responses, record)
    if only in {"insula", "temporal"}:
        if read_json(target / "response_source.json")["signature"] != response_key:
            raise ValueError("Site response parameters changed. Run --only responses first.")
        responses = read_table(target / "site_responses.tsv")

    plotter = None
    if only in {"all", "insula"} and config["insula"]["enabled"]:
        executable = config["paths"].get("plot_python") or sys.executable
        print("Rendering insula maps and comparisons", flush=True)
        plotter = subprocess.Popen([str(executable), "-B", "-m", "intermediate_to_analysis.views",
                                    str(config_path), str(source), str(target)], cwd=PROJECT)
    diagnostics = []
    try:
        with ProcessPoolExecutor(max_workers=config["models"]["workers"]) as pool:
            pending = []
            if only in {"all", "models"} and (config["models"]["per_band"] or config["models"]["all_bands"]):
                from .models import fit_method

                print("Fitting per-band and joint LMMs", flush=True)
                pending = [
                    pool.submit(fit_method, target / method, trials.loc[trials["site_id"].isin(cohort["site_id"])],
                                cohort, integration["bands"].copy(), config["models"])
                    for method, cohort in sites.groupby("method", sort=False)
                ]
            temporal = config["temporal_response_categories"]["enabled"] or (
                config["tfr_power_by_response_category"]["enabled"]
            )
            if only in {"all", "temporal"} and temporal:
                from .temporal import temporal_analyses

                print("Temporal response categories and TFR category traces", flush=True)
                temporal_analyses(target, paths, sites, responses, integration, config)
            for job in pending:
                report = job.result()
                diagnostics.append(report)
                print(f"{report['method']}: {report['estimates']} LMM estimates, {len(report['errors'])} errors", flush=True)
        if config["comparisons"]["enabled"] and only in {"all", "responses", "models"}:
            from .comparisons import compare_figures

            compare_figures(target, config)
    finally:
        if plotter is not None and plotter.wait():
            raise RuntimeError("The insula rendering process failed. See the logs in each cohort.")
    if only == "all":
        write_json(target / "config.json", {**record, "finished_at_utc": now(), "models": diagnostics})
    print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--only", choices=["all", "responses", "models", "temporal", "insula"], default="all")
    args = parser.parse_args()
    run(args.config.resolve(), args.only)


if __name__ == "__main__":
    main()
