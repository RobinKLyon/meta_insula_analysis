"""seegma-localise — command-line entry point.

    seegma-localise init --site brno -o sub-101.toml   write a commented config template
    seegma-localise check sub-101.toml                 validate inputs before anything long runs
    seegma-localise run sub-101.toml                   all steps (cached; re-run is cheap)
    seegma-localise run sub-101.toml --steps detect shafts name --force
    seegma-localise run sub-101.toml --skip recon_all  everything that does not need FreeSurfer surfaces
    seegma-localise run configs/*.toml --steps recon_all --jobs 3   three subjects at a time
    seegma-localise qc sub-101.toml                    rebuild the QC report
    seegma-localise cohort configs/*.toml -o qc_cohort summary table and figures across subjects
    seegma-localise view sub-101.toml                  the contacts in the browser (several configs: the cohort in MNI)

See docs/localisation/README.md and docs/localisation/reference.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _cmd_init(a):
    from .config import TEMPLATES
    if os.path.exists(a.output) and not a.overwrite:
        sys.exit(f"{a.output} exists; pass --overwrite to replace it")
    with open(a.output, "w") as f:
        f.write(TEMPLATES[a.site])
    print(f"wrote {a.output} ({a.site} template) — edit the paths, then: seegma-localise check {a.output}")


def _cmd_check(a):
    from . import config, freesurfer
    rc = 0
    for path in a.configs:
        cfg = config.load(path)
        errors, notes = config.validate(cfg)
        errors += freesurfer.check(cfg["freesurfer"]["home"], need_license=True) if cfg["freesurfer"]["home"] else []
        print(f"== {path} ({cfg.get('subject')})")
        if not errors:
            import nibabel as nib
            from . import qc
            report, warnings = qc.input_checks(nib.load(cfg["images"]["ct"]), nib.load(cfg["images"]["t1"]))
            z = lambda v: "x".join(f"{x:.2f}" for x in v)                          # noqa: E731
            print(f"   CT {report['ct_shape']} @ {z(report['ct_zooms'])} mm {report['ct_axcodes']}; "
                  f"T1 {report['t1_shape']} @ {z(report['t1_zooms'])} mm {report['t1_axcodes']}; "
                  f"coregistration: {cfg['coregistration']['method']}; naming: {cfg['naming']['reference']}")
            for w in warnings:
                print(f"   WARNING {w}")
        for e in errors:
            print(f"   ERROR {e}")
        for n in notes:
            print(f"   note  {n}")
        if errors:
            rc = 1
        else:
            print("   OK")
    sys.exit(rc)


def _run_one(path, steps, force, skip):
    """One subject, from its config file: what each worker of `run --jobs` does."""
    from . import config
    from .pipeline import Subject
    Subject(config.load(path)).run(steps=steps, force=force, skip=skip)


def _cores_wanted(cfgs, jobs, steps, skip):
    """Cores that `jobs` subjects use at once while recon_all runs: jobs x FreeSurfer's threads."""
    from .pipeline import STEPS
    if "recon_all" not in (steps or STEPS) or "recon_all" in skip:
        return jobs
    return jobs * max(c["freesurfer"]["threads"] for c in cfgs)


def _cmd_run(a):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from . import config
    cfgs = []
    for path in a.configs:
        cfg = config.load(path)
        errors, _ = config.validate(cfg)
        if errors:
            sys.exit(f"{path}: " + "; ".join(errors) + f"\n(run: seegma-localise check {path})")
        cfgs.append(cfg)
    skip = a.skip or ()
    jobs = min(a.jobs, len(cfgs))
    if jobs < 2:
        for path in a.configs:
            _run_one(path, a.steps, a.force, skip)
        return
    wanted, have = _cores_wanted(cfgs, jobs, a.steps, skip), os.cpu_count() or 1
    print(f"{jobs} subjects at a time, {wanted} cores while recon_all runs (this machine has {have}); "
          f"look at `uptime` first on a shared server", flush=True)
    if wanted > have:
        sys.exit(f"{wanted} cores wanted but {have} exist: lower --jobs, or freesurfer.threads in the configs")
    failed = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(_run_one, p, a.steps, a.force, skip): p for p in a.configs}
        for f in as_completed(futures):
            if f.exception() is not None:
                failed.append(futures[f])
                print(f"{futures[f]}: failed: {f.exception()!r}", file=sys.stderr, flush=True)
    if failed:
        sys.exit("failed: " + " ".join(failed) + " (the others are finished; run again to resume)")


def _cmd_qc(a):
    a.steps, a.force, a.skip, a.jobs = ["qc"], True, (), 1
    _cmd_run(a)


def _cmd_cohort(a):
    import pandas as pd
    from . import config, qc
    from .pipeline import Subject
    from ..version import stamp
    import matplotlib.pyplot as plt
    os.makedirs(a.output, exist_ok=True)
    rows, pitches, mni_groups = [], [], {}
    for path in a.configs:
        cfg = config.load(path)
        s = Subject(cfg)
        row = dict(subject=s.id)
        for name in ("naming.json", "benchmark.json", os.path.join("qc", "summary.json")):
            p = s.path(name)
            if os.path.exists(p):
                d = json.load(open(p))
                d = d.get("summary", d)
                for k, v in d.items():
                    if not isinstance(v, (dict, list)):
                        row[f"{name.split('.')[0].split('/')[-1]}.{k}"] = v
                if "mni_tissue_check" in d:
                    row["tissue_preserved"] = d["mni_tissue_check"].get("tissue_preserved")
        if os.path.exists(s.path("shafts.tsv")):
            t = pd.read_csv(s.path("shafts.tsv"), sep="\t", keep_default_na=False)
            pitches += [(s.id, p) for p in t.groupby("shaft").pitch_mm.first()]
        anat = s.path(f"{s.id}_anat.csv")
        if os.path.exists(anat):
            t = pd.read_csv(anat, sep="\t", header=2, keep_default_na=False)
            mni_groups[s.id] = [[float(x) for x in v.strip("[]").split(",")] for v in t.MNI if v.startswith("[")]
        warn = s.path("qc", "summary.json")
        row["warnings"] = len(json.load(open(warn))["warnings"]) if os.path.exists(warn) else None
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.output, "cohort_summary.tsv"), sep="\t", index=False)
    brief = [c for c in ["subject", "naming.named", "naming.shafts", "naming.direction_agrees",
                         "naming.recorded_localised", "benchmark.recall", "benchmark.precision",
                         "tissue_preserved", "warnings"] if c in df]
    print(df[brief].to_string(index=False))
    print(f"(all columns: {os.path.join(a.output, 'cohort_summary.tsv')})")
    if pitches:
        pt = pd.DataFrame(pitches, columns=["subject", "pitch"])
        fig, ax = plt.subplots(figsize=(max(6, 0.6 * pt.subject.nunique()), 4))
        subs = list(dict.fromkeys(pt.subject))
        for i, sub in enumerate(subs):
            v = pt[pt.subject == sub].pitch
            ax.scatter([i] * len(v), v, s=10, alpha=.6)
        ax.set_xticks(range(len(subs)), subs, rotation=45, ha="right")
        ax.set_ylabel("estimated pitch per shaft (mm)")
        ax.set_title("Lead pitch estimated from the CT")
        fig.tight_layout()
        stamp(fig)
        fig.savefig(os.path.join(a.output, "pitch.png"), dpi=110)
        plt.close(fig)
    if mni_groups:
        qc.fig_glass(os.path.join(a.output, "glass_mni_all.png"), mni_groups, "All subjects (MNI152NLin2009cAsym)")
    print(f"cohort outputs in {a.output}")


def _cmd_view(a):
    from . import view
    view.run(a)


def main(argv=None):
    from . import view
    from .config import TEMPLATES
    from .pipeline import STEPS
    ap = argparse.ArgumentParser(
        prog="seegma-localise", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Localise and name the sEEG contacts from a CT and a T1 MRI, one TOML config per subject.\n"
                    "Example: seegma-localise init --site brno -o sub-101.toml, edit the paths, then check and run it.\n"
                    "Help on a command: seegma-localise <command> --help. Details: docs/localisation/README.md.")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    configs = "subject config files (.toml)"

    def command(name, text, description=None):
        return sub.add_parser(name, help=text, description=description or text[0].upper() + text[1:] + ".",
                              formatter_class=argparse.RawDescriptionHelpFormatter)

    p = command("init", "write a commented config template for a site")
    p.add_argument("--site", choices=sorted(TEMPLATES), required=True, help="site whose template to write")
    p.add_argument("-o", "--output", required=True, help="config file to write")
    p.add_argument("--overwrite", action="store_true", help="replace the file if it exists")
    p.set_defaults(func=_cmd_init)
    p = command("check", "validate configs and their inputs before a long run")
    p.add_argument("configs", nargs="+", help=configs)
    p.set_defaults(func=_cmd_check)
    p = command("run", "run the pipeline; steps already done are skipped",
                "Run the pipeline. Steps already done are skipped (qc and benchmark always run).\n"
                f"Steps: {' '.join(STEPS)}.")
    p.add_argument("configs", nargs="+", help=configs)
    p.add_argument("--steps", nargs="+", choices=STEPS, metavar="STEP", help="steps to run (default: all)")
    p.add_argument("--skip", nargs="+", choices=STEPS, metavar="STEP", help="steps to leave out, e.g. recon_all")
    p.add_argument("--force", action="store_true", help="recompute steps that are already done")
    p.add_argument("--jobs", type=int, default=1,
                   help="subjects run at once, one process each: the cores you use divided by "
                        "freesurfer.threads (recon_all's cores per subject)")
    p.set_defaults(func=_cmd_run)
    p = command("qc", "rebuild the QC report")
    p.add_argument("configs", nargs="+", help=configs)
    p.set_defaults(func=_cmd_qc)
    p = command("cohort", "write a summary table and figures across subjects")
    p.add_argument("configs", nargs="+", help=configs)
    p.add_argument("-o", "--output", required=True, help="output folder")
    p.set_defaults(func=_cmd_cohort)
    p = command("view", "show and name the contacts in the browser; several configs: the cohort in MNI",
                "Show and name the contacts in the browser; several configs: the cohort in MNI.\n"
                "Details: docs/localisation/viewer.md.")
    view.add_arguments(p)
    p.set_defaults(func=_cmd_view)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
