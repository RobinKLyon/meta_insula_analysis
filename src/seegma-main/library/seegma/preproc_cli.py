"""seegma-preproc — the preprocessing pipeline from one command.

    seegma-preproc steps                                 the steps, their scripts, when each runs
    seegma-preproc steps --config cfg_brno.py            ... and those this configuration needs
    seegma-preproc check --config cfg_brno.py            check_config.py: the cfg, the table, the files
    seegma-preproc run --config cfg_brno.py --steps all  every step the configuration needs, in order
    seegma-preproc run --config cfg_brno.py --steps 03 04 05_B 06
    seegma-preproc run --config cfg_night.py --steps 06 --runs 01,03
    seegma-preproc status --config cfg_brno.py           the tracking table: the date of each step per run
    seegma-preproc status --config cfg_brno.py --step 03 ... the columns of one step
    seegma-preproc report --config cfg_brno.py           a page per recording and the study index (report.py)
    seegma-preproc run ... --dry-run                     the commands, without running them
    seegma-preproc run --host big-volta --config /scratch/me/cfg_night.py --steps 05_A 05_B
                                                         the same on a server, through ssh (below)
    seegma-preproc web                                   the same from a page in the browser (seegma.preproc_web)
    seegma-preproc web --host big-volta --host big-meta  ... with a choice of machine on the page

A thin dispatcher: each command starts the script of preprocessing/ (step01_clean_and_export_edf.py...,
check_config.py, status.py) as a process of its own, with the same `--config` (and `--runs`) the
script takes on its own command line, from the pipeline's folder, so that `import functions` and the
default cfg.py resolve as when the script is run by hand or from VS Code. The steps run one after the
other, in the order of the pipeline whatever the order given, and the first that fails (a non-zero
status: a recording failed, a setting refused) stops the rest. The console output of a step is its
own; the logs are where the step writes them (derivatives/).

Without `--config`, each script does what it does alone: the file SEEGMA_CFG names, else the cfg.py
of preprocessing/. A relative `--config` is looked for from the current folder, then in
preprocessing/, as the scripts do.

`--host` runs the same scripts on another machine through ssh (a key, no password: `ssh <host>`
must log in by itself), from the shared installation there - /opt/seegma/preprocessing with
/opt/seegma-env/bin/python, the lab's servers (docs/server.md); `--remote-pipeline` and
`--remote-python` name others. The configuration is then a path ON THAT MACHINE, and a step that
opens a window (step01's crop, step03 by eye, step06's review) has no display there: run those from
a machine with a screen. The command is killed on the server when this one is interrupted.

The pipeline's folder is `preprocessing/` next to `library/` in the checkout the library is installed
from (pip install -e .); SEEGMA_PIPELINE or `--pipeline <folder>` name another.

See docs/preprocessing/README.md ("Several configurations for one task").
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
import uuid

__all__ = ["main", "step_name", "pipeline_dir", "commands", "Target"]

# The script of each step, in the order of the pipeline (the same as preprocessing/functions/config.py,
# which this module cannot import: the pipeline is not part of the library)
STEP_SCRIPTS = {
    "step01": "step01_clean_and_export_edf.py",
    "step02": "step02_get_and_analyze_triggers.py",
    "step03": "step03_check_channels_quality.py",
    "step04": "step04_create_bids_dataset.py",
    "step05_A": "step05_A_score_sleep_stages.py",
    "step05_B": "step05_B_referencing_filtering.py",
    "step06": "step06_check_epochs_quality.py",
}
STEPS = tuple(STEP_SCRIPTS)
# What each step does, in a few words (the page), and in a sentence with the recordings it runs on
# (docs/preprocessing/README.md, the table at the top)
SHORT = {
    "step01": "clean channels, EDF copy",
    "step02": "triggers and behaviour",
    "step03": "bad channels",
    "step04": "BIDS dataset",
    "step05_A": "sleep stages",
    "step05_B": "montage, envelopes, epochs",
    "step06": "bad epochs",
}
WHEN = {
    "step01": "every recording: selects, renames and cleans the channels; writes the EDF copy every later step reads",
    "step02": "task recordings: the events and trials from the triggers, compared with the behavioural file",
    "step03": "every recording: marks the bad channels automatically, then by eye if asked (a window)",
    "step04": "every recording: writes the iEEG-BIDS dataset",
    "step05_A": "sleep recordings: the sleep stage of every 30 s epoch (SleepSEEG, YASA)",
    "step05_B": "every recording: bipolar (or common average) montage, band envelopes; epochs for a task, continuous for a night",
    "step06": "every recording: proposes the bad epochs, lets you review them (a window), writes the clean epochs or the table",
}
# The steps that read --runs on their command line (preprocessing/functions/runs.py, STEPS_WITH_RUNS:
# the pipeline is not imported here, tests/test_preproc_cli.py checks that the two agree)
TAKE_RUNS = ("step03", "step06")
ENV_PIPELINE = "SEEGMA_PIPELINE"
# The shared installation of the lab's servers (docs/server.md)
REMOTE_PIPELINE = "/opt/seegma/preprocessing"
REMOTE_PYTHON = "/opt/seegma-env/bin/python"
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ServerAliveInterval=30")
# Asks the pipeline which steps a configuration needs (functions.steps_needed), run from its folder
# with the same --config: the pipeline loads and checks the configuration as a step does
QUERY_STEPS = "import functions as func; print(' '.join(func.steps_needed(func.load_config())))"


def step_name(text):
    """'step03' for '03', '3' or 'step03'; 'step05_A' for '05_A', '5a' or '05a'.
    ValueError for anything else.

    >>> step_name("3"), step_name("05a"), step_name("step05_B")
    ('step03', 'step05_A', 'step05_B')
    """
    match = re.fullmatch(r"(?:step)?0?(\d)[_-]?([ab]?)", text.strip().lower())
    name = None
    if match:
        name = f"step0{match.group(1)}" + (f"_{match.group(2).upper()}" if match.group(2) else "")
    if name not in STEPS:
        raise ValueError(f"{text!r} is not a step: {', '.join(s[len('step'):] for s in STEPS)}, or all")
    return name


def pipeline_dir(given=None, environ=None):
    """The folder of the step scripts: `given` (--pipeline), else SEEGMA_PIPELINE, else preprocessing/
    beside library/ in the checkout this module is installed from. SystemExit when none holds them."""
    environ = os.environ if environ is None else environ
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidates = [(given, "--pipeline"), (environ.get(ENV_PIPELINE), ENV_PIPELINE),
                  (os.path.join(here, "preprocessing"), "the checkout of the library")]
    for folder, source in candidates:
        if not folder:
            continue
        folder = os.path.abspath(folder)
        if all(os.path.isfile(os.path.join(folder, s)) for s in STEP_SCRIPTS.values()):
            return folder
        if source != "the checkout of the library":
            raise SystemExit(f"{source}: {folder} does not hold the step scripts "
                             f"({', '.join(STEP_SCRIPTS.values())})")
    raise SystemExit(f"The step scripts were not found: {candidates[-1][0]} is not the preprocessing/ "
                     f"folder of a checkout. Install the library from a checkout (pip install -e .), "
                     f"or name the folder: {ENV_PIPELINE}=<folder> or --pipeline <folder>")


def resolve_config(path, pipeline):
    """`path` absolute: as given when absolute, else from the current folder, then from the pipeline's
    (the rule of the scripts); the path as given when neither holds it, so that the script says so."""
    if path is None or os.path.isabs(path):
        return path
    for folder in (os.getcwd(), pipeline):
        candidate = os.path.join(folder, path)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return path


class Target:
    """Where a command runs: this machine (`host` None: the pipeline folder, this python) or an ssh
    host, where the pipeline's folder and python are those of the shared installation.

    >>> t = Target(host="big-volta")
    >>> t.command("status.py", ["--config", "/scratch/me/cfg.py"])[-1]
    'cd /opt/seegma/preprocessing && exec /opt/seegma-env/bin/python status.py --config /scratch/me/cfg.py'
    >>> Target(pipeline="/x").command("status.py", [])[1:]
    ['/x/status.py']
    """

    def __init__(self, host=None, pipeline=None, python=None):
        self.host = host or None
        if self.host:
            self.pipeline = pipeline or REMOTE_PIPELINE
            self.python = python or REMOTE_PYTHON
        else:
            self.pipeline = pipeline or pipeline_dir()
            self.python = python or sys.executable

    @property
    def name(self):
        return self.host or "this computer"

    @property
    def cwd(self):
        """Where a local process starts (the pipeline's folder; nothing for ssh)."""
        return None if self.host else self.pipeline

    def config_args(self, config):
        """``["--config", path]``: the path resolved here for this machine, as given for a host."""
        if not config:
            return []
        return ["--config", config if self.host else resolve_config(config, self.pipeline)]

    def command(self, script, args, pidfile=None):
        """The argv running `script` of the pipeline's folder (a file name, or ``("-c", code)``) with
        `args`. On a host: one ssh, the remote shell writing the python's pid to `pidfile` when given,
        so that :meth:`stop_command` can end it."""
        script = list(script) if isinstance(script, (list, tuple)) else [script]
        if not self.host:
            if script[0] != "-c":
                script[0] = os.path.join(self.pipeline, script[0])
            return [self.python, *script, *args]
        remote = f"cd {shlex.quote(self.pipeline)} && "
        if pidfile:
            remote += f"echo $$ > {shlex.quote(pidfile)} && "
        remote += "exec " + shlex.join([self.python, *script, *args])
        return ["ssh", *SSH_OPTIONS, self.host, remote]

    def stop_command(self, pidfile):
        """The argv killing, on the host, the process `command` started with `pidfile`; None here
        (a local process is terminated directly)."""
        if not self.host:
            return None
        q = shlex.quote(pidfile)
        return ["ssh", *SSH_OPTIONS, self.host, f"kill $(cat {q}) 2>/dev/null; rm -f {q}"]

    def new_pidfile(self):
        return f"/tmp/seegma_preproc_{uuid.uuid4().hex[:10]}.pid" if self.host else None

    def describe(self, argv):
        """The command in one line, for the console and the page."""
        if self.host:
            return f"{self.host}: {argv[-1]}"
        return " ".join(os.path.basename(x) if i < 2 else x for i, x in enumerate(argv))


def target_of(a):
    """The :class:`Target` the options of `a` ask for."""
    host = getattr(a, "host", None)
    if host:
        return Target(host, getattr(a, "remote_pipeline", None), getattr(a, "remote_python", None))
    return Target(pipeline=pipeline_dir(getattr(a, "pipeline", None)))


def _as_target(target):
    return target if isinstance(target, Target) else Target(pipeline=target)


def commands(a, target, steps):
    """The command of each step of `run`: [(step, argv)], in the order of the pipeline. `target`: a
    :class:`Target`, or the pipeline's folder (this machine)."""
    target = _as_target(target)
    out = []
    for step in steps:
        args = target.config_args(a.config)
        if a.runs and step in TAKE_RUNS:
            args += ["--runs", a.runs]
        out.append((step, target.command(STEP_SCRIPTS[step], args)))
    return out


def _run(argv, target, dry_run=False):
    """Runs `argv`, its output on this console; the exit status."""
    print(f"== {target.describe(argv)}", flush=True)
    if dry_run:
        print("   (dry run)")
        return 0
    return subprocess.call(argv, cwd=target.cwd)


def steps_needed(a, target):
    """The steps the configuration of `a` calls for, asked from the pipeline (functions.steps_needed).
    SystemExit, the pipeline's message shown, when the configuration cannot be loaded."""
    target = _as_target(target)
    argv = target.command(("-c", QUERY_STEPS), target.config_args(a.config))
    proc = subprocess.run(argv, cwd=target.cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"The configuration could not be loaded:\n{proc.stderr.strip()}")
    return proc.stdout.split()


def _cmd_steps(a):
    target = target_of(a)
    needed = steps_needed(a, target) if a.config or os.environ.get("SEEGMA_CFG") else None
    width = max(len(s) for s in STEP_SCRIPTS.values())
    short = max(len(s) for s in SHORT.values())
    print(f"pipeline: {target.pipeline}" + (f" on {target.host}" if target.host else ""))
    for step in STEPS:
        mark = "" if needed is None else ("  *" if step in needed else "   ")
        print(f"{mark} {step[len('step'):]:5s} {STEP_SCRIPTS[step]:{width}s}  {SHORT[step]:{short}s}  {WHEN[step]}")
    if needed is not None:
        print(f"* the steps this configuration needs: --steps all runs {', '.join(needed)}")


def _cmd_check(a):
    target = target_of(a)
    sys.exit(_run(target.command("check_config.py", target.config_args(a.config)), target, a.dry_run))


def _cmd_status(a):
    target = target_of(a)
    args = target.config_args(a.config)
    if a.step:
        args += ["--step", step_name(a.step)[len("step"):]]
    if a.all:
        args.append("--all")
    sys.exit(_run(target.command("status.py", args), target, a.dry_run))


def _cmd_report(a):
    target = target_of(a)
    sys.exit(_run(target.command("report.py", target.config_args(a.config)), target, a.dry_run))


def _cmd_run(a):
    target = target_of(a)
    if "all" in [s.lower() for s in a.steps]:
        if len(a.steps) > 1:
            sys.exit("--steps all: give it alone")
        steps = steps_needed(a, target)
    else:
        try:
            wanted = {step_name(s) for s in a.steps}
        except ValueError as error:
            sys.exit(f"--steps: {error}")
        steps = [s for s in STEPS if s in wanted]          # the order of the pipeline
    if a.runs and any(s not in TAKE_RUNS for s in steps):
        sys.exit(f"--runs: only {' and '.join(TAKE_RUNS)} take it; run the other steps without it")
    done = []
    for step, argv in commands(a, target, steps):
        started = time.time()
        status = _run(argv, target, a.dry_run)
        minutes = (time.time() - started) / 60
        if status != 0:
            left = [s for s in steps if s not in done and s != step]
            sys.exit(f"{step} failed (status {status}) after {minutes:.1f} min"
                     + (f"; not run: {', '.join(left)}" if left else "")
                     + (f"; done before it: {', '.join(done)}" if done else ""))
        done.append(step)
        print(f"   {step} done in {minutes:.1f} min", flush=True)
    print(f"done: {', '.join(done)}")


def _cmd_web(a):
    from . import preproc_web
    preproc_web.main(a)


DESCRIPTION = """\
Run the preprocessing steps from one command, on this computer or on a server through ssh.
Example: seegma-preproc run --config cfg_brno.py --steps all
Help on a command: seegma-preproc <command> --help. Details: docs/preprocessing/README.md."""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="seegma-preproc", description=DESCRIPTION,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", help=f"preprocessing/ folder to use (default: ${ENV_PIPELINE}, "
                                       f"else the one in this checkout)")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def command(name, text):
        return sub.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")

    def remote(p, several=False):
        if several:
            p.add_argument("--host", action="append", default=[], metavar="HOST",
                           help="server the page can run on, through ssh; repeat for several")
        else:
            p.add_argument("--host", help="server to run on, through ssh, from its shared installation")
        p.add_argument("--remote-pipeline", default=REMOTE_PIPELINE,
                       help=f"preprocessing/ folder on the server (default: {REMOTE_PIPELINE})")
        p.add_argument("--remote-python", default=REMOTE_PYTHON,
                       help=f"python on the server (default: {REMOTE_PYTHON})")

    def common(p):
        p.add_argument("-c", "--config", help="configuration file (default: $SEEGMA_CFG, else preprocessing/cfg.py); "
                                              "with --host, a path on the server")
        p.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
        remote(p)

    p = command("steps", "list the steps and mark those a configuration needs")
    p.add_argument("-c", "--config", help="configuration whose steps to mark (default: $SEEGMA_CFG)")
    remote(p)
    p.set_defaults(func=_cmd_steps)
    p = command("check", "check the configuration, the preproc table and the files they name (check_config.py)")
    common(p)
    p.set_defaults(func=_cmd_check)
    p = command("run", "run the chosen steps in pipeline order; the first that fails stops the rest")
    common(p)
    p.add_argument("--steps", nargs="+", required=True, metavar="STEP",
                   help="01 02 03 04 05_A 05_B 06 (or 1, 5a, step03...), or all: every step the configuration needs")
    p.add_argument("--runs", help="limit step03 and step06 to these runs, e.g. 01,03 (no other step takes it)")
    p.set_defaults(func=_cmd_run)
    p = command("status", "show the study's tracking table (status.py)")
    common(p)
    p.add_argument("--step", help="show the columns of one step instead of the dates")
    p.add_argument("--all", action="store_true", help="show every row and column of the table")
    p.set_defaults(func=_cmd_status)
    p = command("report", "write the page of each recording and the study index (report.py)")
    common(p)
    p.set_defaults(func=_cmd_report)
    p = command("web", "check, run and follow the steps from a browser page served on 127.0.0.1")
    p.add_argument("--port", type=int, default=8765, help="port of the page (default: %(default)s)")
    p.add_argument("--no-browser", action="store_true",
                   help="do not open a browser (on a server: open the page through an ssh tunnel)")
    remote(p, several=True)
    p.set_defaults(func=_cmd_web)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
