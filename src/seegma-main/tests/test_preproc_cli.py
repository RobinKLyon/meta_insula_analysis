"""`seegma-preproc` (seegma.preproc_cli): the step scripts of preprocessing/ run from one command, as
processes of their own, with the same `--config` they take by hand. The scripts and cfg.py are not
touched: what runs from VS Code or a terminal runs as before.
"""
import os
import subprocess
import sys
import types

import pytest

from support import PIPELINE, PIPELINE_PACKAGES, require
from seegma import preproc_cli as cli


# --------------------------------------------------------------------------- no study needed

@pytest.mark.parametrize("text, expected", [
    ("01", "step01"), ("1", "step01"), ("step03", "step03"), ("05_A", "step05_A"), ("5a", "step05_A"),
    ("05b", "step05_B"), ("5-B", "step05_B"), ("STEP06", "step06"),
])
def test_a_step_is_named_in_several_ways(text, expected):
    assert cli.step_name(text) == expected


@pytest.mark.parametrize("text", ["7", "0", "05_C", "5ab", "all", "", "step"])
def test_what_is_not_a_step_is_refused(text):
    with pytest.raises(ValueError, match="is not a step"):
        cli.step_name(text)


def test_the_scripts_listed_are_those_of_the_pipeline():
    from functions import STEP_SCRIPTS, steps_needed
    from functions import tracking
    assert cli.STEP_SCRIPTS == STEP_SCRIPTS                       # the two copies agree
    assert tuple(STEP_SCRIPTS) == tracking.STEPS
    for script in STEP_SCRIPTS.values():
        assert os.path.isfile(os.path.join(PIPELINE, script))
    assert steps_needed(types.SimpleNamespace(has_task=True, has_sleep=True)) == list(tracking.STEPS)


def test_the_pipeline_folder_is_the_checkouts_or_the_one_named(tmp_path):
    assert os.path.samefile(cli.pipeline_dir(environ={}), PIPELINE)
    assert os.path.samefile(cli.pipeline_dir(environ={cli.ENV_PIPELINE: PIPELINE}), PIPELINE)
    with pytest.raises(SystemExit, match="does not hold the step scripts"):
        cli.pipeline_dir(str(tmp_path), environ={})
    with pytest.raises(SystemExit, match="SEEGMA_PIPELINE"):
        cli.pipeline_dir(environ={cli.ENV_PIPELINE: str(tmp_path)})


def test_the_steps_run_in_the_order_of_the_pipeline_whatever_the_order_given(capsys):
    cli.main(["run", "--config", "cfg_nowhere.py", "--steps", "6", "1", "5b", "--dry-run"])
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("==")]
    assert [line.split()[2] for line in lines] == [cli.STEP_SCRIPTS[s] for s in ("step01", "step05_B", "step06")]
    assert all("--config cfg_nowhere.py" in line for line in lines)   # as given: no such file to resolve
    assert "done: step01, step05_B, step06" in out


def test_runs_goes_to_step03_and_step06_alone():
    with pytest.raises(SystemExit, match="only step03 and step06 take it"):
        cli.main(["run", "--steps", "04", "06", "--runs", "01", "--dry-run"])
    a = types.SimpleNamespace(config=None, runs="01,03")
    for taking in ("step03", "step06"):
        (step, argv), = cli.commands(a, PIPELINE, [taking])
        assert argv[-2:] == ["--runs", "01,03"] and "--config" not in argv
    (step, argv), = cli.commands(a, PIPELINE, ["step05_B"])
    assert "--runs" not in argv


def test_the_launcher_and_the_steps_agree_on_which_take_runs():
    # the launcher does not import the pipeline: its list is a copy of the steps' own
    require(*PIPELINE_PACKAGES)
    sys.path.insert(0, PIPELINE)
    try:
        from functions.runs import STEPS_WITH_RUNS
    finally:
        sys.path.remove(PIPELINE)
    assert tuple(cli.TAKE_RUNS) == tuple(STEPS_WITH_RUNS)


def test_a_relative_config_is_resolved_from_the_current_folder_then_the_pipeline(tmp_path, monkeypatch):
    (tmp_path / "cfg_here.py").write_text("")
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_config("cfg_here.py", PIPELINE) == str(tmp_path / "cfg_here.py")
    assert cli.resolve_config("template_cfg.py", PIPELINE) == os.path.join(PIPELINE, "template_cfg.py")
    assert cli.resolve_config("cfg_nowhere.py", PIPELINE) == "cfg_nowhere.py"
    assert cli.resolve_config(None, PIPELINE) is None


# --------------------------------------------------------------------------- on a synthetic study

@pytest.fixture(scope="module")
def night(tmp_path_factory):
    require(*PIPELINE_PACKAGES)
    from pipeline_data import make_study
    root = tmp_path_factory.mktemp("night")
    cfg_dir = make_study(str(root))
    return root, os.path.join(cfg_dir, "cfg.py")


def _preproc(*args):
    env = dict(os.environ, MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    env.pop("SEEGMA_CFG", None)
    return subprocess.run([sys.executable, "-m", "seegma.preproc_cli", *args],
                          capture_output=True, text=True, env=env, timeout=900)


def test_steps_says_which_steps_a_night_needs(night):
    _, cfg = night
    proc = _preproc("steps", "--config", cfg)
    assert proc.returncode == 0, proc.stderr
    assert "--steps all runs step01, step03, step04, step05_A, step05_B, step06" in proc.stdout


def test_check_run_and_status_on_a_night(night):
    root, cfg = night
    proc = _preproc("check", "--config", cfg)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "check_config.py" in proc.stdout.splitlines()[0]

    proc = _preproc("status", "--config", cfg)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "No tracking table yet" in proc.stdout

    proc = _preproc("run", "--config", cfg, "--steps", "01")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "step01 done in" in proc.stdout and "done: step01" in proc.stdout
    from pipeline_data import edf_copy
    assert os.path.isfile(edf_copy(root / "out"))

    proc = _preproc("status", "--config", cfg)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [line for line in proc.stdout.splitlines() if "sub-01" in line]   # the subject by its number
    assert len(lines) == 1, proc.stdout
    fields = lines[0].split()
    assert fields[-8][:2] == "20" and ":" in fields[-7]            # step01's date, "YYYY-MM-DD HH:MM"
    assert fields[-6:] == ["-"] * 6                                # the other steps have not run

    proc = _preproc("status", "--config", cfg, "--step", "1")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "s01_date" in proc.stdout and "s01_code" in proc.stdout


def test_a_failing_step_stops_the_rest(night):
    root, cfg = night
    # a configuration that step03 refuses at load: the steps after it are not run
    bad = root / "cfg" / "cfg_bad.py"
    bad.write_text(open(cfg).read() + "\nsleep_task = 'yes'\n")
    proc = _preproc("run", "--config", str(bad), "--steps", "03", "04")
    assert proc.returncode != 0
    assert "step03 failed (status" in proc.stderr and "not run: step04" in proc.stderr


# --------------------------------------------------------------------------- on a host, through ssh

def test_a_host_runs_the_same_script_from_the_shared_installation():
    t = cli.Target(host="big-volta")
    argv = t.command("step03_check_channels_quality.py", ["--config", "/scratch/me/cfg night.py"], pidfile="/tmp/x.pid")
    assert argv[:1] == ["ssh"] and argv[-2] == "big-volta" and "BatchMode=yes" in argv
    assert argv[-1] == ("cd /opt/seegma/preprocessing && echo $$ > /tmp/x.pid && exec /opt/seegma-env/bin/python "
                        "step03_check_channels_quality.py --config '/scratch/me/cfg night.py'")
    assert t.stop_command("/tmp/x.pid")[-1] == "kill $(cat /tmp/x.pid) 2>/dev/null; rm -f /tmp/x.pid"
    assert t.config_args("cfg_x.py") == ["--config", "cfg_x.py"]       # a path there: not resolved here
    assert t.cwd is None and t.name == "big-volta" and t.new_pidfile().startswith("/tmp/seegma_preproc_")
    assert t.describe(argv).startswith("big-volta: cd /opt/seegma/preprocessing")
    other = cli.Target(host="big-meta", pipeline="/scratch/me/seegma/preprocessing", python="/scratch/me/env/bin/python")
    assert other.command(("-c", "print(1)"), [])[-1] == "cd /scratch/me/seegma/preprocessing && exec /scratch/me/env/bin/python -c 'print(1)'"


def test_this_computer_is_the_pipeline_folder_and_this_python():
    t = cli.Target(pipeline=PIPELINE)
    assert t.command("status.py", ["--all"]) == [sys.executable, os.path.join(PIPELINE, "status.py"), "--all"]
    assert t.command(("-c", "x"), []) == [sys.executable, "-c", "x"]
    assert t.cwd == PIPELINE and t.name == "this computer" and t.stop_command("p") is None and t.new_pidfile() is None


def test_a_dry_run_on_a_host_prints_the_ssh_command(capsys):
    cli.main(["run", "--host", "big-volta", "--config", "/scratch/me/cfg.py", "--steps", "05_A", "--dry-run"])
    out = capsys.readouterr().out
    assert "== big-volta: cd /opt/seegma/preprocessing && exec /opt/seegma-env/bin/python step05_A_score_sleep_stages.py --config /scratch/me/cfg.py" in out

