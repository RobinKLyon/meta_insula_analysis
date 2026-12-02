"""What the tests of preprocessing share: where the pipeline is, how a step is run on a synthetic
study (tests/pipeline_data.py), how a built study is copied, and how a module skips itself when an
optional package is missing. Standard library and pytest only: importing it costs nothing.
"""
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PIPELINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing")

# what the steps need beyond the library's core (pyproject.toml, the `dev` extra)
PIPELINE_PACKAGES = ("mne", "mne_bids", "pyprep", "edfio", "micromed_io", "psutil", "filelock")


def require(*packages):
    """Skip the module (call it at its top, before the imports that need them) unless every package imports."""
    for package in packages:
        pytest.importorskip(package)


# Runs a step with THIS study's cfg.py. Not `python <step>.py`: Python puts the script's own folder
# first on sys.path, so the user's preprocessing/cfg.py, when there is one, would be imported instead -
# and the step would run on the user's real data. Here the study's folder comes first, then the
# pipeline's (for functions/ and logger_config), and the step runs as __main__.
LAUNCHER = ("import os, runpy, sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import cfg; "
            "assert os.path.samefile(os.path.dirname(cfg.__file__), sys.argv[1]), "
            "f'wrong cfg.py imported: {cfg.__file__}'; "
            "runpy.run_path(sys.argv[3], run_name='__main__')")


def run_step(script, cfg_dir, cwd):
    # an existing PYTHONPATH is kept, so that seegma is found where it is not pip-installed
    env = dict(os.environ, MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    env.pop("SEEGMA_CFG", None)   # the user's configuration, set in this terminal, is not the study's
    proc = subprocess.run([sys.executable, "-c", LAUNCHER, cfg_dir, PIPELINE,
                           os.path.join(PIPELINE, script)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"{script} failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    return proc


def one(root, pattern):
    """The only file of the study's outputs (root/out) matching `pattern`."""
    found = glob.glob(str(root / "out" / "**" / pattern), recursive=True)
    assert len(found) == 1, f"{pattern}: {found}"
    return found[0]


def copy_study(root, destination):
    """A copy of a built study (make_study, then some of its steps) at `destination`, to run more steps
    on without touching the original: a test that changes the study works on a copy, and the tests
    that only read it keep sharing one. The paths are absolute in cfg.py, so they are rewritten.
    `destination` may exist, empty. Returns the copy's root and the folder of its cfg.py."""
    root, destination = Path(root), Path(destination)
    shutil.copytree(root, destination, symlinks=True, dirs_exist_ok=True)
    cfg = destination / "cfg" / "cfg.py"
    # the paths as cfg.py writes them (repr: on Windows, each \ doubled), and as they are
    text = cfg.read_text(encoding="utf-8").replace(repr(str(root))[1:-1], repr(str(destination))[1:-1])
    cfg.write_text(text.replace(str(root), str(destination)), encoding="utf-8")
    return destination, str(cfg.parent)
