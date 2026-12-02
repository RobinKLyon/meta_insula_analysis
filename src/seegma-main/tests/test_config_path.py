"""Which configuration a step loads (preprocessing/functions/config.py): `--config <file>` on the
command line, else the environment variable SEEGMA_CFG, else the cfg.py of preprocessing/. Several
configurations then live in one checkout (Grenoble and Brno, epochs and continuous) instead of one
copy of the repository each. Called with no cfg.py.
"""
import os
import sys

import pytest

from functions import config
from functions.config import read_config, requested_config_path


@pytest.mark.parametrize("argv, environ, expected", [
    (["step02.py", "--config", "cfg_brno.py"], {}, "cfg_brno.py"),
    (["step02.py", "--config=cfg_brno.py"], {}, "cfg_brno.py"),
    (["step02.py"], {"SEEGMA_CFG": "cfg_night.py"}, "cfg_night.py"),
    # the command line wins over the terminal
    (["step02.py", "--config", "cfg_brno.py"], {"SEEGMA_CFG": "cfg_night.py"}, "cfg_brno.py"),
    (["step02.py"], {"SEEGMA_CFG": ""}, None),
    (["step02.py"], {}, None),
    # a Jupyter kernel (VS Code interactive window) has arguments of its own: left alone
    (["ipykernel_launcher.py", "--f=kernel.json"], {}, None),
])
def test_the_configuration_asked_for(argv, environ, expected):
    assert requested_config_path(argv, environ) == expected


def test_config_with_no_file_after_it_stops():
    with pytest.raises(SystemExit, match="--config"):
        requested_config_path(["step02.py", "--config"], {})


def test_the_file_named_is_loaded_from_the_current_folder(tmp_path, monkeypatch):
    (tmp_path / "cfg_brno.py").write_text("task = 'brno'\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SEEGMA_CFG", "cfg_brno.py")
    module = read_config()
    assert module.task == "brno"
    assert os.path.samefile(module.__file__, tmp_path / "cfg_brno.py")
    assert sys.modules["cfg"] is module           # what `import cfg` gives from then on


def test_a_relative_file_is_also_looked_for_in_preprocessing(tmp_path, monkeypatch):
    target = tmp_path / "preprocessing"
    target.mkdir()
    (target / "cfg_night.py").write_text("task = 'night'\n")
    monkeypatch.setattr(config, "_STEPS_DIR", str(target))
    monkeypatch.chdir(tmp_path)                    # not where the file is
    assert read_config("cfg_night.py").task == "night"


def test_a_missing_file_says_where_it_was_looked_for(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="looked for"):
        read_config("cfg_nowhere.py")
