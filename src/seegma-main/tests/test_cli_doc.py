"""docs/cli.md is the help docs/make_cli.py takes from the parsers of the command-line tools: an option
added, renamed or described otherwise without the page being written again fails here."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "docs", "make_cli.py")


def _generator():
    spec = importlib.util.spec_from_file_location("make_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_cli_page_is_the_one_the_generator_writes():
    make = _generator()
    with open(make.PAGE, encoding="utf-8") as f:
        page = f.read()
    assert page == make.render(), (
        "docs/cli.md is behind the help of the command-line tools: "
        "run `python docs/make_cli.py` and commit the page")


def test_every_tool_of_pyproject_is_on_the_page():
    make = _generator()
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as f:
        text = f.read()
    scripts = text.split("[project.scripts]")[1].split("\n[")[0]
    declared = {line.split("=")[0].strip() for line in scripts.splitlines() if "=" in line}
    assert declared == {name for name, _, _ in make.TOOLS}
