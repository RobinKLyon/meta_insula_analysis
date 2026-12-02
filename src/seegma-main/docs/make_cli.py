"""Write docs/cli.md: the help of each command-line tool of sEEGma and of each of its commands.

    python docs/make_cli.py            # writes the page
    python docs/make_cli.py --check    # exit status 1 when the page is not up to date

The page is the text argparse prints for `--help`, taken from the parsers the tools build: to change a
line, change the help in the tool. Nothing runs: the parser is caught where the tool would parse its
arguments. tests/test_cli_doc.py compares the page with `render()`.
"""
import argparse
import importlib
import os
import sys
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAGE = os.path.join(HERE, "cli.md")
WIDTH = 100  # the help is wrapped at this width, whatever the terminal

# (command, module:function of pyproject.toml's [project.scripts], its guide), in the order of a study
TOOLS = [
    ("seegma-intake", "seegma.intake:main", ("Intake", "preprocessing/intake.md")),
    ("seegma-localise", "seegma.localisation.cli:main", ("Localisation", "localisation/README.md")),
    ("seegma-preproc", "seegma.preproc_cli:main", ("Preprocessing", "preprocessing/README.md")),
]


class _Parser(Exception):
    def __init__(self, parser):
        self.parser = parser


def parser(entry):
    """The ArgumentParser `entry` builds, caught before it parses anything."""
    module, function = entry.split(":")
    main = getattr(importlib.import_module(module), function)

    def caught(self, *args, **kwargs):
        raise _Parser(self)

    with mock.patch.object(argparse.ArgumentParser, "parse_args", caught):
        try:
            main([])
        except _Parser as found:
            return found.parser
    raise RuntimeError(f"{entry} returned without parsing its arguments")


def commands(p):
    """The parser's commands, {name: parser}, in the order of its help."""
    for action in p._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def help_text(p):
    with mock.patch.dict(os.environ, {"COLUMNS": str(WIDTH + 2)}):
        return p.format_help().rstrip()


def first_line(p):
    return (p.description or "").strip().split("\n")[0].rstrip(".")


def render():
    """The page, as text."""
    sys.path.insert(0, os.path.join(ROOT, "library"))
    tools = [(name, parser(entry), guide) for name, entry, guide in TOOLS]
    out = ["# Command-line tools", "",
           "<!-- Written by docs/make_cli.py from the parsers of the tools: do not edit, run the script",
           "     again. -->", "",
           "The `seegma` environment installs three commands. `--help` prints what follows, for a tool",
           "(`seegma-preproc --help`) or one of its commands (`seegma-preproc run --help`).", "",
           "| command | what it does | guide |", "|---|---|---|"]
    for name, p, guide in tools:
        out.append(f"| [`{name}`](#{name}) | {first_line(p)} | [{guide[0]}]({guide[1]}) |")
    for name, p, _ in tools:
        out += ["", f"## {name}", "", "```text", help_text(p), "```"]
        for command, sub in commands(p).items():
            out += ["", f"### {name} {command}", "", "```text", help_text(sub), "```"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    page = render()
    if "--check" in sys.argv[1:]:
        with open(PAGE, encoding="utf-8") as f:
            sys.exit(0 if f.read() == page else f"{PAGE} is not up to date: run {os.path.relpath(__file__, ROOT)}")
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{PAGE}: {page.count(chr(10) + '### ')} commands of {len(TOOLS)} tools")
