"""The version is written once in the code and repeated where it has to be: kept in step here."""
import os
import re

import seegma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def test_the_version_is_the_same_everywhere():
    # pyproject.toml reads it from seegma.__version__ (dynamic); CITATION.cff and CHANGELOG.md repeat it
    assert re.search(r'^dynamic = \["version"\]', _read("pyproject.toml"), re.M)
    assert re.search(r'^version: "([^"]+)"', _read("CITATION.cff"), re.M).group(1) == seegma.__version__
    assert re.search(rf"^## {re.escape(seegma.__version__)}\b", _read("CHANGELOG.md"), re.M)
