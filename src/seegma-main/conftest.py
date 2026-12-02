"""pytest set-up shared by tests/ and the docstring examples of library/seegma.

The examples are run as tests (--doctest-modules, pyproject.toml). Each optional part of seegma needs
its own extra (pyproject.toml), and an environment without it must skip what needs it rather than
fail: the unit tests do it with pytest.importorskip, and this file does it for the examples.

  - a module importing an optional package at its top is not collected when that package is missing;
  - an example raising ModuleNotFoundError (the package imported inside the function) is reported as
    skipped, naming the package.
"""
import doctest
import importlib.util

import pytest
from _pytest.doctest import DoctestItem

# library modules that import an optional package at the top of the file: {path: package}
_TOP_LEVEL_IMPORTS = {
    "library/seegma/bids.py": "mne_bids",
    "library/seegma/io/micromed.py": "micromed_io",
    "library/seegma/localisation": "nibabel",
}

collect_ignore = [path for path, package in _TOP_LEVEL_IMPORTS.items()
                  if importlib.util.find_spec(package) is None]


@pytest.fixture(autouse=True)
def no_configuration_requested(monkeypatch):
    """The configuration a terminal names (SEEGMA_CFG, preprocessing/functions/config.py) is the
    user's, with their real data: never the one a test loads."""
    monkeypatch.delenv("SEEGMA_CFG", raising=False)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.when != "call" or call.excinfo is None or not isinstance(item, DoctestItem):
        return
    error = call.excinfo.value
    if isinstance(error, doctest.UnexpectedException) and issubclass(error.exc_info[0], ModuleNotFoundError):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.reportinfo()[1] or 0,
                           f"Skipped: optional package missing ({error.exc_info[1]})")


# docstring examples of 10 s or more: marked slow like the tests, as a decorator cannot reach them
SLOW_EXAMPLES = {"seegma.stats.group.correspondence"}


def pytest_collection_modifyitems(items):
    for item in items:
        if isinstance(item, DoctestItem) and item.name in SLOW_EXAMPLES:
            item.add_marker(pytest.mark.slow)
