"""The pipeline's folder (preprocessing/: functions/, logger_config...) is on sys.path for every test
module, so that they import `functions` as the steps do; and the fixture that copies a built study."""
import itertools
import sys

import pytest

from support import PIPELINE, copy_study

if PIPELINE not in sys.path:
    sys.path.insert(0, PIPELINE)


@pytest.fixture
def study_copy(tmp_path):
    """study_copy(root) -> (root, cfg_dir) of a copy of a built study in the test's own folder: what a
    test changes in it (a setting, a step run again) stays out of the study the other tests read."""
    numbers = itertools.count()
    return lambda root: copy_study(root, tmp_path / f"copy{next(numbers)}")
