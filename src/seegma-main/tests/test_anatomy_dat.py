"""functions/anatomy.get_elec_coordinates: the contacts of a VERA .dat named by their line, and a line
that cannot be read refused rather than skipped - which named the next contacts after the previous
ones, and gave them the wrong positions."""
import os

import pytest

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)

from functions.anatomy import get_elec_coordinates  # noqa: E402


def _dat(folder, lines):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "9^LA.dat"), "w") as f:
        f.write("\n".join(lines + ["info", "numpoints 3"]) + "\n")


def test_each_contact_is_named_by_its_line(tmp_path):
    _dat(tmp_path, ["1 2 3", "4 5 6", "7 8 9"])
    anat = get_elec_coordinates(str(tmp_path / "log.log"), str(tmp_path))
    assert anat["ElectrodeName"].tolist() == ["9^LA1", "9^LA2", "9^LA3"]
    # the patient's own T1, not a template: the column says so
    assert anat["MRI"].tolist()[2] == [7.0, 8.0, 9.0] and "MNI" not in anat


@pytest.mark.parametrize("bad", ["4 5", "4 five 6"])
def test_a_line_that_cannot_be_read_is_refused(tmp_path, bad):
    _dat(tmp_path, ["1 2 3", bad, "7 8 9"])
    with pytest.raises(ValueError, match="9\\^LA2: expected 3 coordinates"):
        get_elec_coordinates(str(tmp_path / "log.log"), str(tmp_path))
