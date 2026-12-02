"""step01 on several subjects: the electrode names of EVERY subject are decided before anything is
copied, so that the copies then run unattended; a subject whose names wait is not copied, the others are.

Two subjects of the synthetic study (tests/pipeline_data.py): the first's anatomy file names its
electrodes as the recording does, the second's calls electrode B 'BX'. In 'file' mode the first run
writes the decisions table of the second subject and copies the first only, whose names needed no
decision: the second is a failure of the summary. Once the table is filled in, the second run copies
the second subject, and leaves the copy of the first as it is.

Needs the seegma environment, as test_pipeline_smoke.py does.
"""
import os
import shutil
from pathlib import Path

import pytest

from support import LAUNCHER, PIPELINE, require

require("mne_bids", "pyprep", "edfio", "micromed_io", "psutil", "filelock")

import pandas as pd  # noqa: E402

from pipeline_data import SUBJECT, edf_copy, make_study  # noqa: E402

SECOND = "GRE_SMOKE2"
STEP01 = "step01_clean_and_export_edf.py"


def _run_step01(cfg_dir, cwd):
    import subprocess
    import sys
    env = dict(os.environ, MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    return subprocess.run([sys.executable, "-c", LAUNCHER, cfg_dir, PIPELINE,
                           os.path.join(PIPELINE, STEP01)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=900)


def _add_second_subject(data):
    """The same recording, with an anatomy file calling electrode B 'BX'."""
    shutil.copytree(data / SUBJECT / "ses-01", data / SECOND / "ses-01")
    anat = pd.read_csv(data / SUBJECT / f"{SUBJECT}_anat.csv")
    anat["Contact"] = anat["Contact"].str.replace(r"^B", "BX", regex=True)
    anat.to_csv(data / SECOND / f"{SECOND}_anat.csv", index=False)
    table = pd.read_csv(data / "preproc_table.csv", dtype=str, keep_default_na=False)
    second = table.iloc[[0]].assign(CHU_ID=SECOND, patient_number="2", anat_file=f"{SECOND}_anat.csv")
    pd.concat([table, second]).to_csv(data / "preproc_table.csv", index=False)


@pytest.mark.slow
def test_a_subject_whose_names_wait_is_not_copied_the_others_are(tmp_path):
    cfg_dir = make_study(str(tmp_path))
    data = tmp_path / "data"
    _add_second_subject(data)
    copies = [Path(edf_copy(tmp_path / "out", number)) for number in (1, 2)]

    first = _run_step01(cfg_dir, str(tmp_path))
    assert first.returncode != 0
    output = first.stdout + first.stderr
    assert "Electrode names left to decide for 1 subject(s), not copied" in output
    assert f"FAILED     {SECOND} ses-01" in output
    assert copies[0].exists() and not copies[1].exists()
    first_copy = copies[0].stat().st_mtime
    names = tmp_path / "out" / "sub-02" / "sub-02_electrode_names.csv"   # by its number, not its CHU_ID
    table = pd.read_csv(names, dtype=str, keep_default_na=False)
    assert ("B", "BX") in set(zip(table["recording"], table["anatomy"]))

    # the decisions, as the user writes them in the table
    pair = (table["recording"] != "") & (table["anatomy"] != "")
    table["validated"] = ["yes" if p else "ignored" for p in pair]
    table.to_csv(names, index=False)

    second = _run_step01(cfg_dir, str(tmp_path))
    assert second.returncode == 0, second.stdout[-4000:] + second.stderr[-4000:]
    assert all(copy.exists() for copy in copies)
    assert copies[0].stat().st_mtime == first_copy  # already copied: not made again
