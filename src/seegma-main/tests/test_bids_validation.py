"""seegma.bids.validate_dataset: the BIDS validator run when installed, its verdict reported.

The real validator (Deno) is not needed: a stand-in executable on the PATH plays its part.
"""
import os
import stat

import pytest

pytest.importorskip("mne_bids")

from seegma.bids import validate_dataset  # noqa: E402


def _fake_validator(folder, output, status):
    path = folder / "fake-validator"
    path.write_text(f"#!/bin/sh\necho '{output}'\nexit {status}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.mark.skipif(os.name == "nt", reason="a shell script stands in for the validator")
@pytest.mark.parametrize("status, expected", [(0, True), (16, False)])
def test_the_validator_verdict_and_report(tmp_path, monkeypatch, status, expected):
    _fake_validator(tmp_path, "1 error: iEEGReference missing", status)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    report_path = tmp_path / "derivatives" / "bids_validator.txt"
    valid, report = validate_dataset(tmp_path, report_path, executable="fake-validator")
    assert valid is expected
    assert "iEEGReference missing" in report
    assert report_path.read_text().strip() == report


def test_no_validator_installed_says_how_to_get_one(tmp_path):
    valid, report = validate_dataset(tmp_path, tmp_path / "r.txt", executable="no-such-validator")
    assert valid is None
    assert "deno install" in report and not (tmp_path / "r.txt").exists()
