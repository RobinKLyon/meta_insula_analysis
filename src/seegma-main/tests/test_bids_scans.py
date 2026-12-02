"""seegma.bids.note_in_scans: a column of scans.tsv, one value per run, described in scans.json."""
import json

import pandas as pd
import pytest

pytest.importorskip("mne_bids")
from mne_bids import BIDSPath  # noqa: E402

from seegma.bids import note_in_scans  # noqa: E402


def _run(root, run):
    return BIDSPath(subject="01", session="01", task="consciousNap", acquisition="seeg", run=run,
                    datatype="ieeg", root=root)


@pytest.fixture
def scans(tmp_path):
    # as write_raw_bids leaves it: one row per run, an acq_time
    path = tmp_path / "sub-01" / "ses-01" / "sub-01_ses-01_scans.tsv"
    path.parent.mkdir(parents=True)
    rows = [f"ieeg/{_run(tmp_path, r).basename}_ieeg.edf\tn/a" for r in ("01", "02")]
    path.write_text("filename\tacq_time\n" + "\n".join(rows) + "\n")
    return tmp_path, path


def test_each_run_gets_its_value_and_keeps_it(scans):
    root, path = scans
    note_in_scans(_run(root, "02"), "run_label", "nap", "the part of the protocol")
    assert pd.read_csv(path, sep="\t", keep_default_na=False)["run_label"].tolist() == ["n/a", "nap"]
    note_in_scans(_run(root, "01"), "run_label", "psychom", "the part of the protocol")
    table = pd.read_csv(path, sep="\t", keep_default_na=False)
    assert table["run_label"].tolist() == ["psychom", "nap"]
    assert table["acq_time"].tolist() == ["n/a", "n/a"]
    sidecar = json.loads(path.with_suffix(".json").read_text())
    assert sidecar == {"run_label": {"Description": "the part of the protocol"}}


def test_a_run_not_written_yet_is_refused(scans):
    root, _ = scans
    with pytest.raises(ValueError, match="no row for"):
        note_in_scans(_run(root, "03"), "run_label", "nap", "")
