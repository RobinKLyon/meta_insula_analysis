"""seegma.bids.note_channel_status: a note per channel in the status_description of channels.tsv."""
import pandas as pd
import pytest

pytest.importorskip("mne_bids")
from mne_bids import BIDSPath  # noqa: E402

from seegma.bids import note_channel_status  # noqa: E402


def test_notes_are_added_after_what_is_there(tmp_path):
    run = BIDSPath(subject="01", session="01", task="nap", acquisition="seeg", run="01",
                   datatype="ieeg", root=tmp_path)
    path = run.copy().update(suffix="channels", extension=".tsv").fpath
    path.parent.mkdir(parents=True)
    path.write_text("name\ttype\tstatus\tstatus_description\n"
                    "A01\tSEEG\tbad\tn/a\nA02\tSEEG\tgood\tn/a\nA03\tSEEG\tgood\tn/a\n")
    note_channel_status(run, {"A01": "hf noise", "A02": "flagged auto (ied), kept"})
    note_channel_status(run, {"A01": "interpolated in step01: 5 NaN samples", "Z9": "absent"})
    table = pd.read_csv(path, sep="\t", keep_default_na=False)
    assert table["status_description"].tolist() == [
        "hf noise; interpolated in step01: 5 NaN samples", "flagged auto (ied), kept", "n/a"]


def test_a_channel_set_to_zero_by_the_cleaning_is_marked_bad_and_says_why(tmp_path):
    from seegma.bids import note_interpolated_channels
    run = BIDSPath(subject="01", session="01", task="nap", acquisition="seeg", run="01",
                   datatype="ieeg", root=tmp_path)
    path = run.copy().update(suffix="channels", extension=".tsv").fpath
    path.parent.mkdir(parents=True)
    path.write_text("name\ttype\tstatus\tstatus_description\n"
                    "A01\tSEEG\tgood\tn/a\nPleth\tMISC\tgood\tn/a\n")
    extremes = tmp_path / "extremes.csv"
    (tmp_path / "extremes_summary.csv").write_text(
        "Channel,n_samples,n_segments,longest_segment,n_zeroed\nPleth,1000,1,1000,1000\nA01,3,1,3,0\n")
    note_interpolated_channels(run, str(tmp_path / "nans.csv"), str(extremes), 1000.0)
    table = pd.read_csv(path, sep="\t", keep_default_na=False).set_index("name")
    assert table.loc["Pleth", "status"] == "bad" and table.loc["A01", "status"] == "good"
    assert table.loc["Pleth", "status_description"].startswith("set to 0 in step01")
    assert table.loc["A01", "status_description"] == "interpolated in step01: 3 samples above 1000 V"
