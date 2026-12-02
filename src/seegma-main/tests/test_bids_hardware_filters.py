"""seegma.bids.hardware_filters and low_cutoff: a filter applied, not engaged, or not known."""
import struct
import types

import pandas as pd
import pytest

pytest.importorskip("mne_bids")
from mne_bids import BIDSPath  # noqa: E402

from seegma import bids  # noqa: E402


def test_a_high_pass_not_engaged_is_a_0_hz_cutoff_a_low_pass_is_left_out():
    assert bids.hardware_filters("night.fif", {"HighPass": None, "LowPass": None}) == {
        "HighPass": {"CutoffFrequency": 0.0}}
    assert bids.hardware_filters("night.fif", {"HighPass": 0.15, "LowPass": 300}) == {
        "HighPass": {"CutoffFrequency": 0.15}, "LowPass": {"CutoffFrequency": 300.0}}


def test_nothing_known_is_left_out():
    assert bids.hardware_filters("night.fif", {}) is None
    assert bids.hardware_filters("night.fif", {"LowPass": None}) is None


def test_the_file_wins_filter_by_filter(monkeypatch):
    # the .trc states its low-pass not engaged, says nothing of the high-pass: the declaration fills it
    monkeypatch.setattr(bids, "read_source_hardware_filters", lambda path: {"LowPass": None})
    assert bids.hardware_filters("night.trc", {"HighPass": 0.15, "LowPass": 300}) == {
        "HighPass": {"CutoffFrequency": 0.15}}


def test_a_trc_states_its_filters_as_cfg_declares_them(tmp_path, monkeypatch):
    micromed = pytest.importorskip("seegma.io.micromed")
    path = tmp_path / "rec.TRC"
    # a 200-byte header (BOData, at byte 138), then data that must not be read
    path.write_bytes(bytes(138) + struct.pack("I", 200) + bytes(58) + b"DATA" * 100)
    # three sEEG contacts at 0.15 Hz high-pass, low-pass not engaged; a marker channel set otherwise
    chans = [{"HiPass_Limit": 150, "LowPass_Limit": 0}] * 3 + [{"HiPass_Limit": 0, "LowPass_Limit": 0}]
    read = []
    monkeypatch.setattr(micromed, "_read_header", lambda data: read.append(data) or {"chans": chans})
    assert micromed.read_trc_hardware_filters(str(path)) == {"HighPass": 0.15, "LowPass": None}
    assert len(read[0]) == 200


def test_a_trc_that_cannot_be_read_raises(tmp_path):
    micromed = pytest.importorskip("seegma.io.micromed")
    if micromed._read_header is None:
        pytest.skip("this micromed_io has no _read_header")
    with pytest.raises(OSError):
        micromed.read_trc_hardware_filters(str(tmp_path / "moved.TRC"))


@pytest.mark.parametrize("hardware, info_highpass, expected", [
    (None, 0.0, "n/a"),                                    # not known
    ({"LowPass": {"CutoffFrequency": 300.0}}, 0.0, "n/a"),
    ({"HighPass": {"CutoffFrequency": 0.0}}, 0.0, "0.0"),  # not engaged: kept as mne-bids wrote it
    (None, 0.5, "0.5"),                                    # a high-pass raw.info states itself
])
def test_low_cutoff_is_na_only_when_the_high_pass_is_not_known(tmp_path, hardware, info_highpass, expected):
    run = BIDSPath(subject="01", session="01", task="nap", acquisition="seeg", run="01",
                   datatype="ieeg", root=tmp_path)
    path = run.copy().update(suffix="channels", extension=".tsv").fpath
    path.parent.mkdir(parents=True)
    path.write_text(f"name\ttype\tlow_cutoff\thigh_cutoff\n"
                    f"A01\tSEEG\t{info_highpass}\t256.0\nA02\tSEEG\t{info_highpass}\t256.0\n")
    raw = types.SimpleNamespace(info={"highpass": info_highpass})
    bids._note_unknown_high_pass(run, raw, hardware)
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert table["low_cutoff"].tolist() == [expected, expected]
    assert table["high_cutoff"].tolist() == ["256.0", "256.0"]
