"""seegma.io.formats: the registry dispatches to the right reader, and grows by registration."""
import numpy as np
import pytest

mne = pytest.importorskip("mne")

from seegma.io import formats  # noqa: E402


@pytest.fixture
def fif(tmp_path):
    info = mne.create_info(["A01", "A02", "B01"], 256.0, "seeg")
    data = np.random.default_rng(1).normal(0, 50e-6, (3, 256 * 20))
    raw = mne.io.RawArray(data, info, verbose="error")
    raw.set_annotations(mne.Annotations([2.0, 11.5], [0.0, 1.0], ["stim", "response"]))
    path = str(tmp_path / "rec_raw.fif")
    raw.save(path, verbose="error")
    return path, data


def test_mne_lazy_format_reads_windows_and_annotations(fif):
    path, data = fif
    header = formats.parse_source_header(path)
    assert header["format"] == ".fif" and header["ch_names"] == ["A01", "A02", "B01"]
    chunk = formats.read_source_chunk(path, header, [0, 2], 1000, 3000)
    assert np.allclose(chunk, data[[0, 2], 1000:3000])
    onsets, durations, descriptions = formats.read_source_annotations(path, header)
    assert np.allclose(onsets, [2.0, 11.5]) and descriptions == ["stim", "response"]
    formats.validate_source_reader(path, header, [0, 1], header["ch_names"], 1.0)
    assert formats.measure_source_clock_drift(path) is None


def test_unsupported_extension_names_the_supported_ones(tmp_path):
    with pytest.raises(ValueError, match=r"\.edf"):
        formats.parse_source_header(str(tmp_path / "rec.xyz"))


def test_a_registered_format_is_dispatched_to(tmp_path):
    calls = []
    formats.register_format(
        ".fake", header=lambda p: calls.append("header") or dict(format=".fake", ch_names=["x"], meas_date=None),
        read_chunk=lambda p, h, idx, a, b: np.zeros((len(idx), b - a)),
        annotations=lambda p, h: (np.array([]), np.array([]), []),
        validate=lambda *args: None, clock_drift=lambda p: 12.5)
    try:
        path = tmp_path / "rec.fake"
        path.write_bytes(b"")
        header = formats.parse_source_header(str(path))
        assert calls == ["header"] and ".fake" in formats.supported_formats()
        assert formats.read_source_chunk(str(path), header, [0], 0, 5).shape == (1, 5)
        assert formats.measure_source_clock_drift(str(path)) == 12.5
    finally:
        formats._REGISTRY.pop(".fake")


def test_dat_is_not_in_the_library():
    # the BCI2000 reader rests on GPL code and stays in the pipeline, which registers it. Checked in
    # a fresh interpreter: a test importing the pipeline's functions registers it in this one
    import subprocess
    import sys
    code = "from seegma.io import formats; print('.dat' in formats.supported_formats())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False"


VHDR = """Brain Vision Data Exchange Header File Version 1.0
[Common Infos]
DataFile=rec.eeg

[Comment]

A m p l i f i e r  S e t u p
============================
Number of channels: 4
Sampling Rate [Hz]: 1000
Sampling Interval [S]: 1000

Channels
--------
#     Name      Phys. Chn.    Resolution / Unit   Low Cutoff [s]   High Cutoff [Hz]   Notch [Hz]
1     A 01        1                0.1 µV             10              Off              Off
2     A02         2                0.1 µV             10              Off              Off
3     B01         3                0.1 µV             10              250              Off
4     ECG         4                0.5 µV             DC              250              Off

S o f t w a r e  F i l t e r s
==============================
#     Low Cutoff [s]   High Cutoff [Hz]   Notch [Hz]
1     0.3              30                 50
"""


def test_a_brainvision_header_gives_its_hardware_filters(tmp_path):
    path = tmp_path / "rec.vhdr"
    path.write_bytes(VHDR.encode("utf-8"))
    filters = formats.read_source_hardware_filters(str(path))
    # 10 s time constant: 1 / (2 pi 10) Hz; no low-pass shared by most channels (2 Off, 2 at 250)
    assert filters == {"HighPass": pytest.approx(1 / (2 * np.pi * 10))}
    path.write_bytes(VHDR.split("[Comment]")[0].encode("utf-8"))
    assert formats.read_source_hardware_filters(str(path)) is None


def test_a_format_without_hardware_filters_states_none(fif):
    assert formats.read_source_hardware_filters(fif[0]) is None
    assert formats.read_source_hardware_filters(None) is None
