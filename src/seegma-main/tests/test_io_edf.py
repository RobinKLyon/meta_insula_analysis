"""seegma.io.edf: what its writer writes, its reader and mne read back the same."""
import numpy as np
import pytest

mne = pytest.importorskip("mne")

from seegma.io.edf import (DIG_MAX, DIG_MIN, _format_edf_number, load_edf_copy,  # noqa: E402
                               parse_edf_header, read_edf_annotations, read_edf_chunk, tal_records,
                               validate_edf_reader, write_edf_header)

SFREQ, N_SEC = 128, 12
NAMES = ["A01", "A02", "B01"]


def _write(path, data_uv, annotations):
    """An EDF+ file of 1-second records, as the pipeline's chunked export writes it."""
    from datetime import datetime, timezone

    phys_min, phys_max = data_uv.min(axis=1), data_uv.max(axis=1)
    gain = (phys_max - phys_min) / (DIG_MAX - DIG_MIN)
    digital = np.clip(np.round((data_uv - phys_min[:, None]) / gain[:, None]) + DIG_MIN,
                      DIG_MIN, DIG_MAX).astype("<i2")
    blocks, n_annot = tal_records(annotations, N_SEC)
    with open(path, "wb") as f:
        write_edf_header(f, NAMES, SFREQ, phys_min, phys_max,
                         datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), N_SEC,
                         ["uV"] * len(NAMES), annot_samples_per_record=n_annot)
        for r in range(N_SEC):
            f.write(digital[:, r * SFREQ:(r + 1) * SFREQ].tobytes())
            f.write(blocks[r].tobytes())
    # what the file holds: the header keeps the physical range to the 8 characters EDF allows
    pmin, pmax = (np.array([float(_format_edf_number(v)) for v in x]) for x in (phys_min, phys_max))
    return pmin[:, None] + (digital.astype(float) - DIG_MIN) * ((pmax - pmin) / (DIG_MAX - DIG_MIN))[:, None]


@pytest.fixture
def edf(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.normal(0, 40, (len(NAMES), SFREQ * N_SEC))
    annotations = ([1.5, 7.25], [0.0, 2.0], ["stim", "réveil"])
    path = tmp_path / "rec.edf"
    held = _write(path, data, annotations)
    return str(path), held, annotations


def test_header_and_samples_match_what_was_written(edf):
    path, held, _ = edf
    header = parse_edf_header(path)
    assert header["ch_names"] == NAMES
    assert np.all(header["sfreq_per_ch"] == SFREQ)
    assert header["meas_date"].isoformat() == "2026-01-02T03:04:05+00:00"
    chunk = read_edf_chunk(path, header, [0, 2], 200, 900)   # across record boundaries
    assert np.allclose(chunk, held[[0, 2], 200:900])


def test_annotations_round_trip_in_utf8(edf):
    path, _, (onsets, durations, descriptions) = edf
    got = read_edf_annotations(path, parse_edf_header(path))
    assert np.allclose(got[0], onsets) and np.allclose(got[1], durations)
    assert got[2] == descriptions                              # the accent survives
    raw = load_edf_copy(path)                                  # and mne accepts the copy
    assert list(raw.annotations.description) == descriptions


def test_reader_agrees_with_mne(edf):
    path, held, _ = edf
    header = parse_edf_header(path)
    validate_edf_reader(path, header, [0, 1, 2], NAMES, factor=1e-6, n_check_seconds=5)
    raw = load_edf_copy(path)
    assert np.allclose(raw.get_data() * 1e6, held, atol=1e-6)


def test_missing_copy_says_to_run_step01(tmp_path):
    with pytest.raises(FileNotFoundError, match="run step01"):
        load_edf_copy(str(tmp_path / "absent.edf"))


@pytest.mark.parametrize("fields, expected", [
    (["HP:0.1Hz LP:75Hz N:50Hz"] * 2 + ["HP:DC LP:1kHz"], {"HighPass": 0.1, "LowPass": 75.0}),
    (["HP:DC"] * 3, {"HighPass": None}),          # not engaged; the low-pass is not stated
    (["", "", "HP:0.1Hz"], None),                 # most channels state nothing
])
def test_the_prefiltering_field_gives_the_hardware_filters(edf, fields, expected):
    from seegma.io.edf import read_edf_hardware_filters

    path = edf[0]
    ns = len(NAMES) + 1                           # the data signals, then EDF Annotations
    with open(path, "r+b") as f:
        for i, text in enumerate(fields + ["HP:5Hz"]):  # the annotation channel is not counted
            f.seek(256 + ns * (16 + 80 + 8 * 5) + i * 80)
            f.write(text.ljust(80).encode("ascii"))
    assert read_edf_hardware_filters(path) == expected


# ----------------------------------------------------------------------
# A discontinuous EDF (EDF+D): each stretch between two gaps is a run
# ----------------------------------------------------------------------

def _write_edfd(path, data_uv, stamps, annotations=(), discontinuous=True):
    """An EDF+ of 1-second records whose time stamps are `stamps` (text, '0.999'), marked EDF+D, with
    `annotations` [(record, onset, text)] written in the record given."""
    from datetime import datetime, timezone

    n = len(stamps)
    phys_min, phys_max = data_uv.min(axis=1), data_uv.max(axis=1)
    gain = (phys_max - phys_min) / (DIG_MAX - DIG_MIN)
    digital = np.clip(np.round((data_uv - phys_min[:, None]) / gain[:, None]) + DIG_MIN,
                      DIG_MIN, DIG_MAX).astype("<i2")
    blocks = [bytearray(f"+{s}\x14\x14".encode()) for s in stamps]
    for record, onset, text in annotations:
        blocks[record] += f"\x00+{onset}\x14{text}\x14".encode()
    size = 32                                              # 2-byte samples of the annotation signal
    with open(path, "wb") as f:
        write_edf_header(f, NAMES, SFREQ, phys_min, phys_max,
                         datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), n,
                         ["uV"] * len(NAMES), annot_samples_per_record=size)
        for r in range(n):
            f.write(digital[:, r * SFREQ:(r + 1) * SFREQ].tobytes())
            f.write(bytes(blocks[r]).ljust(2 * size, b"\x00"))
    if discontinuous:
        with open(path, "r+b") as f:
            f.seek(192)
            f.write(b"EDF+D")
    pmin, pmax = (np.array([float(_format_edf_number(v)) for v in x]) for x in (phys_min, phys_max))
    return pmin[:, None] + (digital.astype(float) - DIG_MIN) * ((pmax - pmin) / (DIG_MAX - DIG_MIN))[:, None]


@pytest.fixture
def edfd(tmp_path):
    """4 s of signal, a gap of 96 s, then 6 s: the records 0-3 at 0-3 s, 4-9 at 100-105 s."""
    data = np.random.default_rng(1).normal(0, 40, (len(NAMES), SFREQ * 10))
    stamps = ["0", "1", "2", "3"] + [str(100 + i) for i in range(6)]
    path = tmp_path / "ses" / "rec.EDF"
    path.parent.mkdir()
    held = _write_edfd(path, data, stamps, [(1, "1.5", "before"), (5, "101.25", "after")])
    return path, held


def test_an_edfd_named_whole_names_its_runs(edfd):
    path, _ = edfd
    with pytest.raises(ValueError, match=r"EDF\+D.*rec_seg-01\.EDF \(4\.0 s from 03:04:05\), "
                                         r"rec_seg-02\.EDF \(6\.0 s from 03:05:45\)"):
        parse_edf_header(str(path))


def test_each_stretch_of_an_edfd_is_a_run_read_alone(edfd):
    from seegma.io import formats

    path, held = edfd
    assert formats.source_recordings(str(path.parent)) == ["rec_seg-01.EDF", "rec_seg-02.EDF"]
    run = str(path.parent / "rec_seg-02.EDF")
    assert formats.is_source_recording(run) and formats.source_format(run) == ".edf"
    header = parse_edf_header(run)
    assert header["n_samples_per_ch"].tolist() == [6 * SFREQ] * len(NAMES)
    assert header["meas_date"].isoformat() == "2026-01-02T03:05:45+00:00"   # +100 s
    assert np.allclose(read_edf_chunk(run, header, [0, 2], 100, 700), held[[0, 2], 4 * SFREQ + 100:4 * SFREQ + 700])
    onsets, _, descriptions = read_edf_annotations(run, header)
    assert np.allclose(onsets, [1.25]) and descriptions == ["after"]
    validate_edf_reader(run, header, [0, 1], NAMES[:2], factor=1e-6, n_check_seconds=5)
    assert formats.read_source_hardware_filters(run) is None      # the header of its file, which states none

    first = parse_edf_header(str(path.parent / "rec_seg-01.EDF"))
    assert first["n_samples_per_ch"][0] == 4 * SFREQ
    assert read_edf_annotations(str(path.parent / "rec_seg-01.EDF"), first)[2] == ["before"]
    with pytest.raises(ValueError, match="2 stretch.*no _seg-03"):
        parse_edf_header(str(path.parent / "rec_seg-03.EDF"))


def test_a_step01_copy_of_a_run_holds_its_stretch_only(edfd, tmp_path):
    from seegma.io.export import clean_and_export_edf, open_recording

    path, held = edfd
    copy = tmp_path / "copy.edf"
    source = open_recording(str(path.parent / "rec_seg-02.EDF"))
    clean_and_export_edf(source, str(tmp_path / "nans.csv"), str(tmp_path / "extremes.csv"), str(copy),
                         thresh=1.0)
    raw = load_edf_copy(str(copy))
    assert raw.n_times == 6 * SFREQ
    assert np.allclose(raw.get_data() * 1e6, held[:, 4 * SFREQ:], atol=0.01)
    assert list(raw.annotations.description) == ["after"] and np.allclose(raw.annotations.onset, [1.25])


def test_an_edfd_whose_stamps_are_rounded_is_one_recording(tmp_path):
    from seegma.io import formats

    data = np.random.default_rng(2).normal(0, 40, (len(NAMES), SFREQ * 4))
    path = tmp_path / "rec.edf"
    held = _write_edfd(path, data, ["0.5", "1.499", "2.501", "3.5"])   # ms jitter, below half a sample
    assert formats.source_recordings(str(tmp_path)) == ["rec.edf"]
    header = parse_edf_header(str(path))
    assert header["n_samples_per_ch"][0] == 4 * SFREQ
    assert header["meas_date"].isoformat() == "2026-01-02T03:04:05.500000+00:00"
    assert np.allclose(read_edf_chunk(str(path), header, [1], 0, 4 * SFREQ), held[[1]])


def test_an_edfd_whose_records_overlap_is_refused(tmp_path):
    data = np.zeros((len(NAMES), SFREQ * 3)) + np.arange(SFREQ * 3)
    path = tmp_path / "rec.edf"
    _write_edfd(path, data, ["0", "1", "1.5"])
    with pytest.raises(ValueError, match="record 2 .* overlap"):
        parse_edf_header(str(path))


def test_a_continuous_file_named_like_a_run_is_that_file(tmp_path):
    data = np.random.default_rng(3).normal(0, 40, (len(NAMES), SFREQ * 2))
    path = tmp_path / "night_seg-01.edf"                     # a step01 copy of a Neuralynx run
    _write_edfd(path, data, ["0", "1"], discontinuous=False)
    assert parse_edf_header(str(path))["n_samples_per_ch"][0] == 2 * SFREQ
