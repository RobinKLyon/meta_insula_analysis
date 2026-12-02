"""seegma.io.neuralynx: a Pegasus folder, each stretch between a Start and a Stop a run, read with neo
(the folder of tests/neuralynx_data.py)."""
from datetime import datetime, timezone

import numpy as np
import pytest

pytest.importorskip("neo")

from seegma.io import formats, neuralynx  # noqa: E402
from neuralynx_data import (GAIN_UV, SFREQ, STRETCHES, T0_US, TTL_US, samples,  # noqa: E402
                            write_pegasus_folder)

NAME = "2026-06-02_12-40-06"


@pytest.fixture
def session(tmp_path):
    write_pegasus_folder(str(tmp_path / NAME))
    neuralynx.register_ncs_reader(["*_tt*"], 1.0)
    yield tmp_path
    neuralynx.register_ncs_reader()
    neuralynx._READERS.clear()


def _run(session, rank):
    return str(session / f"{NAME}_seg-{rank:02d}")


def test_each_stretch_between_two_stops_is_a_run(session):
    # the first files hold two stretches (the jitter is no gap), those of _0001 two more, the first
    # of them shorter than 1 s: numbered, but not a run
    runs = neuralynx.ncs_runs(str(session / NAME), ["*_tt*"])
    assert [(name[-6:], suffix, round(duration, 3)) for name, suffix, _, _, duration in runs] == [
        ("seg-01", "", 3.0), ("seg-02", "", 2.0), ("seg-03", "0001", 0.5), ("seg-04", "0001", 2.0)]
    assert formats.source_recordings(str(session)) == [f"{NAME}_seg-01", f"{NAME}_seg-02", f"{NAME}_seg-04"]
    assert formats.source_format(_run(session, 2)) == ".ncs" and formats.is_source_recording(_run(session, 2))
    assert not formats.is_source_recording(str(session / f"{NAME}.edf"))


def test_a_run_starts_at_its_first_record_in_the_wall_clock_time(session):
    header = formats.parse_source_header(_run(session, 1))
    assert header["ch_names"] == ["a1", "a2"] and header["unit_per_ch"] == ["uV", "uV"]
    assert header["sfreq_per_ch"].tolist() == [SFREQ, SFREQ]
    assert header["n_samples_per_ch"].tolist() == [6 * 512, 6 * 512]
    # the timestamp as Pegasus writes it, labelled UTC, as the .TRC: not the TimeCreated of the header
    assert header["meas_date"] == datetime.fromtimestamp(T0_US / 1e6, tz=timezone.utc)
    second = formats.parse_source_header(_run(session, 2))
    assert second["meas_date"] == datetime.fromtimestamp(STRETCHES[""][1][0] / 1e6, tz=timezone.utc)


def test_a_window_holds_the_samples_of_its_run_only(session):
    # the first stretch across its jitter, then the second: no zero for the gap between them
    header = formats.parse_source_header(_run(session, 1))
    chunk = formats.read_source_chunk(_run(session, 1), header, [1, 0], 1000, 3072)
    assert np.allclose(chunk[0], samples(1, 3072)[1000:] * GAIN_UV)
    assert np.allclose(chunk[1], samples(0, 3072)[1000:] * GAIN_UV)
    second = formats.parse_source_header(_run(session, 2))
    chunk = formats.read_source_chunk(_run(session, 2), second, [0], 0, 2048)
    assert np.allclose(chunk[0], samples(0, 5120)[3072:] * GAIN_UV)
    formats.validate_source_reader(_run(session, 1), header, [0, 1], header["ch_names"], 1.0)
    formats.validate_source_reader(_run(session, 2), second, [0, 1], second["ch_names"], 1.0)


def test_the_events_of_a_run(session):
    onsets, _, descriptions = formats.read_source_annotations(_run(session, 1),
                                                              formats.parse_source_header(_run(session, 1)))
    assert descriptions == ["Starting Recording"] and onsets.tolist() == [0.0]   # logged just before
    onsets, _, descriptions = formats.read_source_annotations(_run(session, 2),
                                                              formats.parse_source_header(_run(session, 2)))
    # the TTL by its value, as a trigger code; the note written during the stop belongs to no run
    assert descriptions == ["4"]
    assert onsets[0] == pytest.approx((TTL_US - STRETCHES[""][1][0]) / 1e6, abs=1 / SFREQ)


def test_the_filters_of_the_acquisition(session):
    assert formats.read_source_hardware_filters(_run(session, 4)) == {"HighPass": 0.1, "LowPass": 1000.0}


def test_the_acquisition_system_of_the_headers(session):
    assert formats.read_source_acquisition_system(_run(session, 1)) == {
        "Manufacturer": "Micromed", "ManufacturersModelName": "ATLAS", "SoftwareVersions": "Pegasus 2.3.1"}


def test_a_folder_names_its_run_only_when_it_holds_one(session):
    with pytest.raises(ValueError, match="holds 3 runs"):
        formats.parse_source_header(str(session / NAME))
    with pytest.raises(ValueError, match="no _seg-09"):
        formats.parse_source_header(_run(session, 9))


def test_the_micro_electrodes_at_another_rate_are_refused_unless_left_out(session):
    neuralynx.register_ncs_reader()
    with pytest.raises(ValueError, match="neuralynx_exclude"):
        formats.parse_source_header(_run(session, 1))
