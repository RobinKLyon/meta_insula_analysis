"""seegma.io.micromed: a recording holding channels not in a voltage unit (a polygraphy montage's
pulse in bpm, respiratory belts 'dimentionless') is read, and the reader self-check passes on it.

No .TRC can be committed, and writing a whole one is out of reach: the file here holds the samples
only, and micromed_io's MicromedTRC is given the header it would have parsed. Everything after the
header - the decoding, the conversion to Volts, the channel picks - is micromed_io's own code.
"""
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("micromed_io")
import micromed_io.trc  # noqa: E402
from micromed_io.header import ElectrodeReferences, MicromedHeader  # noqa: E402

from seegma.io import micromed  # noqa: E402
from seegma.preprocess.cleaning import replace_extremes  # noqa: E402

# An MKR channel before B1, as in the Grenoble montages: micromed_io's picks get it wrong (see
# validate_trc_reader), and asking for B1 is what shows it
NAMES = ["A1-G", "A2-G", "MKR+-MKR-", "B1-G", "BEAT+-BEAT-", "thor+-thor-"]
UNITS = ["μV", "μV", "μV", "mV", "bpm", "dimentionless"]
FACTORS = [0.1, 0.2, 0.05, 0.001, 1.0, 0.5]
GROUND = 32768
DATA_ADDRESS = 256
SFREQ = 256
N_SAMPLES = SFREQ * 12


class FakeTRC(micromed_io.trc.MicromedTRC):
    """MicromedTRC with the header set rather than parsed; get_data is micromed_io's."""

    def __init__(self, filename):
        micromed_io.trc.MicromedIO.__init__(self, None)
        self.filename = filename
        self.micromed_header = MicromedHeader(
            nb_of_channels=len(NAMES), min_sampling_rate=SFREQ, nb_of_bytes=2,
            ch_names=list(NAMES), data_address=DATA_ADDRESS, notes={}, markers={},
            recording_date=datetime(2019, 3, 1, 9, 0, 0),
            elec_refs=[ElectrodeReferences(factor=f, logic_ground=GROUND, units=u)
                       for f, u in zip(FACTORS, UNITS)])
        self.sfreq = SFREQ


@pytest.fixture
def trc(tmp_path, monkeypatch):
    raw = np.random.default_rng(0).integers(GROUND - 3000, GROUND + 3000, (len(NAMES), N_SAMPLES))
    head = bytearray(DATA_ADDRESS)
    head[138:142] = DATA_ADDRESS.to_bytes(4, "little")     # where MicromedTRC finds the samples
    path = tmp_path / "rec.TRC"
    path.write_bytes(bytes(head) + raw.T.astype("<u2").tobytes())   # interleaved, sample by sample
    monkeypatch.setattr(micromed, "MicromedTRC", FakeTRC)
    monkeypatch.setattr(micromed_io.trc, "MicromedTRC", FakeTRC)
    return str(path), raw


def test_micromed_io_refuses_a_non_voltage_channel_in_volts(trc):
    """The failure of issue #10: use_volt=True decodes every channel and stops at the first bpm."""
    path, _ = trc
    with pytest.raises(ValueError, match="Cannot convert data to Volts"):
        FakeTRC(path).get_data(start=0, stop=10, use_volt=True)


def test_each_channel_is_read_in_its_own_unit(trc):
    path, raw = trc
    header = micromed.parse_trc_header(path)
    assert header["unit_per_ch"] == ["V", "V", "V", "V", "bpm", ""]
    data = micromed.read_trc_signals_chunk(path, header, np.arange(len(NAMES)), 100, 400)
    to_unit = np.array([1e-6, 1e-6, 1e-6, 1e-3, 1.0, 1.0]) * FACTORS
    assert np.allclose(data, (raw[:, 100:400] - GROUND) * to_unit[:, None])


@pytest.mark.parametrize("checked", [[0, 1], [3, 0], [1, 3]])
def test_the_reader_self_check_passes_beside_non_voltage_channels(trc, checked):
    path, _ = trc
    header = micromed.parse_trc_header(path)
    micromed.validate_trc_reader(path, header, np.array(checked), None, 1.0)


def test_the_reader_self_check_still_catches_a_wrong_scaling(trc):
    path, _ = trc
    header = micromed.parse_trc_header(path)
    header["scale"] = header["scale"] * 1.5
    with pytest.raises(ValueError, match="mismatch"):
        micromed.validate_trc_reader(path, header, np.array([0, 1]), None, 1.0)


def test_a_channel_with_an_infinite_threshold_has_no_extreme_value():
    """What the export does for a channel not in Volts: a SpO2 of 95 % is not 95 V."""
    data = np.array([[0.0, 1e-5, 5.0, 3e-5], [95.0, 96.0, 97.0, 96.0]])
    out = replace_extremes(data.copy(), ["A1", "SpO2"], np.array([1e-3, np.inf]), None, collector=[])
    assert np.allclose(out[0], [0.0, 1e-5, 2e-5, 3e-5]) and np.array_equal(out[1], data[1])


def test_a_channel_invalid_throughout_is_set_to_zero_and_marked_in_the_report(tmp_path):
    """A channel with a wrong physical range is beyond the threshold in every sample: nothing to
    interpolate from. It is set to 0, the chunk says nothing at the console, and the merged report
    marks it, so that channels.tsv can say it was not repaired."""
    import logging
    import pandas as pd
    from seegma.log import write_collected_report

    data = np.array([[0.0, 1e-5, 5.0, 3e-5, 4e-5], [9e9] * 5])
    chunks = []
    out = replace_extremes(data.copy(), ["A1", "Pleth"], 1e-3, None, collector=chunks)
    assert np.array_equal(out[1], np.zeros(5)) and np.isclose(out[0, 2], 2e-5)
    assert chunks[0]["zeroed"].tolist() == [False, True]

    merged = write_collected_report(chunks, str(tmp_path / "extremes.csv"))
    summary = pd.read_csv(tmp_path / "extremes_summary.csv").set_index("Channel")
    assert summary.loc["Pleth", "n_zeroed"] == 5 and summary.loc["A1", "n_zeroed"] == 0
    assert merged["zeroed"].tolist() == [False, True]


def test_the_chunks_do_not_warn_and_a_lone_call_does(caplog, tmp_path):
    import logging
    data = np.array([[0.0, 5.0, 1e-5], [9e9, 9e9, 9e9]])
    with caplog.at_level(logging.INFO, logger="seegma.preprocess.cleaning"):
        replace_extremes(data.copy(), ["A1", "Pleth"], 1e-3, None, collector=[])
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="seegma.preprocess.cleaning"):
        replace_extremes(data.copy(), ["A1", "Pleth"], 1e-3, str(tmp_path / "extremes.csv"))
    assert [r for r in caplog.records if r.levelno >= logging.WARNING and "Pleth" in r.getMessage()]
