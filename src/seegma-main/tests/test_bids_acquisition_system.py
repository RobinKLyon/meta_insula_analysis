"""seegma.bids.acquisition_system: the Manufacturer of ieeg.json from the recording, else declared."""
import logging

import pytest

pytest.importorskip("mne_bids")

from seegma import bids  # noqa: E402


def test_a_format_that_states_nothing_takes_the_declaration():
    assert bids.acquisition_system("night.fif", "Blackrock") == {"Manufacturer": "Blackrock"}
    assert bids.acquisition_system("night.fif", "n/a") == {"Manufacturer": "n/a"}
    assert bids.acquisition_system("night.fif", None) == {"Manufacturer": "n/a"}


def test_a_trc_keeps_the_declaration():
    # its format is Micromed's, but its header names the amplifier by a code only
    assert bids.acquisition_system("night.TRC", "n/a") == {"Manufacturer": "n/a"}


def test_the_file_wins_and_the_log_says_it_disagrees(monkeypatch, caplog):
    stated = {"Manufacturer": "Micromed", "ManufacturersModelName": "ATLAS", "SoftwareVersions": "Pegasus 2.3.1"}
    monkeypatch.setattr(bids, "read_source_acquisition_system", lambda path: dict(stated))
    with caplog.at_level(logging.WARNING, logger="seegma.bids"):
        assert bids.acquisition_system("rec_seg-01", "Neuralynx") == stated
    assert "disagrees" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="seegma.bids"):
        assert bids.acquisition_system("rec_seg-01", "micromed") == stated   # the case is no disagreement
    assert "disagrees" not in caplog.text
