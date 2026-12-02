"""A recording whose channels are named after the inputs of the amplifier (C1 ... C256, some UAB
exports): the preproc table's `channel_map_file` gives the contact of each input, and step01 renames
the channels before it pairs them with the anatomy file (functions/channels.py, apply_channel_map).
"""
import os
import re

import pandas as pd
import pytest

from support import PIPELINE_PACKAGES, require, run_step

require(*PIPELINE_PACKAGES)
os.environ.setdefault("MPLBACKEND", "Agg")

import functions as func  # noqa: E402
from functions.channels import apply_channel_map, read_channel_map  # noqa: E402
from functions.check import check_all  # noqa: E402
from pipeline_data import SUBJECT, contact_names, edf_copy, make_study  # noqa: E402


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)
    return str(path)


def test_the_map_is_read_from_an_anatomy_table_or_a_table_of_its_own(tmp_path):
    anat = _write(tmp_path / "anat.csv", 'Contact,MNI,edf_channel\nRPIN1,"[5.2, -22.9, 1.5]",C3\n'
                                         'RPIN2,"[8.9, -23.2, 1.5]",C4\nRPIN3,"[12.5, -23.5, 1.5]",\n')
    assert read_channel_map(anat) == {"C3": "RPIN1", "C4": "RPIN2"}   # a contact not recorded: left out
    own = _write(tmp_path / "map.tsv", "input\tcontact\nC1\tA1\nC2\tA2\n")
    assert read_channel_map(own) == {"C1": "A1", "C2": "A2"}
    excel = _write(tmp_path / "map.csv", "Input;Contact\nC1;A1\n")           # saved by a French Excel
    assert read_channel_map(excel) == {"C1": "A1"}


@pytest.mark.parametrize("text, message", [
    ("Contact,MNI\nA1,x\n", "needs a column of the inputs"),
    ("input,contact\nC1,A1\nC1,A2\n", "input C1 is given two contacts, A1 and A2"),
    ("input,contact\nC1,A1\nC2,A1\n", "A1 (C1, C2)"),
    ("input,contact\nC1,\n", "gives no contact to any input"),
])
def test_an_ambiguous_map_is_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        read_channel_map(_write(tmp_path / "map.csv", text))


def test_the_channels_the_map_lists_are_renamed_the_others_kept(tmp_path):
    log = str(tmp_path / "run.log")
    path = _write(tmp_path / "map.csv", "input,contact\nC1,A1\nC2,A2\nC9,A9\n")
    assert apply_channel_map(log, ["C1", "C2", "C3", "TRIG"], path) == ["A1", "A2", "C3", "TRIG"]
    text = open(log).read()
    assert "C1 -> A1, C2 -> A2" in text
    assert "1 input(s) of the channel map are not channels of the recording" in text and "C9" in text


def test_a_map_of_another_recording_or_naming_a_channel_twice_stops(tmp_path):
    log = str(tmp_path / "run.log")
    other = _write(tmp_path / "other.csv", "input,contact\nX1,A1\n")
    with pytest.raises(ValueError, match="is it the map of this recording"):
        apply_channel_map(log, ["C1", "C2"], other)
    clash = _write(tmp_path / "clash.csv", "input,contact\nC1,TRIG\n")
    with pytest.raises(ValueError, match=r"already holds on other channels: \['TRIG'\]"):
        apply_channel_map(log, ["C1", "TRIG"], clash)


def _study_named_after_the_inputs(tmp_path):
    """The synthetic study, its sEEG channels relabelled C1 ... Cn in the EDF header (the signal
    unchanged), and a channel map giving their contacts back in the preproc table."""
    cfg_dir = make_study(str(tmp_path))
    data = tmp_path / "data"
    edf = data / SUBJECT / "ses-01" / "night.edf"
    contacts = contact_names()
    with open(edf, "r+b") as f:
        n = int(f.read(256)[252:256])
        labels = [f.read(16).decode("latin1").strip() for _ in range(n)]
        assert labels[:len(contacts)] == contacts
        f.seek(256)
        f.write("".join(f"C{i + 1}".ljust(16) for i in range(len(contacts))).encode("latin1"))
    pd.DataFrame({"input": [f"C{i + 1}" for i in range(len(contacts))], "contact": contacts}).to_csv(
        data / SUBJECT / "channel_map.csv", index=False)
    table = pd.read_csv(data / "preproc_table.csv", dtype=str, keep_default_na=False)
    table.insert(5, "channel_map_file (optional)", "channel_map.csv")
    table.to_csv(data / "preproc_table.csv", index=False)
    return cfg_dir, contacts


def test_check_config_reads_the_channel_map(tmp_path):
    cfg_dir, contacts = _study_named_after_the_inputs(tmp_path)
    path = os.path.join(cfg_dir, "cfg.py")
    report = check_all(func.read_config(path))
    assert not report.problems, report.text()
    _write(tmp_path / "data" / SUBJECT / "channel_map.csv", "input,contact\nX1,A1\n")
    errors = "\n".join(m for _, _, m in check_all(func.read_config(path)).errors)
    assert "none of the 1 inputs of the channel map" in errors, errors


@pytest.mark.slow
def test_step01_copies_a_recording_named_after_its_inputs_under_the_contact_names(tmp_path):
    import mne
    cfg_dir, contacts = _study_named_after_the_inputs(tmp_path)
    run_step("step01_clean_and_export_edf.py", cfg_dir, str(tmp_path))  # raises when it fails
    copy = edf_copy(tmp_path / "out")
    names = mne.io.read_raw_edf(copy, verbose="error").ch_names
    # the contacts under the anatomy's names (A01...), as when the recording names them itself
    assert {f"{c[0]}{int(c[1:]):02d}" for c in contacts} <= set(names), names
    assert not any(re.fullmatch(r"C\d+", ch) for ch in names), names
