"""The configuration each step ran with, saved beside the tracking table
(functions/tracking.config_snapshot): whole - the settings of the file and the defaults it left out -,
as Python that runs again, one file per configuration, named after its content. Called with no
cfg.py.
"""
import pandas as pd

from support import require

require("mne", "mne_bids", "psutil")

from functions.config import load_config, read_config  # noqa: E402
from functions.tracking import config_snapshot, update_table  # noqa: E402

CFG = """import os
study = 'demo'
task = 'psychom'
line_freq = 50
channel_naming = 'plain'
original_mapping = {4: 'stim_start', 8: 'stim_end'}
trig_epochs = ['stim_start']
epoch_interval = (-1, 2)
nbTrig_trial = 2
min_inter_bloc = 10
min_inter_events = 0.5
data_path = 'data'
dest_dir = 'out'
preproc_table = 'table.csv'
electrode_manufacturer = 'Dixi'
manufacturer = 'Micromed'
"""


def _cfg(tmp_path, text=CFG, name="cfg_a.py"):
    (tmp_path / name).write_text(text)
    return load_config(str(tmp_path / name))


def test_the_snapshot_runs_again_with_the_same_settings(tmp_path):
    cfg = _cfg(tmp_path)
    name = config_snapshot(cfg, str(tmp_path / "configs"))
    assert name.startswith("cfg_") and len(name) == len("cfg_12345678.py")
    text = (tmp_path / "configs" / name).read_text()
    assert "original_mapping = {4: 'stim_start', 8: 'stim_end'}" in text   # int keys kept
    assert "epoch_interval = (-1, 2)" in text                              # a tuple stays one
    assert "left out of it: the defaults" in text and "has_task" not in text
    again = read_config(str(tmp_path / "configs" / name))
    for setting in ("original_mapping", "epoch_interval", "task", "trigger_corrections"):
        assert getattr(again, setting) == getattr(cfg, setting), setting


def test_one_file_per_configuration(tmp_path):
    first = config_snapshot(_cfg(tmp_path), str(tmp_path / "configs"))
    # the same settings from another file: the same snapshot
    assert config_snapshot(_cfg(tmp_path, name="cfg_b.py"), str(tmp_path / "configs")) == first
    # one setting changed: another
    other = config_snapshot(_cfg(tmp_path, CFG.replace("min_inter_events = 0.5", "min_inter_events = 0.8"), "cfg_c.py"),
                            str(tmp_path / "configs"))
    assert other != first
    assert len(list((tmp_path / "configs").iterdir())) == 2


def test_the_configuration_is_a_stamp_of_the_tracking_table():
    key = {"study": "s", "task": "t", "subject": "sub-01", "session": "01", "run": "01"}
    common = {}
    table = pd.DataFrame(columns=list(key) + list(common))
    table, what = update_table(table, key, common, "step06", {"s06_x": "1"}, "d1", "c", "cfg_aaaa.py")
    assert what == "new" and table.at[0, "s06_cfg"] == "cfg_aaaa.py"
    # another configuration, the same results: the same row, its stamp updated
    table, what = update_table(table, key, common, "step06", {"s06_x": "1"}, "d2", "c", "cfg_bbbb.py")
    assert what == "same" and len(table) == 1 and table.at[0, "s06_cfg"] == "cfg_bbbb.py"


def test_the_snapshot_names_the_subjects_by_their_number(tmp_path):
    # cfg.include names the subjects by their CHU_ID: the snapshot, an output, by their number
    import redaction
    redaction.add({"GRE_2026_SNAPs": "sub-07"})
    cfg = _cfg(tmp_path, CFG + "include = {'GRE_2026_SNAPs': [1]}\n", "cfg_d.py")
    text = (tmp_path / "configs" / config_snapshot(cfg, str(tmp_path / "configs"))).read_text()
    assert "include = {'sub-07': [1]}" in text and "GRE_2026_SNAPs" not in text