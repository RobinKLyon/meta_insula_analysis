"""The triggers of a task recording (functions/triggers.py, trigger_alignment.py), called with a
TaskDesign and no cfg.py; and the BCI2000 .dat reader, registered with the triggers of the study.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)

from functions import bci2000  # noqa: E402
from functions.triggers import TaskDesign  # noqa: E402
from functions.trigger_alignment import (CORRECTION_COLUMNS, apply_corrections,  # noqa: E402
                                         assign_trials_aligned, events_table)
from seegma.io.formats import read_source_annotations  # noqa: E402

SFREQ = 100.0
DESIGN = TaskDesign(min_inter_events=0.05, min_inter_bloc=5.0, err=0.05, nbTrig_trial=2,
                    original_mapping={1: "stim", 2: "resp"}, trig_epochs="stim",
                    correct_sequence=[[1, 2]], nbTrials_train=1)
# A training trial, two trials, and between them a response with no stimulus
EVENTS = np.array([[100, 0, 1], [150, 0, 2], [300, 0, 1], [350, 0, 2], [500, 0, 2], [700, 0, 1],
                   [750, 0, 2]])


def _events_table(log, events, removed=None, added=frozenset()):
    removed = events[:0] if removed is None else removed
    return events_table(log, events, removed, set(added), {1: "stim", 2: "resp"},
                        {1: "annotation", 2: "annotation"}, {}, SFREQ, DESIGN)


def test_the_trials_follow_the_task_design(tmp_path):
    log = str(tmp_path / "run.log")
    ev = assign_trials_aligned(log, _events_table(log, EVENTS), None, DESIGN)
    assert ev["trial_status"].tolist() == ["training", "training", "good", "good", "rejected", "good",
                                           "good"]
    assert ev["behav_trial"].tolist() == [0, 0, 1, 1, 0, 2, 2]


def test_the_corrections_name_the_triggers_of_the_task_design(tmp_path):
    log = str(tmp_path / "run.log")
    table = pd.DataFrame([["add", "3", "", "stim", "9.0000", "resp", "9.5000", "", "yes"],
                          ["remove", "", "3", "resp", "5.0000", "", "", "", "yes"]],
                         columns=CORRECTION_COLUMNS)
    events, removed, added = apply_corrections(log, EVENTS, SFREQ, table, DESIGN)
    assert removed.tolist() == [[500, 0, 2]]
    assert added == {(900, 1), (950, 2)}
    ev = _events_table(log, events, removed, added)
    assert ev.loc[ev["correction"] == "added", "trial"].tolist() == [4, 4]


def test_the_task_design_of_a_cfg():
    # align_block left out of a cfg.py is None (DEFAULTS), filled in by complete_cfg
    cfg = SimpleNamespace(min_inter_events=0.05, min_inter_bloc=5.0, err=0.05, nbTrig_trial=2,
                          original_mapping={1: "stim"}, trig_epochs=["stim"], stim_chans={},
                          correct_sequence=[], extra_trigger_key=None, nbTrials_train=0, is_catch=0,
                          align_block="block", columns_behav={"rt": "key_resp.rt"}, cmp_behav=["onset"],
                          cmp_behav_ref=None, cmp_ephy_ref=None, correct_trials_behav="timeout == 0")
    design = TaskDesign.from_cfg(cfg)
    assert design.align_block == "block"
    assert design.original_mapping == {1: "stim"} and design.correct_trials_behav == "timeout == 0"


def test_the_dat_reader_reads_the_triggers_it_is_registered_with(monkeypatch):
    stimulus_code = np.array([0, 1, 1, 0, 0, 2, 0, 3, 0])
    monkeypatch.setattr(bci2000, "read_dat_states", lambda path, header, name: stimulus_code)
    header = {"format": ".dat", "sfreq": SFREQ, "state_defs": {"StimulusCode": None}}
    try:
        bci2000.register_dat_reader("StimulusCode", {1: "stim", 2: "resp"})
        onsets, _durations, names = read_source_annotations("task.dat", header)
        assert onsets.tolist() == [0.01, 0.05] and names == ["stim", "resp"]   # code 3: not mapped
    finally:
        bci2000.register_dat_reader()
    # as the module registers it: no task, so no annotation
    onsets, _durations, names = read_source_annotations("night.dat", header)
    assert len(onsets) == 0 and names == []


def test_a_trigger_line_carrying_a_sync_wave():
    # P17's MKR4: a 1 Hz square wave of +/-50, the triggers 3 ms dips to -125. Estimated, the levels
    # fall on the square wave and the dips are too short; given in stim_chans, only the dips are kept
    import numpy as np

    from seegma.triggers import binarise_stim_channel

    sfreq = 1000.0
    t = np.arange(int(20 * sfreq))
    x = np.where(t % 1000 < 500, 50.0, -50.0)
    dips = [2300, 7700, 12100, 16600]
    for d in dips:
        x[d:d + 3] = -125.0
    binary, _ = binarise_stim_channel(x, sfreq)
    starts = np.flatnonzero(np.diff(np.concatenate([[0], binary])) == 1).tolist()
    assert starts != dips                                      # the estimate gets it wrong
    binary, levels = binarise_stim_channel(x, sfreq, threshold=-90, polarity="negative",
                                           min_pulse_s=0.001)
    starts = np.flatnonzero(np.diff(np.concatenate([[0], binary])) == 1).tolist()
    assert starts == dips and levels["polarity"] == "negative"


@pytest.mark.parametrize("entry, message", [
    ({"channel": ["MKR4"], "event_value": 1, "treshold": -90}, "unknown key"),
    ({"channel": ["MKR4"], "event_value": 1, "threshold": -90}, "needs its 'polarity'"),
    ({"channel": ["MKR4"], "event_value": 1, "polarity": "down"}, "'positive' or"),
    ({"channel": ["MKR4"], "event_value": 1, "min_pulse_s": 0}, "above 0"),
])
def test_a_wrong_option_of_a_stimulus_channel_is_refused(entry, message):
    from seegma.triggers import check_stim_options

    with pytest.raises(ValueError, match=message):
        check_stim_options("trigs", entry)
