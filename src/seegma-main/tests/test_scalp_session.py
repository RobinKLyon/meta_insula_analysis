"""step03 over a session (functions/channel_quality.py, check_session_quality): a scalp EEG / EOG is
bad for the whole session when bad over more than cfg.scalp_bad_fraction of it, its runs pooled, and
kept in all its runs otherwise, its bad stretches listed; a contact stays bad everywhere when bad in
one run. The decision over the session is the last line of each run's bad-channels file (step04 reads
it), the run's own decision kept above it."""
import os
import sys

import pandas as pd
import pytest

pytest.importorskip("mne_bids")
from mne_bids import BIDSPath  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing"))
from functions.channel_quality import (bad_channel_reasons, check_session_quality,  # noqa: E402
                                       get_latest_channels_removed, run_decision)

CHUNKS = ["00:00", "00:05", "00:10", "00:15"]   # four chunks of 300 s per run
TYPES = {"fz": "eeg", "cz": "eeg", "pz": "eeg", "eog1": "eog", "A01": "seeg"}


def _run(tmp_path, run, verdicts, proposed, final):
    """The files step03 leaves for one run: its table, `verdicts` {channel: [verdict of each chunk]}
    (empty: good), `proposed` the channels the rejection proposed, `final` its decision."""
    base = tmp_path / f"sub-01_ses-01_task-night_run-{run:02d}"
    session = tmp_path / "sub-01_ses-01_task-night"
    rows = []
    for ch, kind in TYPES.items():
        chunks = verdicts.get(ch, [""] * len(CHUNKS))
        row = {"channel": ch, "type": kind, "bad_fraction": sum(bool(v) for v in chunks) / len(CHUNKS),
               "proposed": ch in proposed, "reason": (next(v for v in chunks if v) if ch in proposed
                                                     else "visual" if ch in final else ""),
               "bad": ch in final, "chunk_sec": 300.0}
        row.update(dict(zip(CHUNKS, chunks)))
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{base}_bad_channels.tsv", sep="\t", index=False)
    with open(f"{base}_bad_channels.txt", "w") as file:
        file.write(f"date: x \t method: auto \t channels removed: {sorted(proposed)} \n")
        file.write(f"date: x \t method: visual \t channels removed: {sorted(final)} \n")
    return {"ieeg": BIDSPath(subject="01", session="01", task="night", run=run, datatype="ieeg", root=tmp_path),
            "bad_channels": f"{base}_bad_channels.txt", "bad_channels_tsv": f"{base}_bad_channels.tsv",
            "PSD_spectra": f"{base}_PSD_allChannels.npz",
            "bad_channels_session": f"{session}_bad_channels_session.txt",
            "PSD_session_fig": f"{session}_PSD_session.png",
            "scalp_night": f"{session}_scalp_night.tsv", "scalp_bad_periods": f"{session}_scalp_bad_periods.tsv"}


@pytest.fixture
def session(tmp_path):
    # fz bad over the whole of run 1 (4 of 12 chunks: 33%), cz over one chunk of run 2 (8%), eog1
    # proposed in run 3 but kept by eye, pz marked by eye in run 2 (its whole run: 33%), A01 a contact
    # bad in run 3
    thick = ["thick trace"] * 4
    paths = [_run(tmp_path, 1, {"fz": thick}, {"fz"}, {"fz"}),
             _run(tmp_path, 2, {"cz": ["", "bursts", "", ""]}, set(), {"pz"}),
             _run(tmp_path, 3, {"eog1": ["hf noise"] * 4}, {"eog1"}, {"A01"})]
    return paths, str(tmp_path / "run.log")


def test_a_scalp_channel_is_bad_for_the_session_only_over_enough_of_it(session):
    paths, log = session
    bads = check_session_quality(log, paths, scalp_bad_fraction=0.3)
    assert bads == ["A01", "fz", "pz"]
    # the same scalp channels in every run, for step04, with the run's own contacts (their union is the
    # session's, which step05 reads); the run's own decision above it
    assert [get_latest_channels_removed(log, p["bad_channels"]) for p in paths] == [
        ["fz", "pz"], ["fz", "pz"], ["A01", "fz", "pz"]]
    assert get_latest_channels_removed(log, paths[0]["bad_channels_session"]) == ["A01", "fz", "pz"]
    assert run_decision(log, paths[1]["bad_channels"]) == ["pz"]
    night = pd.read_csv(paths[0]["scalp_night"], sep="\t", index_col="channel")
    assert night.loc["fz", "share"] == pytest.approx(1 / 3, abs=1e-3) and night.loc["fz", "bad"]
    assert night.loc["cz", "share"] == pytest.approx(1 / 12, abs=1e-3) and not night.loc["cz", "bad"]
    assert night.loc["eog1", "share"] == 0      # kept by eye in its run: looked at, not bad
    assert night.loc["eog1", "share_auto"] == pytest.approx(1 / 3, abs=1e-3)   # what the measures say
    assert night.loc["pz", "bad"]               # marked by eye: its whole run
    assert "A01" not in night.index             # a contact is not judged over the session
    # the bad stretches of the channels kept, by the measures, whatever the decision of their run
    periods = pd.read_csv(paths[0]["scalp_bad_periods"], sep="\t")
    assert periods.to_dict("records") == [
        {"channel": "cz", "type": "eeg", "run": 2, "onset_sec": 300.0, "duration_sec": 300.0,
         "reason": "bursts", "run_decision": "auto"},
        {"channel": "eog1", "type": "eog", "run": 3, "onset_sec": 0.0, "duration_sec": 1200.0,
         "reason": "hf noise", "run_decision": "kept by eye"}]


def test_an_eeg_is_judged_over_the_session_on_its_windows(session):
    # run 1 of fz judged on its windows of 5 s (<run>_scalp_windows.tsv): 60 of its 240 windows bad
    # (25% of the run, 8% of the session), three stretches - it is kept for the session
    paths, log = session
    onsets = [5.0 * k for k in range(240)]
    reasons = ["bursts" if 100 <= k < 120 or 200 <= k < 220 else "thick trace" if k < 20 else ""
               for k in range(240)]
    windows = paths[0]["bad_channels_tsv"].replace("_bad_channels.tsv", "_scalp_windows.tsv")
    pd.DataFrame({"channel": "fz", "onset_sec": onsets, "reason": reasons}).to_csv(windows, sep="\t", index=False)
    paths[0]["scalp_windows"] = windows         # the other runs have none: their chunks
    check_session_quality(log, paths, scalp_bad_fraction=0.2)
    night = pd.read_csv(paths[0]["scalp_night"], sep="\t", index_col="channel")
    assert night.loc["fz", "share"] == pytest.approx(300 / 3600, abs=1e-3) and not night.loc["fz", "bad"]
    periods = pd.read_csv(paths[0]["scalp_bad_periods"], sep="\t")
    fz = periods[periods["channel"] == "fz"]
    assert fz[["onset_sec", "duration_sec", "reason"]].values.tolist() == [
        [0.0, 100.0, "thick trace"], [500.0, 100.0, "bursts"], [1000.0, 100.0, "bursts"]]


def test_checking_the_session_again_replaces_its_decision(session):
    paths, log = session
    check_session_quality(log, paths, scalp_bad_fraction=0.3)
    check_session_quality(log, paths, scalp_bad_fraction=0.5)   # fz and pz (33%) now kept
    assert get_latest_channels_removed(log, paths[0]["bad_channels"]) == []
    assert get_latest_channels_removed(log, paths[2]["bad_channels"]) == ["A01"]
    with open(paths[0]["bad_channels"]) as file:
        assert sum("method: session" in line for line in file) == 1
    # without the rule, every channel bad in one run is bad in all, the run's own decision in force
    assert check_session_quality(log, paths) == ["A01", "fz", "pz"]
    assert get_latest_channels_removed(log, paths[1]["bad_channels"]) == ["pz"]
    assert not os.path.isfile(paths[0]["scalp_night"]) and not os.path.isfile(paths[0]["scalp_bad_periods"])


def test_channels_tsv_says_why_a_scalp_channel_is_bad_or_kept_over_the_session(session):
    paths, log = session
    check_session_quality(log, paths, scalp_bad_fraction=0.3)
    # run 2: fz bad for the session though good in it
    reasons = bad_channel_reasons(log, paths[1]["bad_channels_tsv"], ["A01", "fz", "pz"], paths[1]["scalp_night"])
    assert reasons["fz"] == "bad over 33% of the session (more than 30%)"
    assert reasons["pz"] == "bad over 33% of the session (more than 30%); in this run: visual"
    # at 50%, run 1: fz bad in it, kept for the session
    check_session_quality(log, paths, scalp_bad_fraction=0.5)
    reasons = bad_channel_reasons(log, paths[0]["bad_channels_tsv"], ["A01"], paths[0]["scalp_night"])
    assert reasons["fz"] == "bad in this run (thick trace), kept: bad over 33% of the session only (not more than 50%)"


def test_a_session_without_a_scalp_channel_keeps_its_contacts_decision(tmp_path):
    # tables with contacts only (cfg.reject_eeg / reject_eog off, or no scalp electrode): nothing to
    # judge over the session, the contacts bad in one run bad in all
    TYPES_SAVED = dict(TYPES)
    try:
        TYPES.clear()
        TYPES.update({"A01": "seeg", "A02": "seeg"})
        paths = [_run(tmp_path, 1, {}, set(), {"A01"}), _run(tmp_path, 2, {}, set(), set())]
    finally:
        TYPES.clear()
        TYPES.update(TYPES_SAVED)
    log = str(tmp_path / "run.log")
    assert check_session_quality(log, paths, scalp_bad_fraction=0.2) == ["A01"]
    assert [get_latest_channels_removed(log, p["bad_channels"]) for p in paths] == [["A01"], []]
    assert get_latest_channels_removed(log, paths[0]["bad_channels_session"]) == ["A01"]


def test_without_a_table_the_scalp_channels_follow_the_contacts(session):
    paths, log = session
    os.remove(paths[2]["bad_channels_tsv"])
    assert check_session_quality(log, paths, scalp_bad_fraction=0.3) == ["A01", "fz", "pz"]
    assert get_latest_channels_removed(log, paths[1]["bad_channels"]) == ["pz"]


def test_the_visual_inspection_of_the_session_decides_for_every_run(session):
    # the inspection is shown the automatic decision; it keeps fz (bad over 33%) and marks cz: fz is
    # then bad in no run, cz in every run, and the session's file holds both decisions, its own last
    paths, log = session
    shown = []

    def review(proposal):
        shown.append(list(proposal))
        return sorted(set(proposal) - {"fz"} | {"cz"})

    bads = check_session_quality(log, paths, scalp_bad_fraction=0.3, review=review)
    assert shown == [["A01", "fz", "pz"]]
    assert bads == ["A01", "cz", "pz"]
    assert [get_latest_channels_removed(log, p["bad_channels"]) for p in paths] == [
        ["cz", "pz"], ["cz", "pz"], ["A01", "cz", "pz"]]
    assert get_latest_channels_removed(log, paths[0]["bad_channels_session"]) == ["A01", "cz", "pz"]
    with open(paths[0]["bad_channels_session"]) as file:
        lines = file.readlines()
    assert "method: session" in lines[-2] and "['A01', 'fz', 'pz']" in lines[-2]
    assert "method: visual" in lines[-1]
    assert run_decision(log, paths[0]["bad_channels"]) == ["fz"]      # the run's own, kept above


def test_the_last_inspection_of_the_session_is_kept_until_the_runs_are_marked_again(session):
    paths, log = session
    check_session_quality(log, paths, scalp_bad_fraction=0.3, review=lambda proposal: ["A01"])
    # the runs kept (not marked again): the inspection is shown its own decision, which stands when no
    # window opens (review None, or no review)
    shown = []
    check_session_quality(log, paths, scalp_bad_fraction=0.3,
                          review=lambda proposal: shown.append(list(proposal)))
    assert shown == [["A01"]]
    assert get_latest_channels_removed(log, paths[0]["bad_channels_session"]) == ["A01"]
    assert check_session_quality(log, paths, scalp_bad_fraction=0.3) == ["A01"]
    assert get_latest_channels_removed(log, paths[1]["bad_channels"]) == []
    # the runs marked again: the automatic decision again
    assert check_session_quality(log, paths, scalp_bad_fraction=0.3, keep_visual=False) == ["A01", "fz", "pz"]
    with open(paths[0]["bad_channels_session"]) as file:
        assert "method: visual" not in file.read()
