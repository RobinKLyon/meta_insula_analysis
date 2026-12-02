"""step03 detects the IEDs of each contact over the whole run (functions/ied_detection.contact_ieds,
cfg.detect_ied_chans) for their rate, and proposes bad a contact discharging too often
(cfg.reject_ied_chans, cfg.ied_chans_rate): written with a .json, read back by a step03 run again on
the same contacts of the same copy - another threshold detects nothing again."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil", "joblib")
os.environ.setdefault("MPLBACKEND", "Agg")

import mne  # noqa: E402
from pipeline_data import _pink  # noqa: E402

from functions.channel_quality import _note_ieds, _noise_proposed  # noqa: E402
from functions.ied_detection import (IedDetection, contact_detection, contact_ied_paths,  # noqa: E402
                                     contact_ieds, plot_session_contact_ieds, session_contact_ied_figure)

SFREQ = 512.0
MINUTES = 3
CONTACTS = [f"A{i:02d}" for i in range(1, 9)] + [f"B{i:02d}" for i in range(1, 9)]
DISCHARGING = "A04"
# Janca's detector at its published k1 on the contacts minus their common average (AiED, the
# default, needs torch)
JANCA = IedDetection(detector="janca", montage="car", janca_k1=3.65)
TAG = "janca-k1-3.65-10-60Hz-car"


@pytest.fixture(scope="module")
def recording():
    """Sixteen contacts, 1/f at 30 uV RMS, and on A04 a spike-and-wave 20 times a minute."""
    rng = np.random.default_rng(0)
    data = _pink(rng, len(CONTACTS), int(MINUTES * 60 * SFREQ), SFREQ, 30)          # V
    t = np.arange(int(0.2 * SFREQ)) / SFREQ
    spike = 1e-6 * (-300 * np.exp(-((t - 0.03) / 0.012) ** 2)
                    + 120 * np.exp(-((t - 0.09) / 0.04) ** 2))
    for onset in rng.uniform(1, MINUTES * 60 - 1, 20 * MINUTES):
        i = int(onset * SFREQ)
        data[CONTACTS.index(DISCHARGING), i:i + len(t)] += spike
    raw = mne.io.RawArray(data, mne.create_info(CONTACTS, SFREQ, "seeg"), verbose="error")
    raw.set_meas_date(pd.Timestamp("2026-11-10 22:00:00", tz="UTC").to_pydatetime())
    return raw


def _paths(tmp_path, run="01"):
    edf = tmp_path / f"copy_run-{run}.edf"
    if not edf.exists():
        edf.write_bytes(b"the EDF copy")
    return {"edf": str(edf), "bad_channels_tsv": str(tmp_path / f"sub_run-{run}_bad_channels.tsv"),
            "bad_channels_session": str(tmp_path / "sub_bad_channels_session.txt"),
            "ieeg": type("BIDSPath", (), {"run": run})()}


def test_the_contact_that_discharges_has_the_highest_rate_and_the_detection_is_read_back(recording, tmp_path):
    paths, log = _paths(tmp_path), str(tmp_path / "run.log")
    spikes, rates = contact_ieds(log, recording, CONTACTS, JANCA, paths)
    per_min = dict(zip(rates["channel"], rates["per_min"]))
    assert rates["channel"].iloc[0] == DISCHARGING and per_min[DISCHARGING] > 15
    assert sorted(rates["channel"]) == sorted(CONTACTS)               # every contact, those at 0 too
    out = contact_ied_paths(paths, TAG)
    assert all(os.path.isfile(out[key]) for key in ("detections", "sidecar", "rates"))
    with open(out["sidecar"], encoding="utf-8") as f:
        sidecar = json.load(f)
    assert sidecar["Channels"] == CONTACTS and sidecar["Montage"] == "car"
    assert sidecar["MeasDate"].startswith("2026-11-10T22:00:00")
    # the same contacts of the same copy: read back, nothing detected again
    again, rates_again = contact_ieds(log, recording, CONTACTS, JANCA, paths)
    assert "IEDs of the contacts read from" in open(log, encoding="utf-8").read()
    assert len(again) == len(spikes) and rates_again.equals(rates)
    # another contact left out (another rejection of the noise): detected again, without it
    fewer = [c for c in CONTACTS if c != "B08"]
    _, rates_fewer = contact_ieds(log, recording.copy().pick(fewer), fewer, JANCA, paths)
    assert "detected again" in open(log, encoding="utf-8").read() and "B08" not in set(rates_fewer["channel"])


def test_a_bipolar_montage_becomes_the_common_average_on_the_contacts():
    from dataclasses import replace
    assert contact_detection(replace(JANCA, montage="bipolar")).montage == "car"
    assert contact_detection(replace(JANCA, montage="cmr")).montage == "cmr"


def _table(path, proposed):
    """A table of step03 after the rejection of the noise: `proposed` {channel: reason}."""
    rows = [{"channel": ch, "type": "seeg", "bad_fraction": 0.0, "proposed": ch in proposed,
             "reason": proposed.get(ch, ""), "bad": ch in proposed} for ch in CONTACTS]
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def test_a_contact_at_the_rate_or_above_is_proposed_for_its_ieds(tmp_path):
    path = str(tmp_path / "run_bad_channels.tsv")
    _table(path, {"B01": "hf noise"})
    rates = pd.DataFrame({"channel": ["A04", "A05", "A06"], "n": [60, 18, 3], "per_min": [20.0, 6.0, 1.0]})
    added = _note_ieds(str(tmp_path / "run.log"), path, rates, threshold=6.0)
    assert added == ["A04", "A05"]
    table = pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)
    assert table.at["A04", "reason"] == "ied" and str(table.at["A05", "bad"]) == "True"
    assert float(table.at["A06", "ied_per_min"]) == 1.0 and table.at["B01", "ied_per_min"] == ""
    assert table.at["B01", "reason"] == "hf noise"                   # a noisy contact keeps its reason
    # the noise alone, for the contacts the IEDs are detected on when the file is kept
    assert _noise_proposed(path, []) == ["B01"]
    # no threshold (cfg.reject_ied_chans False, or the bad channels of the file kept): the rate only
    _table(path, {})
    assert _note_ieds(str(tmp_path / "run.log"), path, rates, threshold=None) == []
    table = pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)
    assert float(table.at["A04", "ied_per_min"]) == 20.0 and str(table.at["A04", "proposed"]) == "False"


def test_the_figure_of_the_session_draws_every_run(recording, tmp_path):
    log = str(tmp_path / "run.log")
    session = [_paths(tmp_path, "01"), _paths(tmp_path, "02")]
    for paths in session:
        contact_ieds(log, recording, CONTACTS, JANCA, paths)
    plot_session_contact_ieds(log, session, JANCA, "contacts, rejected from 6 IEDs per minute")
    assert os.path.isfile(session_contact_ied_figure(session[0], TAG))


def test_the_figure_of_the_contacts_kept_leaves_the_bad_channels_out(recording, tmp_path, monkeypatch):
    import functions.ied_detection as ied_detection
    log = str(tmp_path / "run.log")
    session = [_paths(tmp_path, "01"), _paths(tmp_path, "02")]
    for paths in session:
        contact_ieds(log, recording, CONTACTS, JANCA, paths)
    drawn = {}
    real = ied_detection.plot_session_ied_rates

    def spy(runs, channels, title, path, origin=None):
        drawn.update(runs=runs, channels=channels, title=title)
        real(runs, channels, title, path, origin=origin)

    monkeypatch.setattr(ied_detection, "plot_session_ied_rates", spy)
    plot_session_contact_ieds(log, session, JANCA, "contacts kept", bads=[DISCHARGING, "B08"])
    kept = session_contact_ied_figure(session[0], TAG, kept=True)
    assert kept.endswith(f"_ied-{TAG}_contacts_kept.png") and os.path.isfile(kept)
    assert not os.path.isfile(session_contact_ied_figure(session[0], TAG))       # the other figure untouched
    assert DISCHARGING not in drawn["channels"] and "B08" not in drawn["channels"]
    assert all(DISCHARGING not in set(r["spikes"]["channel"]) for r in drawn["runs"])   # out of the total too


@pytest.mark.parametrize("line, message", [
    ("reject_ied_chans = 'yes'", "cfg.reject_ied_chans = 'yes': expected True or False"),
    ("detect_ied_chans = False; reject_ied_chans = True", "cfg.reject_ied_chans = True needs cfg.detect_ied_chans = True"),
    ("ied_chans_rate = 0", "cfg.ied_chans_rate = 0: expected IEDs per minute, above 0"),
])
def test_check_config_refuses_ied_settings_step03_cannot_use(tmp_path, line, message):
    from functions.check import check_all
    import functions as func
    from pipeline_data import make_study
    cfg_dir = make_study(str(tmp_path), task=True)
    path = os.path.join(cfg_dir, "cfg.py")
    with open(path, "a") as f:
        f.write(f"\n{line}\n")
    report = check_all(func.read_config(path))
    assert any(text.startswith(message) for _, _, text in report.problems), report.text()


@pytest.mark.slow
def test_step03_proposes_the_contact_that_discharges_and_reads_the_detection_back(tmp_path):
    """The whole step on the synthetic task with its discharges (A6, plain-named A06, 8 times a minute,
    over the whole recording): AiED, the default detector, on its contacts; A06 proposed for its
    IEDs, the figure of the session written; step03 run again with another rate reads the detection
    back."""
    from support import PIPELINE_PACKAGES, one, run_step
    require(*PIPELINE_PACKAGES, "torch")
    from pipeline_data import make_study
    cfg_dir = make_study(str(tmp_path), task=True, artefacts=True)
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\ndetect_ied_chans = True\nreject_ied_chans = True\nied_chans_rate = 6\n")
    for script in ("step01_clean_and_export_edf.py", "step02_get_and_analyze_triggers.py",
                   "step03_check_channels_quality.py"):
        run_step(script, cfg_dir, str(tmp_path))
    table = pd.read_csv(one(tmp_path, "*_bad_channels.tsv"), sep="\t", index_col="channel", keep_default_na=False)
    assert table.at["A06", "reason"] == "ied" and float(table.at["A06", "ied_per_min"]) >= 6
    assert one(tmp_path, "*_ied-aied-p0.7-car_detections_contacts.json")
    assert one(tmp_path, "*_ied-aied-p0.7-car_contacts.png")
    with open(os.path.join(cfg_dir, "cfg.py"), "a") as f:
        f.write("\nied_chans_rate = 1000\n")
    proc = run_step("step03_check_channels_quality.py", cfg_dir, str(tmp_path))
    log = open(one(tmp_path, "*step03*.log"), encoding="utf-8").read() + proc.stdout + proc.stderr
    assert "IEDs of the contacts read from" in log
    table = pd.read_csv(one(tmp_path, "*_bad_channels.tsv"), sep="\t", index_col="channel", keep_default_na=False)
    assert table.at["A06", "reason"] != "ied"


def test_step06_takes_the_detection_of_step03_over_or_detects_them_itself(recording, tmp_path):
    from dataclasses import replace
    from functions.ied_detection import bipolar_ied_paths, bipolar_ieds
    log = str(tmp_path / "run.log")
    paths = {k: v for k, v in _paths(tmp_path).items() if k != "ieeg"}
    paths["continuous"] = str(tmp_path / "run_bipolar")
    contact_ieds(log, recording, CONTACTS, JANCA, paths)
    pairs = [(a, b) for a, b in zip(CONTACTS[:-1], CONTACTS[1:]) if a[0] == b[0]]
    data = np.array([recording.get_data(picks=[a])[0] - recording.get_data(picks=[b])[0] for a, b in pairs])
    bipolar = mne.io.RawArray(data, mne.create_info([f"{a}-{b}" for a, b in pairs], SFREQ, "seeg"), verbose="error")
    taken = replace(JANCA, from_step03=True)
    ieds = bipolar_ieds(log, bipolar, taken, paths, (recording, pairs))
    assert "IEDs taken from step03" in open(log, encoding="utf-8").read()
    assert len(ieds["A03-A04"]) / MINUTES > 15 and len(ieds["A04-A05"]) / MINUTES > 15
    out = bipolar_ied_paths(paths, TAG + "-s03")
    with open(out["sidecar"], encoding="utf-8") as f:
        sidecar = json.load(f)
    assert sidecar["Source"].startswith("step03") and sidecar["FromStep03"] is True
    # a contact step06 sees that step03 did not look at: step06 detects them itself, and says why
    fewer = [c for c in CONTACTS if c != "B08"]
    contact_ieds(log, recording.copy().pick(fewer), fewer, JANCA, paths)
    bipolar_ieds(log, bipolar, taken, paths, (recording, pairs))
    text = open(log, encoding="utf-8").read()
    assert "cannot be taken over (step03 did not look at 1 contact(s) step06 sees (B08))" in text
    with open(out["sidecar"], encoding="utf-8") as f:
        assert json.load(f)["Source"] == "step06"


# AiED without torch: its classifier replaced by candidates every 2 s on every channel, P(IED) 0.125,
# 0.375, 0.625, 0.875 in turn - a threshold of 0.8 keeps a quarter of them, 0.5 half
AIED = IedDetection(detector="aied", montage="car", aied_threshold=0.8, n_jobs=1)


@pytest.fixture
def fake_aied(monkeypatch):
    """AiED's classifier replaced (fake_aied: the number of channels it was run on)."""
    import importlib.util
    from seegma.preprocess import ied_aied
    calls = []
    real = importlib.util.find_spec

    def detect(x, sfreq, line_freq=50.0, threshold=0.5, model_path=None, preprocessed=False, classifier=None):
        calls.append(1)
        t = np.arange(2.0, len(x) / 200 - 1, 2.0)
        p = (np.arange(len(t)) % 4 + 0.5) / 4
        return pd.DataFrame({"time_s": t, "p_ied": p,
                             "detected": np.ones(len(p), bool) if threshold is None else p > threshold})

    monkeypatch.setattr(ied_aied, "detect_spikes_aied", detect)
    monkeypatch.setattr(ied_aied, "aied_weights", lambda path=None: "state.pt")
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name in ("torch", "torchvision") else real(name, *a, **k))
    return calls


def test_another_aied_threshold_is_applied_to_the_candidates_without_detecting_again(recording, tmp_path, fake_aied):
    from dataclasses import replace
    from functions.ied_detection import contact_candidate_paths
    paths, log = _paths(tmp_path), str(tmp_path / "run.log")
    strict, _ = contact_ieds(log, recording, CONTACTS, AIED, paths)
    runs = len(fake_aied)
    assert runs == len(CONTACTS)
    files = contact_candidate_paths(paths, AIED)
    assert files["candidates"].endswith("_ied-aied-car_candidates_contacts.tsv")
    candidates = pd.read_csv(files["candidates"], sep="\t")
    assert len(strict) == (candidates.p_ied > 0.8).sum() and (strict.p_ied > 0.8).all()
    # another threshold: the candidates read back, the classifier not run again
    loose, rates = contact_ieds(log, recording, CONTACTS, replace(AIED, aied_threshold=0.5), paths)
    assert len(fake_aied) == runs and "AiED's candidates read from" in open(log, encoding="utf-8").read()
    assert len(loose) == (candidates.p_ied > 0.5).sum() > len(strict) and (loose.p_ied > 0.5).all()
    assert os.path.isfile(contact_ied_paths(paths, "aied-p0.5-car")["detections"])
    assert rates["n"].sum() == len(loose)
    # other contacts: found again
    fewer = [c for c in CONTACTS if c != "B08"]
    contact_ieds(log, recording.copy().pick(fewer), fewer, replace(AIED, aied_threshold=0.6), paths)
    assert len(fake_aied) == runs + len(fewer)


def test_step06_takes_the_candidates_of_step03_or_keeps_its_own(recording, tmp_path, fake_aied):
    from dataclasses import replace
    from functions.ied_detection import bipolar_candidate_paths, bipolar_ied_paths, bipolar_ieds
    log = str(tmp_path / "run.log")
    paths = {k: v for k, v in _paths(tmp_path).items() if k != "ieeg"}
    paths["continuous"] = str(tmp_path / "run_bipolar")
    contact_ieds(log, recording, CONTACTS, AIED, paths)                       # step03, at 0.8
    runs = len(fake_aied)
    from functions.ied_detection import contact_candidate_paths
    candidates = pd.read_csv(contact_candidate_paths(paths, AIED)["candidates"], sep="\t")
    pairs = [(a, b) for a, b in zip(CONTACTS[:-1], CONTACTS[1:]) if a[0] == b[0]]
    data = np.array([recording.get_data(picks=[a])[0] - recording.get_data(picks=[b])[0] for a, b in pairs])
    bipolar = mne.io.RawArray(data, mne.create_info([f"{a}-{b}" for a, b in pairs], SFREQ, "seeg"), verbose="error")
    # step06 at 0.5: step03's candidates taken over, nothing detected
    taken = replace(AIED, aied_threshold=0.5, from_step03=True)
    bipolar_ieds(log, bipolar, taken, paths, (recording, pairs), rates_figure=False)
    assert len(fake_aied) == runs and "_ied-aied-car_candidates_contacts.tsv" in open(log, encoding="utf-8").read()
    found = pd.read_csv(bipolar_ied_paths(paths, "aied-p0.5-car-s03")["contacts"], sep="\t")
    assert len(found) == (candidates.p_ied > 0.5).sum() and (found.p_ied > 0.5).all()
    # step06 detecting itself (cfg.force_ied_epochs): its own candidates, read back at another threshold
    own = replace(AIED, from_step03=False)
    first = bipolar_ieds(log, bipolar, own, paths, (recording, pairs), rates_figure=False)
    assert len(fake_aied) == runs + len(CONTACTS)
    assert os.path.isfile(bipolar_candidate_paths(paths, own)["candidates"])
    second = bipolar_ieds(log, bipolar, replace(own, aied_threshold=0.5), paths, (recording, pairs),
                          rates_figure=False)
    assert len(fake_aied) == runs + len(CONTACTS)
    assert sum(map(len, second.values())) > sum(map(len, first.values()))
