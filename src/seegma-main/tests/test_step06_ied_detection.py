"""step06 detects the IEDs itself, on the bipolar channels of the run (functions/ied_detection.py):
written with a .json saying how, read back by a run asking for the same detection, detected again
with other settings; and each line of the bad epochs file says what the run decided with."""
import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from support import require

require("mne", "mne_bids", "psutil", "joblib")
os.environ.setdefault("MPLBACKEND", "Agg")

import mne  # noqa: E402
from pipeline_data import _pink  # noqa: E402

from functions.epochs_quality import (BadEpochSettings, bad_epochs_log_path,  # noqa: E402
                                      decision_settings, log_bad_epochs)
from functions.ied_detection import (IedDetection, bipolar_ied_paths, bipolar_ieds,  # noqa: E402
                                     describe_detector, ied_detector, read_ieds)

SFREQ = 512.0
MINUTES = 3
NAMES = [f"A{i:02d}-A{i + 1:02d}" for i in range(1, 9)]
DISCHARGING = "A04-A05"
# the detector the tests run: Janca's at its published k1, on the bipolar channels (AiED, the
# default, needs torch)
JANCA = IedDetection(detector="janca", montage="bipolar", janca_k1=3.65)
TAG = "janca-k1-3.65-10-60Hz"


@pytest.fixture(scope="module")
def bipolar():
    """A bipolar signal, 1/f at 30 uV RMS, and on A04-A05 a spike-and-wave 20 times a minute."""
    rng = np.random.default_rng(0)
    data = _pink(rng, len(NAMES), int(MINUTES * 60 * SFREQ), SFREQ, 30)          # V
    t = np.arange(int(0.2 * SFREQ)) / SFREQ
    spike = 1e-6 * (-150 * np.exp(-((t - 0.03) / 0.012) ** 2)
                    + 60 * np.exp(-((t - 0.09) / 0.04) ** 2))
    for onset in rng.uniform(1, MINUTES * 60 - 1, 20 * MINUTES):
        i = int(onset * SFREQ)
        data[NAMES.index(DISCHARGING), i:i + len(t)] += spike
    return mne.io.RawArray(data, mne.create_info(NAMES, SFREQ, "seeg"), verbose="error")


def test_the_ieds_are_found_on_the_bipolar_channel_that_discharges(bipolar, tmp_path):
    paths = {"continuous": str(tmp_path / "run_bipolar")}
    log = str(tmp_path / "run.log")
    ieds = bipolar_ieds(log, bipolar, JANCA, paths)
    assert len(ieds[DISCHARGING]) / MINUTES > 15
    assert all(len(times) / MINUTES < 2 for ch, times in ieds.items() if ch != DISCHARGING)
    out = bipolar_ied_paths(paths, TAG)
    assert all(os.path.isfile(out[key]) for key in ("detections", "sidecar", "rates", "figure"))
    with open(out["sidecar"], encoding="utf-8") as f:
        sidecar = json.load(f)
    assert sidecar["Detector"] == "janca" and sidecar["JancaK1"] == 3.65 and sidecar["Channels"] == NAMES

    # the same detection asked again: read back, not detected again
    os.remove(out["figure"])
    again = bipolar_ieds(log, bipolar, JANCA, paths)
    assert not os.path.isfile(out["figure"])
    assert all(np.allclose(again[ch], ieds[ch], atol=1e-6) for ch in ieds)
    assert "IEDs read from" in open(log, encoding="utf-8").read()

    # other settings: detected again, in their own files
    strict = bipolar_ieds(log, bipolar, replace(JANCA, janca_k1=6.0), paths)
    assert sum(len(t) for t in strict.values()) <= sum(len(t) for t in ieds.values())
    with open(bipolar_ied_paths(paths, "janca-k1-6-10-60Hz")["sidecar"], encoding="utf-8") as f:
        assert json.load(f)["JancaK1"] == 6.0


def test_a_recording_written_again_or_another_line_frequency_detects_them_again(bipolar, tmp_path):
    # step04 run again writes the recording again: same channels and length, maybe another signal
    from types import SimpleNamespace
    recording = tmp_path / "sub-01_ses-01_run-01_ieeg.edf"
    recording.write_bytes(b"first")
    paths = {"continuous": str(tmp_path / "run_bipolar"), "ieeg": SimpleNamespace(fpath=str(recording))}
    log = str(tmp_path / "run.log")
    bipolar_ieds(log, bipolar, JANCA, paths)
    bipolar_ieds(log, bipolar, JANCA, paths)
    assert open(log, encoding="utf-8").read().count("IEDs read from") == 1
    recording.write_bytes(b"written again")
    bipolar_ieds(log, bipolar, JANCA, paths)
    assert open(log, encoding="utf-8").read().count("detected with other settings") == 1
    bipolar_ieds(log, bipolar, replace(JANCA, line_freq=60), paths)
    assert open(log, encoding="utf-8").read().count("detected with other settings") == 2
    with open(bipolar_ied_paths(paths, TAG)["sidecar"], encoding="utf-8") as f:
        sidecar = json.load(f)
    assert sidecar["LineFreq"] == 60 and sidecar["Input"].startswith("13 bytes")

    # read before the signal is built (step06, a task): the same answer, None when detected otherwise
    from functions.ied_detection import read_ieds
    again = read_ieds(log, replace(JANCA, line_freq=60), paths, NAMES, bipolar.n_times, SFREQ)
    assert again is not None and len(again[DISCHARGING]) / MINUTES > 15
    assert read_ieds(log, JANCA, paths, NAMES, bipolar.n_times, SFREQ, quiet=True) is None


@pytest.mark.slow
def test_the_cores_change_the_time_not_the_detections(bipolar, tmp_path):
    paths = {"continuous": str(tmp_path / "run_bipolar")}
    log = str(tmp_path / "run.log")
    one = bipolar_ieds(log, bipolar, replace(JANCA, n_jobs=None), paths)   # the free cores minus two
    text = open(log, encoding="utf-8").read()
    assert "(cfg.n_jobs = None)" in text and "chunks searched for IEDs, " in text and " so far" in text
    # four cores asking for the same detection: read back (n_jobs is not part of what is compared)
    read = bipolar_ieds(log, bipolar, replace(JANCA, n_jobs=4), paths)
    assert "IEDs read from" in open(log, encoding="utf-8").read()
    assert list(read) == list(one) and all(np.allclose(read[ch], one[ch], atol=1e-6) for ch in one)
    with open(bipolar_ied_paths(paths, TAG)["sidecar"], encoding="utf-8") as f:
        assert "n_jobs" not in f.read()
    # detected anew on four cores: the very same detections
    for key in ("detections", "sidecar"):
        os.remove(bipolar_ied_paths(paths, TAG)[key])
    four = bipolar_ieds(log, bipolar, replace(JANCA, n_jobs=4), paths)
    assert list(four) == list(one) and all(np.array_equal(four[ch], one[ch]) for ch in one)


def test_on_the_contacts_the_ieds_of_a_contact_mark_both_its_pairs(tmp_path):
    # 'car': the detector sees the contacts minus their average, and an IED of A05 marks the two
    # pairs holding it, though the bipolar signal is what the figures are drawn on
    rng = np.random.default_rng(1)
    contacts = [f"A{i:02d}" for i in range(1, 17)]
    data = _pink(rng, len(contacts), int(MINUTES * 60 * SFREQ), SFREQ, 30)          # V
    t = np.arange(int(0.2 * SFREQ)) / SFREQ
    spike = 1e-6 * (-300 * np.exp(-((t - 0.03) / 0.012) ** 2) + 120 * np.exp(-((t - 0.09) / 0.04) ** 2))
    for onset in rng.uniform(1, MINUTES * 60 - 1, 20 * MINUTES):
        i = int(onset * SFREQ)
        data[contacts.index("A05"), i:i + len(t)] += spike
    referential = mne.io.RawArray(data, mne.create_info(contacts, SFREQ, "seeg"), verbose="error")
    pairs = list(zip(contacts[:-1], contacts[1:]))
    names = [f"{a}-{b}" for a, b in pairs]
    bipolar = mne.io.RawArray(np.stack([data[i] - data[i + 1] for i in range(len(pairs))]),
                              mne.create_info(names, SFREQ, "seeg"), verbose="error")
    paths = {"continuous": str(tmp_path / "run_bipolar")}
    car = replace(JANCA, montage="car")
    with pytest.raises(ValueError, match="referential_contacts"):
        bipolar_ieds(None, bipolar, car, paths)
    ieds = bipolar_ieds(None, bipolar, car, paths, contacts=(referential, pairs))
    assert all(len(ieds[ch]) / MINUTES > 15 for ch in ("A04-A05", "A05-A06"))
    assert all(len(times) / MINUTES < 2 for ch, times in ieds.items() if ch not in ("A04-A05", "A05-A06"))
    with open(bipolar_ied_paths(paths, f"{TAG}-car")["sidecar"], encoding="utf-8") as f:
        sidecar = json.load(f)
    assert sidecar["Montage"] == "car" and sidecar["Description"] == "janca (k1 3.65, 10-60 Hz, montage car)"
    # the detections of the contacts themselves, written beside: A05's
    contact_spikes = pd.read_csv(bipolar_ied_paths(paths, f"{TAG}-car")["contacts"], sep="\t")
    assert (contact_spikes["channel"] == "A05").sum() / MINUTES > 15
    assert contact_spikes["time_s"].between(0, MINUTES * 60).all()

    # asked on the bipolar channels: another detection, in its own files, that of the contacts kept
    bipolar_ieds(None, bipolar, JANCA, paths)
    with open(bipolar_ied_paths(paths, TAG)["sidecar"], encoding="utf-8") as f:
        assert json.load(f)["Montage"] == "bipolar"
    assert not os.path.isfile(bipolar_ied_paths(paths, TAG)["contacts"])
    assert os.path.isfile(bipolar_ied_paths(paths, f"{TAG}-car")["contacts"])


def test_each_setting_of_the_detector_keeps_its_detection_and_reads_it_back(bipolar, tmp_path):
    paths = {"continuous": str(tmp_path / "run_bipolar")}
    log = str(tmp_path / "run.log")
    bipolar_ieds(log, bipolar, JANCA, paths)
    other = replace(JANCA, janca_k1=5.0)
    bipolar_ieds(log, bipolar, other, paths, rates_figure=False)
    out = bipolar_ied_paths(paths, "janca-k1-5-10-60Hz")
    assert os.path.isfile(out["detections"])
    assert not os.path.isfile(out["figure"])                # a night of several runs: that of the session
    assert os.path.isfile(bipolar_ied_paths(paths, TAG)["detections"])
    # back to the first: read back, nothing detected
    bipolar_ieds(log, bipolar, JANCA, paths)
    assert open(log, encoding="utf-8").read().count("IEDs read from") == 1


def test_a_detection_written_before_the_tag_is_renamed_not_detected_again(bipolar, tmp_path):
    from functions.ied_detection import read_kept_ieds
    paths = {"continuous": str(tmp_path / "run_bipolar")}
    log = str(tmp_path / "run.log")
    first = bipolar_ieds(log, bipolar, JANCA, paths)
    old, new = bipolar_ied_paths(paths), bipolar_ied_paths(paths, TAG)
    for key in ("detections", "sidecar", "rates", "figure"):
        os.replace(new[key], old[key])
    # another setting asked: those files are left alone
    assert read_ieds(log, replace(JANCA, janca_k1=5.0), paths, NAMES, bipolar.n_times, SFREQ, quiet=True) is None
    assert os.path.isfile(old["detections"])
    # the decision they were taken on reads them under their old name
    assert sorted(read_kept_ieds(None, paths, description=describe_detector(JANCA))) == sorted(first)
    read = bipolar_ieds(log, bipolar, JANCA, paths)
    assert "IEDs read from" in open(log, encoding="utf-8").read()
    assert list(read) == list(first)
    assert all(os.path.isfile(new[key]) and not os.path.isfile(old[key])
               for key in ("detections", "sidecar", "rates", "figure"))


def test_a_decision_is_shown_with_its_own_detection_or_none(bipolar, tmp_path):
    from functions.ied_detection import decision_detection_paths, read_kept_ieds
    paths = {"continuous": str(tmp_path / "run_bipolar")}
    first = bipolar_ieds(None, bipolar, JANCA, paths)
    second = bipolar_ieds(None, bipolar, replace(JANCA, janca_k1=5.0), paths)
    assert read_kept_ieds(None, paths, TAG).keys() == first.keys()
    assert sum(map(len, read_kept_ieds(None, paths, "janca-k1-5-10-60Hz").values())) == \
        sum(map(len, second.values()))
    assert read_kept_ieds(None, paths, "aied-p0.7-car") is None       # gone: never another in its place
    assert read_kept_ieds(None, paths) is None                        # two on disk, none named
    assert read_kept_ieds(None, paths, description="aied (P(IED) > 0.7, montage car)") is None
    words = describe_detector(JANCA)        # both say the same words without their k1...
    found = decision_detection_paths(None, paths, None, "no such words", JANCA)
    assert not os.path.isfile(found["detections"])
    assert decision_detection_paths(None, paths, None, None, JANCA) == bipolar_ied_paths(paths, TAG)
    assert decision_detection_paths(None, paths, TAG, words) == bipolar_ied_paths(paths, TAG)


def test_detections_that_do_not_say_their_montage_are_made_again(bipolar, tmp_path):
    from functions.ied_detection import _same_detection, ied_settings
    wanted = {**ied_settings(JANCA), "Channels": NAMES}
    assert _same_detection(dict(wanted), wanted)
    assert not _same_detection({k: v for k, v in wanted.items() if k != "Montage"}, wanted)


def test_chunks_that_do_not_fit_the_ram_stop_the_step(bipolar, tmp_path, monkeypatch):
    # the chunks are fixed so that the result does not depend on the machine: they are not shrunk
    from seegma import chunking

    monkeypatch.setattr(chunking, "memory_budget_bytes", lambda: 1e6)
    with pytest.raises(MemoryError, match="Their duration is fixed"):
        bipolar_ieds(None, bipolar, JANCA, {"continuous": str(tmp_path / "run_bipolar")})


def test_the_settings_of_the_detector_are_checked_before_anything_is_read():
    assert describe_detector(JANCA) == "janca (k1 3.65, 10-60 Hz)"
    assert describe_detector(replace(JANCA, detector="aied", aied_threshold=0.7)) == "aied (P(IED) > 0.7)"
    # the default, AiED on the contacts minus their common average, as it was trained
    assert describe_detector(IedDetection()) == "aied (P(IED) > 0.7, montage car)"
    for wrong in (dict(janca_k1=0), dict(janca_band=(60, 10)), dict(janca_band=(10, 120)),
                  dict(detector="aied", aied_threshold=1.5), dict(detector="other"),
                  dict(montage=None), dict(montage="average"), dict(n_jobs=0), dict(n_jobs=-1),
                  dict(n_jobs=2.5), dict(n_jobs="all")):
        with pytest.raises(ValueError, match=r"cfg\.ied_|cfg\.n_jobs"):
            ied_detector(replace(JANCA, **wrong))
    assert ied_detector(replace(JANCA, n_jobs="nice")).keywords["n_jobs"] >= 1   # every core
    assert IedDetection().n_jobs == "nice"     # every core, at a lower priority
    ied_detector(replace(JANCA, n_jobs=None))   # accepted


def test_each_line_of_the_bad_epochs_file_says_what_it_decided_with(tmp_path):
    paths = {"epochs": str(tmp_path / "run_bipolar")}
    settings = BadEpochSettings(share=0.25, robust_sd=6.0, ied_share=0.1, min_artefact=1.0, min_ied=3.0)
    rejected = np.zeros(10, bool)
    rejected[[2, 7]] = True
    log_bad_epochs(None, paths, "01", rejected, decision_settings(settings, JANCA))
    log_bad_epochs(None, paths, "01", rejected, decision_settings(settings, kept="run_bad_epochs-01.tsv"))
    first, second = open(bad_epochs_log_path(paths), encoding="utf-8").read().splitlines()
    assert "\t file 01 \t epochs removed: [2, 7] \t settings: bad_epochs_artefact_share=0.25, " in first
    assert "bad_epochs_min_ied=3.0, ied=janca (k1 3.65, 10-60 Hz)" in first
    assert second.endswith("\t settings: kept: run_bad_epochs-01.tsv")


def test_the_runs_a_step_is_limited_to():
    from functions.config import requested_runs
    assert requested_runs(["step06.py", "--config", "cfg.py", "--runs", "1,03"]) == ["01", "03"]
    assert requested_runs(["step06.py", "--runs=2"]) == ["02"]
    assert requested_runs(["step06.py", "--config", "cfg.py"]) is None
    assert requested_runs(["step06.py", "--runs", "all"]) is None          # what launch.json passes by default
    with pytest.raises(SystemExit, match="--runs"):
        requested_runs(["step06.py", "--runs", "one"])
