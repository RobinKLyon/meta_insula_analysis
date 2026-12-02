"""step06's proposal of the epochs holding an interictal discharge
(functions/epochs_quality.ied_epochs): the IEDs of the bipolar channels of the epochs, an epoch
proposed when a share of its channels hold one. Called with no cfg.py.
"""

import mne
import numpy as np
import pytest

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)

from seegma.preprocess.epochs import ied_concentration, ied_epochs, proposal_reasons  # noqa: E402
from functions.epochs_quality import plot_ied_epochs  # noqa: E402

SFREQ = 100.0
CONTACTS = [f"A{i:02d}" for i in range(1, 14)]                        # 13 contacts, 12 pairs
ONSETS = 10.0 + 5.0 * np.arange(6)                                     # epochs from -1 to 2 s


def _epochs():
    names = [f"{a}-{b}" for a, b in zip(CONTACTS[:-1], CONTACTS[1:])]
    events = np.column_stack([(ONSETS * SFREQ).astype(int), np.zeros(len(ONSETS), int),
                              np.ones(len(ONSETS), int)])
    data = np.zeros((len(ONSETS), len(names), int(3 * SFREQ) + 1))
    return mne.EpochsArray(data, mne.create_info(names, SFREQ, "seeg"), events=events, tmin=-1.0,
                           verbose="error")


def _ieds(detections):
    """{bipolar channel: times} as step06 detects them (ied_detection.bipolar_ieds)."""
    out = {}
    for channel, time in detections:
        out.setdefault(channel, []).append(time)
    return {channel: np.sort(times) for channel, times in out.items()}


def test_an_ied_on_enough_channels_proposes_its_epoch(tmp_path):
    ieds = _ieds([
        ("A02-A03", ONSETS[1] + 0.5), ("A03-A04", ONSETS[1] + 0.5),   # 2 of 12 channels: proposed
        ("A01-A02", ONSETS[3] + 0.5),     # 1 of 12, under 0.1, epoch 3 not proposed
        ("A06-A07", ONSETS[4] + 2.1),     # 0.1 s after the end of epoch 4: in none
    ])
    proposed, touched, share = ied_epochs(_epochs(), ieds, 0.1)
    assert np.flatnonzero(proposed).tolist() == [1]
    assert np.flatnonzero(touched[1]).tolist() == [1, 2]
    assert np.flatnonzero(touched[3]).tolist() == [0]
    assert share[1] == pytest.approx(2 / 12) and not touched[4].any()


def test_the_margin_widens_the_epoch(tmp_path):
    ieds = _ieds([("A06-A07", ONSETS[4] + 2.1), ("A07-A08", ONSETS[4] + 2.1)])
    proposed, touched, _ = ied_epochs(_epochs(), ieds, 0.1, margin=0.2)
    assert np.flatnonzero(proposed).tolist() == [4] and touched[4].sum() == 2


def test_no_detection_or_no_share_proposes_nothing(tmp_path):
    for share, ieds in ((0.1, None), (None, _ieds([("A02-A03", ONSETS[1])]))):
        proposed, touched, _ = ied_epochs(_epochs(), ieds, share)
        assert not proposed.any() and not touched.any()


def test_the_reason_of_each_proposal():
    reasons = proposal_reasons(np.array([True, False, True, False]),
                               np.array([False, True, True, False]))
    assert reasons.tolist() == ["artefact", "ied", "artefact + ied", ""]


def test_how_few_electrodes_hold_the_ieds():
    names = ["A01-A02", "A02-A03", "B01-B02", "B02-B03", "OT01-OT02"]
    focal = np.zeros((10, 5), bool)
    focal[:, :2] = True                       # electrode A in every epoch
    focal[0, 4] = True                        # OT once
    assert ied_concentration(names, focal) == (["A"], 3)
    shafts = ["A01-A02", "B01-B02", "C01-C02", "D01-D02", "E01-E02"]
    widespread = np.zeros((10, 5), bool)
    widespread[[2, 5, 8], :] = True           # every electrode at once, in three epochs
    assert len(ied_concentration(shafts, widespread)[0]) == 4      # 4 of 5 for 80 %
    assert ied_concentration(names, np.zeros((10, 5), bool)) == ([], 3)


def test_the_figure_of_the_ieds_in_the_epochs(tmp_path):
    ieds = _ieds([("A02-A03", ONSETS[1] + 0.5), ("A03-A04", ONSETS[1] + 0.5),
                  ("A01-A02", ONSETS[3] + 0.5)])
    epochs = _epochs()
    proposed, touched, share = ied_epochs(epochs, ieds, 0.1)
    # the proposal, before the viewer, then the decision: an epoch rejected for its IEDs, another by eye
    rejected = proposed.copy()
    rejected[np.flatnonzero(~proposed)[0]] = True
    reason = np.where(proposed, "ied", np.where(rejected, "visual", ""))
    for name, decided, why in (("ied_proposal", None, None), ("ied", rejected, reason), ("ied_unknown", rejected, None)):
        path = tmp_path / f"run_bad_epochs-01_{name}.png"
        plot_ied_epochs(str(tmp_path / "run.log"), epochs.ch_names, touched, share, 0.1, proposed, decided,
                        str(path), reason=why)
        assert path.stat().st_size > 0


def test_a_figure_darkens_only_the_epochs_rejected_for_its_own_reason():
    from functions.epochs_quality import _rejection_reasons
    rejected = np.array([True, True, True, True, False])
    why = _rejection_reasons(rejected, np.array(["ied", "artefact", "artefact + ied", "visual", "ied"], object))
    assert why == [{"ied"}, {"artefact"}, {"artefact", "ied"}, {"visual"}, set()]
    assert _rejection_reasons(rejected, None)[:2] == [{"visual"}, {"visual"}]


@pytest.mark.parametrize("clock", [True, False])
def test_the_ieds_of_a_whole_night_are_drawn_from_the_detections_of_its_runs(tmp_path, clock):
    """<session>_bipolar-SS_ied.png: the detections of each run read back, the runs side by side (on
    the clock, a gap between two runs left blank), a run never searched left blank."""
    import json
    import pandas as pd
    from functions.ied_detection import bipolar_ied_paths, plot_session_ieds
    rng = np.random.default_rng(0)
    channels = ["A01-A02", "A02-A03", "B01-B02"]
    start = pd.Timestamp("2026-03-02 22:00:00")
    runs = []
    for k, minutes in enumerate((30, 20, 25)):
        out = bipolar_ied_paths({"continuous": str(tmp_path / f"sub-01_ses-01_run-0{k + 1}_bipolar-01")})
        if k != 1:                                                     # run 02 never searched
            n = 40 * (k + 1)
            pd.DataFrame({"time_s": np.sort(rng.uniform(0, minutes * 60, n)),
                          "channel": rng.choice(channels[:2] if k == 0 else channels, n)}) \
                .to_csv(out["detections"], sep="\t", index=False)
            with open(out["sidecar"], "w", encoding="utf-8") as f:
                json.dump({"Description": "AiED", "Channels": channels, "NTimes": minutes * 60 * 100,
                           "SamplingFrequency": 100.0}, f)
        runs.append({"run": f"0{k + 1}", "ied": out, "end": minutes * 60.0,
                     "start": start + pd.Timedelta(minutes=35 * k) if clock else None})
    path = tmp_path / "sub-01_ses-01_bipolar-01_ied.png"
    plot_session_ieds(None, runs, str(path))
    assert path.stat().st_size > 0
    # no run searched: no figure
    path.unlink()
    plot_session_ieds(None, [{**r, "ied": bipolar_ied_paths({"continuous": str(tmp_path / "none")})}
                             for r in runs], str(path))
    assert not path.exists()
