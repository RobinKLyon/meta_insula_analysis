"""step06's proposal of bad epochs: artefacts proposed, responses not.

The former rule judged the envelope (its mean over the channels above 1.3 x the mean of all the
epochs, at any time) and so proposed the trials that responded most. The proposal is now made on the
bipolar signal, an epoch proposed when a share of the channels that do not respond are out of bounds
(functions/epochs_quality.propose_bad_epochs). Simulated here: 5 responsive channels out of 12, the
response (high gamma and an evoked potential) varying in size from trial to trial, and six epochs
with an artefact of the whole montage.
"""
import os

import numpy as np
import pytest

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)
import mne  # noqa: E402
os.environ.setdefault("MPLBACKEND", "Agg")

from pipeline_data import _pink  # noqa: E402

from seegma.preprocess.epochs import propose_bad_epochs, responding_channels  # noqa: E402

SFREQ, N_CH, N_TRIALS = 512.0, 12, 120


def simulated_epochs(seed=0):
    """(bipolar epochs from -1 to 2 s, response amplitude per trial, indices of the artefact epochs)"""
    rng = np.random.default_rng(seed)
    onsets = 5 + np.arange(N_TRIALS) * 6.0
    n = int((onsets[-1] + 6) * SFREQ)
    t = np.arange(n) / SFREQ
    data = _pink(rng, N_CH, n, SFREQ, 30.0)
    amp = rng.lognormal(np.log(15e-6), 0.6, N_TRIALS)          # a few trials respond 3-4x the median
    hg = np.sin(2 * np.pi * 100 * t)
    for a, onset in zip(amp, onsets):
        burst = np.exp(-0.5 * ((t - onset - 0.3) / 0.12) ** 2)
        wave = -np.exp(-0.5 * ((t - onset - 0.25) / 0.06) ** 2)
        for ch, gain in zip(range(5), (1, .8, .6, .4, .2)):
            data[ch] += gain * a * (burst * hg + 15 * wave)     # evoked potential up to ~1 mV
    artefacts = rng.choice(N_TRIALS, 6, replace=False)
    for k in artefacts[:4]:                                     # movement: a slow transient
        i = int((onsets[k] + rng.uniform(-0.6, 1.5)) * SFREQ)
        decay = np.exp(-np.arange(int(0.4 * SFREQ)) / (0.08 * SFREQ))
        for ch in range(3, 10):
            data[ch, i:i + len(decay)] += 400e-6 * decay
    for k in artefacts[4:]:                                     # muscle: broadband noise everywhere
        i = int((onsets[k] + rng.uniform(-0.5, 1.4)) * SFREQ)
        data[:, i:i + int(0.3 * SFREQ)] += rng.standard_normal((N_CH, int(0.3 * SFREQ))) * 60e-6
    samples = (onsets * SFREQ).astype(int)
    epochs = np.stack([data[:, s - int(SFREQ):s + int(2 * SFREQ)] for s in samples])
    info = mne.create_info([f"A{i + 1:02d}-A{i + 2:02d}" for i in range(N_CH)], SFREQ, "seeg")
    return mne.EpochsArray(epochs, info, tmin=-1.0, verbose="error"), amp, set(artefacts.tolist())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_artefacts_are_proposed_and_responses_are_not(seed, tmp_path):
    epochs, amp, artefacts = simulated_epochs(seed)
    proposed, share_out = propose_bad_epochs(epochs, 0.25)
    assert set(np.flatnonzero(proposed).tolist()) == artefacts
    clean = np.array([k not in artefacts for k in range(N_TRIALS)])
    # the channels that respond do not vote: the largest responses leave the clean epochs at 0
    assert share_out[clean].max() == 0, sorted(zip(share_out[clean], amp[clean]))[-3:]


def test_the_responding_channels_are_the_ones_planted():
    epochs, _, _ = simulated_epochs(0)
    responding = responding_channels(epochs.get_data(), epochs.times)
    assert np.flatnonzero(responding).tolist() == [0, 1, 2, 3, 4]


def test_none_proposes_nothing(tmp_path):
    epochs, _, _ = simulated_epochs(0)
    proposed, share_out = propose_bad_epochs(epochs, None)
    assert not proposed.any() and share_out.max() > 0.25


def test_a_stage_is_judged_against_its_own_epochs():
    # the slow waves of deep sleep are larger than wake: one reference for all would propose N3
    epochs, _, artefacts = simulated_epochs(0)
    data = epochs.get_data()
    data[80:] *= 8
    epochs = mne.EpochsArray(data, epochs.info, tmin=-1.0, verbose="error")
    stages = ["wake"] * 80 + ["N3"] * 40
    assert propose_bad_epochs(epochs, 0.25)[0][80:].any()                   # judged together: N3 proposed
    proposed, share_out, judged = propose_bad_epochs(epochs, 0.25, stages=stages)
    assert judged.all() and not proposed[80:].any()
    assert {k for k in artefacts if k < 80} <= set(np.flatnonzero(proposed).tolist())


def test_a_stage_with_too_few_epochs_or_none_is_not_judged():
    epochs, _, artefacts = simulated_epochs(0)
    stages = ["wake"] * 100 + ["N1"] * 5 + [None] * 10 + [float("nan")] * 5
    proposed, share_out, judged = propose_bad_epochs(epochs, 0.25, stages=stages)
    assert judged[:100].all() and not judged[100:].any()
    assert not proposed[100:].any() and np.isnan(share_out[100:]).all()
    # without stages, the result is the one of a task not recorded during sleep
    assert np.array_equal(propose_bad_epochs(epochs, 0.25)[0], propose_bad_epochs(epochs, 0.25, stages=["a"] * 120)[0])


def test_the_artefacts_figure_shows_the_rule_of_the_proposal(tmp_path):
    # the map of the figure of the artefacts (<epochs>_bad_epochs-NN_artefacts.png) is the rule itself:
    # a voting channel above bad_epochs_robust_sd is one of those share_out counts
    from seegma.preprocess.epochs import stage_bounds
    from functions.epochs_quality import artefact_excess, plot_artefact_epochs
    epochs, _, artefacts = simulated_epochs(0)
    proposed, share_out = propose_bad_epochs(epochs, 0.25)
    bounds = stage_bounds(np.nanmax(np.abs(epochs.get_data()), axis=2), robust_sd=6.0)
    excess = artefact_excess(epochs, bounds)
    voting = ~responding_channels(epochs.get_data(), epochs.times)
    assert np.allclose((excess[:, voting] > 6.0).mean(axis=1), share_out)
    args = (list(epochs.ch_names), excess, voting, share_out, 0.25, 6.0, proposed)
    # the proposal, before the viewer, then the decision: a proposed epoch kept, another one rejected
    rejected = proposed.copy()
    rejected[np.flatnonzero(proposed)[0]] = False
    rejected[np.flatnonzero(~proposed)[0]] = True
    reason = np.where(proposed, "artefact", np.where(rejected, "visual", ""))
    reason[np.flatnonzero(~proposed & ~rejected)[0]] = "ied"            # an epoch kept although proposed for IEDs
    for path, decided in ((tmp_path / "run_bad_epochs-01_artefacts_proposal.png", None),
                          (tmp_path / "run_bad_epochs-01_artefacts.png", rejected)):
        plot_artefact_epochs(str(tmp_path / "run.log"), str(path), *args, rejected=decided, note="decision 01",
                             reason=None if decided is None else reason)
        assert path.stat().st_size > 0
