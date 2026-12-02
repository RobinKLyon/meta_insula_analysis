"""seegma.io.ondisk: a recording kept on disk, channel after channel, gives the signal the loaded
recording gives - whatever the size of the chunks of time and of the groups of channels it is
processed in, which only the RAM decides."""
import numpy as np
import pytest

mne = pytest.importorskip("mne")
pytest.importorskip("psutil")

from seegma import chunking  # noqa: E402
from seegma.io import ondisk  # noqa: E402
from seegma.io.ondisk import RawOnDisk, montage_on_disk, check_free_space  # noqa: E402
from seegma.preprocess.cleaning import notch_line_noise  # noqa: E402
from seegma.preprocess.referencing import bipolar_reference  # noqa: E402

SFREQ = 512.0


def _contacts(seconds=40, seed=0):
    """Two electrodes of five contacts, A3 bad and left out: 1/f-like signal, 50 Hz line noise and
    its harmonics, positions in mm, and an annotation."""
    rng = np.random.default_rng(seed)
    names = ["A01", "A02", "A04", "A05", "B01", "B02", "B03", "B04", "B05"]
    n = int(seconds * SFREQ)
    t = np.arange(n) / SFREQ
    data = np.cumsum(rng.normal(0, 2e-6, (len(names), n)), axis=1)
    data += 20e-6 * np.sin(2 * np.pi * 50 * t) + 5e-6 * np.sin(2 * np.pi * 150 * t)
    raw = mne.io.RawArray(data, mne.create_info(names, SFREQ, "seeg"), verbose="error")
    positions = {ch: np.array([0.01 * i, 0.02, 0.03 * (ch[0] == "B")]) for i, ch in enumerate(names)}
    raw.set_montage(mne.channels.make_dig_montage(positions, coord_frame="head"), verbose="error")
    raw.set_annotations(mne.Annotations([3.0], [1.5], ["stage/N2"]))
    return raw


def _reference(raw):
    """What step05_B computed until now: the whole recording loaded, notched, then the montage."""
    return bipolar_reference(notch_line_noise(raw.copy().load_data(), 50.0), "plain")


def _close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6 * np.abs(b).max())


def test_the_bipolar_signal_on_disk_is_that_of_the_loaded_recording(tmp_path):
    raw = _contacts()
    expected = _reference(raw)
    out = montage_on_disk(raw, "plain", 50.0, tmp_path / "bipolar.npy")
    assert out.ch_names == expected.ch_names
    _close(out.get_data(), expected.get_data())
    # the positions halfway between the contacts, and the annotations of the recording
    np.testing.assert_allclose(np.array([ch["loc"][:3] for ch in out.info["chs"]]),
                               np.array([ch["loc"][:3] for ch in expected.info["chs"]]))
    assert list(out.annotations.description) == ["stage/N2"]


def test_a_grid_is_referenced_to_its_common_average_and_the_depth_leads_stay_bipolar(tmp_path):
    """The grid (ecog) minus the mean of its contacts but g3, kept as a channel; the leads (seeg) bipolar;
    the notch commutes with the montage, so the result is that of the loaded recording."""
    raw = _contacts()
    grid = ["g1", "g2", "g3", "g4"]
    rng = np.random.default_rng(1)
    data = np.cumsum(rng.normal(0, 2e-6, (len(grid), raw.n_times)), axis=1)
    data += 20e-6 * np.sin(2 * np.pi * 50 * np.arange(raw.n_times) / SFREQ)
    both = mne.io.RawArray(np.vstack([data, raw.get_data()]),
                           mne.create_info(grid + raw.ch_names, SFREQ, ["ecog"] * 4 + ["seeg"] * 9),
                           verbose="error")
    out = montage_on_disk(both, "plain", 50.0, tmp_path / "montage.npy", reference={"ecog": "car"},
                          car_exclude=["g3", "not-here"])
    assert out.ch_names == grid + _reference(raw).ch_names
    assert out.get_channel_types()[:4] == ["ecog"] * 4
    notched = notch_line_noise(both.copy().load_data(), 50.0).get_data()
    mean = notched[[0, 1, 3]].mean(axis=0)               # g3 is not in the mean ...
    _close(out.get_data()[:4], notched[:4] - mean)       # ... and is still a channel
    _close(out.get_data()[4:], _reference(raw).get_data())
    assert "but ['g3']" in out.info["description"]


def test_a_grid_is_never_referenced_without_being_said(tmp_path):
    both = mne.io.RawArray(np.zeros((3, 1024)), mne.create_info(["g1", "g2", "A01"], SFREQ, ["ecog"] * 2 + ["seeg"]),
                           verbose="error")
    with pytest.raises(ValueError, match="does not say how to reference"):
        montage_on_disk(both, "plain", 50.0, tmp_path / "x.npy")


def test_the_chunks_and_the_groups_do_not_change_the_signal(tmp_path, monkeypatch):
    raw = _contacts()
    expected = _reference(raw).get_data()
    # chunks of 7 s (not a divisor of the recording) and one channel at a time: the worst a small
    # machine could be given
    real = chunking.chunk_bounds
    monkeypatch.setattr(chunking, "chunk_bounds",
                        lambda n_times, sfreq, **kwargs: real(n_times, sfreq, chunk_sec=7))
    monkeypatch.setattr(ondisk, "channel_groups_for", lambda n, n_times, **kwargs: [[i] for i in range(n)])
    out = montage_on_disk(raw, "plain", 50.0, tmp_path / "bipolar.npy")
    _close(out.get_data(), expected)


def test_a_raw_on_disk_is_saved_and_epoched_like_a_loaded_one(tmp_path):
    raw = _contacts()
    out = montage_on_disk(raw, "plain", 50.0, tmp_path / "bipolar.npy")
    loaded = mne.io.RawArray(out.get_data(), out.info, verbose="error")
    loaded.set_annotations(out.annotations)
    # saved buffer by buffer: the FIF holds the same signal, float32 as any FIF of step05_B
    out.save(tmp_path / "bipolar_raw.fif", verbose="error")
    back = mne.io.read_raw_fif(tmp_path / "bipolar_raw.fif", verbose="error")
    _close(back.get_data(), loaded.get_data())
    assert list(back.annotations.description) == ["stage/N2"]
    # epoched without being loaded
    events = np.array([[int(s * SFREQ), 0, 1] for s in (5, 12, 30)])
    kwargs = dict(tmin=-0.5, tmax=1.0, baseline=None, preload=True, verbose="error")
    np.testing.assert_array_equal(mne.Epochs(out, events, **kwargs).get_data(),
                                  mne.Epochs(loaded, events, **kwargs).get_data())


def test_a_cropped_recording_gives_the_signal_of_the_loaded_one(tmp_path):
    # crop() moves first_samp: mne then asks for samples counted from it, the .npy counts from 0
    raw = _contacts().crop(tmin=10.0)
    assert raw.first_samp == int(10 * SFREQ)
    expected = _reference(raw)
    out = montage_on_disk(raw, "plain", 50.0, tmp_path / "bipolar.npy")
    assert out.first_samp == raw.first_samp
    _close(out.get_data(), expected.get_data())
    # a raw on disk cropped in turn reads, and is changed in place, where it lies in its file
    part = out.copy().crop(tmin=5.0, tmax=15.0)
    _close(part.get_data(), expected.copy().crop(tmin=5.0, tmax=15.0).get_data())
    whole = out.get_data()
    ondisk.map_channels(part, lambda x, _names: np.zeros_like(x))
    after = out.get_data()
    start, stop = int(5 * SFREQ), int(5 * SFREQ) + part.n_times
    assert not after[:, start:stop].any()
    np.testing.assert_array_equal(after[:, :start], whole[:, :start])
    np.testing.assert_array_equal(after[:, stop:], whole[:, stop:])


def test_a_group_of_channels_is_read_and_written_by_name(tmp_path):
    info = mne.create_info(["X1", "X2", "X3"], 100.0, "seeg")
    raw = RawOnDisk.create(tmp_path / "x.npy", info, n_times=50)
    raw.write(["X3", "X1"], np.vstack([np.full(50, 3.0), np.full(50, 1.0)]))
    np.testing.assert_array_equal(raw.get_data()[:, 0], [1.0, 0.0, 3.0])
    assert raw.copy().pick(["X3"]).get_data().max() == 3.0       # a copy does not load it
    raw.delete()
    assert not (tmp_path / "x.npy").exists()


def test_a_disk_too_small_stops_before_anything_is_written(tmp_path):
    with pytest.raises(OSError, match="needs ~.* GB"):
        check_free_space(tmp_path, 1e18, "The bands of the night")
    check_free_space(tmp_path, 1, "A small file")


def test_the_threads_change_the_time_not_the_signal(tmp_path, monkeypatch, caplog):
    # slices of 2 channels (not a divisor of the 7 bipolar channels) shared by 3 threads
    monkeypatch.setattr(ondisk, "SLICE_CHANNELS", 2)
    raw = _contacts()
    one = montage_on_disk(raw, "plain", 50.0, tmp_path / "one.npy")
    three = montage_on_disk(raw, "plain", 50.0, tmp_path / "three.npy", n_jobs=3)
    assert np.array_equal(one.get_data(), three.get_data())

    def smooth(x, names):               # a function of each channel on its own, that needs its name
        return np.cumsum(x, axis=1) * np.array([len(n) for n in names])[:, None]

    with caplog.at_level("INFO", logger="seegma.io.ondisk"):
        a = ondisk.map_channels(one, smooth, tmp_path / "a.npy")
        b = ondisk.map_channels(one, smooth, tmp_path / "b.npy", n_jobs=3, what="Band 1/2")
    assert np.array_equal(a.get_data(), b.get_data())
    assert "Band 1/2: 7/7 channels" in caplog.text and "channels read in" in caplog.text
    assert "the signal itself is" in caplog.text            # what the working memory is, and is not
    for wrong in (0, -1, 2.5, True, None):
        with pytest.raises(ValueError, match="n_jobs"):
            ondisk.map_channels(one, smooth, tmp_path / "c.npy", n_jobs=wrong)


def test_the_threads_never_pick_the_shared_info_at_the_same_time(tmp_path, monkeypatch):
    # mne.pick_info unlocks the info it is given by a flag of the object: two threads in it at once made
    # step05_B fail at random (RuntimeError: ch_names cannot be set directly). The overlap is forced here.
    import threading
    import time

    monkeypatch.setattr(ondisk, "SLICE_CHANNELS", 1)
    inside, worst, guard = [0], [0], threading.Lock()
    real = ondisk.mne.pick_info

    def slow_pick_info(*args, **kwargs):
        with guard:
            inside[0] += 1
            worst[0] = max(worst[0], inside[0])
        time.sleep(0.02)
        try:
            return real(*args, **kwargs)
        finally:
            with guard:
                inside[0] -= 1

    monkeypatch.setattr(ondisk.mne, "pick_info", slow_pick_info)
    montage_on_disk(_contacts(), "plain", 50.0, tmp_path / "x.npy", n_jobs=7)
    assert worst[0] == 1


# cfg.n_jobs: a number, None (the free cores minus two) or 'nice' (every core, at a lower priority)

@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "fast", "4"])
def test_n_jobs_setting_refuses_what_is_not_cores_none_or_nice(bad):
    with pytest.raises(ValueError, match=r"cfg\.n_jobs = "):
        ondisk.check_n_jobs_setting(bad, "cfg.n_jobs")


def test_n_jobs_nice_takes_every_core_and_none_the_free_ones():
    assert ondisk.resolve_n_jobs("nice") == ondisk.machine_cores()
    assert 1 <= ondisk.resolve_n_jobs(None) <= ondisk.machine_cores()
    assert ondisk.resolve_n_jobs(3) == 3


def test_lower_priority_lowers_it_once(monkeypatch):
    # os.nice is faked: a priority lowered for real could not be raised again in this process
    if not hasattr(ondisk.os, "nice"):
        pytest.skip("Windows: the class 'below normal' (psutil), not nice")
    niceness = [0]

    def nice(increment):
        niceness[0] = min(19, niceness[0] + increment)
        return niceness[0]

    monkeypatch.setattr(ondisk.os, "nice", nice)
    assert ondisk.lower_priority() == "priority lowered (nice 10)"
    assert ondisk.lower_priority() == "priority already lowered (nice 10)"
    assert niceness[0] == 10


def test_automatic_cores_are_kept_to_the_memory_a_number_is_not(monkeypatch):
    # 64 cores, 6 GB free: half of it holds 6 workers of 0.5 GB
    monkeypatch.setattr(ondisk, "machine_cores", lambda: 64)
    monkeypatch.setattr(ondisk, "_available_bytes", lambda: 6 * 1024 ** 3)
    worker = 512 * 1024 ** 2
    cores, words = ondisk.plan_cores("nice", per_job_bytes=worker)
    assert cores == 6 and words.startswith("6 core(s) of 64, the memory free (6.0 GB)"), words
    assert ondisk.plan_cores("nice")[0] == 64          # threads, sharing their memory: every core
    cores, words = ondisk.plan_cores(20, per_job_bytes=worker)
    assert cores == 20 and "more than the memory free" in words, words
