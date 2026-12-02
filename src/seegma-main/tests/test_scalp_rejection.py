"""seegma.preprocess.data_quality: the scalp EEG / EOG of step03's automatic rejection, each channel judged
on its own (_scalp_verdicts): an EEG on the thickness of its trace and its bursts against the other EEG
at the same moment, an EOG on its slow amplitude and noise; and cfg.reject_eog, now True or False."""
import numpy as np
import pandas as pd
import pytest

mne = pytest.importorskip("mne")
pytest.importorskip("pyprep")
from seegma.preprocess.data_quality import (SCALP_TABLE_COLUMNS, ChunkRejectConfig,  # noqa: E402
                                            check_reject_eog, reject_channels_by_chunk)

SFREQ = 512
SEC = 120
CONTACTS = [f"A{i:02d}" for i in range(1, 7)]
SCALP = {"fz": "eeg", "cz": "eeg", "pz": "eeg", "eog1": "eog", "eog2": "eog"}
SETTINGS = {"line_freq": 50, "thresh_noise_ratio": 3, "thresh_dead_ratio": 0.1, "bad_chunk_fraction": 0.2,
            "bad_chunk_sec": 60, "reject_eeg": True, "reject_eog": True,
            "thresh_flat": 0.5, "thresh_clip_scalp": 0.05, "thresh_dead_scalp": 0.1, "thresh_loud_scalp": 10,
            "thresh_loud_scalp_uv": 500, "thresh_slow_scalp": 1200, "thresh_noise_scalp": 1.0,
            "thresh_thick_eeg": 30, "burst_ratio_eeg": 3, "scalp_bad_fraction": 0.2}


def _pink(rng, n_channels, rms):
    """1/f signals of `rms` volts."""
    n = SFREQ * SEC
    freqs = np.fft.rfftfreq(n, 1 / SFREQ)
    shape = np.where(freqs > 0, 1 / np.maximum(freqs, 1), 0)
    data = np.fft.irfft(np.fft.rfft(rng.standard_normal((n_channels, n))) * shape, n)
    return data / data.std(axis=1, keepdims=True) * rms


def _recording(broken):
    """Six healthy contacts and the five scalp channels at 20 uV; `broken` {channel: kind} breaks some:
    'loud' 30 times the others, 'noise' white noise (its power mostly above 95 Hz), 'mains' 60 uV of
    50 Hz, 'bursts' 3 s ten times louder every 15 s, 'slow' a 0.5 Hz wave of 3 mV, 'flat' nothing."""
    rng = np.random.default_rng(0)
    names = CONTACTS + list(SCALP)
    data = np.vstack([_pink(rng, len(CONTACTS), 50e-6), _pink(rng, len(SCALP), 20e-6)])
    t = np.arange(data.shape[1]) / SFREQ
    for ch, kind in broken.items():
        k = names.index(ch)
        if kind == "loud":
            data[k] *= 30
        elif kind == "noise":
            data[k] = rng.standard_normal(data.shape[1]) * 60e-6
        elif kind == "mains":
            data[k] += 60e-6 * np.sin(2 * np.pi * 50 * t)
        elif kind == "bursts":
            for start in range(0, SEC, 15):
                data[k, start * SFREQ:(start + 3) * SFREQ] *= 10
        elif kind == "slow":
            data[k] += 3e-3 * np.sin(2 * np.pi * 0.5 * t)
        elif kind == "flat":
            data[k] = 0.0
    types = ["seeg"] * len(CONTACTS) + list(SCALP.values())
    return mne.io.RawArray(data, mne.create_info(names, SFREQ, types), verbose="ERROR")


def _reject(raw, tmp_path, **settings):
    path = tmp_path / "auto.tsv"
    bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings({**SETTINGS, **settings}), str(path))
    return bads, pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)


def test_healthy_scalp_channels_are_kept(tmp_path):
    bads, table = _reject(_recording({}), tmp_path)
    assert bads == []
    assert set(SCALP_TABLE_COLUMNS) <= set(table.columns)
    assert float(table.loc["fz", "scalp_amp_x"]) == pytest.approx(1, abs=0.3)


def test_each_scalp_channel_is_judged_on_its_own_and_says_why(tmp_path):
    # two of the three EEG broken: the healthy one is kept (the median of the three would be a broken one);
    # the white noise thickens the trace of an EEG; an EEG 30 times louder at every frequency (below the
    # absolute ceiling) has a thick trace too, no longer judged against the scalp median
    broken = {"cz": "loud", "pz": "noise", "eog1": "slow", "eog2": "flat"}
    bads, table = _reject(_recording(broken), tmp_path)
    assert sorted(bads) == sorted(broken)
    chunks = [c for c in table.columns if c[:2].isdigit()]
    reasons = {ch: set(table.loc[ch, chunks]) for ch in broken}
    assert reasons == {"cz": {"thick trace"}, "pz": {"thick trace"}, "eog1": {"slow amplitude"}, "eog2": {"flat"}}
    assert set(table.loc["fz", chunks]) == {""}


def test_scalp_channels_all_too_loud_are_rejected_by_the_absolute_ceiling(tmp_path):
    # every scalp channel 100 times too loud (2 mV): their median is as loud, the relative criterion
    # sees nothing, thresh_loud_scalp_uv does
    raw = _recording({})
    raw.apply_function(lambda x: x * 100, picks=list(SCALP))
    bads, table = _reject(raw, tmp_path)
    assert float(table.loc["fz", "scalp_amp_uv"]) > 500
    assert sorted(bads) == sorted(SCALP)
    assert float(table.loc["fz", "scalp_amp_x"]) == pytest.approx(1, abs=0.3)
    chunks = [c for c in table.columns if c[:2].isdigit()]
    assert set(table.loc["fz", chunks]) == {"loud"}


def test_an_eeg_is_judged_on_the_thickness_of_its_trace_and_on_its_bursts(tmp_path):
    # the mains thicken the trace of fz; cz is ten times louder than the others 3 s every 15 s
    bads, table = _reject(_recording({"fz": "mains", "cz": "bursts"}), tmp_path)
    assert sorted(bads) == ["cz", "fz"]
    chunks = [c for c in table.columns if c[:2].isdigit()]
    assert set(table.loc["fz", chunks]) == {"thick trace"} and set(table.loc["cz", chunks]) == {"bursts"}
    assert float(table.loc["fz", "eeg_thick_uv"]) > 30 > float(table.loc["pz", "eeg_thick_uv"])
    assert float(table.loc["cz", "eeg_burst"]) == pytest.approx(1 / 3, abs=0.01)
    assert float(table.loc["pz", "eeg_burst"]) == 0
    assert table.loc["eog1", "eeg_thick_uv"] == ""   # an EOG is not judged on them
    assert float(table.loc["fz", "chunk_sec"]) == 60


def test_a_saturated_eeg_is_held_at_its_limit(tmp_path):
    # pz stuck at 3 mV for 2 s every 15 s, a few samples beyond (the resampling of step01 leaves some):
    # its windows holding the plateau are bad for clipping, whatever the extremes of the recording
    raw = _recording({})
    k = raw.ch_names.index("pz")
    for start in range(5, SEC, 15):
        raw._data[k, start * SFREQ:(start + 2) * SFREQ] = 3e-3
        raw._data[k, start * SFREQ] = 3.03e-3
    path = tmp_path / "windows.tsv"
    bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings(SETTINGS), str(tmp_path / "auto.tsv"),
                                    path_windows=str(path))
    assert bads == ["pz"]
    windows = pd.read_csv(path, sep="\t", keep_default_na=False)
    pz = windows[windows["channel"] == "pz"].set_index("onset_sec")
    # the window of each plateau (5-10 s, 20-25 s...); its neighbours carry the jump to 3 mV (bursts)
    assert set(pz.loc[[5.0 + 15 * k for k in range(8)], "reason"]) == {"clipping"}
    assert float(pz.loc[5.0, "held"]) == pytest.approx(0.4, abs=0.01)
    assert set(windows.loc[windows["channel"] != "pz", "reason"]) == {""}


def test_an_eeg_is_rejected_on_its_share_of_bad_windows(tmp_path):
    # cz bursts twice in 120 s: 2 of its 24 windows of 5 s (8%), under config.scalp_bad_fraction - kept,
    # its two windows written to the windows file
    raw = _recording({})
    k = raw.ch_names.index("cz")
    for start in (10, 70):
        raw._data[k, start * SFREQ:(start + 3) * SFREQ] *= 10
    path = tmp_path / "windows.tsv"
    bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings(SETTINGS), str(tmp_path / "auto.tsv"),
                                    path_windows=str(path))
    windows = pd.read_csv(path, sep="\t", keep_default_na=False)
    assert bads == []
    assert len(windows) == 3 * 24 and set(windows["channel"]) == {"fz", "cz", "pz"}
    bad = windows[windows["reason"] != ""]
    assert bad[["channel", "onset_sec", "reason"]].values.tolist() == [["cz", 10.0, "bursts"], ["cz", 70.0, "bursts"]]
    table = pd.read_csv(tmp_path / "auto.tsv", sep="\t", index_col="channel", keep_default_na=False)
    assert float(table.loc["cz", "bad_fraction"]) == pytest.approx(2 / 24, abs=0.01)
    # the same EEG bursting in 6 of its windows (25%): rejected
    for start in (25, 40, 55, 85):
        raw._data[k, start * SFREQ:(start + 3) * SFREQ] *= 10
    bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings(SETTINGS), str(tmp_path / "auto.tsv"))
    assert bads == ["cz"]


def test_a_movement_on_every_eeg_at_once_is_no_burst(tmp_path):
    raw = _recording({})
    for k, ch in enumerate(raw.ch_names):
        if ch in ("fz", "cz", "pz"):
            for start in range(0, SEC, 15):
                raw._data[k, start * SFREQ:(start + 3) * SFREQ] *= 10
    bads, table = _reject(raw, tmp_path)
    assert bads == [] and float(table.loc["cz", "eeg_burst"]) == 0


def test_the_mains_do_not_make_an_eog_bad(tmp_path):
    # an EOG keeps its own rule, the mains notched out of its noise
    bads, _ = _reject(_recording({"eog1": "mains"}), tmp_path)
    assert bads == []


def test_a_scalp_type_not_asked_for_is_not_judged(tmp_path):
    bads, table = _reject(_recording({"cz": "loud", "eog1": "slow"}), tmp_path, reject_eog=False)
    assert bads == ["cz"] and "eog1" not in table.index


@pytest.mark.parametrize("field", ["thresh_slow_scalp", "thresh_thick_eeg", "burst_ratio_eeg", "scalp_bad_fraction"])
def test_the_scalp_thresholds_are_required_when_asked_for(field):
    with pytest.raises(ValueError, match=field):
        reject_channels_by_chunk(_recording({}), ChunkRejectConfig.from_settings(
            {k: v for k, v in SETTINGS.items() if k != field}))


def test_the_eeg_thresholds_are_not_required_without_the_eeg(tmp_path):
    settings = {k: v for k, v in SETTINGS.items() if not k.endswith("_eeg")}
    raw = _recording({})
    bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings({**settings, "reject_eeg": False}),
                                    str(tmp_path / "auto.tsv"))
    assert bads == []


@pytest.mark.parametrize("value", ["bipolar", "monopolar"])
def test_the_old_eog_modes_are_refused_saying_what_to_write(value):
    with pytest.raises(ValueError, match="reject_eog = True"):
        check_reject_eog(value)
    assert check_reject_eog(True) is True and check_reject_eog(False) is False


def test_the_eog_noise_threshold_warns_off_the_rate_it_was_set_at(tmp_path, caplog):
    # config.thresh_noise_scalp was set on copies at 512 Hz, and the noisiness rises with the rate
    from seegma.preprocess.data_quality import NOISE_SCALP_SFREQ
    raw = _recording({})
    assert raw.info["sfreq"] == NOISE_SCALP_SFREQ
    with caplog.at_level("WARNING", logger="seegma.preprocess.data_quality"):
        _reject(raw, tmp_path)
    assert "thresh_noise_scalp" not in caplog.text
    caplog.clear()
    faster = raw.copy().resample(1024, verbose="ERROR")
    with caplog.at_level("WARNING", logger="seegma.preprocess.data_quality"):
        _reject(faster, tmp_path)
    assert "was set on recordings at 512 Hz" in caplog.text and "more EOG" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="seegma.preprocess.data_quality"):
        _reject(faster, tmp_path, reject_eog=False)          # no EOG judged: nothing to say
    assert "thresh_noise_scalp" not in caplog.text
