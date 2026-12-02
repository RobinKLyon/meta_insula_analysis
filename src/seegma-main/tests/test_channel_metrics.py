"""seegma.preprocess.data_quality: the correlation of each contact with its shaft neighbours, written in
the table of reject_channels_by_chunk (a bridged pair at ~1, a broken contact near 0), and
save_channel_metrics, the figure of that table contact by contact."""
import os

import numpy as np
import pandas as pd
import pytest

mne = pytest.importorskip("mne")
pytest.importorskip("pyprep")
os.environ.setdefault("MPLBACKEND", "Agg")
from seegma.preprocess.data_quality import (BANDS, METRIC_FIGURES, ChannelSpectra,  # noqa: E402
                                            ChunkRejectConfig, psd_picks,
                                            reject_channels_by_chunk, save_channel_metrics,
                                            shaft_neighbours)

SFREQ = 512
SEC = 120
NAMES = [f"A{i:02d}" for i in range(1, 7)] + [f"B{i:02d}" for i in range(1, 7)]
BRIDGED = ("A03", "A04")
BROKEN = "B04"


def _recording():
    """Twelve contacts on two shafts, 1/f signals each mixing its neighbour's, so that neighbours
    correlate; A03 and A04 bridged (the same signal), B04 white noise of the same RMS."""
    rng = np.random.default_rng(0)
    n = SFREQ * SEC
    freqs = np.fft.rfftfreq(n, 1 / SFREQ)
    shape = np.where(freqs > 0, 1 / np.maximum(freqs, 1), 0)
    own = np.fft.irfft(np.fft.rfft(rng.standard_normal((len(NAMES), n))) * shape, n)
    data = own.copy()
    for k in range(1, len(NAMES)):
        if NAMES[k][0] == NAMES[k - 1][0]:
            data[k] += data[k - 1]
    data[NAMES.index(BRIDGED[1])] = data[NAMES.index(BRIDGED[0])] + 1e-3 * own[0]
    data[NAMES.index(BROKEN)] = rng.standard_normal(n)
    data = data / data.std(axis=1, keepdims=True) * 30e-6
    return mne.io.RawArray(data, mne.create_info(NAMES, SFREQ, "seeg"), verbose="ERROR")


def _table(tmp_path):
    config = ChunkRejectConfig.from_settings({"line_freq": 50, "thresh_noise_ratio": 3,
                                              "thresh_dead_ratio": 0.1, "bad_chunk_fraction": 0.2,
                                              "bad_chunk_sec": 60})
    path = tmp_path / "auto.tsv"
    raw = _recording()
    reject_channels_by_chunk(raw, config, str(path), psd=ChannelSpectra(SFREQ, raw.n_times),
                             psd_picks=psd_picks(raw))
    return pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)


def test_the_table_holds_the_shape_of_the_mean_spectrum(tmp_path):
    table = _table(tmp_path)
    shares = table[[f"rel_{band}" for band, _, _ in BANDS]].astype(float)
    assert ((shares.sum(axis=1) > 0.99) & (shares.sum(axis=1) < 1.01)).all()
    distance = table["psd_distance_db"].astype(float)
    # B04, white noise, is the one whose spectrum differs from the others (1/f)
    assert distance.idxmax() == BROKEN and distance[BROKEN] > 3 * distance.drop(BROKEN).max()
    assert table.at[BROKEN, "psd_slope"] > -0.5 > table.drop(BROKEN)["psd_slope"].astype(float).max()


def test_shaft_neighbours_pairs_consecutive_contacts_of_one_shaft():
    assert shaft_neighbours(["A1", "A2", "A4", "B1", "B2", "EKG"]) == [(0, 1), (3, 4)]


def test_neighbour_correlation_shows_the_bridged_and_the_broken_contacts(tmp_path):
    corr = _table(tmp_path)["corr_neighbour"].astype(float)
    assert corr[list(BRIDGED)].min() > 0.99
    assert corr[BROKEN] < 0.2
    others = corr.drop([*BRIDGED, BROKEN, "B03", "B05"])   # B03 / B05 have B04 as one neighbour
    assert others.between(0.3, 0.99).all(), others


@pytest.mark.parametrize("kind", METRIC_FIGURES)
def test_save_channel_metrics_writes_each_figure(tmp_path, kind):
    table = _table(tmp_path)
    table.insert(3, "reason", ["hf noise" if ch == BROKEN else "" for ch in table.index])
    table.loc[BROKEN, "bad"] = True
    path = tmp_path / f"{kind}.png"
    save_channel_metrics(table, str(path), {"noise_x_median": (3, "thresh_noise_ratio")}, kind)
    assert path.stat().st_size > 0


def test_a_contact_too_loud_at_every_frequency_is_rejected_only_when_asked():
    # pyprep's noisiness is a ratio of high to low frequencies: a contact louder at every frequency
    # has the noisiness of the others. On 22 recordings of meta_rdk no contact reached 5 times the
    # median amplitude, the loudest kept being at 4.4: the default of the pipeline is 10
    raw = _recording()
    data = raw.get_data()
    data[NAMES.index("A06")] *= 30.0
    data[NAMES.index("B01")] *= 4.0                    # as loud as the loudest good contact seen
    loud = mne.io.RawArray(data, raw.info, verbose="ERROR")
    settings = {"line_freq": 50, "thresh_noise_ratio": 3, "thresh_dead_ratio": 0.1,
                "bad_chunk_fraction": 0.2, "bad_chunk_sec": 60}
    assert "A06" not in reject_channels_by_chunk(loud, ChunkRejectConfig.from_settings(settings))
    bads = reject_channels_by_chunk(loud, ChunkRejectConfig.from_settings({**settings, "thresh_loud_ratio": 10}))
    assert "A06" in bads and "B01" not in bads


def test_the_reason_of_a_loud_contact_is_written(tmp_path):
    raw = _recording()
    data = raw.get_data()
    data[NAMES.index("A06")] *= 30.0
    config = ChunkRejectConfig.from_settings({"line_freq": 50, "thresh_noise_ratio": 3, "thresh_dead_ratio": 0.1,
                                              "thresh_loud_ratio": 10, "bad_chunk_fraction": 0.2,
                                              "bad_chunk_sec": 60})
    path = tmp_path / "auto.tsv"
    reject_channels_by_chunk(mne.io.RawArray(data, raw.info, verbose="ERROR"), config, str(path))
    table = pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)
    assert str(table.at["A06", "bad"]) == "True" and float(table.at["A06", "amp_x_median"]) > 10
    chunks = [c for c in table.columns if ":" in c]
    assert set(table.loc["A06", chunks]) == {"loud"}


# the sines of the tests of the line noise (uV), on the ~30 uV contacts of _recording: a 100 Hz harmonic
# that makes the noisiness 5 times the median when not notched; line noise at ~13000 times the median
# line ratio (a broken contact of AudioWake) and at ~300 (above the healthy contacts of sub-08)
HARMONIC_UV = 15.0
LINE_BROKEN_UV = 100.0
LINE_HEALTHY_UV = 15.0


def _with_sine(raw, amplitudes, freq):
    """`raw` with a sine of `freq` Hz added to some contacts ({name: amplitude in V})."""
    data = raw.get_data()
    t = np.arange(raw.n_times) / SFREQ
    for name, amplitude in amplitudes.items():
        data[NAMES.index(name)] += amplitude * np.sin(2 * np.pi * freq * t)
    return mne.io.RawArray(data, raw.info, verbose="ERROR")


def test_a_line_harmonic_does_not_make_a_healthy_contact_noisy(tmp_path):
    # sleep_Grenoble sub-08: a 100 Hz harmonic, against a signal quiet above 100 Hz, made 18 healthy
    # contacts 3 times the median noisiness; the line notched first leaves them as the others
    from seegma.preprocess.data_quality import _contact_noise
    raw = _recording()
    data = raw.get_data()
    data[NAMES.index("B04")] = data[NAMES.index("B03")]   # no broken contact here
    raw = mne.io.RawArray(data, raw.info, verbose="ERROR")
    raw = _with_sine(raw, {"A02": HARMONIC_UV * 1e-6}, 100.0)
    chunk = raw.get_data(stop=60 * SFREQ)
    _, _, unnotched = _contact_noise(chunk.copy(), SFREQ, 1e9)    # no harmonic below Nyquist
    assert unnotched[NAMES.index("A02")] >= 3 * np.median(unnotched)   # rejected without the notch
    config = ChunkRejectConfig.from_settings({"line_freq": 50, "thresh_noise_ratio": 3, "thresh_dead_ratio": 0.1,
                                              "bad_chunk_fraction": 0.2, "bad_chunk_sec": 60})
    path = tmp_path / "auto.tsv"
    assert reject_channels_by_chunk(raw, config, str(path)) == []
    table = pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)
    assert float(table.at["A02", "noise_x_median"]) < 1.5


def test_a_contact_far_above_the_others_in_line_noise_is_rejected_only_when_asked(tmp_path):
    # AudioWake: broken contacts at 3300 to 63000 times the median line ratio, nothing else wrong with
    # them once the line is notched out of the noisiness; healthy ones of sub-08 up to 205
    raw = _with_sine(_recording(), {"A06": LINE_BROKEN_UV * 1e-6, "B01": LINE_HEALTHY_UV * 1e-6}, 50.0)
    settings = {"line_freq": 50, "thresh_noise_ratio": 3, "thresh_dead_ratio": 0.1,
                "bad_chunk_fraction": 0.2, "bad_chunk_sec": 60}
    assert "A06" not in reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings(settings))
    path = tmp_path / "auto.tsv"
    bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings({**settings, "thresh_line_ratio": 1000}),
                                    str(path))
    assert sorted(bads) == ["A06", BROKEN]                 # B04, white noise, for its hf noise
    table = pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)
    assert 50 < float(table.at["B01", "line_x_median"]) < 1000 < float(table.at["A06", "line_x_median"])
    chunks = [c for c in table.columns if ":" in c]
    assert set(table.loc["A06", chunks]) == {"line noise"}


def _grid_and_leads():
    """A grid of ten contacts at ~400 uV and a lead of four at ~20 uV, as in one recording of an ECoG
    patient; the grid's G05 is a dead input."""
    raw = _recording()
    rng = np.random.default_rng(1)
    names = [f"G{i:02d}" for i in range(1, 11)] + ["A01", "A02", "A03", "A04"]
    n = raw.n_times
    freqs = np.fft.rfftfreq(n, 1 / SFREQ)
    shape = np.where(freqs > 0, 1 / np.maximum(freqs, 1), 0)
    data = np.fft.irfft(np.fft.rfft(rng.standard_normal((len(names), n))) * shape, n)
    data = data / data.std(axis=1, keepdims=True) * np.array([400e-6] * 10 + [20e-6] * 4)[:, None]
    data[names.index("G05")] = rng.standard_normal(n) * 0.5e-6
    return mne.io.RawArray(data, mne.create_info(names, SFREQ, ["ecog"] * 10 + ["seeg"] * 4), verbose="ERROR")


GRID_SETTINGS = {"line_freq": 50, "thresh_noise_ratio": 3, "thresh_dead_ratio": 0.1, "thresh_loud_ratio": 10,
                 "bad_chunk_fraction": 0.2, "bad_chunk_sec": 60}


def test_the_grid_and_the_leads_are_each_judged_against_the_median_of_their_own_type(tmp_path):
    raw = _grid_and_leads()
    path = tmp_path / "auto.tsv"
    bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings(GRID_SETTINGS), str(path))
    # the dead grid contact, and nothing else: against one median over the fourteen contacts the four leads
    # (20 uV against 400) would all be dead
    assert bads == ["G05"]
    table = pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)
    assert set(table["type"]) == {"ecog", "seeg"}
    assert table.loc[table["type"] == "seeg", "amp_x_median"].astype(float).between(0.5, 2).all()


def test_a_recording_with_nothing_to_judge_says_what_it_holds(caplog):
    raw = _grid_and_leads()
    raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})
    with caplog.at_level("WARNING", logger="seegma.preprocess.data_quality"):
        bads = reject_channels_by_chunk(raw, ChunkRejectConfig.from_settings(GRID_SETTINGS))
    assert bads == []
    assert "Nothing to judge" in caplog.text and "'eeg': 14" in caplog.text and "ecog_electrodes" in caplog.text


def test_the_spectra_of_several_runs_add_up_to_those_of_the_whole_session(tmp_path):
    # the spectra kept per run (sums and weights) combine exactly into those of one ChannelSpectra
    # fed with every run, a channel missing from a run weighing by the runs it is in
    from seegma.preprocess.data_quality import save_session_psd

    rng = np.random.default_rng(1)
    runs = [rng.standard_normal((3, SFREQ * 40)), rng.standard_normal((3, SFREQ * 25))]
    names = [["A01", "A02", "B01"], ["A01", "A02", "B02"]]
    whole = ChannelSpectra(SFREQ, 10 ** 9)
    paths = []
    for k, (data, chans) in enumerate(zip(runs, names)):
        own = ChannelSpectra(SFREQ, data.shape[1])
        own.add(chans, data)
        whole.add(chans, data)
        paths.append(str(tmp_path / f"run-{k}.npz"))
        own.save(paths[-1], chans, ["seeg"] * 3)
    spectra, types = ChannelSpectra.combine(paths)
    assert sorted(types) == ["A01", "A02", "B01", "B02"]
    every = ["A01", "A02", "B01", "B02"]
    assert np.allclose(spectra.get(every)[1], whole.get(every)[1], rtol=1e-12)
    figure = tmp_path / "session.png"
    assert save_session_psd(paths, ["B02"], str(figure)) and figure.is_file()


def test_spectra_at_other_frequencies_are_not_added(tmp_path):
    paths = []
    for k, sfreq in enumerate((SFREQ, 2 * SFREQ)):
        spectra = ChannelSpectra(sfreq, sfreq * 20)
        spectra.add(["A01"], np.random.default_rng(k).standard_normal((1, sfreq * 20)))
        paths.append(str(tmp_path / f"run-{k}.npz"))
        spectra.save(paths[-1], ["A01"], ["seeg"])
    with pytest.raises(ValueError, match="other frequencies"):
        ChannelSpectra.combine(paths)
