"""seegma.report: one HTML file per analysis, its figures static (matplotlib, embedded) or
interactive (plotly) - the same sections either way."""
import numpy as np
import pandas as pd
import pytest

from support import require

require("matplotlib")
from seegma.report import Report, subject_means   # noqa: E402

HAS_PLOTLY = Report.__module__ and __import__("importlib").util.find_spec("plotly") is not None


def _cluster():
    rng = np.random.default_rng(0)
    times = np.linspace(-0.2, 0.8, 101)
    tmap = rng.normal(0, 1, (4, 101))
    tmap[1, 40:70] += 5
    p_map = np.where(np.abs(tmap) > 4, 0.01, 0.6)
    res = {"tmap": tmap, "p_fwe_map": p_map, "p_fwe": p_map.min(axis=1),
           "p_fwe_time": np.array([0.5, 0.01, 0.7, 0.3]), "significant": p_map.min(axis=1) <= 0.05}
    return res, times, ["A1-A2", "A2-A3", "A3-A4", "A4-A5"]


def _group():
    rng = np.random.default_rng(1)
    rows = []
    for s in "abcdef":
        for roi, shift in (("insula", 1.5), ("shaft-B", 0.0)):
            for k in range(3):
                rows.append({"subject": s, "roi": roi, "channel": f"{roi}{k}",
                             "effect": shift + rng.normal(0, 1)})
    df = pd.DataFrame(rows)
    table = pd.DataFrame({"roi": ["insula", "shaft-B"], "n_subjects": [6, 6], "n_channels": [18, 18],
                          "estimate_signflip": [1.4, 0.1], "p_signflip": [0.03, 0.8],
                          "p_fdr": [0.06, 0.8], "p_fwe": [0.04, 0.9], "significant": [True, False]})
    return df, table


def test_subject_means_average_each_subjects_channels_weighted_when_asked():
    df = pd.DataFrame({"subject": list("aabb"), "roi": ["x"] * 4, "effect": [1., 3., 2., 2.], "w": [3., 1., 1., 1.]})
    assert subject_means(df)["mean"].tolist() == [2.0, 2.0]
    assert subject_means(df, weights="w")["mean"].tolist() == [1.5, 2.0]


def test_the_channel_table_of_a_cluster_test():
    res, times, names = _cluster()
    table = Report.channels(res, names, times)
    assert table["channel"].tolist() == names
    assert table["significant"].tolist() == [False, True, False, False]
    assert 0.2 <= table.loc[1, "peak_time"] <= 0.5 and table.loc[1, "peak"] > 4


@pytest.mark.parametrize("interactive", [False, pytest.param(True, marks=pytest.mark.skipif(
    not HAS_PLOTLY, reason="plotly is not installed"))])
def test_a_report_holds_every_section_and_is_one_file(tmp_path, interactive):
    res, times, names = _cluster()
    df, table = _group()
    report = Report("Detected against missed", interactive=interactive)
    report.add_text("200 permutations, seed 0, adjacency by shaft", "Choices")
    report.add_cluster(res, times, names, "patient 0")
    report.add_group(table, "Across patients", df=df)
    report.add_table(pd.DataFrame({"n": [3, 4], "floor": [0.25, 0.125]}), "Floors")
    path = report.save(tmp_path / "report.html")
    text = open(path, encoding="utf-8").read()
    # the sections, and the cards under them without the section's prefix
    for piece in ("Detected against missed", "200 permutations", ">patient 0</h2>",
                  "<h3>channels x time</h3>", "<h3>channels</h3>", ">Across patients</h2>",
                  "<h3>regions</h3>", "<h3>subjects</h3>", "A2-A3", "insula", "0.125"):
        assert piece in text, piece
    assert text.count('<tr class=bold>') == 2                      # A2-A3 and the insula
    assert "<svg" in text and "sEEGma" in text                      # the wordmark
    assert text.count('type="range"') == (0 if interactive else 1)  # the slider over the channels
    assert ("Plotly.newPlot" in text) == interactive
    if interactive:
        assert text.count("window.PlotlyConfig") == 1          # plotly's code included once


def test_without_plotly_the_report_is_static_and_asking_for_it_says_so(monkeypatch):
    import seegma.report as module
    monkeypatch.setattr(module, "_plotly_available", lambda: False)
    assert Report("x").interactive is False
    with pytest.raises(ImportError, match="plotly"):
        Report("x", interactive=True)


def test_the_glass_brain_section_needs_nilearn(tmp_path):
    pytest.importorskip("nilearn")
    rng = np.random.default_rng(2)
    coords = rng.uniform(-60, 60, (6, 3))
    report = Report("brain", interactive=False)
    report.add_brain(coords, rng.normal(size=6), "t on the brain", significant=np.array([1, 0, 0, 1, 0, 0], bool))
    assert "t on the brain" in open(report.save(tmp_path / "b.html"), encoding="utf-8").read()
