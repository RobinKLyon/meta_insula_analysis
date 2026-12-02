"""Why each channel is bad (functions/channel_quality.py): the table of step03 (*_bad_channels.tsv)
says what the automatic rejection proposed and why (`proposed`, `reason`), and what was decided
(`bad`, 'visual' for a channel marked by eye only); channels.tsv is told it. Called with no cfg.py.
"""
import os

import pandas as pd

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)
os.environ.setdefault("MPLBACKEND", "Agg")

from functions.channel_quality import _note_decision, _note_reasons, bad_channel_reasons  # noqa: E402


def _proposal(tmp_path):
    """The table of the automatic rejection of reject_channels_by_chunk, with its reasons."""
    path = tmp_path / "run_bad_channels.tsv"
    pd.DataFrame({"channel": ["A01", "A02", "A05", "B01"], "type": "seeg",
                  "bad_fraction": [1.0, 0.0, 0.0, 0.5], "bad": [True, False, False, True],
                  "00:00": ["hf noise", "", "", "dead"], "00:05": ["hf noise", "", "", ""]}) \
        .to_csv(path, sep="\t", index=False)
    _note_reasons(str(tmp_path / "run.log"), str(path))
    return path


def _read(path):
    return pd.read_csv(path, sep="\t", index_col="channel", keep_default_na=False)


def test_the_table_says_why_each_channel_is_proposed(tmp_path):
    table = _read(_proposal(tmp_path))
    assert list(table.columns[:5]) == ["type", "bad_fraction", "proposed", "reason", "bad"]
    assert table["reason"].to_dict() == {"A01": "hf noise", "A02": "", "A05": "", "B01": "dead"}
    assert table["proposed"].tolist() == table["bad"].tolist() == [True, False, False, True]


def test_the_table_says_what_the_visual_inspection_decided(tmp_path):
    path = _proposal(tmp_path)
    # the visual inspection kept B01 and marked A02
    _note_decision(str(tmp_path / "run.log"), str(path), ["A01", "A02"])
    table = _read(path)
    assert table["proposed"].tolist() == [True, False, False, True]
    assert table["bad"].tolist() == [True, True, False, False]
    assert table["reason"].to_dict() == {"A01": "hf noise", "A02": "visual", "A05": "", "B01": "dead"}
    # marked again without A02: it is no longer 'visual'
    _note_decision(str(tmp_path / "run.log"), str(path), ["A01"])
    assert _read(path).at["A02", "reason"] == ""


def test_channels_tsv_is_told_why_each_channel_is_bad(tmp_path):
    path = _proposal(tmp_path)
    _note_decision(str(tmp_path / "run.log"), str(path), ["A01", "A02"])
    reasons = bad_channel_reasons(str(tmp_path / "run.log"), str(path), ["A01", "A02"])
    assert reasons == {"A01": "hf noise", "A02": "visual",
                       "B01": "flagged auto (dead), kept after visual inspection"}


def test_without_the_table_no_reason_is_guessed(tmp_path):
    assert bad_channel_reasons(str(tmp_path / "run.log"), str(tmp_path / "none.tsv"), ["A01"]) == {}
