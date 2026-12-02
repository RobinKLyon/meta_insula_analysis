"""What the pipeline keeps of a recording's channels (functions/channels.py) and how the electrode
names left to decide are handled (functions/electrode_matching.py), called with a ChannelRules and no
cfg.py.
"""
import os

import pandas as pd
import pytest

from support import PIPELINE_PACKAGES, require

require(*PIPELINE_PACKAGES)
os.environ.setdefault("MPLBACKEND", "Agg")

from functions.channels import ChannelRules, classify_channels  # noqa: E402
from functions.electrode_matching import names_table_path, read_names_table  # noqa: E402


def _names(tmp_path, anat_path):
    """The table of the electrode names of the subject, in its folder of dest_dir - named by its
    number, never after the anatomy file (`anat_path`, which may hold the CHU_ID)."""
    return names_table_path(str(tmp_path / "out" / "sub-01"), "sub-01")


RULES = ChannelRules(naming="plain", declared={"eog": "EOG*"},
                     stim_chans={"MKR": {"channel": ["MKR"], "event_value": 1}})


def test_what_is_kept_follows_the_rules(tmp_path):
    log = str(tmp_path / "run.log")
    channels = ["A01", "A02", "A03", "A04", "A30", "B01", "EOG1", "MKR", "C200"]
    types, to_drop = classify_channels(log, channels, RULES, contacts=["A01", "A02", "A03", "B01"])
    # A04 and A30 are on electrode A but not in the anatomy; C200 is filler
    assert types == {"A01": "seeg", "A02": "seeg", "A03": "seeg", "B01": "seeg",
                     "EOG1": "eog", "MKR": "stim"}
    assert to_drop == ["A04", "A30", "C200"]


def test_the_contacts_of_a_grid_are_typed_ecog_and_the_others_seeg(tmp_path):
    log = str(tmp_path / "run.log")
    rules = ChannelRules(naming="plain", declared={"eog": "EOG*"}, ecog_electrodes=("ga", "GB"))
    channels = ["ga01", "ga02", "gb01", "A01", "A02", "EOG1", "C200"]
    types, to_drop = classify_channels(log, channels, rules, contacts=["ga01", "ga02", "gb01", "A01", "A02"])
    assert types == {"ga01": "ecog", "ga02": "ecog", "gb01": "ecog", "A01": "seeg", "A02": "seeg", "EOG1": "eog"}
    assert to_drop == ["C200"]
    # in the copy of step03 / step04 too, where there is no anatomy to ask
    from functions.channels import get_channel_types
    assert list(get_channel_types(log, ["ga01", "A01", "EOG1"], rules)) == ["ecog", "seeg", "eog"]


def test_a_grid_is_a_contact_of_the_anatomy_file_not_a_declared_channel(tmp_path):
    # step01 renames a declared channel by cutting its reference only, a contact by normalising it
    # (ga1 -> ga01): the grid is the second
    from functions.cleaning import get_aux_channels

    anat = tmp_path / "anat.csv"
    pd.DataFrame({"Contact": ["ga01", "ga02", "A01"], "MNI": ["[0, 0, 0]"] * 3}).to_csv(anat, index=False)
    rules = ChannelRules(naming="plain", declared={"eog": "EOG*"}, ecog_electrodes=("ga",))
    _aux, declared, _renames, types = get_aux_channels(str(tmp_path / "run.log"), ["ga01", "ga02", "A01", "EOG1"],
                                                       rules, str(anat), _names(tmp_path, str(anat)))
    assert types["ga01"] == "ecog" and declared == ["EOG1"]


def test_a_declared_channel_is_typed_alike_in_the_source_and_in_the_copy(tmp_path):
    # declared with its reference, as the montage writes it: the copy names it MG (step01 cuts the
    # reference of a declared channel), and step03/04 must still find it declared
    from seegma.naming import rename_channels

    from functions.channels import get_channel_types

    log = str(tmp_path / "run.log")
    rules = ChannelRules(naming="grenoble", declared={"emg": ["MG-G2"]})
    source = ["MG-G2", "o'1-G2"]
    types, to_drop = classify_channels(log, source, rules, contacts=["op01"])
    assert types == {"MG-G2": "emg", "o'1-G2": "seeg"} and to_drop == []
    copy = rename_channels({"ch_names": source}, "grenoble", declared=["MG-G2"])["ch_names"]
    assert copy == ["MG", "op01"]
    assert list(get_channel_types(log, copy, rules)) == ["emg", "seeg"]


def test_a_contact_without_coordinates_stops_the_step(tmp_path):
    anat_path = str(tmp_path / "sub-x_anat.csv")
    names = _names(tmp_path, anat_path)
    pd.DataFrame({"Contact": ["A1", "A2", "A3"],
                  "MNI": ["[10, 20, 30]", "", "[12, 20, 30]"]}).to_csv(anat_path, index=False)
    with pytest.raises(ValueError, match=r"no MNI coordinates.*\['A2'\]"):
        classify_channels(str(tmp_path / "run.log"), ["A1", "A2", "A3"], RULES, anat_path=anat_path,
                          names_table=names)


def test_an_electrode_named_differently_stops_the_step_in_file_mode(tmp_path):
    subject = tmp_path / "data" / "sub-x"
    subject.mkdir(parents=True)
    anat_path = str(subject / "sub-x_anat.csv")
    names = _names(tmp_path, anat_path)
    pd.DataFrame({"Contact": ["LAI1", "LAI2", "B1"],
                  "MNI": ["[10, 20, 30]", "[12, 20, 30]", "[-30, 0, 10]"]}).to_csv(anat_path, index=False)
    run_dir = tmp_path / "deriv" / "sub-01" / "ses-01"
    run_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="LAIN -> LAI"):
        classify_channels(str(run_dir / "run.log"), ["LAIN1", "LAIN2", "B1"], RULES, anat_path=anat_path,
                          names_table=names)
    table = read_names_table(names)
    # in the subject's folder of dest_dir: the anatomy's folder, which other studies may read, untouched
    assert os.path.isfile(tmp_path / "out" / "sub-01" / "sub-01_electrode_names.csv")
    assert os.listdir(subject) == ["sub-x_anat.csv"]
    assert table[["recording", "anatomy", "validated"]].values.tolist() == [["LAIN", "LAI", ""]]
    assert (tmp_path / "deriv" / "sub-01" / "sub-01_electrode_names.png").is_file()


def test_leads_numbered_by_hundreds_are_proposed_one_by_one(tmp_path):
    # P20's export: four leads under one prefix, L101-L115 ... L401-L415, which the recording names
    # l1_1 ... l4_12. Each lead is an electrode of its own (L1xx), proposed for l1_, to be validated
    subject = tmp_path / "data" / "sub-x"
    subject.mkdir(parents=True)
    anat_path = str(subject / "sub-x_anat.csv")
    names = _names(tmp_path, anat_path)
    contacts = [f"L{lead}{n:02d}" for lead in (1, 2) for n in (1, 2, 3)]
    pd.DataFrame({"Contact": contacts, "MNI": [f"[{i}, 0, 0]" for i in range(6)]}).to_csv(anat_path,
                                                                                       index=False)
    recording = [f"l{lead}_{n}" for lead in (1, 2) for n in (1, 2, 3)]
    run_dir = tmp_path / "deriv" / "sub-01" / "ses-01"
    run_dir.mkdir(parents=True)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    with pytest.raises(ValueError, match=r"L1_ -> L1xx \(3 / 3 contacts\); L2_ -> L2xx"):
        classify_channels(str(run_dir / "run.log"), recording, rules, anat_path=anat_path, names_table=names)

    table = read_names_table(names)
    assert table[["recording", "anatomy", "paired_by", "validated"]].values.tolist() == \
        [["L1_", "L1xx", "proposal", ""], ["L2_", "L2xx", "proposal", ""]]
    table["validated"] = "yes"
    table.to_csv(names, index=False)
    types, to_drop, renames = classify_channels(str(run_dir / "run.log"), recording, rules,
                                                anat_path=anat_path, names_table=names, with_renames=True)
    assert types == {ch: "seeg" for ch in recording} and to_drop == []
    # written under the anatomy's name, the hundreds of the lead given back
    assert renames == dict(zip(recording, contacts))


def _subject(tmp_path, contacts):
    """An anatomy file of these contacts, and the folder of a run's log."""
    subject = tmp_path / "data" / "sub-x"
    subject.mkdir(parents=True)
    anat_path = str(subject / "sub-x_anat.csv")
    pd.DataFrame({"Contact": contacts,
                  "MNI": [f"[{i}, 0, 0]" for i in range(len(contacts))]}).to_csv(anat_path, index=False)
    run_dir = tmp_path / "deriv" / "sub-01" / "ses-01"
    run_dir.mkdir(parents=True)
    return anat_path, str(run_dir / "run.log")


def test_a_pair_marked_ignored_is_refused_and_neither_electrode_comes_back(tmp_path):
    # ans904: the recording's LPCG (10 contacts) and LPOF (10) face lpostcg (12) and lpostofc (16).
    # Refusing them alone proposes the crossed pairs, and four more rows to ignore; `ignored` on the
    # pair refuses it and drops both electrodes at once
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    def contacts(name, n, x):
        return [(f"{name}{k}", f"[{x}, {k}, 0]") for k in range(1, n + 1)]

    rows = contacts("lpostcg", 12, 10) + contacts("lpostofc", 16, 20) + contacts("B", 3, 30)
    anat_path, log = _subject(tmp_path, [c for c, _ in rows])
    names = _names(tmp_path, anat_path)
    pd.DataFrame({"Contact": [c for c, _ in rows], "MNI": [m for _, m in rows]}).to_csv(anat_path, index=False)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    channels = [f"{e}{k}" for e, n in (("LPCG", 10), ("LPOF", 10), ("B", 3)) for k in range(1, n + 1)]
    with pytest.raises(NamesToDecide, match=r"LPCG -> LPOSTCG \(10 / 12 contacts\)"):
        decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)
    table = read_names_table(names)
    table.loc[table["recording"] != "", "validated"] = "ignored"
    table.to_csv(names, index=False)
    decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)  # one pass: nothing left to decide
    table = read_names_table(names)
    assert sorted(table.loc[table["validated"] == "ignored", "recording"] + table.loc[
        table["validated"] == "ignored", "anatomy"]) == ["LPCG", "LPOF", "LPOSTCG", "LPOSTOFC"]
    assert set(table.loc[(table["recording"] != "") & (table["anatomy"] != ""), "validated"]) == {"no"}


def test_an_electrode_spelled_otherwise_by_each_recording_takes_the_anatomy_name(tmp_path):
    # VERA writes 'LTP-Occ'; the evening recording LTP, the morning one LTP_OCC; the morning one
    # also has an event channel of its own. Decided together, in one table
    from seegma.naming import rename_channels

    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, log = _subject(tmp_path, ["LTP-Occ1", "LTP-Occ2", "LTP-Occ3", "B1", "B2"])
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    recordings = {"evening": ["LTP1", "LTP2", "LTP3", "B1", "B2"],
                  "morning": ["LTP_OCC1", "LTP_OCC2", "LTP_OCC3", "B1", "B2", "PHOTIC"]}
    with pytest.raises(NamesToDecide, match=r"LTP_OCC -> LTPOCC \(3 / 3 contacts\); LTP -> LTPOCC.*PHOTIC"):
        decide_electrode_names(log, recordings, anat_path, names, rules)
    table = read_names_table(names)
    assert table[["recording", "anatomy", "recordings"]].values.tolist() == \
        [["LTP_OCC", "LTPOCC", "morning"], ["LTP", "LTPOCC", "evening"], ["PHOTIC", "", "morning"]]
    table["validated"] = ["yes", "yes", "ignored"]
    table.to_csv(names, index=False)
    decide_electrode_names(log, recordings, anat_path, names, rules)          # nothing left to decide

    copies = {}
    for label, channels in recordings.items():
        types, to_drop, renames = classify_channels(log, channels, rules, anat_path=anat_path,
                                                    names_table=names, decide_names=False, with_renames=True)
        kept = [ch for ch in channels if ch not in to_drop]
        copies[label] = rename_channels({"ch_names": kept}, "plain", renames=renames)["ch_names"]
        # step04, on the copy: its names are the anatomy's
        classify_channels(log, copies[label], rules, anat_path=anat_path,
                          names_table=names, decide_names=False, renamed=True)
    assert copies["evening"] == copies["morning"] == ["LTPOcc01", "LTPOcc02", "LTPOcc03", "B01", "B02"]


def test_a_copy_written_with_the_recording_names_stops_step04(tmp_path):
    anat_path, log = _subject(tmp_path, ["LAI1", "LAI2"])
    names = _names(tmp_path, anat_path)
    os.makedirs(os.path.dirname(names))
    pd.DataFrame({"recording": ["LAIN"], "anatomy": ["LAI"], "validated": ["yes"]}).to_csv(names, index=False)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    with pytest.raises(ValueError, match=r"other names.*\['LAIN'\]|\['LAIN'\].*other names"):
        classify_channels(log, ["LAIN01", "LAIN02"], rules, anat_path=anat_path,
                          names_table=names, decide_names=False, renamed=True)


def test_names_decided_once_a_copy_exists_are_not_reopened(tmp_path):
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, log = _subject(tmp_path, ["A1", "A2"])
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    with pytest.raises(NamesToDecide, match="first EDF copies"):
        decide_electrode_names(log, {"run 2": ["A1", "A2", "PHOTIC"]}, anat_path, names, rules, locked=True)
    assert not os.path.isfile(names)


def test_a_hyphen_in_an_anatomy_electrode_name_is_a_contact_not_a_pair(tmp_path):
    # VERA's LTP-Occ1 is a contact; IntrAnat's B01-B02 a pair of two contacts listed in the file
    from functions.anatomy import load_anat_table

    anat_path, log = _subject(tmp_path, ["LTP-Occ1", "LTP-Occ2", "B01", "B02", "B01-B02"])
    assert list(load_anat_table(log, anat_path)["Contact"]) == ["LTPOcc1", "LTPOcc2", "B01", "B02"]


def test_the_runs_of_a_session_must_keep_the_same_channels():
    import numpy as np

    from functions.cleaning import kept_channels, session_channel_differences

    def recording(names, sfreq=512.0):
        return {"ch_names": names, "ch_indices": np.arange(len(names)),
                "header": {"unit_per_ch": ["uV"] * len(names), "sfreq_per_ch": np.full(len(names), sfreq)}}

    def kept(names, sfreq=512.0, down_freq=None, to_drop=()):
        types = {n: "stim" if n == "MKR" else "eog" if n.startswith("EOG") else "seeg"
                 for n in names if n not in to_drop}
        return kept_channels(recording(names, sfreq), to_drop, [n for n, t in types.items() if t != "seeg"],
                             {}, types, "plain", down_freq)

    night = ["A01", "A02", "EOG1"]
    # what a run holds but does not keep (the PATIENT EVENT of one file) plays no part
    assert session_channel_differences({"01": kept(night + ["EVT"], to_drop=["EVT"]),
                                        "02": kept(night)}) == ([], [])
    # a stimulus channel in one run only: a warning
    errors, warnings = session_channel_differences({"01": kept(night + ["MKR"]), "02": kept(night)})
    assert errors == [] and "MKR" in warnings[0]
    # a contact missing from a run: an error, the runs that lack it named
    errors, _ = session_channel_differences({"01": kept(night), "02": kept(["A01", "EOG1"])})
    assert errors == ["seeg channel(s) ['A02']: in run(s) ['01'], not in ['02']"]
    # recorded at two rates, written at the same one (down_freq): the copies agree
    assert session_channel_differences({"01": kept(night, 1024.0, 256),
                                        "02": kept(night, 512.0, 256)}) == ([], [])
    errors, _ = session_channel_differences({"01": kept(night, 1024.0), "02": kept(night, 512.0)})
    assert errors == ["the runs are not at the same rate (Hz): {'01': 1024, '02': 512}"]


def _spy_on_the_figure(monkeypatch):
    """The calls of ask_all (the figure of the names), which still draws and saves as it does."""
    import functions.electrode_matching as matching
    calls = []
    real = matching.ask_all

    def ask_all(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(matching, "ask_all", ask_all)
    return calls


def test_no_on_an_electrode_of_one_file_only_is_read_as_ignored(tmp_path, monkeypatch):
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, log = _subject(tmp_path, ["LAI1", "LAI2", "B1"])
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    channels = ["LAIN1", "LAIN2", "B1", "ZZ1", "ZZ2", "ZZ3"]
    _spy_on_the_figure(monkeypatch)
    with pytest.raises(NamesToDecide, match="ZZ"):
        decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)
    table = read_names_table(names)
    table.loc[table["recording"] == "LAIN", "validated"] = "yes"
    table.loc[table["recording"] == "ZZ", "validated"] = "no"          # not "ignored", as the message says
    table.to_csv(names, index=False)
    decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)  # nothing is left to decide
    table = read_names_table(names).set_index("recording")
    assert table.loc["ZZ", "validated"] == "ignored" and table.loc["LAIN", "validated"] == "yes"


def test_the_figure_of_file_mode_shows_the_pairs_once_decided(tmp_path, monkeypatch):
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, log = _subject(tmp_path, ["LAI1", "LAI2", "B1"])
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    channels = ["LAIN1", "LAIN2", "B1"]
    figure = tmp_path / "deriv" / "sub-01" / "sub-01_electrode_names.png"
    calls = _spy_on_the_figure(monkeypatch)
    with pytest.raises(NamesToDecide):
        decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)
    assert figure.is_file() and not len(calls[-1]["decided"])            # drawn to be decided, no window
    table = read_names_table(names)
    table["validated"] = "yes"
    table.to_csv(names, index=False)
    before = figure.stat().st_mtime
    os.utime(figure, (before - 10, before - 10))                         # the table is edited after it
    decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)
    assert calls[-1]["show"] is False and calls[-1]["decided"]["validated"].tolist() == ["yes"]
    assert figure.stat().st_mtime > before - 5                           # drawn again, as the record
    n_calls = len(calls)
    decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)    # and left alone once it is
    assert len(calls) == n_calls


def test_an_electrode_with_the_same_name_and_more_contacts_recorded_is_said(tmp_path, monkeypatch):
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import _overview_lines

    anat_path, log = _subject(tmp_path, ["F1", "F2", "F3", "B1", "B2"])
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    channels = [f"F{k}" for k in range(1, 8)] + ["B1", "B2"]
    calls = _spy_on_the_figure(monkeypatch)
    decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)
    text = open(log).read()
    assert "F (7 contacts in the recording, 3 in the anatomy)" in text and "B (" not in text.split("Electrodes with more")[1].split("(see")[0]
    lines = [text for text, *_ in _overview_lines(calls[-1]["overview"])]
    assert "SAME NAME, MORE CONTACTS RECORDED (1)" in lines and "  F 7/3" in lines
    assert any("B 2/2" in text for text in lines)                           # B is a plain match


def _plan_and_vera(tmp_path, shift=0, offset=0.0):
    """ans906's case: the anatomy (sEEGma's localisation) names the leads after the surgical plan,
    LPI-STN, RSTG-PUL and M; VERA's table and the recording call two of them STN and PUL - and PUL is
    the plan's M, not RSTG-PUL, which is not recorded. VERA numbers its contacts `shift` lower, and
    places them `offset` mm away."""
    def lead(x):
        return [[x, 3.5 * k, 10.0] for k in range(1, 7)]
    same = {name: lead(x) for name, x in (("LA", -40), ("LB", -60), ("LC", 60))}   # named alike in all three
    plan = {"LPI-STN": lead(-12), "RSTG-PUL": lead(40), "M": lead(15)} | same
    vera = {"STN": lead(-12), "PUL": lead(15)} | same
    subject = tmp_path / "data" / "sub-x"
    subject.mkdir(parents=True)
    anat_path, vera_path = str(subject / "sub-x_anat.csv"), str(subject / "sub-x_vera.csv")
    fmt = "[{:.2f}, {:.2f}, {:.2f}]".format
    pd.DataFrame([{"Contact": f"{e}{k}", "MNI": fmt(x + 1.5, y - 2, z + 3), "T1pre Scanner Based": fmt(x, y, z)}
                  for e, pts in plan.items() for k, (x, y, z) in enumerate(pts, 1)]).to_csv(anat_path, index=False)
    pd.DataFrame([{"Contact": f"{e}{k - shift}", "MRI": fmt(x + 0.17 + offset, y, z)}
                  for e, pts in vera.items() for k, (x, y, z) in enumerate(pts, 1)]).to_csv(vera_path, index=False)
    run_dir = tmp_path / "deriv" / "sub-01" / "ses-01"
    run_dir.mkdir(parents=True)
    channels = [f"{e}{k}" for e in vera for k in range(1, 7)]
    return anat_path, vera_path, str(run_dir / "run.log"), channels


def test_electrodes_named_otherwise_are_paired_by_the_positions_of_their_contacts(tmp_path):
    from seegma.naming import rename_channels

    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, vera_path, log, channels = _plan_and_vera(tmp_path)
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    with pytest.raises(NamesToDecide, match=r"PUL -> M \(6 / 6 contacts\)"):
        decide_electrode_names(log, {"rec": channels}, anat_path, names, rules, recording_anat=vera_path)
    table = read_names_table(names)
    assert table[["recording", "anatomy", "paired_by", "positions"]].values.tolist() == \
        [["PUL", "M", "position", "6/6 at 0.17 mm"], ["STN", "LPISTN", "position", "6/6 at 0.17 mm"],
         ["", "RSTGPUL", "", ""]]
    table["validated"] = ["yes", "yes", "ignored"]
    table.to_csv(names, index=False)
    decide_electrode_names(log, {"rec": channels}, anat_path, names, rules, recording_anat=vera_path)
    _types, to_drop, renames = classify_channels(log, channels, rules, anat_path=anat_path, names_table=names,
                                                 decide_names=False, with_renames=True)
    assert to_drop == []
    copy = rename_channels({"ch_names": channels}, "plain", renames=renames)["ch_names"]
    assert copy[:12] == [f"LPISTN{k:02d}" for k in range(1, 7)] + [f"M{k:02d}" for k in range(1, 7)]
    assert copy[12:] == [f"{e}{k:02d}" for e in ("LA", "LB", "LC") for k in range(1, 7)]


def test_without_positions_the_names_mislead(tmp_path):
    # the case the positions are for: by its name, PUL is RSTG-PUL
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, _vera, log, channels = _plan_and_vera(tmp_path)
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    with pytest.raises(NamesToDecide):
        decide_electrode_names(log, {"rec": channels}, anat_path, names, rules)
    pairs = read_names_table(names).query("recording != '' and anatomy != ''")
    assert ["PUL", "RSTGPUL"] in pairs[["recording", "anatomy"]].values.tolist()


@pytest.mark.parametrize("shift, offset, expected", [
    (1, 0.0, "contact k of the recording is contact k\\+1 of the anatomy"),
    (0, 6.0, "are not in one space")])
def test_positions_that_cannot_be_trusted_propose_nothing(tmp_path, shift, offset, expected):
    # numbered otherwise (a pair keeps the contact numbers), or in another space: nothing proposed from
    # positions, and the electrodes VERA places are not proposed by name either when the space is shared
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, vera_path, log, channels = _plan_and_vera(tmp_path, shift=shift, offset=offset)
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    with pytest.raises(NamesToDecide):
        decide_electrode_names(log, {"rec": channels}, anat_path, names, rules, recording_anat=vera_path)
    with open(log) as f:
        assert len(__import__("re").findall(expected, f.read())) >= 1
    table = read_names_table(names)
    assert "position" not in set(table["paired_by"])
    if offset:      # the positions say nothing: the names are proposed as before
        assert ["PUL", "RSTGPUL"] in table[["recording", "anatomy"]].values.tolist()
    else:           # the positions pair them, but numbered otherwise: to pair by hand
        assert not ((table["recording"] != "") & (table["anatomy"] != "")).any()


def test_an_electrode_named_alike_but_lying_elsewhere_is_reported(tmp_path):
    # LA of VERA lies where LB of the anatomy does, and the other way round: same names, wrong positions
    from functions.channels import decide_electrode_names
    from functions.electrode_matching import NamesToDecide

    anat_path, vera_path, log, channels = _plan_and_vera(tmp_path)
    vera = pd.read_csv(vera_path)
    vera["Contact"] = vera["Contact"].str.replace("LA", "TMP").str.replace("LB", "LA").str.replace("TMP", "LB")
    vera.to_csv(vera_path, index=False)
    names = _names(tmp_path, anat_path)
    rules = ChannelRules(naming="plain", declared={}, stim_chans={})
    with pytest.raises(NamesToDecide):
        decide_electrode_names(log, {"rec": channels}, anat_path, names, rules, recording_anat=vera_path)
    with open(log) as f:
        text = f.read()
    assert "LA is named alike in the recording and the anatomy file, but the contacts" in text
    assert "lie on LB of the anatomy" in text
