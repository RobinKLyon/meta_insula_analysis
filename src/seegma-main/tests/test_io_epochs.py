"""seegma.io.epochs: an analysis reads the last complete set of step05_B and the last decision of step06
by default, takes a number when asked, and says which it used - for a task (find_epochs) and for a night
(find_night, load_night_epochs)."""
import os

import pytest

from seegma.io.epochs import (epochs_sets, find_epochs, find_night, last_decision, last_night_set, load_epochs,
                              load_night_epochs, night_sets_table, set_decisions)

KIND = "band-70-148Hz_db"


def _touch(stem, *names):
    for name in names:
        open(stem + name, "w").close()


def _describe(table, *numbers):
    """The rows step05_B writes once a set is complete."""
    with open(table, "w", encoding="utf-8") as f:
        f.write("set\tdate\n" + "".join(f"{n}\t2026-10-19 10:00:00\n" for n in numbers))


def _run(tmp_path):
    """Sets 01 and 02; step06 took decisions 01 and 02 on set 01, 01 on set 02."""
    stem = str(tmp_path / "run-01_epochs_stim")
    for number, decisions in (("01", ("01", "02")), ("02", ("01",))):
        _touch(stem, f"-{number}_raw-epo.fif", f"-{number}_{KIND}-epo.fif")
        for d in decisions:
            _touch(stem, f"-{number}_bad_epochs-{d}.tsv", f"-{number}_{KIND}_clean-{d}-epo.fif")
    _describe(f"{stem}_sets.tsv", "01", "02")
    return stem


def test_the_last_set_and_its_last_decision_are_read_by_default(tmp_path):
    stem = _run(tmp_path)
    found = find_epochs(stem, KIND)
    assert (found.set, found.decision) == ("02", "01")
    assert found.path == f"{stem}-02_{KIND}_clean-01-epo.fif"


def test_a_number_picks_another_set_and_another_decision(tmp_path):
    stem = _run(tmp_path)
    found = find_epochs(stem, KIND, epochs_set=1, decision="01")
    assert (found.set, found.decision) == ("01", "01")
    assert find_epochs(stem, KIND, epochs_set="01").decision == "02"       # the last of set 01
    assert epochs_sets(stem) == ["01", "02"] and set_decisions(stem, "01") == ["01", "02"]


def test_the_decision_step06_ran_last_wins_over_the_highest_number(tmp_path):
    stem = _run(tmp_path)
    with open(f"{stem}-01_bad_epochs.txt", "w", encoding="utf-8") as f:
        f.write("date: 2026-10-14 10:00:00 \t file 02 \t epochs removed: [3]\n"
                "date: 2026-10-14 11:00:00 \t file 01 \t epochs removed: [3, 5]\n")
    assert find_epochs(stem, KIND, epochs_set=1).decision == "01"


def test_without_clean_the_epochs_of_step05_B_are_read(tmp_path):
    stem = _run(tmp_path)
    found = find_epochs(stem, KIND, clean=False)
    assert found.path == f"{stem}-02_{KIND}-epo.fif" and found.decision is None
    with pytest.raises(ValueError, match="clean=False"):
        find_epochs(stem, KIND, decision=1, clean=False)


def test_a_set_step05_B_left_unfinished_is_never_taken(tmp_path):
    stem = _run(tmp_path)
    _touch(stem, "-03_raw-epo.fif", f"-03_{KIND}-epo.fif")                 # stopped before its row
    assert find_epochs(stem, KIND).set == "02"                              # the set step06 works on
    _describe(f"{stem}_sets.tsv")
    with pytest.raises(FileNotFoundError, match="not complete"):
        find_epochs(stem, KIND)


def test_a_set_step06_has_not_seen_has_no_clean_epochs(tmp_path):
    stem = _run(tmp_path)
    _touch(stem, "-03_raw-epo.fif", f"-03_{KIND}-epo.fif")
    _describe(f"{stem}_sets.tsv", "01", "02", "03")
    with pytest.raises(FileNotFoundError, match="No decision of step06 on set 03"):
        find_epochs(stem, KIND)
    assert find_epochs(stem, KIND, clean=False).set == "03"                 # the last set, as it is
    assert find_epochs(stem, KIND, epochs_set=2).set == "02"                # an earlier set is still there


def test_what_is_missing_is_named(tmp_path):
    stem = _run(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"No set 05.*\['01', '02'\]"):
        find_epochs(stem, KIND, epochs_set=5)
    with pytest.raises(FileNotFoundError, match=r"No decision 07.*\['01'\]"):
        find_epochs(stem, KIND, decision=7)
    with pytest.raises(FileNotFoundError, match="band-1-4Hz_db"):
        find_epochs(stem, "band-1-4Hz_db")
    with pytest.raises(FileNotFoundError, match="run step05_B first"):
        find_epochs(str(tmp_path / "other_epochs_stim"), KIND)
    with pytest.raises(ValueError, match="expected a number"):
        find_epochs(stem, KIND, epochs_set="last")


def test_load_epochs_reads_the_file_and_returns_what_it_used(tmp_path):
    mne = pytest.importorskip("mne")
    import numpy as np

    stem = str(tmp_path / "run-01_epochs_stim")
    info = mne.create_info(["A01-A02"], 100.0, "seeg")
    events = np.array([[100, 0, 1], [300, 0, 1]])
    epochs = mne.EpochsArray(np.zeros((2, 1, 50)), info, events, tmin=-0.2, verbose="error")
    for number in ("01", "02"):
        epochs.save(f"{stem}-{number}_{KIND}-epo.fif", verbose="error")
    epochs.save(f"{stem}-02_{KIND}_clean-01-epo.fif", verbose="error")
    _touch(stem, "-01_raw-epo.fif", "-02_raw-epo.fif", "-02_bad_epochs-01.tsv")
    _describe(f"{stem}_sets.tsv", "01", "02")
    read, found = load_epochs(stem, KIND)
    assert len(read) == 2 and read.ch_names == ["A01-A02"]
    assert (found.set, found.decision, os.path.isfile(found.path)) == ("02", "01", True)


# --- a night: the continuous signal of each run, the table of each decision, one table of sets per session

NIGHT = "sub-01_ses-01_task-sleep_acq-seeg_run-01_bipolar"


def _night(tmp_path, sfreq=100.0, n_epochs=6):
    """Set 01 of a run of a night (complete) and set 02 (stopped before its row); step06 took decisions
    01 and 02 on set 01, the last one its log names 01; the stages of sleepseeg."""
    mne = pytest.importorskip("mne")
    import json

    import numpy as np
    import pandas as pd

    stem = str(tmp_path / NIGHT)
    info = mne.create_info(["A01-A02", "A02-A03"], sfreq, "seeg")
    raw = mne.io.RawArray(np.zeros((2, int(n_epochs * 30 * sfreq))), info, verbose="error")
    raw.save(f"{stem}-01_raw.fif", verbose="error")
    _touch(stem, "-02_raw.fif")
    _describe(night_sets_table(stem), "01")
    for decision, bad in (("01", [False, True, False, False, False, False]), ("02", [False] * n_epochs)):
        table = pd.DataFrame({"epoch": range(n_epochs), "onset": np.arange(n_epochs) * 30.0, "duration": 30.0,
                              "stage": ["wake", "wake", "N2", "N2", "N3", "REM"], "bad": bad})
        table.to_csv(f"{stem}-01_bad_epochs-{decision}.tsv", sep="\t", index=False, na_rep="n/a")
        with open(f"{stem}-01_bad_epochs-{decision}.json", "w", encoding="utf-8") as f:
            json.dump({"ScoringMethod": "sleepseeg"}, f)
    with open(f"{stem}-01_bad_epochs.txt", "w", encoding="utf-8") as f:
        f.write("date: 2026-10-19 10:00:00 \t file 02 \t epochs removed: []\n"
                "date: 2026-10-19 11:00:00 \t file 01 \t epochs removed: [1]\n")
    return stem


def test_the_table_of_the_sets_of_a_night_is_that_of_its_session(tmp_path):
    assert night_sets_table(str(tmp_path / NIGHT)) == str(tmp_path / "sub-01_ses-01_task-sleep_acq-seeg_bipolar_sets.tsv")
    with pytest.raises(ValueError, match="<run>_bipolar"):
        night_sets_table(str(tmp_path / "run-01_epochs_stim"))


def test_a_night_reads_the_last_complete_set_and_the_decision_step06_took_last(tmp_path):
    stem = _night(tmp_path)
    assert last_night_set(stem) == "01"                       # set 02 has no row: unfinished
    assert last_decision(stem, "01") == "01" and set_decisions(stem, "01") == ["01", "02"]
    found = find_night(stem)
    assert (found.set, found.decision, found.method) == ("01", "01", "sleepseeg")
    assert found.signal == f"{stem}-01_raw.fif" and found.decision_table == f"{stem}-01_bad_epochs-01.tsv"
    assert find_night(stem, decision=2).decision_table == f"{stem}-01_bad_epochs-02.tsv"


def test_what_is_missing_of_a_night_is_named(tmp_path):
    stem = _night(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"No decision 07.*\['01', '02'\]"):
        find_night(stem, decision=7)
    with pytest.raises(FileNotFoundError, match="No decision of step06 on set 02"):
        find_night(stem, night_set=2)
    with pytest.raises(FileNotFoundError, match="run step05_B first"):
        find_night(str(tmp_path / "sub-01_ses-01_task-sleep_acq-seeg_run-02_bipolar"))
    _describe(night_sets_table(stem))
    with pytest.raises(FileNotFoundError, match="not complete"):
        last_night_set(stem)


def test_load_night_epochs_places_every_epoch_of_the_decision_on_the_signal(tmp_path):
    stem = _night(tmp_path)
    raw, table, found = load_night_epochs(stem)
    assert not raw.preload and found.decision == "01"
    assert table["bad"].tolist() == [False, True, False, False, False, False]
    assert table["sample"].tolist() == [i * 3000 for i in range(6)]
    kept = table[~table["bad"]]
    assert kept["stage"].tolist() == ["wake", "N2", "N2", "N3", "REM"]
    start = int(kept["sample"].iloc[1])
    assert raw.get_data(start=start, stop=start + 3000).shape == (2, 3000)


def test_a_decision_taken_on_another_signal_is_refused(tmp_path):
    stem = _night(tmp_path)
    mne = pytest.importorskip("mne")
    import numpy as np

    info = mne.create_info(["A01-A02", "A02-A03"], 100.0, "seeg")
    mne.io.RawArray(np.zeros((2, 3 * 30 * 100)), info, verbose="error").save(f"{stem}-01_raw.fif", overwrite=True,
                                                                              verbose="error")
    with pytest.raises(ValueError, match="another signal"):
        load_night_epochs(stem)
