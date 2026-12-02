"""
The outputs of step05_A, step05_B and step06 on disk, of a task and of a night: which numbered set of step05_B, and
which decision of step06, to read. The pipeline reads them with these functions too, so an analysis takes
the set and the decision step06 took, by one rule.

A task. Each run of step05_B writes a set of epochs, ``<stem>-SS_<kind>-epo.fif`` (``<stem>`` is
``<run>_epochs_<trig_epochs>``, SS is 01, 02..., ``<kind>`` is ``raw`` or a band and normalisation,
``band-70-148Hz_db``), and one row of ``<stem>_sets.tsv``, what the set was made with. step06 decides on the
last set, its decisions named after it: ``<stem>-SS_bad_epochs-NN.tsv`` and, per epochs file,
``<stem>-SS_<kind>_clean-NN-epo.fif`` (the epochs left once decision NN is applied; decisions rejecting
the same epochs share one, named by the first of them, which the .json of the others gives: CleanEpochs).

A night. step05_B writes no epochs but the continuous bipolar signal of each run, ``<stem>-SS_raw.fif``
(``<stem>`` is ``<run>_bipolar``), and one row per set for the whole session in
``<session>_bipolar_sets.tsv``. step06 writes the table of its decision, ``<stem>-SS_bad_epochs-NN.tsv``:
onset, duration and stage of every 30 s epoch, ``bad`` for those rejected, and beside it a ``.json``
naming the scoring method of the stages. An analysis epochs the signal by that table.

A set is complete once its row is written in its table of sets - after all its files -: a set step05_B
left unfinished is never taken. The last decision of a set is the one step06 ran last (the last line of
``<stem>-SS_bad_epochs.txt``), else the highest number. The numbers of the decisions restart at 01 on each
set, so a decision is named by its set and its number. An analysis reads the last complete set by default,
and the last decision of that set; ``epochs_set``/``night_set`` and ``decision`` pick others, and what is
returned says which was used, to be written down with the result.

    read_sets           a table of sets, as texts
    epochs_sets         the numbers of the sets of epochs of a task on disk
    last_epochs_set     the last complete one
    night_sets          the numbers of the sets of the signal of a night on disk
    night_sets_table    the table of sets of the session of a night
    last_night_set      the last complete one
    set_decisions       the numbers of the decisions step06 took on a set
    last_decision       the one it took last
    decision_method     the scoring method of the stages a decision was taken with
    decision_clean      the number of the clean epochs of a decision
    find_epochs         a task: the epochs file of a set and a decision, and which they are
    load_epochs         the same, read with MNE
    find_night          a night: its signal and the table of a decision, and which they are
    load_night_epochs   the same, read: the signal (not loaded) and every epoch placed on it
    scoring_sets        the numbers of the sets of the sleep stages of a session (step05_A) on disk
    last_scoring_set    the last complete one
    find_sleep_stages   the table of the stages of a set, and which set it is
"""
import json
import logging
import os
import re
from collections import namedtuple

__all__ = ["EpochsFile", "NightFile", "read_sets", "epochs_sets", "last_epochs_set", "night_sets",
           "night_sets_table", "last_night_set", "set_decisions", "last_decision", "decision_sidecar_path",
           "decision_method", "decision_clean", "find_epochs", "load_epochs", "find_night", "load_night_epochs",
           "scoring_sets_table", "scoring_sets", "last_scoring_set", "find_sleep_stages"]

logger = logging.getLogger(__name__)

EpochsFile = namedtuple("EpochsFile", ["path", "set", "decision"])
EpochsFile.__doc__ = """The epochs file of a task read: its `path`, the number of its `set` of step05_B ('02')
and of the step06 `decision` it comes from (None: the epochs of step05_B, none rejected)."""

NightFile = namedtuple("NightFile", ["signal", "decision_table", "set", "decision", "method"])
NightFile.__doc__ = """The outputs of a night read: the continuous bipolar `signal` of step05_B, the
`decision_table` of step06, the number of the `set` of step05_B ('02') and of the `decision` ('01'), the
scoring `method` of the stages of the decision (None when its .json is missing)."""


def _numbers(stem, pattern):
    folder, name = os.path.split(stem)
    if not os.path.isdir(folder or "."):
        return []
    found = (re.fullmatch(re.escape(name) + pattern, f) for f in os.listdir(folder or "."))
    return sorted((m.group(1) for m in found if m), key=int)


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).isdigit():
        raise ValueError(f"{what} = {value!r}: expected a number (2 or '02'), or None for the last")
    return str(int(value)).zfill(2)


def read_sets(path):
    """A table of sets of step05_B (``<stem>_sets.tsv``, ``<session>_bipolar_sets.tsv``) as texts, ''
    where a set has no value; empty, with the columns set and date, when there is none."""
    import pandas as pd

    if not os.path.isfile(path):
        return pd.DataFrame(columns=["set", "date"])
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=["n/a"]).fillna("")


def _last_complete(numbers, table, name, unfinished):
    """The last of the sets `numbers` on disk described in the table of sets `table`. FileNotFoundError
    when there is none: step05_B not run, or stopped before the end of every set (`unfinished` says
    where it stopped)."""
    described = set(read_sets(table)["set"])
    complete = [number for number in numbers if number in described]
    if complete:
        return complete[-1]
    if numbers:
        raise FileNotFoundError(f"The sets {numbers} of {name} are not complete (step05_B stopped before "
                                f"{unfinished}): run step05_B again.")
    raise FileNotFoundError(f"No output of step05_B for {name}: run step05_B first.")


def epochs_sets(stem):
    """The numbers of the sets of epochs of a task on disk, in order ('01', '02'...), complete or not;
    [] when there are none.

    >>> import os, tempfile
    >>> from seegma.io.epochs import epochs_sets
    >>> folder = tempfile.mkdtemp()
    >>> for number in ("01", "02", "10"):
    ...     open(os.path.join(folder, f"run-01_epochs_stim-{number}_raw-epo.fif"), "w").close()
    >>> epochs_sets(os.path.join(folder, "run-01_epochs_stim"))
    ['01', '02', '10']
    """
    return _numbers(stem, r"-(\d+)_raw-epo\.fif")


def last_epochs_set(stem):
    """The number of the last COMPLETE set of epochs of a task (`stem`: ``<run>_epochs_<trig_epochs>``):
    on disk, and described in ``<stem>_sets.tsv`` - the set step06 works on. FileNotFoundError when
    step05_B wrote none, or none to its end."""
    return _last_complete(epochs_sets(stem), f"{stem}_sets.tsv", os.path.basename(stem), "their end")


def night_sets(stem):
    """The numbers of the sets of the continuous signal of a run of a night on disk (`stem`:
    ``<run>_bipolar``, its sets ``<stem>-SS_raw.fif``), in order, complete or not."""
    return _numbers(stem, r"-(\d+)_raw\.fif")


def night_sets_table(stem):
    """The table of the sets of a night, one for all the runs of its session: the name of the run
    without its run, ``<session>_bipolar_sets.tsv``.

    >>> from seegma.io.epochs import night_sets_table
    >>> night_sets_table("ieeg/sub-01_ses-01_task-sleep_acq-seeg_run-02_bipolar").replace("\\\\", "/")
    'ieeg/sub-01_ses-01_task-sleep_acq-seeg_bipolar_sets.tsv'
    """
    folder, name = os.path.split(stem)
    session, n = re.subn(r"_run-[^_]+_bipolar$", "_bipolar_sets.tsv", name)
    if not n:
        raise ValueError(f"{name}: expected the name of the signal of a run of a night, <run>_bipolar")
    return os.path.join(folder, session)


def last_night_set(stem, sets_table=None):
    """The number of the last COMPLETE set of the signal of a run of a night (`stem`: ``<run>_bipolar``):
    on disk, and described in the table of the sets of its session (`sets_table`; None: the one
    night_sets_table names) - its row is written once every run of the night is, so a set step05_B left
    half written is never taken, one run judged on it and the next on another. FileNotFoundError when
    step05_B wrote none, or none to its end."""
    table = night_sets_table(stem) if sets_table is None else sets_table
    return _last_complete(night_sets(stem), table, os.path.basename(stem), "the end of the night")


def _set_stem(stem, set_number):
    return stem if set_number is None else f"{stem}-{set_number}"


def set_decisions(stem, set_number):
    """The numbers of the decisions step06 took on set `set_number` ('02') of `stem` (a task's
    ``<run>_epochs_<trig>``, a night's ``<run>_bipolar``), in order; [] when it was never run on it.
    `set_number` None: `stem` is already that of the set (``<run>_bipolar-02``)."""
    return _numbers(_set_stem(stem, set_number) + "_bad_epochs-", r"(\d+)\.tsv")


def last_decision(stem, set_number):
    """The number of the decision step06 took last on set `set_number` of `stem` (as set_decisions): that
    of the last line of ``<stem>-SS_bad_epochs.txt``, else the highest number; None when it was never run
    on it."""
    numbers = set_decisions(stem, set_number)
    log = _set_stem(stem, set_number) + "_bad_epochs.txt"
    if os.path.isfile(log):
        with open(log, encoding="utf-8") as f:
            lines = [line for line in f.read().splitlines() if line.strip()]
        match = re.search(r"\bfile (\d+)\b", lines[-1]) if lines else None
        if match and match.group(1) in numbers:
            return match.group(1)
    return numbers[-1] if numbers else None


def decision_sidecar_path(table_path):
    """The JSON beside the table of a decision: <...>_bad_epochs-01.tsv -> <...>_bad_epochs-01.json."""
    return re.sub(r"\.tsv$", "", table_path) + ".json"


def decision_method(table_path):
    """The scoring method of the stages the decision `table_path` was taken with (a night, or a task
    recorded during sleep); None for one without its .json: the decisions of a task."""
    path = decision_sidecar_path(table_path) if table_path else ""
    if not path or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("ScoringMethod")


def decision_clean(table_path):
    """The number in the name of the clean epochs of the decision `table_path`: its own, or, when an
    earlier decision rejected the same epochs, the number its .json gives (CleanEpochs): those files
    are not written twice. A decision without it has its own."""
    own = re.search(r"_bad_epochs-(\d+)\.tsv$", table_path).group(1)
    path = decision_sidecar_path(table_path)
    if not os.path.isfile(path):
        return own
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("CleanEpochs") or own


def _decision_of(stem, set_number, decision, name, hint=""):
    """The number of decision `decision` (None: the last) of step06 on a set, checked on disk; `hint` ends
    the message when there is none."""
    decisions = set_decisions(stem, set_number)
    if decision is None:
        number = last_decision(stem, set_number)
        if number is None:
            raise FileNotFoundError(f"No decision of step06 on set {set_number} of {name}: run step06 on it{hint}.")
        return number
    number = _number(decision, "decision")
    if number not in decisions:
        raise FileNotFoundError(f"No decision {number} of step06 on set {set_number} of {name}; on disk: "
                                f"{decisions or 'none'}.")
    return number


def find_epochs(stem, kind, epochs_set=None, decision=None, clean=True):
    """The epochs file of a run of a task, for one set of step05_B and one decision of step06.

    `stem` is the path of the epochs of the run without the number of a set,
    ``<ieeg folder>/<run>_epochs_<trig_epochs>``; `kind` is ``'raw'`` (the bipolar signal) or a band and
    normalisation as in the file name, ``'band-70-148Hz_db'``. `epochs_set` is a number (2 or '02'), None
    for the last complete set (last_epochs_set); `decision`, a number, None for the last decision of that
    set (the one step06 ran last). `clean=True` reads the epochs left once the decision is applied;
    `clean=False` those of step05_B, none rejected (`decision` is then None).

    Returns an EpochsFile: the path, the set and the decision that were used, to be reported with
    the analysis. Raises FileNotFoundError, saying what is on disk, when the set, the decision or the
    file is missing; a set step06 has not been run on has no clean epochs.

    >>> import os, tempfile
    >>> from seegma.io.epochs import find_epochs
    >>> folder = tempfile.mkdtemp()
    >>> stem = os.path.join(folder, "run-01_epochs_stim")
    >>> for name in ("-01_raw-epo.fif", "-02_raw-epo.fif", "-02_band-70-148Hz_db-epo.fif",
    ...              "-02_band-70-148Hz_db_clean-01-epo.fif", "-02_bad_epochs-01.tsv"):
    ...     open(stem + name, "w").close()
    >>> with open(stem + "_sets.tsv", "w") as f:
    ...     _ = f.write("set\\tdate\\n01\\t2026-10-19\\n02\\t2026-10-19\\n")
    >>> found = find_epochs(stem, "band-70-148Hz_db")
    >>> os.path.basename(found.path), found.set, found.decision
    ('run-01_epochs_stim-02_band-70-148Hz_db_clean-01-epo.fif', '02', '01')
    >>> os.path.basename(find_epochs(stem, "band-70-148Hz_db", clean=False).path)
    'run-01_epochs_stim-02_band-70-148Hz_db-epo.fif'
    >>> find_epochs(stem, "raw", epochs_set=1)
    Traceback (most recent call last):
    FileNotFoundError: No decision of step06 on set 01 of run-01_epochs_stim: run step06 on it, or clean=False for the epochs of step05_B.
    """
    name = os.path.basename(stem)
    if epochs_set is None:
        set_number = last_epochs_set(stem)
    else:
        set_number = _number(epochs_set, "epochs_set")
        sets = epochs_sets(stem)
        if set_number not in sets:
            raise FileNotFoundError(f"No set {set_number} of {name}; on disk: {sets or 'none'}.")
    if not clean:
        if decision is not None:
            raise ValueError("decision is given with clean=False: the epochs of step05_B have none")
        decision_number = None
        path = f"{_set_stem(stem, set_number)}_{kind}-epo.fif"
    else:
        decision_number = _decision_of(stem, set_number, decision, name,
                                       ", or clean=False for the epochs of step05_B")
        clean = decision_clean(f"{_set_stem(stem, set_number)}_bad_epochs-{decision_number}.tsv")
        path = f"{_set_stem(stem, set_number)}_{kind}_clean-{clean}-epo.fif"
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found: is `kind` {kind!r} a band and normalisation this set "
                                "holds (cfg.freqs and cfg.baseline_mode when step05_B made it)?")
    logger.info("Epochs of %s: set %s, step06 decision %s (%s)", name, set_number, decision_number or "none",
                os.path.basename(path))
    return EpochsFile(path, set_number, decision_number)


def load_epochs(stem, kind, epochs_set=None, decision=None, clean=True, **kwargs):
    """The epochs of find_epochs, read with ``mne.read_epochs`` (`kwargs` go to it). Returns
    ``(epochs, found)``: `found`, the EpochsFile, says which set and decision were read."""
    import mne

    found = find_epochs(stem, kind, epochs_set=epochs_set, decision=decision, clean=clean)
    kwargs.setdefault("verbose", "error")
    return mne.read_epochs(found.path, **kwargs), found


def find_night(stem, night_set=None, decision=None, sets_table=None):
    """The outputs of a run of a night, for one set of step05_B and one decision of step06.

    `stem` is the path of the signal of the run without the number of a set,
    ``<ieeg folder>/<run>_bipolar``. `night_set` is a number (2 or '02'), None for the last complete set
    (last_night_set, its table of sets `sets_table`, None: the one night_sets_table names); `decision`, a
    number, None for the last decision of that set (the one step06 ran last).

    Returns a NightFile: the signal and the table of the decision, the set, the decision and the scoring
    method that were used, to be reported with the analysis. Raises FileNotFoundError, saying what is
    on disk, when the set or the decision is missing.

    >>> import os, tempfile
    >>> from seegma.io.epochs import find_night
    >>> folder = tempfile.mkdtemp()
    >>> stem = os.path.join(folder, "sub-01_ses-01_task-sleep_run-01_bipolar")
    >>> for name in ("-01_raw.fif", "-01_bad_epochs-01.tsv", "-01_bad_epochs-02.tsv"):
    ...     open(stem + name, "w").close()
    >>> with open(os.path.join(folder, "sub-01_ses-01_task-sleep_bipolar_sets.tsv"), "w") as f:
    ...     _ = f.write("set\\tdate\\n01\\t2026-10-19\\n")
    >>> found = find_night(stem)
    >>> os.path.basename(found.decision_table), found.set, found.decision, found.method
    ('sub-01_ses-01_task-sleep_run-01_bipolar-01_bad_epochs-02.tsv', '01', '02', None)
    """
    name = os.path.basename(stem)
    if night_set is None:
        set_number = last_night_set(stem, sets_table)
    else:
        set_number = _number(night_set, "night_set")
        sets = night_sets(stem)
        if set_number not in sets:
            raise FileNotFoundError(f"No set {set_number} of {name}; on disk: {sets or 'none'}.")
    decision_number = _decision_of(stem, set_number, decision, name)
    set_stem = _set_stem(stem, set_number)
    table = f"{set_stem}_bad_epochs-{decision_number}.tsv"
    method = decision_method(table)
    logger.info("Night of %s: set %s, step06 decision %s (stages %s)", name, set_number, decision_number, method)
    return NightFile(f"{set_stem}_raw.fif", table, set_number, decision_number, method)


def load_night_epochs(stem, night_set=None, decision=None, sets_table=None, **kwargs):
    """The outputs of find_night, read: ``(raw, table, found)``. `raw` is the continuous bipolar signal, not
    loaded (``mne.io.read_raw_fif(preload=False)``, `kwargs` go to it) - a night does not fit in memory,
    read it epoch by epoch; `table` the table of the decision, one row per epoch (onset, duration, stage,
    bad...), with `sample`, its first sample in `raw` as step06 placed it
    (seegma.preprocess.night_epochs); `found` the NightFile.

    The epochs kept are ``table[~table['bad']]``; one of them is
    ``raw.get_data(start=sample, stop=sample + n)``, n the samples of its duration."""
    import mne
    import pandas as pd
    from ..preprocess.night_epochs import night_epochs

    found = find_night(stem, night_set=night_set, decision=decision, sets_table=sets_table)
    kwargs.setdefault("verbose", "error")
    kwargs.setdefault("preload", False)
    raw = mne.io.read_raw_fif(found.signal, **kwargs)
    table = pd.read_csv(found.decision_table, sep="\t", keep_default_na=False, na_values=["n/a"])
    table["bad"] = table["bad"].astype(str).str.lower().isin(("true", "1"))
    placed = night_epochs(raw, table[["onset", "duration", "stage"]])
    if len(placed) != len(table) or (abs(placed["onset"].to_numpy() - table["onset"].to_numpy())
                                     > 1 / raw.info["sfreq"]).any():
        raise ValueError(f"The epochs of {os.path.basename(found.decision_table)} do not fall on "
                         f"{os.path.basename(found.signal)}: the decision was taken on another signal")
    table["sample"] = placed["sample"].to_numpy()
    return raw, table, found


# The sleep stages of a session (step05_A): numbered sets too
# ======================================================================
# Each run of step05_A writes a set of the stages of a session, ``<stem>-NN_sleepstages.tsv`` (``<stem>``
# is ``<session>`` in ``derivatives/sleep_scoring/sub-XX/ses-XX/<datatype>/``), its .json and figures
# beside, and one row of ``<stem>_sleepstages_sets.tsv``, what it was scored with - after all its files.
# A session scored before the sets (2026-11) has one ``<stem>_sleepstages.tsv``, without a number,
# until step05_A runs on it again and makes it set 01.

def scoring_sets_table(stem):
    """The table of the sets of the sleep stages of a session: ``<stem>_sleepstages_sets.tsv``."""
    return f"{stem}_sleepstages_sets.tsv"


def scoring_sets(stem):
    """The numbers of the sets of the sleep stages of a session on disk (`stem`: ``<session>``, its sets
    ``<stem>-NN_sleepstages.tsv``), in order, complete or not."""
    return _numbers(stem, r"-(\d+)_sleepstages\.tsv")


def last_scoring_set(stem):
    """The number of the last COMPLETE set of the sleep stages of a session: on disk, and described in
    scoring_sets_table. FileNotFoundError when step05_A wrote none, or none to its end."""
    described = set(read_sets(scoring_sets_table(stem))["set"])
    numbers = scoring_sets(stem)
    complete = [number for number in numbers if number in described]
    if complete:
        return complete[-1]
    name = os.path.basename(stem)
    if numbers:
        raise FileNotFoundError(f"The sets {numbers} of the sleep stages of {name} are not complete (step05_A "
                                f"stopped before their end): run step05_A again.")
    raise FileNotFoundError(f"No sleep stages of step05_A for {name}: run step05_A first.")


def find_sleep_stages(stem, scoring_set=None):
    """``(path, set)``: the table of the sleep stages of a session (`stem`: ``<session>`` in the folder of
    step05_A), of set `scoring_set` (2 or '02'; None: the last complete one). A session scored before the
    sets, its table without a number, gives ``(that path, None)`` when `scoring_set` is None. Raises
    FileNotFoundError, saying what is on disk, when there is no such table.

    >>> import os, tempfile
    >>> from seegma.io.epochs import find_sleep_stages
    >>> folder = tempfile.mkdtemp()
    >>> stem = os.path.join(folder, "sub-01_ses-01_task-sleep")
    >>> for number in ("01", "02", "03"):        # set 03 not finished: no row
    ...     open(f"{stem}-{number}_sleepstages.tsv", "w").close()
    >>> with open(f"{stem}_sleepstages_sets.tsv", "w") as f:
    ...     _ = f.write("set\\tdate\\n01\\t2026-11-20\\n02\\t2026-11-23\\n")
    >>> path, number = find_sleep_stages(stem)
    >>> os.path.basename(path), number
    ('sub-01_ses-01_task-sleep-02_sleepstages.tsv', '02')
    >>> find_sleep_stages(stem, 1)[1]
    '01'
    """
    numbers = scoring_sets(stem)
    legacy = f"{stem}_sleepstages.tsv"
    if scoring_set is None:
        if not numbers and os.path.isfile(legacy):
            return legacy, None
        number = last_scoring_set(stem)
    else:
        number = _number(scoring_set, "scoring_set")
        if number not in numbers:
            raise FileNotFoundError(f"No set {number} of the sleep stages of {os.path.basename(stem)}; on "
                                    f"disk: {numbers or 'none'}.")
    return f"{stem}-{number}_sleepstages.tsv", number
