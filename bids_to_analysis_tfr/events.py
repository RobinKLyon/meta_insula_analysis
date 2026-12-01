"""5. Verify event times on the BIDS sample grid and attach cognitive outcomes."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .common import OUTCOMES, read_table, write_table


EVENT_COLUMNS = ["trial_id", "sample", "onset", "event_row", "outcome_code", "outcome",
                 "trial_type", "programmatic", "behavior_match", "behavior_trial_index",
                 "presentation_trial", "response_button", "response_time", "included", "exclusion"]


GAIN_CORRECT = {13, 18, 23, 28}


GAIN_INCORRECT = {14, 19, 24, 29}


LOSS_INCORRECT = {33, 38, 43, 48}


LOSS_CORRECT = {34, 39, 44, 49}


FEEDBACK_CODES = (
    GAIN_CORRECT | GAIN_INCORRECT |
    LOSS_INCORRECT | LOSS_CORRECT
)


def identical_windows(left, right, width=12):
    """Associate ordinals only through unique, identical feedback-code windows."""
    def windows(codes):
        lookup = defaultdict(list)
        for index in range(len(codes) - width + 1):
            lookup[tuple(codes[index:index + width])].append(index)
        return lookup

    a, b = windows(left), windows(right)
    hits, reverse = defaultdict(set), defaultdict(set)
    for key in a.keys() & b.keys():
        if len(a[key]) == len(b[key]) == 1:
            for offset in range(width):
                i, j = a[key][0] + offset, b[key][0] + offset
                hits[i].add(j)
                reverse[j].add(i)
    return {i: j for i, choices in hits.items() if len(choices) == 1
            for j in choices if len(reverse[j]) == 1}


def outcome(code):
    base = code // 5 * 5
    if base < 30:
        return 2 if code == base + 3 else 0
    return 1 if code == base + 3 else 3


def audit_events(run, config, root):
    paths = config["paths"]
    options = config["events"]
    source = run.input("events.tsv")
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = read_table(source)
    rows["event_row"] = np.arange(1, len(rows) + 1)
    for column in ("code", "sample", "onset"):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    feedback = rows[rows["code"].isin(FEEDBACK_CODES)].copy().sort_values(["sample", "event_row"])
    measured = feedback.get("programmatic", pd.Series("", index=feedback.index)).astype(str).str.lower().eq("false")
    measured |= feedback.get("on_measured_signal", pd.Series("", index=feedback.index)).astype(str).isin(["1", "1.0"])
    if "programmatic" not in feedback and "on_measured_signal" not in feedback:
        measured = pd.Series(True, index=feedback.index)
    feedback["eligible"] = measured | (not options["measured_only"])
    beh_path = run.path.parent.parent / "beh" / f"{run.key}_beh.tsv"
    if not beh_path.is_file():
        beh_path = run.input("beh.tsv")
    behavior = read_table(beh_path) if beh_path.is_file() else pd.DataFrame()
    if "outcome_code" in behavior:
        valid_codes = pd.to_numeric(behavior["outcome_code"], errors="coerce").isin(FEEDBACK_CODES)
        behavior = behavior.loc[valid_codes]
    else:
        behavior = behavior.iloc[:0]
    behavior = behavior.reset_index(drop=True)
    candidates = feedback.loc[feedback["eligible"] & feedback["sample"].notna()].drop_duplicates(["sample", "code"])
    codes = candidates["code"].astype(int).tolist()
    beh_codes = behavior["outcome_code"].astype(int).tolist() if not behavior.empty else []
    matches = (dict(enumerate(range(len(codes)))) if codes == beh_codes else identical_windows(codes, beh_codes))
    by_event = {event_row: matches.get(i) for i, event_row in enumerate(candidates["event_row"])}
    start = round(config["epoch"]["tmin"] * run.fs)
    stop = round(config["epoch"]["tmax"] * run.fs) + 1
    seen = set()
    events = []
    for row in feedback.itertuples(index=False):
        sample = int(row.sample) if np.isfinite(row.sample) and row.sample == int(row.sample) else None
        code = int(row.code)
        index = by_event.get(row.event_row)
        meta = behavior.iloc[index] if index is not None else {}
        reason = ""
        if not row.eligible:
            reason = "not_measured"
        elif sample is None or not np.isfinite(row.onset) or abs(row.onset * run.fs - sample) > 0.500001:
            raise ValueError(f"Inconsistent sample and onset for event row {row.event_row} in {source}")
        elif (sample, code) in seen:
            reason = "duplicate"
        elif sample + start < 0 or sample + stop > run.n_samples:
            reason = "epoch_outside_signal"
        elif options["require_behavior_match"] and index is None:
            reason = "behavior_unmatched"
        if row.eligible and sample is not None:
            seen.add((sample, code))
        events.append(dict(
            trial_id=f"{run.key}:{row.event_row}", sample=sample, onset=row.onset, event_row=row.event_row,
            outcome_code=code, outcome=outcome(code), trial_type=OUTCOMES[outcome(code)],
            programmatic=getattr(row, "programmatic", ""), behavior_match=index is not None,
            behavior_trial_index=meta.get("trial_index"), presentation_trial=meta.get("presentation_trial"),
            response_button=meta.get("response_button"), response_time=meta.get("response_time"),
            included=not reason, exclusion=reason,
        ))
    output = pd.DataFrame(events, columns=EVENT_COLUMNS)
    if output.loc[output["included"], "sample"].duplicated().any():
        raise ValueError(f"Conflicting feedback codes at the same sample in {source}")
    destination = run.output(root, paths["bids"], "desc-pbltepochs_events.tsv")
    write_table(destination, output)
    return output
