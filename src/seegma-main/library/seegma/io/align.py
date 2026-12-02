"""
Match behavioural trials to sound-onset triggers, and say how well it worked.

Why not the usual method
------------------------
The common approach expresses both files relative to their own first trial and
plots the difference. That statistic can *score* a correspondence but cannot
*find* one, so a missing or spurious trigger has to be located by removing one
trial at a time and re-plotting. It also confounds three different things in a
single curve:

  a constant offset  - the trigger-to-audio latency, expected and harmless;
  a linear drift     - stimulus-PC clock vs amplifier clock, harmless once fitted;
  a discrete step    - either a real misalignment, or a wall-clock correction on
                       the stimulus PC, which is also harmless.

Because everything is referenced to trial 0, a step at trial k makes every trial
after k look wrong, and the only available verdict becomes "best I have".

What this does instead
----------------------
1. Block first. The trigger stream is cut at gaps longer than a within-block
   inter-trial interval can ever be, which recovers the experimental blocks
   directly from the recording. Behavioural blocks are then matched to trigger
   groups, allowing either side to go unmatched. This is what makes an aborted
   block, a stray soundtest trigger, or two sessions inside one TRC fall out
   automatically instead of being removed by hand.

2. Trial level inside each matched block, by dynamic programming on *local*
   features: the preceding onset-to-onset interval, and the trial's own
   duration. Both are randomised by the paradigm (titi is uniform 1.0-2.5 s,
   nap trial duration is uniform 2-4 s), so they fingerprint each trial
   individually. A bad interval costs one match instead of propagating.

3. Quality is reported per block and decomposed into offset, drift and residual,
   so a step is localised rather than smeared over everything after it.

4. The decisive check is the duration fingerprint: for every matched pair,
   compare the ephys inter-trigger duration against the logged `trial_dur`.
   This uses no clock alignment at all, so it is independent of 1-3. In the nap,
   where durations are uniform over a 2 s range, agreement to a few tens of
   milliseconds on N consecutive trials is decisive evidence that the
   correspondence is right - whatever the wall clocks are doing.
"""

import numpy as np
import pandas as pd

UNMATCHED = -1
MAX_GROUPS_PER_BLOCK = 3   # a block split by dropped triggers spans several groups


# --------------------------------------------------------------------------- #
# block segmentation
# --------------------------------------------------------------------------- #

def segment_blocks(onsets, min_gap=10.0):
    """Cut the trigger stream into blocks at gaps longer than `min_gap`.

    Set `min_gap` above the longest possible within-block onset-to-onset
    interval and below the shortest inter-block pause. Most paradigms already
    define such a number (a `min_inter_block` constant, or the instruction
    screen's duration).

    >>> from seegma.io import segment_blocks
    >>> onsets = [0.0, 3.0, 6.0, 60.0, 63.0, 66.0, 69.0]           # a pause of 54 s between two blocks
    >>> segment_blocks(onsets, min_gap=10.0)                      # (first, one past the last) of each block
    [(0, 3), (3, 7)]
    """
    onsets = np.asarray(onsets, float)
    if len(onsets) == 0:
        return []
    cut = np.where(np.diff(onsets) > min_gap)[0]
    starts = np.r_[0, cut + 1]
    stops = np.r_[cut + 1, len(onsets)]
    return list(zip(starts.tolist(), stops.tolist()))


def block_labels(onsets, min_gap=10.0):
    """The block of each onset, 0, 1, ...: the blocks of segment_blocks, one label per onset.

    >>> from seegma.io.align import block_labels
    >>> block_labels([0.0, 2.0, 4.0, 30.0, 32.0, 60.0], min_gap=10.0).tolist()
    [0, 0, 0, 1, 1, 2]
    """
    labels = np.zeros(len(onsets), dtype=int)
    for k, (start, stop) in enumerate(segment_blocks(onsets, min_gap)):
        labels[start:stop] = k
    return labels


# --------------------------------------------------------------------------- #
# trial-level alignment within one block
# --------------------------------------------------------------------------- #

def _features(onsets, durations):
    gap = np.full(len(onsets), np.nan)
    gap[1:] = np.diff(onsets)
    return gap, np.asarray(durations, float)


def _trial_dp(b_on, b_dur, e_on, e_dur, tol, gap_penalty):
    """Monotone alignment allowing skips on either side.

    Returns (objective value, mapping) where mapping[i] indexes into e_on or is
    UNMATCHED. The value is comparable across candidate block pairings, which is what
    the block-level search uses to decide what goes with what.
    """
    bg, bd = _features(b_on, b_dur)
    eg, ed = _features(e_on, e_dur)
    nb, ne = len(bg), len(eg)
    if nb == 0 or ne == 0:
        return -np.inf, np.full(nb, UNMATCHED)

    # per-trial agreement, vectorised: 1.0 for a perfect match, -1.0 beyond 2*tol
    def agree(a, b):
        d = np.abs(a[:, None] - b[None, :])
        return 1.0 - np.minimum(d, 2 * tol) / tol

    parts, weights = [], []
    if np.isfinite(bg).any() and np.isfinite(eg).any():
        parts.append(np.nan_to_num(agree(bg, eg), nan=0.0)); weights.append(1.0)
    if np.isfinite(bd).any() and np.isfinite(ed).any():
        parts.append(np.nan_to_num(agree(bd, ed), nan=0.0)); weights.append(1.0)
    S = (sum(w * p for w, p in zip(weights, parts)) / sum(weights)
         if parts else np.zeros((nb, ne)))

    F = np.full((nb + 1, ne + 1), -np.inf)
    ptr = np.zeros((nb + 1, ne + 1), dtype=np.int8)   # 0 diag, 1 skip behav, 2 skip ephy
    F[0, 0] = 0.0
    F[1:, 0] = -gap_penalty * np.arange(1, nb + 1)
    F[0, 1:] = -gap_penalty * np.arange(1, ne + 1)
    ptr[1:, 0], ptr[0, 1:] = 1, 2
    for i in range(1, nb + 1):
        Fi, Fp = F[i], F[i - 1]
        for j in range(1, ne + 1):
            best, arg = Fp[j - 1] + S[i - 1, j - 1], 0
            v = Fp[j] - gap_penalty
            if v > best:
                best, arg = v, 1
            v = Fi[j - 1] - gap_penalty
            if v > best:
                best, arg = v, 2
            Fi[j], ptr[i, j] = best, arg

    m = np.full(nb, UNMATCHED)
    i, j = nb, ne
    while i > 0 or j > 0:
        a = ptr[i, j]
        if a == 0:
            m[i - 1] = j - 1; i -= 1; j -= 1
        elif a == 1:
            i -= 1
        else:
            j -= 1
    return float(F[nb, ne]), m


# --------------------------------------------------------------------------- #
# session-level alignment: blocks first, then trials
# --------------------------------------------------------------------------- #

def match_session(behav, e_on, e_dur, tol=0.10, gap_penalty=0.6, min_gap=10.0):
    """Align a whole session. Returns ``(m, pairing, unused)``.

    `behav` must have columns `run` (block number) and `onset`, `duration`.

    ``m`` has one entry per row of `behav`: the index of its trigger in `e_on`,
    or :data:`UNMATCHED` when it has none. ``pairing`` is a DataFrame, one row per
    behavioural block, with the trigger groups it was matched to and the counts.
    ``unused`` lists the trigger groups no block took, each a dict with
    ``inside_session`` saying whether it is interleaved with the matched triggers
    (and needs explaining) or outside them (another session, a sound test, an
    aborted block). Pass it to :func:`match_verdict`.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from seegma.io import UNMATCHED, match_qc, match_session, match_verdict
    >>> rng = np.random.default_rng(0)
    >>> onset = np.r_[np.cumsum(rng.uniform(2.5, 4.0, 6)), np.cumsum(rng.uniform(2.5, 4.0, 6))].round(2)
    >>> behav = pd.DataFrame({"run": np.repeat([1, 2], 6), "onset": onset,       # the log: two blocks of six trials,
    ...                       "duration": rng.uniform(0.3, 0.9, 12).round(2)})  # s from the start of each block
    >>> e_on = np.r_[100.0 + onset[:6], 200.0 + onset[6:]]                       # the triggers, on the clock of the recording
    >>> e_on, e_dur = np.delete(e_on, 8), np.delete(behav["duration"].to_numpy(), 8)   # the trigger of trial 8 was lost
    >>> m, pairing, unused = match_session(behav, e_on, e_dur)
    >>> m.tolist()                                              # the trigger of each trial; -1 (UNMATCHED): none
    [0, 1, 2, 3, 4, 5, 6, 7, -1, 8, 9, 10]
    >>> pairing[["block", "n_behav", "n_matched"]].to_dict("list"), unused
    ({'block': [1, 2], 'n_behav': [6, 6], 'n_matched': [6, 5]}, [])
    """
    e_on = np.asarray(e_on, float)
    e_dur = np.asarray(e_dur, float)
    groups = segment_blocks(e_on, min_gap=min_gap)
    blocks = [(r, np.flatnonzero(behav["run"].to_numpy() == r))
              for r in pd.unique(behav["run"])]
    nb, ng = len(blocks), len(groups)

    cache = {}

    def pair(bi, gi, span):
        """Score of matching behavioural block bi against groups gi..gi+span-1."""
        key = (bi, gi, span)
        if key not in cache:
            rows = blocks[bi][1]
            lo, hi = groups[gi][0], groups[gi + span - 1][1]
            val, m = _trial_dp(behav["onset"].to_numpy(float)[rows],
                               behav["duration"].to_numpy(float)[rows],
                               e_on[lo:hi], e_dur[lo:hi], tol, gap_penalty)
            cache[key] = (val, m, lo)
        return cache[key]

    F = np.full((nb + 1, ng + 1), -np.inf)
    back = {}
    F[0, 0] = 0.0
    for i in range(nb + 1):
        for j in range(ng + 1):
            if not np.isfinite(F[i, j]):
                continue
            if i < nb and F[i, j] > F[i + 1, j]:            # block with no triggers
                F[i + 1, j] = F[i, j]; back[(i + 1, j)] = (i, j, 0)
            if j < ng and F[i, j] > F[i, j + 1]:            # triggers with no block
                F[i, j + 1] = F[i, j]; back[(i, j + 1)] = (i, j, 0)
            for span in range(1, MAX_GROUPS_PER_BLOCK + 1):
                if i >= nb or j + span > ng:
                    break
                val = pair(i, j, span)[0]
                if F[i, j] + val > F[i + 1, j + span]:
                    F[i + 1, j + span] = F[i, j] + val
                    back[(i + 1, j + span)] = (i, j, span)

    m = np.full(len(behav), UNMATCHED)
    pairing = []
    i, j = nb, ng
    while (i, j) in back:
        pi, pj, span = back[(i, j)]
        if span:
            rows = blocks[pi][1]
            _, mm, lo = pair(pi, pj, span)
            m[rows] = np.where(mm == UNMATCHED, UNMATCHED, mm + lo)
            pairing.append(dict(block=blocks[pi][0], n_behav=len(rows),
                                trigger_groups=list(range(pj, pj + span)),
                                n_triggers=int(groups[pj + span - 1][1] - groups[pj][0]),
                                n_matched=int((mm != UNMATCHED).sum())))
        elif i != pi:
            pairing.append(dict(block=blocks[pi][0], n_behav=len(blocks[pi][1]),
                                trigger_groups=[], n_triggers=0, n_matched=0))
        i, j = pi, pj
    pairing.reverse()

    # Groups left over *between* the first and last matched trigger are
    # interleaved with the session and need explaining. Groups outside that span
    # are the other session in the same TRC, or the soundtest, and are expected.
    used = np.flatnonzero(m != UNMATCHED)
    lo, hi = (m[used].min(), m[used].max()) if len(used) else (0, -1)
    unused = [dict(group=g, n=groups[g][1] - groups[g][0],
                   t_start_min=round(e_on[groups[g][0]] / 60, 1),
                   inside_session=bool(groups[g][0] >= lo and groups[g][1] - 1 <= hi))
              for g in range(ng)
              if not any(g in p["trigger_groups"] for p in pairing)]
    return m, pd.DataFrame(pairing), unused


# --------------------------------------------------------------------------- #
# quality control
# --------------------------------------------------------------------------- #

def match_qc(behav, e_on, e_dur, m):
    """Per-block quality of a given matching. Returns (summary dict, table).

    >>> import numpy as np
    >>> import pandas as pd
    >>> from seegma.io import UNMATCHED, match_qc, match_session, match_verdict
    >>> rng = np.random.default_rng(0)
    >>> onset = np.r_[np.cumsum(rng.uniform(2.5, 4.0, 6)), np.cumsum(rng.uniform(2.5, 4.0, 6))].round(2)
    >>> behav = pd.DataFrame({"run": np.repeat([1, 2], 6), "onset": onset,       # the log: two blocks of six trials,
    ...                       "duration": rng.uniform(0.3, 0.9, 12).round(2)})  # s from the start of each block
    >>> e_on = np.r_[100.0 + onset[:6], 200.0 + onset[6:]]                       # the triggers, on the clock of the recording
    >>> e_on, e_dur = np.delete(e_on, 8), np.delete(behav["duration"].to_numpy(), 8)   # the trigger of trial 8 was lost
    >>> m, pairing, unused = match_session(behav, e_on, e_dur)
    >>> summary, per_block = match_qc(behav, e_on, e_dur, m)
    >>> summary["n_matched"], summary["n_behav_unmatched"], summary["duration_fingerprint_informative"]
    (11, 1, True)
    >>> per_block[["block", "n"]].to_dict("list"), bool((per_block["resid_sd_ms"] < 1).all())   # ms, once lag and drift are out
    ({'block': [1, 2], 'n': [6, 5]}, True)
    """
    ok = m != UNMATCHED
    if ok.sum() < 3:
        return dict(n_behav=len(m), n_ephy=len(e_on), n_matched=int(ok.sum())), pd.DataFrame()
    b_on = behav["onset"].to_numpy(float)[ok]
    b_dur = behav["duration"].to_numpy(float)[ok]
    blk = behav["run"].to_numpy()[ok]
    e_on = np.asarray(e_on, float)[m[ok]]
    e_dur = np.asarray(e_dur, float)[m[ok]]

    rows = []
    for b in pd.unique(blk):
        s = blk == b
        if s.sum() < 3:
            rows.append(dict(block=b, n=int(s.sum())))
            continue
        x, y = b_on[s] - b_on[s][0], e_on[s] - e_on[s][0]
        A = np.vstack([x, np.ones(s.sum())]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        dd = np.abs(e_dur[s] - b_dur[s])
        rows.append(dict(
            block=b, n=int(s.sum()),
            trigger_lag_ms=float(np.median(e_on[s] - b_on[s] - (e_on[0] - b_on[0])) * 1e3),
            drift_ppm=float((coef[0] - 1) * 1e6),
            resid_sd_ms=float(res.std() * 1e3),
            resid_span_ms=float(np.ptp(res) * 1e3),
            dur_err_median_ms=float(np.nanmedian(dd) * 1e3) if np.isfinite(dd).any() else np.nan,
            dur_err_max_ms=float(np.nanmax(dd) * 1e3) if np.isfinite(dd).any() else np.nan,
        ))
    per_block = pd.DataFrame(rows)

    lag = (b_on - b_on[0]) - (e_on - e_on[0])
    dd = np.abs(e_dur - b_dur)
    # In the psychometric blocks every trial lasts exactly 2 s, so the duration
    # fingerprint carries no information and the match rests on the inter-trial
    # interval alone. Say so, rather than reporting a trivially perfect 0 ms.
    dur_informative = bool(np.nanstd(b_dur) > 0.05)
    summary = dict(
        n_behav=len(m), n_ephy=len(e_on), n_matched=int(ok.sum()),
        n_behav_unmatched=int((~ok).sum()),
        duration_fingerprint_informative=dur_informative,
        cumulative_lag_span_ms=float(np.ptp(lag) * 1e3),         # the current plot
        worst_block_resid_sd_ms=float(per_block["resid_sd_ms"].max())
        if "resid_sd_ms" in per_block else np.nan,
        dur_err_median_ms=float(np.nanmedian(dd) * 1e3),
        dur_err_p95_ms=float(np.nanpercentile(dd, 95) * 1e3),
        dur_err_max_ms=float(np.nanmax(dd) * 1e3),
    )
    return summary, per_block


def match_verdict(summary, per_block, unused_groups, dur_tol_ms=80.0, resid_tol_ms=25.0):
    """Turn the numbers into a decision. Only the first two are disqualifying.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from seegma.io import UNMATCHED, match_qc, match_session, match_verdict
    >>> rng = np.random.default_rng(0)
    >>> onset = np.r_[np.cumsum(rng.uniform(2.5, 4.0, 6)), np.cumsum(rng.uniform(2.5, 4.0, 6))].round(2)
    >>> behav = pd.DataFrame({"run": np.repeat([1, 2], 6), "onset": onset,       # the log: two blocks of six trials,
    ...                       "duration": rng.uniform(0.3, 0.9, 12).round(2)})  # s from the start of each block
    >>> e_on = np.r_[100.0 + onset[:6], 200.0 + onset[6:]]                       # the triggers, on the clock of the recording
    >>> e_on, e_dur = np.delete(e_on, 8), np.delete(behav["duration"].to_numpy(), 8)   # the trigger of trial 8 was lost
    >>> m, pairing, unused = match_session(behav, e_on, e_dur)
    >>> summary, per_block = match_qc(behav, e_on, e_dur, m)
    >>> fatal, notes = match_verdict(summary, per_block, unused)
    >>> fatal, notes
    (['1 behavioural trial(s) with no trigger'], [])
    """
    fatal, notes = [], []
    if summary.get("dur_err_p95_ms", np.inf) > dur_tol_ms:
        fatal.append(f"duration fingerprint disagrees (p95 = "
                     f"{summary['dur_err_p95_ms']:.0f} ms): correspondence NOT established")
    if summary.get("n_behav_unmatched", 0):
        fatal.append(f"{summary['n_behav_unmatched']} behavioural trial(s) with no trigger")
    if "resid_sd_ms" in per_block:
        for _, r in per_block[per_block["resid_sd_ms"] > resid_tol_ms].iterrows():
            notes.append(f"block {r['block']:.0f}: within-block residual sd "
                         f"{r['resid_sd_ms']:.0f} ms - wall-clock step, not a misalignment "
                         f"(durations still match to {r['dur_err_median_ms']:.0f} ms)")
    for g in unused_groups:
        if g["inside_session"]:
            notes.append(f"UNEXPLAINED trigger group of {g['n']} interleaved with the "
                         f"session at t={g['t_start_min']} min")
    outside = [g for g in unused_groups if not g["inside_session"]]
    if outside:
        notes.append(f"{len(outside)} trigger group(s) outside the session span "
                     f"({sum(g['n'] for g in outside)} triggers: other session in the "
                     f"same TRC, soundtest, or aborted block)")
    return fatal, notes
