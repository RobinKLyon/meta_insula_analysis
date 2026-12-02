# Aligning behaviour to the recording

The behavioural log and the recording's triggers come from different clocks. Triggers get lost, a
sound test leaves stray ones, a block is aborted and restarted, two sessions share one file.
`seegma.io` matches triggers to trials and says how far to trust the match.

## Triggers without the data

```python
from seegma.io import read_trc_header, stim_pairs

h = read_trc_header("recording.TRC")
h["sfreq"], h["duration_s"], len(h["segments"])
e_on, e_dur, unpaired = stim_pairs(h, on_code=4, off_code=8)    # seconds
```

`read_trc_header` reads only the header of a Micromed `.TRC` (~650 kB of a 2 GB file, no
identifying field), so a cohort can be surveyed over a network share in seconds. `stim_pairs` pairs
one onset code with one offset code (pass your paradigm's); onsets without an offset get a NaN
duration and are listed in `unpaired`. A non-empty `segments` means the recording was paused or
truncated: any mapping from samples to wall-clock time breaks at each segment.

## `match_session`

```python
from seegma.io import UNMATCHED, match_qc, match_session, match_verdict

# behav: one row per trial, columns run (block), onset and duration in seconds
m, pairing, unused = match_session(behav, e_on, e_dur, min_gap=10.0)
summary, per_block = match_qc(behav, e_on, e_dur, m)
fatal, notes = match_verdict(summary, per_block, unused)

ok = m != UNMATCHED                                      # UNMATCHED = -1: no trigger for this trial
onset_samples = np.round(e_on[m[ok]] * h["sfreq"]).astype(int)
```

Aligning on the first trial cannot find a correspondence, and one step of the stimulus computer's
clock makes every later trial look wrong. `match_session` works in two stages instead:

1. The triggers are cut into groups wherever two are more than `min_gap` seconds apart, which
   recovers the blocks. Behavioural blocks are matched to trigger groups, and either side may stay
   unmatched, so an aborted block, a sound test or a second session falls out.
2. Within each matched block, trials are aligned by dynamic programming on the interval since the
   previous onset and the trial's own duration, both randomised by most paradigms. One bad interval
   costs one match instead of shifting everything after it.

`m[i]` is the index in `e_on` of trial *i*'s trigger, or `UNMATCHED`. `pairing` gives the trigger
groups each block took; `unused` lists the groups no block took. Set `min_gap` longer than the
longest interval within a block and shorter than the shortest pause between blocks.

## Reading the verdict

`match_qc` splits each block's quality into trigger lag, clock drift (ppm) and the residual once
both are removed. The decisive check needs no clock alignment: for every matched pair, the duration
between triggers against the duration the stimulus computer logged. Agreement to a few tens of
milliseconds over many trials of randomised duration settles the correspondence.

`match_verdict` returns two lists. Only two findings are `fatal`: the durations disagree (95th
percentile of the error above 80 ms), or some trials have no trigger. A within-block residual above
25 ms with durations still matching is a step of the stimulus computer's clock. A trigger group
inside the session that no block explains needs explaining; groups outside it are expected.

On a synthetic session (`alignment()` in [make_figures.py](make_figures.py)) of two blocks of 40
trials, durations uniform over 2 s, one trigger removed from the first block and a five-trigger
sound test before it:

```
fatal: ['1 behavioural trial(s) with no trigger']
notes: ['1 trigger group(s) outside the session span (5 triggers: other session in the same TRC, soundtest, or aborted block)']
```

The trial without a trigger is left unmatched, the sound test set aside, and the durations agree to
about 6 ms (95th percentile). Decide whether the unmatched trial is expected.

![The synthetic session: the triggers matched to a trial, the sound test set aside, and the duration error of each trial](img/alignment.png)

When every trial of a block lasts the same time, the match rests on the intervals alone, and
`summary["duration_fingerprint_informative"]` is `False`.

On a nine-patient cohort, the onsets agreed with an independently produced events file to one
sample (a 0- vs 1-based convention), and every hand correction was reproduced, including an
eight-trigger spurious block and a 45-trigger aborted one.
