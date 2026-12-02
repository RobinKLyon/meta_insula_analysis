# Baselines: what a response is measured against

A high-gamma envelope has no natural zero: its level differs between channels by orders of
magnitude and drifts within a session. `baseline_normalise(epochs, times, baseline=(-0.5, -0.15),
mode=...)` removes the pre-stimulus level in one of four ways, or leaves it to the statistical model
(`log`). Below, [baselines.py](baselines.py) runs each mode on synthetic envelopes where the true
answer is known (a few seconds, no data needed); the `log` numbers come from
[sensitivity.py](sensitivity.py) and conscious_nap's recordings. The envelope is an amplitude, so
decibels are 20·log₁₀: +6 dB is twice the amplitude, +20 dB ten times.

## The modes at a glance

| `mode` | what is computed, for each channel | unit; "no change" is | removes slow drift between trials? |
|---|---|---|---|
| `db` (default) | convert to dB, then subtract the mean of this trial's own baseline window | dB; 0 | yes |
| `db_block` | convert to dB, then subtract the median of the whole block of trials | dB; 0 (but see below) | between blocks, not within |
| `ratio` | divide by the baseline mean taken over all trials | a ratio; 1 | no |
| `pct` | percent change from this trial's own baseline mean | percent; 0 | yes, but biased |
| `log` | convert to dB, subtract nothing; the baseline level goes into the model | dB; no reference | if the model includes it |

A reference from one trial (`db`, `pct`) follows that trial's drift but is noisy; one from many
trials (`ratio`, `db_block`) is stable but follows nothing. Noise in a subtracted reference only
adds noise; noise in a divisor shifts the mean.

## `db`: the default

A louder channel shifts every sample by the same number of dB, which the subtraction removes; a
response that multiplies the amplitude becomes a fixed number of dB, as linear models assume; and
each trial's own baseline removes slow drift (Hayat et al. 2022, doi:10.1038/s41593-022-01107-4).

`db` assumes the window is the same kind of time in every trial and condition: a reaction already
under way in it, or a previous response not yet over, is partly subtracted from the response. The
noise of the baseline mean is also added to every sample, a loss when comparing conditions (see
`log`).

## `pct`: percent change, biased

`pct` computes (x − b) / b, with b the trial's baseline mean. b averages few independent samples and
sits in the denominator, so the mean over trials is pushed upward. With no response:

```
'pct' with no response, by number of independent baseline samples
    2 samples:  +18.8 %
    4 samples:   +7.6 %
    8 samples:   +3.4 %
   16 samples:   +1.7 %
   64 samples:   +0.5 %
```

A smoothed low-band envelope holds few independent samples in 250 ms, so `pct` manufactures
responses in the lowest bands; one project had to retract results for this reason. `db` gives
−0.01 dB in the same simulation. Use `pct` only to reproduce old numbers, and say so.

## `ratio`: stable, but blind to drift

`ratio` divides every trial of a channel by the baseline mean over all trials: no bias (1.00 with no
response), but nothing follows a change of level during the session. A channel whose level doubles
slowly across 2000 trials, with no response:

```
A twofold drift across 2000 trials, no response: first and last quarter after onset
  ratio   +0.75  +1.25
  db      -0.04  -0.01
```

Its output is also a skewed ratio, awkward for a linear model. Use it to reproduce an older pipeline.

![With no response at all, pct reads a positive change when the baseline holds few samples, and ratio follows a drift of the channel; db reads none](img/baseline_modes.png)

## `db_block`: when the pre-stimulus window cannot be trusted

With fast trials the baseline lies inside the previous response; when the participant reports in
some blocks only, preparing the report raises the pre-stimulus level there (11 % higher in report
than in no-report blocks for the same stimulus, in the project this mode came from). A per-trial
baseline then invents a difference between blocks. `db_block` subtracts instead, per channel, the
median of all samples of all trials of a block (`block_ids`; without it, the recording is one block).

Its zero is the block's median level: with no response it reads −0.91 dB, because the median of a
log envelope is above its mean. Contrasts are unaffected, but never compare a `db_block` value with
a `db` value.

The median also covers the window you distrust. Block B's pre-stimulus level is 1.58 dB above block
A's, with an identical response; a perfect method gives B − A = 0:

```
share of the epoch before onset:      db   db_block
                             33%    -1.56    -0.58
                             43%    -1.62    -0.83
                             56%    -1.57    -1.03
                             71%    -1.54    -1.25
```

`db_block` loses less than `db`, and less still when a smaller share of the epoch lies before the
stimulus. If the whole block is raised, not only its pre-stimulus window, the median follows it. Use
`db_block` when a per-trial baseline is clearly worse, keep the pre-stimulus part of the epoch short,
and check the baseline level itself ([below](#which-one)).

## `log`: let the model decide how much of the baseline to remove

Subtraction assumes the post-stimulus level moves one for one with the baseline level. In practice
the two are related much more weakly, and subtraction adds more noise than it removes. With
`mode="log"` the data stay in dB and each trial's baseline level enters the model as a covariate,
whose slope the model estimates instead of fixing it at 1.

```python
from seegma.preprocess import baseline_level_from_db, baseline_normalise
from seegma.stats import design_matrix, ols_tvals, permutation_cluster_glm

log = baseline_normalise(envelope_epochs, times, baseline=win, mode="log")   # or step05_B's 'log' epochs (cfg.baseline_mode)
level = baseline_level_from_db(log, times, win)                       # (n_trials, n_channels)
X, names = design_matrix("detected + intensity + C(block)", trials)   # the block in the design (below)
beta, t, p = ols_tvals(X, log, covariate=level)                   # the slope on the baseline is beta[-1]
res = permutation_cluster_glm(X, log, "detected", adj, names=names, covariate=level,
                              strata=trials["block"].to_numpy())    # shuffled within blocks, as randomised
```

`covariate` also takes a list, for a second quantity that varies across channels and trials (each
trial's count of interictal discharges on the channel): `covariate=[level, ied_load]`, their slopes
last in `beta`.

On conscious_nap's ten patients the slope had a median of 0.10, and the covariate was worth about
1.7 times as many trials; in simulations (40 trials, 1.5 dB difference, 4 independent baseline
samples) power rose from 0.29 to 0.65, at 5 % false positives for both. This requires conditions
interleaved in time, the block in the design (`C(block)`) and the permutation within blocks
(`strata=block`): a contrast the participant produces (hits, confidence, decision time) can follow
the block's level, and with no effect, false positives then reached 0.12 to 0.39 at 0.05 without
`C(block)`. When the
conditions come in blocks and the signal drifts, only `db` keeps false positives at 5 %. Simulations
and real-data check: [technical details](technical_details.md#baselines-the-covariate-on-real-data-and-on-simulations).

## Which one

| test | mode |
|---|---|
| is there a response (post against pre)? | `db`: the subtraction is the test |
| conditions or a regressor, interleaved in time | `log` + covariate, `C(block)` in the design, `strata=block` in the permutation ([decisions](decisions.md#a-task-with-trials)) |
| conditions separated in time (blocks, sessions, before and after a manipulation) | `db` |
| reproducing an earlier analysis | the mode it used (`ratio`, `pct`), stated as inherited |

Then check the reference: compute each trial's mean baseline level in dB before normalising, and
compare it across conditions and blocks. If it differs between the groups you compare, a per-trial
baseline turns that difference into an effect or hides a real one; choose knowingly between
`db_block`, a longer inter-trial interval in the next experiment, or reporting with and without.

step05_B writes `db` unless `cfg.baseline_mode` says otherwise: a name, or a list of them, one
epochs file per mode (`baseline_mode = ['db', 'log']`, then step05_B again). Write the choice in the
plan; report the mode, the window and the unit.

## The window itself

Zero-phase filtering leaks a response starting at 0 slightly before 0. The default window therefore
ends at −0.15 s, and the pipeline sets the end per band from its filters' leak (`baseline_leak`,
5 %): [envelopes.md](envelopes.md#baseline-window).

## The same question for spikes

A multi-unit threshold from the whole channel (`scope="global"`) cannot follow a drifting noise
level; one from each epoch (`"epoch"`) lets a large response raise its own threshold; one from each
epoch's pre-stimulus window (`"prestim"`, the default) follows the drift without that bias
([spikes.md](spikes.md)).
