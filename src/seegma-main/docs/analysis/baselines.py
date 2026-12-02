"""
What each baseline normalisation does, on synthetic envelopes where the truth is known.

Runs anywhere, needs no data, takes a few seconds:

    python docs/analysis/baselines.py

The numbers quoted in baselines.md are this script's output (deterministic). The envelope of
Gaussian noise is Rayleigh distributed, so that is what each sample is drawn from.
"""

import numpy as np

from seegma.preprocess import baseline_normalise

rng = np.random.default_rng(0)
FS = 64
TIMES = np.arange(-0.6, 0.8, 1 / FS)
BASELINE = (-0.4, -0.15)
AFTER = TIMES > 0.1


def envelope(shape, level=1.0):
    return level * rng.rayleigh(1.0, shape)


def show(title):
    print(f"\n{title}")


# 1. Nothing happens. A good baseline reports "no change" (0 dB, 0 %, ratio 1).
show("1. No response at all: mean after onset")
ep = envelope((5000, 1, TIMES.size))
for mode, truth in (("db", "0 dB"), ("pct", "0 %"), ("ratio", "1"), ("db_block", "0 dB")):
    out = baseline_normalise(ep, TIMES, baseline=BASELINE, mode=mode)
    print(f"  {mode:9s}{out[:, :, AFTER].mean():+8.2f}   (no change would be {truth})")

# 2. The bias of 'pct' depends on how many independent samples the baseline averages.
show("2. 'pct' with no response, by number of independent baseline samples")
for k in (2, 4, 8, 16, 64):
    t = np.arange(k + 10) / 10.0 - k / 10.0
    out = baseline_normalise(envelope((20000, 1, t.size)), t, baseline=(t[0], t[k - 1]), mode="pct")
    print(f"  {k:3d} samples: {out[:, :, t > 0].mean():+6.1f} %")

# 3. The channel's level drifts slowly over the session (twofold), still no response.
show("3. A twofold drift across 2000 trials, no response: first and last quarter after onset")
n = 2000
drifting = envelope((n, 1, TIMES.size)) * np.linspace(1, 2, n)[:, None, None]
for mode in ("ratio", "db"):
    out = baseline_normalise(drifting, TIMES, baseline=BASELINE, mode=mode)
    first, last = out[: n // 4][:, :, AFTER].mean(), out[-n // 4:][:, :, AFTER].mean()
    print(f"  {mode:6s}{first:+7.2f}{last:+7.2f}")

# 4. The same response in two blocks, but the pre-stimulus window is 20 % (1.58 dB) higher in B.
show("4. Same response, pre-stimulus level 1.58 dB higher in block B: B minus A after onset (dB)")
print("  share of the epoch before onset:      db   db_block")
for tmin in (-0.4, -0.6, -1.0, -2.0):
    t = np.arange(tmin, 0.8, 1 / FS)

    def block(pre, n=3000):
        e = envelope((n, 1, t.size))
        e[:, :, t < 0] *= pre
        e[:, :, t >= 0] *= 2.0              # the response: twofold in amplitude, 6 dB
        return e

    a, b = block(1.0), block(1.2)
    ids = np.r_[np.zeros(len(a)), np.ones(len(b))]
    diff = {}
    for mode in ("db", "db_block"):
        out = baseline_normalise(np.concatenate([a, b]), t, baseline=(tmin + 0.05, -0.15),
                                 mode=mode, block_ids=ids)
        diff[mode] = out[ids == 1][:, :, t > 0.1].mean() - out[ids == 0][:, :, t > 0.1].mean()
    print(f"  {-tmin / (0.8 - tmin):>30.0%}{diff['db']:+9.2f}{diff['db_block']:+9.2f}")
