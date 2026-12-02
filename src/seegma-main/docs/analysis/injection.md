# Turning a null into a bound

A null has no ground truth behind it: the region may be silent, or the analysis blind. Signal
injection adds a scaled copy of a known response to the real data, reruns the identical test, and
finds the smallest amplitude recovered with a given probability. "Nothing" becomes "nothing above
X dB". The noise is the real recording, with its 1/f, artefacts and trial counts.

## The power curve

```python
from seegma.stats import detection_threshold, injection_curve, projection_gains

def test(planted, rng):
    """Exactly the test used on the real data; True when significant."""
    ...

gains = projection_gains(measured_trials, template)
curve = injection_curve(db, template, trials=hit_trials, channels=quiet_channels, test=test,
                        amplitudes=[0.0, 0.1, 0.2, 0.4, 0.8], n_reps=50, gains=gains)
detection_threshold(curve, power=0.8)
```

`template` is the response shape over time (or channels × time); with a template peaking at 1, the
amplitude is the peak in the data's units. The response is added to the chosen trials and channels
only (for detected versus missed, plant into the detected ones). `test` takes the planted data and a
random generator, and must be the identical test, channel selection and correction included. When
the curve never reaches the requested power, `detection_threshold` returns NaN: the null is then
uninformative, not a bound. The tutorial's `test` is a complete example.

![The tutorial's injection on the silent shaft B](img/injection_curve.png)

## Plant a response that varies like a real one

A constant added to every trial has no trial-to-trial variance, so the statistic grows without bound
and the bound comes out meaninglessly small. `projection_gains(trials, template)` measures each real
trial's gain as its projection on the template; passed to `injection_curve`, each planted trial gets
a gain drawn from them. Amplitude 1 then means "the response with its own variability". Reference
the measured trials as the tested quantity is referenced.

## FIR models

For an FIR model fitted by ordinary least squares ([fir.md](fir.md)), injection needs no refit: the
model is linear in the data and its design depends only on event timing.
`fir_event_weights(X, contrast, template, event_samples)` gives each event's weight, and
`fir_injection_curve(observed, weights, gains, test, amplitudes)` adds the change to each subject's
observed contrast and reruns the group test. This fails with a data-chosen ridge penalty.

For a group-level minimum detectable effect, use `center=True, bootstrap=True`. With about twenty
subjects, drawn gains barely change each subject's injected effect, so without resampling the power
is a step function of where the observed mean sits (on pink_absence, a null at +0.042 dB, p = 0.24,
became "80 % power at 0.04 dB"). Centring removes the lean; resampling subjects restores sampling
variability.

## A null, or fewer trials?

Contrast A is significant; its restricted version B (fewer conditions, fewer patients, one state) is
not. `subsample_power(labels, test, target_n)` draws `target_n` trials from A, keeping B's condition
proportions (`strata`), and reports how often A still passes. If A rarely survives at B's trial
count, B's null says nothing about the effect.
