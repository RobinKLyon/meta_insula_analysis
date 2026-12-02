# Cleaning: channels, trials and discharges

These functions reproduce the measurable part of marking channels and trials by hand, and write
why each one was rejected to a table: read it.

## Bad channels

### In the pipeline: step03

For preprocessed data, the bad channels are those step03 marked
([preprocessing](../preprocessing/README.md#step03-channel-quality)), and step05_B has already left
them out of the bipolar epochs: do not detect them again. The automatic part of step03 is
`reject_channels_by_chunk`:

```python
from seegma.preprocess.data_quality import ChunkRejectConfig, reject_channels_by_chunk

config = ChunkRejectConfig(line_freq=50, thresh_noise_ratio=3, thresh_dead_ratio=0.1,
                           thresh_loud_ratio=10, thresh_line_ratio=1000,
                           bad_chunk_fraction=0.2)                      # the pipeline's values
bad = reject_channels_by_chunk(raw, config)              # raw: an MNE Raw, never loaded whole
```

A contact is rejected when it is bad in more than `bad_chunk_fraction` of the 300 s chunks
(`bad_chunk_sec`). `thresh_loud_ratio` and `thresh_line_ratio` judge nothing when left `None`. With
`path_table`, the verdict of every contact in every chunk is written, which shows when a contact
degrades. Criteria: [technical details](../preprocessing/technical_details.md#automatic-marking);
thresholds: [constants.md](../preprocessing/constants.md#step03-channel-quality).

### Outside the pipeline: robust z across the montage

`detect_bad_channels` works on a plain array. No step runs it, and it has not been compared with
step03 on recordings with known bad contacts: for preprocessed data, step03's marks are the
reference.

```python
from seegma.preprocess import detect_bad_channels

bad, table = detect_bad_channels(data, sfreq, ch_names=ch_names)    # data: (n_channels, n_times)
table.loc[table.bad, ["channel", "reason"]]
```

Each metric is compared across channels by a robust z (median and MAD), so nothing depends on gain
or units. A channel is flagged when one metric's robust z exceeds 5; `reason` says which.

| metric | catches | note |
|---|---|---|
| flat | dead channels | standard deviation below `flat_thresh` (1e-8, in the data's units: MNE returns volts) |
| `log_std`, `ptp` | saturated or noisy channels | one-sided |
| `kurtosis` | rare large excursions | two-sided |
| `spike_rate` | frequently spiking contacts | share of samples beyond 6 robust SD of the channel itself |
| `line_ratio` | mains | measured, not used by default |

No fixed line ratio separates good from bad depth contacts (a good one can sit at 20): add
`line_ratio` to `ChannelRejectConfig(reject_on=...)` only where you have checked it.

![Robust z of each metric for the tutorial's subject 0, with B5-B6 made 80 times too loud](img/bad_channels.png)

Robust z fails when much of the montage is bad (on one dataset the line-ratio z caught 27 of 83
known-bad channels), so `detect_bad_channels` raises above 35 % flagged (`max_bad_fraction`). Then
read the table and decide by hand rather than raise the ceiling.

A montage-wide z also reads anatomy as noise. In anesth_uab (sub-18, 187-195 bipolar channels, 16-20
thalamic), a global robust z of a 100-200 Hz / 1-40 Hz power ratio put the thalamic contacts at a
median z of 22-35, against −0.7 for cortex, and removed 70-94 % of the thalamus (issue #7). That
ratio is not one of the metrics above, and its effect on `log_std` and `ptp` has not been measured.
Where deep and cortical contacts are mixed, give each channel a broad region from the anatomy file:

```python
bad, table = detect_bad_channels(data, sfreq, ch_names=ch_names, groups=regions)   # one label per channel
```

The z is then computed within each region; in anesth_uab this left 0/20 and 1/16 thalamic contacts
flagged, all dead or bridged. A region of fewer than `ChannelRejectConfig.min_group_size` channels
(4), or an unlabelled channel, takes the montage-wide z (`group`, `z_within_group` in `table`).
Small groups give an unstable MAD: in a simulated clean group, at least one channel passes |z| > 5
on a given metric in 8 % of groups of 4, 4 % of 8 and 1 % of 20. Use broad regions (cortex,
thalamus, hippocampus, amygdala).

The metrics are computed after a high-pass at `ChannelRejectConfig.hp_freq` (0.5 Hz, Butterworth
order 4, zero phase), so that slow drift does not inflate SD and peak-to-peak; `hp_freq=None` skips
it. `hf_noise_channels(raw)` gives a second opinion: pyprep's
high-frequency noise detector alone, without interpolation, on windows spread over the recording.

## Bad trials

The rejection criterion must not see the response. One pipeline dropped epochs whose
baseline-normalised envelope exceeded 1.3 times the grand mean at any time, removing the trials with
the largest responses. Another dropped trials with an unstable baseline while testing the signal
against that baseline: the rejected cells averaged −0.67 dB in an early window against +0.08 dB for
those kept. The defaults make both impossible.

`reject_trials` drops a trial on one channel when its broadband peak absolute amplitude exceeds the
contact's median plus 6 robust SD (and, optionally, a fixed `floor_uv`); the trial survives on the
other channels.

```python
from seegma.preprocess import reject_trials

keep, table = reject_trials(broadband_epochs)      # keep: (n_epochs, n_channels) booleans
```

`reject_epochs` gives one verdict per epoch, for multivariate analyses: an amplitude criterion (the
epoch unusable on an unusually large share of channels) and, given an envelope, an envelope criterion on the pre-stimulus window only. Both
functions raise above 30 % of the data dropped. `amplitude_threshold(epochs)` returns autoreject's
cross-validated peak-to-peak threshold as an MNE reject dict (`{'seeg': 0.00016}`, in volts); call
it yourself after `pip install autoreject`, which the seegma environment lacks.

## Interictal discharges

In the pipeline, step03 and step06 detect discharges with AiED on the common average, and step06
proposes the epochs that hold them ([preprocessing](../preprocessing/README.md#step06-bad-epochs)).
Outside it, detect them once as events, then use them to drop trials, flag epochs or compute rates;
the signal is not altered.

```python
from seegma.preprocess import detect_ieds_seeg, ied_channel_rates

pairs = [("A1", "A2"), ("A2", "A3"), ...]          # the bipolar channels of the analysis
spikes, events = detect_ieds_seeg(data, sfreq, contact_names, pairs,
                                  montage="car", detector="janca", n_jobs=8)
rates = ied_channel_rates(spikes, minutes=n_times / sfreq / 60,
                          channels=[f"{a}-{b}" for a, b in pairs])
```

The input is the referential recording; detections are reported on your bipolar pairs. `spikes` has
one row per detection (`channel`, `time_s`); `events` groups detections less than 120 ms apart
across channels.

![Synthetic discharges on A3 and, weaker, A4, detected with Janca's detector on the bipolar montage](img/ied_detections.png)

| argument | value | use |
|---|---|---|
| `detector` | `"janca"` | Janca et al. 2015, *Brain Topography* 28:172-183: 200 Hz, 10-60 Hz band, envelope modelled in sliding 5-s windows; the port fixes a bug that stretched every time by 1.28 at 512 Hz |
| | `"aied"` | Quon et al. 2022, *Clinical Neurophysiology* 133:1-8: template matching then a CNN on a spectrogram; needs `torch` and `torchvision`, weights downloaded on first use |
| `montage` | `"bipolar"` | whether a discharge contaminates the analysed signal; cancels broad-field discharges |
| | `"car"` | more sensitive, for the discharge as an event |
| | `"cmr"` | checks that what `car` shows on many contacts is not one large discharge carried by the average |

Pass only clean contacts to `car` and `cmr`. The detectors disagree on the count: on pink_absence
(common average), AiED fired about half as often as Janca (median 0.92 against 1.70 per contact per
minute), 88 % of its detections were Janca's, and the two ranked contacts alike (median Spearman
0.80). On expert-annotated sleep sEEG they find as many discharges for as many false ones at the
pipeline's thresholds ([benchmarks](../../benchmarks/README.md)). Report the detector and montage.

Use the channel as the unit: over 100+ channels, "a discharge somewhere" is almost continuous
(47-174 events a minute on pink_absence, flagging 70-100 % of trials). `ied_channel_rates` gives
each channel's rate, zeros included. To drop trials, use
`trials_overlapping_ieds(events, onsets_sec, window)` on events from the analysed channels
(`ied_events(spikes[spikes.channel.isin(my_channels)])`).

`detect_ieds_synchronous` (three channels crossing together, from an ECoG project) is not usable on
sEEG: it mostly finds reference artefacts, or chance coincidences on a large bipolar montage.
