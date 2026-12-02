# From the pipeline's files to a contrast over patients

A guided reading of [from_pipeline.py](from_pipeline.py), from the epochs written by
[step05_B](../preprocessing/README.md#step05_b-bipolar-montage-band-envelopes-and-epochs) and
[step06](../preprocessing/README.md#step06-bad-epochs) to a group test. Its output, quoted below, is
deterministic.

```bash
python docs/analysis/from_pipeline.py             # about a minute, no data
python docs/analysis/from_pipeline.py ~/fake      # the study is built in ~/fake once, and kept
```

The script first builds six fake patients and runs the six preprocessing steps on them; a real
study skips this part. Each patient has ten minutes of recording, 80 trials of two interleaved
conditions `A` and `B`, and two shafts of eight contacts, with two bad contacts on shaft B. Condition
`A` trials get an extra high-gamma burst on the first contacts of shaft A. The anatomy file's `DKT`
column labels shaft A `superiortemporal` (but for its last contact) and shaft B `precentral`.

## 1. The epochs of each patient

Each row of the preproc table is a patient: `CHU_ID` is its folder in `data_path`, `patient_number`
its BIDS number, `anat_file` its anatomy file. A run's epochs are found from their stem:

```python
patients = pd.read_csv(os.path.join(data, "preproc_table.csv"))
for chu_id, number, anat_file in patients[["CHU_ID", "patient_number", "anat_file"]].itertuples(index=False):
    sub = f"sub-{number:02d}"
    # <dest_dir>/<study>_bids/derivatives/<pipeline>/sub-XX/ses-XX/ieeg/<run>_epochs_<trig_epochs>
    stem = os.path.join(bids, "derivatives", "ieeg_preproc", sub, "ses-01", "ieeg",
                        f"{sub}_ses-01_task-smoketask_acq-seeg_run-01_epochs_stim")
    epochs, found = load_epochs(stem, "band-70-110Hz_db", verbose="error")
    db, times = epochs.get_data(), epochs.times           # (n_trials, n_channels, n_times), dB
```

```
sub-01: sub-01_ses-01_task-smoketask_acq-seeg_run-01_epochs_stim-01_band-70-110Hz_db_clean-01-epo.fif
  set 01, decision 01; 80 trials kept of 80, 12 channels, 385 samples at 128 Hz
  metadata: ['trial', 'trigger_added', 'condition']
```

`found` says which set of step05_B and which decision of step06 `load_epochs` read: record it with
the result ([README](README.md#quick-start)). Twelve bipolar channels remain of fourteen, `B04-B06`
bridging the contact step03 rejected. The baseline of a contrast is a decision of the plan
([decisions.md](decisions.md#a-task-with-trials)).

## 2. The trial table

The trial table is the epochs' metadata: one row per epoch kept, with the trial number and the
behavioural columns named in `cfg.py` (`columns_behav`, `events_tsv`). Coded ±0.5, the contrast's
coefficient is `A` minus `B`:

```python
trials = epochs.metadata
trials = trials.assign(a_minus_b=np.where(trials["condition"] == "A", 0.5, -0.5))
X, names = design_matrix("a_minus_b", trials)
beta, _, _ = ols_tvals(X, db)                          # (n_predictors, n_channels, n_times)
in_window = (times >= window[0]) & (times <= window[1])
effect = beta[names.index("a_minus_b")][:, in_window].mean(axis=1)     # one number per channel
```

`window` (0.1 to 0.5 s) is fixed in the plan before looking at the results
([decisions.md](decisions.md#the-plan)). The test within one patient is `permutation_cluster_glm` on
the same `X` and `db` ([tutorial](tutorial.md#3-within-one-patient-cluster-test-over-channels-and-time)).

## 3. The region and the position of each channel

Contact positions are in the BIDS `*_electrodes.tsv` (mm; the space is in the file name), regions in
the anatomy file. A bipolar channel's position is the midpoint of its contacts; its region is a
choice of the analysis. Here a channel gets a region when both its contacts carry that label:

```python
def contact_key(name):
    """'A01' -> 'A1': the contact as `parse_bipolar` and `bipolar_midpoints` name it (None for a
    name that is no contact of a shaft: a scalp channel)."""
    match = re.fullmatch(r"([A-Za-z]+'?)(\d+)", str(name))
    return f"{match.group(1)}{int(match.group(2))}" if match else None


def channel_anatomy(ch_names, anat_path, electrodes_tsv):
    """(region of each bipolar channel, its MNI coordinates). A channel is given a region when its
    two contacts carry the same label, 'n/a' otherwise; its position is the midpoint of the two."""
    from seegma.io.tables import read_anat_table
    from seegma.stats.adjacency import parse_bipolar
    from seegma.viz import bipolar_midpoints

    anat = read_anat_table(anat_path)                                  # Contact, MNI, DKT ...
    label = {contact_key(c): r for c, r in zip(anat["Contact"], anat["DKT"])}
    positions = pd.read_csv(electrodes_tsv, sep="\t")                  # written by step04, in mm
    coords = {contact_key(n): xyz for n, *xyz in positions[["name", "x", "y", "z"]].itertuples(index=False)}
    roi = []
    for ch in ch_names:
        shaft, low, high = parse_bipolar(ch)
        a, b = label.get(f"{shaft}{low}"), label.get(f"{shaft}{high}")
        roi.append(a if a is not None and a == b else "n/a")
    return np.array(roi), bipolar_midpoints(ch_names, coords)
```

```
channel              roi      x     y   z  effect
A01-A02 superiortemporal -56.75 -20.0 8.0    2.00
A02-A03 superiortemporal -53.25 -20.0 8.0    1.86
A03-A04 superiortemporal -49.75 -20.0 8.0   -0.46
A04-A05 superiortemporal -46.25 -20.0 8.0   -0.39
A05-A06 superiortemporal -42.75 -20.0 8.0    0.33
A06-A07 superiortemporal -39.25 -20.0 8.0    0.26
A07-A08              n/a -35.75 -20.0 8.0    0.43
B01-B02       precentral -56.75   2.0 8.0    0.39
B02-B03       precentral -53.25   2.0 8.0    0.35
B03-B04       precentral -49.75   2.0 8.0    0.66
B04-B06       precentral -44.50   2.0 8.0    0.78
B06-B08       precentral -37.50   2.0 8.0   -0.16
```

`A07-A08` straddles two regions and gets none. `read_anat_table` reads anatomy files from any tool,
contacts only (`kind="bipolar"` reads the pairs an IntrAnat export lists). The coordinates feed
`brain_values` and `channel_adjacency(..., mode="mni")` ([figures.md](figures.md)); before pooling
them across patients, check that the space in the file name is a template, not the patient's own T1.

## 4. One row per channel, the patient as the group

```python
rows.append(channel_table(effect, [sub] * len(effect), epochs.ch_names, roi=roi,
                          x=mni[:, 0], y=mni[:, 1], z=mni[:, 2]))
...
table = pd.concat(rows, ignore_index=True)
```

```
channel table: 72 rows, columns ['subject', 'channel', 'effect', 'roi', 'x', 'y', 'z', 'channel_uid']
                  n_channels  n_subjects  mean_effect
roi
n/a                        6           6        0.148
precentral                30           6        0.135
superiortemporal          36           6        0.624
```

`channel_uid` keeps apart the `A01-A02` of two patients. Any other value per channel goes in as a
column (a standard error for `weights=`, the coordinates here). Count the patients per region: their
number, not that of the channels, decides what the group test can find
([inference.md](inference.md#across-patients-the-mean-of-a-region)).

## 5. The group test

```python
declared = table[table["roi"].isin(["superiortemporal", "precentral"])]
out = group_signflip(declared, n_perms=5000, seed=0)
```

```
             roi  n_channels  n_subjects  estimate_signflip  p_signflip  p_signflip_min  p_fdr  p_fwe  significant
      precentral          30           6             0.1350      0.3125          0.0312 0.3125 0.4062        False
superiortemporal          36           6             0.6242      0.0312          0.0312 0.0625 0.0312         True
```

Only the regions declared in the plan are tested and corrected over
([decisions.md](decisions.md#the-correction-scheme-the-same-for-every-study)). The superior temporal
region reaches the smallest p six patients allow; its estimate, 0.62 dB, averages six channels of
which two carry the burst. The columns: [statistics.md](statistics.md#across-patients); which
correction to declare: [inference.md](inference.md).

## What the synthetic study does not exercise

- Electrode names that differ between the recording and the anatomy file: step01 writes each contact
  under the anatomy file's name, so the channels of the epochs match the anatomy file.
- A localisation anatomy file has one column per atlas
  ([localisation](../localisation/reference.md)): the plan fixes the column, and the rule for a
  channel whose contacts differ.
- Several runs or sessions: read each run's stem and concatenate a patient's trials before the model.
- A night has no epochs files: use `load_night_epochs` ([README](README.md#quick-start)).
