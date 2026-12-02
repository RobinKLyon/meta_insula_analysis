# Upgrading the pipeline

## Adding a data format

The pipeline reads `.TRC` (Micromed), `.dat` (BCI2000), `.edf`, `.vhdr` (BrainVision), `.fif` and
Neuralynx folders (`.ncs`, [seegma/io/neuralynx.py](../../library/seegma/io/neuralynx.py)). The
registry in [library/seegma/io/formats.py](../../library/seegma/io/formats.py) maps each file
extension to four functions, `header`, `read_chunk`, `annotations` and `validate` (a check of
`read_chunk` against an independent reference reader), plus an optional `clock_drift` for a format
that records the PC clock. Its docstring gives their signatures and the keys `header` must return
(`format`, `ch_names`, `sfreq_per_ch`, `unit_per_ch`, `n_samples_per_ch`, `meas_date`). step01, its
crop preview and [functions/check.py](../../preprocessing/functions/check.py) read recordings only
through this module (`parse_source_header`, `read_source_chunk`..., `supported_formats()`), so a new
format needs one call to `register_format` and no change to the steps. A format that records a
folder (Neuralynx: one file per channel) also passes `recording_of` and `runs`, so that
`source_recordings` lists the folder's runs among the session's recordings.

- **mne reads it lazily** (its `mne.io.read_raw_*` reader honours `preload=False`): add one line at
  the bottom of `formats.py`, e.g. `register_format('.cnt', **mne_lazy_entry('read_raw_cnt', 'Neuroscan'))`.
  First check on a large file that memory stays low with `preload=False`: mne's EDF reader, for
  instance, allocates the whole recording as soon as the file has annotations, which is why `.edf`
  has its own reader.
- **mne cannot read it, or not lazily**: write `library/seegma/io/<format>.py` with the four
  functions, modelled on [edf.py](../../library/seegma/io/edf.py) or
  [micromed.py](../../library/seegma/io/micromed.py), and register them at the bottom of
  `formats.py` through `_deferred(...)`, so that the format's dependency is imported only when such a
  file is read. `read_chunk` must read only the requested window from disk: step01 relies on it to
  copy a night in bounded memory. A channel counts as a voltage, and is cleaned, only if
  `seegma.preprocess.cleaning.voltage_unit_factor` knows its unit (`uV`/`muV`/`µV`, `mV`, `V`);
  otherwise it is copied as recorded.
- **the reader needs settings from cfg.py, or rests on GPL code**: keep it in
  `preprocessing/functions/`, as [bci2000.py](../../preprocessing/functions/bci2000.py) does for
  `.dat`. It registers itself on import, and step01 registers it again with the study's settings
  (`register_dat_reader`, called in [functions/step01.py](../../preprocessing/functions/step01.py)).

The annotation descriptions must be the trigger numbers or the trigger names of
`cfg.original_mapping`, so that step02 finds the triggers (`seegma.triggers.events_from_annotations`
tries both). Add a test on a small
file to [tests/test_io_formats.py](../../tests/test_io_formats.py), like
`test_mne_lazy_format_reads_windows_and_annotations`, and add the extension to the formats listed in
[README.md](README.md#data-organization) and in the `formats.py` docstring.

## Reading the amplifier filters of a format

step04 writes the amplifier filters to `ieeg.json` (`HardwareFilters`) and to `low_cutoff` /
`high_cutoff` in `channels.tsv`: from the recording when its format has a reader for them, else from
`cfg.hardware_filters` (`seegma.bids.hardware_filters`). Readers exist for `.trc` (header), `.edf`
(prefiltering field, `HP:0.1Hz LP:75Hz`), `.vhdr` (the header's channel table) and `.ncs` (the
`DspLowCut` / `DspHighCut` header fields). `.fif` has none, as its `info['highpass']` /
`['lowpass']` may hold software filters. `.dat` has none, as BCI2000 has no standard field: each
acquisition module declares its own parameters, or none (the UAB's NatusADC module writes none).
Look for yours in the `Source:...` lines of the Parameter Definition section of the header, read
into `header['params']` by `parse_dat_header`.

To add a reader, write a function `(filepath) -> filters` that reads the header only, and pass it as
`hardware_filters=` to `register_format` (for `.dat`, in `register_dat_reader` of
[functions/bci2000.py](../../preprocessing/functions/bci2000.py)). It returns the filters as
`cfg.hardware_filters` declares them:

```python
{'HighPass': 0.15, 'LowPass': None}   # Hz; None: not engaged; a filter left out: not stated
```

or `None` when the file states nothing, and raises on a file it cannot read, so that the BIDS
dataset is never written without filters the recording states. For a per-channel setting, pass one
value per data channel to `seegma.io.formats.filter_of_most_channels` (Hz, 0 for not engaged, None
for not stated): it keeps the setting most channels share, since marker and polygraphy channels
carry their own. The simplest model is `read_edf_hardware_filters` in
[edf.py](../../library/seegma/io/edf.py); test it on a small header, like
`test_the_prefiltering_field_gives_the_hardware_filters` in
[tests/test_io_edf.py](../../tests/test_io_edf.py).
