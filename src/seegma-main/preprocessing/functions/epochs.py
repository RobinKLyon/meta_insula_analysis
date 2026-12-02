"""Step05: bipolar montage, band envelopes and, for a recording with a task, epochs.

What step05_B does for a recording WITHOUT a task (cfg.has_task False, a sleep night), over all the
runs of the night:

    night_period            first of all, for every night: its baseline period (night_baseline.py)
    session_bad_channels    the channels bad in at least one run of a session, left out of all of them
    good_contacts           the good sEEG and ECoG contacts of each run, not loaded
    montage_on_disk         notch_line_noise and the montage (bipolar_reference, or the common average
                            of an ECoG type), as for a task, kept on disk (seegma.io.ondisk): a night
                            is never held in memory
    continuous_band_db      first pass: each band on the whole run, neither epoched nor cut - the
                            mean of its sub-bands in dB (seegma.preprocess.envelope) -, kept on disk,
                            and its sum per channel over the baseline period added up
                            (add_segments_to_night_sums)
    subtract_night_mean     second pass: each band minus its mean over the period per channel
                            (night_means) - 'db' with that period as its baseline -, or minus its
                            sliding mean (seegma.preprocess.baseline.sliding_mean)

What step05_B does for a recording with a task, in the order it does it (see
step05_B_referencing_filtering.py):

    read_epoching_events    the events to epoch on, from events.tsv (step04): those of
                            cfg.trig_epochs in a good trial, with their trial and the behavioural
                            columns of cfg.events_tsv as metadata
    select_meta_trials      the trials cfg.trials_meta keeps
    pair_baseline_events    with cfg.baseline_trig: the event of each trial to take the baseline
                            around (its stimulus, for epochs locked to the response)
    notch_line_noise        the line frequency and its harmonics, on the continuous recording
    bipolar_reference       neighbouring contacts of the same electrode, bad contacts left out
    baseline_window         for ONE entry of cfg.freqs: its baseline window, ending before the
                            leak of its filters (cfg.baseline, cfg.baseline_min, cfg.baseline_leak)
    band_epochs             for ONE entry of cfg.freqs: the Hilbert envelope of each of its
                            sub-bands, epoched, baseline-normalised (cfg.baseline_mode), then
                            averaged

Only the first three, good_contacts, the temporary files of the continuous signals
(continuous_tmp: removed once a run is done or failed) and the disk a night needs
(night_disk_needed), the JSON written beside each band file (write_band_sidecar: the baseline window
as resolved, the filters) and the numbered sets of epochs (new_epochs_set, log_epochs_set,
last_epochs_set) are here; a band is named by paths.band_label, cfg.freqs is checked by
_cfg_defaults.check_freqs. The signal processing is in the library - notch_line_noise in
seegma.preprocess.cleaning, bipolar_reference in seegma.preprocess.referencing,
baseline_window in seegma.preprocess.baseline, band_epochs in seegma.preprocess.envelope -
and step05_B calls it with the cfg values.

cfg.freqs is a list of BANDS, each a list of (low, high) Hz SUB-BANDS:

    freqs = [[(1, 6)],                                   # a band of one sub-band: its envelope
             [(70, 90), (80, 100), ..., (130, 148)]]     # a band of several: their mean

Every band is analysed separately and written to its own epochs file, one per normalisation of
cfg.baseline_mode. A band of several sub-bands is the high-gamma recipe: each sub-band is normalised
by its own baseline BEFORE they are averaged, so that the 1/f spectrum does not let the lowest one
dominate the mean.

cfg.baseline_mode names the normalisation, or a list of them (seegma.preprocess.baseline):
    'ratio'     divided by the baseline mean over ALL the trials, per channel (a ratio, 1 = baseline)
    'db'        in dB (20 log10 of the amplitude), minus each trial's own baseline (0 = baseline)
    'db_block'  in dB, minus the median of the block of trials the epoch belongs to (0 = baseline);
                the blocks are the groups of events cfg.min_inter_bloc apart. cfg.baseline is not used
    'pct'       percent change from each trial's own baseline. Biased: kept to reproduce old results
    'log'       in dB, NO baseline subtracted: the baseline level enters the model as a covariate
                instead (seegma.preprocess.baseline_level_from_db; docs/analysis/baselines.md)

The envelopes are computed on the CONTINUOUS recording and epoched afterwards: filtering short
epochs would put an edge transient at every trial onset. The filters are seegma'
(seegma.preprocess.sub_band_envelope: Butterworth band-pass in second-order sections, zero
phase, Hilbert amplitude), of order cfg.filter_order.

A zero-phase filter smears a response backwards in time, the more so as its band is narrow. The
baseline of each band therefore ends where the filter leak is still below cfg.baseline_leak of the
response (seegma.preprocess.suggest_baseline_window, measured for this band, order and rate);
cfg.baseline gives its start, and cfg.baseline_min the shortest baseline accepted.

cfg.baseline is relative to the events epoched, unless cfg.baseline_trig names another trigger: the
baseline of each trial is then taken around ITS event of that trigger, while the epoch stays locked
to cfg.trig_epochs. For epochs locked to the response (a movement onset, a click), the window before
the epoched event lies in the decision, after the stimulus, and depends on the condition and the
reaction time; cfg.baseline_trig = 'stim_onset' takes it before the stimulus of the same trial. The
window is then read on the continuous envelope, trial by trial, since its delay to the epoched event
varies, and need not lie in cfg.epoch_interval.
"""
from ._common import *  # shared imports (os, np, pd, mne, setup_logger, re, ...)
import hashlib
import json
from mne_bids import read_raw_bids
import glob
from contextlib import contextmanager
from seegma.naming import CONTACT_TYPES
from seegma.io.epochs import epochs_sets, last_epochs_set as io_last_epochs_set, read_sets
from .behavior import select_trials
from .channel_quality import get_latest_channels_removed, write_bad_channels_session

__all__ = ['read_epoching_events', 'select_meta_trials', 'pair_baseline_events', 'good_contacts',
           'continuous_tmp_path', 'remove_continuous_tmp', 'continuous_tmp', 'night_disk_needed',
           'output_bytes', 'band_sidecar_path', 'write_band_sidecar', 'read_band_sidecar', 'epochs_set_stem',
           'epochs_sets_log_path', 'epochs_set_numbers', 'last_epochs_set', 'new_epochs_set',
           'file_fingerprint', 'events_fingerprint', 'set_cell', 'matching_set', 'write_set_row',
           'epochs_set_for', 'check_sleep_stages_unchanged', 'log_epochs_set', 'remove_set_files',
           'session_bad_channels']


# ======================================================================
# Which events, and which behaviour goes with them
# ======================================================================

def read_epoching_events(log_path, paths, events_id, events_tsv=None):
    """The events to epoch on, and their metadata, from the events.tsv of the BIDS dataset.

    Those of `events_id` (the triggers of cfg.trig_epochs, triggers.get_trig_epoch_id) in a good
    trial (trial_status, written by step02 and step04): a catch trigger, a training or rejected
    trial, an event of no trial are never epoched. Returns
    (events_df, metadata): events_df holds sample, onset, value (the code) and trial_type (the
    trigger name); metadata the trial number, trigger_added (True when step02 rebuilt the trigger
    from the behaviour, see its *_trigger_corrections.csv - epochs[~epochs.metadata.trigger_added]
    leaves those trials out) and the behavioural columns of `events_tsv` (cfg.events_tsv)['columns'],
    one row per event.
    """
    logger = setup_logger('functions - read_epoching_events', log_path)
    tsv = paths['bids'].copy().update(suffix='events', extension='.tsv').fpath
    table = pd.read_csv(tsv, sep='\t', na_values=['n/a'], keep_default_na=False)
    if 'trial_status' not in table:
        logger.error(f'{tsv} has no trial_status column: written by an older step04')
        raise ValueError(f'{tsv} does not say which trial each event belongs to: it was written before '
                         f'this version. Run step02 and step04 again, then this step.')
    names = list(events_id)
    chosen = table[table['trial_type'].isin(names) & (table['trial_status'] == 'good')]
    left = table[table['trial_type'].isin(names) & (table['trial_status'] != 'good')]
    if len(left):
        logger.info(f'{len(left)} event(s) of {names} not in a good trial, not epoched: '
                    f'{left["trial_status"].fillna("n/a").value_counts().to_dict()}')
    if chosen.empty:
        logger.error(f'No event of {names} in a good trial in {tsv}')
        raise ValueError(f'No event of cfg.trig_epochs {names} in a good trial in {tsv}.')
    columns = list((events_tsv or {}).get('columns') or {})
    missing = [c for c in columns if c not in table]
    if missing:
        logger.error(f'cfg.events_tsv columns {missing} absent from {tsv}')
        raise ValueError(f'cfg.events_tsv names the column(s) {missing}, absent from {tsv}: run step04 '
                         f'again since cfg.events_tsv changed.')
    chosen = chosen.sort_values('sample').reset_index(drop=True)
    metadata = chosen[['trial'] + columns].copy()
    metadata['trial'] = metadata['trial'].astype(int)
    # events.tsv of an older step04 has no correction column: every trigger as recorded
    added = (chosen['correction'] == 'added') if 'correction' in chosen else pd.Series(False, index=chosen.index)
    metadata.insert(1, 'trigger_added', added.to_numpy())
    if added.any():
        logger.warning(f'{int(added.sum())} of the events to epoch were rebuilt from the behaviour '
                       f'(step02 trigger corrections): metadata trigger_added is True for them')
    logger.info(f'{len(chosen)} events of {names} to epoch; metadata: {list(metadata.columns)}')
    return chosen, metadata


def select_meta_trials(log_path, events_df, metadata, expression=None):
    """Keep the trials `expression` (cfg.trials_meta) selects - a pandas query on the metadata, e.g.
    "Condition != 'catch'" - in the events and the metadata together, so that they stay aligned.
    None or empty keeps them all."""
    if not expression:
        return events_df, metadata
    indexed = metadata.assign(_row=np.arange(len(metadata)))
    kept = select_trials(log_path, indexed, expression, 'trials_meta', 'meta')['_row'].to_numpy()
    return events_df.iloc[kept].reset_index(drop=True), metadata.iloc[kept].reset_index(drop=True)


def pair_baseline_events(log_path, paths, events_df, metadata, baseline_trig):
    """The sample of the event each epoch takes its baseline around: for each event of `events_df`
    (read_epoching_events), the last `baseline_trig` (cfg.baseline_trig, a trigger name) event before
    it in the SAME trial (the trial column of events.tsv). An event without one - its trial has none
    before it - is left out and logged: its baseline is never taken around the epoched event instead,
    nor around an event of another trial. Returns (events_df, metadata, samples), the first two
    without those events, the samples aligned with them."""
    logger = setup_logger('functions - pair_baseline_events', log_path)
    tsv = paths['bids'].copy().update(suffix='events', extension='.tsv').fpath
    table = pd.read_csv(tsv, sep='\t', na_values=['n/a'], keep_default_na=False)
    base = table[table['trial_type'].astype(str).str.lower() == str(baseline_trig).lower()]
    if base.empty:
        logger.error(f'No event {baseline_trig} (cfg.baseline_trig) in {tsv}')
        raise ValueError(f'cfg.baseline_trig = {baseline_trig!r}: no event of that name in {tsv} '
                         f'(trial_type column). Name a trigger of cfg.original_mapping.')
    base = base.dropna(subset=['trial'])
    samples, delays = np.full(len(events_df), -1), np.full(len(events_df), np.nan)
    for i, (trial, sample, onset) in enumerate(zip(events_df['trial'], events_df['sample'],
                                                   events_df['onset'])):
        before = base[(base['trial'] == trial) & (base['sample'] <= sample)]
        if len(before):
            last = before.loc[before['sample'].idxmax()]
            samples[i], delays[i] = int(last['sample']), onset - last['onset']
    paired = samples >= 0
    if not paired.any():
        logger.error(f'No event to epoch has a {baseline_trig} event before it in its trial')
        raise ValueError(f'No event to epoch has an event {baseline_trig!r} (cfg.baseline_trig) before '
                         f'it in its trial, in {tsv}.')
    if not paired.all():
        logger.warning(f'{int((~paired).sum())} event(s) without a {baseline_trig} event before them '
                       f'in their trial, so without a baseline: left out (trials '
                       f'{metadata["trial"][~paired].tolist()})')
    logger.info(f'Baseline around {baseline_trig}: {int(paired.sum())} events paired, '
                f'{np.nanmin(delays):.3f} to {np.nanmax(delays):.3f} s before the event epoched')
    return (events_df[paired].reset_index(drop=True), metadata[paired].reset_index(drop=True),
            samples[paired])



# ======================================================================
# The bipolar signal of a run
# ======================================================================

def good_contacts(log_path, paths, exclude=()):
    """The good sEEG and ECoG contacts of the BIDS dataset (step04), NOT loaded: the bad channels of
    channels.tsv and `exclude` left out."""
    logger = setup_logger('functions - good_contacts', log_path)
    logger.info(f"Reading {paths['ieeg'].fpath}", extra={'to_console': False})
    raw = read_raw_bids(paths['ieeg'], verbose='error')
    raw.info['bads'] = sorted(set(raw.info['bads']) | (set(exclude) & set(raw.ch_names)))
    raw.pick(list(CONTACT_TYPES), exclude='bads')
    return raw


def continuous_tmp_path(paths, name):
    """A temporary file of the continuous signals of this run (step05_B, step06), beside its outputs:
    <continuous>_<name>_tmp.npy."""
    return f"{paths['continuous']}_{name}_tmp.npy"


def remove_continuous_tmp(log_path, paths):
    """Remove the temporary files of the continuous signals of this run (continuous_tmp_path): those
    left by a run of step05_B or step06 that was stopped, before anything is computed again, and its
    own once done or failed."""
    removed = glob.glob(f"{paths['continuous']}_*_tmp.npy")
    for path in removed:
        os.remove(path)
    if removed:
        setup_logger('functions - remove_continuous_tmp', log_path).info(
            f'Temporary files removed: {[os.path.basename(p) for p in removed]}', extra={'to_console': False})


@contextmanager
def continuous_tmp(log_path, paths):
    """The temporary files of the continuous signals of a run (continuous_tmp_path): those a stopped
    run of a step left removed on entry, its own on exit, done or failed."""
    remove_continuous_tmp(log_path, paths)
    try:
        yield
    finally:
        remove_continuous_tmp(log_path, paths)


def night_disk_needed(sizes, n_bands, n_baselines, decim=1):
    """The bytes a night of step05_B takes on disk at its peak, from `sizes`, the float32 size of the
    good contacts of each run (a bipolar signal takes at most that, a band that over `decim`, the
    envelopes being down-sampled): each band of each run, kept from the first pass to the second (the
    mean of the night needs every run); the bipolar signal of one run in the first pass, or its sliding
    reference in the second; and the outputs, the bipolar signal and one file per band and baseline of
    each run.

    >>> from functions.epochs import night_disk_needed
    >>> night_disk_needed([10, 20], n_bands=2, n_baselines=2)
    250
    >>> night_disk_needed([10, 20], n_bands=2, n_baselines=2, decim=2)
    160
    """
    return int(round(sum(sizes) * n_bands / decim + 2 * max(sizes)
                     + sum(sizes) * (1 + n_bands * n_baselines / decim)))


def output_bytes(patterns):
    """The bytes the files matching `patterns` (glob) take now: outputs a new run of the step writes
    over, whose space it gets back."""
    return sum(os.path.getsize(path) for pattern in patterns for path in glob.glob(pattern))


def band_sidecar_path(epochs_path):
    """The JSON next to a band epochs file of step05_B: <...>-epo.fif -> <...>-epo.json."""
    return re.sub(r'-epo\.fif$', '', epochs_path) + '-epo.json'


def write_band_sidecar(epochs_path, sub_bands, mode, baseline, filter_order, sfreq, baseline_trig=None,
                       downsampling=None):
    """Write what a band epochs file was made with, as data rather than in its description: the
    sub-bands, the normalisation, the baseline window as RESOLVED for this band (its end measured
    from the filter leak when cfg.baseline ends in None) and the trigger it is relative to
    (cfg.baseline_trig; None: the event epoched), the filters and the rate of the epochs, with how the
    envelope was down-sampled to it (`downsampling`, seegma.preprocess.envelope.downsampling_record;
    None: at the rate of the signal). An analysis that re-references, or a methods section, reads it
    here rather than from the step05_B log.

    >>> import os, tempfile
    >>> from functions.epochs import write_band_sidecar, read_band_sidecar
    >>> path = os.path.join(tempfile.mkdtemp(), 'run_band-70-148Hz_db-epo.fif')
    >>> write_band_sidecar(path, [(70, 90), (130, 148)], 'db', (-0.5, -0.04), 4, 512.0)
    >>> read_band_sidecar(path)['baseline_s']
    [-0.5, -0.04]
    """
    info = {'sub_bands_hz': [[float(lo), float(hi)] for lo, hi in sub_bands],
            'baseline_mode': mode,
            'baseline_s': [float(baseline[0]), float(baseline[1])],
            'baseline_trig': baseline_trig,
            'filter': {'type': 'butterworth', 'order': int(filter_order), 'phase': 'zero',
                       'envelope': 'hilbert amplitude, sub-bands normalised then averaged'},
            'sfreq_hz': float(sfreq),
            'downsampling': downsampling}
    with open(band_sidecar_path(epochs_path), 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)


def read_band_sidecar(epochs_path):
    """What write_band_sidecar wrote for this epochs file; None when there is none (step05_B of a
    version before 2026-10-06)."""
    path = band_sidecar_path(epochs_path)
    if not os.path.isfile(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ======================================================================
# The numbered sets of epochs of a task
# ======================================================================
# A set of epochs is numbered: <epochs>-NN_raw-epo.fif and one <epochs>-NN_<band>_<mode>-epo.fif per
# band and normalisation, NN 01, 02... Their names cannot carry every setting they were made with (the
# window of the epochs, of the baseline...): <epochs>_sets.tsv lists them, one row per set, with the
# code and the input they were made from. A run of step05_B whose settings are ALL those of a set on
# disk writes that set again; any other writes a new one, the sets on disk staying as they are.
# step06 works on the last set, its decisions named after it.

def epochs_set_stem(paths, number):
    """The stem of set `number` ('02') of the epochs of a run: <epochs>-02."""
    return f"{paths['epochs']}-{number}"


def epochs_sets_log_path(paths):
    """What each set of epochs of a run was made with, one row per set: <epochs>_sets.tsv."""
    return f"{paths['epochs']}_sets.tsv"


def epochs_set_numbers(paths):
    """The numbers of the sets of epochs on disk for this run, in order ('01', '02'...)."""
    return epochs_sets(paths['epochs'])


def last_epochs_set(paths):
    """The number of the last COMPLETE set of epochs of this run: on disk, and described in
    <epochs>_sets.tsv - its row is written once every file of the set is, so a set step05_B left half
    written (stopped before its end, and its files not removed: remove_set_files) is never taken.
    FileNotFoundError when step05_B wrote none. The rule is seegma.io.epochs.last_epochs_set, the one an
    analysis reads the epochs by."""
    return io_last_epochs_set(paths['epochs'])


def new_epochs_set(paths):
    """The number of the set a new run of step05_B writes: the one after the last ('01' first)."""
    numbers = epochs_set_numbers(paths)
    return str(int(numbers[-1]) + 1 if numbers else 1).zfill(2)


def file_fingerprint(path):
    """The size and the time of last change of a file - '1234 bytes, 2026-10-16 10:03:12' -: written
    again (step04 run again), the input of a set is another one, even when its content is the same."""
    stat = os.stat(path)
    return f"{stat.st_size} bytes, {datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')}"


def events_fingerprint(events, metadata):
    """A short hash of the events epoched (sample, value) and of their metadata (the trials and their
    behaviour): another trial, or a behavioural value changed in events.tsv, gives another one."""
    digest = hashlib.sha1(np.ascontiguousarray(events, dtype=np.int64).tobytes())
    digest.update(metadata.to_csv(index=False).encode('utf-8'))
    return digest.hexdigest()[:12]


def _set_cell(value):
    """A setting as <epochs>_sets.tsv holds it, and as it is compared: a text, '' for None, a value
    that is not a string, a number or a boolean in JSON."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return ''
    if isinstance(value, (str, bool, int, float)):
        return str(value)
    return json.dumps(value, default=str)


set_cell = _set_cell      # for step05_A, which compares the settings of SleepSEEG by it


def matching_set(log_path, registry, on_disk, settings, next_number, fits=None, what='set of epochs'):
    """(number, same): the set of the table `registry` whose files are on disk (`on_disk`, its
    numbers) made with exactly `settings` ({name: value}, every setting compared, the code and the
    input among them) - and for which `fits(row)` holds, when given - and True: step05_B writes its
    files again. Else `next_number` and False. A set on disk without a row (made before 2026-10-16) is
    never taken: what it was made with is not known."""
    logger = setup_logger('functions - matching_set', log_path)
    cells = {name: _set_cell(value) for name, value in settings.items()}
    for _, row in read_sets(registry).iterrows():
        if (row['set'] in on_disk and all(name in row.index and row[name] == cell for name, cell in cells.items())
                and (fits is None or fits(row))):
            logger.info(f"{what.capitalize()} {row['set']} was made with the same settings: its files are "
                        f"written again")
            return row['set'], True
    logger.info(f'A new {what}: number {next_number}')
    return next_number, False


def write_set_row(log_path, registry, number, settings, what='set of epochs', date=None, commit=None):
    """Write the row of set `number` in the table `registry`, replacing the one it had: the set, the
    date, the commit of the code (tracking.code_version, recorded, not compared) and what it was made
    with, `settings` {name: value}, one column each (_set_cell; n/a for None). A setting the other rows
    lack is a new column, n/a for them. `date` and `commit` given: those of a set made earlier, that
    a table of sets describes afterwards (step05_A, a scoring made before its sets)."""
    from .tracking import code_version
    logger = setup_logger('functions - write_set_row', log_path)
    # the commit, for the record: not a setting (the code is compared by its content, code_fingerprint)
    row = {'set': number, 'date': date or datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
           'commit': commit or code_version(),
           **{name: _set_cell(value) for name, value in settings.items()}}
    table = read_sets(registry)
    table = table[table['set'] != number]
    out = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    out = out.sort_values('set', key=lambda numbers: numbers.astype(int), kind='stable')
    out.replace('', np.nan).to_csv(registry, sep='\t', index=False, na_rep='n/a')
    logger.info(f'{what.capitalize()} {number} described in {registry}', extra={'to_console': False})


def epochs_set_for(log_path, paths, settings):
    """(number, same) of the set of epochs of a task to write (matching_set): that made with exactly
    `settings` and True, else the next number (new_epochs_set) and False."""
    return matching_set(log_path, epochs_sets_log_path(paths), set(epochs_set_numbers(paths)), settings,
                        new_epochs_set(paths))


def check_sleep_stages_unchanged(log_path, paths, number):
    """Warn when the table of step05_A (paths['sleep_stages']) is no longer the one set `number` of
    epochs took its stages from (<epochs>_sets.tsv, sleep_stages_input): step05_A was run again, and
    the stages in the metadata of the epochs are those of the earlier scoring. True when it changed.
    `paths` is that of the run, before its 'epochs' is the stem of a set (epochs_set_stem)."""
    logger = setup_logger('functions - check_sleep_stages_unchanged', log_path)
    sets = read_sets(epochs_sets_log_path(paths))
    row = sets[sets['set'] == number] if len(sets) else sets
    if row.empty or 'sleep_stages_input' not in row or not row.iloc[0]['sleep_stages_input']:
        return False
    now = file_fingerprint(paths['sleep_stages']) if os.path.isfile(paths['sleep_stages']) else 'missing'
    if now == row.iloc[0]['sleep_stages_input']:
        return False
    logger.warning(f"{paths['sleep_stages']} changed since set {number} of epochs took its stages from it "
                   f"({row.iloc[0]['sleep_stages_input']} -> {now}): run step05_B again, or the epochs are "
                   f"judged by the stages of the earlier scoring")
    return True


def remove_set_files(log_path, stems):
    """Remove the files of a NEW set step05_B was writing when it stopped (an error, Ctrl+C) -
    <stem>_* for each stem, one per run -: half written, it would otherwise be the last set on disk
    for an analysis (seegma.io.epochs), and it could not be written again (a set without its row in
    the table of the sets is never taken, matching_set)."""
    removed = [path for stem in stems for path in glob.glob(glob.escape(stem) + '_*')]
    for path in removed:
        os.remove(path)
    if removed:
        setup_logger('functions - remove_set_files', log_path).warning(
            f'The set was not finished: its {len(removed)} file(s) removed ({os.path.basename(stems[0])}_*)')


def log_epochs_set(log_path, paths, number, settings):
    """Write the row of set `number` in <epochs>_sets.tsv (write_set_row): the code, the input, the
    bands, the window of the epochs, the baseline of each band as resolved..."""
    write_set_row(log_path, epochs_sets_log_path(paths), number, settings)


# ======================================================================
# A recording without a task (a sleep night): continuous envelopes, in dB relative to the night
# ======================================================================

def session_bad_channels(log_path, session_paths, recap_path=None):
    """The channels bad in AT LEAST ONE run of the session (status 'bad' in the channels.tsv of
    step04), to leave out of every run: the runs of a session are analysed together, so they keep the
    same channels - a night from start to end (what the sleep scoring needs and the mean over the
    night, night_means, assumes), the blocks of a task in every epochs file.
    `session_paths`: the paths of every run of the session (get_sub_session_paths).

    `recap_path`: the session's bad-channels file, which step03 writes once all its runs are checked
    (check_session_quality). Read here, and checked against the dataset: a union that differs
    (step03 run again without step04) raises, rather than leave out other channels than those
    step03 drew the PSD of the session without. Written here only when it does not exist yet - a
    session checked by a step03 older than it."""
    logger = setup_logger('functions - session_bad_channels', log_path)
    per_run, names = [], set()
    for paths in session_paths:
        tsv = paths['ieeg'].copy().update(suffix='channels', extension='.tsv').fpath
        channels = pd.read_csv(tsv, sep='\t')
        names |= set(channels['name'])
        run_bads = sorted(channels.loc[channels['status'] == 'bad', 'name'])
        logger.info(f'{os.path.basename(tsv)}: {len(run_bads)} bad channel(s)', extra={'to_console': False})
        per_run.append((paths['ieeg'].run, run_bads))
    bads = sorted(set().union(*[set(b) for _, b in per_run]))
    logger.info(f'{len(bads)} channel(s) bad in at least one run of the session, left out of all '
                f'of them: {bads}')
    if recap_path is None:
        return bads
    if os.path.isfile(recap_path):
        # the channels of the BIDS dataset only: step04 writes those of the copy step03 checked
        of_step03 = sorted(set(get_latest_channels_removed(log_path, recap_path)) & names)
        if of_step03 != bads:
            logger.error(f'The bad channels of the session in {recap_path} ({of_step03}) are not those '
                         f'of the channels.tsv of its runs ({bads})')
            raise RuntimeError(f'The session bad channels step03 wrote ({os.path.basename(recap_path)}: '
                               f'{of_step03}) differ from those of the BIDS dataset ({bads}): run step04 '
                               f'again on the session, after step03 if one of its runs failed there.')
        logger.info(f'The same as those step03 wrote to {recap_path}', extra={'to_console': False})
    else:
        write_bad_channels_session(recap_path, per_run)
        logger.info(f'Bad channels of the session written to {recap_path} (none yet: checked by an '
                    f'older step03)')
    return bads
