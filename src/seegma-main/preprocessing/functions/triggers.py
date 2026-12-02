"""step02: which triggers the recording has, which of them form a valid trial, and the trial each
event belongs to.

The functions read no configuration: the task settings travel together as a TaskDesign, which
step02 builds once from its cfg (`design = func.TaskDesign.from_cfg(cfg)`) and passes on.
"""
from dataclasses import dataclass, field

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from seegma.triggers import events_from_annotations, events_from_stim_channels, match_events_following

__all__ = ['TaskDesign', 'Step02Settings', 'get_events', 'INTERVAL_COLUMNS', 'check_expected_intervals', 'get_trig_epoch_id',
           'select_epoching_events', 'TRIAL_STATUSES', 'assign_trials', 'extract_good_trials']


@dataclass(frozen=True)
class TaskDesign:
    """What the task is, and how step02 checks its triggers against the behaviour: the task settings
    of cfg.py, which step02 gathers once (`design = func.TaskDesign.from_cfg(cfg)`) and passes on.
    Each keeps the name of its cfg field, explained in cfg.py and its templates.

    min_inter_events      how far (s) a stimulus-channel event may be from the trial event it joins
    min_inter_bloc        the gap (s) between two triggers that separates two blocks
    err                   the largest difference (s) accepted between a trigger and its trial in
                          the behaviour
    nbTrig_trial          the number of triggers in a trial (correct_sequence)
    original_mapping      trigger code -> name
    trig_epochs           the triggers epoched on: a name, a list, or a list of lists
    stim_chans            the stimulus channels, and the event value each codes
    correct_sequence      the trigger sequences of a valid trial; empty: no trial to validate
    extra_trigger_key     the triggers that end some trials only (a response), or None
    nbTrials_train        the number of training trials, the first valid ones
    is_catch              1: the catch triggers are epoched too, as they have a behavioural row
    align_block           the column of columns_behav holding the block of each trial, or None
    columns_behav         the behavioural columns saved: name in the derivative -> column(s) of
                          the file
    cmp_behav             the behavioural column(s) of the time compared with the triggers
    cmp_behav_ref, cmp_ephy_ref   the event of the same trial that time is counted from, in the
                          behaviour and in the recording, or None: the first trial
    correct_trials_behav  the behavioural trials kept (a pandas query), or None: all
    """
    min_inter_events: float
    min_inter_bloc: float
    err: float
    nbTrig_trial: int = 0
    original_mapping: dict = field(default_factory=dict)
    trig_epochs: object = ()
    stim_chans: dict = field(default_factory=dict)
    correct_sequence: list = field(default_factory=list)
    extra_trigger_key: object = None
    nbTrials_train: int = 0
    is_catch: int = 0
    align_block: object = None
    columns_behav: dict = field(default_factory=dict)
    cmp_behav: object = ()
    cmp_behav_ref: object = None
    cmp_ephy_ref: object = None
    correct_trials_behav: object = None

    @classmethod
    def from_cfg(cls, cfg):
        """The task design of the configuration a step loaded (func.load_config)."""
        return cls(min_inter_events=cfg.min_inter_events, min_inter_bloc=cfg.min_inter_bloc,
                   err=cfg.err, nbTrig_trial=cfg.nbTrig_trial,
                   original_mapping=cfg.original_mapping, trig_epochs=cfg.trig_epochs,
                   stim_chans=cfg.stim_chans,
                   correct_sequence=cfg.correct_sequence, extra_trigger_key=cfg.extra_trigger_key,
                   nbTrials_train=cfg.nbTrials_train, is_catch=cfg.is_catch,
                   align_block=cfg.align_block, columns_behav=cfg.columns_behav,
                   cmp_behav=cfg.cmp_behav, cmp_behav_ref=cfg.cmp_behav_ref,
                   cmp_ephy_ref=cfg.cmp_ephy_ref, correct_trials_behav=cfg.correct_trials_behav)


@dataclass(frozen=True)
class Step02Settings:
    """The settings of step02, gathered once by the script (`s = func.Step02Settings.from_cfg(cfg)`):
    the task design, and what the step does with it.

    design                  the triggers of the task, its trials, its behaviour (TaskDesign)
    line_freq               the line noise frequency (Hz) written in the recording's info
    analyze_events_timings  whether the trigger sources are compared with each other
    epoch_interval          the window (s) around an event that comparison looks in
    trigger_corrections     'interactive' (a window asks) or anything else (the table decides)
    expected_intervals      the intervals the task sets between two of its triggers, checked
    """
    design: TaskDesign
    line_freq: float
    analyze_events_timings: bool = False
    epoch_interval: tuple = None
    trigger_corrections: str = None
    expected_intervals: object = None

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of step02 of the configuration a step loaded (func.load_config)."""
        return cls(design=TaskDesign.from_cfg(cfg), line_freq=cfg.line_freq,
                   analyze_events_timings=cfg.analyze_events_timings, epoch_interval=cfg.epoch_interval,
                   trigger_corrections=cfg.trigger_corrections, expected_intervals=cfg.expected_intervals)


# ======================================================================
# Where the triggers of a recording come from
# ======================================================================

def get_events(log_path, raw, design):
    """Every trigger of `raw`, from every source the recording actually provides.

    Two INDEPENDENT sources, each used when it is there - never dispatched on the acquisition site:

      - the ANNOTATIONS carried by the EDF copy. step01 wrote them whatever the source format
        (Micromed markers, BCI2000 StimulusCode, EDF+ TAL), so by this point their origin no longer
        matters: what counts is whether they match cfg.original_mapping.
      - the STIMULUS CHANNELS (photodiode, trigger line), detected on the signal itself. Used when
        cfg.stim_chans is non-empty AND at least one of its channels is present in `raw`.

    Both may be present, and then both are returned: an annotation says when the software believed
    it presented the stimulus, a photodiode says when the screen actually changed. They stay
    distinguishable by their event code, so analyse_triggers can measure the delay between them and
    cfg.trig_epochs can name which one to epoch on. Neither is discarded here.

    Returns (events, event_desc, event_source, stim_details):
        events       : (N, 3) mne events array (sample, prev, code), sorted by sample
        event_desc   : {code: trigger name} for every code present
        event_source : {code: 'annotation' | 'stim'}, which source produced that code
        stim_details : {(sample, code): (channel, duration in s)} for the events detected on a
                       stimulus channel - the channel they were read on, and how long the pulse lasted
    """
    logger = setup_logger('functions - get_events', log_path)
    mapping = design.original_mapping

    events_annot, desc_annot = events_from_annotations(raw, mapping)
    events_stim, desc_stim, stim_details = events_from_stim_channels(raw, design.stim_chans)

    clash = set(desc_annot) & set(desc_stim)
    if clash:
        logger.error(f'The same event code(s) {sorted(clash)} are produced by the annotations and by '
                     f'the stimulus channels: they could not be told apart in the events file')
        raise ValueError(f'Event code(s) {sorted(clash)} claimed both by '
                         f"cfg.original_mapping and by cfg.stim_chans - give the stimulus "
                         f"channels event_values that no trigger of original_mapping uses")

    blocks = [e for e in (events_annot, events_stim) if len(e)]
    events = np.vstack(blocks) if blocks else np.empty((0, 3), dtype=int)
    events = events[events[:, 0].argsort()] if len(events) else events
    event_desc = desc_annot | desc_stim
    event_source = ({c: 'annotation' for c in desc_annot} | {c: 'stim' for c in desc_stim})

    if len(events) == 0:
        logger.error('No trigger found: the copy carries no annotation matching '
                     "cfg.original_mapping, and no stimulus channel was usable")
        raise ValueError('No trigger found in this recording (neither annotations nor stim channels)')
    logger.info(f'{len(events)} events in total: '
                f'{sum(1 for c in events[:, 2] if event_source[c] == "annotation")} from the '
                f'annotations, {sum(1 for c in events[:, 2] if event_source[c] == "stim")} from the '
                f'stimulus channels. Codes: {event_desc}')
    return events, event_desc, event_source, stim_details


INTERVAL_COLUMNS = ['first', 'second', 'expected_s', 'n_pairs', 'median_s', 'min_s', 'max_s',
                    'offset_ms', 'as_expected']


def check_expected_intervals(log_path, events, event_desc, expected, sfreq, tol, path):
    """The interval between two triggers of a trial against the one the task sets
    (cfg.expected_intervals: {(first, second): seconds}), on the events kept (`events`, after the
    corrections; `event_desc` {code: name}). Each `first` is paired with the next `second` before the
    next `first` (seegma.triggers.match_events_following).

    step02 aligns the behaviour on the epoching trigger only: an offset of another trigger - the end
    of the stimulus coming 120 ms early at a site - shows nowhere else. A median interval further
    than `tol` (cfg.err, s) from the expected one is a warning: one of the two triggers is off by
    that much, on every trial if the spread is small. Which one, the triggers alone cannot tell.

    Writes one row per pair to `path` (INTERVAL_COLUMNS) and returns that table; nothing when
    `expected` is empty.
    """
    logger = setup_logger('functions - check_expected_intervals', log_path)
    if not expected:
        return pd.DataFrame(columns=INTERVAL_COLUMNS)
    codes = {name: code for code, name in event_desc.items()}
    rows = []
    for (first, second), seconds in expected.items():
        missing = [n for n in (first, second) if n not in codes]
        if missing:
            logger.warning(f'cfg.expected_intervals: {missing} among none of the triggers of this '
                           f'recording ({sorted(codes)}): interval {first} -> {second} not checked')
            rows.append({'first': first, 'second': second, 'expected_s': seconds, 'n_pairs': 0})
            continue
        intervals, _ = match_events_following(events, event_desc, codes[first], codes[second], sfreq)
        intervals = np.asarray(intervals, float)
        if not len(intervals):
            logger.warning(f'cfg.expected_intervals: no {first} followed by a {second} in this '
                           f'recording: interval not checked')
            rows.append({'first': first, 'second': second, 'expected_s': seconds, 'n_pairs': 0})
            continue
        median = float(np.median(intervals))
        offset = median - seconds
        ok = abs(offset) <= tol
        rows.append({'first': first, 'second': second, 'expected_s': seconds,
                     'n_pairs': len(intervals), 'median_s': round(median, 4),
                     'min_s': round(float(intervals.min()), 4), 'max_s': round(float(intervals.max()), 4),
                     'offset_ms': round(offset * 1000, 1), 'as_expected': ok})
        what = (f'{first} -> {second}: median {median:.3f} s over {len(intervals)} trials '
                f'({intervals.min():.3f} to {intervals.max():.3f} s), {seconds:g} s expected')
        if ok:
            logger.info(f'Interval as expected, within cfg.err = {tol * 1000:.0f} ms: {what}')
        else:
            logger.warning(f'INTERVAL NOT AS EXPECTED: {what}; one of the two triggers is off by '
                           f'{offset * 1000:+.0f} ms. The epoching trigger (cfg.trig_epochs) is checked '
                           f'against the behaviour; for the other, check the latency of the brain response.')
    table = pd.DataFrame(rows, columns=INTERVAL_COLUMNS)
    table.to_csv(path, sep='\t', index=False)
    logger.info(f'Intervals between triggers written in {path}')
    return table


def get_trig_epoch_id(log_path, trig_epochs, original_mapping, stim_chans):
    """Return {trigger_name: event_code} for every trigger to epoch on.

    `trig_epochs` (cfg.trig_epochs) may be a single name (str), a flat list, or a list of lists
    (Grenoble pools several stimulus triggers into one epoching, e.g. [['visual_stim', 'AV_stim',
    'audio_stim']]). Names are resolved against `stim_chans` (cfg.stim_chans: UAB
    'Photodiode'/'Triggers') then against `original_mapping` (cfg.original_mapping, code -> name).
    """
    logger = setup_logger('functions - get_trig_epoch_id', log_path)
    # Flatten cfg.trig_epochs to a list of trigger names
    names = []
    def _flatten(x):
        if isinstance(x, (list, tuple)):
            for i in x:
                _flatten(i)
        elif x:
            names.append(str(x))
    _flatten(trig_epochs)

    mapping = original_mapping
    lower_map = {str(v).lower(): k for k, v in mapping.items()}
    events_id = {}
    for name in names:
        low = name.lower()
        if name in stim_chans:  # UAB stimulus channels ('Photodiode', 'Triggers')
            events_id[name] = stim_chans[name]['event_value']
        elif low in lower_map:      # trigger name from the task mapping
            events_id[name] = lower_map[low]
        else:
            logger.error(f'Unexpected trigger name in cfg.trig_epochs: {name}')
            raise ValueError(f'Unexpected trigger name in cfg.trig_epochs: {name}')
    logger.info(f'Epoching triggers (name -> code): {events_id}')
    return events_id


def select_epoching_events(log_path, all_events_df, design):
    """The events of cfg.trig_epochs to epoch on, in time order: those of a good, non-training trial
    (all_events_df['good_trial'], from triggers.extract_good_trials), one per trial when
    cfg.correct_sequence makes trials meaningful.

    `all_events_df` is the events table step02 wrote (sample, time_s, code, name, trial, good_trial).
    The catch triggers are added when cfg.is_catch is set: they carry a trial in the behavioural file
    too. This is THE selection step02 compares with the behavioural file (behavior.compare_behav_ephy),
    and the one step05_B epochs: the two must agree for the behavioural rows to match the epochs.
    """
    logger = setup_logger('functions - select_epoching_events', log_path)
    events_id = get_trig_epoch_id(log_path, design.trig_epochs, design.original_mapping,
                                  design.stim_chans)
    codes = list(events_id.values())
    if design.is_catch == 1:
        catch_codes = [k for k, v in design.original_mapping.items() if 'catch' in str(v).lower()]
        codes = codes + catch_codes
        logger.info(f'is_catch=1: catch trigger(s) {catch_codes} added to the epoching triggers')
    elif any('catch' in str(v).lower() for v in design.original_mapping.values()):
        logger.info("cfg.is_catch=0: trigger(s) named 'catch' in original_mapping are NOT added to "
                    "the epoching triggers. If those catch trials also have a row in the "
                    "behavioural file, set cfg.is_catch=1 so the trial counts line up.")
    good = all_events_df[all_events_df['good_trial'] == True]   # noqa: E712 (a column of booleans)
    matched = good[good['code'].isin(codes)]
    if design.correct_sequence:
        # Trial numbers are meaningful here (validated against correct_sequence): a trial can still
        # carry more than one matching event (e.g. an annotation and a stimulus-channel event for the
        # same stimulus), so each trial is collapsed to its earliest one.
        multi = matched.groupby('trial').size()
        extra = multi[multi > 1]
        if len(extra):
            logger.warning(f'Trial(s) {list(extra.index)} matched more than one trigger among '
                           f'{codes}: keeping the earliest of each')
        return matched.sort_values('time_s').groupby('trial', as_index=False).first() \
            .sort_values('time_s').reset_index(drop=True)
    # No cfg.correct_sequence: every event is at trial=0, and grouping by trial would collapse them
    # all into one - each is already a single occurrence of the trigger
    return matched.sort_values('time_s').reset_index(drop=True)


# Values of the trial_status column (events file of step02, events.tsv of step04)
TRIAL_STATUSES = {
    'good': 'event of a valid trial, matched with row `trial` of the behavioural file',
    'training': 'event of a training trial (cfg.nbTrials_train), left out of the analyses',
    'rejected': 'task trigger in no valid trigger sequence (cfg.correct_sequence)',
    'unmatched': 'event of a valid trial no behavioural trial is paired with',
    'removed': 'task trigger removed by a trigger correction (step02, *_trigger_corrections.csv)',
}


def assign_trials(log_path, events_df, design, n_behav=None):
    """The trial each event belongs to, and its status: columns `behav_trial` and `trial_status`.

    The trials are those step02 pairs with the behavioural file: the events select_epoching_events
    selects (cfg.trig_epochs, plus the catch triggers when cfg.is_catch is set), one per trial, in
    time order. Trial k is the k-th of them and goes with row k of the behaviour; when the behaviour
    has fewer rows (`n_behav`), the last ones are left out, as behavior.compare_behav_ephy does.
    Without a behavioural file, every selected event is a trial.

    The OTHER events of a trial (a response, a photodiode pulse, the end of the stimulus) join it:
      - with cfg.correct_sequence, a task trigger joins the trial of its own validated sequence;
      - otherwise, and for the events of a stimulus channel, an event joins the trial whose selected
        event comes last at or before it - or the nearest one, within cfg.min_inter_events, for a
        stimulus-channel event, which can come just before its annotation. An event more than
        cfg.min_inter_bloc after the last trial began belongs to none.

    `behav_trial` is 0 for an event of no trial. trial_status is one of TRIAL_STATUSES, or 'n/a'.
    """
    logger = setup_logger('functions - assign_trials', log_path)
    ev = events_df.reset_index(drop=True)
    anchors = select_epoching_events(log_path, ev.assign(_row=np.arange(len(ev))), design)
    rows = anchors['_row'].to_numpy(int)
    n = len(rows) if n_behav is None else min(len(rows), int(n_behav))

    # Every event is first given the index (1-based) of the trial event it belongs to, among ALL
    # those found; the ones past the n-th have no behaviour, and are told apart afterwards
    found = np.zeros(len(ev), dtype=int)
    found[rows] = np.arange(1, len(rows) + 1)
    times = ev['time_s'].to_numpy(float)
    anchor_times = times[rows]
    is_stim = (ev['source'] == 'stim').to_numpy() if 'source' in ev else np.zeros(len(ev), bool)
    by_sequence = {}
    if design.correct_sequence:
        by_sequence = {int(ev.loc[r, 'trial']): k + 1 for k, r in enumerate(rows)
                       if int(ev.loc[r, 'trial']) > 0}
    for i in range(len(ev)):
        if found[i] or not len(rows):
            continue
        if design.correct_sequence and not is_stim[i]:
            found[i] = by_sequence.get(int(ev.loc[i, 'trial']), 0)
            continue
        if is_stim[i]:
            nearest = int(np.argmin(np.abs(anchor_times - times[i])))
            if abs(anchor_times[nearest] - times[i]) <= design.min_inter_events:
                found[i] = nearest + 1
                continue
        before = np.flatnonzero(anchor_times <= times[i])
        if before.size and times[i] - anchor_times[before[-1]] <= design.min_inter_bloc:
            found[i] = before[-1] + 1
    behav_trial = np.where(found <= n, found, 0)

    in_mapping = ev['code'].isin(list(design.original_mapping)).to_numpy()
    status = np.full(len(ev), 'n/a', dtype=object)
    status[behav_trial > 0] = 'good'
    status[found > n] = 'unmatched'
    if design.correct_sequence:
        seq = ev['trial'].to_numpy(int)
        status[(found == 0) & (seq > 0) & (seq <= design.nbTrials_train)] = 'training'
        status[(found == 0) & (seq == 0) & in_mapping] = 'rejected'
    counts = pd.Series(status).value_counts().to_dict()
    logger.info(f'{n} trials ({len(rows)} trial events found'
                + (f', {n_behav} behavioural trials' if n_behav is not None else ', no behaviour')
                + f'); events by status: {counts}', extra={'to_console': False})
    return ev.assign(behav_trial=behav_trial, trial_status=status)



# ======================================================================
# Grenoble: trigger sequence extraction and event reformatting
# ======================================================================

def extract_good_trials(log_path, events, design):
    """Flag which events form a valid trial, according to cfg.correct_sequence.

    Returns (trial, good), two integer/boolean arrays ALIGNED with `events`:
        trial : 0 for an event that is not part of a valid trigger sequence; otherwise the 1-based
                index of the trial it belongs to (training trials included, and numbered first)
        good  : True for the events of a valid trial that is not a training trial - that is, exactly
                the events this function used to return

    Nothing is dropped: step02 writes every event it found, with these two columns, so a trigger
    rejected here stays visible and diagnosable instead of disappearing from the file.

    Only the events whose code belongs to original_mapping take part in the sequence: the sequence
    is matched on CONSECUTIVE codes, so the timings detected on the stimulus channels - interleaved
    in time with them - must not break the contiguity.

    INACTIVE when cfg.correct_sequence is empty or absent: every event is then marked
    good with trial=0, and an info is logged. A task with no expected trigger sequence is not an
    error, it simply has nothing to validate - the same contract as an empty cfg.stim_chans in
    step01.
    """
    logger = setup_logger('functions - extract_good_trials', log_path)
    trial = np.zeros(len(events), dtype=int)
    correct_sequence = design.correct_sequence

    if not correct_sequence:
        logger.info("No cfg.correct_sequence: no trigger sequence to validate, every "
                    f'event of the {len(events)} found is kept as good')
        return trial, np.ones(len(events), dtype=bool)
    if len(events) == 0:
        logger.warning('No event to validate')
        return trial, np.zeros(0, dtype=bool)

    # Only the task triggers take part in the sequence (see docstring)
    mapping = design.original_mapping
    seq_pos = np.where(np.isin(events[:, 2], list(mapping)))[0]
    codes = events[seq_pos, 2]
    nbTrig_trial = design.nbTrig_trial
    extra_trigger_key = design.extra_trigger_key
    logger.info(f'Validating {len(codes)} task triggers out of {len(events)} events, '
                f'{nbTrig_trial} triggers per trial, extra_trigger_key={extra_trigger_key}', extra={'to_console': False})

    n_trials, index = 0, 0
    while index + nbTrig_trial - 1 < len(codes):
        if any((codes[index:index + nbTrig_trial] == np.array(ct)).all() for ct in correct_sequence):
            n_trials += 1
            trial[seq_pos[index:index + nbTrig_trial]] = n_trials
            logger.info(f'Trial {n_trials}: correct sequence at trigger {index}',
                        extra={'to_console': False})
            index += nbTrig_trial
            # A trigger that only occurs in some trials (see extra_trigger_key in the readme) belongs
            # to the trial that precedes it - the last trial's included, hence the bound on the
            # extra trigger itself, not on a whole next trial
            if extra_trigger_key and index + len(extra_trigger_key) <= len(codes) \
                    and codes[index] == extra_trigger_key[0]:
                trial[seq_pos[index:index + len(extra_trigger_key)]] = n_trials
                logger.info(f'Trial {n_trials}: extra trigger at {index}', extra={'to_console': False})
                index += len(extra_trigger_key)
        else:
            index += 1

    n_train = design.nbTrials_train
    good = trial > n_train  # the training trials are the first valid ones
    logger.info(f'{n_trials} valid trials, of which {min(n_train, n_trials)} training: '
                f'{int(good.sum())} events belong to a good trial, '
                f'{int((trial == 0).sum())} events belong to no valid trial')
    return trial, good


