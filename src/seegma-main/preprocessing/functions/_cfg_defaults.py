"""Complete the user's cfg: defaults for what may be left out, and the values derived from it.

cfg.py holds plain values only. Everything the pipeline computes from them is set here, once, when
the step loads it (config.load_config): has_task, nbTrig_train, datatype.

A cfg describes one analysis, and a sleep night has no trigger, no behaviour file and nothing to
epoch on: its cfg should not have to carry the two TASK sections at all. Every field of those
sections is therefore given here the value that means NOTHING TO DO - an empty mapping, no sequence
to check, no behaviour column - which is exactly what an empty section says. The pipeline's
contract, "nothing configured means nothing done", then holds whether a field is left empty or out.

Three kinds of fields are deliberately treated differently:

  - DEFAULTS are filled in when absent, for every recording: first the fields with a value
    meaning "none" ({} / [] / None / 0 / False), then the values of template_cfg.py that studies
    share (the electrode manufacturer, the frequency bands, the AiED threshold...).
  - TASK_TUNING_FIELDS (a minimum interval, a tolerance, an amplitude multiplier) have no neutral
    value: any number would be a guess. They are never filled in. A recording without a task never
    reads them; a recording WITH one that omits them is refused at import, naming what is missing,
    rather than analysed with a threshold nobody chose.
  - CONSTANTS are the methods of the pipeline, the same for every study: they are set on the cfg
    whatever cfg.py says (docs/preprocessing/constants.md).

Nothing here imports the functions package: config.load_config calls it before any function can
read the configuration, and check_config.py calls it to report what it refuses.
"""
import copy

# The fields cfg.py may leave out, with the value they then take: "none" for those of the TASK sections
# (what an empty section of the cfg would say), the value of template_cfg.py for the others.
DEFAULTS = {
    # task configuration
    'original_mapping': {},         # no trigger code to name
    'trig_epochs': [],              # nothing to epoch on
    'correct_sequence': [],         # no trigger sequence to validate
    'extra_trigger_key': None,      # no response-dependent trigger
    'align_block': None,            # behavioural blocks cut at min_inter_bloc
    'nbTrials_train': 0,            # no training trial to set aside
    'correct_trials_behav': None,   # keep every behavioural trial
    'columns_behav': {},            # no behavioural column to read
    'is_catch': 0,                  # no catch trial
    'event_code_dat': '',           # BCI2000 .dat: no state variable holding a stimulus code
    # Neuralynx: the .ncs files not read (patterns: the micro-electrodes, '*_tt*'), and the shortest
    # stretch between a Start and a Stop of the acquisition that is a run (s)
    'neuralynx_exclude': [],
    'neuralynx_min_run_s': 1.0,
    'down_freq': None,                # the EDF copy keeps the rate of the recording
    # events detection and verification
    'analyze_events_timings': False,  # no pairwise timing comparison of the events
    'expected_intervals': {},         # no interval between two triggers checked (step02)
    'cmp_behav': [],                  # no behaviour/ephys comparison
    'cmp_behav_ref': None,
    'cmp_ephy_ref': None,
    # automatic rejection of the EEG / EOG channels (step03), and their display at the inspection:
    # off. Their thresholds are checked when they are asked for (seegma.preprocess.data_quality)
    'reject_eeg': False,
    'reject_eog': False,
    # the probability of IED from which AiED, the detector of step06 (CONSTANTS), takes a candidate for
    # a discharge: set where, on expert-annotated sleep sEEG, it finds nearly as many IEDs as at the
    # published 0.5 for a sixth fewer false ones (benchmarks/README.md)
    'ied_aied_threshold': 0.7,
    # step03: the IEDs of each contact detected over the whole run, by the detector of step06 on the
    # contacts minus their common average (functions/ied_detection.contact_ieds), for their rate; with
    # reject_ied_chans a contact is proposed bad, reason 'ied', from ied_chans_rate IEDs per minute
    'detect_ied_chans': True,
    'reject_ied_chans': True,
    'ied_chans_rate': 20.0,
    # step06: False takes over the IEDs step03 detected on the contacts of each run, brought onto the
    # bipolar pairs, where it can (functions/ied_detection._taken_from_step03); True detects them again
    'force_ied_epochs': False,
    # the cores the long computations run on, over the channels - the IEDs of step06 (processes), the
    # filters and envelopes of step05_B (threads) -: the time only, the results do not change. A
    # number; 'nice': every core, each step at a lower priority, giving them back to other users' jobs
    # that ask; None: the free cores of the machine minus two (seegma.io.ondisk.free_cores). With
    # either, no more worker processes than the memory free holds (seegma.io.ondisk.plan_cores)
    'n_jobs': 'nice',
    # acquisition system, written in ieeg.json: 'n/a' is what mne-bids writes when it is not given
    'manufacturer': 'n/a',
    # filters of the amplifier, written in ieeg.json (HardwareFilters): empty, not declared
    'hardware_filters': {},
    # baseline of step05_B: its shortest duration (s)
    'baseline_min': 0.2,
    # the trigger cfg.baseline is relative to (step05_B): None, the events epoched (cfg.trig_epochs)
    'baseline_trig': None,
    # epochs proposed as bad at step06 (out of bounds on at least this share of the channels):
    # None, none proposed
    'bad_epochs_artefact_share': 0.25,
    # epochs proposed at step06 for the IEDs it detected: on at least this share of their channels
    # (None: not looked for)
    'bad_epochs_ied_share': 0.1,
    # without a task, step06 proposes a 30 s epoch whose bad windows of 1 s last at least this (s)
    'bad_epochs_min_artefact': 1.0,
    # and when its windows of 1 s holding a discharge (bad_epochs_ied_share of the channels) last at least
    'bad_epochs_min_ied': 1.0,
    # what step04 adds to events.tsv: the durations of the triggers, the behavioural columns
    'events_tsv': {},
    # how the proposed correspondences between the electrode names of the recording and of the anatomy
    # file are validated (functions/electrode_matching.py): 'interactive' asks in a window, 'file'
    # stops the step until they are decided in a table - safe for an unattended run
    'anat_name_matching': 'interactive',
    # how the trigger corrections step02 proposes are decided (a trigger missing in the recording
    # added from the behaviour, one in excess removed): 'file' in a table, 'interactive' in a window
    'trigger_corrections': 'file',
    # without a task, a night whose baseline period the preproc table does not give is left out by
    # step05_B, saying to fill the baseline column of the table. Before anything is computed, its runs
    # can first be shown in a window to choose the period (nothing done in it is kept), the sleep
    # stages of step05_A as 'annotations' on the signal or as a 'hypnogram' under it; False: no
    # window - safe for an unattended run
    'sleep_stages_display': False,
    # what ieeg.json says of the task (TaskDescription, Instructions): not written when empty.
    # instructions: one text for every run, or {run: text} when they differ from run to run
    'task_description': '',
    'instructions': '',
    # a name for each run the protocol sets in advance, {run: label} ({1: 'psychom', 2: 'nap'}),
    # written in the run_label column of scans.tsv: empty, no column
    'run_labels': {},
    # the sleep scoring of a night (step05_A): whether SleepSEEG and YASA score it (False: the
    # expert's scoring of cfg.sleep_expert_file only, the stage step05_B keeps); the stage step05_B
    # keeps - 'both' (where SleepSEEG and YASA agree), 'sleepseeg', 'yasa' or 'expert'; step05_A
    # writes every method it can -; the scalp EEG channel YASA reads (None: none, so no YASA;
    # two names: their difference), the EOG it reads (True: those of type eog, their difference; a
    # name: that one; False: none), the EMG channel it reads (None: none)
    'automatic_scoring': True,
    'sleep_scoring_method': 'both',
    # a recording WITH a task that is also a sleep recording (stimuli during the night, a nap with a
    # task): step05_A scores its stages, step05_B writes the stage of each epoch in its metadata and
    # step06 judges the epochs per stage. Ignored without a task (a night is always scored)
    'sleep_task': False,
    'yasa_eeg': None,
    'yasa_eog': True,
    'yasa_emg': None,
    # what YASA scores at once: 'night', the runs of the session put end to end - it scales its features
    # over the recording it is given and reads the time since its start, so a run scored alone is scaled
    # on itself and starts again at time zero -, or 'run', each run on its own (until 2026-11-10)
    'yasa_scope': 'night',
    # where the first epoch of each run starts: a number of seconds into the run (0, the default: its
    # first sample, the grid of a scoring made on the recording itself, as an expert's), 'run' 1.25 s in
    # (the margin SleepSEEG's window needs), or 'sleepseeg' at the next :29 or :59 s of the clock
    # (SleepSEEG's grid, the MATLAB pipeline's: to compare with it)
    'sleep_epoch_start': 0,
    # the scoring of an expert to bring in as the method 'expert': None (none), or where its file
    # is - one per night, '{sub}' and '{ses}' standing for the subject (CHU_ID) and the session
    # (two digits); the labels of the file that mean something else than W, N1-N3, R / REM,
    # 0-4 (None: as they come): {'5': 'REM', 'MT': None}
    'sleep_expert_file': None,
    'sleep_expert_labels': None,
    # the runs of a night that are the night proper, {CHU_ID: {session: (first, last)}}: SleepSEEG
    # normalises its features over them (every run is scored), and the first epoch of sleep - of the
    # baseline 'last_wake' - is looked for from the first of them. {}, or a night it leaves out: every run
    'sleep_night_runs': {},
    # step05_A: SleepSEEG scores the night a second time on every contact, the bad channels of the
    # session in, to compare with (stage_SEEG_allchans; the stages kept are those without them)
    'sleep_scoring_all_channels': False,
    # step05_A writes numbered sets of the stages of a night (<session>-NN_sleepstages.tsv): the set
    # step05_B and step06 read, '02' (or 2), None the last one; the set whose SleepSEEG a new set takes
    # rather than read the sEEG again - None the last one scored with the same settings (scored again
    # when there is none), a number that set's, 'new' scored again
    'sleep_scoring_set': None,
    'sleepseeg_set': None,
    # step05_A: the spectrum of each stage drawn on the regions of the anatomy file too (its column
    # psd_atlas: the bipolar channels whose two contacts are in a region), besides the scalp EEG
    'psd_chans': False,
    'psd_atlas': 'Destrieux',
    # the length of the baseline period of a night (s): that step05_B finds in the last wake before
    # sleep (cfg.baseline = 'last_wake'), or suggests for the baseline column of the preproc table
    # ('period', when the table gives none): the most stable this many seconds of wake, by the stability of the sEEG
    'baseline_dur': 120,
    # 'last_wake': the baseline is looked for in the wake of this many seconds before the first
    # epoch scored N1, N2, N3 or REM
    'baseline_last_wake_search_sec': 600,
    # the onset of sleep of a night, which 'last_wake' looks for its wake before: the first epoch of
    # the first stretch of sleep (N1, N2, N3, REM) from start_night (a time of day, '20:00' or '8pm',
    # the same for the whole study; None: from the start of the night) that lasts sleep_onset_min_sec,
    # no interruption of it holding more than sleep_onset_max_wake_sec of wake (unscored epochs, a gap
    # between runs do not interrupt it)
    'start_night': '8pm',
    'sleep_onset_min_sec': 3600,
    'sleep_onset_max_wake_sec': 120,
    # step05_B: open the baseline period of each night in the mne browser, every contact, with the
    # hypnogram under it, before computing (an annotation 'baseline' drawn there replaces it);
    # 'only': open them, keep what is drawn, and compute nothing
    'check_baseline': False,
    # The values of template_cfg.py, shared by the studies: a cfg.py lists only what it changes
    # (what each means: template_cfg.py)
    'dict_chans': {},
    'include': {},
    'exclude': {},
    'acq': 'seeg',
    'pipeline': 'ieeg_preproc',
    'electrode_manufacturer': '',
    'authors': [],
    'stim_chans': {},
    # the electrodes of the anatomy file that are ECoG grids or strips (typed 'ecog', not 'seeg'),
    # how each type of contact is referenced by step05_B ({type: 'bipolar' or 'car'}; the sEEG is
    # bipolar unless said, an ECoG type must be said), and the contacts left out of the mean of a
    # common average. Empty: no grid, every contact sEEG and bipolar
    'ecog_electrodes': [],
    'reference': {},
    'car_exclude': [],
    'coord_frame': 'mni_tal',
    'coord_space': 'MNI152NLin2009cAsym',
    'coord_desc': '',
    'thresh_extremes': 1e3,
    'crop_manually': False,
    'crop_display_chans': [],
    'trials_meta': None,
    # step05_B: how the envelopes are normalised, a name or a list of them (one epochs file each): a
    # choice of the analysis, 'db' unless the study needs another (docs/analysis/baselines.md)
    'baseline_mode': 'db',
    'freqs': [[(1, 4)], [(4, 8)], [(8, 12)], [(13, 30)], [(30, 70)],
              [(70, 90), (80, 100), (90, 110), (100, 120), (110, 130), (120, 140), (130, 148)]],
    # step05_B: the rate (Hz) the envelopes are written at, anti-aliased; None: that of the signal.
    # 128 keeps the envelope of every sub-band up to 40 Hz wide (the 30-70 Hz of freqs above)
    'envelope_down_freq': 128,
}

# The methods of the pipeline, the same for every study: not settings of cfg.py, set here on the cfg so
# that the steps read them as before (a cfg.py that still writes one is overruled, and check_config.py
# says no step reads it). What each does and why this value: docs/preprocessing/constants.md.
CONSTANTS = {
    # step02: maximal difference (s) accepted between the behavioural and the recorded timings
    'err': 0.05,
    # step03: the automatic rejection of the bad channels
    'thresh_noise_ratio': 3,      # sEEG contact noisy: pyprep's high-frequency noisiness x median
    'thresh_dead_ratio': 0.1,     # sEEG contact dead: amplitude (1-40 Hz) x median
    'thresh_loud_ratio': 10,      # sEEG contact too loud: amplitude (1-40 Hz) x median
    'thresh_line_ratio': 1000,    # sEEG contact with line noise: line ratio x median
    'bad_chunk_fraction': 0.2,    # share of the chunks a contact must be bad in to be rejected
    'bad_chunk_sec': None,        # duration of those chunks: None, REJECT_CHUNK_SEC (300 s)
    # the scalp EEG / EOG (cfg.reject_eeg, cfg.reject_eog), each channel on its own: an EEG window of
    # 5 s by window, an EOG chunk by chunk
    'scalp_bad_fraction': 0.2,    # bad above this share of a run, and of a session (its runs pooled)
    'thresh_flat': 0.5,           # flat below this amplitude (uV, 1-40 Hz)
    'thresh_clip_scalp': 0.05,    # saturated: share of the samples held at one value for 50 ms or more
    'thresh_dead_scalp': 0.1,     # dead: amplitude (1-40 Hz) x the median of the scalp channels
    'thresh_loud_scalp': 10,      # too loud: amplitude (1-40 Hz) x the median of the scalp channels
    'thresh_loud_scalp_uv': 500,  # too loud whatever the others: amplitude (uV, 1-40 Hz)
    'thresh_slow_scalp': 1200,    # bad above this amplitude (uV) at 0.3-5 Hz
    'thresh_noise_scalp': 1.0,    # EOG: bad above this high-frequency noisiness of pyprep's (absolute)
    'thresh_thick_eeg': 30,       # EEG: a window bad above this amplitude (uV) at 45-200 Hz, the mains included
    'burst_ratio_eeg': 3,         # EEG: a window of 5 s this many times the median of the EEG is a burst
    'LFfilt_eog': 45,             # low-pass (Hz) of the EOG shown at the inspection
    'LFfilt_eog_bipolar': 3,      # low-pass (Hz) of the bipolar EOG shown at the inspection
    # step05_A: an epoch whose scalp EEG has an artefact index above this (SD) is not scored by YASA;
    # the index is computed on windows of this many seconds, and so is the stability of the sEEG
    'thresh_reject_eeg': 3.0,
    'artefact_window': 5.0,
    # step05_B: the share of the response the filter leak may still hold at the end of the baseline,
    # the order of the Butterworth band-pass filters (applied twice: zero phase)
    'baseline_leak': 0.05,
    'filter_order': 4,
    # step06: out of bounds, a peak above the channel's median + this many robust SD; a channel whose
    # evoked response is this many times larger after the stimulus does not vote; seconds added on
    # each side of an epoch / window to look for IEDs
    'bad_epochs_robust_sd': 6.0,
    'bad_epochs_evoked_ratio': 3.0,
    'bad_epochs_ied_margin': 0.0,
    # step06: the detector of the interictal discharges (functions/ied_detection.py), AiED (Quon et al.
    # 2022), on the good contacts minus their common average ('car', as AiED was trained), each IED
    # brought onto the bipolar pairs holding its contact. Janca et al. (2015) stays in the library for
    # the benchmarks: its factor over the background and its band (Hz), read only with 'janca'
    'ied_detector': 'aied',
    'ied_montage': 'car',
    'ied_janca_k1': 5.5,
    'ied_janca_band': (10, 60),
}

# Values cfg.anat_name_matching accepts (functions/electrode_matching.py)
ANAT_NAME_MATCHING_MODES = ('file', 'interactive')

# Values cfg.trigger_corrections accepts (step02, functions/trigger_alignment.py)
TRIGGER_CORRECTION_MODES = ('file', 'interactive')

# Values cfg.sleep_stages_display accepts (step05_B without a task, functions/night_baseline.py)
SLEEP_STAGES_DISPLAYS = ('annotations', 'hypnogram', False)

# Values cfg.sleep_scoring_method accepts (step05_B, seegma.sleep.hypnogram.SCORING_METHODS)
SLEEP_SCORING_METHODS = ('both', 'sleepseeg', 'yasa', 'expert')

# Values cfg.yasa_scope accepts (step05_A, functions/sleep_scoring.py)
YASA_SCOPES = ('night', 'run')

# Words cfg.sleep_epoch_start accepts (step05_A, seegma.sleep.sleepseeg.EPOCH_STARTS), besides a number of seconds
SLEEP_EPOCH_STARTS = ('run', 'sleepseeg')

# Line frequencies the pipeline knows (Europe, Americas)
LINE_FREQUENCIES = (50, 60)

# Channel naming conventions seegma.naming knows how to normalise
from seegma.naming import NAMING_CONVENTIONS  # noqa: E402
from seegma.preprocess.referencing import reference_modes  # noqa: E402
from seegma.sleep import clock_minutes, is_epoch_offset  # noqa: E402
from seegma.triggers import check_stim_options  # noqa: E402

# Fields with no neutral value: required as soon as the recording has a task.
TASK_TUNING_FIELDS = {
    'nbTrig_trial': 'number of triggers expected in one trial',
    'min_inter_bloc': 'minimum time (s) between triggers to consider them in different blocs',
    'min_inter_events': 'minimal interval (s) between 2 detected events',
    'epoch_interval': 'window (s) before and after an event, e.g. (-1, 2)',
}


def check_interval_settings(expected):
    """cfg.expected_intervals: {(first trigger, second trigger): seconds}, the names those of
    cfg.original_mapping (or cfg.stim_chans). ValueError naming what is wrong."""
    if not isinstance(expected, dict):
        raise ValueError(f'cfg.expected_intervals = {expected!r}: expected a dict '
                         f"{{(first trigger, second trigger): seconds}}, e.g. "
                         f"{{('stim_start', 'stim_end'): 2.0}}, or {{}} to check none")
    for pair, seconds in expected.items():
        if not (isinstance(pair, tuple) and len(pair) == 2 and all(isinstance(n, str) for n in pair)):
            raise ValueError(f'cfg.expected_intervals: {pair!r} is not a pair of trigger names, '
                             f"e.g. ('stim_start', 'stim_end')")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not seconds > 0:
            raise ValueError(f'cfg.expected_intervals[{pair!r}] = {seconds!r}: expected the interval '
                             f'in seconds, above 0')


def check_reference_settings(cfg):
    """cfg.ecog_electrodes, cfg.reference and cfg.car_exclude, checked: ValueError naming what is wrong."""
    for name in ('ecog_electrodes', 'car_exclude'):
        value = getattr(cfg, name)
        if not isinstance(value, (list, tuple, set)) or not all(isinstance(v, str) and v.strip() for v in value):
            raise ValueError(f"cfg.{name} = {value!r}: expected a list of names, e.g. "
                             + ("['ga', 'gb'] (the electrodes of the anatomy file that are grids)"
                                if name == 'ecog_electrodes' else
                                "['ga6', 'gd4'], the contacts left out of the common average"))
    if not isinstance(cfg.reference, dict):
        raise ValueError(f"cfg.reference = {cfg.reference!r}: expected a dict {{type: 'bipolar' or 'car'}}, "
                         f"e.g. {{'ecog': 'car'}} (the sEEG is bipolar unless it says otherwise)")
    reference_modes(cfg.reference, [])     # the types and the modes it names
    if cfg.car_exclude and 'car' not in cfg.reference.values():
        raise ValueError(f"cfg.car_exclude = {list(cfg.car_exclude)} but no type is referenced to a common "
                         f"average (cfg.reference = {cfg.reference}): there is no mean to leave them out of")


def check_neuralynx_settings(cfg):
    """cfg.neuralynx_exclude and cfg.neuralynx_min_run_s, checked, and the .ncs reader registered with
    them: every step lists the runs of a session, and those of a Neuralynx folder depend on them
    (seegma.io.neuralynx). ValueError naming what is wrong."""
    from seegma.io.neuralynx import register_ncs_reader
    patterns = cfg.neuralynx_exclude
    if isinstance(patterns, str):
        patterns = [patterns]
    if not isinstance(patterns, (list, tuple)) or not all(isinstance(p, str) and p.strip() for p in patterns):
        raise ValueError(f"cfg.neuralynx_exclude = {cfg.neuralynx_exclude!r}: expected a list of patterns of "
                         f"the .ncs files not to read, e.g. ['*_tt*'] (the micro-electrodes), or []")
    minimum = cfg.neuralynx_min_run_s
    if not (_number(minimum) and minimum >= 0):
        raise ValueError(f'cfg.neuralynx_min_run_s = {minimum!r}: expected a duration (s), 0 or more, e.g. 1.0')
    register_ncs_reader(list(patterns), float(minimum))


class ConfigError(ValueError):
    """What a cfg.py gets wrong, every problem found (one per line when there are several): raised
    by complete_cfg, so that a step stops at load with the whole list, and read one by one by
    check_config.py (config_problems)."""


def complete_cfg(cfg):
    """Fill in the neutral fields left out, derive the rest, and check everything that can be
    checked without the recordings: the one place the configuration is validated, for the steps
    (functions.load_config) and for check_config.py alike. Raises ConfigError with every problem.

    Idempotent: a field the user wrote is never touched, and the derived values are recomputed from
    the fields every time, so calling it twice changes nothing.
    """
    fill_defaults(cfg)
    problems = config_problems(cfg)
    if problems:
        raise ConfigError(problems[0] if len(problems) == 1 else
                          f'{len(problems)} problems in the configuration:\n'
                          + '\n'.join(f'- {p}' for p in problems))
    cfg.nbTrig_train = getattr(cfg, 'nbTrig_trial', 0) * cfg.nbTrials_train
    return cfg


# Settings renamed: a cfg.py that still writes the old name has it read as the new one
# (check_config.py says to rename it)
RENAMED = {'baseline_suggestion_sec': 'baseline_dur'}


def fill_defaults(cfg):
    """The defaults and the constants a cfg.py left out, and the values derived from its fields:
    has_task, has_sleep, visual_inspection, the baseline of a night, datatype. No check here: what
    config_problems needs to read, whatever the file wrote."""
    for old, new in RENAMED.items():
        if hasattr(cfg, old) and not hasattr(cfg, new):
            setattr(cfg, new, getattr(cfg, old))
    for name, default in DEFAULTS.items():
        if not hasattr(cfg, name):
            # a fresh copy: a shared {} or [] mutated by one module would leak into every other
            setattr(cfg, name, copy.deepcopy(default))
    for name, value in CONSTANTS.items():
        setattr(cfg, name, copy.deepcopy(value))
    # Whether this recording has a task at all: no trigger NAMED anywhere - neither in
    # original_mapping (annotations) nor in trig_epochs (which may name a stimulus channel of
    # stim_chans) - means there is nothing to analyse, a sleep night. The ABSENCE of a configuration
    # is the signal, so there is no separate flag to keep in step with it. stim_chans alone does NOT
    # make a task: a sleep night at UAB declares its photodiode channels too, if only to keep step01
    # from dropping them with the other aux channels.
    cfg.has_task = bool(cfg.original_mapping) or bool(cfg.trig_epochs)
    # whether the stages of step05_A are read: a night always, a task only when it is recorded during
    # sleep (cfg.sleep_task)
    cfg.has_sleep = (not cfg.has_task) or bool(cfg.sleep_task)
    # the windows of step03 / step06: opened by default for a task, whose blocs are short enough to
    # look at, not for a night (run unattended, on a server)
    if not hasattr(cfg, 'visual_inspection'):
        cfg.visual_inspection = cfg.has_task
    # a night: the reference of its envelopes (step05_B), the last wake before sleep by default
    if not cfg.has_task and not hasattr(cfg, 'baseline'):
        cfg.baseline = 'last_wake'
    if not hasattr(cfg, 'night_baselines'):
        cfg.night_baselines = None
    # BIDS datatype of every file the pipeline writes: fixed, the pipeline handles iEEG only
    cfg.datatype = 'ieeg'
    return cfg


def config_problems(cfg):
    """Every problem of `cfg` (fill_defaults done) that the recordings are not needed to find, as
    messages, in the order of the template: the values a setting cannot take, the settings a task
    needs, those step03's rejection, step05_B and step06 read. Empty when the configuration is
    sound. Each check runs whatever the others found, so one run of check_config.py lists them all;
    the normalised values (down_freq as an int, night_baselines) are set where their check passes."""
    problems = []

    def check(function):
        try:
            function()
        except (ValueError, AttributeError, TypeError) as error:
            problems.append(str(error))

    def line_freq():
        if getattr(cfg, 'line_freq', None) not in LINE_FREQUENCIES:
            raise ValueError(f"cfg.line_freq = {getattr(cfg, 'line_freq', None)!r}: expected one of "
                             f'{LINE_FREQUENCIES} (the power line frequency of the recording site)')

    def channel_naming():
        # checked at load: an unknown value would otherwise surface only in step03, after step01
        # has already selected the channels by comparing names normalised with the wrong rule
        if getattr(cfg, 'channel_naming', None) not in NAMING_CONVENTIONS:
            raise ValueError(f"cfg.channel_naming = {getattr(cfg, 'channel_naming', None)!r}: expected one "
                             f"of {NAMING_CONVENTIONS} - 'grenoble' for Micromed montage names such as "
                             f"o'1-G2, 'plain' for names already clean such as PUL6. Recordings named "
                             f"another way need a convention of their own (seegma.naming).")

    def names():
        check_names(getattr(cfg, 'study', None), getattr(cfg, 'task', None))

    def name_matching():
        if cfg.anat_name_matching not in ANAT_NAME_MATCHING_MODES:
            raise ValueError(f'cfg.anat_name_matching = {cfg.anat_name_matching!r}: expected one of '
                             f"{ANAT_NAME_MATCHING_MODES} - 'file' to decide the proposed electrode names in "
                             f"a table, 'interactive' to decide them in a window")

    def trigger_corrections():
        if cfg.trigger_corrections not in TRIGGER_CORRECTION_MODES:
            raise ValueError(f'cfg.trigger_corrections = {cfg.trigger_corrections!r}: expected one of '
                             f"{TRIGGER_CORRECTION_MODES} - 'file' to decide the trigger corrections step02 "
                             f"proposes in a table, 'interactive' to decide them in a window")

    def hardware_filters():
        hardware = cfg.hardware_filters
        if not isinstance(hardware, dict) or not all(
                v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0)
                for v in hardware.values()):
            raise ValueError(f"cfg.hardware_filters = {hardware!r}: expected a dict of filter name -> "
                             f"cutoff in Hz, or None for a filter not engaged, e.g. "
                             f"{{'HighPass': 0.15, 'LowPass': None}}. Leave it empty if unknown.")

    def stim_options():
        # the options of a stimulus channel (threshold, polarity, min_pulse_s): at load, not in step02
        for name, info in (getattr(cfg, 'stim_chans', None) or {}).items():
            check_stim_options(name, info)

    def texts():
        if not isinstance(cfg.task_description, str):
            raise ValueError(f'cfg.task_description = {cfg.task_description!r}: expected a text')
        if not isinstance(cfg.electrode_manufacturer, str):
            raise ValueError(f'cfg.electrode_manufacturer = {cfg.electrode_manufacturer!r}: expected a '
                             f"text, the manufacturer of the electrodes ('DIXI', 'AdTech'), or '' when "
                             f"it is not known")

    def rates():
        # The EDF copy may be written at a lower rate than the recording (cfg.down_freq). None - the
        # default - keeps the rate as it is. Up-sampling is refused: it invents nothing but file
        # size, and every later step would carry it. The rate of the envelopes of step05_B
        # (cfg.envelope_down_freq) is checked against the signal and cfg.freqs where the rate is
        # known (check_envelope_down_freq, by step05_B and check_config.py)
        for name, keep in (('down_freq', 'the rate of the recording'), ('envelope_down_freq', 'the rate of the signal')):
            down = getattr(cfg, name, None)
            if down is not None and (not isinstance(down, (int, float)) or isinstance(down, bool)
                                     or down != int(down) or down < 1):
                raise ValueError(f'cfg.{name} = {down!r}: expected a whole number of Hz, or None to keep {keep}')
            setattr(cfg, name, None if down is None else int(down))

    def sleep_task():
        if not isinstance(cfg.sleep_task, bool):
            raise ValueError(f'cfg.sleep_task = {cfg.sleep_task!r}: expected True (a task recorded during sleep: '
                             f'its epochs are judged per sleep stage) or False')

    def sleep_scoring():
        # the settings of the sleep scoring: their form always, what they require (the expert's
        # file) only when the stages are read - a task without sleep never opens it
        check_sleep_scoring(cfg, needed=cfg.has_sleep)

    def task_fields():
        if not cfg.has_task:
            cfg.night_baselines = check_night_baselines(cfg.baseline)
            return
        missing = [name for name in TASK_TUNING_FIELDS if not hasattr(cfg, name)]
        if missing:
            listed = '\n'.join(f'    {name} = ...   # {TASK_TUNING_FIELDS[name]}' for name in missing)
            raise AttributeError(
                f'cfg names triggers (original_mapping / trig_epochs), so this recording has a task, '
                f'but {len(missing)} task setting(s) without a default are missing:\n{listed}\n'
                f'Add them to cfg.py (section A TASK: FILL IN), or leave out original_mapping and '
                f'trig_epochs if the recording has no task.')
        if hasattr(cfg, 'baseline'):
            check_task_baseline(cfg.baseline)

    def stages_display():
        # 'is False': 0 == False, and would pass for it
        if not (cfg.sleep_stages_display is False or cfg.sleep_stages_display in SLEEP_STAGES_DISPLAYS[:-1]):
            raise ValueError(f'cfg.sleep_stages_display = {cfg.sleep_stages_display!r}: expected one of '
                             f"{SLEEP_STAGES_DISPLAYS} - the window showing the runs of a night without a "
                             f"baseline period, its sleep stages as 'annotations' on the signal or as a "
                             f"'hypnogram' under the signals; False: no window")

    def n_jobs():
        from seegma.io.ondisk import check_n_jobs_setting
        check_n_jobs_setting(cfg.n_jobs, 'cfg.n_jobs')   # None, 'nice': the cores decided when a step runs

    def freqs():
        # the bands against the rate of the recording where it is known (step05_B, check_config.py)
        if getattr(cfg, 'freqs', None) is not None:
            check_freqs(None, cfg.freqs, float('inf'))

    def baseline_modes():
        if cfg.has_task and hasattr(cfg, 'baseline_mode'):
            from seegma.preprocess.baseline import check_baseline_modes
            check_baseline_modes(cfg.baseline_mode)

    def ied_detector():
        # the detector and its settings, as step03 or step06 would refuse them, before anything is read
        if cfg.bad_epochs_ied_share is not None or cfg.detect_ied_chans is True:
            from .ied_detection import IedDetection, detector_settings
            detector_settings(IedDetection.from_cfg(cfg))

    def ied_chans():
        for name in ('detect_ied_chans', 'reject_ied_chans', 'force_ied_epochs'):
            if not isinstance(getattr(cfg, name), bool):
                raise ValueError(f'cfg.{name} = {getattr(cfg, name)!r}: expected True or False')
        if cfg.reject_ied_chans and not cfg.detect_ied_chans:
            raise ValueError('cfg.reject_ied_chans = True needs cfg.detect_ied_chans = True: a contact is '
                             'rejected on the IEDs detected on it')
        rate = cfg.ied_chans_rate
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not rate > 0:
            raise ValueError(f'cfg.ied_chans_rate = {rate!r}: expected IEDs per minute, above 0 (20: one '
                             f'every 3 s)')

    def events_tsv():
        # what step04 would refuse in cfg.events_tsv alone (a reserved column name, a malformed
        # duration), found at load rather than after steps 01 to 03; its log lines are not wanted,
        # the error says it
        if getattr(cfg, 'events_tsv', None):
            import logging
            from seegma.bids import check_events_tsv_config
            bids_logger = logging.getLogger('seegma.bids')
            level, bids_logger.level = bids_logger.level, logging.CRITICAL
            try:
                check_events_tsv_config(cfg.events_tsv, None)
            finally:
                bids_logger.setLevel(level)

    def rejection_thresholds():
        # step03 passes ChunkRejectConfig the whole cfg, so the thresholds its automatic rejection
        # needs are not read as cfg.X: asked for here, as reject_channels_by_chunk would refuse them
        for name, why in rejection_needs(cfg).items():
            if getattr(cfg, name, None) is None:
                raise AttributeError(f'cfg.{name}: missing - step03 needs it{why}, and it has no neutral '
                                     f'value (see template_cfg.py)')

    for function in (line_freq, channel_naming, names, name_matching, trigger_corrections, hardware_filters,
                     lambda: check_reference_settings(cfg), lambda: check_neuralynx_settings(cfg),
                     lambda: check_interval_settings(cfg.expected_intervals), stim_options, texts,
                     lambda: by_run('instructions', cfg.instructions, text_allowed=True),
                     lambda: by_run('run_labels', cfg.run_labels, text_allowed=False),
                     rates, sleep_task, sleep_scoring, task_fields, stages_display, n_jobs, freqs,
                     baseline_modes, ied_detector, ied_chans, events_tsv, rejection_thresholds):
        check(function)
    return problems


def rejection_needs(cfg):
    """{name: why} the settings step03's automatic rejection needs with this cfg: REJECT_FIELDS
    always, and SCALP_REJECT_FIELDS when cfg.reject_eeg or cfg.reject_eog asks for the scalp channels.
    A reject_eog step03 would refuse raises here."""
    from seegma.preprocess.data_quality import REJECT_FIELDS, SCALP_REJECT_FIELDS, check_reject_eog
    needs = dict.fromkeys(REJECT_FIELDS, '')
    asked = [f'cfg.reject_{t}' for t, on in (('eeg', getattr(cfg, 'reject_eeg', False)),
                                              ('eog', check_reject_eog(getattr(cfg, 'reject_eog', False))))
             if on]
    if asked:
        needs.update(dict.fromkeys(SCALP_REJECT_FIELDS, f' with {" / ".join(asked)}'))
    return needs


# ======================================================================
# The study, the task and the runs
# ======================================================================

def check_names(study, task):
    """cfg.study names the BIDS dataset (<dest_dir>/<study>_bids/), cfg.task the task-<label> of its
    file names: several tasks of one study - a psychometric and the main task, each with its cfg.py -
    share one dataset. BIDS allows letters and digits only in a label."""
    if not isinstance(study, str) or not study.strip() or any(c in study for c in '/\\:'):
        raise ValueError(f'cfg.study = {study!r}: expected the name of the study, which names the BIDS '
                         f'dataset <dest_dir>/<study>_bids/ (no / \\ or :). Several tasks of one study, '
                         f'each with its own cfg.py, write into the same dataset')
    if not isinstance(task, str) or not task.isascii() or not task.isalnum():
        raise ValueError(f'cfg.task = {task!r}: expected letters and digits only (the BIDS label of '
                         f'task-<label>), e.g. consciousNap, main, psychom')


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_task_baseline(baseline):
    """cfg.baseline of a recording WITH a task: (start, end) in s around the events, end a number or
    None. A night's value ('period', ('sliding', s)) is refused, saying so."""
    if (isinstance(baseline, (tuple, list)) and len(baseline) == 2 and _number(baseline[0])
            and (baseline[1] is None or _number(baseline[1]))):
        return baseline
    raise ValueError(f'cfg.baseline = {baseline!r}: this recording has a task (cfg.original_mapping / '
                     f'cfg.trig_epochs), so expected (start, end) in s around the events, e.g. '
                     f"(-0.5, None) (end None: step05_B computes it). 'period' and ('sliding', s) are "
                     f'for a recording without a task.')


# the periods of a night cfg.baseline may name: found by step05_B in the last wake before sleep, or
# given in the baseline column of the preproc table
NIGHT_PERIODS = ('last_wake', 'period')


def check_night_baselines(baseline):
    """cfg.baseline of a recording WITHOUT a task, as a list of the references step05_B writes one file
    each for: 'last_wake' (the mean over the most stable cfg.baseline_dur of the wake before the first
    epoch of sleep, on the stages of step05_A), 'period' (the mean over a period of the night, given run by run
    in the preproc table) and ('sliding', seconds) (the mean over a window of that many seconds centred
    on each sample). One of them, or a list; duplicates dropped; 'last_wake' and 'period' are both THE
    period of the night, one or the other. A task's value is refused.

    >>> from functions._cfg_defaults import check_night_baselines
    >>> check_night_baselines('last_wake'), check_night_baselines(['period', ('sliding', 300)])
    (['last_wake'], ['period', ('sliding', 300.0)])
    """
    def one(value):
        if value in NIGHT_PERIODS:
            return value
        if (isinstance(value, (tuple, list)) and len(value) == 2 and value[0] == 'sliding'
                and _number(value[1]) and value[1] > 0):
            return ('sliding', float(value[1]))
        return None

    single = one(baseline)
    if single:
        values = [single]
    elif isinstance(baseline, (list, tuple)):
        values = [one(v) for v in baseline]
    else:
        values = [None]
    if not values or None in values:
        raise ValueError(f"cfg.baseline = {baseline!r}: this recording has no task, so expected "
                         f"'last_wake', 'period', ('sliding', seconds) or a list of them, one file each; "
                         f"(start, end) around events is for a task. See docs/preprocessing/"
                         f"technical_details.md (step05_B, Without a task).")
    if all(period in values for period in NIGHT_PERIODS):
        raise ValueError(f"cfg.baseline = {baseline!r}: 'last_wake' and 'period' each set the night's "
                         f"baseline period: keep one")
    return list(dict.fromkeys(values))


def is_set_number(value):
    """Whether `value` is the number of a set: 2 or '02' (not 0, not a bool).

    >>> is_set_number(2), is_set_number('02'), is_set_number(0), is_set_number(True), is_set_number('new')
    (True, True, False, False, False)
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, str) and value.isdigit() and int(value) > 0


def check_sleep_scoring(cfg, needed=True):
    """The settings of the sleep scoring (step05_A), refused when they cannot be what they say. What
    they require - the expert's file, when the method or automatic_scoring asks for it - is required
    only when `needed`: when the recording has sleep (cfg.has_sleep), whose stages step05_A scores."""
    if cfg.sleep_scoring_method not in SLEEP_SCORING_METHODS:
        raise ValueError(f'cfg.sleep_scoring_method = {cfg.sleep_scoring_method!r}: expected one of '
                         f"{SLEEP_SCORING_METHODS} - 'both' keeps the stage SleepSEEG and YASA agree on, "
                         f"'sleepseeg', 'yasa' or 'expert' (cfg.sleep_expert_file) the stage of that method")
    if not isinstance(cfg.automatic_scoring, bool):
        raise ValueError(f'cfg.automatic_scoring = {cfg.automatic_scoring!r}: expected True (SleepSEEG and '
                         f"YASA score the night) or False (the expert's scoring of cfg.sleep_expert_file only)")
    if not (cfg.sleep_epoch_start in SLEEP_EPOCH_STARTS or is_epoch_offset(cfg.sleep_epoch_start)):
        raise ValueError(f'cfg.sleep_epoch_start = {cfg.sleep_epoch_start!r}: expected seconds into the '
                         f"run (0 or more; default 0) or one of {SLEEP_EPOCH_STARTS}: 'run' starts the "
                         f"epochs 1.25 s into each run, 'sleepseeg' at the next :29 or :59 s of the clock.")
    expert = cfg.sleep_expert_file
    if expert is not None:
        try:
            ok = isinstance(expert, str) and bool(expert.strip()) and bool(expert.format(sub='S', ses='01'))
        except (KeyError, IndexError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"cfg.sleep_expert_file = {expert!r}: expected the path of the expert's scoring "
                             f"file, with '{{sub}}' for the CHU_ID and '{{ses}}' for the session, e.g. "
                             f"'/data/{{sub}}/ses-{{ses}}/hypnogram.txt', or None")
    elif not needed:
        pass
    elif not cfg.automatic_scoring:
        raise ValueError("cfg.automatic_scoring = False scores a night with the expert's scoring only: it "
                         "needs cfg.sleep_expert_file, the file of that scoring - and it is None")
    elif cfg.sleep_scoring_method == 'expert':
        raise ValueError("cfg.sleep_scoring_method = 'expert' needs cfg.sleep_expert_file, the file of the "
                         "expert's scoring - and it is None")
    labels = cfg.sleep_expert_labels
    if labels is not None and not isinstance(labels, dict):
        raise ValueError(f"cfg.sleep_expert_labels = {labels!r}: expected a dict of what the labels of "
                         f"the file mean ({{'5': 'REM', 'MT': None}}), or None")
    night_runs_of(cfg.sleep_night_runs)      # its form checked: ValueError
    for name in ('yasa_eeg', 'yasa_emg'):
        value = getattr(cfg, name)
        names = [] if not value else [value] if isinstance(value, str) else value
        if not (isinstance(names, (list, tuple)) and len(names) <= 2
                and all(isinstance(n, str) and n.strip() for n in names)):
            raise ValueError(f"cfg.{name} = {value!r}: expected a channel name ('Cz'), two (their "
                             f"difference: ['C3', 'A2']), or None")
    if cfg.yasa_scope not in YASA_SCOPES:
        raise ValueError(f"cfg.yasa_scope = {cfg.yasa_scope!r}: expected one of {YASA_SCOPES} - 'night', YASA "
                         f"scores the runs of a session together (its features are scaled over what it is "
                         f"given), or 'run', each run on its own")
    if not (isinstance(cfg.yasa_eog, bool) or (isinstance(cfg.yasa_eog, str) and cfg.yasa_eog.strip())):
        raise ValueError(f"cfg.yasa_eog = {cfg.yasa_eog!r}: expected True (YASA reads the channels of type "
                         f"eog - two: their difference, the one left when the other is bad), the name of "
                         f"one EOG channel ('eog1': that one alone) or False")
    if not isinstance(cfg.psd_chans, bool):
        raise ValueError(f'cfg.psd_chans = {cfg.psd_chans!r}: expected True (step05_A draws the spectrum of each '
                         f'stage on each region of the anatomy file too) or False (the scalp EEG only)')
    if not (isinstance(cfg.psd_atlas, str) and cfg.psd_atlas.strip()):
        raise ValueError(f"cfg.psd_atlas = {cfg.psd_atlas!r}: expected the column of the anatomy file giving "
                         f"the region of a contact ('Destrieux', 'DKT', 'ASEG'...)")
    for name, words, what in (('sleep_scoring_set', (), 'None (the last set of step05_A)'),
                              ('sleepseeg_set', ('new',), "None (the last set scored with the same settings) or "
                                                         "'new' (SleepSEEG scored again)")):
        value = getattr(cfg, name)
        if not (value is None or value in words or is_set_number(value)):
            raise ValueError(f"cfg.{name} = {value!r}: expected the number of a set of the sleep stages of "
                             f"step05_A (2 or '02'), or {what}")
    if not isinstance(cfg.sleep_scoring_all_channels, bool):
        raise ValueError(f'cfg.sleep_scoring_all_channels = {cfg.sleep_scoring_all_channels!r}: expected True '
                         f'(SleepSEEG scores the night a second time on every contact, the bad channels in, '
                         f'to compare with) or False')
    if not (_number(cfg.thresh_reject_eeg) and cfg.thresh_reject_eeg > 0):
        raise ValueError(f'cfg.thresh_reject_eeg = {cfg.thresh_reject_eeg!r}: expected a number above 0 '
                         f'(in SD, e.g. 3)')
    window = cfg.artefact_window
    if not (_number(window) and window > 0 and abs(30 / window - round(30 / window)) < 1e-9):
        raise ValueError(f'cfg.artefact_window = {window!r}: expected a duration (s) that divides the '
                         f'30 s of an epoch, e.g. 5')
    if not (_number(cfg.baseline_dur) and cfg.baseline_dur >= 30):
        raise ValueError(f'cfg.baseline_dur = {cfg.baseline_dur!r}: expected a duration (s) of at least '
                         f'one epoch of 30 s, e.g. 120')
    search = cfg.baseline_last_wake_search_sec
    if not (_number(search) and search >= cfg.baseline_dur):
        raise ValueError(f'cfg.baseline_last_wake_search_sec = {search!r}: expected a duration (s) at least '
                         f'cfg.baseline_dur ({cfg.baseline_dur!r}), e.g. 600 - the wake before the first '
                         f"epoch of sleep the baseline is looked for in (cfg.baseline = 'last_wake')")
    if cfg.start_night is not None:
        try:
            clock_minutes(cfg.start_night)
        except ValueError as error:
            raise ValueError(f'cfg.start_night = {cfg.start_night!r}: {error} - the time of day the night '
                             f'starts at, the same for the whole study, or None (from the start of the '
                             f'night)') from None
    for name, low in (('sleep_onset_min_sec', 0), ('sleep_onset_max_wake_sec', 0)):
        value = getattr(cfg, name)
        if not (_number(value) and value >= low):
            raise ValueError(f'cfg.{name} = {value!r}: expected a duration (s), 0 or more - '
                             + ('the stretch of sleep the onset of sleep must start (3600: 1 h; 0: the first '
                                'epoch of sleep)' if name == 'sleep_onset_min_sec' else
                                'the longest interruption of that stretch (120: 2 min)'))
    if not (isinstance(cfg.check_baseline, bool) or cfg.check_baseline == 'only'):
        raise ValueError(f"cfg.check_baseline = {cfg.check_baseline!r}: expected True (step05_B opens the "
                         f"baseline period of each night in the mne browser before computing), 'only' (it "
                         f"opens them, keeps the period drawn there, and computes nothing) or False")


def run_key(value):
    """A run as the pipeline writes it ('01'), from 1, '1' or '01'."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float('nan')
    if not (number.is_integer() and number > 0):
        raise ValueError(f'run {value!r}: expected a whole number above 0')
    return str(int(number)).zfill(2)


def session_key(value):
    """A session as a number (1), from 1, '1' or '01' - as the preproc table may give it."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float('nan')
    if not (number.is_integer() and number > 0):
        raise ValueError(f'session {value!r}: expected a whole number above 0')
    return int(number)


def night_runs_of(value, sub=None, session=None):
    """cfg.sleep_night_runs, {CHU_ID: {session: (first, last)}}, checked: the runs of each night from
    `first` to `last` (both kept) are the night proper. Without `sub`: the whole setting, as
    {(CHU_ID, session): (first, last)} - the runs as '01'. With `sub` and `session`: the (first, last)
    of that night, None when the setting leaves it out (every run). ValueError when it is not of that
    form.

    >>> night_runs_of({'QZAe': {1: (5, 13)}})
    {('QZAe', 1): ('05', '13')}
    >>> night_runs_of({'QZAe': {'01': [5, 13]}}, 'QZAe', 1), night_runs_of({'QZAe': {1: (5, 13)}}, 'QZAe', 2)
    (('05', '13'), None)
    >>> night_runs_of({}, 'QZAe', 1) is None
    True
    """
    form = ("expected {CHU_ID: {session: (first run, last run)}}, e.g. {'GRE_2026_QZAe': {1: (5, 13)}}, "
            "the CHU_ID of the preproc table - the runs of the night proper, both kept; {} for every run "
            "of every night")
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f'cfg.sleep_night_runs = {value!r}: {form}')
    out = {}
    for name, nights in value.items():
        if not isinstance(name, str) or not isinstance(nights, dict):
            raise ValueError(f'cfg.sleep_night_runs = {value!r}: {form}')
        for ses, runs in nights.items():
            try:
                key = (name, session_key(ses))
                if isinstance(runs, (str, bytes)) or len(runs) != 2:
                    raise ValueError(f'runs {runs!r}: expected two, the first and the last')
                first, last = (run_key(r) for r in runs)
            except (TypeError, ValueError) as error:
                raise ValueError(f'cfg.sleep_night_runs, {name!r} session {ses!r}: {error} ({form})') from None
            if int(first) > int(last):
                raise ValueError(f'cfg.sleep_night_runs, {name!r} session {ses!r}: runs {tuple(runs)!r}, the '
                                 f'first after the last ({form})')
            if key in out:
                raise ValueError(f'cfg.sleep_night_runs, {name!r}: session {ses!r} given twice')
            out[key] = (first, last)
    if sub is None:
        return out
    return out.get((sub, session_key(session)))


def unmatched_night_runs(value, nights):
    """The nights of cfg.sleep_night_runs (`value`, checked by night_runs_of) that are none of
    `nights`, the (CHU_ID, session) of the preproc table: a message for each - the setting of such a
    night is never read, its every run the night proper. A CHU_ID absent is named with those of
    `nights` (the setting is keyed by the CHU_ID of the table, 'GRE_2026_QZAe', not 'QZAe').

    >>> unmatched_night_runs({'QZAe': {1: (5, 13)}, 'B': {2: (1, 3)}}, [('A_GREs', 1), ('B', 1)])
    ["'QZAe' is not a CHU_ID of the preproc table (its CHU_IDs: ['A_GREs', 'B'])", "'B' has no session 2 in the preproc table (its sessions: [1])"]
    """
    known = {}
    for sub, ses in nights:
        known.setdefault(sub, set()).add(session_key(ses))
    messages = []
    for sub, ses in night_runs_of(value):
        if sub not in known:
            message = f'{sub!r} is not a CHU_ID of the preproc table (its CHU_IDs: {sorted(known)})'
            if message not in messages:
                messages.append(message)
        elif ses not in known[sub]:
            messages.append(f'{sub!r} has no session {ses} in the preproc table (its sessions: '
                            f'{sorted(known[sub])})')
    return messages


def by_run(name, value, text_allowed):
    """{'01': value} of a setting given run by run ({1: ..., 2: ...}), checked; a text, given for
    every run, as it is when `text_allowed`."""
    if text_allowed and isinstance(value, str):
        return value
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise ValueError(f'cfg.{name} = {value!r}: expected {{run: text}}, e.g. {{1: ..., 2: ...}}'
                         + (', or one text for every run' if text_allowed else ''))
    try:
        keyed = {run_key(run): text for run, text in value.items()}
    except ValueError as error:
        raise ValueError(f'cfg.{name}: {error}') from None
    if len(keyed) < len(value):
        raise ValueError(f'cfg.{name} = {value!r}: a run given twice')
    return keyed


def of_run(name, value, run):
    """The value of cfg.<name> (instructions, run_labels) for one run: the text given for every run,
    or the entry of that run - '' when it has none."""
    keyed = by_run(name, value, text_allowed=True)
    return keyed if isinstance(keyed, str) else keyed.get(run_key(run), '')


# ======================================================================
# The forms a cfg field may take
# ======================================================================

def _as_columns(names):
    """cfg fields naming behav columns accept a single name or a list of names summed together."""
    if not names:
        return []
    return [names] if isinstance(names, str) else list(names)


def _as_list(value):
    """cfg accepts a single declaration ('del*') or a list of them (['del*', 'EOG1'])."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    return [str(v).strip() for v in value if str(v).strip()]


# ======================================================================
# Checks that need the recording (made by the step that has it; the place of a check_config.py)
# ======================================================================

def check_freqs(log_path, freqs, sfreq):
    """cfg.freqs (`freqs`) as a list of bands, each a list of (low, high) sub-bands, checked against
    the rate of the recording (`sfreq`, known in step05_B only). A flat list of tuples - the old form,
    one band - is read as one band."""
    from logger_config import setup_logger
    from .paths import band_label
    logger = setup_logger('functions - check_freqs', log_path)
    if not freqs:
        logger.error('cfg.freqs is empty')
        raise ValueError('cfg.freqs is empty: name at least one frequency band, e.g. '
                         '[[(70, 90), (80, 100), (90, 110)]].')
    if all(isinstance(b, tuple) and len(b) == 2 and not isinstance(b[0], (list, tuple)) for b in freqs):
        logger.warning('cfg.freqs is a flat list of sub-bands (the old form): read as ONE band, '
                       'their mean. Write [[...]] to say so, or [[(1, 6)], [(5, 12)]] for '
                       'separate bands')
        freqs = [list(freqs)]
    nyquist = sfreq / 2
    bands = []
    for band in freqs:
        sub_bands = [tuple(float(f) for f in sb) for sb in band]
        for lo, hi in sub_bands:
            if not 0 < lo < hi < nyquist:
                logger.error(f'Sub-band ({lo:g}, {hi:g}) Hz of cfg.freqs is outside (0, {nyquist:g}) Hz')
                raise ValueError(f'cfg.freqs: the sub-band ({lo:g}, {hi:g}) Hz must lie between 0 and '
                                 f'the Nyquist frequency of the recording, {nyquist:g} Hz (sampled at '
                                 f'{sfreq:g} Hz - see cfg.down_freq), with low < high.')
        bands.append(sub_bands)
    labels = [band_label(b) for b in bands]
    doubled = sorted({lab for lab in labels if labels.count(lab) > 1})
    if doubled:
        logger.error(f'cfg.freqs: several bands would be written to the same file: {doubled}')
        raise ValueError(f'cfg.freqs: several bands cover the same range {doubled}, and would be '
                         f'written to the same file. Keep one of each.')
    return bands


def check_envelope_down_freq(log_path, down_freq, sfreq, bands):
    """How many samples of the signal (`sfreq`) make one of the envelopes at cfg.envelope_down_freq
    (`down_freq`; None: 1, not down-sampled), checked against the sub-bands of `bands` (check_freqs):
    a divisor of the rate, fast enough for the widest sub-band (seegma.preprocess.envelope.
    envelope_decimation). ValueError otherwise."""
    from logger_config import setup_logger
    from seegma.preprocess.envelope import envelope_decimation
    logger = setup_logger('functions - check_envelope_down_freq', log_path)
    try:
        decim = envelope_decimation(sfreq, down_freq, bands)
    except ValueError as error:
        logger.error(f'cfg.{error}')
        raise ValueError(f'cfg.{error}') from None
    logger.info(f'Envelopes at {sfreq / decim:g} Hz' + (f' (one sample in {decim} of the {sfreq:g} Hz '
                                                         f'signal, anti-aliased; cfg.envelope_down_freq)'
                                                         if decim > 1 else ' (cfg.envelope_down_freq = None)'))
    return decim
