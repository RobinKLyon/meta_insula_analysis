"""Step05_A: the sleep stages of a night, every 30 s, from the BIDS dataset of step04.

    SleepScoringSettings    what cfg.py says of the scoring (from_cfg): the scalp channels YASA
                            reads, the artefact threshold, the expert's scoring file
    load_expert             the scoring of an expert for a night (cfg.sleep_expert_file), to bring in as
                            the method 'expert'; None without one
    patient_metadata        the age and sex of the subject (preproc table), which YASA uses
    score_session           SleepSEEG on the good sEEG contacts and, when it can run, YASA on the
                            scalp EEG of every run of the session, scored as one night, and the
                            expert's scoring set on the same epochs; the table of the epochs - the
                            stage of each method of SCORING_METHODS -, and what was used
    write_scoring           that table (<session>_sleepstages.tsv) and its sidecar (.json), the
                            dataset_description.json of derivatives/sleep_scoring/, the figures
    kept_stages             the table with the stage of one method as 'stage' (and its stability of
                            the sEEG as 'stability_SEEG')
    read_sleep_stages       the table, for step05_B and step06: the stage of cfg.sleep_scoring_method
    last_wake_period        for step05_B, cfg.baseline = 'last_wake': the most stable
                            cfg.baseline_dur of the wake just before the first epoch of sleep, from
                            that table
    suggest_period          for step05_B, cfg.baseline = 'period' without a period in the preproc
                            table: the most stable cfg.baseline_dur of wake of the night, suggested
    period_stages           the share of each stage in a baseline period
    check_period_stages     that share, logged - with a warning when the period is not all wake

The runs of a session are the recordings of one night and are scored together: SleepSEEG normalises
its features over the whole night - or over the runs of the night proper, when cfg.sleep_night_runs
gives them for this night (a long wake in the evening, of very varied activity, would otherwise be
taken in the statistics of sleep): every run is still scored, with the statistics of those runs
(seegma.sleep.score_night, `night`), and the column 'night' of the table says which epochs they are -
step05_B looks for the first epoch of sleep among them (cfg.baseline = 'last_wake'). Like step05_B, the contacts bad in at least one run are left out
of every run (session_bad_channels), so that the night keeps the same bipolar channels.

Each run is read electrode by electrode, never whole: its contacts demeaned, the line noise notched
(cfg.line_freq and its first two harmonics, +/- 2 Hz), resampled to 256 Hz (seegma.sleep.prepare), as
step02 of seeg_automaticsleepscoring did before SleepSEEG; then each contact minus the next one of its
electrode (seegma.sleep.sleepseeg_pairs - a bad contact is not bridged), and the features of every
epoch. The scalp channels of YASA are prepared the same way: the EEG of cfg.yasa_eeg (two names: their
difference), the EOG (cfg.yasa_eog: True, the channels of type eog - two: their difference, one
when the other is bad -; a name, that EOG alone; False, none), the EMG of cfg.yasa_emg. YASA scores them once every run is read, the runs put end to end
(cfg.yasa_scope = 'night', _yasa_night): it scales its features over the recording it is given and
counts its time from its start, so a run scored alone ('run') is scaled on itself.

The first epoch of each run starts with it (cfg.sleep_epoch_start = 0, the default): the grid of a scoring
made on the recording itself, as an expert's. With cfg.sleep_epoch_start = 'run' it starts 1.25 s in - the
margin SleepSEEG's window needs before an epoch -, with 'sleepseeg' at the next :29 or :59 s of its clock: the
grid of SleepSEEG and of the MATLAB pipeline, to compare with them (seegma.sleep.epoch_start) - or at any
number of seconds it gives.
YASA scores from the same sample, so that both methods give the same epochs. On the 'sleepseeg' grid,
a run without a measurement date starts as if at :00. A first epoch less than 1.25 s in has no signal
before it for SleepSEEG's window: it is padded with the mirror of the start of the run
(seegma.sleep.epoch_features, pad=True), and the log says so.

The scoring of an expert (cfg.sleep_expert_file, seegma.sleep.read_expert) is the method 'expert': its stage
on every epoch that starts where one of its own starts, unscored on the others. Its epochs must be those
of the pipeline: the grids differ, and the night stops saying so, when none of its epochs matches
(without cfg.automatic_scoring, below, its own epochs are taken).
Nothing of the expert's scoring enters 'both', which stays SleepSEEG and YASA; the agreement of the
expert with each (share and kappa) goes to the tracking table and the sidecar.

Every method of SCORING_METHODS is written, each in its columns (stage_both, stage_sleepseeg, stage_yasa;
n/a for 'both' and 'yasa' when YASA did not run): what depends on the method costs nothing once
SleepSEEG and YASA have scored, so cfg.sleep_scoring_method is read by step06, which judges the epochs
by the stage of that method (step05_B shows it where the baseline period is chosen) - changing it
needs no new scoring. step05_A reads it only to stop at once when it needs YASA and YASA cannot run.

With cfg.automatic_scoring = False, neither SleepSEEG nor YASA runs: the expert's scoring is the only
method, the one step05_B and step06 keep whatever cfg.sleep_scoring_method says, the columns of the
others n/a.
The epochs are the expert's, onset and duration as its file gives them - of any length, anywhere, not
on a grid of the pipeline (cfg.sleep_epoch_start is not read); those past the end of a run left out.
The sEEG is then read for its stability only, which step05_B finds the baseline of the night by.

The stability of the sEEG (stability_SEEG_<method>): on each bipolar channel of SleepSEEG, the
standard deviation of each window (cfg.artefact_window s) of each epoch, z-scored within the stage of
the method; an epoch's index the median over the channels of its largest |z|
(seegma.sleep.stability_index) - a movement, the muscles raise it, not one epileptic or noisy contact.

Nothing of the baseline of the night is done here: step05_B finds it, or the period it suggests,
in the stages and the stability of this table (last_wake_period, suggest_period), with the settings
of its own run.
"""
import glob
import warnings
from dataclasses import dataclass
from functools import partial

from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from ._cfg_defaults import night_runs_of, session_key, unmatched_night_runs
from mne_bids import read_raw_bids
from seegma.naming import electrode_key
from seegma.sleep import (EPOCH_SEC, UNSCORED_LABELS, MARGIN_SEC, SCORING_METHODS, SCORING_RATE, STAGES, artefact_index,
                          combine_stages, count_epochs, epoch_features, epoch_start,
                          epoch_window_std, epochs_window_std, expert_codes, final_stage, lowpass, prepare_signal,
                          read_expert, score_night, sleepseeg_pairs, stability_index, window_std, yasa_stages)
from seegma.sleep.events import stage_of
from seegma.sleep.plots import plot_confusion, plot_donuts, plot_hypnograms
from seegma.sleep.quality import (channel_agreement, channel_regions, epochs_psd, hourly_stability,
                                  plot_channel_agreement, plot_epoch_spectrogram, plot_stability,
                                  plot_stage_probabilities, plot_stage_psd, sleep_statistics, stage_confidence,
                                  stage_psd, yasa_hypnogram)
from seegma.sleep.table import sleep_onset
from seegma.sleep.table import (agreement as _agreement, expert_codes_of, kept_stages,
                                last_wake_baseline, longest_wake as _longest_wake, night_start, period_stages,
                                stability_column, stage_column, suggest_baseline)
from seegma.version import stamp
from redaction import redact

__all__ = ['SLEEP_COLUMNS', 'SLEEPSEEG_COLUMNS', 'SleepScoringSettings', 'Step05ASettings', 'ScoringSet',
           'patient_metadata', 'load_expert', 'score_session', 'scoring_settings', 'sleepseeg_key', 'write_sleepseeg',
           'read_sleepseeg', 'sleepseeg_source', 'number_unnumbered_scoring', 'scoring_set_for', 'write_scoring_set',
           'warn_unmatched_night_runs', 'scoring_summary', 'write_scoring', 'scoring_set_text', 'read_sleep_stages',
           'epoch_stages',
           'last_wake_period', 'suggest_period', 'check_period_stages']

# What the stage of each method of SCORING_METHODS (cfg.sleep_scoring_method) is, and what it says where it
# has none
_METHODS_TEXT = {'both': ("where SleepSEEG and YASA (its artefacts replaced by SleepSEEG's stage) agree",
                          'disagreement (the two methods differ)'),
                 'sleepseeg': ('SleepSEEG', 'unscored'),
                 'yasa': ('YASA', 'artefact (its scalp EEG too noisy)'),
                 'expert': ("the expert's scoring (cfg.sleep_expert_file)", 'unscored')}


# The columns of the table, in order; the stage codes as seegma.sleep.STAGES (0 wake ... 4 REM), -1
# an epoch with no stage. The names of the MATLAB pipeline are kept: _SEEG for SleepSEEG, _PSG for
# YASA (the scalp EEG of the polysomnography)
SLEEP_COLUMNS = {
    'run': 'the BIDS run the epoch is in',
    'onset': 'start of the epoch, in s from the first sample of its run (as in the BIDS dataset)',
    'duration': 'duration of the epoch (s)',
    'sample': 'start of the epoch, in samples of its run at the rate of the BIDS dataset',
    'datetime': 'start of the epoch on the clock of the recording (its measurement date)',
    'night': 'True: an epoch of the night proper (cfg.sleep_night_runs; every run without it), the epochs '
             'SleepSEEG normalises its features over - the others are scored all the same -, and those '
             'the first epoch of sleep is looked for in (the baseline last_wake of step05_B)',
    **{stage_column(m): f"the stage of cfg.sleep_scoring_method = '{m}', {what}: wake, N1, N2, N3, REM, "
                        f"{none}" + {'sleepseeg': ' (no channel could score the epoch)', 'expert': ', unscored (no epoch of the expert starting there); '
                                                                'n/a everywhere when no expert scoring was given'
                                     }.get(m, ', unscored; n/a everywhere when YASA did not run')
       for m, (what, none) in _METHODS_TEXT.items()},
    'stage_SEEG': 'SleepSEEG: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM; n/a where no channel could score the epoch',
    'probStage_SEEG': 'SleepSEEG: posterior probability of its stage (above 0.5: confident; 0 where no '
                      'channel could score the epoch)',
    **{stability_column(m): f'stability of the sEEG: on each bipolar channel of SleepSEEG, the largest '
                            f'|z| of the log10 standard deviations of the windows of the epoch '
                            f'(cfg.artefact_window s), z-scored over the windows of the epochs of the '
                            f'same stage ({stage_column(m)}); the median over the channels. Low: stable'
       for m in _METHODS_TEXT},
    'stage_PSG': 'YASA: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM',
    'probStage_PSG': 'YASA: probability of its stage',
    'absMaxSTDval_PSG': 'artefact index of the scalp EEG: the largest |z| of the log10 standard '
                        'deviations of its windows (cfg.artefact_window s), z-scored over the windows '
                        'of the epochs of the same YASA stage',
    'stage_PSG_rej': 'YASA, -1 where absMaxSTDval_PSG > cfg.thresh_reject_eeg (artefact)',
    'stage_PSG_corrected': "YASA, SleepSEEG's stage where the scalp EEG is an artefact",
    'stage_final': 'the stage SleepSEEG and YASA (corrected) agree on, -1 where they differ, n/a '
                   'where YASA did not score',
    'stage_final_N2N3': 'the same, N2 and N3 taken as one (2)',
    **{f'post_SEEG_{name}': f'SleepSEEG: {text}; n/a where no channel could score the epoch'
       for name, text in (('wake', 'posterior probability of wake among wake, N2, N3, REM (the four sum to 1)'),
                          ('N2', 'posterior probability of N2 among wake, N2, N3, REM'),
                          ('N3', 'posterior probability of N3 among wake, N2, N3, REM'),
                          ('REM', 'posterior probability of REM among wake, N2, N3, REM'),
                          ('N1_vs_wake', 'probability of N1 rather than wake (its two-class trees): an epoch '
                                         'found wake is N1 when it is above 0.5'),
                          ('N1_vs_N2', 'probability of N1 rather than N2: an epoch found N2 is N1 when it is '
                                       'above 0.5 (an epoch found N3 is never tested)'),
                          ('N1_vs_REM', 'probability of N1 rather than REM: an epoch found REM is N1 when it '
                                        'is above 0.5'))},
    **{f'post_PSG_{stage}': f'YASA: probability of {stage} (the five sum to 1); n/a where YASA did not score'
       for stage in ('wake', 'N1', 'N2', 'N3', 'REM')},
    'stage_SEEG_allchans': 'SleepSEEG on every contact, the bad channels of the session in '
                           '(cfg.sleep_scoring_all_channels), as stage_SEEG; n/a everywhere without it',
    'probStage_SEEG_allchans': 'its probability, as probStage_SEEG',
    'stage_final_allchans': 'the stage SleepSEEG on every contact and YASA (corrected) agree on, as stage_final',
}
_CODES = ['stage_SEEG', 'stage_PSG', 'stage_PSG_rej', 'stage_PSG_corrected', 'stage_final',
          'stage_final_N2N3', 'stage_SEEG_allchans', 'stage_final_allchans']
# The columns of SleepSEEG's posteriors (score_night: R, W, N2, N3, then the first column of its
# two-class trees R/N1, W/N1, N2/N1 - the probability of NOT N1; SleepSEEG.m: sa==4, N2 once its codes
# are shifted) -> post_SEEG_*: (column, 1 - it)
_POSTERIORS = {'post_SEEG_wake': (1, False), 'post_SEEG_N2': (2, False), 'post_SEEG_N3': (3, False),
               'post_SEEG_REM': (0, False), 'post_SEEG_N1_vs_wake': (5, True), 'post_SEEG_N1_vs_N2': (6, True),
               'post_SEEG_N1_vs_REM': (4, True)}


@dataclass(frozen=True)
class SleepScoringSettings:
    """What cfg.py says of the scoring of a night (step05_A).

    method      cfg.sleep_scoring_method: the stage step05_B keeps - 'both' (where SleepSEEG and
                YASA agree), 'sleepseeg', 'yasa', 'expert'; 'expert' whatever it says without
                cfg.automatic_scoring. Every method is written whenever it can be: step05_A only
                checks that YASA can run when this one needs it
    automatic   cfg.automatic_scoring: whether SleepSEEG and YASA score the night (False: the
                expert's scoring only)
    eeg        cfg.yasa_eeg: the scalp EEG channel YASA reads, or two (their difference); () none
    eog         cfg.yasa_eog: True, YASA reads the channels of type eog (two: their difference, the
                one left when the other is bad); a name, that EOG alone (none when it is bad); False,
                no EOG
    emg         cfg.yasa_emg: the EMG channel YASA reads, or two; () none
    yasa_scope  cfg.yasa_scope: what YASA scores at once - 'night', the runs of the session put end to
                end (its features are scaled over what it is given, and it reads the time since the
                start), or 'run', each run on its own (step05_A until 2026-11-10)
    threshold   cfg.thresh_reject_eeg: artefact index above which YASA's stage is not trusted
    window_sec  cfg.artefact_window: the windows of the artefact index (s)
    epoch_start cfg.sleep_epoch_start: where the first epoch of each run starts - a number of seconds
                into the run (0, the default: the grid of an expert's scoring), 'run' 1.25 s in, or
                'sleepseeg' at the next :29 or :59 s of the clock (seegma.sleep.epoch_start)
    expert      cfg.sleep_expert_file: where the file of the expert's scoring of a night is ('{sub}',
                '{ses}' for its subject and session), or None
    expert_labels   cfg.sleep_expert_labels: what the labels of that file mean, besides W, N1-N3, R, 0-4
    night_runs  cfg.sleep_night_runs, checked: {(CHU_ID, session): (first, last)}, the runs of a night
                that are the night proper (night_runs_of)
    line_freq, naming   cfg.line_freq, cfg.channel_naming
    all_channels    cfg.sleep_scoring_all_channels: SleepSEEG scores the night a second time on every
                contact, the bad ones of the session in (stage_SEEG_allchans), to compare with
    psd_chans, psd_atlas    cfg.psd_chans: the spectrum of each stage drawn for the regions of the
                anatomy file too (column cfg.psd_atlas), besides the scalp EEG
    start_night, min_sleep, max_wake    cfg.start_night, cfg.sleep_onset_min_sec,
                cfg.sleep_onset_max_wake_sec: the onset of sleep the statistics of the night count
                the latencies from (seegma.sleep.sleep_onset), as step05_B finds it
    sleepseeg_set   cfg.sleepseeg_set: the set whose SleepSEEG a new set takes ('02'), None the last
                with the same settings (scored again when none has), 'new' scored again (sleepseeg_source)
    """
    method: str = 'both'
    automatic: bool = True
    expert: object = None
    expert_labels: object = None
    eeg: tuple = ()
    eog: object = True
    emg: tuple = ()
    yasa_scope: str = 'night'
    threshold: float = 3.0
    window_sec: float = 5.0
    epoch_start: object = 0
    night_runs: object = None
    line_freq: int = 50
    naming: str = 'plain'
    all_channels: bool = False
    psd_chans: bool = False
    psd_atlas: str = 'Destrieux'
    start_night: object = None
    min_sleep: float = 0.0
    max_wake: float = 0.0
    sleepseeg_set: object = None

    @property
    def needs_yasa(self):
        return self.method in ('both', 'yasa')

    def expert_path(self, sub, session):
        """The file of the expert's scoring of a night; None when cfg.sleep_expert_file is None."""
        if not self.expert:
            return None
        return self.expert.format(sub=sub, ses=str(int(session)).zfill(2))

    def night_runs_of(self, sub, session):
        """(first, last) of the runs of the night proper of `sub`, `session` (cfg.sleep_night_runs), as
        '05'; None when the setting leaves the night out: every run."""
        return (self.night_runs or {}).get((sub, session_key(session)))

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of the configuration a step loaded (checked by _cfg_defaults.complete_cfg)."""
        return cls(method=cfg.sleep_scoring_method if cfg.automatic_scoring else 'expert',
                   automatic=cfg.automatic_scoring, eeg=_names(cfg.yasa_eeg), eog=cfg.yasa_eog,
                   emg=_names(cfg.yasa_emg), yasa_scope=cfg.yasa_scope,
                   threshold=float(cfg.thresh_reject_eeg),
                   window_sec=float(cfg.artefact_window), epoch_start=cfg.sleep_epoch_start,
                   expert=cfg.sleep_expert_file, expert_labels=cfg.sleep_expert_labels,
                   night_runs=night_runs_of(cfg.sleep_night_runs), line_freq=cfg.line_freq,
                   naming=cfg.channel_naming, all_channels=bool(cfg.sleep_scoring_all_channels),
                   psd_chans=bool(cfg.psd_chans), psd_atlas=cfg.psd_atlas, start_night=cfg.start_night,
                   min_sleep=float(cfg.sleep_onset_min_sec), max_wake=float(cfg.sleep_onset_max_wake_sec),
                   sleepseeg_set=getattr(cfg, 'sleepseeg_set', None))


@dataclass(frozen=True)
class Step05ASettings:
    """The settings of step05_A, gathered once by the script (`s = func.Step05ASettings.from_cfg(cfg)`).

    scoring     how the night is scored (SleepScoringSettings)
    has_sleep   whether a step reads the stages (cfg.has_sleep: a night, or a task with cfg.sleep_task)
    """
    scoring: SleepScoringSettings
    has_sleep: bool = True

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of step05_A of the configuration a step loaded (func.load_config)."""
        return cls(scoring=SleepScoringSettings.from_cfg(cfg), has_sleep=cfg.has_sleep)


def _names(value):
    """A channel setting as a tuple of names: None / False / '' -> (), 'Cz' -> ('Cz',)."""
    if not value:
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def patient_metadata(patients_info, sub):
    """(age, male) of the subject, from the age and sex columns of the preproc table (M: 1, F: 0);
    None for what the table does not give."""
    rows = patients_info[patients_info['CHU_ID'] == sub]
    age = male = None
    if 'age' in rows and len(rows):
        try:
            age = float(rows['age'].iloc[0])
            age = age if np.isfinite(age) else None
        except (TypeError, ValueError):
            age = None
    if 'sex' in rows and len(rows):
        male = {'M': 1, 'F': 0}.get(str(rows['sex'].iloc[0]).strip().upper()[:1])
    return age, male


def _needs_expert(settings):
    """The setting that makes the expert's scoring needed, for the messages."""
    return ("cfg.sleep_scoring_method = 'expert'" if settings.automatic else
            'cfg.automatic_scoring = False')


def load_expert(log_path, settings, sub, session):
    """The scoring of the expert for a night (seegma.sleep.read_expert), from the file cfg.sleep_expert_file
    gives for `sub` and `session`; None when it names none. A night whose file is not there is scored
    without it, saying so - unless cfg.sleep_scoring_method is 'expert' or cfg.automatic_scoring False,
    which cannot do without."""
    logger = setup_logger('functions - load_expert', log_path)
    path = settings.expert_path(sub, session)
    if path is None:
        return None
    if not os.path.isfile(path):
        message = f"cfg.sleep_expert_file: no scoring file {path} for {sub}, session {session}"
        if settings.method == 'expert':
            raise FileNotFoundError(f"{message}, and {_needs_expert(settings)} needs it")
        logger.warning(f'{message}: no expert method for this night')
        return None
    expert = read_expert(path, settings.expert_labels, any_duration=not settings.automatic)
    logger.info(f"Expert scoring {path}: {len(expert)} epochs, {expert['stage'].value_counts().sort_index().to_dict()} "
                f"(codes: {STAGES}, -1 unscored)")
    return expert


# ======================================================================
# Scoring
# ======================================================================

def _find(names, wanted):
    """The channels of `names` named `wanted`, whatever their case; KeyError naming those absent."""
    lower = {n.lower(): n for n in names}
    missing = [w for w in wanted if w.lower() not in lower]
    if missing:
        raise KeyError(missing)
    return [lower[w.lower()] for w in wanted]


def _one_channel(raw, names, sfreq, line_freq):
    """One channel at 256 Hz, prepared (seegma.sleep.prepare), in VOLTS: `names`' only one, or the
    first minus the second."""
    data, _ = prepare_signal(raw.get_data(picks=list(names)), sfreq, line_freq)
    return data[0] - data[1] if len(names) == 2 else data[0]


def _start_second(raw):
    """The second of the minute a run starts at (with its fraction), and its measurement date
    (naive); (0, None) without one."""
    date = raw.info['meas_date']
    if date is None:
        return 0.0, None
    date = date.replace(tzinfo=None)
    return date.second + date.microsecond / 1e6, date


def _scalp_channels(logger, raw, bads, settings):
    """(eeg, eog, emg): the names YASA reads in this run, each () when not read. The EEG must be
    good (ValueError otherwise, when YASA is needed); the EOG and EMG are left out, saying so, when
    bad."""
    names, kinds = raw.ch_names, dict(zip(raw.ch_names, raw.get_channel_types()))
    bad = set(bads) | set(raw.info['bads'])
    eeg = ()
    if settings.eeg:
        try:
            eeg = tuple(_find(names, settings.eeg))
        except KeyError as error:
            raise ValueError(f'cfg.yasa_eeg {list(settings.eeg)}: {error.args[0]} not in the recording '
                             f'(its EEG channels: {[n for n in names if kinds[n] == "eeg"]})') from None
        if set(eeg) & bad:
            raise ValueError(f'cfg.yasa_eeg {list(eeg)}: {sorted(set(eeg) & bad)} marked bad (step03) '
                             f'in at least one run of the session: YASA cannot read it. Name another '
                             f'EEG channel in cfg.yasa_eeg, or set cfg.sleep_scoring_method = '
                             f"'sleepseeg'")
    eog = ()
    if isinstance(settings.eog, str):
        try:
            eog = tuple(_find(names, (settings.eog,)))
        except KeyError as error:
            raise ValueError(f'cfg.yasa_eog {settings.eog!r}: {error.args[0]} not in the recording '
                             f'(its EOG channels: {[n for n in names if kinds[n] == "eog"]})') from None
        if set(eog) & bad:
            logger.warning(f'cfg.yasa_eog {settings.eog!r}: {list(eog)} bad (step03): YASA scores '
                           f'without the EOG')
            eog = ()
    elif settings.eog:
        found = [n for n in names if kinds[n] == 'eog']
        good = [n for n in found if n not in bad]
        if not found:
            logger.warning('cfg.yasa_eog is True but the recording has no channel of type eog: YASA '
                           'scores without the EOG')
        elif not good:
            logger.warning(f'Every EOG channel is bad ({found}): YASA scores without the EOG')
        else:
            if len(good) > 2:
                logger.warning(f'{len(good)} good EOG channels {good}: YASA reads the first two, '
                               f'{good[:2]}, their difference')
            eog = tuple(good[:2])
            if len(good) < len(found):
                logger.info(f'EOG {sorted(set(found) - set(good))} bad: YASA reads {list(eog)}')
    emg = ()
    if settings.emg:
        try:
            emg = tuple(_find(names, settings.emg))
        except KeyError as error:
            raise ValueError(f'cfg.yasa_emg {list(settings.emg)}: {error.args[0]} not in the '
                             f'recording') from None
        if set(emg) & bad:
            logger.warning(f'cfg.yasa_emg {list(emg)}: {sorted(set(emg) & bad)} bad: YASA scores '
                           f'without the EMG')
            emg = ()
    return eeg, eog, emg


def _bipolar(raw, pairs, indices, sfreq, line_freq):
    """The bipolar channels `indices` of `pairs` (contacts of one electrode), prepared (seegma.sleep.prepare)
    at 256 Hz, in uV: the electrode read alone."""
    names = sorted({n for i in indices for n in pairs[i]}, key=raw.ch_names.index)
    data, _ = prepare_signal(raw.get_data(picks=names, units='uV'), sfreq, line_freq)
    position = {n: k for k, n in enumerate(names)}
    return np.vstack([data[position[pairs[i][0]]] - data[position[pairs[i][1]]] for i in indices])


def _yasa_night(logger, score, runs, scalp, age, male):
    """(stages, confidences), one array per run: YASA on the runs of a night put end to end, scored in
    ONE call (cfg.yasa_scope = 'night'); a third, the probability of each stage of each run
    (n_epochs, 5), when `score` gives them (yasa_stages with with_proba).

    YASA scales each of its features over the recording it is given (a robust z, after a smoothing
    over 7.5 min), and gives its classifier the time since the start of that recording and its share
    of the whole. Scored run by run, each run of a night is scaled on itself - an hour of N2 alone
    has no wake nor N3 to stand against - and starts again at time zero; scored at once, the night is
    what YASA was trained on. The gaps between two runs are not known to it: the time it counts is
    that of the signal.

    `runs`: [(run, n_epochs, {'eeg': signal, 'eog': signal or None, 'emg': signal or None})], in
    the order of the night, each signal at SCORING_RATE and holding exactly the epochs of its run
    (from the start of its first epoch), so that the epochs of the whole fall on those of each run.
    The EOG, or the EMG, is read only when every run has it (YASA takes the same channels throughout):
    otherwise it is left out of the night, with a warning, and of `scalp` ({run: {'EEG': ..., 'EOG':
    ..., 'EMG': ...}}, what the sidecar says YASA read). `score`: seegma.sleep.yasa_stages."""
    samples = int(round(EPOCH_SEC * SCORING_RATE))
    for run, n_epochs, parts in runs:
        if len(parts['eeg']) != n_epochs * samples:
            raise ValueError(f"Run {run}: {len(parts['eeg'])} scalp EEG samples, expected {n_epochs * samples} "
                             f"({n_epochs} epochs of {EPOCH_SEC} s at {SCORING_RATE} Hz): the epochs of the "
                             f"night would not fall on those of its runs.")
    signals = {}
    for kind in ('eeg', 'eog', 'emg'):
        have = [run for run, _, parts in runs if parts[kind] is not None]
        signals[kind] = (np.concatenate([parts[kind] for _, _, parts in runs]) if len(have) == len(runs)
                         else None)
        if have and signals[kind] is None:
            lacking = [run for run, _, parts in runs if parts[kind] is None]
            logger.warning(f"The {kind.upper()} is good in runs {have} and not in {lacking}: YASA reads the "
                           f"same channels over the whole night, so it scores without the {kind.upper()} "
                           f"(cfg.yasa_scope = 'run' scores each run with what it has)")
            for run in have:
                scalp[run][kind.upper()] = ''
    counts = [n_epochs for _, n_epochs, _ in runs]
    total = int(np.sum(counts))
    found, confidence, *more = score(signals['eeg'], SCORING_RATE, signals['eog'], signals['emg'], age, male)
    stage, prob = np.full(total, np.nan), np.full(total, np.nan)
    n = min(len(found), total)
    stage[:n], prob[:n] = found[:n], confidence[:n]
    proba = np.full((total, 5), np.nan)     # the probability of each stage, when the scorer gives them
    if more:
        proba[:n] = more[0][:n]
    if len(found) != total:
        logger.warning(f'YASA scored {len(found)} epochs of the night, for {total}: the last {total - n} '
                       f'unscored' if len(found) < total else
                       f'YASA scored {len(found)} epochs of the night, for {total}: those past the last left out')
    logger.info(f"YASA on the {len(runs)} run(s) of the night together (cfg.yasa_scope = 'night'), {total} "
                f"epochs: its features scaled over the night, its time counted from the first run"
                + (' (the gaps between the runs unknown to it)' if len(runs) > 1 else ''))
    bounds = np.cumsum([0] + counts)
    pieces = list(zip(bounds[:-1], bounds[1:]))
    if more:
        return [stage[a:b] for a, b in pieces], [prob[a:b] for a, b in pieces], [proba[a:b] for a, b in pieces]
    return [stage[a:b] for a, b in pieces], [prob[a:b] for a, b in pieces]


def _expert_epochs(expert, run, length):
    """(onsets, lengths, codes, left out): the epochs of `run` in the expert's scoring (read_expert),
    in the order of their onsets - those that end within the `length` s of the run; left out: the
    others."""
    rows = expert[expert['run'].isna() | (expert['run'] == str(run).zfill(2))].sort_values('onset')
    onsets, lengths = rows['onset'].to_numpy(float), rows['duration'].to_numpy(float)
    keep = (onsets >= 0) & (onsets + lengths <= length + 1e-6)
    return onsets[keep], lengths[keep], rows['stage'].to_numpy(float)[keep], int((~keep).sum())


def _label(names):
    return '-'.join(names) if names else ''


def warn_unmatched_night_runs(cfg):
    """Warn of each night of cfg.sleep_night_runs the preproc table has not - keyed by a CHU_ID that
    is not one of the table ('QZAe' for 'GRE_2026_QZAe'), or a session it lacks: its setting is never
    read, and the night is scored with every run as the night proper (check_config reports it as an
    error). Returns the messages."""
    from seegma.io.tables import read_edited_csv
    from .paths import table_columns

    if not cfg.sleep_night_runs:
        return []
    table = table_columns(read_edited_csv(cfg.preproc_table, header=0)).dropna(subset=['CHU_ID', 'session'])
    messages = unmatched_night_runs(cfg.sleep_night_runs,
                                    table[['CHU_ID', 'session']].itertuples(index=False, name=None))
    logger = setup_logger('main - step05_A')
    for message in messages:
        logger.warning(f'cfg.sleep_night_runs: {message} - its setting is not read: that night is scored '
                       f'with every run as the night proper')
    return messages


def _night_runs(logger, runs, night_runs):
    """The runs of `runs` (those of the session, '01'...) that are the night proper: those from the
    first to the last of `night_runs` (SleepScoringSettings.night_runs_of), every run when it is None.
    ValueError when the session has none of them."""
    if night_runs is None:
        return list(runs)
    first, last = (int(r) for r in night_runs)
    kept = [run for run in runs if first <= int(run) <= last]
    if not kept:
        raise ValueError(f'cfg.sleep_night_runs: runs {night_runs[0]} to {night_runs[1]} for the night proper, '
                         f'and this session has none of them (its runs: {list(runs)})')
    absent = [str(r).zfill(2) for r in range(first, last + 1) if str(r).zfill(2) not in set(kept)]
    if absent:
        logger.warning(f'cfg.sleep_night_runs: runs {night_runs[0]} to {night_runs[1]}, of which {absent} are '
                       f'not runs of this session (its runs: {list(runs)})')
    logger.info(f'The night proper (cfg.sleep_night_runs): runs {kept} - SleepSEEG normalises its features '
                f'over them and scores every run; runs {[r for r in runs if r not in kept]} are scored with '
                f'the statistics of the night proper')
    return kept


def score_session(log_path, night, bads, settings, age=None, male=None, expert=None, read_seeg=True,
                  night_runs=None, sleepseeg=None):
    """The sleep stages of a night: (table, used). `night`: [(run, paths)] of the runs of the session
    (get_sub_session_paths), `bads`: the channels bad in at least one of them (session_bad_channels),
    `settings`: SleepScoringSettings, `age` / `male`: for YASA (patient_metadata), `expert`: the
    scoring of an expert (load_expert), brought onto the epochs as the method 'expert'. `night_runs`:
    (first, last), the runs of the night proper (cfg.sleep_night_runs, settings.night_runs_of), None
    for every run: SleepSEEG normalises its features - z-scores them, and assigns each channel to its
    cluster - over the epochs of those runs only, and scores every epoch of every run with those
    statistics (seegma.sleep.score_night, `night`); the column 'night' of the table says which.

    table: one row per epoch, the columns of SLEEP_COLUMNS, in the order of the clock - the stage of
    every method of SCORING_METHODS, n/a for 'both' and 'yasa' without YASA, for 'expert' without an
    expert scoring. used: what was used - the bipolar channels, the scalp channels of each run, the
    methods scored, the epochs of the expert scoring matched, whether the sEEG was read, for the
    sidecar and the tracking table.

    YASA runs when the settings name an EEG channel and yasa can be imported (it is part of the
    seegma environment, docs/install.md); settings.method 'both' and 'yasa' need it, and say so
    before anything is computed.

    Without settings.automatic, neither SleepSEEG nor YASA runs: the method is the expert's only, the
    columns of the others n/a. The sEEG is then read for its stability only (step05_B finds the
    baseline of the night by it), and not at all when `read_seeg` is False,
    stability_SEEG_expert n/a. The epochs are then the expert's, as its file gives them (of any length,
    anywhere; those past the end of a run left out): cfg.sleep_epoch_start is not read.

    `sleepseeg`: SleepSEEG as an earlier set scored it (read_sleepseeg, chosen by sleepseeg_source): its
    columns, the stage of each bipolar channel alone, the standard deviations of the windows of the
    sEEG (the stability of the sEEG of every method) and its spectra are taken from it, and the sEEG is
    not read - only the scalp EEG. Its epochs must be those of this scoring (ValueError otherwise)."""
    logger = setup_logger('functions - score_session', log_path)
    proper = _night_runs(logger, [run for run, _ in night], night_runs)
    reuse = sleepseeg is not None and settings.automatic
    seeg_read = (settings.automatic or read_seeg) and not reuse
    all_channels = settings.automatic and settings.all_channels
    extra = []      # with all_channels, the bipolar channels with a bad contact, after the good ones
    yasa_ok = settings.automatic and bool(settings.eeg)
    if yasa_ok:
        try:
            import yasa  # noqa: F401
        except ModuleNotFoundError:
            yasa_ok = False
            if settings.needs_yasa:
                raise ModuleNotFoundError(
                    f"cfg.sleep_scoring_method = {settings.method!r} needs yasa, which this Python "
                    f"environment lacks: the seegma environment holds it (docs/install.md) - run the step "
                    f"in it, or set cfg.sleep_scoring_method = 'sleepseeg'", name='yasa')
            logger.warning('yasa is missing from this Python environment (the seegma environment holds '
                           'it, docs/install.md): SleepSEEG only')
    elif settings.needs_yasa:
        raise ValueError(f"cfg.sleep_scoring_method = {settings.method!r} needs YASA, which reads the "
                         f"scalp EEG channel cfg.yasa_eeg names - and it names none")
    if settings.method == 'expert' and expert is None:
        raise ValueError(f"{_needs_expert(settings)} needs the scoring of an expert (cfg.sleep_expert_file)")
    if expert is not None and len(night) > 1 and expert['run'].isna().all():
        raise ValueError(f"the expert's scoring has no run column and the night has {len(night)} runs "
                         f"{[run for run, _ in night]}: add a run column to its file, to say which run each "
                         f"epoch belongs to")

    # --- the bipolar channels: from the good contacts of the first run, the same in every run (the
    # recordings opened without their data, read electrode by electrode below)
    raws = [(run, paths, read_raw_bids(paths['ieeg'], verbose='error')) for run, paths in night]
    first = raws[0][2]
    pairs = []
    if seeg_read:
        bad = set(bads) | set(first.info['bads'])
        every = [n for n, kind in zip(first.ch_names, first.get_channel_types()) if kind == 'seeg']
        contacts = [n for n in every if n not in bad]
        anodes, cathodes = sleepseeg_pairs(contacts, settings.naming)
        if not anodes:
            raise ValueError(f'No two neighbouring good contacts on one electrode among {len(contacts)}: '
                             + ('SleepSEEG has no bipolar channel to score' if settings.automatic else
                                'no bipolar channel to measure the stability of the sEEG on'))
        pairs = list(zip(anodes, cathodes))
        logger.info(('SleepSEEG' if settings.automatic else 'The stability of the sEEG (no automatic scoring)')
                    + f' on {len(pairs)} bipolar channels (each contact with the next of its '
                      f'electrode, {len(bads)} bad channel(s) of the session left out): '
                      f'{[f"{a}-{c}" for a, c in pairs]}')
        if all_channels:
            # every contact: the pairs of the good ones are among them (a bad contact, left out, is never
            # bridged), so that their features are computed once and the night scored twice
            good = set(pairs)
            extra = [pair for pair in zip(*sleepseeg_pairs(every, settings.naming)) if pair not in good]
            logger.info(f'cfg.sleep_scoring_all_channels: SleepSEEG scores the night a second time on every '
                        f'contact, {len(pairs) + len(extra)} bipolar channels, {len(extra)} of them with a bad '
                        f'contact: {[f"{a}-{c}" for a, c in extra]}' if extra else
                        'cfg.sleep_scoring_all_channels: no bad sEEG contact in the session, the scoring on every '
                        'contact is the same')
            pairs = pairs + extra
    elif reuse:
        logger.info(f"SleepSEEG of set {sleepseeg['set']}: its stages, its {len(sleepseeg['bipolar_channels'])} "
                    f"bipolar channels and the stability of the sEEG taken from it, the sEEG not read again")
    else:
        logger.info("No automatic scoring and read_seeg False: the sEEG is not read - the epochs of the "
                    "expert's scoring only, no stability of the sEEG")
    # the scalp channels, checked now rather than after SleepSEEG has run
    if yasa_ok:
        try:
            _scalp_channels(logger, first, bads, settings)
        except ValueError as error:
            if settings.needs_yasa:
                raise
            logger.warning(f'{error}: SleepSEEG only')
            yasa_ok = False
    n_good = len(pairs) - len(extra)       # the good bipolar channels, first in `pairs`
    electrodes = {}
    for i, (a, c) in enumerate(pairs):
        electrodes.setdefault((electrode_key(a, settings.naming) or (a,))[0], []).append(i)

    # the spectra of each epoch, for the figures of the control of the scoring (write_scoring): every
    # good scalp EEG of the session; with cfg.psd_chans, every good bipolar channel of SleepSEEG too
    psd_scalp = [n for n, kind in zip(first.ch_names, first.get_channel_types())
                 if kind == 'eeg' and n not in set(bads) | set(first.info['bads'])
                 and all(n in r.ch_names for _, _, r in raws)]
    psd_pairs = n_good if (settings.psd_chans and seeg_read) else 0
    spectra = {'freqs': None, 'scalp': {n: [] for n in psd_scalp}, 'seeg': [[] for _ in range(psd_pairs)]}
    if not psd_scalp:
        logger.warning('No good scalp EEG channel in the session: no spectrum of the scalp EEG by stage')

    def add_spectra(raw, sfreq, starts, lengths, bipolar=None, indices=()):
        """The spectrum of each epoch of the scalp EEG of `raw` (bipolar None), or of the bipolar
        channels `indices` of `bipolar` (one electrode)."""
        if bipolar is None:
            for name in psd_scalp:
                signal = _one_channel(raw, (name,), sfreq, settings.line_freq) * 1e6     # uV
                spectra['scalp'][name].append(epochs_psd(signal, SCORING_RATE, starts, lengths)[0])
            return
        for row, i in enumerate(indices):
            if i < psd_pairs:
                found, spectra['freqs'] = epochs_psd(bipolar[row], SCORING_RATE, starts, lengths)
                spectra['seeg'][i].append(found)

    features, rows, stds, seeg_stds, scalp = [], [], [], [], {}
    n_windows = int(EPOCH_SEC / settings.window_sec)
    psg_stage, psg_prob, psg_proba, expert_stage = [], [], [], []
    # the time-frequency of the night (write_scoring): the EEG of YASA, or the first good scalp EEG
    tf_channel = None
    tf_parts = []
    yasa_runs = []          # cfg.yasa_scope = 'night': the scalp signals of each run, scored after the loop
    n_expert_left = 0
    for run, paths, raw in raws:
        missing = sorted(({a for a, _ in pairs} | {c for _, c in pairs}) - set(raw.ch_names))
        if missing:
            raise ValueError(f'Run {run} lacks contacts of the first run ({missing}): every run of a '
                             f'night needs the same channels.')
        sfreq = raw.info['sfreq']
        n_times = int(np.ceil(raw.n_times * SCORING_RATE / sfreq))
        second, date = _start_second(raw)
        if not settings.automatic:
            # the epochs of the expert's scoring, as its file gives them: no grid of the pipeline
            onsets, lengths, codes, left = _expert_epochs(expert, run, raw.n_times / sfreq)
            n_expert_left += left
            n_epochs = len(onsets)
            if not n_epochs:
                logger.warning(f"Run {run}: the expert's scoring has no epoch in this run")
            logger.info(f"Run {run}: the {n_epochs} epochs of the expert's scoring"
                        + (f", {len(electrodes)} electrodes read one at a time" if seeg_read else '')
                        + (f"; {left} of its epochs past the end of the run ({raw.n_times / sfreq:.0f} s) left "
                           f"out" if left else ''))
            run_seeg_stds = np.full((len(pairs), n_epochs, max([int(v // settings.window_sec + 1e-9)
                                                                 for v in lengths], default=0)), np.nan)
            starts, samples = np.round(onsets * SCORING_RATE).astype(int), np.round(lengths * SCORING_RATE).astype(int)
            for electrode, indices in electrodes.items():
                bipolar = _bipolar(raw, pairs, indices, sfreq, settings.line_freq)
                run_seeg_stds[indices] = epochs_window_std(bipolar, SCORING_RATE, np.round(onsets * SCORING_RATE),
                                                           lengths, settings.window_sec)
                add_spectra(raw, sfreq, starts, samples, bipolar, indices)
                del bipolar
            add_spectra(raw, sfreq, starts, samples)
            seeg_stds.append(run_seeg_stds)
            rows.append(pd.DataFrame({
                'run': run, 'onset': onsets, 'duration': lengths,
                'sample': np.round(onsets * sfreq).astype(int),
                'datetime': [date + timedelta(seconds=float(o)) if date else None for o in onsets]}))
            expert_stage.append(codes)
            gc.collect()
            continue
        if settings.epoch_start == 'sleepseeg':
            if date is None:
                logger.warning(f'Run {run} has no measurement date: its epochs start 29 s in')
            elif second % 1:
                # the MATLAB pipeline reads the start from the EDF header, to the whole second: a
                # fraction here can put the grid of this run 30 s from MATLAB's
                logger.warning(f'Run {run} starts {second:.3f} s past the minute (measurement date '
                               f'{date}): the MATLAB pipeline reads whole seconds from the EDF header, so '
                               f'its epoch grid may differ from this one')
        start = epoch_start(second, SCORING_RATE, settings.epoch_start)
        padded = start < int(np.ceil(MARGIN_SEC * SCORING_RATE))
        if padded:
            logger.info(f'Run {run}: the first epoch starts {start / SCORING_RATE:.3f} s in, less than the '
                        f'{MARGIN_SEC} s of signal its window needs before it: padded with the mirror of '
                        f'the start of the run')
        n_epochs = count_epochs(n_times, start, SCORING_RATE)
        if n_epochs < 1:
            raise ValueError(f'Run {run} ({raw.n_times / sfreq:.0f} s) holds no whole epoch of '
                             f'{EPOCH_SEC} s')
        logger.info(f'Run {run}: {n_epochs} epochs of {EPOCH_SEC} s from {start / SCORING_RATE:.3f} s'
                    + (f', {len(electrodes)} electrodes read one at a time' if seeg_read else ''))
        run_features = np.empty((len(pairs), n_epochs, 24))
        run_seeg_stds = np.full((len(pairs), n_epochs, n_windows), np.nan)
        epoch_samples = int(round(EPOCH_SEC * SCORING_RATE))
        starts = start + np.arange(n_epochs) * epoch_samples
        for electrode, indices in electrodes.items():
            bipolar = _bipolar(raw, pairs, indices, sfreq, settings.line_freq)
            run_features[indices] = epoch_features(bipolar, SCORING_RATE, start, n_epochs, pad=padded)
            run_seeg_stds[indices] = epoch_window_std(bipolar, SCORING_RATE, start, n_epochs, settings.window_sec)
            add_spectra(raw, sfreq, starts, epoch_samples, bipolar, indices)
            del bipolar
        add_spectra(raw, sfreq, starts, epoch_samples)
        features.append(run_features)
        seeg_stds.append(run_seeg_stds)
        onsets = (start + np.arange(n_epochs) * EPOCH_SEC * SCORING_RATE) / SCORING_RATE
        rows.append(pd.DataFrame({
            'run': run, 'onset': onsets, 'duration': float(EPOCH_SEC),
            'sample': np.round(onsets * sfreq).astype(int),
            'datetime': [date + timedelta(seconds=float(o)) if date else None for o in onsets]}))

        # --- the expert's scoring, on these epochs
        codes = np.full(n_epochs, np.nan)
        if expert is not None:
            codes, left = expert_codes(expert, run, onsets)
            n_expert_left += left
            found = int(np.isfinite(codes).sum())
            if not found:
                theirs = expert[expert['run'].isna() | (expert['run'] == str(run).zfill(2))]['onset'].to_numpy(float)
                raise ValueError(
                    f"Run {run}: none of the expert's {len(theirs)} epochs starts where an epoch of the "
                    f"pipeline does (first onsets: pipeline {[round(float(o), 3) for o in onsets[:3]]} s, "
                    f"expert {[round(float(o), 3) for o in np.sort(theirs)[:3]]} s). Set "
                    f"cfg.sleep_epoch_start to the expert's first onset (0 if it is the recording start).")
            logger.info(f"Run {run}: the expert's scoring matches {found} of {n_epochs} epochs"
                        + (f"; {left} of its own epochs start where no epoch of the pipeline does (the "
                           f"last one of a run, or another grid)" if left else ''))
        expert_stage.append(codes)

        # --- YASA, and the artefacts of its EEG
        stage = np.full(n_epochs, np.nan)
        prob = np.full(n_epochs, np.nan)
        proba = np.full((n_epochs, 5), np.nan)
        run_stds = np.full((n_epochs, int(EPOCH_SEC / settings.window_sec)), np.nan)
        length = n_epochs * int(round(EPOCH_SEC * SCORING_RATE))
        if not yasa_ok and psd_scalp:       # no EEG of YASA: the time-frequency on the first good scalp EEG
            tf_channel = psd_scalp[0]
            tf_parts.append(np.asarray(_one_channel(raw, (tf_channel,), sfreq, settings.line_freq)[start:start + length]
                                       * 1e6, dtype=np.float32))
        if yasa_ok:
            eeg, eog, emg = _scalp_channels(logger, raw, bads, settings)
            scalp[run] = {'EEG': _label(eeg), 'EOG': _label(eog), 'EMG': _label(emg)}
            eeg_signal = _one_channel(raw, eeg, sfreq, settings.line_freq)
            others = {name: _one_channel(raw, chans, sfreq, settings.line_freq)[start:] if chans else None
                      for name, chans in (('eog', eog), ('emg', emg))}
            if settings.yasa_scope == 'run':
                found, confidence, every = yasa_stages(eeg_signal[start:], SCORING_RATE, others['eog'], others['emg'],
                                                       age, male, with_proba=True)
                n = min(len(found), n_epochs)
                stage[:n], prob[:n], proba[:n] = found[:n], confidence[:n], every[:n]
                logger.info(f"Run {run}: YASA on EEG {_label(eeg)}, EOG {_label(eog) or 'none'}, EMG "
                            f"{_label(emg) or 'none'}: {len(found)} epochs ({n_epochs} for SleepSEEG), the "
                            f"run scored on its own (cfg.yasa_scope = 'run')")
            else:
                # the signal of the epochs of this run, no more: put end to end with the other runs,
                # the epochs of the night fall on those of each run (_yasa_night)
                yasa_runs.append((run, n_epochs, {
                    'eeg': eeg_signal[start:start + length],
                    **{name: None if signal is None else signal[:length] for name, signal in others.items()}}))
                logger.info(f"Run {run}: EEG {_label(eeg)}, EOG {_label(eog) or 'none'}, EMG "
                            f"{_label(emg) or 'none'} read for YASA, scored with the other runs of the night")
            starts = start + np.arange(n_epochs) * EPOCH_SEC * SCORING_RATE
            run_stds = window_std(lowpass(eeg_signal, SCORING_RATE), SCORING_RATE, starts, settings.window_sec)
            tf_channel = _label(eeg)
            tf_parts.append(np.asarray(eeg_signal[start:start + length] * 1e6, dtype=np.float32))
            del eeg_signal, others
        psg_stage.append(stage)
        psg_prob.append(prob)
        psg_proba.append(proba)
        stds.append(run_stds)
        gc.collect()

    # --- the night, scored at once
    if yasa_runs:
        psg_stage, psg_prob, psg_proba = _yasa_night(logger, partial(yasa_stages, with_proba=True), yasa_runs,
                                                     scalp, age, male)
        del yasa_runs
    table = pd.concat(rows, ignore_index=True)
    table['night'] = table['run'].isin(proper).to_numpy()
    own = None
    if reuse:
        rows_of = _sleepseeg_rows(table, sleepseeg)         # the row of the earlier set of each epoch
        for column in SLEEPSEEG_COLUMNS:
            table[column] = sleepseeg['table'][column].to_numpy()[rows_of]
        if sleepseeg['own'] is not None:
            own = sleepseeg['own'][:, rows_of]
        del features
    elif settings.automatic:
        features = np.concatenate(features, axis=1)
        stage_seeg, prob_seeg, posterior, own = score_night(features[:n_good], night=table['night'].to_numpy(),
                                                            per_channel=True)
        # an epoch no channel scored: SleepSEEG (as MATLAB) calls it wake, with a probability of 0. It is
        # unscored here, so that no method, agreement or baseline counts it as wake
        unscored = prob_seeg == 0
        if unscored.any():
            logger.warning(f'{int(unscored.sum())} epoch(s) no channel could score (every feature of every '
                           f'bipolar channel missing): SleepSEEG calls them wake with a probability of 0, '
                           f'kept here as unscored')
        table['stage_SEEG'] = np.where(unscored, np.nan, stage_seeg)
        table['probStage_SEEG'] = prob_seeg
        for column, (k, n1) in _POSTERIORS.items():
            table[column] = 1 - posterior[:, k] if n1 else posterior[:, k]
        if all_channels:
            if extra:
                # each channel is normalised and assigned to its cluster on its own: those of the good
                # channels are the same here, the bad ones added
                stage_all, prob_all, _, own = score_night(features, night=table['night'].to_numpy(),
                                                          per_channel=True)
            else:
                stage_all, prob_all = stage_seeg, prob_seeg
            table['stage_SEEG_allchans'] = np.where(prob_all == 0, np.nan, stage_all)
            table['probStage_SEEG_allchans'] = prob_all
        del features
    if settings.automatic:
        table['stage_PSG'] = np.concatenate(psg_stage)
        table['probStage_PSG'] = np.concatenate(psg_prob)
        every = np.concatenate(psg_proba) if psg_proba else np.full((len(table), 5), np.nan)
        for k, name in enumerate(('wake', 'N1', 'N2', 'N3', 'REM')):
            table[f'post_PSG_{name}'] = every[:, k]
        table['absMaxSTDval_PSG'] = artefact_index(np.vstack(stds), table['stage_PSG'])
        for column, values in combine_stages(table['stage_SEEG'], table['stage_PSG'], table['absMaxSTDval_PSG'],
                                             settings.threshold).items():
            table[column] = values
        if all_channels:
            table['stage_final_allchans'] = combine_stages(table['stage_SEEG_allchans'], table['stage_PSG'],
                                                           table['absMaxSTDval_PSG'], settings.threshold)['stage_final']
    else:                                   # the expert's scoring only: no column of SleepSEEG nor YASA
        for column in ['probStage_SEEG', 'probStage_PSG', 'absMaxSTDval_PSG', *_POSTERIORS,
                       *(f'post_PSG_{s}' for s in ('wake', 'N1', 'N2', 'N3', 'REM'))] + _CODES:
            table[column] = np.nan
    for column in ('stage_SEEG_allchans', 'probStage_SEEG_allchans', 'stage_final_allchans'):
        if column not in table:             # without cfg.sleep_scoring_all_channels
            table[column] = np.nan
    expert_codes_night = np.concatenate(expert_stage)
    # every method: the stage it keeps, and the stability of the sEEG within those stages
    methods = [m for m in SCORING_METHODS
               if (m == 'sleepseeg' and settings.automatic) or (m == 'expert' and expert is not None)
               or (m in ('both', 'yasa') and yasa_ok)]
    if reuse:                   # the windows of the good bipolar channels, those of the earlier set
        seeg_stds = sleepseeg['seeg_stds'][:, rows_of]
    else:
        width = max([x.shape[2] for x in seeg_stds], default=0)
        seeg_stds = np.concatenate([np.pad(x, ((0, 0), (0, 0), (0, width - x.shape[2])), constant_values=np.nan)
                                    for x in seeg_stds], axis=1)[:n_good]
    has_seeg = seeg_read or reuse
    for method in SCORING_METHODS:
        if method in methods:
            stage = final_stage(method, table['stage_SEEG'], table['stage_PSG_rej'], table['stage_final'],
                                expert_codes_night)
            table[stage_column(method)] = stage
            table[stability_column(method)] = stability_index(seeg_stds, stage) if has_seeg else np.nan
        else:                               # without YASA or an expert, what the others scored
            table[stage_column(method)] = None
            table[stability_column(method)] = np.nan
    order = np.arange(len(table))
    if table['datetime'].notna().all():
        order = table.sort_values('datetime', kind='stable').index.to_numpy()
        table = table.loc[order].reset_index(drop=True)
    table = table[list(SLEEP_COLUMNS)]
    for column in _CODES:
        table[column] = table[column].astype('Int64')
    # the spectra in the order of the table: {'freqs', 'scalp': {channel: (n_epochs, n_freqs)},
    # 'seeg': {bipolar channel: ...}}, in dB of uV^2/Hz
    from seegma.sleep.quality import PSD_FMAX, PSD_FMIN
    spectra['freqs'] = epochs_psd(np.zeros(2 * SCORING_RATE), SCORING_RATE, [0], [2 * SCORING_RATE])[1]
    spectra['scalp'] = {n: np.concatenate(parts)[order] for n, parts in spectra['scalp'].items() if parts}
    spectra['seeg'] = {f'{a}-{c}': np.concatenate(spectra['seeg'][i])[order]
                       for i, (a, c) in enumerate(pairs[:psd_pairs]) if spectra['seeg'][i]}
    if reuse and settings.psd_chans:
        spectra['seeg'] = {name: values[rows_of][order] for name, values in sleepseeg['spectra'].items()}
    spectra['band'] = (PSD_FMIN, PSD_FMAX)
    # the stage of each bipolar channel alone (n_channels, n_epochs), in the order of the table; the
    # time-frequency signal stays in the order of the runs, `concatenated` the rows of the table there
    channels = None
    if settings.automatic and seeg_read:
        names = [f'{a}-{c}' for a, c in (pairs if all_channels else pairs[:n_good])]
        channels = {'names': names, 'bad': [f'{a}-{c}' for a, c in extra] if all_channels else [],
                    'stages': np.asarray(own)[:, order]}
    elif reuse and own is not None:
        channels = {'names': list(sleepseeg['channel_names']), 'bad': list(sleepseeg['channel_bad']),
                    'stages': own[:, order]}
    tf = None
    if tf_parts:
        tf = {'channel': tf_channel, 'signal': np.concatenate(tf_parts), 'rows': np.argsort(order)}
    del tf_parts
    used = {'methods': methods, 'automatic': settings.automatic, 'seeg_read': has_seeg,
            'night_runs': None if night_runs is None else list(proper),
            'bipolar_channels': (list(sleepseeg['bipolar_channels']) if reuse else
                                 [f'{a}-{c}' for a, c in pairs[:n_good]]),
            'bipolar_channels_all': ((list(sleepseeg['bipolar_channels_all']) or None) if reuse else
                                     [f'{a}-{c}' for a, c in pairs]) if all_channels else None,
            # SleepSEEG taken from an earlier set (its number), None when scored here; the windows of the
            # sEEG in the order of the table, kept with the set (write_sleepseeg) for a later one
            'sleepseeg_from': sleepseeg['set'] if reuse else None,
            'seeg_stds': seeg_stds[:, order] if has_seeg and settings.automatic else None,
            'excluded_channels': list(bads), 'yasa': scalp if yasa_ok else None,
            'yasa_scope': settings.yasa_scope if yasa_ok else None,
            'age': age, 'male': male, 'spectra': spectra, 'channels': channels, 'tf': tf,
            'expert': None if expert is None else {'epochs': int(len(expert)), 'matched': int(np.isfinite(expert_codes_night).sum()),
                                                   'left_out': int(n_expert_left)}}
    for method in methods:
        logger.info(f"Stages ({method}): {table[stage_column(method)].value_counts().to_dict()}")
    return table, used


# ======================================================================
# The sets of the scoring of a night
# ======================================================================
# Each run of step05_A writes a set of the stages of the night, numbered: <session>-NN_sleepstages.tsv,
# its .json, the tables beside it and the figures <session>-NN_*.png, and one row of
# <session>_sleepstages_sets.tsv, every setting the set depends on with the code and the input of each
# run (seegma.io.epochs reads them). A run whose settings are ALL those of a set writes that set again;
# any other a new one, the others staying as they are. step05_B and step06 read the set of
# cfg.sleep_scoring_set, the last complete one by default (paths.sleep_scoring_paths).
#
# A set that scores SleepSEEG keeps, beside its table, what a later set needs to take it rather than
# read the sEEG again (<session>-NN_sleepseeg.npz, write_sleepseeg): its columns, the stage of each
# bipolar channel alone, the standard deviations of the windows of the sEEG - the stability of the sEEG
# of every method is measured on them, within the stages of that method -, the spectra of the sEEG,
# and the settings SleepSEEG depends on (sleepseeg_key). cfg.sleepseeg_set chooses (sleepseeg_source):
# None, the last set whose SleepSEEG has the same settings, SleepSEEG scored again when none has; a
# number, that set's (an error when its settings differ); 'new', SleepSEEG scored again. The code is not
# among those settings: the commit of each set is in its row.

# The columns of the table that SleepSEEG alone gives: those a set takes from an earlier one
SLEEPSEEG_COLUMNS = ['stage_SEEG', 'probStage_SEEG', *_POSTERIORS, 'stage_SEEG_allchans', 'probStage_SEEG_allchans']
# What the row of a scoring made before the sets says of it (number_unnumbered_scoring)
_UNNUMBERED = 'scored before the sets of step05_A (2026-11-23): only what its .json says is known'


@dataclass(frozen=True)
class ScoringSet:
    """The set of the sleep stages a run of step05_A writes (scoring_set_for).

    number      its number, '02'
    same        True: a set made with the same settings, written again; False: a new set
    paths       the paths of the first run of the night on that set (paths.sleep_set_paths)
    settings    every setting it depends on, {name: value}, for its row
    key         the settings SleepSEEG depends on (sleepseeg_key)
    sleepseeg   SleepSEEG taken from an earlier set (read_sleepseeg), None: scored here
    """
    number: str
    same: bool
    paths: dict
    settings: dict
    key: dict
    sleepseeg: object = None


def scoring_settings(night, bads, settings, age, male, sub, session):
    """Every setting a set of the stages of a night depends on, {name: value}: the code, the input of each
    run (`night` [(run, paths)]), the channels left out (`bads`), those of the scoring, the expert's file,
    the age and sex YASA reads."""
    from .epochs import file_fingerprint
    from .tracking import code_fingerprint
    expert = settings.expert_path(sub, session)
    return {'code': code_fingerprint(),
            'input': {run: file_fingerprint(paths['ieeg'].fpath) for run, paths in night},
            'channels_excluded': sorted(bads), 'channel_naming': settings.naming, 'line_freq': settings.line_freq,
            'automatic_scoring': settings.automatic, 'sleep_scoring_method': settings.method,
            'yasa_eeg': list(settings.eeg), 'yasa_eog': settings.eog, 'yasa_emg': list(settings.emg),
            'yasa_scope': settings.yasa_scope, 'age': age, 'male': male,
            'thresh_reject_eeg': settings.threshold, 'artefact_window': settings.window_sec,
            'sleep_epoch_start': settings.epoch_start, 'sleep_night_runs': settings.night_runs_of(sub, session),
            'sleep_scoring_all_channels': settings.all_channels, 'psd_chans': settings.psd_chans,
            'psd_atlas': settings.psd_atlas, 'start_night': settings.start_night,
            'sleep_onset_min_sec': settings.min_sleep, 'sleep_onset_max_wake_sec': settings.max_wake,
            # a path of data_path, which may name the subject by its CHU_ID (redaction.py)
            'sleep_expert_file': None if expert is None else redact(expert),
            'expert_input': file_fingerprint(expert) if expert and os.path.isfile(expert) else None,
            'sleep_expert_labels': settings.expert_labels}


# The settings of scoring_settings SleepSEEG depends on: those of the bipolar channels, of the grid of
# the epochs, of the runs its features are normalised over, of the windows of the stability of the sEEG
_SLEEPSEEG_SETTINGS = ('input', 'channels_excluded', 'channel_naming', 'line_freq', 'sleep_epoch_start',
                       'sleep_night_runs', 'artefact_window', 'sleep_scoring_all_channels')


def sleepseeg_key(values):
    """The settings SleepSEEG depends on, among `values` (scoring_settings), as texts (epochs.set_cell)."""
    from .epochs import set_cell
    return {name: set_cell(values[name]) for name in _SLEEPSEEG_SETTINGS}


def _sleepseeg_path(stem, number):
    return f'{stem}-{number}_sleepseeg.npz'


def write_sleepseeg(path, table, used, key, number):
    """What a later set needs of the SleepSEEG of set `number` (`table`, `used`: score_session), written to
    `path` (<session>-NN_sleepseeg.npz): run and onset of each epoch, the columns of SLEEPSEEG_COLUMNS,
    the standard deviations of the windows of the good bipolar channels, the stage of each channel alone,
    the spectra of the sEEG (cfg.psd_chans), and the settings it was scored with (`key`)."""
    channels = used.get('channels') or {}
    spectra = (used.get('spectra') or {}).get('seeg') or {}
    arrays = {'key': np.array(json.dumps(key)), 'set': np.array(number),
              'run': np.array(table['run'].astype(str).tolist(), dtype=str), 'onset': table['onset'].to_numpy(float),
              'seeg_stds': np.asarray(used['seeg_stds'], dtype=float),
              'bipolar_channels': np.array(used['bipolar_channels'], dtype=str),
              'bipolar_channels_all': np.array(used.get('bipolar_channels_all') or [], dtype=str),
              'channel_names': np.array(channels.get('names', []), dtype=str),
              'channel_bad': np.array(channels.get('bad', []), dtype=str),
              'spectra_names': np.array(list(spectra), dtype=str)}
    for column in SLEEPSEEG_COLUMNS:
        arrays[column] = pd.to_numeric(table[column], errors='coerce').to_numpy(float, na_value=np.nan)
    if channels:
        arrays['own'] = np.asarray(channels['stages'], dtype=float)
    if spectra:
        arrays['spectra'] = np.stack([np.asarray(v, dtype=np.float32) for v in spectra.values()])
    np.savez_compressed(path, **arrays)


def _sleepseeg_key_of(path):
    """The settings the SleepSEEG kept in `path` was scored with (write_sleepseeg), and whether it holds
    the spectra of the sEEG."""
    with np.load(path, allow_pickle=False) as found:
        return json.loads(str(found['key'])), 'spectra' in found.files


def read_sleepseeg(path):
    """The SleepSEEG kept in `path` (write_sleepseeg), for score_session: {'set', 'key', 'table' (run,
    onset and its columns), 'seeg_stds', 'own' (None without it), 'channel_names', 'channel_bad',
    'bipolar_channels', 'bipolar_channels_all', 'spectra' {channel: (n_epochs, n_freqs)}}."""
    with np.load(path, allow_pickle=False) as found:
        table = pd.DataFrame({'run': found['run'], 'onset': found['onset'],
                              **{column: found[column] for column in SLEEPSEEG_COLUMNS}})
        names = found['spectra_names'].tolist()
        return {'set': str(found['set']), 'key': json.loads(str(found['key'])), 'table': table,
                'seeg_stds': found['seeg_stds'], 'own': found['own'] if 'own' in found.files else None,
                'channel_names': found['channel_names'].tolist(), 'channel_bad': found['channel_bad'].tolist(),
                'bipolar_channels': found['bipolar_channels'].tolist(),
                'bipolar_channels_all': found['bipolar_channels_all'].tolist(),
                'spectra': dict(zip(names, found['spectra'])) if names else {}}


def _sleepseeg_rows(table, sleepseeg):
    """The row of the SleepSEEG of an earlier set (read_sleepseeg) of each epoch of `table`: ValueError
    when its epochs are not those of the table."""
    theirs = {(str(run), round(float(onset), 6)): i
              for i, (run, onset) in enumerate(zip(sleepseeg['table']['run'], sleepseeg['table']['onset']))}
    rows = [theirs.get((str(run), round(float(onset), 6))) for run, onset in zip(table['run'], table['onset'])]
    if len(theirs) != len(table) or any(row is None for row in rows):
        raise ValueError(f"The epochs of SleepSEEG of set {sleepseeg['set']} ({len(theirs)}) are not those of "
                         f"this scoring ({len(table)}): set cfg.sleepseeg_set = 'new' to score it again")
    return np.asarray(rows, dtype=int)


def _differences(theirs, ours):
    """The settings SleepSEEG depends on that differ: ['line_freq 50 -> 60', ...]."""
    return [f'{name} {theirs.get(name) or "none"} -> {value or "none"}'
            for name, value in ours.items() if theirs.get(name) != value]


def sleepseeg_source(log_path, stem, wanted, key, psd_chans, number):
    """The SleepSEEG of an earlier set the set `number` of the session `stem` takes (read_sleepseeg), None
    when SleepSEEG scores the night. `wanted` (cfg.sleepseeg_set): 'new', None; a number, the SleepSEEG
    of that set - ValueError when it keeps none, or one scored with other settings than `key`
    (sleepseeg_key), or without the spectra of the sEEG `psd_chans` needs; None, the last set (set
    `number` itself first, when it is written again) whose SleepSEEG has those settings - SleepSEEG
    scores the night when none has, saying why."""
    from seegma.io.epochs import read_sets, scoring_sets, scoring_sets_table
    logger = setup_logger('functions - sleepseeg_source', log_path)
    if wanted == 'new':
        logger.info("cfg.sleepseeg_set = 'new': SleepSEEG scores the night")
        return None
    rows = read_sets(scoring_sets_table(stem))
    complete = [n for n in scoring_sets(stem) if n in set(rows['set'])]

    def reasons(source):
        theirs, spectra = _sleepseeg_key_of(_sleepseeg_path(stem, source))
        found = _differences(theirs, key)
        if psd_chans and not spectra:
            found.append('the spectra of the sEEG (cfg.psd_chans) not kept')
        return found

    if wanted is not None:
        asked = str(int(wanted)).zfill(2)
        if asked not in complete:
            raise ValueError(f'cfg.sleepseeg_set = {wanted!r}: no complete set {asked} of the sleep stages of '
                             f'this night (on disk: {complete or "none"})')
        row = rows[rows['set'] == asked].iloc[0]
        source = (row.get('sleepseeg_from') or '') or asked
        if not os.path.isfile(_sleepseeg_path(stem, source)):
            raise ValueError(f"cfg.sleepseeg_set = {wanted!r}: set {asked} keeps no SleepSEEG to take (scored "
                             f"before 2026-11-23, or without the automatic scoring): set cfg.sleepseeg_set = "
                             f"None or 'new'")
        found = reasons(source)
        if found:
            raise ValueError(f"cfg.sleepseeg_set = {wanted!r}: SleepSEEG of set {source} was scored with other "
                             f"settings ({'; '.join(found)}): set cfg.sleepseeg_set = None or 'new' to score it again")
        logger.info(f'SleepSEEG taken from set {source} (cfg.sleepseeg_set = {wanted!r})')
        return read_sleepseeg(_sleepseeg_path(stem, source))
    kept = [n for n in complete if os.path.isfile(_sleepseeg_path(stem, n))]
    ordered = ([number] if number in kept else []) + [n for n in reversed(kept) if n != number]
    first = None
    for source in ordered:
        found = reasons(source)
        if not found:
            logger.info(f'SleepSEEG taken from set {source}: the last set that scored it with the same settings '
                        f"(cfg.sleepseeg_set = None; 'new' scores it again)")
            return read_sleepseeg(_sleepseeg_path(stem, source))
        first = first or (source, found)
    if first:
        logger.info(f"SleepSEEG scores the night: no set scored it with these settings (set {first[0]}: "
                    f"{'; '.join(first[1])})")
    else:
        logger.info('SleepSEEG scores the night: no earlier set keeps it' +
                    (' (those scored before 2026-11-23 do not)' if complete else ''))
    return None


def number_unnumbered_scoring(log_path, paths):
    """A night scored before the sets (<session>_sleepstages.tsv, its tables and figures, without a
    number) made set 01: its files renamed <session>-01_*, its row written from what its .json says
    (_UNNUMBERED), dated by its table - step05_B and step06 read it as before. Nothing done when the
    night has sets, or no such table."""
    from seegma.io.epochs import scoring_sets, scoring_sets_table
    from .epochs import write_set_row
    stem, figures = paths['sleep_stem'], paths['sleep_figures_stem']
    table = f'{stem}_sleepstages.tsv'
    registry = scoring_sets_table(stem)
    if not os.path.isfile(table) or scoring_sets(stem):
        return
    logger = setup_logger('functions - number_unnumbered_scoring', log_path)
    date = datetime.fromtimestamp(os.stat(table).st_mtime).strftime('%Y-%m-%d %H:%M:%S')
    sidecar = re.sub(r'\.tsv$', '.json', table)
    described = {}
    if os.path.isfile(sidecar):
        with open(sidecar, encoding='utf-8') as f:
            described = json.load(f)
    moved = 0
    for base in (stem, figures):
        for path in glob.glob(glob.escape(base) + '_*'):
            rest = os.path.basename(path)[len(os.path.basename(base)) + 1:]
            if path == registry or rest.startswith('run-'):
                continue
            os.replace(path, f'{base}-01_{rest}')
            moved += 1
    seeg = described.get('SleepSEEG') or {}
    yasa = described.get('YASA') or {}
    write_set_row(log_path, registry, '01', {
        'note': _UNNUMBERED, 'automatic_scoring': described.get('AutomaticScoring'),
        'channels_excluded': seeg.get('ExcludedChannels'),
        'yasa_channels': yasa.get('ChannelsByRun'), 'yasa_scope': (yasa.get('Scope') or {}).get('Value'),
        'age': yasa.get('Age'), 'male': yasa.get('Male'),
        'thresh_reject_eeg': described.get('ArtefactThreshold'), 'artefact_window': described.get('ArtefactWindowSec'),
        'sleep_epoch_start': (described.get('EpochStart') or {}).get('Rule'),
        'sleep_night_runs': (described.get('NightRuns') or {}).get('Runs'),
        'sleep_scoring_all_channels': bool(described.get('AllChannels')), 'sleepseeg_from': None},
        what='set of the sleep stages', date=date, commit='unknown')
    logger.info(f'The scoring of {date}, made before the sets of step05_A: set 01 ({moved} files renamed '
                f'{os.path.basename(stem)}-01_*)')


def scoring_set_for(log_path, first, night, bads, settings, age, male, sub, session):
    """The set of the sleep stages of a night this run of step05_A writes (ScoringSet): `first` the paths
    of its first run, `night` [(run, paths)] its runs. A night scored before the sets made set 01 first
    (number_unnumbered_scoring); the set made with the same settings (scoring_settings) written again,
    else the next number; its SleepSEEG taken from an earlier set when it can (sleepseeg_source)."""
    from seegma.io.epochs import scoring_sets, scoring_sets_table
    from .epochs import matching_set
    from .paths import sleep_set_paths
    number_unnumbered_scoring(log_path, first)
    stem = first['sleep_stem']
    values = scoring_settings(night, bads, settings, age, male, sub, session)
    numbers = scoring_sets(stem)
    number, same = matching_set(log_path, scoring_sets_table(stem), set(numbers), values,
                                str(int(numbers[-1]) + 1 if numbers else 1).zfill(2), what='set of the sleep stages')
    key = sleepseeg_key(values)
    sleepseeg = sleepseeg_source(log_path, stem, settings.sleepseeg_set, key, settings.psd_chans, number) \
        if settings.automatic else None
    return ScoringSet(number, same, sleep_set_paths(first, number), values, key, sleepseeg)


def write_scoring_set(log_path, scoring, table, used, settings, title):
    """Write the set `scoring` (scoring_set_for) of a scored night (`table`, `used`: score_session): its
    table, sidecar and figures (write_scoring), its SleepSEEG when scored here (write_sleepseeg), then its
    row - last, so that a set left unfinished is never read; a new set stopped before (an error, Ctrl+C)
    has its files removed. Returns the summary for the tracking table, with the set and where its
    SleepSEEG comes from."""
    from seegma.io.epochs import scoring_sets_table
    from .epochs import write_set_row
    paths = scoring.paths
    try:
        summary = write_scoring(log_path, paths, table, used, settings, title)
        if used['automatic'] and used.get('sleepseeg_from') is None:
            write_sleepseeg(_beside(paths, 'sleepseeg.npz'), table, used, scoring.key, scoring.number)
    except BaseException:
        if not scoring.same:
            stems = (f"{paths['sleep_stem']}-{scoring.number}", paths['sleep_figures'])
            for path in [p for stem in stems for p in glob.glob(glob.escape(stem) + '_*')]:
                os.remove(path)
        raise
    source = used.get('sleepseeg_from') or (scoring.number if used['automatic'] else None)
    write_set_row(log_path, scoring_sets_table(paths['sleep_stem']), scoring.number,
                  {**scoring.settings, 'sleepseeg_from': source}, what='set of the sleep stages')
    return {'set': scoring.number, 'sleepseeg_from': source or '', **summary}


# ======================================================================
# Writing and reading
# ======================================================================

def scoring_summary(table, used):
    """What the tracking table keeps of a scored night (step05_A_results): the stages of each method
    ('' for one not scored)."""
    share, kappa = _agreement(table)
    yasa = used['yasa'] or {}
    channels = sorted({f'{kind} {name}' for run in yasa.values() for kind, name in run.items() if name})
    stages = {f'stages_{m}': [f'{label} {n}' for label, n in table[stage_column(m)].value_counts().items()]
              if m in used['methods'] else '' for m in SCORING_METHODS}
    return {'methods': list(used['methods']), 'n_epochs': len(table),
            'night_runs': 'all' if used.get('night_runs') is None else list(used['night_runs']),
            'n_bipolar_channels': len(used['bipolar_channels']),
            'yasa_channels': channels or 'none', **stages,
            'n_artefacts': int((table['stage_PSG_rej'] == -1).sum()),
            'n_unscored_sleepseeg': int(table['stage_SEEG'].isna().sum()) if used['automatic'] else '',
            'agreement': '' if np.isnan(share) else f'{share:.3f}',
            'kappa': '' if np.isnan(kappa) else f'{kappa:.3f}',
            **{f'{name}_{other}': '' if np.isnan(value) else f'{value:.3f}'
               for other, column in (('sleepseeg', 'stage_SEEG'), ('yasa', 'stage_PSG_rej'))
               if 'expert' in used['methods']
               for name, value in zip(('agreement_expert', 'kappa_expert'), _agreement(table, 'expert', column))},
            **_allchans_agreement(table, used)}


def _allchans_agreement(table, used):
    """With cfg.sleep_scoring_all_channels: the agreement (share, kappa) of SleepSEEG without the bad
    channels and on every contact, and of 'both' with each - {} without it."""
    if not used.get('bipolar_channels_all'):
        return {}
    out = {}
    for name, first, second in (('allchans', 'stage_SEEG', 'stage_SEEG_allchans'),
                                ('allchans_both', 'stage_final', 'stage_final_allchans')):
        share, kappa = _agreement(table, first, second)
        out[f'agreement_{name}'] = '' if np.isnan(share) else f'{share:.3f}'
        out[f'kappa_{name}'] = '' if np.isnan(kappa) else f'{kappa:.3f}'
    return out


def _dataset_description(root):
    """derivatives/sleep_scoring/dataset_description.json, written once."""
    path = os.path.join(root, 'dataset_description.json')
    if os.path.isfile(path):
        return
    from seegma import __version__
    generated = [{'Name': 'seegma', 'Version': __version__,
                  'Description': 'preprocessing/step05_A_score_sleep_stages.py'},
                 {'Name': 'SleepSEEG', 'Version': '2.2',
                  'Description': 'von Ellenrieder et al. 2022, J Neural Eng 19:026057; Python port'}]
    try:
        import yasa
        generated.append({'Name': 'YASA', 'Version': yasa.__version__,
                          'Description': 'Vallat & Walker 2021, eLife 10:e70092'})
    except ModuleNotFoundError:
        pass
    os.makedirs(root, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'Name': 'Sleep stages', 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative',
                   'GeneratedBy': generated}, f, indent=2)


def _agrees(first, second):
    """Per epoch, 1.0 where two scorings (text stages) give the same stage, 0.0 where they give two,
    NaN where one of them has none (unscored, an artefact, a disagreement)."""
    stages = set(STAGES.values())
    first, second = np.asarray(first, dtype=object), np.asarray(second, dtype=object)
    both = np.isin(first, list(stages)) & np.isin(second, list(stages))
    return np.where(both, (first == second).astype(float), np.nan)


def _anatomy_regions(logger, log_path, paths, channels, settings):
    """{region: [bipolar channels]} of the anatomy file of the subject (paths['anat']), column
    settings.psd_atlas, a channel in a region when its two contacts are; None, saying why, when the
    file or its column is missing."""
    from .anatomy import load_anat_table
    anat_path = paths.get('anat')
    anat = load_anat_table(log_path, anat_path) if anat_path and os.path.isfile(anat_path) else None
    if anat is None:
        logger.warning(f'cfg.psd_chans: no anatomy file ({anat_path}): no spectrum of the regions')
        return None
    if settings.psd_atlas not in anat.columns:
        logger.warning(f'cfg.psd_chans: no column {settings.psd_atlas!r} (cfg.psd_atlas) in {os.path.basename(anat_path)}, '
                       f'which holds {[c for c in anat.columns if c != "Contact"]}: no spectrum of the regions')
        return None
    labels = {c: str(r) for c, r in zip(anat['Contact'], anat[settings.psd_atlas]) if pd.notna(r) and str(r).strip()}
    groups, straddling, unknown = channel_regions(
        channels, labels, key=lambda name: electrode_key(name, settings.naming) or str(name).upper())
    logger.info(f'cfg.psd_chans: {len(groups)} region(s) of {settings.psd_atlas} ({os.path.basename(anat_path)}): '
                + '; '.join(f'{r} {len(chs)}' for r, chs in groups.items()))
    if straddling:
        logger.info(f'{len(straddling)} bipolar channel(s) with their contacts in two regions, left out of the '
                    f'regions: {straddling}')
    if unknown:
        logger.warning(f'{len(unknown)} bipolar channel(s) with a contact not in the anatomy file, left out of the '
                       f'regions: {unknown}')
    return groups


def _control_figures(logger, log_path, paths, table, used, settings, title):
    """The figures of the control of the scoring, [(name, figure)], and the table of the spectra by
    stage written beside the stages (<session>_psd.tsv; removed when there is none):

        psd_scalp       the spectrum of each stage on each good scalp EEG, by the stage of
                        settings.method (the one step05_B and step06 keep)
        psd_regions     with settings.psd_chans, on each region of the anatomy file: the mean over
                        its bipolar channels of their mean spectrum in each stage
        probabilities   one point per epoch, at its stage and the probability its method gives it
                        (SleepSEEG: that of N1 for an N1, stage_confidence), coloured by whether
                        the other method agrees"""
    figures, rows = [], []
    spectra = used.get('spectra') or {}
    freqs = spectra.get('freqs')
    kept = table[stage_column(settings.method)].to_numpy(dtype=object)
    what = f"by the stage of '{settings.method}'"
    if spectra.get('scalp'):
        groups = {name: stage_psd(values, kept) for name, values in spectra['scalp'].items()}
        groups = {name: g for name, g in groups.items() if g}
        if groups:
            figures.append(('psd_scalp', plot_stage_psd(groups, freqs, f'{title} - scalp EEG, {what}',
                                                        'power (dB of uV$^2$/Hz)')))
            rows += [('scalp', name, stage, n, f, m, e) for name, g in groups.items()
                     for stage, (mean, sem, n) in g.items() for f, m, e in zip(freqs, mean, sem)]
    if settings.psd_chans and spectra.get('seeg'):
        regions = _anatomy_regions(logger, log_path, paths, list(spectra['seeg']), settings)
        groups = {}
        for region, channels in (regions or {}).items():
            # the mean spectrum of each channel in each stage, then their mean over the region
            per_channel = [stage_psd(spectra['seeg'][ch], kept) for ch in channels]
            region_stages = {}
            for stage in set().union(*per_channel):
                means = np.array([g[stage][0] for g in per_channel if stage in g])
                n = int(max(g[stage][2] for g in per_channel if stage in g))     # epochs, not channel-epochs
                sem = means.std(axis=0, ddof=1) / np.sqrt(len(means)) if len(means) > 1 else np.zeros(len(freqs))
                region_stages[stage] = (means.mean(axis=0), sem, n)
            if region_stages:
                groups[f'{region} ({len(channels)})'] = region_stages
        if groups:
            figures.append(('psd_regions', plot_stage_psd(
                groups, freqs, f'{title} - regions of {settings.psd_atlas} (number of bipolar channels), {what}\n'
                               f'the mean over the channels of the region, the error over them', 'power (dB of uV$^2$/Hz)')))
            rows += [('region', name, stage, n, f, m, e) for name, g in groups.items()
                     for stage, (mean, sem, n) in g.items() for f, m, e in zip(freqs, mean, sem)]
    psd_path = re.sub(r'_sleepstages\.tsv$', '_psd.tsv', paths['sleep_stages'])
    if rows:
        pd.DataFrame(rows, columns=['kind', 'group', 'stage', 'n_epochs', 'freq', 'mean_db', 'sem_db']).to_csv(
            psd_path, sep='\t', index=False, float_format='%.4g')
        logger.info(f'Spectra by stage written to {psd_path}')
    elif os.path.isfile(psd_path):
        os.remove(psd_path)
    # how sure each method is of each epoch
    panels = []
    if 'sleepseeg' in used['methods']:
        panels.append(("SleepSEEG (N1: the probability of its N1 test)", table[stage_column('sleepseeg')],
                       stage_confidence(table),
                       _agrees(table[stage_column('sleepseeg')], table[stage_column('yasa')])
                       if 'yasa' in used['methods'] else None))
    if 'yasa' in used['methods']:
        panels.append(('YASA', table[stage_column('yasa')], table['probStage_PSG'].to_numpy(float, na_value=np.nan),
                       _agrees(table[stage_column('yasa')], table[stage_column('sleepseeg')])))
    if panels:
        figures.append(('probabilities', plot_stage_probabilities(
            panels, f'{title} - the probability of the stage of each epoch'
                    + (', green where the other method agrees' if len(panels) > 1 else ''))))
    figures += _night_figures(logger, paths, table, used, settings, title)
    return figures


# the band of the time-frequency of the night drawn by YASA (Hz): its default, 0.5-25, widened to the beta
_TF_BAND = (0.5, 30.0)


def _beside(paths, suffix):
    """A file beside the table of the stages: <session>_<suffix>."""
    return re.sub(r'_sleepstages\.tsv$', f'_{suffix}', paths['sleep_stages'])


def _write_or_remove(logger, path, frame, what):
    """`frame` written to `path` (.tsv), or the file of an earlier run removed when there is none."""
    if frame is not None and len(frame):
        frame.to_csv(path, sep='\t', index=False, na_rep='n/a', float_format='%.4g')
        logger.info(f'{what} written to {path}')
    elif os.path.isfile(path):
        os.remove(path)


def _night_figures(logger, paths, table, used, settings, title):
    """The control of the scoring over the night, [(name, figure)], and its tables beside the stages:

        channel_agreement   the stage SleepSEEG gives on each bipolar channel alone, epoch by
                        epoch, and how often it is the stage of the night (<session>_channel_agreement.tsv)
        stability       the hypnodensity of SleepSEEG and of YASA (YASA's drawing), and hour by
                        hour the confidence of each, their agreement, the channels' agreement
                        (<session>_stability.tsv): a scoring that drifts through the night shows
        spectrogram     the time-frequency of the night on the EEG of YASA (or the first good scalp
                        EEG), drawn by YASA (yasa.plot_spectrogram, multitaper), the stage kept above
        spectrogram_seeg    with settings.psd_chans, the mean over the good bipolar channels of the
                        spectrum of each epoch, the stage kept above
        <session>_sleepstats.tsv    for each method, the epochs, minutes and share of each stage, the
                        onset of sleep (settings.start_night, min_sleep, max_wake: as step05_B finds
                        it) and the latencies of N2 and REM from it, YASA's statistics beside
    A figure of YASA's is left out, saying so, when yasa cannot be imported."""
    figures = []
    runs = table['run'].astype(str).to_numpy()
    kept = table[stage_column(settings.method)].to_numpy(dtype=object)
    try:
        import yasa  # noqa: F401
        # the tools of YASA drawn on (yasa >= 0.7)
        has_yasa = all(hasattr(yasa, name) for name in ('Hypnogram', 'plot_spectrogram'))
        if not has_yasa:
            logger.warning(f"yasa {getattr(yasa, '__version__', '?')} has no Hypnogram or plot_spectrogram (0.7 or "
                           f"later): no figure drawn by YASA (its hypnodensity, the time-frequency), no YASA's "
                           f"statistics")
    except ModuleNotFoundError:
        has_yasa = False
        logger.warning('yasa cannot be imported in this environment (the seegma environment holds it): no '
                       "figure drawn by YASA (its hypnodensity, the time-frequency), no YASA's statistics")
    # --- the stage of each channel alone
    channels = used.get('channels')
    agree_channels, agreement = None, None
    if channels is not None and len(channels['names']):
        consensus = table['stage_SEEG'].to_numpy(dtype=float, na_value=np.nan)
        own = channels['stages']
        agreement = channel_agreement(consensus, own, channels['names'], channels['bad'])
        good = np.array([n not in set(channels['bad']) for n in channels['names']])
        with np.errstate(invalid='ignore'):
            same = np.where(np.isfinite(own[good]) & np.isfinite(consensus), own[good] == consensus, np.nan)
        agree_channels = np.nanmean(same, axis=0) if same.size else None
        figures.append(('channel_agreement', plot_channel_agreement(
            consensus, own, channels['names'], runs, channels['bad'],
            f"{title} - the stage SleepSEEG gives on each bipolar channel alone, against the night's")))
        low = agreement[(~agreement['bad']) & (agreement['agreement'] < .5)]
        if len(low):
            logger.warning(f'{len(low)} good bipolar channel(s), scored alone, agree with the night stage on '
                           f'under half of the epochs: {low["channel"].tolist()} (_channel_agreement.png, .tsv)')
    _write_or_remove(logger, _beside(paths, 'channel_agreement.tsv'), agreement, 'The agreement of each channel')
    # --- the stability over the night
    confidence, seeg, hypno = {}, None, None
    if 'sleepseeg' in used['methods']:
        confidence['sleepseeg'] = stage_confidence(table)
        seeg = (table[stage_column('sleepseeg')].to_numpy(dtype=object),
                table[['post_SEEG_wake', 'post_SEEG_N2', 'post_SEEG_N3', 'post_SEEG_REM']].to_numpy(float, na_value=np.nan))
    agree_methods = None
    if 'yasa' in used['methods']:
        confidence['yasa'] = table['probStage_PSG'].to_numpy(float, na_value=np.nan)
        agree_methods = _agrees(table[stage_column('sleepseeg')], table[stage_column('yasa')])
        if has_yasa:
            hypno = yasa_hypnogram(table[stage_column('yasa')],
                                   table[[f'post_PSG_{s}' for s in ('wake', 'N1', 'N2', 'N3', 'REM')]].to_numpy(
                                       float, na_value=np.nan))
    stability = None
    if confidence:
        stability = hourly_stability(runs, confidence, agree_methods, agree_channels)
        figures.append(('stability', plot_stability(
            stability, runs, seeg, hypno, f'{title} - the scoring through the night: the probabilities of each '
                                          f'method, hour by hour their confidence and agreement')))
    _write_or_remove(logger, _beside(paths, 'stability.tsv'), stability, 'The scoring hour by hour')
    # --- the time-frequency of the night
    tf = used.get('tf')
    if tf is not None and has_yasa:
        stages_concat = kept[tf['rows']]        # in the order of the runs, as the signal
        n = min(len(stages_concat), len(tf['signal']) // int(EPOCH_SEC * SCORING_RATE))
        if n >= 2:
            fig = yasa.plot_spectrogram(tf['signal'][:n * int(EPOCH_SEC * SCORING_RATE)].astype(np.float64),
                                        SCORING_RATE, hypno=yasa_hypnogram(stages_concat[:n]), fmin=_TF_BAND[0],
                                        fmax=_TF_BAND[1])
            fig.suptitle(f"{title} - {tf['channel']}, the stage of '{settings.method}' above (YASA's "
                         f"multitaper spectrogram; the runs end to end)", fontsize=10)
            figures.append(('spectrogram', fig))
    spectra = used.get('spectra') or {}
    if settings.psd_chans and spectra.get('seeg'):
        good = [v for name, v in spectra['seeg'].items()]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mean = np.nanmean(np.stack(good), axis=0)
        figures.append(('spectrogram_seeg', plot_epoch_spectrogram(
            mean, spectra['freqs'], kept, runs,
            f"{title} - the mean of the {len(good)} good bipolar channels, the stage of '{settings.method}' above")))
    # --- the statistics of the stages of each method
    stats = []
    for method in used['methods']:
        stages = kept_stages(table, method)
        onset = sleep_onset(stages, settings.start_night, settings.min_sleep, settings.max_wake)
        frame = sleep_statistics(table, method, onset, with_yasa=has_yasa)
        frame.insert(0, 'method', method)
        stats.append(frame)
    _write_or_remove(logger, _beside(paths, 'sleepstats.tsv'), pd.concat(stats) if stats else None,
                     'The statistics of the stages')
    return figures


def write_scoring(log_path, paths, table, used, settings, title):
    """Write the table of a scored night to paths['sleep_stages'] (n/a for what is missing), its
    sidecar beside it, the dataset_description.json of the folder if it has none, and the figures
    (paths['sleep_figures'] + _hypnogram.png and _hypnogram_N2N3.png, every method, N2 and N3 apart
    and together; _donut_<method>.png, the stages of each method; _confusion.png
    when YASA ran; _confusion_allchans.png with cfg.sleep_scoring_all_channels; _psd_scalp.png,
    _psd_regions.png (cfg.psd_chans), _probabilities.png, _channel_agreement.png, _stability.png,
    _spectrogram.png, _spectrogram_seeg.png (cfg.psd_chans): the control of the scoring, _control_figures
    and _night_figures, with their tables beside the stages; _confusion_expert.png with an expert's scoring and SleepSEEG, and
    _confusion_expert_yasa.png when YASA ran too). Returns the summary for the tracking table
    (scoring_summary)."""
    logger = setup_logger('functions - write_scoring', log_path)
    path = paths['sleep_stages']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = table.copy()
    out['datetime'] = [d.isoformat(timespec='milliseconds') if d is not None and not pd.isna(d) else None
                       for d in out['datetime']]
    out.to_csv(path, sep='\t', index=False, na_rep='n/a', float_format='%.6g')
    summary = scoring_summary(table, used)
    sidecar = {name: {'Description': text} for name, text in SLEEP_COLUMNS.items()}
    for method in SCORING_METHODS:
        sidecar[stage_column(method)]['Levels'] = {**{s: s for s in STAGES.values()}, **UNSCORED_LABELS}
    channels = {'BipolarChannels': used['bipolar_channels'], 'ExcludedChannels': used['excluded_channels']}
    sidecar.update({
        'Set': paths.get('sleep_set'),
        'Methods': list(used['methods']),
        'AutomaticScoring': used['automatic'],
        'NightRuns': {'Runs': 'all' if used.get('night_runs') is None else list(used['night_runs']),
                      'Description': 'the runs of the night proper (cfg.sleep_night_runs): SleepSEEG '
                                     'normalises its features over their epochs and scores every run with '
                                     'those statistics; the first epoch of sleep is looked for in them'},
        'SleepSEEG': {'Version': '2.2 (BEA)', **channels,
                      # taken from an earlier set, its stages and the stability of the sEEG (sleepseeg_source)
                      **({'FromSet': used['sleepseeg_from']} if used.get('sleepseeg_from') else {})}
        if used['automatic'] else None,
        # without the automatic scoring, the channels the stability of the sEEG is measured on
        **({} if used['automatic'] else {'StabilityOfTheSEEG': channels if used['seeg_read'] else None}),
        'YASA': None if used['yasa'] is None else {
            'ChannelsByRun': used['yasa'], 'Age': used['age'], 'Male': used['male'],
            'Scope': {'Value': used.get('yasa_scope'),
                      'Description': 'night: the runs of the session scored in one call, put end to end - '
                                     "YASA's features scaled over the night, its time counted from the "
                                     'first run, the gaps between runs unknown to it; run: each run scored '
                                     'on its own, scaled on itself (cfg.yasa_scope)'}},
        'Preparation': {'Demean': True, 'NotchHz': settings.line_freq, 'NotchHarmonics': 3,
                        'NotchHalfWidthHz': 2, 'ResampledHz': SCORING_RATE} if used['seeg_read'] else None,
        'EpochStart': {'Rule': settings.epoch_start if used['automatic'] else 'expert',
                       'Description': f'run: the first epoch of each run {MARGIN_SEC} s after its first '
                                      f'sample; sleepseeg: at the next :29 or :59 s of its clock '
                                      f'(SleepSEEG, the MATLAB pipeline); a number: that many seconds '
                                      f'after its first sample (below {MARGIN_SEC} s, the window of the '
                                      f'first epoch is padded with the mirror of the start of the run); '
                                      f"expert: the epochs of the expert's scoring, onset and duration as "
                                      f'its file gives them (cfg.automatic_scoring = False)'},
        'Expert': None if used['expert'] is None else {
            # a path of data_path, which may name the subject by its CHU_ID (redaction.py)
            'File': None if settings.expert is None else redact(str(settings.expert)),
            'LabelsGiven': settings.expert_labels,
            'Epochs': used['expert']['epochs'], 'EpochsMatched': used['expert']['matched'],
            'EpochsOnNoEpochOfThePipeline': used['expert']['left_out'],
            'Agreement': {other: {'Share': summary[f'agreement_expert_{other}'],
                                  'CohenKappa': summary[f'kappa_expert_{other}']}
                          for other in ('sleepseeg', 'yasa') if used['automatic']}},
        'AllChannels': None if not used.get('bipolar_channels_all') else {
            'Description': 'SleepSEEG scored a second time on every contact, the bad channels of the session '
                           'in (cfg.sleep_scoring_all_channels): stage_SEEG_allchans, stage_final_allchans. '
                           'The stages kept are those without the bad channels',
            'BipolarChannels': used['bipolar_channels_all'],
            'Agreement': {'SleepSEEG': {'Share': summary.get('agreement_allchans'),
                                        'CohenKappa': summary.get('kappa_allchans')},
                          'Both': {'Share': summary.get('agreement_allchans_both'),
                                   'CohenKappa': summary.get('kappa_allchans_both')}}},
        'ArtefactThreshold': settings.threshold, 'ArtefactWindowSec': settings.window_sec,
        'ArtefactLowPassHz': 40,
        'Agreement': summary['agreement'], 'CohenKappa': summary['kappa']})
    with open(re.sub(r'\.tsv$', '.json', path), 'w', encoding='utf-8') as f:
        json.dump(sidecar, f, indent=2, default=str)
    _dataset_description(paths['sleep_root'])
    logger.info(f'Sleep stages written to {path}')

    # --- the figures
    os.makedirs(os.path.dirname(paths['sleep_figures']), exist_ok=True)
    times = pd.to_datetime(table['datetime']) if table['datetime'].notna().all() else \
        pd.Timestamp('2000-01-01') + pd.to_timedelta(np.arange(len(table)) * EPOCH_SEC, unit='s')
    sleepseeg_ran = 'sleepseeg' in used['methods']
    allchans = bool(used.get('bipolar_channels_all'))
    yasa_ran = 'yasa' in used['methods']
    # the night proper (cfg.sleep_night_runs), dashed on the hypnograms when it is not the whole night:
    # from the start of its first epoch to the end of its last
    proper = table['night'].fillna(False).astype(bool).to_numpy() if 'night' in table else None
    night = None
    if proper is not None and proper.any() and not proper.all():
        index, clock = np.flatnonzero(proper), pd.DatetimeIndex(times)
        night = (clock[index[0]].to_datetime64(),
                 (clock[index[-1]] + pd.to_timedelta(float(table['duration'].iloc[index[-1]]), unit='s')).to_datetime64())
    figures = []
    for merge in (False, True):
        # a row per method, named as cfg.sleep_scoring_method names it
        rows = [("SleepSEEG - 'sleepseeg'", table['stage_SEEG'], '-', 'sleepseeg')] if sleepseeg_ran else []
        if allchans:
            rows.append(('SleepSEEG on every contact, the bad channels in', table['stage_SEEG_allchans'], '-',
                         'sleepseeg'))
        if 'expert' in used['methods']:
            rows.append(("Expert - 'expert'", expert_codes_of(table), 'None', 'expert'))
        if yasa_ran:
            rows.append(("YASA, artefacts of the scalp EEG apart - 'yasa'", table['stage_PSG_rej'], 'Art', 'yasa'))
            rows.append(("Where they agree - 'both'", table['stage_final_N2N3' if merge else 'stage_final'],
                         'None', 'both'))
            if allchans:
                final = table['stage_final_allchans'].astype(float)
                rows.append(('Where they agree, SleepSEEG on every contact',
                             final.where(final != 3, 2) if merge else final, 'None', 'both'))
        figures.append(('hypnogram_N2N3' if merge else 'hypnogram',
                        plot_hypnograms(times.to_numpy(), [(n, s.astype(float), lab) for n, s, lab, _ in rows],
                                        title, merge=merge, night=night)))
    if yasa_ran:
        figures.append(('confusion', plot_confusion(table['stage_SEEG'].astype(float),
                                                    table['stage_PSG_rej'].astype(float), title)))
    if allchans:
        figures.append(('confusion_allchans', plot_confusion(table['stage_SEEG'].astype(float),
                                                             table['stage_SEEG_allchans'].astype(float), title,
                                                             'SleepSEEG without the bad channels',
                                                             'SleepSEEG on every contact', 'None')))
    if 'expert' in used['methods'] and sleepseeg_ran:
        figures.append(('confusion_expert', plot_confusion(expert_codes_of(table), table['stage_SEEG'].astype(float),
                                                           title, 'Expert', 'SleepSEEG', 'None')))
        if yasa_ran:
            figures.append(('confusion_expert_yasa', plot_confusion(expert_codes_of(table),
                                                                    table['stage_PSG_rej'].astype(float), title,
                                                                    'Expert', 'YASA', 'None')))
    # the donut of each method: -1 is a disagreement (both), an artefact (yasa), never (sleepseeg)
    donuts = {'both': (table['stage_final'], table['stage_final_N2N3'], 'No consensus'),
              'sleepseeg': (table['stage_SEEG'], table['stage_SEEG'], 'None'),
              'yasa': (table['stage_PSG_rej'], table['stage_PSG_rej'], 'Artefact')}
    if 'expert' in used['methods']:
        donuts['expert'] = (expert_codes_of(table), expert_codes_of(table), 'Unscored')
    for method in used['methods']:
        kept, kept_n2n3, none_label = donuts[method]
        figures.append((f'donut_{method}', plot_donuts(kept.astype(float), kept_n2n3.astype(float),
                                                        f"{title} - '{method}'", none_label)))
    figures += _control_figures(logger, log_path, paths, table, used, settings, title)
    # a rerun with other methods (YASA no longer there, no automatic scoring) must not leave the
    # figures of the earlier run beside this table
    every_figure = ['hypnogram', 'hypnogram_N2N3', 'confusion', 'confusion_allchans', 'confusion_expert',
                    'confusion_expert_yasa', 'psd_scalp', 'psd_regions', 'probabilities', 'channel_agreement', 'stability',
                    'spectrogram', 'spectrogram_seeg',
                    *(f'donut_{m}' for m in SCORING_METHODS)]
    for stale in set(every_figure) - {name for name, _ in figures}:
        stale_path = f"{paths['sleep_figures']}_{stale}.png"
        if os.path.isfile(stale_path):
            os.remove(stale_path)
            logger.info(f'Figure of an earlier run removed: {stale_path}')
    for name, fig in figures:
        figure_path = f"{paths['sleep_figures']}_{name}.png"
        stamp(fig)
        fig.savefig(figure_path, dpi=150)
        plt.close(fig)
        logger.info(f'Figure saved: {figure_path}')
    return summary


def scoring_set_text(paths):
    """Which set of the sleep stages of step05_A `paths` reads (paths.sleep_scoring_paths), for a log:
    "set 02 (cfg.sleep_scoring_set: the last), <file>"."""
    name = os.path.basename(paths['sleep_stages'])
    if paths.get('sleep_set') is None:
        return f'{name}, scored before the sets of step05_A' if os.path.isfile(paths['sleep_stages']) else name
    return f"set {paths['sleep_set']}, {name}"


def read_sleep_stages(path, method=None):
    """The table step05_A wrote (write_scoring), the run as text ('01'); None when there is none.
    With `method` (cfg.sleep_scoring_method), its stage as 'stage' and its stability of the sEEG as
    'stability_SEEG' (kept_stages) - ValueError when the table does not hold it: written by an older
    step05_A, YASA did not run for 'both' and 'yasa', SleepSEEG did not either (cfg.automatic_scoring
    False), or there was no expert's scoring for 'expert'."""
    if not os.path.isfile(path):
        return None
    table = pd.read_csv(path, sep='\t', na_values=['n/a'], keep_default_na=False, dtype={'run': str})
    table['run'] = table['run'].str.zfill(2)
    if method is None:
        return table
    if stage_column('sleepseeg') not in table:
        raise ValueError(f'{path} was written by an older step05_A, which kept the stage of one method '
                         f'only: run step05_A again on this night - it now writes every method, and '
                         f'cfg.sleep_scoring_method chooses among them here')
    if stage_column(method) not in table:
        raise ValueError(f'{path} was written before step05_A knew the method {method!r}: run step05_A '
                         f'again on this night')
    if table[stage_column(method)].isna().all():
        if method == 'expert':
            raise ValueError("cfg.sleep_scoring_method = 'expert' (or cfg.automatic_scoring = False), but "
                             "step05_A scored this night without an expert's scoring (no "
                             "cfg.sleep_expert_file, or no file for this night). Set cfg.automatic_scoring = "
                             "True and cfg.sleep_scoring_method = 'sleepseeg', or run step05_A again with it")
        if table[stage_column('sleepseeg')].isna().all():
            raise ValueError(f"cfg.sleep_scoring_method = {method!r}, but step05_A scored this night with the "
                             f"expert's scoring only (cfg.automatic_scoring = False). Run step05_A again with "
                             f"cfg.automatic_scoring = True, or keep the expert's stages "
                             f"(cfg.automatic_scoring = False)")
        raise ValueError(f"cfg.sleep_scoring_method = {method!r}, but step05_A scored this night with "
                         f"SleepSEEG only (YASA did not run: no cfg.yasa_eeg, or yasa missing from the environment). "
                         f"Set cfg.sleep_scoring_method = 'sleepseeg', or run step05_A again with YASA")
    return kept_stages(table, method)


def epoch_stages(table, run, seconds):
    """The stage at each time of `seconds` (s from the start of the run `run`, as the onsets of the
    table of step05_A) for every method the table scored: {'stage_both': [...], 'stage_sleepseeg':
    [...]...}, each a text per time, the label of the table as it is (wake, N1, N2, N3, REM,
    disagreement, artefact, unscored) - None only where the time falls outside every epoch of the
    run. A time on the boundary of two epochs belongs to the second. `table`: read_sleep_stages
    without a method. A method no epoch of which has a stage (YASA that did not run, no expert) is
    left out."""
    rows = table[table['run'] == str(run).zfill(2)].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"No sleep epoch for run {str(run).zfill(2)} in the table of step05_A (it holds "
                         f"{sorted(table['run'].unique())}): run step05_A on this session first")
    index = stage_of(seconds, pd.DataFrame({'onset': rows['onset'].to_numpy(float),
                                            'duration': rows['duration'].to_numpy(float),
                                            'stage': np.arange(len(rows))}))
    out = {}
    for method in SCORING_METHODS:
        column = stage_column(method)
        if column not in rows or rows[column].isna().all():
            continue
        labels = ['unscored' if pd.isna(v) else str(v) for v in rows[column]]
        out[column] = np.array([None if i < 0 else labels[i] for i in index], dtype=object)
    return out


def _pieces_text(pieces):
    """Pieces [(run, start, end)] in words: 'run 01 300-900 s, run 02 0-60 s'."""
    return ', '.join(f'run {run} {start:g}-{end:g} s' for run, start, end in pieces) or 'empty'


def suggest_period(log_path, stages, method, seconds):
    """The baseline period to suggest for a night (seegma.sleep.suggest_baseline), for step05_B with
    cfg.baseline = 'period' when the preproc table gives none: `stages` the table of step05_A with the
    stage and the stability of `method` (read_sleep_stages(path, method)), `seconds` cfg.baseline_dur -
    the most stable `seconds` of wake in one run, in the format of the baseline column of the preproc
    table ('01: 3601.25-3721.25'), logged; '' when the night has none (a warning says its longest)."""
    logger = setup_logger('functions - suggest_period', log_path)
    suggestion = suggest_baseline(stages, seconds, method)
    if not suggestion:
        logger.warning(f"No baseline period to suggest with '{method}': no {seconds:g} s of wake in one run "
                       f"(the longest: {_longest_wake(stages):g} s). Choose it by eye "
                       f"(cfg.sleep_stages_display = 'annotations' or 'hypnogram'), or shorten cfg.baseline_dur")
        return ''
    logger.info(f"Baseline period suggested with '{method}' (the most stable {seconds:g} s of wake, by the "
                f"stability of the sEEG): '{suggestion['text']}' - to copy into the baseline column of the "
                f"preproc table, if it suits")
    if suggestion['n_doubtful']:
        logger.warning(f"In the baseline period suggested, {suggestion['n_doubtful']} epoch(s) wake by SleepSEEG "
                       f"alone, YASA's scalp EEG an artefact there: no {seconds:g} s of wake on which both "
                       f"methods agree")
    return suggestion['text']


def last_wake_period(stages, method, seconds, search, start_night=None, min_sleep=0.0, max_wake=0.0):
    """The baseline of a night in the last wake before sleep (seegma.sleep.last_wake_baseline), for
    step05_B with cfg.baseline = 'last_wake': `stages` the table of step05_A with the stage and the
    stability of `method` (read_sleep_stages(path, method)), `seconds` cfg.baseline_dur, `search`
    cfg.baseline_last_wake_search_sec; the onset of sleep from `start_night` (cfg.start_night), the
    first epoch of `min_sleep` s of sleep (cfg.sleep_onset_min_sec) no interruption of which holds
    over `max_wake` s of wake (cfg.sleep_onset_max_wake_sec). The dict of last_wake_baseline - run, start,
    end, text, onset {run, start, stage, time}, search [(run, start, end)], mean_stability,
    n_doubtful... - and night_start (seegma.sleep.night_start: None without start_night, or an epoch
    without a datetime). ValueError when there is none, saying why and what to change: no onset of
    sleep, or no `seconds` of consecutive wake in the search window."""
    found = last_wake_baseline(stages, seconds, search, method, start_night, min_sleep, max_wake)
    if found is not None and found['text']:
        return {**found, 'night_start': night_start(stages, start_night)}
    if found is None:
        start = night_start(stages, start_night)
        why = (f"no stretch of {min_sleep:g} s of sleep (N1, N2, N3, REM by '{method}', no interruption of over "
               f"{max_wake:g} s of wake){'' if start is None else ' from ' + str(start) + ' (cfg.start_night)'}: the "
               f"night has no onset of sleep. Shorten cfg.sleep_onset_min_sec, lengthen "
               f"cfg.sleep_onset_max_wake_sec or set cfg.start_night earlier")
    else:
        onset = found['onset']
        why = (f"no {seconds:g} s of consecutive wake in the {search:g} s before the onset of sleep "
               f"({onset['stage']} at {onset['start']:g} s in run {onset['run']}; the search window "
               f"{_pieces_text(found['search'])}, its longest wake {found['longest']:g} s). Shorten "
               f"cfg.baseline_dur or widen cfg.baseline_last_wake_search_sec")
    raise ValueError(f"No baseline in the last wake before sleep with '{method}' (cfg.baseline = 'last_wake'): "
                     f"{why}; or draw the period by hand (cfg.check_baseline = True), or give it in the preproc table "
                     f"(cfg.baseline = 'period')")


def check_period_stages(log_path, table, pieces):
    """Log the share of each stage in the baseline period `pieces` (period_stages) and warn when it is
    not all wake: the baseline of a night is taken in wakefulness. Returns the shares."""
    logger = setup_logger('functions - check_period_stages', log_path)
    shares = period_stages(table, pieces)
    described = ', '.join(f'{stage} {share:.0%}' for stage, share in shares.items())
    if shares.get('wake', 0.0) < 1.0 - 1e-9:
        logger.warning(f'The baseline period is not all wake by the sleep scoring of step05_A: '
                       f'{described}. The reference of the night should be wakefulness - mark '
                       f'another period, or check the scoring (derivatives/sleep_scoring)')
    else:
        logger.info('The baseline period is all wake by the sleep scoring of step05_A')
    return shares
