"""step06: the bad epochs of a run, a night or a task (step06_check_epochs_quality.py, which says
what each does).

    Step06Settings      what cfg.py says of the step (from_cfg): the proposal, the IED detector, the
                        scoring method, the inspection
    SessionBounds       what every run of a session shares: the bounds of the peaks of each channel
                        per stage, and (a task) the channels that respond
    night_session_bounds, task_session_bounds
                        those of a night, of a task: computed on every run of the session, so that an
                        epoch is judged by the same rule whichever run it falls in - the cut of a
                        recording into runs is the recording's, not the sleep's nor the task's
    kept_night_decision, kept_task_decision
                        the last decision of a run, when the user keeps it: asked first, before
                        anything is computed
    judge_night_run     the 30 s epochs of a run of a night, on the last set of its continuous signal:
                        proposed, decided (by eye, or as proposed), the table of the decision and
                        its figures
    judge_task_run      the epochs of the last set of a run of a task: the same, and every file of
                        step05_B without the rejected epochs
    keep_night_run, keep_task_run
                        a run whose last decision is kept: its table read back, nothing computed, no
                        other run read; reviewed in the viewer with cfg.visual_inspection, and a new
                        decision made from it only if it changes there
    night_summary       the figures of the whole night, the last decision of each run end to end,
                        under the number of the decision
    night_ied_stages    the IEDs per minute in each stage over the whole night, before and after the
                        epochs rejected for them, from the last decision of each run
    review_night_run, review_task_run
                        a decision shown in the viewer, nothing written
    restorable_run      whether a decision can be made the last one again (functions/decisions.py)

The judges and the keepers return (the epochs: their table or metadata, proposed, rejected, the
number of the decision), what the script logs and tracks.
"""
import gc
import shutil
from dataclasses import dataclass, replace

from ._common import *  # shared imports (os, np, pd, mne, setup_logger, ...)
from ._common import can_show_windows
from .epochs import check_sleep_stages_unchanged, continuous_tmp, epochs_set_stem, good_contacts, last_epochs_set
from .epochs_quality import (BadEpochSettings, bad_epochs_path, clean_number, decision_detection, decision_note,
                             decision_settings, inspect_epochs, inspected_file, last_decision_path, log_bad_epochs,
                             number_of_decision, plot_decision_figures, plot_ied_epochs, previous_bad_epochs,
                             artefact_excess, decision_reasons, plot_artefact_epochs, table_reasons,
                             read_bad_epochs, session_number, settle_changed_decision, settle_decision,
                             step05_epoch_files, write_bad_epochs, write_clean_epochs, write_decision_sidecar)
from seegma.io.epochs import decision_clean, decision_method
from .ied_detection import (IedDetection, bipolar_ieds, decision_detection_paths,
                            detection_record, plot_session_ieds, read_ieds,
                            read_kept_ieds, referential_contacts, task_bipolar_signal)
from .night_baseline import last_night_set, night_set_stem
from .night_quality import (SCATTER_PANELS, _decision_proposal, inspect_night, night_decision_paths, night_measures,
                            plot_night_bad_epochs, plot_night_epochs_scatter, plot_night_summary,
                            plot_night_summary_scatter, write_night_bad_epochs)
from .sleep_scoring import SleepScoringSettings, read_sleep_stages, scoring_set_text
from seegma.preprocess.epochs import evoked_responding, ied_epochs, proposal_reasons, propose_bad_epochs, stage_bounds
from seegma.preprocess.ied import ied_stage_counts
from seegma.preprocess.night_epochs import night_epochs, night_ied, propose_night_epochs
from seegma.viz.ied import plot_ied_stage_rates

__all__ = ['Step06Settings', 'SessionBounds', 'night_session_bounds', 'task_session_bounds', 'kept_night_decision',
           'kept_task_decision', 'judge_night_run', 'judge_task_run', 'keep_night_run', 'keep_task_run',
           'night_summary', 'night_summary_path', 'night_ied_stages', 'session_decisions', 'review_night_run', 'review_task_run',
           'restorable_run']


@dataclass(frozen=True)
class Step06Settings:
    """What cfg.py says of step06 (docs/preprocessing/settings.md lists each)."""
    proposal: BadEpochSettings          # how the bad epochs are proposed
    detection: IedDetection             # and how the IEDs are detected
    scoring_method: str                 # a night: the stages its epochs are judged by
    automatic_scoring: bool
    visual_inspection: bool             # the viewer opens on a decision kept too
    channel_naming: str
    line_freq: float
    has_sleep: bool
    freqs: list
    baseline_mode: object
    has_task: bool = False              # a task (its epochs) or a night (its 30 s epochs)
    scoring_set: object = None          # cfg.sleep_scoring_set: the set of step05_A read (the paths take it
                                        # from the layout, paths.sleep_scoring_paths)
    reference: dict = None              # cfg.reference and cfg.car_exclude, as step05_B referenced the contacts
    car_exclude: list = None

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of step06 of the configuration a step loaded (func.load_config)."""
        return cls(proposal=BadEpochSettings.from_cfg(cfg), detection=IedDetection.from_cfg(cfg),
                   scoring_method=SleepScoringSettings.from_cfg(cfg).method,
                   automatic_scoring=cfg.automatic_scoring, visual_inspection=bool(cfg.visual_inspection),
                   channel_naming=cfg.channel_naming, line_freq=cfg.line_freq, has_sleep=cfg.has_sleep,
                   has_task=cfg.has_task, scoring_set=cfg.sleep_scoring_set,
                   freqs=cfg.freqs, baseline_mode=cfg.baseline_mode, reference=cfg.reference,
                   car_exclude=list(cfg.car_exclude))


def _scoring(s):
    """Where the stages come from, for the log."""
    return (f"'{s.scoring_method}' " + ('(cfg.sleep_scoring_method)' if s.automatic_scoring else
                                        '(cfg.automatic_scoring = False)'))


@dataclass(frozen=True)
class SessionBounds:
    """What every run of a session shares when its epochs are judged: `bounds` (StageBounds, the
    bounds of the peaks of each channel per stage, computed on the epochs of every run), `runs` the
    runs they come from ('01'...), `ch_names` their channels, and for a task `responding` (one per
    channel: its evoked response over the epochs of every run is large enough that it does not vote,
    seegma.preprocess.evoked_responding). `number`: the number of the decisions of this run of step06
    (session_number), `decisions` the paths of the decisions of every run of the session."""
    bounds: object
    runs: tuple
    ch_names: tuple
    responding: object = None
    number: str = None
    decisions: tuple = ()

    def proposal(self, s):
        """What the .json of a decision records of how it was proposed (write_decision_sidecar)."""
        p = s.proposal
        out = {'Bounds': self.bounds.describe(self.ch_names), 'Runs': list(self.runs),
               'ArtefactShare': p.share, 'MinArtefact': p.min_artefact, 'RobustSd': p.robust_sd,
               'IedShare': p.ied_share, 'IedMargin': p.ied_margin, 'MinIed': p.min_ied,
               'Detection': detection_record(s.detection) if p.ied_share is not None else None}
        if self.responding is not None:
            out['EvokedRatio'] = p.evoked_ratio
            out['RespondingChannels'] = [ch for ch, r in zip(self.ch_names, self.responding) if r]
        return out

    def settings_text(self):
        """For the line of the decision in the bad epochs file."""
        return f', bounds over {self.bounds.scope}'


def session_decisions(s, run_paths):
    """The paths of the decisions of every run of a session (`run_paths` [(run, paths)]), on the last
    set of each: what session_number, next_number and the menu of the decisions read."""
    if s.has_task:
        return [{**paths, 'epochs': epochs_set_stem(paths, last_epochs_set(paths))} for _, paths in run_paths]
    return [night_decision_paths({**paths, 'continuous': night_set_stem(paths, last_night_set(paths))})
            for _, paths in run_paths]


def _numbered(log_path, s, session, run_paths):
    """`session` with the number of its decisions: that of the same settings, else the next."""
    decisions = session_decisions(s, run_paths)
    method = s.scoring_method if (not s.has_task or s.has_sleep) else None
    return replace(session, number=session_number(log_path, decisions, method, session.proposal(s)),
                   decisions=tuple(decisions))


def _same_channels(ch_names, first, run, first_run):
    """ValueError when a run has other channels than the first of the session: step01 and step05_B
    give every run the same ones, so another set of step05_B, made otherwise, is being mixed in."""
    if list(ch_names) != list(first):
        raise ValueError(f'Run {run} has other channels than run {first_run} ({len(ch_names)} vs '
                         f'{len(first)}): the runs of a session share their artefact bounds, so they need '
                         f'the same channels. Run step05_B again on the whole session.')


def _counts(bounds):
    """The epochs of each stage the bounds were computed on, for the log."""
    return ', '.join(f'{st} {n}' + (' (not judged)' if st in bounds.few else '') for st, n in bounds.counts.items())


def _scope(runs, what):
    """'the runs 01, 02 of the night' / 'the run 01 of the session'."""
    return f"the {'runs' if len(runs) > 1 else 'run'} {', '.join(runs)} of the {what}"


def night_session_bounds(log_path, s, run_paths):
    """SessionBounds of a night: the peaks of every channel in every window of 1 s of the epochs of
    every run of it (`run_paths` [(run, paths)]), on the last set of its signals - measured once, kept
    and read back (night_measures) -, their bounds per stage (stage_bounds). Every run must be on the
    same set, with the same channels. Logged in `log_path`."""
    logger = setup_logger('functions - night_session_bounds', log_path)
    first_run, first = run_paths[0]
    stages = read_sleep_stages(first['sleep_stages'], s.scoring_method)
    if stages is None:
        raise FileNotFoundError(f"{first['sleep_stages']} not found: run step05_A on this night first.")
    peaks, labels, sets, ch_names = [], [], {}, None
    for run, paths in run_paths:
        run = str(run).zfill(2)
        sets[run] = last_night_set(paths)
        paths = {**paths, 'continuous': night_set_stem(paths, sets[run])}
        raw = mne.io.read_raw_fif(f"{paths['continuous']}_raw.fif", preload=False, verbose='error')
        if ch_names is None:
            ch_names = tuple(raw.ch_names)
        _same_channels(raw.ch_names, ch_names, run, first_run)
        table = night_epochs(raw, stages[stages['run'] == run])
        run_peaks, _ = night_measures(log_path, raw, table, paths)
        if peaks and run_peaks.shape[1:] != peaks[0].shape[1:]:
            raise ValueError(f'Run {run}: {run_peaks.shape[1]} windows per epoch, run {first_run} '
                             f'{peaks[0].shape[1]}: the epochs of step05_A do not last the same in every run')
        peaks.append(run_peaks)
        labels.append(table['stage'].to_numpy())
        del raw
    if len(set(sets.values())) > 1:
        raise ValueError(f'The runs of the night are on different sets of step05_B ({sets}): run step05_B '
                         f'again on the whole night')
    runs = tuple(sets)
    bounds = stage_bounds(np.concatenate(peaks), np.concatenate(labels), s.proposal.robust_sd,
                          scope=_scope(runs, 'night'))
    logger.info(f"Bounds of the artefacts computed on {bounds.scope} (set {sets[runs[0]]}, stages of "
                f"{_scoring(s)}): {_counts(bounds)} epochs")
    del peaks
    gc.collect()
    return _numbered(log_path, s, SessionBounds(bounds, runs, ch_names), run_paths)


def _task_stages(s, broadband):
    """(stages, method) of the epochs of a task: (None, None) not recorded during sleep; else the stage
    of each epoch by the method of cfg (step05_B wrote that of every method in the metadata)."""
    if not s.has_sleep:
        return None, None
    column = f'stage_{s.scoring_method}'
    if broadband.metadata is None or column not in broadband.metadata \
            or broadband.metadata[column].isna().all():
        raise ValueError(
            f"The step05_B epochs have no {column} in their metadata (cfg.sleep_scoring_method = "
            f"{s.scoring_method!r}): step05_A had not scored the session with that method when step05_B "
            f"ran, or step05_B ran with cfg.sleep_task = False. Run step05_A, then step05_B, or change "
            f"the method.")
    return broadband.metadata[column], s.scoring_method


def task_session_bounds(log_path, s, run_paths):
    """SessionBounds of a task: the peak of every channel in every epoch of the last set of epochs of
    every run of the session (`run_paths` [(run, paths)]), their bounds - per stage when it was
    recorded during sleep (stage_bounds) -, and the channels whose evoked response over all those
    epochs is large enough that they do not vote (evoked_responding). One run read at a time, its
    peaks only kept. Every run must hold the same channels and the same times."""
    logger = setup_logger('functions - task_session_bounds', log_path)
    first_run = str(run_paths[0][0]).zfill(2)
    peaks, labels, described = [], [], []
    evoked_sum, n_epochs, ch_names, times = None, 0, None, None
    for run, paths in run_paths:
        run = str(run).zfill(2)
        epochs_set = last_epochs_set(paths)
        files = step05_epoch_files(log_path, {**paths, 'epochs': epochs_set_stem(paths, epochs_set)}, s.freqs,
                                   s.baseline_mode)
        broadband = mne.read_epochs(files['raw'], preload=True, verbose='error')
        if ch_names is None:
            ch_names, times = tuple(broadband.ch_names), broadband.times.copy()
        _same_channels(broadband.ch_names, ch_names, run, first_run)
        if len(broadband.times) != len(times) or not np.allclose(broadband.times, times):
            raise ValueError(f'Run {run}: its epochs do not span the same times as those of run '
                             f'{first_run}: run step05_B again on the whole session')
        stages, _ = _task_stages(s, broadband)
        data = broadband.get_data(copy=False)
        peaks.append(np.nanmax(np.abs(data), axis=2))
        evoked = data.sum(axis=0)
        evoked_sum = evoked if evoked_sum is None else evoked_sum + evoked
        n_epochs += len(data)
        if stages is not None:
            labels.append(np.asarray(stages, dtype=object))
        described.append(f'{run} (set {epochs_set})')
        del broadband, data
        gc.collect()
    runs = tuple(str(run).zfill(2) for run, _ in run_paths)
    bounds = stage_bounds(np.concatenate(peaks), np.concatenate(labels) if s.has_sleep else None,
                          s.proposal.robust_sd, scope=_scope(described, 'session'))
    responding = evoked_responding(evoked_sum / max(n_epochs, 1), times, s.proposal.evoked_ratio)
    logger.info(f'Bounds of the artefacts computed on {bounds.scope}: {_counts(bounds)} epochs; '
                f'{int(responding.sum())} channels with an evoked response over them')
    return _numbered(log_path, s, SessionBounds(bounds, runs, ch_names, responding), run_paths)


def _night_run(logger, s, paths, run):
    """(paths, raw, table) of a run of a night: `paths` on the last set of its signals of step05_B -
    the decisions, the measures and the IEDs named after it -, its continuous bipolar signal, not
    loaded, and its epochs and stages, those of the scoring method in the table of step05_A."""
    night_set = last_night_set(paths)
    paths = {**paths, 'continuous': night_set_stem(paths, night_set)}
    raw_path = f"{paths['continuous']}_raw.fif"
    logger.info(f"Signals of step05_B: set {night_set} ({os.path.basename(raw_path)})")
    stages = read_sleep_stages(paths['sleep_stages'], s.scoring_method)
    if stages is None:
        raise FileNotFoundError(f"{paths['sleep_stages']} not found: run step05_A on this night first.")
    logger.info(f"Sleep stages of step05_A ({scoring_set_text(paths)}): those of {_scoring(s)}")
    raw = mne.io.read_raw_fif(raw_path, preload=False, verbose='error')
    return paths, raw, night_epochs(raw, stages[stages['run'] == str(run).zfill(2)])


def kept_night_decision(logger, s, paths, run):
    """The table of the last decision of a run of a night when the user keeps it (previous_bad_epochs);
    None when there is none, or the epochs are to be judged. Asked before anything is computed: a
    decision kept needs neither the bounds of the night nor its other runs."""
    decisions = night_decision_paths({**paths, 'continuous': night_set_stem(paths, last_night_set(paths))})
    last = last_decision_path(decisions)
    if last is None:
        return None
    _, _, table = _night_run(logger, s, paths, run)
    previous = previous_bad_epochs(paths['log6'], last, table, s.visual_inspection, s.scoring_method)
    return None if previous is None else last


def judge_night_run(logger, s, paths, run, session_paths, session):
    """A run of a night: its epochs, on its continuous bipolar signal read from the file epoch by
    epoch, judged by the bounds of the whole night (`session`, night_session_bounds), by eye or as
    proposed where no window can be shown."""
    p = s.proposal
    paths, raw, table = _night_run(logger, s, paths, run)
    raw_path = f"{paths['continuous']}_raw.fif"
    _same_channels(raw.ch_names, session.ch_names, run, session.runs[0])
    decisions = night_decision_paths(paths)    # <run>_bipolar-SS_bad_epochs-NN.tsv
    # the proposal: windows of 1 s judged against the epochs of their stage over the whole night
    # (their peaks read back, measured by night_session_bounds), and the IEDs, detected on the bipolar
    # channels (read back when detected already with the same settings)
    peaks, measures = night_measures(paths['log6'], raw, table, paths)
    artefact, share_out, artefact_s, judged = propose_night_epochs(peaks, table['stage'], p.share, p.robust_sd,
                                                                   p.min_artefact, bounds=session.bounds)
    measures['share_out'] = share_out   # the figures of control
    table['judged'] = judged
    ieds = None
    if p.ied_share is not None:
        contacts = (referential_contacts(paths['log6'], paths, session_paths, s.channel_naming, raw.ch_names,
                                           s.reference, s.car_exclude)
                    if s.detection.montage != 'bipolar' else None)
        ieds = bipolar_ieds(paths['log6'], raw, s.detection, paths, contacts, rates_figure=len(session.runs) < 2)
        del contacts
    ied, touched, ied_share, ied_s = night_ied(raw.ch_names, table, ieds, p.ied_share, p.ied_margin, p.min_ied)
    ied_channels = list(raw.ch_names)
    del raw, peaks
    gc.collect()
    proposed = artefact | ied
    reason = proposal_reasons(artefact, ied)

    # --- by eye, on the continuous signal and the hypnogram
    if can_show_windows():
        rejected = inspect_night(paths['log6'], raw_path, table, proposed, run, judged, measures, p.share, ieds)
    else:
        logger.warning('No window can be shown here: no viewer, the proposed epochs are rejected as they are')
        rejected = proposed.copy()

    # --- the table of the decision: the signals stay continuous, an analysis leaves out the epochs
    # it marks bad
    number, new = settle_decision(paths['log6'], decisions, session.number, session.decisions, lambda path:
                                  write_night_bad_epochs(paths['log6'], path, table, proposed, rejected, share_out,
                                                         artefact_s, ied_share, ied_s, reason, judged, measures))
    tsv = bad_epochs_path(decisions, number)
    if new:
        proposal = session.proposal(s)
        write_decision_sidecar(tsv, s.scoring_method, proposal)
        if len(session.runs) < 2:       # several: those of the whole night (night_summary)
            note = decision_note(proposal, paths)
            plot_night_bad_epochs(paths['log6'], table, proposed, rejected, artefact_s, p.min_artefact,
                                  tsv.replace('.tsv', '.png'), ied_s, p.min_ied, judged, note)
            plot_night_epochs_scatter(paths['log6'], table, measures, proposed, rejected,
                                      tsv.replace('.tsv', '_epochs.png'), p.share, note=note)
            if np.isfinite(ied_share).any():    # IEDs looked for in this run
                plot_ied_epochs(paths['log6'], ied_channels, touched, ied_share, p.ied_share, proposed, rejected,
                                tsv.replace('.tsv', '_ied.png'), note,
                                reason=decision_reasons(reason, proposed, rejected))
    log_bad_epochs(paths['log6'], decisions, number, rejected,
                   f'scoring={s.scoring_method}, ' + decision_settings(p, s.detection) + session.settings_text())
    return table, proposed, rejected, number


def _kept_proposal(s, last):
    """The thresholds of the proposal of the decision `last`, as its .json records them; those of cfg
    for a decision written before it recorded them."""
    p = s.proposal
    return {'ArtefactShare': p.share, 'MinArtefact': p.min_artefact, 'IedShare': p.ied_share,
            'IedMargin': p.ied_margin, 'MinIed': p.min_ied, **_decision_proposal(last)}


def _judged_of(decision):
    """Whether the stage of each epoch of a table of a decision was judged."""
    return decision['judged'].to_numpy(bool) if 'judged' in decision else np.ones(len(decision), bool)


def keep_night_run(logger, s, paths, run, last, session=None):
    """A run of a night whose last decision `last` is kept (kept_night_decision): its table read back,
    nothing computed and no other run read. With cfg.visual_inspection, the viewer opens on it, on its
    proposal and the IEDs it was taken on; changed there, it gives a new decision made from that
    table, its proposal the same, numbered among those of the session (`session`, session_decisions;
    None: the run alone) - or, with the table of an earlier decision, that one, its files left as they
    are. Unchanged, nothing is written, not even a line: no decision was taken."""
    paths, raw, table = _night_run(logger, s, paths, run)
    ch_names = list(raw.ch_names)
    del raw
    raw_path = f"{paths['continuous']}_raw.fif"
    decisions = night_decision_paths(paths)
    decision = pd.read_csv(last, sep='\t')
    previous, proposed = decision['bad'].to_numpy(bool), decision['proposed'].to_numpy(bool)
    judged = _judged_of(decision)
    table['judged'] = judged
    p = _kept_proposal(s, last)
    measured = all(c in decision for panel in SCATTER_PANELS for c in panel[:2])   # older decisions: not
    measures = decision if measured else None
    rejected, ieds = previous, None
    if s.visual_inspection:
        ieds = (read_kept_ieds(paths['log6'], paths, *decision_detection(decisions, last))
                if p['IedShare'] is not None else None)
        rejected = inspect_night(paths['log6'], raw_path, table, proposed, run, judged, measures, p['ArtefactShare'],
                                 ieds, previous)
    if np.array_equal(rejected, previous):
        return table, proposed, rejected, number_of_decision(last)
    session = session or [decisions]
    number, new = settle_changed_decision(paths['log6'], decisions, last, rejected, s.scoring_method, session)
    tsv = bad_epochs_path(decisions, number)
    if new:
        write_decision_sidecar(tsv, s.scoring_method, _decision_proposal(last) or None)
        if len(session) < 2:            # several: those of the whole night (night_summary)
            note = decision_note(_decision_proposal(last), paths)
            plot_night_bad_epochs(paths['log6'], table, proposed, rejected, decision['artefact_s'].to_numpy(float),
                                  p['MinArtefact'], tsv.replace('.tsv', '.png'), decision['ied_s'].to_numpy(float),
                                  p['MinIed'], judged, note)
            if measures is not None:
                plot_night_epochs_scatter(paths['log6'], table, measures, proposed, rejected,
                                          tsv.replace('.tsv', '_epochs.png'), p['ArtefactShare'], note=note)
            ied_share = decision['ied_share'].to_numpy(float)
            if ieds is not None and np.isfinite(ied_share).any():
                touched = night_ied(ch_names, table, ieds, p['IedShare'], p['IedMargin'], p['MinIed'])[1]
                plot_ied_epochs(paths['log6'], ch_names, touched, ied_share, p['IedShare'], proposed, rejected,
                                tsv.replace('.tsv', '_ied.png'), note, reason=table_reasons(tsv))
    log_bad_epochs(paths['log6'], decisions, number, rejected,
                   f'scoring={s.scoring_method}, ' + decision_settings(s.proposal, s.detection, last, True))
    return table, proposed, rejected, number


def _task_run(logger, s, paths):
    """(paths, files) of a run of a task: `paths` on the last set of epochs of step05_B - the decisions
    are named after it, so that each says which set it was taken on, and a new set is decided on
    afresh -, and the files of its epochs (step05_epoch_files)."""
    epochs_set = last_epochs_set(paths)
    if s.has_sleep:
        check_sleep_stages_unchanged(paths['log6'], paths, epochs_set)
    paths = {**paths, 'epochs': epochs_set_stem(paths, epochs_set)}
    logger.info(f"Epochs of step05_B: set {epochs_set} ({os.path.basename(paths['epochs'])}_*-epo.fif)")
    return paths, step05_epoch_files(paths['log6'], paths, s.freqs, s.baseline_mode)


def kept_task_decision(logger, s, paths, run):
    """The table of the last decision of a run of a task when the user keeps it (previous_bad_epochs);
    None when there is none, or the epochs are to be judged. Asked before anything is computed: a
    decision kept needs neither the bounds of the session nor its other runs."""
    paths, files = _task_run(logger, s, paths)
    last = last_decision_path(paths)
    if last is None:
        return None
    broadband = mne.read_epochs(files['raw'], preload=False, verbose='error')
    _, method = _task_stages(s, broadband)
    previous = previous_bad_epochs(paths['log6'], last, broadband, s.visual_inspection, method)
    return None if previous is None else last


def keep_task_run(logger, s, paths, run, last, session=None):
    """A run of a task whose last decision `last` is kept (kept_task_decision): as keep_night_run, and
    a new decision reads the clean epochs of its rejected epochs, or writes them. Its epochs are read for
    the viewer only (and their metadata, for the tracking table): the continuous signal is not built
    again."""
    paths, files = _task_run(logger, s, paths)
    decision = pd.read_csv(last, sep='\t')
    previous, proposed = decision['bad'].to_numpy(bool), decision['proposed'].to_numpy(bool)
    p = _kept_proposal(s, last)
    broadband = mne.read_epochs(files['raw'], preload=s.visual_inspection, verbose='error')
    stages, method = _task_stages(s, broadband)
    rejected, touched = previous, None
    if s.visual_inspection:
        ieds = (read_kept_ieds(paths['log6'], paths, *decision_detection(paths, last))
                if p['IedShare'] is not None else None)
        if ieds is not None:
            touched = ied_epochs(broadband, ieds, p['IedShare'], p['IedMargin'])[1]
        rejected = inspect_epochs(paths['log6'], broadband, proposed, touched, previous)
    number = number_of_decision(last)
    if not np.array_equal(rejected, previous):
        number, new = settle_changed_decision(paths['log6'], paths, last, rejected, method, session or [paths])
        tsv = bad_epochs_path(paths, number)
        clean = decision_clean(tsv)
        if new:
            proposal = _decision_proposal(last) or {}
            note = decision_note(proposal, paths)
            ied_share = decision['ied_share'].to_numpy(float)
            plot_decision_figures(paths['log6'], files, tsv, decision['share_out'].to_numpy(float),
                                  p['ArtefactShare'], proposed, rejected, ied_share, p['IedShare'], note,
                                  proposal.get('RespondingChannels'))
            if touched is not None and np.isfinite(ied_share).any():
                plot_ied_epochs(paths['log6'], list(broadband.ch_names), touched, ied_share, p['IedShare'], proposed,
                                rejected, tsv.replace('.tsv', '_ied.png'), note, reason=table_reasons(tsv))
            clean = clean_number(paths['log6'], paths, files, broadband, rejected)
            if clean is None:
                write_clean_epochs(paths['log6'], files, rejected, number)
                clean = number
            write_decision_sidecar(tsv, method, _decision_proposal(last) or None, clean)
        log_bad_epochs(paths['log6'], paths, number, rejected, (f'scoring={method}, ' if method else '')
                       + decision_settings(s.proposal, s.detection, last, True), clean)
    metadata = broadband.metadata
    if stages is not None:     # the stage and whether it was judged, for the tracking table
        metadata = metadata.assign(stage=stages.fillna('n/a').astype(str), judged=_judged_of(decision))
    return metadata, proposed, rejected, number


def judge_task_run(logger, s, paths, run, session_paths, session):
    """A run of a task: its epochs judged by the bounds, and the channels that respond, of the whole
    session (`session`, task_session_bounds), by eye or as proposed where no window can be shown."""
    p = s.proposal
    # --- the epochs of step05_B: an envelope, for the trials of the table (the figures read every file)
    paths, files = _task_run(logger, s, paths)
    name, mode = inspected_file(paths['log6'], files)
    epochs = mne.read_epochs(files[name], preload=True, verbose='error')
    logger.info(f'{name}: {len(epochs)} epochs, {len(epochs.ch_names)} channels, {len(epochs.times)} samples')
    # the proposal, on the bipolar signal: an envelope would let the response decide. Proposed for an
    # artefact, or for the IEDs, detected on the continuous bipolar signal of the run (read back when
    # detected already with the same settings)
    broadband = mne.read_epochs(files['raw'], preload=True, verbose='error')
    _same_channels(broadband.ch_names, session.ch_names, run, session.runs[0])
    # a task recorded during sleep: the stage of each epoch by the method of cfg (step05_B wrote that
    # of every method in the metadata), the bounds those of its stage over the whole session
    stages, method = _task_stages(s, broadband)
    if stages is not None:
        logger.info(f"Stage of each epoch: those of {_scoring(s)}")
        artefact, share_out, judged = propose_bad_epochs(broadband, p.share, p.robust_sd, p.evoked_ratio,
                                                         stages=stages, bounds=session.bounds,
                                                         responding=session.responding)
    else:
        artefact, share_out = propose_bad_epochs(broadband, p.share, p.robust_sd, p.evoked_ratio,
                                                 bounds=session.bounds, responding=session.responding)
    ieds = None
    if p.ied_share is not None:
        # detected already with the same settings on the same recording: read back, before the
        # signal is built (the bipolar signal has the length and rate of the contacts it is made of)
        recording = good_contacts(paths['log6'], paths)
        ieds = read_ieds(paths['log6'], s.detection, paths, broadband.ch_names, recording.n_times,
                         recording.info['sfreq'], quiet=True)
        del recording
    def continuous_signal():   # the continuous bipolar signal, built again on disk (step05_B keeps only its epochs)
        return task_bipolar_signal(paths['log6'], paths, session_paths, s.line_freq, s.channel_naming,
                                   broadband.ch_names, n_jobs=s.detection.n_jobs, reference=s.reference,
                                   car_exclude=s.car_exclude)

    if p.ied_share is not None and ieds is None:
        # its temporary file removed once the IEDs are detected
        with continuous_tmp(paths['log6'], paths):
            continuous = continuous_signal()
            contacts = (referential_contacts(paths['log6'], paths, session_paths, s.channel_naming,
                                             continuous.ch_names, s.reference, s.car_exclude)
                        if s.detection.montage != 'bipolar' else None)
            # the rates over the whole run: only for a detection of step06's own - one taken from
            # step03 has its figure there (<session>_ied-<tag>_contacts.png)
            ieds = bipolar_ieds(paths['log6'], continuous, s.detection, paths, contacts, rates_figure='own')
            del contacts, continuous
        gc.collect()
    ied, touched, ied_share = ied_epochs(broadband, ieds, p.ied_share, p.ied_margin)
    ied_channels = list(broadband.ch_names)    # the columns of `touched`
    proposed = artefact | ied
    reason = proposal_reasons(artefact, ied)
    # which channels put each epoch out of bounds (the voting ones: all of them when every channel
    # responds, as propose_bad_epochs counts them)
    excess = artefact_excess(broadband, session.bounds, stages)
    voting = None if session.responding is None or np.all(session.responding) else ~np.asarray(session.responding)
    artefact_args = (list(broadband.ch_names), excess, voting, share_out, p.share, p.robust_sd, artefact)

    # --- by eye; the figures of the artefacts and of the IEDs of the proposal, every epoch, saved first
    # and not shown, for the user to open them beside the viewer if they wish. Under the number of its
    # settings (session_number): other settings, another number, so that each proposal keeps its figures
    proposal_stem = bad_epochs_path(paths, session.number)[:-len('.tsv')]
    proposal_note = f'proposal {session.number}, before the viewer: every epoch, none rejected yet'
    proposal_figures = {}
    if p.share is not None:
        proposal_figures['artefacts'] = f'{proposal_stem}_artefacts_proposal.png'
        plot_artefact_epochs(paths['log6'], proposal_figures['artefacts'], *artefact_args, note=proposal_note)
    if np.isfinite(ied_share).any():    # IEDs looked for in this run
        proposal_figures['ied'] = f'{proposal_stem}_ied_proposal.png'
        plot_ied_epochs(paths['log6'], ied_channels, touched, ied_share, p.ied_share, ied, None,
                        proposal_figures['ied'], proposal_note)
    if proposal_figures:
        logger.info(f'The proposal epoch by epoch, to open beside the viewer: {list(proposal_figures.values())}')
    if can_show_windows():
        rejected = inspect_epochs(paths['log6'], broadband, proposed, touched)
    else:
        logger.warning('No window can be shown here: no viewer, the proposed epochs are rejected as they are')
        rejected = proposed.copy()
    del broadband
    gc.collect()

    # --- its number: that of its settings, unless they gave another table
    number, new = settle_decision(paths['log6'], paths, session.number, session.decisions, lambda path:
                                  write_bad_epochs(paths['log6'], path, epochs, proposed, rejected, share_out,
                                                   ied_share, reason, stages, judged if stages is not None else None))
    tsv = bad_epochs_path(paths, number)
    clean = clean_number(paths['log6'], paths, files, epochs, rejected)
    if new:
        proposal = session.proposal(s)
        note = decision_note(proposal, paths)
        write_decision_sidecar(tsv, method, proposal, clean)
        plot_decision_figures(paths['log6'], files, tsv, share_out, p.share, proposed, rejected, ied_share,
                              p.ied_share, note, proposal.get('RespondingChannels'))
        rejection = decision_reasons(reason, proposed, rejected)
        if p.share is not None:
            plot_artefact_epochs(paths['log6'], tsv.replace('.tsv', '_artefacts.png'), *artefact_args,
                                 rejected=rejected, note=note, reason=rejection)
        if np.isfinite(ied_share).any():    # IEDs looked for in this run
            plot_ied_epochs(paths['log6'], ied_channels, touched, ied_share, p.ied_share, proposed, rejected,
                            tsv.replace('.tsv', '_ied.png'), note, reason=rejection)
        # the same settings, another table (settle_decision): the figures of its proposal beside it too
        for name, figure in proposal_figures.items():
            copy = tsv.replace('.tsv', f'_{name}_proposal.png')
            if number != session.number and os.path.isfile(figure) and not os.path.isfile(copy):
                shutil.copyfile(figure, copy)
    metadata = epochs.metadata
    if stages is not None:     # the stage and whether it was judged, for the tracking table
        metadata = metadata.assign(stage=stages.fillna('n/a').astype(str), judged=judged)
    del epochs
    gc.collect()

    # --- every file of step05_B, without them: once for the same rejected epochs
    if clean is None:
        write_clean_epochs(paths['log6'], files, rejected, number)
        clean = number
    log_bad_epochs(paths['log6'], paths, number, rejected, (f'scoring={method}, ' if method else '')
                   + decision_settings(p, s.detection) + session.settings_text(), clean)
    return metadata, proposed, rejected, number


READ_ONLY = 'Read-only control: what is clicked in the viewer is ignored, and nothing is written'


def review_night_run(logger, s, paths, run, tsv, tag=None, description=None):
    """The decision `tsv` of a run of a night shown in the viewer, its epochs bad, on the detection it
    was taken on (`tag`, `description`: read_kept_ieds): nothing computed, nothing written. The signals
    only: no figures of control, whose clicks are for judging."""
    paths, _, table = _night_run(logger, s, paths, run)
    decision = pd.read_csv(tsv, sep='\t')
    if read_bad_epochs(paths['log6'], tsv, table, quiet=True) is None:
        raise ValueError(f'{os.path.basename(tsv)} does not hold the epochs of this run any more')
    table['stage'] = decision['stage'].to_numpy()       # those it was judged by, whatever cfg.py says now
    judged = _judged_of(decision)
    table['judged'] = judged
    p = _kept_proposal(s, tsv)
    ieds = read_kept_ieds(paths['log6'], paths, tag, description) if p['IedShare'] is not None else None
    logger.warning(READ_ONLY)
    inspect_night(paths['log6'], f"{paths['continuous']}_raw.fif", table, decision['proposed'].to_numpy(bool), run,
                  judged, None, p['ArtefactShare'], ieds, decision['bad'].to_numpy(bool))


def review_task_run(logger, s, paths, run, tsv, tag=None, description=None):
    """The decision `tsv` of a run of a task shown in the viewer, its epochs bad, on the detection it
    was taken on: nothing computed, nothing written."""
    paths, files = _task_run(logger, s, paths)
    decision = pd.read_csv(tsv, sep='\t')
    broadband = mne.read_epochs(files['raw'], preload=True, verbose='error')
    if read_bad_epochs(paths['log6'], tsv, broadband, quiet=True) is None:
        raise ValueError(f'{os.path.basename(tsv)} does not hold the epochs of this run any more')
    p = _kept_proposal(s, tsv)
    ieds = read_kept_ieds(paths['log6'], paths, tag, description) if p['IedShare'] is not None else None
    touched = ied_epochs(broadband, ieds, p['IedShare'], p['IedMargin'])[1] if ieds is not None else None
    logger.warning(READ_ONLY)
    inspect_epochs(paths['log6'], broadband, decision['proposed'].to_numpy(bool), touched,
                   decision['bad'].to_numpy(bool))


def restorable_run(logger, s, paths, run, tsv):
    """(problem, epochs, proposed, rejected) of the decision `tsv` of a run about to be made its last
    one: `problem` says why it cannot be (None when it can), the others are what the tracking table
    takes (Runs.track, restored=). Its table must be there, hold the epochs of the run, and be of the scoring
    method of cfg.py: step06 would not keep it otherwise."""
    if not os.path.isfile(tsv):
        return f'{os.path.basename(tsv)} not found', None, None, None
    if s.has_task:
        paths, files = _task_run(logger, s, paths)
        epochs = mne.read_epochs(files['raw'], preload=False, verbose='error')
        _, method = _task_stages(s, epochs)
        metadata = epochs.metadata
    else:
        paths, _, epochs = _night_run(logger, s, paths, run)
        method, metadata = s.scoring_method, epochs
    if decision_method(tsv) != method:
        return (f'{os.path.basename(tsv)} was decided with the stages of {decision_method(tsv)!r}, cfg.py says '
                f'{method!r}'), None, None, None
    rejected = read_bad_epochs(paths['log6'], tsv, epochs, quiet=True)
    if rejected is None:
        return f'{os.path.basename(tsv)} does not hold the epochs of this run any more', None, None, None
    decision = pd.read_csv(tsv, sep='\t')
    if 'stage' in decision and metadata is not None:
        metadata = metadata.assign(stage=decision['stage'].astype(str).to_numpy(), judged=_judged_of(decision))
    return None, metadata, decision['proposed'].to_numpy(bool), rejected


def _session_stem(paths, night_set):
    """<session>_bipolar-SS, beside the decisions of its runs."""
    session_stem = os.path.basename(paths['bipolar_sets_session'])[:-len('_bipolar_sets.tsv')]
    return os.path.join(os.path.dirname(paths['continuous']), f'{session_stem}_bipolar-{night_set}')


def night_summary_path(run_paths, number):
    """The figure of the whole night under `number`, on the last set of the night."""
    paths = run_paths[-1][1]
    return f'{_session_stem(paths, last_night_set(paths))}_bad_epochs-{number}.png'


def night_summary(log_path, s, run_paths, number):
    """The figure of the whole night (plot_night_summary), when it has more than one run: the last
    decision of each run (`run_paths` [(run, paths)]) - read from its table, nothing computed -, end to
    end on the clock of the recording, a dashed line where a run begins. A run never judged leaves
    a gap. Beside the decisions, under `number` (that of this run of step06):
    <session>_bipolar-SS_bad_epochs-NN.png; and the figures of control of the whole night
    (plot_night_summary_scatter), the epochs of every run on them, <session>_bipolar-SS_epochs-NN.png;
    when IEDs are looked for, their rates over the whole night (plot_session_ieds), each run on the
    detection of its decision, a white dotted line where each run begins, <session>_bipolar-SS_ied-NN.png.
    The settings in their titles when the decisions share them. The path of the first; None when the
    night has a single run (the figures of its decision are those of the night)."""
    logger = setup_logger('functions - night_summary', log_path)
    if len(run_paths) < 2:
        return None
    stages = read_sleep_stages(run_paths[0][1]['sleep_stages'])
    runs, night_set, notes = [], None, set()
    for run, paths in run_paths:
        run = str(run).zfill(2)
        night_set = last_night_set(paths)
        on_set = {**paths, 'continuous': night_set_stem(paths, night_set)}
        decisions = night_decision_paths(on_set)
        tsv = last_decision_path(decisions)
        tag, description = decision_detection(decisions, tsv) if tsv else (None, None)
        if tsv:
            notes.add(decision_note(_decision_proposal(tsv), on_set))
        rows = stages[stages['run'] == run] if stages is not None else None
        start = None
        if rows is not None and len(rows) and 'datetime' in rows and rows['datetime'].notna().any():
            first = rows.dropna(subset=['datetime']).iloc[0]
            start = pd.to_datetime(first['datetime']) - pd.to_timedelta(float(first['onset']), unit='s')
        runs.append({'run': run, 'table': tsv, 'start': start,
                     'end': float((rows['onset'] + rows['duration']).max()) if rows is not None and len(rows) else None,
                     'ied': decision_detection_paths(log_path, on_set, tag, description, s.detection)})
    stem = _session_stem(run_paths[0][1], night_set)
    note = notes.pop() if len(notes) == 1 else 'the settings of each run: its bad epochs file'
    plot_night_summary(log_path, runs, f'{stem}_bad_epochs-{number}.png', note)
    plot_night_summary_scatter(log_path, runs, f'{stem}_epochs-{number}.png', note)
    if s.proposal.ied_share is not None:     # IEDs looked for: their rates over the whole night
        plot_session_ieds(log_path, runs, f'{stem}_ied-{number}.png', note)
    return f'{stem}_bad_epochs-{number}.png'


def night_ied_stages(log_path, run_paths, number):
    """The figure of the IEDs per minute in each stage over the whole night (plot_ied_stage_rates),
    a night of one run or more: from the last decision of each run (`run_paths` [(run, paths)]), its
    table and the detection it was taken on - read, nothing detected -, the runs added up before
    dividing. Before: every epoch but those rejected for an artefact (rejected, and not proposed for
    their IEDs only: an epoch rejected by eye counts as one), the control of the detector; after: the
    epochs kept, the IEDs left in what is analysed. <session>_bipolar-SS_ied_stages-NN.png, beside the
    decisions, under `number` (that of this run of step06); its path, None when no run has a decision
    taken on IEDs still on disk."""
    logger = setup_logger('functions - night_ied_stages', log_path)
    before = after = None
    shown, described, night_set = [], [], None
    for run, paths in run_paths:
        run = str(run).zfill(2)
        night_set = last_night_set(paths)
        decisions = night_decision_paths({**paths, 'continuous': night_set_stem(paths, night_set)})
        tsv = last_decision_path(decisions)
        if tsv is None:
            continue
        tag, description = decision_detection(decisions, tsv)
        if not (tag or description):                # a decision taken without the IEDs
            continue
        ied = decision_detection_paths(log_path, decisions, tag, description)
        if not (os.path.isfile(ied['detections']) and os.path.isfile(ied['sidecar'])):
            logger.warning(f'run-{run}: the IED detection of {os.path.basename(tsv)} is no longer on disk: '
                           f'left out of the IEDs-per-stage figure')
            continue
        with open(ied['sidecar'], encoding='utf-8') as f:
            sidecar = json.load(f)
        spikes = pd.read_csv(ied['detections'], sep='\t')
        table = pd.read_csv(tsv, sep='\t', keep_default_na=False, na_values=['n/a'])
        channels = sidecar.get('Channels') or list(pd.unique(spikes['channel']))
        bad = table['bad'].astype(bool).to_numpy()
        ied_only = table['reason'].fillna('').astype(str).eq('ied').to_numpy() if 'reason' in table else False
        counted = (ied_stage_counts(spikes, table, channels, keep=~bad | ied_only),
                   ied_stage_counts(spikes, table, channels, keep=~bad))
        if before is None:
            before, after = counted
        else:
            before, after = [(c0.add(c1, fill_value=0).astype(int), m0 + m1)
                             for (c0, m0), (c1, m1) in zip((before, after), counted)]
        shown.append(f"run-{run} {os.path.basename(tsv).rsplit('_bad_epochs-', 1)[-1][:-4]}")
        if sidecar.get('Description') and sidecar['Description'] not in described:
            described.append(sidecar['Description'])
    if before is None:
        logger.info('No decision of this night taken on IEDs still on disk: no figure of the IEDs per stage')
        return None
    path = f'{_session_stem(run_paths[0][1], night_set)}_ied_stages-{number}.png'
    title = f"{'; '.join(described)}\nlast decision of each run: {', '.join(shown)}"
    plot_ied_stage_rates(before, after, title, path)
    rates = before[0].sum(axis=0) / before[1].where(before[1] > 0)
    logger.info('IEDs per minute, all channels, before the epochs rejected for them: '
                + ', '.join(f'{st} {r:.1f} ({m:.0f} min)' for st, r, m in zip(rates.index, rates, before[1]))
                + f'. Figure: {path}')
    return path
