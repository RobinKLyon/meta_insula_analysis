"""step05_B: a night - its baseline period, then its two passes - and a run of a task
(step05_B_referencing_filtering.py, which says what each does).

    Step05BSettings     what cfg.py says of the step (from_cfg)
    prepare_night       BEFORE anything is computed: the runs of a night, the sleep stages of step05_A
                        and its baseline period - the last wake before sleep, found on those
                        stages ('last_wake'), or the period of the preproc table ('period'); the window to
                        choose it, or to check it (cfg.check_baseline), if any, opens here
    process_night       the bad channels of the night, its set, the disk it needs; the first pass (each
                        band of each run in dB, its sums over the period) and the second (each band
                        minus each baseline); the temporary files removed, done or failed
    epoch_task_run      a run of a task: its events, its montage, its set of epochs, the
                        epochs of the montage and those of each band and normalisation

The montage is bipolar for the sEEG; the ECoG is bipolar or referenced to its common average, per
type (cfg.reference), some contacts left out of the mean (cfg.car_exclude). Its files keep the name
'bipolar'.

Nothing is held whole in memory: the montage and the bands are on disk (seegma.io.ondisk).
"""
import gc
from dataclasses import dataclass, replace
from functools import partial

from ._common import *  # shared imports (os, np, pd, mne, setup_logger, ...)
from ._common import HEADLESS
from seegma.io.ondisk import resolve_n_jobs
from ._cfg_defaults import check_envelope_down_freq, check_freqs
from .epochs import (continuous_tmp, continuous_tmp_path, epochs_set_for, epochs_set_stem, events_fingerprint,
                     file_fingerprint, good_contacts, log_epochs_set, night_disk_needed, output_bytes,
                     pair_baseline_events, read_epoching_events, remove_continuous_tmp, remove_set_files,
                     select_meta_trials, session_bad_channels, write_band_sidecar)
from ._cfg_defaults import NIGHT_PERIODS
from .night_baseline import (FROM_LAST_WAKE, FROM_TABLE, FROM_WINDOW, check_baseline, describe, log_night_set,
                             night_period, night_set_for, night_set_stem, read_marked, register, show_night,
                             table_period, write_continuous_sidecar, write_marked)
from .paths import band_label, get_session_runs, get_sub_session_paths
from .sleep_scoring import (SleepScoringSettings, check_period_stages, epoch_stages, last_wake_period,
                            read_sleep_stages, scoring_set_text, suggest_period)
from .tracking import code_fingerprint, step05_B_results
from .triggers import get_trig_epoch_id
from seegma.sleep.table import night_epochs
from seegma.io.align import block_labels
from seegma.io.ondisk import check_free_space, decimated_info, map_channels, montage_on_disk
from seegma.preprocess.baseline import (BASELINE_DESCRIPTIONS, add_segments_to_night_sums, baseline_window,
                                        check_baseline_modes, night_means, sliding_mean)
from seegma.preprocess.envelope import DB_MODES, band_epochs_by_group, continuous_band_db, downsampling_record
from seegma.preprocess.referencing import montage_channels

__all__ = ['Step05BSettings', 'prepare_night', 'process_night', 'epoch_task_run']


@dataclass(frozen=True)
class Step05BSettings:
    """What cfg.py says of step05_B (docs/preprocessing/settings.md lists each)."""
    channel_naming: str
    line_freq: float
    freqs: list
    filter_order: int
    n_jobs: int                     # cfg.n_jobs, as a number of cores (resolve_n_jobs, when step05_B starts)
    envelope_down_freq: object      # cfg.envelope_down_freq: the rate of the envelopes (None: the signal's)
    reference: dict                 # cfg.reference: how each type of contact is referenced
    car_exclude: list               # cfg.car_exclude: contacts left out of the mean of a common average
    scoring_method: str             # the stages kept (SleepScoringSettings.method)
    automatic_scoring: bool
    scoring_set: object = None      # cfg.sleep_scoring_set: the set of step05_A read (the paths take it
                                    # from the layout, paths.sleep_scoring_paths)
    has_task: bool = False          # a task (its epochs) or a night (its continuous signal)
    # a night
    night_baselines: list = None    # cfg.baseline without a task, checked (_cfg_defaults)
    baseline_dur: float = 120.0     # cfg.baseline_dur: the length of the last wake taken ('last_wake')
    search_sec: float = 600.0       # cfg.baseline_last_wake_search_sec: the wake it is looked for in
    start_night: object = None      # cfg.start_night: the time of day the onset of sleep is looked for from
    min_sleep: float = 3600.0       # cfg.sleep_onset_min_sec: the stretch of sleep the onset must start
    max_wake: float = 120.0         # cfg.sleep_onset_max_wake_sec: its longest interruption
    check_baseline: object = False  # cfg.check_baseline: the period of each night opened to check it
                                    # (True), and nothing computed ('only')
    sleep_stages_display: object = False
    crop_display_chans: list = None
    preproc_table: str = ''
    # a task
    has_sleep: bool = False
    trig_epochs: list = None
    original_mapping: dict = None
    stim_chans: dict = None
    events_tsv: dict = None
    trials_meta: str = None
    epoch_interval: tuple = None
    baseline: object = None
    baseline_trig: str = None
    baseline_mode: object = None
    baseline_min: float = None
    baseline_leak: float = None
    min_inter_bloc: float = None

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of step05_B of the configuration a step loaded (func.load_config)."""
        common = dict(channel_naming=cfg.channel_naming, line_freq=cfg.line_freq, freqs=cfg.freqs,
                      filter_order=cfg.filter_order, n_jobs=resolve_n_jobs(cfg.n_jobs, 'cfg.n_jobs'),
                      envelope_down_freq=cfg.envelope_down_freq,
                      reference=cfg.reference, car_exclude=list(cfg.car_exclude),
                      scoring_method=SleepScoringSettings.from_cfg(cfg).method,
                      automatic_scoring=cfg.automatic_scoring, scoring_set=cfg.sleep_scoring_set,
                      has_task=cfg.has_task)
        if not cfg.has_task:
            return cls(**common, night_baselines=cfg.night_baselines, baseline_dur=float(cfg.baseline_dur),
                       search_sec=float(cfg.baseline_last_wake_search_sec), start_night=cfg.start_night,
                       min_sleep=float(cfg.sleep_onset_min_sec), max_wake=float(cfg.sleep_onset_max_wake_sec),
                       check_baseline=cfg.check_baseline,
                       sleep_stages_display=cfg.sleep_stages_display,
                       crop_display_chans=cfg.crop_display_chans, preproc_table=cfg.preproc_table)
        if not hasattr(cfg, 'baseline'):
            raise AttributeError('cfg.baseline is missing: step05_B needs the trial baseline of a task, '
                                 '(start, end) in s around the events. Add it to cfg.py '
                                 '(docs/preprocessing/settings.md).')
        return cls(**common, has_sleep=cfg.has_sleep, trig_epochs=cfg.trig_epochs,
                   original_mapping=cfg.original_mapping, stim_chans=cfg.stim_chans, events_tsv=cfg.events_tsv,
                   trials_meta=cfg.trials_meta, epoch_interval=cfg.epoch_interval, baseline=cfg.baseline,
                   baseline_trig=cfg.baseline_trig, baseline_mode=cfg.baseline_mode,
                   baseline_min=cfg.baseline_min, baseline_leak=cfg.baseline_leak,
                   min_inter_bloc=cfg.min_inter_bloc)


def describe_montage(logger, s, contacts):
    """The Montage of the good `contacts` of a run (an mne Raw) as cfg.reference and cfg.car_exclude
    ask for it (seegma.preprocess.referencing.montage_channels), said in the log: the reference of
    each type, and for a common average the contacts it is taken over and those left out of the mean -
    a decision that changes every number computed from the type."""
    montage = montage_channels(contacts.ch_names, contacts.get_channel_types(), s.channel_naming,
                               s.reference, s.car_exclude)
    logger.info('Montage: ' + (', '.join(f'{kind} {mode}' for kind, mode in montage.modes.items()) or 'none')
                + f' ({len(montage.channels)} channels, cfg.reference = {s.reference})')
    for kind, mean_of in montage.means.items():
        logger.info(f'Common average of the {kind}: the mean of {len(mean_of)} contacts, cfg.car_exclude '
                    f'leaves out of it {montage.left_out[kind] or "none"} (kept as channels, referenced '
                    f'to the mean of the others)')
    wanted = set(s.car_exclude)
    used = {ch for left in montage.left_out.values() for ch in left}
    if wanted - used:
        logger.info(f'cfg.car_exclude names {sorted(wanted - used)}, not a good contact of a common-average '
                    f'type in this recording (bad, absent, or bipolar): nothing left out for them')
    return montage


# ======================================================================
# A night
# ======================================================================

def prepare_night(runs, s, patients_info, layout, sub, session):
    """(night, pieces, stages, source) of a session without a task, before anything is computed: its
    runs [(data_file, run, subject_id, paths)], their logs begun; the pieces [(run, start, end)] of its
    baseline period (night_baseline_period; () when cfg.baseline names no period); the sleep stages
    of step05_A, None when it did not run - shown where the period is chosen and the period checked
    against them, not written in the signals (step06 reads them in the table of step05_A); where the
    period comes from, as the baselines file writes it ('' without a period)."""
    session_runs = get_session_runs(patients_info, sub, session, layout)
    night = [(data_file, run, *get_sub_session_paths(patients_info, sub, session, run, data_file, layout)[:2])
             for data_file, run in session_runs]
    for data_file, run, subject_id, paths in night:
        runs.start(sub, subject_id, session, run, paths['log5b'])
    first = night[0][3]
    stages = read_sleep_stages(first['sleep_stages'], s.scoring_method)
    if stages is None:
        runs.resume(first['log5b']).info(f"No sleep scoring of this night ({first['sleep_stages']}): "
                                         f'run step05_A to see the stages and check the baseline')
    else:
        runs.resume(first['log5b']).info(f"Sleep stages of step05_A ({scoring_set_text(first)}), to check the "
                                         f"baseline period: those of '{s.scoring_method}' "
                                         + ('(cfg.sleep_scoring_method)' if s.automatic_scoring else
                                            '(cfg.automatic_scoring = False)'))
    pieces, source = (), ''
    if any(spec in NIGHT_PERIODS for spec in s.night_baselines):
        rows = patients_info[(patients_info['CHU_ID'] == sub) & (patients_info['session'] == session)]
        pieces, source = night_baseline_period(runs.resume(first['log5b']), s, night, session_runs, rows, stages)
        if stages is not None:
            check_period_stages(first['log5b'], stages, pieces)
    return night, pieces, stages, source


def night_baseline_period(logger, s, night, session_runs, rows, stages):
    """(pieces, source): the baseline period of a night (`night` as prepare_night lists it, `rows` of
    the preproc table), and where it comes from, as the baselines file writes it:

        'last_wake'     the most stable s.baseline_dur of the s.search_sec of wake before the first
                        epoch of sleep (of the night proper, the column 'night' of the table:
                        cfg.sleep_night_runs of step05_A), found here in the stages and the stability of the sEEG of
                        step05_A (sleep_scoring.last_wake_period; ValueError without one, or without
                        the stages) - the baseline column of the preproc table not read
        'period'        the baseline column of the preproc table (night_period: ValueError without
                        it, after the window to choose it, with s.sleep_stages_display - the period
                        suggested quoted and shaded there, the most stable s.baseline_dur of wake of
                        the night: sleep_scoring.suggest_period)

    A period marked in the window of cfg.check_baseline before (night_baseline.read_marked) is taken
    instead, its source 'window (<the period it replaces>)'. With s.check_baseline and a screen, the
    period is opened first (night_baseline.check_baseline): an annotation 'baseline' drawn there
    is taken - and kept for the next runs -, none deleting the one kept."""
    first = night[0][3]
    registry = first['baselines_session']
    marked = read_marked(registry)
    last_wake = None
    if 'last_wake' in s.night_baselines:
        if stages is None:
            raise ValueError("cfg.baseline = 'last_wake' finds the baseline in the last wake before sleep, "
                             "on the sleep stages of step05_A, and this night has none: run step05_A first")
        proper = night_epochs(stages)
        if not proper.all():
            logger.info(f"The first epoch of sleep is looked for in the night proper of step05_A "
                        f"(cfg.sleep_night_runs): runs {sorted(stages.loc[proper, 'run'].unique())}")
        if stages['run'].nunique() > 1 and ('datetime' not in stages or stages['datetime'].isna().any()):
            logger.warning('A run of the night has no measurement date: the runs are joined end to end, gaps '
                           'ignored, to find the last wake before sleep, so the search window '
                           '(cfg.baseline_last_wake_search_sec) may span more clock time than its length')
        last_wake = last_wake_period(stages, s.scoring_method, s.baseline_dur, s.search_sec, s.start_night,
                                     s.min_sleep, s.max_wake)
        if s.start_night is not None and last_wake['night_start'] is None:
            logger.warning(f'cfg.start_night = {s.start_night!r} not read: an epoch of the night has no datetime '
                           f'(a run without a measurement date) - the onset of sleep looked for from its start')
        # the stages it was found on, in its source: the baselines file, the sidecar and the tracking
        # table then say it, the scoring method being step06's setting and not step05_B's
        auto, origin = ((last_wake['run'], last_wake['start'], last_wake['end']),), f'{FROM_LAST_WAKE} ({s.scoring_method})'
        onset = last_wake['onset']
        stability = ('' if last_wake['mean_stability'] is None else
                     f", mean stability {last_wake['mean_stability']:.3g}")
        logger.info(f"Baseline of the night (cfg.baseline = 'last_wake', '{s.scoring_method}'): "
                    f"{describe('period', auto)}, the most stable {s.baseline_dur:g} s of wake{stability} in the "
                    f"{s.search_sec:g} s before the first epoch of sleep ({onset['stage']} at {onset['start']:g} s "
                    f"in run {onset['run']}{'' if onset['time'] is None else ', ' + str(onset['time'])}"
                    f"{'' if proper.all() else ', in the night proper'}: the first of {s.min_sleep:g} s of sleep, "
                    f"no interruption of over {s.max_wake:g} s of wake"
                    f"{'' if last_wake['night_start'] is None else ', from ' + str(last_wake['night_start'])})")
        if last_wake['n_doubtful']:
            logger.warning(f"In the baseline of the night, {last_wake['n_doubtful']} epoch(s) wake by SleepSEEG "
                           f"alone, YASA's scalp EEG an artefact there - check it (cfg.check_baseline)")
        if table_period(rows, session_runs):
            logger.info("The baseline column of the preproc table is not read with cfg.baseline = 'last_wake'")
    else:
        auto, origin = table_period(rows, session_runs), FROM_TABLE
        if not auto and not marked:
            suggested = (suggest_period(first['log5b'], stages, s.scoring_method, s.baseline_dur)
                         if stages is not None else '')
            auto = night_period(
                first['log5b'], rows, session_runs, registry, s.sleep_stages_display, HEADLESS,
                lambda: show_night(first['log5b'], [(run, paths['ieeg']) for _, run, _, paths in night],
                                   s.crop_display_chans, stages, s.sleep_stages_display, s.preproc_table,
                                   suggested),
                suggested)
    replaced = (f"{f'last_wake ({s.scoring_method})' if last_wake else 'preproc table'}: "
                f"{describe('period', auto) if auto else 'none'}")
    pieces, source = (marked, f'{FROM_WINDOW} ({replaced})') if marked else (tuple(auto), origin)
    if marked:
        logger.info(f"Baseline of the night: the period marked in a window before, {describe('period', marked)}, "
                    f"taken instead of the {replaced} (delete its annotation in the window of "
                    f"cfg.check_baseline to go back to it)")
    if s.check_baseline:
        if HEADLESS:
            logger.warning('cfg.check_baseline: no screen, the baseline period is not opened to check it')
        else:
            drawn = check_baseline(first['log5b'], [(run, paths['ieeg']) for _, run, _, paths in night],
                                   pieces, tuple(auto), last_wake, stages, source)
            if drawn:
                pieces, source = drawn, f'{FROM_WINDOW} ({replaced})'
                write_marked(first['log5b'], registry, drawn, replaced)
                logger.info(f"Baseline of the night: the period marked in the window, {describe('period', drawn)}")
            elif marked:
                write_marked(first['log5b'], registry, (), replaced)
                pieces, source = tuple(auto), origin
                if not pieces:
                    raise ValueError("No baseline period for this night: the one marked in the window is "
                                     "deleted, and the preproc table gives none")
            else:
                logger.info('Baseline of the night checked: kept as it is')
    return pieces, source


def process_night(runs, s, sub, session, night, pieces, source=FROM_TABLE):
    """The signals of a night (prepare_night): its runs share the bad channels and the baselines, so
    they are processed - and, if one fails, given up - together. Each run tracked once written.
    `source`: where the period `pieces` comes from (prepare_night), in the baselines file and the
    sidecars. 'last_wake' and 'period' are the same reference from here on: the mean over `pieces`."""
    first = night[0][3]
    s = replace(s, night_baselines=['period' if spec in NIGHT_PERIODS else spec for spec in s.night_baselines])
    numbers = {spec: register(first['log5b'], first['baselines_session'], spec, pieces, source)
               for spec in s.night_baselines}
    described = [f'{numbers[spec]}: {describe(spec, pieces)}' + (f' ({source})' if spec == 'period' else '')
                 for spec in s.night_baselines]
    runs.resume(first['log5b']).info(f"Baselines of the night ({first['baselines_session']}): {described}")
    # --- the bad channels: those of every run, left out of the whole night
    night_paths = [paths for *_, paths in night]
    bads = session_bad_channels(first['log5b'], night_paths, first['bad_channels_session'])
    for paths in night_paths[1:]:
        runs.resume(paths['log5b']).info(f"Left out for the whole night (bad in at least one run, "
                                         f"see {paths['bad_channels_session']}): {bads}")
    # --- the disk the night needs, checked before hours of computing: each band of each run
    # is kept on disk from the first pass to the second (the mean of the night needs them all)
    contacts = [good_contacts(paths['log5b'], paths, bads) for paths in night_paths]
    montage = describe_montage(runs.resume(first['log5b']), s, contacts[0])
    bands = check_freqs(first['log5b'], s.freqs, contacts[0].info['sfreq'])
    decim = check_envelope_down_freq(first['log5b'], s.envelope_down_freq, contacts[0].info['sfreq'], bands)
    for paths in night_paths:
        remove_continuous_tmp(paths['log5b'], paths)   # left by a run of the step stopped
    # --- the set of the night: every setting its signals depend on, with the code and the
    # input of each run - the set made with all the same is written again (this band or
    # baseline added to it), any other change gives a new set beside the others
    set_settings = {
        'code': code_fingerprint(),
        'input': {run: file_fingerprint(paths['ieeg'].fpath) for _, run, _, paths in night},
        'channel_naming': s.channel_naming, 'line_freq': s.line_freq,
        'channels_excluded': list(bads), 'filter_order': s.filter_order,
        'reference': montage.modes, 'car_left_out': montage.left_out,
        'envelope_down_freq': s.envelope_down_freq}
    set_number, same = night_set_for(first['log5b'], night_paths, set_settings, bands)
    stems = {run: night_set_stem(paths, set_number) for _, run, _, paths in night}
    runs.resume(first['log5b']).info(f"Set {set_number} of the night: "
                                     f"{os.path.basename(stems[night[0][1]])}_*raw.fif")
    outputs = [f"{stems[run]}_raw*.fif" for _, run, _, _ in night] + \
              [f"{stems[run]}_{band_label(b)}_db-baseline{numbers[spec]}_raw*.fif"
               for _, run, _, _ in night for b in bands for spec in s.night_baselines]
    check_free_space(os.path.dirname(first['continuous']),
                     night_disk_needed([len(r.ch_names) * r.n_times * 4 for r in contacts],
                                       len(bands), len(s.night_baselines), decim)
                     - output_bytes(outputs),
                     f'Session {session} ({len(night)} run(s), {len(bands)} band(s), '
                     f'{len(s.night_baselines)} baseline(s))')
    try:
        sums, night_bands = _first_pass(runs, s, sub, session, night, contacts, pieces, bands, stems, decim)
        _second_pass(runs, s, sub, session, night, pieces, bands, stems, numbers, night_bands, night_means(sums),
                     partial(step05_B_results, night_baselines=described, night_set=set_number, montage=montage), bads,
                     decim, source)
        # --- what the set was made with, once every run is written
        log_night_set(first['log5b'], night_paths, set_number, set_settings, bands)
    except BaseException:
        if not same:    # a new set half written: removed, never taken for the last one
            remove_set_files(first['log5b'], list(stems.values()))
        raise
    finally:
        # the temporary files, done or failed: a night stopped leaves nothing behind
        for paths in night_paths:
            remove_continuous_tmp(paths['log5b'], paths)
    runs.resume(night[-1][3]['log5b']).info(f'Session {session} processed')


def _first_pass(runs, s, sub, session, night, contacts, pieces, bands, stems, decim):
    """Run by run: the same channels all night; each band filtered ONCE, in dB, down-sampled (one
    sample in `decim`, cfg.envelope_down_freq), kept on disk not yet normalised, and its sum per
    channel over the baseline period added up. Nothing is held whole: the signal is on disk, and a
    group of channels is read at a time (seegma.io.ondisk). Returns the sums and {(run, band label):
    band on disk}. The baseline period is the same samples at either rate: the anti-alias filter keeps
    the mean of the envelope, which is all the reference takes of it."""
    sums, night_bands = {}, {}
    for (data_file, run, subject_id, paths), raw in zip(night, contacts):
        logger = runs.resume(paths['log5b'])
        bipolar = montage_on_disk(raw, s.channel_naming, s.line_freq, continuous_tmp_path(paths, 'bipolar'),
                                  n_jobs=s.n_jobs, reference=s.reference, car_exclude=s.car_exclude)
        sfreq = bipolar.info['sfreq']
        path = f"{stems[run]}_raw.fif"
        bipolar.save(path, overwrite=True, verbose='error')
        logger.info(f'Signal of the montage saved: {path}')
        # the pieces of the baseline period in this run, in samples
        segments = [(int(round(start * sfreq)), int(round(end * sfreq)))
                    for piece_run, start, end in pieces if piece_run == run]
        beyond = [(a / sfreq, b / sfreq) for a, b in segments if b > bipolar.n_times]
        if beyond:
            raise ValueError(f'Baseline period {beyond} s beyond the end of run {run} '
                             f'({bipolar.n_times / sfreq:.1f} s): times are counted from the '
                             f'start of the run as in the BIDS dataset (after the crop of step01)')
        band_segments = [(int(round(start * sfreq / decim)), int(round(end * sfreq / decim)))
                         for piece_run, start, end in pieces if piece_run == run]
        for k, sub_bands in enumerate(bands, 1):
            label = band_label(sub_bands)
            logger.info(f'Band {k}/{len(bands)}: {sub_bands} Hz')
            band = map_channels(bipolar, lambda x, _names, sb=sub_bands: continuous_band_db(
                                    x, sfreq, sb, order=s.filter_order, decim=decim),
                                continuous_tmp_path(paths, label), n_jobs=s.n_jobs, what=f'Band {k}/{len(bands)}',
                                decim=decim)
            if band_segments:
                add_segments_to_night_sums(sums, label, band, band_segments)
            night_bands[(run, label)] = band
        bipolar.delete()
        logger.info(f'{sub}, session {session}, run {run}: bands computed, waiting for the whole night')
    return sums, night_bands


def _second_pass(runs, s, sub, session, night, pieces, bands, stems, numbers, night_bands, means, results, bads,
                 decim, source=FROM_TABLE):
    """Run by run: each band minus each baseline, per channel. The sliding ones first, each to a file
    of its own; the period last, subtracted in place from the band, no longer needed after it."""
    for data_file, run, subject_id, paths in night:
        logger = runs.resume(paths['log5b'])
        for sub_bands in bands:
            label = band_label(sub_bands)
            band = night_bands.pop((run, label))
            for spec in sorted(s.night_baselines, key=lambda spec: spec == 'period'):
                if spec == 'period':
                    offsets = means[label]
                    out = map_channels(band, lambda x, names: x - offsets.reindex(names).to_numpy(
                        np.float64)[:, None], n_jobs=s.n_jobs)
                    reference = (f'its mean over the baseline period ({describe(spec, pieces)}), '
                                 f'per channel (0 = level of that period)')
                else:
                    width = max(1, int(round(spec[1] * band.info['sfreq'])))
                    out = map_channels(band, lambda x, _names: x - sliding_mean(x, width),
                                       continuous_tmp_path(paths, f'{label}_sliding'), n_jobs=s.n_jobs)
                    reference = f'its mean over {spec[1]:g} s centred on each sample, per channel'
                out.info['description'] = (
                    f'Hilbert envelope of {sub_bands} Hz (mean of the sub-bands), each sub-band in '
                    f'dB (20 log10) minus {reference}; baseline {numbers[spec]}; continuous; '
                    f'Butterworth order {s.filter_order}, zero phase'
                    + (f'; down-sampled to {out.info["sfreq"]:g} Hz '
                       f'(anti-aliased, in dB)' if decim > 1 else ''))
                path = f"{stems[run]}_{label}_db-baseline{numbers[spec]}_raw.fif"
                out.save(path, overwrite=True, verbose='error')
                write_continuous_sidecar(path, sub_bands, numbers[spec], spec, pieces, s.filter_order,
                                         out.info['sfreq'],
                                         downsampling_record(out.info['sfreq'] * decim, decim), source)
                if out is not band:
                    out.delete()
                logger.info(f'{label} envelope (dB, baseline {numbers[spec]}) saved: {path}')
            band.delete()
        logger.info(f'{sub}, session {session}, run {run} processed')
        runs.track(sub, subject_id, session, run, data_file, results, bads, [band_label(b) for b in bands])


# ======================================================================
# A run of a task
# ======================================================================

def epoch_task_run(logger, s, paths, run, data_file, bads):
    """The set of epochs of one run of a task (the module docstring of the script says what it
    holds). Returns what runs.track needs after the run's identifiers."""
    log = paths['log5b']
    # --- the events and their behaviour, from events.tsv (step02 decided them, step04 wrote them)
    events_id = get_trig_epoch_id(log, s.trig_epochs, s.original_mapping, s.stim_chans)
    events_df, metadata = read_epoching_events(log, paths, events_id, s.events_tsv)
    events_df, metadata = select_meta_trials(log, events_df, metadata, s.trials_meta)
    # --- a task recorded during sleep: the stages of step05_A, needed before anything is computed
    sleep_table = None
    if s.has_sleep:
        sleep_table = read_sleep_stages(paths['sleep_stages'])
        if sleep_table is None:
            raise FileNotFoundError(f"{paths['sleep_stages']} not found: cfg.sleep_task = True, so "
                                    f"run step05_A on this session before step05_B.")
        logger.info(f'Sleep stages of step05_A: {scoring_set_text(paths)}')
    # --- with cfg.baseline_trig, the event of each trial its baseline is taken around
    baseline_trig = s.baseline_trig
    n_no_baseline = None
    if baseline_trig:
        n_events = len(events_df)
        events_df, metadata, baseline_samples = pair_baseline_events(log, paths, events_df, metadata, baseline_trig)
        n_no_baseline = n_events - len(events_df)

    # --- the good sEEG contacts of the BIDS dataset, notched, in a bipolar montage: on disk,
    # in a temporary file beside the outputs (seegma.io.ondisk), never held whole - removed
    # once the run is done or failed
    contacts = good_contacts(log, paths, bads)
    with continuous_tmp(log, paths):
        check_free_space(os.path.dirname(paths['continuous']), len(contacts.ch_names) * contacts.n_times * 4,
                         f'The bipolar signal of run {run}')
        montage = describe_montage(logger, s, contacts)
        raw = montage_on_disk(contacts, s.channel_naming, s.line_freq, continuous_tmp_path(paths, 'bipolar'),
                              n_jobs=s.n_jobs, reference=s.reference, car_exclude=s.car_exclude)
        sfreq = raw.info['sfreq']
        bands = check_freqs(log, s.freqs, sfreq)
        decim = check_envelope_down_freq(log, s.envelope_down_freq, sfreq, bands)
        modes = check_baseline_modes(s.baseline_mode)

        # --- the events with a complete epoch inside the recording; the others are left out of
        # every file, so that all of them hold the same trials as their metadata
        tmin, tmax = s.epoch_interval
        onsets = events_df['sample'].to_numpy(int)
        kept = (onsets + int(round(tmin * sfreq)) >= 0) & (onsets + int(round(tmax * sfreq)) < raw.n_times)
        if baseline_trig:
            # its end is resolved per band, always before the event when it is None
            start, end = s.baseline[0], (s.baseline[1] if s.baseline[1] is not None else 0)
            kept &= (baseline_samples + int(round(start * sfreq)) >= 0) & \
                    (baseline_samples + int(round(end * sfreq)) < raw.n_times)
        if not kept.all():
            logger.warning(f'{int((~kept).sum())} event(s) too close to an end of the recording '
                           f'for a complete {s.epoch_interval} s epoch'
                           + (f' or {s.baseline} s baseline around {baseline_trig}' if baseline_trig else '')
                           + ': left out')
        baseline_onsets = baseline_samples[kept] if baseline_trig else None
        events_df = events_df[kept].reset_index(drop=True)
        metadata = metadata[kept].reset_index(drop=True)
        if events_df.empty:
            raise ValueError(f'No event of {s.trig_epochs} to epoch in {data_file}')
        # --- the stage of each epoch, of every method step05_A scored: at the trigger. Which
        # one step06 judges by is its own choice (cfg.sleep_scoring_method), so that a change
        # of method asks for no new epochs
        stage_counts = None
        if sleep_table is not None:
            columns = epoch_stages(sleep_table, run, events_df['sample'].to_numpy(float) / sfreq)
            if not columns:
                raise ValueError(f"{paths['sleep_stages']} holds no stage for any method: run step05_A again")
            for column, stages in columns.items():
                metadata[column] = stages
            first_column = next(iter(columns))
            counts = pd.Series(columns[first_column]).fillna('n/a').value_counts()
            stage_counts = [f'{stage} {n}' for stage, n in counts.items()]
            logger.info(f"Stage of each of the {len(metadata)} epochs at its trigger, in the metadata: "
                        f"{list(columns)}; {first_column}: {stage_counts}")
        events_id = {name: int(code) for code, name in
                     events_df[['value', 'trial_type']].drop_duplicates().itertuples(index=False)}
        events = np.column_stack([events_df['sample'].to_numpy(int), np.zeros(len(events_df), int),
                                  events_df['value'].to_numpy(int)])
        logger.info(f'Epoching {len(events)} events {events_id}, {s.epoch_interval} s')

        # --- the baseline of each band, as resolved (also for the tracking table): around
        # another event than the one epoched, it need not lie in the epoch. Its end where the leak
        # of the filters - the anti-alias one of the down-sampling with them - falls below baseline_leak
        baselines = {band_label(sub_bands): baseline_window(sub_bands, sfreq, s.baseline,
                                                            None if baseline_trig else s.epoch_interval,
                                                            s.baseline_min, s.filter_order, s.baseline_leak,
                                                            decim=decim)
                     for sub_bands in bands}
        # --- every setting the files depend on, defaults and constants included, with the
        # code and the input: the set made with all the same is written again, any other
        # change gives a new set, numbered - the other sets on disk stay as they are
        set_settings = {
            'code': code_fingerprint(), 'input': file_fingerprint(paths['ieeg'].fpath),
            'channel_naming': s.channel_naming, 'line_freq': s.line_freq,
            'channels_excluded': list(bads), 'reference': montage.modes, 'car_left_out': montage.left_out,
            'trig_epochs': s.trig_epochs, 'events': events_id,
            'events_hash': events_fingerprint(events, metadata), 'n_epochs': len(events),
            'trials_meta': s.trials_meta, 'epoch_interval': tuple(s.epoch_interval),
            'freqs': bands, 'baseline': s.baseline, 'baseline_trig': baseline_trig,
            'baseline_min': s.baseline_min, 'baseline_leak': s.baseline_leak,
            'baselines': {label: tuple(window) for label, window in baselines.items()},
            'baseline_mode': modes,
            'min_inter_bloc': s.min_inter_bloc if 'db_block' in modes else None,
            'filter_order': s.filter_order, 'envelope_down_freq': s.envelope_down_freq}
        if sleep_table is not None:
            # the scoring the stages come from: another table is another set; the method
            # step06 judges by is not here (it reads its column in the metadata)
            set_settings['sleep_stages_input'] = file_fingerprint(paths['sleep_stages'])
            set_settings['sleep_stages_methods'] = list(columns)
        number, same = epochs_set_for(log, paths, set_settings)
        stem = epochs_set_stem(paths, number)
        logger.info(f'Set {number} of epochs: {os.path.basename(stem)}_*-epo.fif', extra={'to_console': False})

        try:
            # --- the bipolar signal itself. reject_by_annotation=False: mne would otherwise drop
            # the epochs overlapping a BAD_ annotation from this file only, while the band files
            # below keep every event - and step06 needs the same epochs in all of them
            epochs_raw = mne.Epochs(raw, events, event_id=events_id, tmin=tmin, tmax=tmax, baseline=None,
                                    metadata=metadata, preload=True, reject_by_annotation=False, verbose='error')
            if len(epochs_raw) != len(events):
                raise ValueError(f'{len(epochs_raw)} bipolar epochs for {len(events)} events: '
                                 f'mne dropped {epochs_raw.drop_log_stats():.0f} % of them')
            path = f"{stem}_raw-epo.fif"
            epochs_raw.save(path, overwrite=True, verbose='error')
            logger.info(f'Epochs of the montage saved: {path}')
            del epochs_raw

            # --- each band of cfg.freqs, separately, once per normalisation of cfg.baseline_mode, at
            # cfg.envelope_down_freq: the envelope low-passed on the continuous signal, each epoch the
            # samples a whole number of `decim` from its event (time zero on it). Their events keep the
            # samples of the montage, as mne's own decimation does
            blocks = block_labels(events_df['onset'].to_numpy(float), s.min_inter_bloc)    # what 'db_block' takes its reference over
            band_info = decimated_info(raw.info, decim)
            for sub_bands in bands:
                baseline = baselines[band_label(sub_bands)]
                by_mode, times = band_epochs_by_group(raw, onsets[kept], sub_bands, modes, baseline, tmin, tmax,
                                                      order=s.filter_order, block_ids=blocks,
                                                      baseline_onsets=baseline_onsets, decim=decim)
                for mode, band in by_mode.items():
                    epochs_band = mne.EpochsArray(band, band_info, events=events, tmin=times[0], event_id=events_id,
                                                  metadata=metadata, verbose='error')
                    epochs_band.info['description'] = (
                        f'Hilbert envelope of {sub_bands} Hz (mean of the sub-bands), each sub-band '
                        f'{BASELINE_DESCRIPTIONS[mode]}; baseline {baseline} s'
                        + (f' relative to {baseline_trig}, trial by trial' if baseline_trig else '')
                        + f'; Butterworth order {s.filter_order}, zero phase'
                        + (f'; each sub-band envelope down-sampled to {band_info["sfreq"]:g} Hz '
                           f'(anti-aliased, ' + ('in dB' if mode in DB_MODES else 'as an amplitude')
                           + ') before its normalisation' if decim > 1 else ''))
                    path = f"{stem}_{band_label(sub_bands)}_{mode}-epo.fif"
                    epochs_band.save(path, overwrite=True, verbose='error')
                    write_band_sidecar(path, sub_bands, mode, baseline, s.filter_order, band_info['sfreq'],
                                       baseline_trig, downsampling_record(sfreq, decim))
                    logger.info(f'{band_label(sub_bands)} epochs ({mode}) saved: {path}')
                del by_mode, band, epochs_band
                gc.collect()
        except BaseException:
            if not same:    # a new set half written: removed, never taken for the last one
                remove_set_files(log, [stem])
            raise
    # --- what the set was made with, once every file is written
    log_epochs_set(log, paths, number, set_settings)
    return (partial(step05_B_results, epochs_set=number, stages=stage_counts, montage=montage), bads, list(baselines),
            len(events), events_id, baselines, int((~kept).sum()), n_no_baseline)
