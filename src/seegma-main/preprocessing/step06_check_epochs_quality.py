"""step06: propose and reject the bad epochs, of a task or the 30 s epochs of a night.

An epoch is proposed bad when it is out of bounds on enough channels (cfg.bad_epochs_artefact_share;
the bounds computed on every run of the session, per stage for sleep) or holds IEDs on enough
channels (cfg.bad_epochs_ied_share; the IEDs found by AiED, taken over from step03 when possible).
With cfg.visual_inspection, MNE's viewer opens on the proposal to correct it; otherwise the proposal
is applied. Each decision is numbered and kept: a task gets its clean epochs (*_clean-NN-epo.fif), a
night the table of its decision, its signal staying continuous. For a run already decided, the step
first asks whether to keep the last decision.

    python step06_check_epochs_quality.py [--config cfg.py] [--runs 01,03]
    python step06_check_epochs_quality.py --decisions      # list, view or restore earlier decisions

Guide: docs/preprocessing/README.md, "step06: bad epochs"; method:
docs/preprocessing/technical_details.md. Code: functions/step06.py, functions/epochs_quality.py,
functions/night_quality.py, functions/decisions.py.
"""

import numpy as np
import functions as func
from logger_config import setup_logger

cfg = func.load_config()  # cfg.py, completed (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are
settings = func.Step06Settings.from_cfg(cfg)  # what the step does (functions/step06.py)
if settings.proposal.ied_share is not None:
    func.ied_detector(settings.detection)  # its settings checked before anything is read
kept_decision = func.kept_task_decision if settings.has_task else func.kept_night_decision
judge = func.judge_task_run if settings.has_task else func.judge_night_run
keep = func.keep_task_run if settings.has_task else func.keep_night_run
session_bounds = func.task_session_bounds if settings.has_task else func.night_session_bounds

patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude)
runs = func.Runs('step06', cfg)  # one recording failing does not stop the others
only_runs = func.requested_runs()  # `--runs 01`: those runs only, to try settings on one
if only_runs:
    setup_logger('main - step06').info(f'Runs {only_runs} only (--runs)')

asked = func.requested_decisions()  # `--decisions`, `--review N`, `--restore N`: nothing judged
if asked is not None:
    func.manage_decisions(asked, settings, runs, patients_info, layout, only_runs)
    runs.summary()
    raise SystemExit

for sub in np.unique(patients_info['CHU_ID']):
    for session in func.sessions_of(patients_info, sub):  # each once, even on several rows
        session_runs = list(runs.of_session(patients_info, sub, session))
        session_paths = [func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)[1]
                         for data_file, run in session_runs]
        run_paths = [(str(run).zfill(2), paths) for (_, run), paths in zip(session_runs, session_paths)]
        judged_runs = [(data_file, run) for data_file, run in session_runs
                       if not only_runs or str(run).zfill(2) in only_runs]
        if not judged_runs:
            continue

        # --- first, the decisions kept: asked before anything is computed, a run kept needing nothing
        # of the others. A run failing here is reported and left out
        kept = {}       # {run: the table of its decision kept, None to judge it}
        for data_file, run in judged_runs:
            with runs.recording(sub, session, run, data_file, count=False):
                subject_id, paths, _ = func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)
                logger = runs.start(sub, subject_id, session, run, paths['log6'])
                kept[run] = kept_decision(logger, settings, paths, run)
        judged_runs = [(data_file, run) for data_file, run in judged_runs if run in kept]
        to_judge = [(data_file, run) for data_file, run in judged_runs if kept[run] is None]

        # --- the bounds of the artefacts, on every run of the session (with --runs too), when a run is
        # to be judged: an epoch is judged by the same rule whichever run it falls in. Logged in the log
        # of the first run judged
        bounds = None
        if to_judge:
            with runs.recording(sub, session, count=False):
                first_file, first_run = to_judge[0]
                subject_id, paths, _ = func.get_sub_session_paths(patients_info, sub, session, first_run, first_file,
                                                                  layout)
                runs.resume(paths['log6'])
                bounds = session_bounds(paths['log6'], settings, run_paths)
            if bounds is None:      # failed: already reported, the runs to judge left out
                judged_runs = [(data_file, run) for data_file, run in judged_runs if kept[run] is not None]
        if not judged_runs:
            continue

        decisions = func.session_decisions(settings, run_paths)
        changed = []    # the numbers of the decisions changed in the viewer
        for data_file, run in judged_runs:
            with runs.recording(sub, session, run, data_file):
                subject_id, paths, _ = func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)
                logger = runs.resume(paths['log6'])
                if kept[run] is None:
                    logger.info(f'Bounds of the artefacts: those of {bounds.bounds.scope}', extra={'to_console': False})
                    epochs, proposed, rejected, number = judge(logger, settings, paths, run, session_paths, bounds)
                else:
                    epochs, proposed, rejected, number = keep(logger, settings, paths, run, kept[run], decisions)
                    if number != func.number_of_decision(kept[run]):
                        changed.append(number)
                logger.info(f'{sub}, session {session}, run {run}: {int(rejected.sum())} of {len(rejected)} '
                            f'epochs{"" if settings.has_task else " of 30 s"} rejected (decision {number})')
                runs.track(sub, subject_id, session, run, data_file, func.step06_results, epochs,
                           proposed, rejected, number)

        # --- a night of several runs: the figures of the whole night, the last decision of each run,
        # under the number of this run of the step; none when every decision was kept as it was
        number = bounds.number if bounds is not None else max(changed, key=int, default=None)
        if not settings.has_task and number is not None:
            with runs.recording(sub, session, count=False):
                runs.resume(paths['log6'])     # the log of the last run judged
                if len(run_paths) > 1:
                    func.night_summary(paths['log6'], settings, run_paths, number)
                # a night of one run or more: its IEDs per stage, before and after the epochs rejected
                func.night_ied_stages(paths['log6'], run_paths, number)

runs.summary()
