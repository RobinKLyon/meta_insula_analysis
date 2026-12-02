"""step05_A: the sleep stage of every 30 s epoch of a night, by SleepSEEG (sEEG) and YASA (scalp EEG).

Reads the BIDS dataset of step04 and scores each session as one night, its runs together (with
cfg.sleep_task, its awake runs too), without the channels bad in any run. SleepSEEG scores the bipolar
sEEG, its features normalised over the night (or over cfg.sleep_night_runs); YASA scores the scalp EEG
of cfg.yasa_eeg, with the EOG and EMG of cfg.yasa_eog and cfg.yasa_emg; an expert's scoring is read
from cfg.sleep_expert_file. The stage of every method is written (stage_both, stage_sleepseeg,
stage_yasa, stage_expert), in derivatives/sleep_scoring/; step05_B and step06 use that of
cfg.sleep_scoring_method, so changing it does not need this step again.

Each run writes a numbered set, <session>-NN_sleepstages.tsv and its figures <session>-NN_*: the same
settings write their set again, any other change a new one, the earlier sets kept. step05_B and step06
read cfg.sleep_scoring_set (None: the last). SleepSEEG is taken from an earlier set scored with the same
settings rather than scored again (cfg.sleepseeg_set): only YASA then reads the night again.

    python step05_A_score_sleep_stages.py [--config cfg.py]

Guide: docs/preprocessing/README.md, "step05_A: sleep stages"; method:
docs/preprocessing/technical_details.md. Code: functions/sleep_scoring.py.
"""

import numpy as np
import functions as func
from logger_config import setup_logger

cfg = func.load_config()  # load cfg.py, completed with the defaults and checked (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are
s = func.Step05ASettings.from_cfg(cfg)  # the settings of step05_A (functions/sleep_scoring.py)
settings = s.scoring  # how the night is scored
if not s.has_sleep:
    setup_logger('main - step05_A').warning(
        'This recording has a task and cfg.sleep_task is False: the sleep stages are written, but no step '
        'reads them. Set cfg.sleep_task = True if it is recorded during sleep.')

patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude)  # subjects / sessions to process
func.warn_unmatched_night_runs(cfg)  # a night of cfg.sleep_night_runs the table has not: said, not read
runs = func.Runs('step05_A', cfg)  # one night failing does not stop the others

# Iteration across subjects
for sub in np.unique(patients_info['CHU_ID']):
    # Iteration across sessions: one session = one night
    for session in func.sessions_of(patients_info, sub):
        # a night: its runs are scored together - and, if one fails, given up together
        with runs.recording(sub, session):
            night = []  # (data_file, run, subject_id, paths) of each run of the night
            # The runs of the night, in the order of time: the log of each one started
            for data_file, run in func.get_session_runs(patients_info, sub, session, layout):
                subject_id, paths, _ = func.get_sub_session_paths(patients_info, sub, session, run,
                                                                  data_file, layout)
                runs.start(sub, subject_id, session, run, paths['log5a'])  # log of this run
                night.append((data_file, run, subject_id, paths))
            first = night[0][3]  # the paths of the first run: the night is logged and written there
            logger = runs.resume(first['log5a'])
            # The channels bad in at least one run, left out of all: the night keeps the same channels
            bads = func.session_bad_channels(first['log5a'], [paths for *_, paths in night])
            age, male = func.patient_metadata(patients_info, sub)  # for YASA (preproc table)
            if settings.automatic:
                logger.info(f'Scoring the night of {sub}, session {session}: {len(night)} run(s), every '
                            f"method, epochs from '{settings.epoch_start}', YASA on EEG {list(settings.eeg) or 'none'} (EOG "
                            f"{'yes' if settings.eog else 'no'}, EMG {list(settings.emg) or 'none'}); age "
                            f'{age}, male {male}')
            else:
                logger.info(f"The night of {sub}, session {session}: {len(night)} run(s), the expert's scoring "
                            f"only (cfg.automatic_scoring = False), on its own epochs")
            expert = func.load_expert(first['log5a'], settings, sub, session)  # None without cfg.sleep_expert_file
            # The set written: that of the same settings, else a new one; SleepSEEG of an earlier set, if any
            scoring = func.scoring_set_for(first['log5a'], first, [(run, paths) for _, run, _, paths in night],
                                           bads, settings, age, male, sub, session)
            logger.info(f"Set {scoring.number} of the sleep stages"
                        + (' (the same settings: written again)' if scoring.same else '')
                        + f": {scoring.paths['sleep_stages']}")
            # The stages of every 30 s epoch of the night, by every method (SleepSEEG, YASA, both, expert);
            # used: the channels and methods used
            table, used = func.score_session(first['log5a'], [(run, paths) for _, run, _, paths in night],
                                             bads, settings, age, male, expert,
                                             night_runs=settings.night_runs_of(sub, session),
                                             sleepseeg=scoring.sleepseeg)
            title = f"sub-{night[0][2]} ses-{str(int(session)).zfill(2)} set {scoring.number}"  # of the figures
            # The table, its sidecar, the figures and the row of the set written; summary: for the tracking table
            summary = func.write_scoring_set(first['log5a'], scoring, table, used, settings, title)
            # Each run of the night: its log completed, its line added to the tracking table
            for data_file, run, subject_id, paths in night:
                logger = runs.resume(paths['log5a'])
                if paths is not first:  # the scoring is logged in the log of the first run only
                    logger.info(f"Scored with the other runs of the night: see {first['log5a']}")
                logger.info(f"{sub}, session {session}, run {run}: {int((table['run'] == run).sum())} "
                            f"epochs scored, in {scoring.paths['sleep_stages']}")
                runs.track(sub, subject_id, session, run, data_file, func.step05_A_results, summary)

runs.summary()  # what was processed and what failed; exits with an error if anything failed
