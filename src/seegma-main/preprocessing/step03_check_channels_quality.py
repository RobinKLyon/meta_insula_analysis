"""step03: mark the bad channels of each run, then of the session.

Reads the EDF copy (with a task, only the experimental blocks, which needs step02 first). Each run
is judged automatically over its whole length, chunk by chunk: the contacts against the median of
their type, the scalp EEG and EOG each on its own (cfg.reject_eeg, cfg.reject_eog), by thresholds that
are constants (docs/preprocessing/constants.md). The IEDs of each contact are detected with AiED
(cfg.detect_ied_chans), and a contact discharging too often is proposed bad (cfg.reject_ied_chans). A
contact bad in one run is bad for the session; with cfg.visual_inspection, the session then opens in
MNE's viewer to correct the decision. No channel is removed: the decision is written for step04 and
step05_B (<run>_bad_channels.tsv and .txt, <session>_bad_channels_session.txt).

    python step03_check_channels_quality.py [--config cfg.py] [--runs 01,03]

Guide: docs/preprocessing/README.md, "step03: channel quality"; method:
docs/preprocessing/technical_details.md. Code: functions/channel_quality.py,
functions/ied_detection.py, seegma.preprocess.data_quality.
"""

import os
import numpy as np
import functions as func
from logger_config import setup_logger
from seegma.io.edf import load_edf_copy
import gc

cfg = func.load_config()  # load cfg.py, completed with the defaults and checked (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are
s = func.Step03Settings.from_cfg(cfg)  # the channel rules, the rejection, the viewer (functions/channel_quality.py)

patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude) # subjects / sessions to process
runs = func.Runs('step03', cfg)  # one recording failing does not stop the others
only_runs = func.requested_runs()  # `--runs 03`: those runs only checked, the others kept as they are
if only_runs:
    setup_logger('main - step03').info(f'Runs {only_runs} only (--runs)')

# Iteration across subjects
for sub in np.unique(patients_info['CHU_ID']):
    # Iteration across sessions
    for session in func.sessions_of(patients_info, sub):
        # Iteration across runs: the raw file of each recording and its BIDS run number
        session_runs = list(runs.of_session(patients_info, sub, session))
        checked_runs = [(data_file, run) for data_file, run in session_runs
                        if not only_runs or str(run).zfill(2) in only_runs]
        if not checked_runs:
            continue
        checked = []  # the paths of the runs checked now, for the files of the session
        # Marked again, or kept: asked once for the session, for the runs that already have bad channels
        marked = []
        for data_file, run in checked_runs:
            try:
                if os.path.isfile(func.get_sub_session_paths(patients_info, sub, session, run, data_file,
                                                             layout)[1]['bad_channels']):
                    marked.append(str(run).zfill(2))
            except Exception:
                pass        # the run fails below, where its error is recorded
        remark = func.ask_remark(marked)
        for data_file, run in checked_runs:
            # An error in this block is logged and recorded, and the loop goes on to the next run
            with runs.recording(sub, session, run, data_file):
                # The ID of the subject, the paths of its files for this run, the file names
                subject_id, paths, files_names = func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)
                logger = runs.start(sub, subject_id, session, run, paths['log3'])  # log of this run
                if not remark and func.run_is_checked(paths):
                    logger.info(f'Bad channels of run {run} kept as they are (not marked again): nothing read')
                    checked.append(paths)
                    continue
                logger.info(f"Loading EDF copy {files_names['edf']} (run {run})")
                raw = load_edf_copy(paths['edf'])  # the EDF copy written by step01
                raw.info["line_freq"] = s.line_freq  # required by BIDS
                # Channels named and typed, bad ones marked automatically, written to the bad-channels
                # file, with the table, the measures and the spectra
                func.check_data_quality(paths['log3'], raw, paths, s.rules, s.reject, remark,
                                       s.has_task, s.min_inter_bloc, s.ied, s.ied_rate)
                del raw  # the recording freed before the next one
                gc.collect()
                logger.info(f'Data quality checked for {data_file}')
                # The settings used and the bad channels found, added to the tracking table
                runs.track(sub, subject_id, session, run, data_file, func.step03_results, paths)
                checked.append(paths)
        # The session, once all its runs are checked: the channels bad in at least one of them, left out
        # of all of them (bad_channels_session.txt), and the PSD of the channels left over the whole
        # session (PSD_session.png), from the spectra of each run. Not when a run failed: its bad
        # channels may not be the ones it will have, and a union without them would be wrong. With
        # --runs, the runs not checked now count with the files an earlier step03 left them (none
        # written when one has none, check_session_quality)
        if len(checked) == len(checked_runs):
            with runs.recording(sub, session, count=False):
                session_paths = checked if not only_runs else [
                    func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)[1]
                    for data_file, run in session_runs]
                log = checked[-1]['log3']
                # the visual inspection of the session, the decision it pre-selects given
                review = ((lambda proposal: func.inspect_session(log, session_paths, s, proposal))
                          if s.visual_inspection else None)
                func.check_session_quality(log, session_paths, s.ied, s.ied_rate, s.scalp_bad_fraction,
                                           review=review, keep_visual=not remark)
        else:
            setup_logger('main - step03').warning(
                f'{sub} ses-{session}: {len(checked_runs) - len(checked)} run(s) failed, the bad '
                f'channels of the session and its PSD are not written: run step03 on it again')

runs.summary()  # what was processed and what failed; exits with an error if anything failed
