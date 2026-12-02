"""step04: write the iEEG-BIDS dataset (Holdgraf et al., 2019: "iEEG-BIDS, extending the Brain Imaging Data Structure
specification to human intracranial electrophysiology").

For each run: the EDF copy of step01, its channels named and typed by cfg.channel_naming (the names
step03 used for the bad channels), the contact positions of the anatomy file, the bad channels of
step03 and, with a task, the events of step02. Once every run is written, the BIDS validator checks
the whole dataset when it is installed.

    python step04_create_bids_dataset.py [--config cfg.py]

Guide: docs/preprocessing/README.md, "step04: BIDS dataset"; the files and their fields:
docs/preprocessing/technical_details.md. Code: functions/bids.py, seegma.bids.
"""

import gc
import numpy as np
import functions as func
from seegma.bids import validate_dataset
from seegma.io.edf import load_edf_copy
from logger_config import setup_logger

cfg = func.load_config()  # load cfg.py, completed with the defaults and checked (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are
s = func.Step04Settings.from_cfg(cfg)  # the channel rules, the BIDS settings (functions/bids.py)

patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude) # subjects / sessions to process
runs = func.Runs('step04', cfg)  # one recording failing does not stop the others

# Iteration across subjects
for sub in np.unique(patients_info['CHU_ID']):
    # Iteration across sessions
    for session in func.sessions_of(patients_info, sub):  # each once, even on several rows
        # Iteration across runs: the raw file of each recording and its BIDS run number
        for data_file, run in runs.of_session(patients_info, sub, session):
            # An error in this block is logged and recorded, and the loop goes on to the next run
            with runs.recording(sub, session, run, data_file):
                # The ID of the subject, the paths of its files for this run, the file names
                subject_id, paths, files_names = func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)
                logger = runs.start(sub, subject_id, session, run, paths['log4'])  # log of this run
                logger.info(f"Loading EDF copy {files_names['edf']} (run {run})")
                raw = load_edf_copy(paths['edf'])  # the EDF copy written by step01, not loaded in memory
                raw.info["line_freq"] = s.line_freq  # PowerLineFrequency, required by BIDS
                # Channels typed and placed, bad channels of step03 and events of step02 applied,
                # the run written by mne-bids, then the BIDS files completed
                func.create_bids_dataset(paths['log4'], raw, paths, s.rules, s.bids, patients_info, sub, subject_id)
                del raw  # the recording freed before the next one
                gc.collect()
                logger.info(f'BIDS created for {data_file}')
                # The settings used and what was written, added to the tracking table
                runs.track(sub, subject_id, session, run, data_file, func.step04_results, paths)

# The whole dataset checked once, by the BIDS validator when it is installed (docs/preprocessing):
# the result is reported here and, when it ran, in derivatives/<pipeline>/bids_validator.txt; never
# stops the step
if runs.processed:  # at least one run written
    report_path = layout.bids_root / 'derivatives' / layout.pipeline / 'bids_validator.txt'
    # valid: True / False, or None when the validator is not installed (report then says how)
    valid, report = validate_dataset(layout.bids_root, report_path)
    console = setup_logger('main - step04 - validation')
    if valid is None:
        console.info(report)
    elif valid:
        console.info(f'BIDS validator: no error in {layout.bids_root}')
    else:
        console.warning(f'BIDS validator: errors in {layout.bids_root}, listed in {report_path}')

runs.summary()  # what was processed and what failed; exits with an error if anything failed
