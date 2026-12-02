"""step05_B: the montage, the band envelopes and, with a task, the epochs.

Reads the BIDS dataset of step04 and gives every run of a session the same channels (those bad in
any run left out). Each run: the line noise notched, a bipolar montage of the sEEG (or a common average
for a type cfg.reference sets to 'car'), then for each band of cfg.freqs the Hilbert envelope of each
sub-band, down-sampled to cfg.envelope_down_freq, normalised, and averaged over the sub-bands. The
signal stays on disk and is read a group of channels at a time, so a night needs no more memory than
a task.

- With a task: epochs around cfg.trig_epochs, normalised against each trial's baseline (cfg.baseline,
  cfg.baseline_mode), written as a numbered set, <run>_epochs_<trigger>-NN_*-epo.fif.
- Without (a night): the continuous envelopes in dB against the night's baseline (cfg.baseline:
  'last_wake', 'period' or ('sliding', s)), found on the stages of step05_A, written as a numbered set
  of the night, <run>_bipolar-SS_*_raw.fif.

Each set is described in a _sets.tsv; step06 works on the last one.

    python step05_B_referencing_filtering.py [--config cfg.py]

Guide: docs/preprocessing/README.md, "step05_B: bipolar montage, band envelopes and epochs"; method:
docs/preprocessing/technical_details.md. Code: functions/step05_B.py, functions/epochs.py,
functions/night_baseline.py, seegma.preprocess.
"""

import numpy as np
import functions as func
from functions._common import HEADLESS
from logger_config import setup_logger

cfg = func.load_config()  # cfg.py, completed (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are
settings = func.Step05BSettings.from_cfg(cfg)  # what the step does (functions/step05_B.py)

patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude)
runs = func.Runs('step05_B', cfg)  # one recording failing does not stop the others
# cfg.check_baseline = 'only': the baseline of every night opened to check it, and nothing computed
only_check = not settings.has_task and settings.check_baseline == 'only'
if only_check and HEADLESS:
    raise SystemExit("cfg.check_baseline = 'only' opens the baseline of each night in a window, and there is "
                     "no screen: run step05_B where there is one (the BIDS dataset and dest_dir reachable)")

# --- without a task, before anything is computed: the baseline period of every night, so that the
# windows, if any, are all opened now and the rest runs unattended
nights = {}
if not settings.has_task:
    for sub in np.unique(patients_info['CHU_ID']):
        for session in func.sessions_of(patients_info, sub):
            with runs.recording(sub, session, count=False):
                nights[(sub, session)] = func.prepare_night(runs, settings, patients_info, layout, sub, session)
if only_check:
    setup_logger('main - step05_B').info(
        f"cfg.check_baseline = 'only': the baseline of {len(nights)} night(s) checked, nothing computed. A "
        f"period drawn in a window is kept (<session>_baseline_marked.tsv) and taken by the next run of "
        f"step05_B, whatever cfg.check_baseline says: run it with cfg.check_baseline = False to compute")

for sub in np.unique(patients_info['CHU_ID']):
    for session in func.sessions_of(patients_info, sub):  # each once, even on several rows
        if not settings.has_task:
            if (sub, session) not in nights or only_check:
                continue        # no baseline period, or its runs could not be listed: already reported
            night, pieces, _, source = nights[(sub, session)]
            # a night: its runs share the bad channels and the baselines, so they are processed - and,
            # if one fails, given up - together
            with runs.recording(sub, session):
                func.process_night(runs, settings, sub, session, night, pieces, source)
            continue

        # the runs of a session are analysed together: a channel bad in one of them is left out of all
        session_runs = list(runs.of_session(patients_info, sub, session))
        session_paths = [func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)[1]
                         for data_file, run in session_runs]
        bads = None
        for data_file, run in session_runs:
            with runs.recording(sub, session, run, data_file):
                subject_id, paths, _ = func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)
                logger = runs.start(sub, subject_id, session, run, paths['log5b'])
                if bads is None:
                    bads = func.session_bad_channels(paths['log5b'], session_paths, paths['bad_channels_session'])
                else:
                    logger.info(f"Left out of every run of the session (bad in at least one, see "
                                f"{paths['bad_channels_session']}): {bads}")
                tracked = func.epoch_task_run(logger, settings, paths, run, data_file, bads)
                logger.info(f'{sub}, session {session}, run {run} processed')
                runs.track(sub, subject_id, session, run, data_file, *tracked)

runs.summary()
