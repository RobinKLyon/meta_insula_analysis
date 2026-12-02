"""step01: copy each recording to a cleaned EDF, the file every later step reads.

For each recording the preproc table and cfg.include select, the channels kept are the contacts of
the anatomy file and those cfg.dict_chans and cfg.stim_chans declare, named by cfg.channel_naming.
NaNs and extreme values are interpolated, the signal is down-sampled to cfg.down_freq if set, and the
copy is written chunk by chunk to <dest_dir>/sub-XX/ses-XX/<run>.edf. What needs the user comes first,
for every subject: the electrode names (cfg.anat_name_matching), then the period of interest
(cfg.crop_manually). The copies then run unattended.

    python step01_clean_and_export_edf.py [--config cfg.py]

Guide: docs/preprocessing/README.md, "step01: clean and export to EDF"; method:
docs/preprocessing/technical_details.md. Code: functions/step01.py, functions/cleaning.py,
functions/electrode_matching.py, seegma.io.export.
"""

#%% Imports
import os
import functions as func  # the pipeline's own functions (preprocessing/functions/; step01's passes in step01.py)
from seegma.io.export import clean_and_export_edf  # write the cleaned EDF copy of a recording, chunk by chunk
from seegma.preprocess.cleaning import remove_aux_channels  # leave the auxiliary channels out of what is read
from seegma.naming import rename_channels  # give the channels kept their final names
from logger_config import setup_logger  # a logger writing to the console, and to a log file when given one

#%% Configuration, and the recordings to process
cfg = func.load_config()  # load cfg.py, completed with the defaults and checked (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are
s = func.Step01Settings.from_cfg(cfg)  # the settings of step01 (functions/step01.py)
rules = s.rules  # how the channels are named, typed and kept
patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude) # the subjects / sessions to process
runs = func.Runs('step01', cfg)  # the log and the failure of each recording, and the summary at the end
console = setup_logger('main - step01')  # console only, for the messages about all the recordings at once
# list the recordings of the selected sessions, each with its paths and a status: 'copied' if its
# EDF copy already exists (it is not made again), 'to_copy' otherwise (Recording, functions/step01.py)
recordings = func.list_recordings(patients_info, layout, runs)

#%% Pass 1 - the electrode names and the channels kept of every recording to copy
func.open_recordings(recordings, s, runs)  # read the header of each recording to copy
# decide the electrode names of each subject, then the channels each recording keeps: 'ready'.
# names_left: the recordings whose names are still to decide (not copied)
names_left = func.choose_channels(recordings, rules, runs) 
# check that the runs of a session keep the same channels, rate and unit: if not, the session is not copied
func.check_session_channels(recordings, s, rules, runs)

#%% Pass 2 - the period of interest of each recording, marked by hand
if s.crop_manually:
    func.choose_periods(recordings, s, rules, runs)  # the mne browser, recording after recording

#%% Pass 3 - the copies, unattended
console.info(f"step01, pass 3/3: copying {sum(r.status == 'ready' for r in recordings)} recording(s), "
             f"with nothing left to ask")
for r in recordings:
    if r.status == 'copied':  # made by an earlier run of step01: counted as processed, not made again
        with func.on_recording(runs, r, count=True, start=True) as logger:
            logger.info(f"{r.paths['edf']} already exists: skipping {r.data_file} (run {r.run})")
    elif r.status == 'ready':
        # count=True: listed as processed in the summary if the copy succeeds (passes 1 and 2 do not count)
        with func.on_recording(runs, r, count=True) as logger:
            logger.info(f"Copying {r.data_file} (run {r.run}) to a cleaned EDF copy")
            if not s.crop_manually:
                logger.info('cfg.crop_manually is False: the recording is kept whole', extra={'to_console': False})
            source = remove_aux_channels(r.source, r.to_drop)  # the channels left out are never read
            # normalize contacts names according to cfg.channel_naming convention
            source = rename_channels(source, rules.naming, declared=r.declared, renames=r.renames)
            # reads the signal chunk by chunk, interpolates the NaNs and the samples beyond
            # cfg.thresh_extremes, downsamples to cfg.down_freq if set,
            # writes the EDF copy with the triggers as annotations
            os.makedirs(os.path.dirname(r.paths['edf']), exist_ok=True)  # <dest_dir>/sub-XX/ses-XX/
            clean_and_export_edf(source, r.paths['nans'], r.paths['extremes'], r.paths['edf'],
                                 thresh=s.thresh_extremes, down_freq=s.down_freq)
            r.source = None  # free its header, no longer needed
            r.status = 'done'
            logger.info(f"{r.data_file} processed")
            # what step01 did on this run (the copy, the channels dropped, the period kept, the
            # samples repaired), written to the tracking table (functions/tracking.py)
            runs.track(r.sub, r.subject_id, r.session, r.run, r.data_file,
                       func.step01_results, r.paths, r.to_drop)
    # any other status: failed in a pass above, already reported

func.report_names_left(names_left)  # the subjects not copied for their names: the tables to fill in
runs.summary()  # what was processed and what failed; ends in error (exit status 1) when anything failed
