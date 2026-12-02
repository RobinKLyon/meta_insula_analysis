"""step02 (task only): the trial events of each recording, paired with the behavioural trials.

Reads the triggers of the EDF copy (its annotations and the stimulus channels of cfg.stim_chans),
groups them into trials (cfg.correct_sequence) and pairs the trials with the rows of the behavioural
file, block by block, on their onset intervals and durations (seegma.io.align.match_session): a
missing or extra trigger costs one trial. Writes the events file of each run, the behavioural
derivative, the comparison figure and its _issues.txt, and proposes trigger corrections, decided in a
table or a window (cfg.trigger_corrections). Run it before step03.

    python step02_get_and_analyze_triggers.py [--config cfg.py]

Guide: docs/preprocessing/README.md, "step02: triggers and behaviour (task)"; method:
docs/preprocessing/technical_details.md. Code: functions/trigger_alignment.py, functions/triggers.py,
functions/behavior.py, seegma.triggers.
"""

import numpy as np
import functions as func  # the helpers of the pipeline (preprocessing/functions)
from seegma.io.edf import load_edf_copy  # reads the EDF copy written by step01
from seegma.triggers import analyse_triggers  # compares the trigger sources with each other

cfg = func.load_config()  # load cfg.py, completed with the defaults and checked (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are

# No trigger named in cfg: nothing to do here, stop with an explanation
if not cfg.has_task:
    raise SystemExit(
        f"step02 needs triggers, and none is named for '{cfg.task}': cfg.original_mapping and "
        f"cfg.trig_epochs are both empty. Name the triggers in cfg.original_mapping and/or a "
        f"cfg.stim_chans channel in cfg.trig_epochs. A recording without a task (a night) skips "
        f"step02: run step01, step03, step04, step05_A and step05_B.")

s = func.Step02Settings.from_cfg(cfg)  # the settings of step02 (functions/triggers.py)
design = s.design  # the triggers of the task, its trials, its behaviour

patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude) # the subjects / sessions to process
runs = func.Runs('step02', cfg)  # one recording failing does not stop the others

# Iteration across subjects
for sub in np.unique(patients_info['CHU_ID']):
    # Iteration across sessions
    for session in func.sessions_of(patients_info, sub):
        # Iteration across runs
        for data_file, run in runs.of_session(patients_info, sub, session):
            # An error in this block is logged and recorded, and the loop goes on to the next run
            with runs.recording(sub, session, run, data_file):
                # The ID of the subject, the paths of its files for this run, the behavioural file names
                subject_id, paths, files_names = func.get_sub_session_paths(patients_info, sub, session, run, data_file, layout)
                logger = runs.start(sub, subject_id, session, run, paths['log2'])  # log of this run
                raw = load_edf_copy(paths['edf'])  # the EDF copy written by step01
                raw.info["line_freq"] = s.line_freq  # line noise frequency (50 or 60 Hz)

                # Every trigger of the recording (annotations + stimulus channels): the mne events array
                # (sample, prev, code), the name of each code, the source of each code, and for a
                # stimulus-channel event its channel and pulse duration
                found, event_desc, event_source, stim_details = func.get_events(paths['log2'], raw,
                                                                                design)
                # Optional: the delay between the trigger sources, when there is more than one
                if s.analyze_events_timings:
                    analyse_triggers(raw, found, event_desc, paths['events_analysis'], design.stim_chans,
                                     s.epoch_interval, design.min_inter_events)
                else:
                    logger.info('cfg.analyze_events_timings is False: skipping the pairwise trigger comparison', extra={'to_console': False})

                # The corrections decided so far applied to the events found, then the pairing; in
                # interactive mode, the new proposals are decided in a window
                corrections_path = func.corrections_path(paths)  # the _trigger_corrections.csv
                table = func.read_corrections(corrections_path)  # its rows (empty on a first run)
                asked = False  # the window is shown once at most
                while True:
                    # The events with the accepted corrections; the removed and added ones apart
                    events, removed, added = func.apply_corrections(paths['log2'], found, raw.info['sfreq'],
                                                                    table, design)
                    # One row per event: time, name, source, correction, trial sequence it belongs to
                    ev_df = func.events_table(paths['log2'], events, removed, added, event_desc,
                                              event_source, stim_details, raw.info['sfreq'], design)
                    # The behaviour read and paired with the triggers (match_session): behav the
                    # behavioural table, m the pairing, proposals the corrections it suggests, ctx what
                    # the window needs to show them
                    behav, m, proposals, ctx = func.compare_behavior_aligned(paths['log2'], ev_df, paths,
                                                                             files_names['behav'], table,
                                                                             design)
                    # The new proposals added to the table, undecided
                    table, proposed = func.merge_corrections(table, proposals)
                    # The rows proposed this time and not yet decided (apply empty)
                    pending = [i for i, row in table.iterrows()
                               if row['apply'] == '' and func.correction_key(row) in proposed]
                    # Interactive mode: ask once, in a window, about the undecided corrections
                    if pending and s.trigger_corrections == 'interactive' and not asked:
                        asked = True
                        if not func.can_ask():  # no display (e.g. a server): left to the table
                            logger.warning("cfg.trigger_corrections = 'interactive', but no window can be "
                                           "shown here: the corrections are left to decide in the table")
                        else:
                            # {row of the table: 'yes' / 'no'}; empty if the window is closed without Done
                            decisions = func.ask_corrections(
                                paths['log2'], table, pending, ctx,
                                f'sub-{subject_id} ses-{session} run-{run}: trigger corrections')
                            if decisions:
                                for i, value in decisions.items():
                                    table.loc[i, 'apply'] = value  # the decision, in the table
                                func.write_corrections(corrections_path, table)
                                continue  # once more, with the decisions applied
                    break  # nothing left to ask: the pairing is final
                if len(table):  # the table saved, whenever there is a correction in it
                    func.write_corrections(corrections_path, table)
                if pending:  # undecided corrections: say where to decide them
                    logger.warning(f'{len(pending)} trigger correction(s) proposed and not decided: write '
                                   f'yes or no in the apply column of {corrections_path}, then run step02 '
                                   f'again (correcting is optional)')
                # The behavioural trial each event belongs to (behav_trial: row of the behaviour, from 1,
                # as match_session paired it) and its status - what step04 writes to events.tsv and
                # step05_B epochs from
                ev_df = func.assign_trials_aligned(paths['log2'], ev_df, m, design)
                ev_df.to_csv(paths['events_file'], index=False)  # the events file, in derivatives
                logger.info(f"Saved {len(ev_df)} events ({int((ev_df['trial_status'] == 'good').sum())} "
                            f"in a good trial) to {paths['events_file']}")
                # the intervals the task sets between two of its triggers, on the events kept
                func.check_expected_intervals(paths['log2'], events, event_desc, s.expected_intervals,
                                              raw.info['sfreq'], design.err, paths['trigger_intervals'])
                # What this step did on this run, in the tracking table
                runs.track(sub, subject_id, session, run, data_file, func.step02_results, paths, ev_df,
                           len(pending))

runs.summary()  # what was processed and what failed; exit status 1 if anything failed
