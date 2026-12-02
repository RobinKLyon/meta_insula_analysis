"""The functions of the sEEG preprocessing pipeline, grouped by theme.

What each module defines (its __all__) is re-exported here, so the step scripts use `import functions as func`
for the pipeline's own functions. A function of the seegma library is imported from seegma, in the
step script as in the module that calls it, and never re-exported here.

    Configuration   config           load_config: cfg.py, loaded by the step script (importing this
                                     package reads none); the scripts of the steps, those a
                                     configuration needs (status.py, seegma-preproc)
                    _cfg_defaults    completes cfg.py (defaults, derived values), the forms
                                     a field may take, the checks needing the recording (check_freqs)
                    check            check_config.py: the cfg, the preproc table and the files they
                                     name, checked before a run
    Runs            runs             one recording that fails does not stop the others; the summary
                    tracking         what each step did on each run: the preproc_tracking.tsv table
                    recording_report one HTML page per recording and an index of the study, read from
                                     the tracking table, the files and the logs
    Recordings      bci2000          BCI2000 .dat sources (GPL parsers: kept here), registered with
                                     seegma.io.formats
                    step01           step01: the recordings it copies (Recording), and its passes
                                     that need the user
                    cleaning         step01: which channels are auxiliary
    Channels        channels         what a channel IS and whether it is kept (cfg.dict_chans)
                    anatomy          the anatomy file, and its match with the recording
                    electrode_matching  electrode names spelled differently by the two: propose, validate
                    channel_quality  step03's quality check (check_data_quality)
    Events          triggers         step02: which triggers (cfg), trial structure, epoching events
                    behavior         step02: the behavioural file, read, filtered and saved;
                                     concatenate_behavior.py: the logs of its blocks concatenated
                    trigger_alignment  step02: behavioural trials paired with the triggers
                                     (match_session), the issues file, the trigger corrections
    Paths           paths            the preproc table, sessions and runs, every path of a run
                    anonymity        the outputs name a subject by its number, never its CHU_ID:
                                     the texts registered for redaction, the outputs named
                                     after them before 2026-11 renamed
    BIDS            bids             step04: what goes into the BIDS run (written by seegma.bids)
    Sleep           sleep_scoring    step05_A: the sleep stages of a night (seegma.sleep), written
                                     to derivatives/sleep_scoring/, and read back by step05_B
    Epochs          epochs           step05_B: the events to epoch on; for a recording without a
                                     task, the bad channels of the night and its mean
                    night_baseline   step05_B without a task: the baseline period of a night
                                     (preproc table or window), the numbered baselines of a session
                    epochs_quality   step06: rejection of the bad epochs
                    night_quality    step06 without a task: the bad 30 s epochs of a night
                    ied_detection    step06: the IEDs of the bipolar channels of a run
                    step05_B         step05_B: a night, prepared then processed; a run of a task
                    step06           step06: a run of a night or of a task judged
                    decisions        step06: the decisions of a session listed, looked at, restored

Moved into the seegma library, and imported from there by the modules that need them:
    seegma.chunking   how a whole recording is cut into chunks (step01 export, step03)
    seegma.io.tables  the tables a user edits (preproc table, names table) or a task writes,
                          and the anatomy table (read_anat_table, regions_of)
    seegma.io.edf     the EDF format: .edf sources, writing the EDF copy, reloading it (load_edf_copy)
    seegma.io.micromed  Micromed .TRC sources, and their acquisition filters
    seegma.io.formats   THE registry of source formats (.trc / .dat / .edf / .vhdr / .fif)
    seegma.preprocess.cleaning  step01: NaNs and extreme values, units
    seegma.log          the reports of what was corrected, the progress of long passes
    seegma.io.export    step01: read, clean and write the EDF copy one chunk at a time
    seegma.naming       how a channel is named (per cfg.channel_naming), its electrode, the match
                            of the recording with the anatomy file, the proposals of electrode names
    seegma.bids         step04: writing a run of the BIDS dataset and completing its files
    seegma.triggers     step02: triggers from annotations and stimulus channels, their delays;
                            step03: the experimental blocs (get_raw_task)
    seegma.preprocess.data_quality  step03: automatic rejection of the abnormal channels,
                            chunk by chunk; the PSD figure of the channels kept; the inspection window
    seegma.preprocess.crop  step01: optional manual selection of the period of interest
    seegma.viz          the display scale of the browser; figures fitted to the screen
    seegma.dialogs      yes / no questions in a window
    seegma.sleep        step05_A: SleepSEEG and YASA, the hypnogram and its figures
    seegma.preprocess   step05_B: notch (cleaning), bipolar montage (referencing), baseline
                            window (baseline), band envelopes epoched or continuous (envelope)
    seegma.io.align     step02: behavioural trials paired with the triggers (match_session)

Nothing is dispatched on the acquisition site: what differs between centres is declared in cfg.py
(file format, channel naming, channel types), and adding a recording format means touching only
the registry of seegma.io.formats and one module of its own.
"""
from .config import load_config, read_config, requested_decisions, requested_runs, steps_needed, STEP_SCRIPTS
from ._cfg_defaults import check_freqs
from .runs import Runs
from .paths import *
from .anonymity import register_subjects
from .channels import *
from .channel_quality import *
from .cleaning import *
from .bci2000 import *
from .bids import *
from .triggers import *
from .behavior import *
from .anatomy import *
from .electrode_matching import *
from .epochs import *
from .night_baseline import *
from .epochs_quality import *
from .ied_detection import *
from .night_quality import *
from .trigger_alignment import *
from .sleep_scoring import *
from .step01 import *
from .step05_B import *
from .step06 import *
from .decisions import *
from .recording_report import *
from .tracking import (step01_results, step02_results, step03_results, step04_results,
                       step05_A_results, step05_B_results, step06_results, code_version)
