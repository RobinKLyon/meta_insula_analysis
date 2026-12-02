"""Configuration of the sEEG preprocessing: copy this file to cfg.py, fill in the first section, and
the second for a task.

One cfg.py per analysis: a dataset, a recording site and, for a task, its triggers and behaviour. A
study with several tasks keeps one cfg.py per task with the same `study`. A night deletes the two
TASK sections. A setting left out takes the value written here; docs/preprocessing/settings.md lists
them all with the steps that read them.
"""

######### EVERY STUDY: FILL IN #########################################################
data_path = r""  # folder of the recordings, one sub-folder per subject (<data_path>/<CHU_ID>/ses-XX/), only read
dest_dir = r""   # folder of everything the steps write: <dest_dir>/sub-XX/ and the BIDS dataset <dest_dir>/<study>_bids/
preproc_table = data_path + "preproc_table.csv"  # table of the recordings to process (README, "Preproc table")
study = ''       # name of the study, shared by its tasks; its BIDS dataset is <dest_dir>/<study>_bids/
task = ''        # BIDS task label, letters and digits: 'main', 'psychom' (one cfg.py per task), 'sleep' for a night
line_freq = 50   # power line frequency: 50 (Europe) or 60 (Americas)
channel_naming = 'plain'  # channel names of the recordings: 'plain' (A1 -> A01) or 'grenoble' (o'1-G2 -> op01, MG-G2 -> MG)
dict_chans = {}  # channels to keep that are not contacts, {mne type: names or patterns}, e.g. {'eeg': ['Fz', 'Cz'], 'emg': 'del*'}.
                 # A channel in neither dict_chans, stim_chans nor the anatomy file is dropped

######### A TASK: FILL IN (a night deletes this section and the next) ##################
original_mapping = {}     # trigger codes and their names, {code: name}
trig_epochs = []          # name(s) of the trigger(s) the epochs are centred on
nbTrig_trial = 4          # number of triggers in one trial, extra triggers excluded
min_inter_bloc = 30       # gap (s) between two events from which they belong to different blocks
min_inter_events = 0.5    # shortest interval (s) between two detected events
epoch_interval = (-1, 2)  # window (s) of the epochs around their events
baseline = (-0.5, None)   # baseline of the epochs, (start, end) in s around the events; end None: where the filter leak of each band falls below baseline_leak

######### A TASK: OPTIONAL #############################################################
### trials
correct_sequence = []     # the trigger names, in order, that make a valid trial ([]: not checked)
is_catch = 0              # 1 when the task has catch trials (no stimulus), named with 'catch'; 0 otherwise
extra_trigger_key = None  # trigger codes that depend on the response, not counted in nbTrig_trial
nbTrials_train = 0        # number of training trials to leave out: the first valid ones
align_block = None        # column of columns_behav holding the block of each trial; None: blocks cut at min_inter_bloc
correct_trials_behav = None  # pandas query keeping the usable trials, e.g. "timeout == 0"; None keeps all
trials_meta = None        # pandas query on the columns of events_tsv choosing the trials step05_B epochs; None keeps all

### the behavioural file
columns_behav = {}  # columns of the behavioural file to keep, {name: column or [columns] summed}, e.g. {'stim_onset': ['stim.started']}
cmp_behav = []      # behavioural column(s) holding the event compared with the recording (summed)
cmp_behav_ref = None  # behavioural column(s) of the same-trial reference; None: the first trial
cmp_ephy_ref = None   # trigger of the same-trial reference in the recording; None: the first trial
trigger_corrections = 'file'  # how step02's proposed trigger corrections are decided: 'file' (a yes/no table) or 'interactive' (a window)
analyze_events_timings = False  # True: step02 compares every pair of triggers
expected_intervals = {}  # interval (s) the task sets between two triggers, checked on every trial, e.g. {('stim_start', 'stim_end'): 2.0}

### events.tsv
events_tsv = {}  # extra columns step04 writes to events.tsv, also in the epochs' metadata: 'duration' and 'columns'.
  # 'duration': {trigger: seconds | column in seconds | {'column': c, 'values': {category: seconds}} | None},
  #             e.g. {'sound': {'column': 'sound_type', 'values': {'short': 0.2, 'long': 0.8}}}; a tuple of
  #             triggers shares one value; None or left out: n/a (a stimulus channel: the pulse measured)
  # 'columns':  {column of columns_behav: description}: every trial variable the analysis needs

### epochs
baseline_trig = None  # trigger the baseline is taken around; None: trig_epochs. A name ('stim_onset') for response-locked epochs
baseline_min = 0.2    # shortest baseline accepted (s); shorter, step05_B stops
baseline_mode = 'db'  # normalisation of the envelopes, one epochs file each: 'db', 'log', 'db_block', 'ratio', 'pct' (docs/analysis/baselines.md)

######### SLEEP: A NIGHT, OR A TASK WITH sleep_task ####################################
# A night's baseline: left out, 'last_wake' (the most stable wake before sleep); write baseline = 'period'
# (the 'baseline' column of the preproc table), ('sliding', 300), or a list of them, one file each
sleep_task = False  # True: a task recorded during sleep; step05_A scores it and step06 judges its epochs within their stage
yasa_eeg = None     # scalp EEG channel YASA scores ('Cz'), or two for their difference (['C3', 'A2']); None: no YASA
start_night = '8pm'  # time of day the night starts, from which the onset of sleep is looked for ('20:00', '8pm'; None: the start)

### scoring by step05_A
sleep_scoring_method = 'both'  # the stages the steps keep: 'both' (where SleepSEEG and YASA agree), 'sleepseeg', 'yasa' or 'expert'
automatic_scoring = True  # True: SleepSEEG and YASA score the night; False: the expert's scoring (sleep_expert_file) only
yasa_eog = True     # EOG for YASA: True (the eog channels, two as their difference), a name, or False
yasa_emg = None     # EMG channel(s) for YASA (chin, not the deltoid); None: none
yasa_scope = 'night'  # what YASA scores in one call: 'night' (the runs of the session end to end) or 'run' (each alone)
sleep_epoch_start = 0  # start of the first 30 s epoch: seconds into the run, 'run' (1.25 s in) or 'sleepseeg' (next :29 or :59 s)
sleep_expert_file = None  # an expert's scoring file, '{sub}' and '{ses}' standing for CHU_ID and session, e.g. data_path + '{sub}/ses-{ses}/hypnogram.txt'
sleep_expert_labels = None  # meaning of the expert's labels when unusual, e.g. {'5': 'REM', 'MT': None}; None: W, N1-N3, R, 0-4
sleep_night_runs = {}  # the runs of the night proper, {CHU_ID: {session: (first, last)}}: SleepSEEG normalises over them only
sleep_scoring_all_channels = False  # True: SleepSEEG also scores on every contact, bad ones included, for comparison
sleep_scoring_set = None  # the set of step05_A (<session>-NN_sleepstages.tsv) step05_B and step06 read, 2 or '02'; None: the last
sleepseeg_set = None  # the set whose SleepSEEG step05_A takes instead of scoring it again: None the last with the same settings, a number, or 'new'
psd_chans = False   # True: step05_A also draws the spectrum of each stage per region of the anatomy file
psd_atlas = 'Destrieux'  # column of the anatomy file giving the region of a contact (psd_chans)

### the baseline of a night
baseline_dur = 120  # length (s) of a night's baseline that step05_B finds ('last_wake') or suggests ('period')
baseline_last_wake_search_sec = 600  # 'last_wake': how far (s) before the onset of sleep the baseline is looked for
sleep_onset_min_sec = 3600  # the onset of sleep starts the first sleep stretch lasting this long (s; 0: the first epoch)
sleep_onset_max_wake_sec = 120  # longest wake (s) that does not end that first stretch of sleep
sleep_stages_display = False  # 'period' with no period given: show the night to choose one, stages as 'annotations' or 'hypnogram'; False: no window
check_baseline = False  # True: step05_B shows each night's baseline in the browser first; 'only': shows them and computes nothing

######### OPTIONAL: EVERY STUDY ########################################################
### which subjects
include = {}  # subjects to process, {CHU_ID: [sessions]}, [] for every session, {'P01': 1} for one; empty: all
exclude = {}  # subjects to leave out, in the same form; read only when include is empty

### BIDS description
acq = 'seeg'           # acquisition label of the BIDS file names
task_description = ''  # TaskDescription of ieeg.json
instructions = ''      # Instructions of ieeg.json: one text, or {run: text}
run_labels = {}        # {run: label}, e.g. {1: 'psychom', 2: 'nap'}: run_label column of scans.tsv
pipeline = 'ieeg_preproc'  # name of the derivatives folder: <dest_dir>/<study>_bids/derivatives/<pipeline>/
authors = []           # authors of dataset_description.json; empty: mne-bids writes two placeholders
electrode_manufacturer = ''  # manufacturer of the electrodes (DIXI, AdTech), ElectrodeManufacturer of ieeg.json
manufacturer = 'n/a'   # manufacturer of the acquisition system (Micromed), used when the recording does not say
hardware_filters = {}  # amplifier filters in Hz, e.g. {'HighPass': 0.15, 'LowPass': None} (None: not engaged); give both

### recordings
ecog_electrodes = []  # electrodes of the anatomy file that are ECoG grids or strips, e.g. ['ga', 'gb']: typed ecog, they need a reference
stim_chans = {}       # stimulus channels to read events from, {name: {'channel': [names], 'event_value': code}}.
                      # E.g. {'Photodiode': {'channel': ['C257', 'DC01'], 'event_value': 3}}: channels named as in the EDF
                      # copy, a code original_mapping does not use. Optional per entry: 'threshold', 'polarity', 'min_pulse_s'
event_code_dat = ''   # BCI2000 .dat only: the state variable holding the stimulus code, e.g. 'StimulusCode'
neuralynx_exclude = []  # Neuralynx only: patterns of the .ncs files not read (the micro-electrodes), e.g. ['*_tt*']
neuralynx_min_run_s = 1.0  # Neuralynx only: shortest stretch (s) between a Start and a Stop kept as a run

### anatomy
anat_name_matching = 'interactive'  # how proposed electrode-name pairs are validated: 'interactive' (a window) or 'file' (a yes/no table)
coord_frame = 'mni_tal'  # mne coordinate frame of the contact positions; only 'mni_tal' is accepted
coord_space = 'MNI152NLin2009cAsym'  # BIDS name of the template the positions are in; empty: 'Other', explained in coord_desc.
                         # IntrAnat SPM12 Segment: 'IXI549Space'; IntrAnat DARTEL, generate_anatomy_file.py: 'MNI152NLin2009cAsym';
                         # FreeSurfer MNI305: 'fsaverage'; FSL, fMRIPrep: 'MNI152NLin6Sym'; ACPC-aligned T1: 'ACPC';
                         # T1 scanner mm (VERA): 'ScanRAS'. An MRI column needs 'ScanRAS', 'ACPC' or 'Other' with a coord_desc
coord_desc = ''          # iEEGCoordinateSystemDescription of coordsystem.json; empty: the template's own BIDS description

### the EDF copy, step01
thresh_extremes = 1e3  # amplitude (V) above which a sample is aberrant and interpolated
down_freq = None       # rate (Hz) of the EDF copy, anti-aliased; None: the rate of the recording
crop_manually = False  # True: step01 lets you mark the period of interest by hand
crop_display_chans = []  # channels shown when a period is marked (names or prefixes); empty: the stimulus channels, else all

### bad channels, step03
visual_inspection = True  # True: step03 and step06 open their viewer to check the automatic decisions by eye
reject_eeg = False  # True: step03 judges the scalp EEG channels and shows them at the inspection
reject_eog = False  # True: step03 judges the EOG channels and shows them at the inspection

### IEDs, step03 and step06
ied_aied_threshold = 0.7  # probability from which an AiED candidate is an IED (benchmarks/README.md); changing it detects nothing again
detect_ied_chans = True   # True: step03 detects the IEDs of each contact (slow: hours for a night on one core)
reject_ied_chans = True   # True: step03 proposes as bad a contact with ied_chans_rate IEDs per minute or more
ied_chans_rate = 20       # IEDs per minute from which step03 proposes a contact as bad; check the rates before settling it
force_ied_epochs = False  # False: step06 takes over step03's IEDs where it can; True: it detects them again
bad_epochs_ied_share = 0.1  # share of the channels holding an IED for an epoch (a night: a 1 s window) to hold one; 0.2 for task epochs of about 3 s
bad_epochs_min_ied = 1      # night: step06 proposes a 30 s epoch whose windows holding an IED last this long (s)

### bands and references, step05_B
# frequency bands: a list of bands, each a list of (low, high) Hz sub-bands averaged after their envelopes
freqs = [[(1, 4)],    # delta
         [(4, 8)],    # theta
         [(8, 12)],   # alpha
         [(13, 30)],  # beta
         [(30, 70)],  # gamma
         [(70, 90), (80, 100), (90, 110), (100, 120), (110, 130), (120, 140), (130, 148)],  # high-gamma
        ]
envelope_down_freq = 128  # rate (Hz) of the envelopes; it must divide the signal's rate (None: that rate)
reference = {}    # referencing per contact type, {type: 'bipolar' or 'car'}; sEEG is bipolar unless said, ecog must be said
car_exclude = []  # contacts left out of the mean of a common average (frequent dischargers), e.g. ['ga6', 'gd4']

### bad epochs, step06
bad_epochs_artefact_share = 0.25  # share of the channels out of bounds from which step06 proposes an epoch as bad (None: none)
bad_epochs_min_artefact = 1  # night: step06 proposes a 30 s epoch whose 1 s windows out of bounds last this long (s)

### computing
n_jobs = 'nice'  # cores for the long computations: 'nice' (every core, lower priority), a number, or None (the free ones); never -1
