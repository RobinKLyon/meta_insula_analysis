"""A small synthetic study for the smoke test of preprocessing (tests/test_pipeline_smoke.py).

Everything a real study gives the pipeline, laid out as its README says: a data folder with one
subject, its anatomy file and one session holding one EDF recording, the preproc table, and a cfg.py
built from template_cfg.py. Nothing here comes from a patient.

The recording is ten minutes of 1/f-like noise at 512 Hz on two sEEG electrodes (A, B: 8 contacts
each), three scalp EEG, two EOG and one ECG, with two contacts made to fail step03 the way real ones
do: B05 carries broadband high-frequency noise, B07 is a dead input (amplifier noise only); and
one 5 mV sample on A4 that step01 must interpolate.

With `task=True` it is a task recording instead: TRIALS trials, each a 'stim' trigger followed by a
'response' one, written as EDF annotations; a high-gamma burst follows each stimulus on A01-A02;
and a behavioural .csv gives the same stimulus times on the PC's clock (shifted by BEHAV_OFFSET s).

With `artefacts=True` (a task study) it also has something for step06 to propose: movement
artefacts on every sEEG contact in ARTEFACT_TRIALS (a large slow deflection and a burst of
muscle-like noise 0.8 s after the stimulus), and interictal-like discharges on A06 and, smaller,
A07 (IED_CONTACTS), IED_RATE a minute, for step06 to detect and weigh. This is the study
of the workshop (tutorial/make_workshop_study.py).
"""
import os
import textwrap

import numpy as np

SFREQ = 512.0
DURATION = 600.0                     # s: two of step03's default 300 s chunks
SUBJECT = "GRE_SMOKE"                # CHU_ID: the subject's folder in data_path
ELECTRODES = {"A": 8, "B": 8}
NOISY, DEAD = "B05", "B07"           # the two contacts step03 must reject
GRID = {"G": 6}                      # grid=True: an ECoG grid of six contacts, in cfg.ecog_electrodes
GRID_UV = 400.0                      # its amplitude (uV RMS): eight times the sEEG's, so one median over both
                                     # would take the grid for loud (step03 judges each type by its own)
GRID_DEAD, GRID_LEFT_OUT = "G5", "G03"   # a dead grid contact step03 must reject, and one cfg.car_exclude leaves
                                         # out of the mean of the common average (as the pipeline names it)
SPIKE = ("A4", 1000)                 # one aberrant sample (5 mV) step01 must repair, at this sample
SCALP = {"eeg": ["fz", "cz", "pz"], "eog": ["eog1", "eog2"], "ecg": ["ecg"]}
TRIALS = 80
# contacts with a high-gamma burst after each stimulus, and its amplitude (V). Graded along the
# electrode: the bipolar montage of step05_B subtracts neighbours, and would cancel an identical burst
RESPONSIVE = {"A1": 40e-6, "A2": 20e-6, "A3": 0.0}
BEHAV_OFFSET = 12.3                  # s: the behaviour PC's clock started this long before the amplifier
NIGHT_PERIOD = (60.0, 300.0)         # s: the baseline period of the night, in the preproc table
# artefacts=True: the trials (0-based) with a movement artefact, and the discharges on A06 and A07
ARTEFACT_TRIALS = [9, 24, 39, 54, 61, 70]
IED_RATE = 8.0                       # per minute
IED_CONTACTS = {"A6": 300e-6, "A7": 120e-6}     # V: the peak of the spike on each contact


def _pink(rng, n_ch, n_times, sfreq, uv):
    """`n_ch` signals with a 1/f amplitude spectrum, scaled to `uv` microvolts RMS (in volts)."""
    spec = rng.standard_normal((n_ch, n_times // 2 + 1)) + 1j * rng.standard_normal((n_ch, n_times // 2 + 1))
    f = np.fft.rfftfreq(n_times, 1 / sfreq)
    spec /= np.maximum(f, 1.0)
    x = np.fft.irfft(spec, n=n_times)
    return x / x.std(axis=1, keepdims=True) * uv * 1e-6


def contact_names(grid=False):
    electrodes = {**ELECTRODES, **(GRID if grid else {})}
    return [f"{e}{i}" for e, n in electrodes.items() for i in range(1, n + 1)]


def trial_times(seed=0):
    """(stimulus onsets, response delays) in seconds on the amplifier's clock."""
    rng = np.random.default_rng(seed + 1)
    onsets = 20.0 + np.cumsum(rng.uniform(5.0, 7.0, TRIALS))
    return onsets[onsets < DURATION - 10], rng.uniform(0.5, 0.9, TRIALS)


def spike_and_wave(sfreq):
    """A sharp spike (~70 ms) followed by a slow wave (~250 ms), peak 1."""
    t = np.arange(int(0.45 * sfreq)) / sfreq
    spike = np.exp(-0.5 * ((t - 0.05) / 0.012) ** 2)
    wave = -0.35 * np.exp(-0.5 * ((t - 0.2) / 0.06) ** 2)
    return spike + wave


def add_artefacts_and_discharges(data, seeg, names, onsets, seed=7):
    """Add to `data` (channels x samples, volts, in place) the movement artefacts of
    ARTEFACT_TRIALS on the sEEG channels (indices `seeg`) and the discharges of IED_CONTACTS."""
    rng = np.random.default_rng(seed)
    n = data.shape[1]
    for k in ARTEFACT_TRIALS:
        start = int((onsets[k] + 0.8) * SFREQ)
        length = int(0.6 * SFREQ)
        ramp = np.hanning(length)
        for i in seeg:
            data[i, start:start + length] += ramp * (600e-6 * rng.uniform(0.6, 1.0)) * rng.choice([-1, 1])
            data[i, start:start + length] += ramp * rng.standard_normal(length) * 150e-6
    shape = spike_and_wave(SFREQ)
    n_ieds = int(IED_RATE * n / SFREQ / 60)
    starts = np.sort(rng.choice(np.arange(int(5 * SFREQ), n - len(shape)), n_ieds, replace=False))
    for ch, peak in IED_CONTACTS.items():
        i = names.index(ch)
        for s in starts:
            data[i, s:s + len(shape)] += peak * shape


def edf_copy(out, number=1, task="sleep", session=1, run=1):
    """The EDF copy step01 writes of a run: <dest_dir>/sub-XX/ses-XX/<the BIDS name of the run>.edf,
    the subject by its number (patient_number), never its CHU_ID (functions/anonymity.py)."""
    sub, ses = f"sub-{number:02d}", f"ses-{session:02d}"
    return os.path.join(str(out), sub, ses, f"{sub}_{ses}_task-{task}_acq-seeg_run-{run:02d}.edf")


def make_recording(path, seed=0, task=False, artefacts=False, grid=False):
    """Write the EDF recording; return its channel names (as the amplifier would write them).
    `artefacts` (a task recording): the movement artefacts and discharges of the module's docstring.
    `grid`: the contacts of GRID after the sEEG ones, at GRID_UV, one of them dead (GRID_DEAD)."""
    import mne

    rng = np.random.default_rng(seed)
    n = int(SFREQ * DURATION)
    seeg = contact_names(grid)
    names = seeg + [ch for chs in SCALP.values() for ch in chs]
    data = _pink(rng, len(names), n, SFREQ, 50.0)
    if grid:
        on_grid = [seeg.index(ch) for ch in contact_names(grid) if ch[0] in GRID]
        data[on_grid] = _pink(rng, len(on_grid), n, SFREQ, GRID_UV)
    t = np.arange(n) / SFREQ
    data += 5e-6 * np.sin(2 * np.pi * 50 * t)                      # line noise on every channel
    i_noisy = seeg.index(NOISY.replace("0", ""))
    data[i_noisy] += rng.standard_normal(n) * 40e-6                 # broadband noise: high frequencies
    i_dead = seeg.index(DEAD.replace("0", ""))
    data[i_dead] = rng.standard_normal(n) * 0.5e-6                  # a dead input: amplifier noise only
    if grid:
        data[seeg.index(GRID_DEAD)] = rng.standard_normal(n) * 0.5e-6    # the grid's dead input
    data[seeg.index(SPIKE[0]), SPIKE[1]] = 5e-3                      # above the cfg's thresh_extremes
    if task:
        onsets, rts = trial_times(seed)
        hg = np.sin(2 * np.pi * 100 * t)
        for onset in onsets:
            window = np.exp(-0.5 * ((t - onset - 0.3) / 0.1) ** 2)    # 0.1-0.5 s after the stimulus
            for ch, amp in RESPONSIVE.items():
                data[seeg.index(ch)] += amp * window * hg
        if artefacts:
            add_artefacts_and_discharges(data, range(len(seeg)), names, onsets)
    types = ["seeg"] * len(seeg) + [k for k, chs in SCALP.items() for _ in chs]   # the EDF holds no type
    info = mne.create_info(names, SFREQ, types)
    raw = mne.io.RawArray(data, info, verbose="error")
    raw.set_meas_date(1_700_000_000)
    if task:
        raw.set_annotations(mne.Annotations(
            np.r_[onsets, onsets + rts[:len(onsets)]], 0.0,
            ["stim"] * len(onsets) + ["response"] * len(onsets)))
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="error")
    return names


def make_anatomy(path, grid=False):
    """The anatomy file: one row per contact, named as step01 names them (A01..), MNI coordinates."""
    rows = ["Contact,MNI"]
    for k, (elec, n) in enumerate({**ELECTRODES, **(GRID if grid else {})}.items()):
        for i in range(1, n + 1):
            x, y, z = -30.0 + 3.5 * i, -20.0 + 15 * k, 10.0
            rows.append(f'{elec}{i:02d},"[{x:.1f}, {y:.1f}, {z:.1f}]"')
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")


def make_behaviour(path, seed=0):
    """The behavioural .csv of the task: one row per trial, PsychoPy-like column names."""
    onsets, rts = trial_times(seed)
    with open(path, "w") as f:
        f.write("trial,stim.started,resp.rt,condition\n")
        for k, (onset, rt) in enumerate(zip(onsets, rts)):
            f.write(f"{k + 1},{onset + BEHAV_OFFSET:.4f},{rt:.4f},{'AB'[k % 2]}\n")


TASK_CFG = """
task = 'smoketask'
task_description = 'Sounds at threshold'
instructions = {1: 'Press the button whenever you hear a sound'}
run_labels = {1: 'main'}
original_mapping = {10: 'stim', 20: 'response'}
trig_epochs = [['stim']]
is_catch = 0
correct_sequence = [[10, 20]]
extra_trigger_key = None
nbTrig_trial = 2
nbTrials_train = 0
correct_trials_behav = None
columns_behav = {'stim_onset': ['stim.started'], 'condition': ['condition']}
events_tsv = {'duration': {'stim': 0.6, 'response': 0},
              'columns': {'condition': 'Condition of the trial (A or B)'}}
trials_meta = None
analyze_events_timings = False
cmp_behav = ['stim.started']
cmp_behav_ref = None
cmp_ephy_ref = None
freqs = [[(70, 90), (90, 110)]]
epoch_interval = (-1, 2)
baseline = (-0.5, None)
baseline_min = 0.2
"""


def make_study(root, seed=0, task=False, artefacts=False, sleep_task=False, grid=False):
    """Lay out the whole study under `root`; return the folder holding its cfg.py.
    `grid`: an ECoG grid on top of the sEEG (cfg.ecog_electrodes, cfg.reference, cfg.car_exclude).
    `artefacts` (with `task`): movement artefacts and discharges for step06 to propose.
    `sleep_task` (with `task`): a task recorded during sleep (cfg.sleep_task), scored by SleepSEEG."""
    if (artefacts or sleep_task) and not task:
        raise ValueError("artefacts=True and sleep_task=True need task=True: they are placed in the trials")
    pipeline_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing")
    data_path = os.path.join(root, "data")
    dest_dir = os.path.join(root, "out")
    cfg_dir = os.path.join(root, "cfg")
    session = os.path.join(data_path, SUBJECT, "ses-01")
    for d in (session, dest_dir, cfg_dir):
        os.makedirs(d, exist_ok=True)
    recording = "task.edf" if task else "night.edf"
    behaviour = "task_behaviour.csv" if task else ""
    make_recording(os.path.join(session, recording), seed=seed, task=task, artefacts=artefacts, grid=grid)
    if task:
        make_behaviour(os.path.join(session, behaviour), seed=seed)
    make_anatomy(os.path.join(data_path, SUBJECT, f"{SUBJECT}_anat.csv"), grid=grid)
    with open(os.path.join(data_path, "preproc_table.csv"), "w") as f:
        period = "" if task else f"{NIGHT_PERIOD[0]:g}-{NIGHT_PERIOD[1]:g}"
        f.write("CHU_ID,patient_number,session,ieeg_file,anat_file,behav_file,ieeg_reference,age,sex,hand,"
                "baseline (optional)\n")
        f.write(f"{SUBJECT},1,1,{recording},{SUBJECT}_anat.csv,{behaviour},n/a,40,F,R,{period}\n")

    template = open(os.path.join(pipeline_dir, "template_cfg.py")).read()
    overrides = {
        "data_path": repr(data_path + os.sep),
        "dest_dir": repr(dest_dir + os.sep),
        "preproc_table": repr(os.path.join(data_path, "preproc_table.csv")),
        "task": repr("sleep"),
        "study": repr("smoke"),
        "channel_naming": repr("plain"),
        "manufacturer": repr("n/a"),
        "crop_manually": "False",
        "visual_inspection": "False",
        "anat_name_matching": repr("file"),
        "thresh_extremes": "1e-3",       # V: catches the planted 5 mV spike, not the 50 uV signal
        "reject_eeg": "True",            # off in the template, as the EOG: asked for here, so that step03's
        "reject_eog": "True",            # rejection of the scalp channels runs
        # the IEDs of the contacts (step03): AiED on every contact of every study would take most of
        # the time of the suite, and A06, discharging 8 times a minute, would be rejected before step06
        # sees its IEDs. test_step03_ied.py runs it on a study of its own
        "detect_ied_chans": "False",
        "reject_ied_chans": "False",
        "force_ied_epochs": "True",      # step06 detects them itself, step03 having none to give
    }
    cfg = template + "\n\n# --- smoke test overrides (tests/pipeline_data.py) ---\n" + "\n".join(
        f"{k} = {v}" for k, v in overrides.items()) + "\n"
    cfg += textwrap.dedent("""
        dict_chans = {'eeg': ['fz', 'cz', 'pz'], 'eog': ['*eog*'], 'ecg': ['*ecg*']}
    """)
    if grid:
        cfg += (f"ecog_electrodes = {list(GRID)}\nreference = {{'ecog': 'car'}}\n"
                f"car_exclude = [{GRID_LEFT_OUT!r}, 'not-a-contact']\n")
    if task:
        cfg += TASK_CFG
        if sleep_task:
            cfg += "sleep_task = True\nsleep_scoring_method = 'sleepseeg'\n"
    else:
        # the night against its period and a sliding window; the template's baseline is a task's
        cfg += "baseline = ['period', ('sliding', 120)]\n"
        # two of the template's six bands, the high gamma of 70-148 Hz among them: step05_B writes one
        # file of 3 s for each band and baseline, and the bands all go through the same code
        cfg += ("freqs = [[(8, 12)],\n"
                "         [(70, 90), (80, 100), (90, 110), (100, 120), (110, 130), (120, 140), (130, 148)]]\n")
        # its sleep stages (step05_A): SleepSEEG's kept, YASA on cz when yasa is installed
        cfg += "sleep_scoring_method = 'sleepseeg'\nyasa_eeg = 'cz'\n"
    with open(os.path.join(cfg_dir, "cfg.py"), "w") as f:
        f.write(cfg)
    return cfg_dir
