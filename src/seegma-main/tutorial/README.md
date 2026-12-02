# sEEGma workshop: handout

Everything here runs on synthetic data. This handout was checked on 2026-10-09 at seegma commit
bfbbaf9 (version 0.1.0). sEEGma is a beta: check every output by eye, and write the commit you ran
in your methods. Outside the workshop, the same synthetic patient is a
[first run](../docs/first_run.md).

```
tutorial/
├── README.md                this handout
├── facilitators.md          schedule, preparation, expected answers (for the facilitators)
├── make_workshop_study.py   hands-on 1: builds the fake patient and its cfg.py
├── ex_baselines.py          hands-on 1, part 4: the same epochs under db, log and pct
└── ex_stats.py              hands-on 2: tests and corrections on the tutorial's synthetic cohort
```

## Before the workshop

You need a gricad account with access to the repository. Then, as in
[docs/install.md](../docs/install.md):

```bash
git clone https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma.git
cd seegma
conda env create -f environments/seegma-<platform>.lock.yml    # win-64, osx-arm64, osx-64 or linux-64
conda activate seegma
pip install -e . --no-deps
pytest -q tests/test_pipeline_smoke.py                           # about a minute: "15 passed"
python docs/analysis/tutorial.py                                 # a few seconds
```

Run every command from the root of your clone with the seegma environment active; `~/seegma_ws` is
the fake patient's folder. Do not `git pull` on the morning of the workshop, so that everyone runs
the code of the slides. Copy the commands without the `#` comments that end some lines: zsh, the
default shell on macOS, passes them to the script.

## Hands-on 1: preprocess a fake patient (40 min, in pairs)

The fake patient (GRE_SMOKE) has ten minutes of recording, 80 trials of a task, two sEEG
electrodes of eight contacts (A and B), three scalp EEG, two EOG and one ECG channel. A high-gamma
response follows each stimulus on A01 to A03. Some things are wrong with it, as with a real
patient: find them with the pipeline, and decide what to do about them.

### 1. Build the study and put its configuration in place

```bash
python tutorial/make_workshop_study.py ~/seegma_ws
cp ~/seegma_ws/cfg/cfg.py preprocessing/cfg.py
```

Every step reads `preprocessing/cfg.py` (ignored by git); if you already have one, copy it
elsewhere first. Open it and find `data_path`, `preproc_table`, `visual_inspection` (True: the
review windows open) and the workshop section at the end.

### 2. Run the steps

Run the steps in turn, from VS Code (Run Python File, with the seegma interpreter) or a terminal:

```bash
python preprocessing/step01_clean_and_export_edf.py
python preprocessing/step02_get_and_analyze_triggers.py
python preprocessing/step03_check_channels_quality.py
python preprocessing/step04_create_bids_dataset.py
python preprocessing/step05_B_referencing_filtering.py
python preprocessing/step06_check_epochs_quality.py
```

A step that opens a window waits until you close it. The logs and the tracking table are in
`~/seegma_ws/out/smoke_bids/derivatives/ieeg_preproc/`, the outputs of steps 03 to 06 in its
`sub-01/ses-01/ieeg/` folder.

### 3. Questions

a. Which contacts does step03 reject, and why? Find the answer in the window, then in
`*_bad_channels.tsv` (columns `proposed`, `reason`, `bad`) and in `*_bad_channels.txt`.

b. Which bipolar channels have the most interictal discharges (IEDs per minute in
`*_bipolar_ied-<tag>_rates.tsv` and `*_bipolar_ied-<tag>.png`, from step06)? Look at them in red in
the step06 viewer: discharges or false detections? By default, step03 proposes as bad a contact with
`ied_chans_rate` or more IEDs per minute (`ied_per_min` in `*_bad_channels.tsv`, reason `ied`); the
workshop study turns this off. Judging from the step06 rates, would you keep that threshold, and
what would your decision depend on?

c. How many epochs does step06 propose, and why (`*_bad_epochs-01.tsv`, columns `share_out`,
`ied_share`, `reason`)? Which are artefacts and which are discharges?

d. Change one exclusion setting at the end of `preprocessing/cfg.py`, either
`bad_epochs_ied_share = 0.2` or `ied_aied_threshold = 0.9` (a stricter detector), and rerun step06.
When it asks whether to mark again, answer yes. How many epochs are proposed now? What did you
gain, and what did you lose?

### 4. Three baselines on the same epochs

Add `baseline_mode = ['db', 'log', 'pct']` at the end of `preprocessing/cfg.py`, rerun step05_B,
then:

```bash
python tutorial/ex_baselines.py ~/seegma_ws
```

e. On the responsive channel A01-A02 and the quiet channel B02-B03, compare the mean before the
stimulus with the mean 0.1 to 0.5 s after it, in each mode. Which mode reports a response on the
quiet channel? Why? Why does log have no zero, and what would you have to add to a model to use it?

### 5. The same, from your own script (if time allows)

The steps call the library. [docs/analysis/tutorial.py](../docs/analysis/tutorial.py) runs a whole
analysis with its functions alone, on arrays: `reject_channels_by_chunk`, `band_envelope`,
`epoch_array`, `baseline_normalise`, `reject_trials`. Find each call, and say which pipeline step
does the same thing.

## Hands-on 2: tests and corrections (35 min, in pairs)

`ex_stats.py` uses the tutorial's synthetic cohort: each patient has 16 bipolar channels on two
shafts and 100 trials, half of them detected. Detected trials carry 1.5 dB more high gamma on A3-A4,
A4-A5 and A5-A6 only; shaft B carries nothing. A run takes a few seconds. The optional argument is
the number of patients (six by default):

```bash
python tutorial/ex_stats.py
python tutorial/ex_stats.py 4
python tutorial/ex_stats.py 10
```

Each run also writes its results to `tutorial/tutorial_report.html` (`seegma.report`; with plotly
installed, hover and zoom).

f. In patient 0, which channels does the cluster test find? What exactly does `p_fwe` allow you to
say about them, and what does it not allow?

g. Set `ADJACENCY = "none"` at the top of the script and rerun. What changes in the claim you can
make about each channel?

h. With six patients, shaft A is not significant under FDR and is significant under FWE. Why? Which
one would you choose, and when should you have chosen it?

i. With four patients, can any correction reach 0.05? With ten? What is the smallest `p_signflip`
possible with the number of patients of your own study?

j. Why is `p_wald` so small, and why should it not be reported?

k. Set `CORRECTION = "fwe"` at the top of the script. Which column does `significant` now follow?

If time allows: `python docs/analysis/inference.py` (about a minute) covers prevalence inference
and decoding; [docs/analysis/sensitivity.md](../docs/analysis/sensitivity.md) covers the options
for few trials and few patients.

Edit the scripts as you like during the workshop; `git checkout tutorial/` restores them.

## Hands-on 3: one issue or one example (15 min)

### Option A: draft an issue

In a text file, draft an issue for something you met today (an unclear message, an unexpected
default, a missing option) with this outline. Check that it holds no name, hospital identifier,
date, or path built from them, and submit it only if it is real.

```
Title: (what goes wrong, in one line)
Version: (git log -1 --oneline), operating system
What I ran: (the step, or the function and its arguments)
What I expected:
What happened: (the error and the lines of the log that matter)
How to reproduce it without patient data: (tests/pipeline_data.py, or a few lines of code)
```

### Option B: a function with a runnable example

Write this in `mine.py`, run the test, then change the expected value and watch it fail. Every new
analysis function of seegma carries such an example, which the test suite runs.

```python
import math

def db(x, ref):
    """Amplitude in dB against ref.

    >>> db(10.0, 1.0)
    20.0
    """
    return 20 * math.log10(x / ref)
```

```bash
python -m pytest --doctest-modules mine.py
```

## Rules to take home

Keep your analysis in your own repository and import seegma; open an issue rather than editing
seegma for one study. Write the seegma commit (`git log -1`) in your methods and logs. After each
`git pull`, read [CHANGELOG.md](../CHANGELOG.md): an entry marked "results change" means rerunning
gives different output. Patient data never enters a repository or an issue. Report problems on
https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma/-/issues; contributions follow
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Further reading

| to | read |
| --- | --- |
| start | [README.md](../README.md), [docs/README.md](../docs/README.md), [docs/install.md](../docs/install.md) |
| run the pipeline | [docs/preprocessing/README.md](../docs/preprocessing/README.md) |
| analyse | [docs/analysis/README.md](../docs/analysis/README.md), then [tutorial.md](../docs/analysis/tutorial.md) |
| choose a path for your kind of study | [docs/analysis/decisions.md](../docs/analysis/decisions.md) |
| choose a baseline | [docs/analysis/baselines.md](../docs/analysis/baselines.md) |
| choose a test and a correction | [docs/analysis/inference.md](../docs/analysis/inference.md), [statistics.md](../docs/analysis/statistics.md) |
| few trials, few patients | [docs/analysis/sensitivity.md](../docs/analysis/sensitivity.md), [injection.md](../docs/analysis/injection.md) |
| contribute | [CONTRIBUTING.md](../CONTRIBUTING.md) |

Feedback form: [link to add].
