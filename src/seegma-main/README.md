<p align="center"><img src="docs/img/seegma_wordmark_blue.svg" alt="sEEGma" width="420"></p>

sEEGma (sEEG Mapping and Analysis) takes intracranial EEG (sEEG, ECoG) from the CT and the raw
recording to the analysis: it localises the electrodes, turns each recording into an iEEG-BIDS
dataset, and provides the analysis tools. Code name: `seegma`.

## What is where

| folder | what it holds | how you use it |
|---|---|---|
| `localisation/` | `generate_anatomy_file.py`, its configuration template, and `electrode_models/` (the electrode catalogues, one per manufacturer) | run once per patient (the script, or the command `seegma-localise`): CT + T1 → anatomy file (contact names, positions, labels) |
| `preprocessing/` | the numbered steps `step01` … `step06`, configuration templates, `functions/` | run once per recording (the scripts, or the command `seegma-preproc`): raw file → cleaned EDF → triggers → bad channels → BIDS → sleep stages (a night) → envelopes and epochs → bad epochs |
| `library/seegma/` | the `seegma` package | imported by the two folders above, and by your analyses (`import seegma`) |
| `docs/` | the documentation, one folder per part, with a tutorial on synthetic data | start below |
| `tutorial/` | the workshop: handout, facilitators' plan and the scripts of its exercises, on synthetic data | follow `tutorial/README.md` from the root of the clone |
| `benchmarks/` | the scripts that measured the detectors and the sleep scoring against references, and their results | read `benchmarks/README.md` |
| `environments/` | the `seegma` conda environment, per operating system | install once |
| `licenses/` | the licences of the code taken from other projects | read before redistributing |
| `tests/` | the test suite (`pytest`) | run after a change |

The anatomy file made by `localisation/` is read by `preprocessing/`, whose BIDS dataset the
analysis library works on.

## Install, and a first run

Install on your computer with [docs/install.md](docs/install.md): one conda environment from the
lock file of your system, FreeSurfer for the localisation, Windows and WSL. Then
[docs/first_run.md](docs/first_run.md): a task recording on synthetic data in under a minute, a
sleep night, a first localisation, a first group analysis.

## On a server

The long steps run on the lab servers (big-volta, big-meta), where sEEGma is already installed.
Read [docs/server.md](docs/server.md) before your first job. In short: use the shared sEEGma in
`/opt/seegma` as it is (`conda activate /opt/seegma-env`; no clone or environment of your own), work
only in your own folder of `/scratch`, `/data1` or `/data2`, keep only hot data, check the load
first, run in `tmux`, and never push data to git.

## Documentation

Start at [docs/README.md](docs/README.md), the map of the documentation; it also points to the
workshop ([tutorial/](tutorial/README.md)) and the [benchmarks](benchmarks/README.md). Where each
tool came from: [docs/PROVENANCE.md](docs/PROVENANCE.md). What changed between versions, and which
changes alter results: [CHANGELOG.md](CHANGELOG.md). Most library functions carry a runnable example
in their docstring (`help(band_power)`), run by the test suite.

## Contributing

Questions, bugs and changes: [CONTRIBUTING.md](CONTRIBUTING.md). In short: keep `pytest` green,
add a docstring example to any new analysis function, record code taken from another project in
[docs/PROVENANCE.md](docs/PROVENANCE.md), and never let patient data into the repository or an
issue.

Repository: https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma.

## Licence and citation

MIT ([LICENSE](LICENSE)). A few files come from other projects and keep their own licence: the
spike detectors `library/seegma/preprocess/ied_aied.py` (MIT) and `ied_janca.py` (Apache 2.0); the
sleep scoring in `library/seegma/sleep/` (`sleepseeg.py`, `features.py`, `model.py` and the models),
translated from SleepSEEG (N. von Ellenrieder, CC BY 4.0); and `preprocessing/FileReader.py` (GPL
3.0 or later), which reads BCI2000 `.dat` recordings for the pipeline and is not part of the
installable package. Their licences, and what they mean for the pipeline:
[licenses/](licenses/README.md).

To cite sEEGma, use [CITATION.cff](CITATION.cff).
