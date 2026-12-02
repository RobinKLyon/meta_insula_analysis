# sEEGma documentation

The localisation makes each patient's anatomy file; the preprocessing reads it and turns each
recording into an iEEG-BIDS dataset and epochs; the analysis library works on the result.

New to sEEGma: [install.md](install.md), then [a first run](first_run.md), then the part you need:
[localisation](localisation/README.md), [preprocessing](preprocessing/README.md),
[analysis](analysis/README.md).

<!-- site:skip -->

Before running anything on big-volta, big-meta or another shared server, read
[server.md](server.md); it also covers the sEEGma installed there.

<!-- /site:skip -->

```
docs/
├── install.md                 the seegma environment, FreeSurfer, VS Code, WSL
├── first_run.md               four first runs: a task recording, a sleep night, a localisation, a group analysis
├── cli.md                     the help of seegma-intake, seegma-localise and seegma-preproc (generated)
├── make_cli.py                writes cli.md
├── server.md                  the lab servers: disk, cores, tmux and rsync, git; the shared sEEGma
├── server_jobs.md             the long steps on a server (a night read from the vault or copied in, recon_all); FreeSurfer, the vault
├── server_check.sh            load, memory, disks and your jobs on a server, in one command
├── localisation/
│   ├── README.md              making the anatomy file of a patient
│   ├── reference.md           sites, configuration keys, electrode models, limits, files written
│   ├── technical_details.md   how each step works, the accuracy measured, the numbers from single patients
│   ├── viewer.md              the contacts in the browser, and naming the electrodes by hand
│   └── img/
├── preprocessing/
│   ├── README.md              the steps, cfg.py, outputs
│   ├── intake.md              the pseudonymised copy of the raw data, before step01 (seegma-intake)
│   ├── technical_details.md   what each step does exactly, and why
│   ├── settings.md            every setting of cfg.py: its default, the steps that read it, one line (generated)
│   ├── make_settings.py       writes settings.md
│   ├── constants.md           the constants of the methods, and where each one is
│   ├── functions.md           the functions step01 calls, and where each one is
│   └── upgrade.md             extending the pipeline: adding a data format
├── analysis/
│   ├── README.md              modules, quick start, common errors
│   ├── technical_details.md   the reasons behind the defaults, the simulations and the numbers the pages summarise
│   ├── tutorial.md            a whole analysis on synthetic data, read step by step
│   ├── tutorial.py            the script it reads (python docs/analysis/tutorial.py)
│   ├── from_pipeline.md       from the files the preprocessing wrote to a contrast over patients (from_pipeline.py)
│   ├── decisions.md           which baseline, test and correction for each kind of study
│   ├── alignment.md … statistics.md   one page per topic
│   ├── baselines.py … sensitivity.py   the scripts behind the numbers of their pages
│   ├── make_figures.py        draws img/
│   └── img/
├── slides/                    lab-meeting slides as .svg: one overview, one per part (make_slides.py draws them, .pdf and .png too)
├── PROVENANCE.md              where each tool came from and what changed on the way
├── _quarto.yml, index.qmd, 404.qmd   the website (Quarto): which pages it renders, its landing page, its page for a missing address
├── _site/, reference/, objects.json   the website as built (generated, not in git)
├── site/                      what only the website needs: link filter, API reference builder, styles
└── img/                       the logo (a light and a dark variant for the website)
```

Outside `docs/`: the electrode-model catalogues in `localisation/electrode_models/`, the workshop
exercises in [tutorial/](../tutorial/README.md), and the measurements against references (IED
detectors, sleep scoring) with their scripts in [benchmarks/](../benchmarks/README.md).

## Words

The code and the prose sometimes use different words for the same thing.

| word | means |
|---|---|
| contact | one recording site of an electrode (`A1`) |
| channel | one recorded signal: a contact against the reference, or, after step05_B, a bipolar pair of neighbouring contacts (`A1-A2`). The analysis library works on bipolar channels |
| electrode | the implanted probe and its row of contacts, named by letters (`A`, `OF'`) |
| lead, shaft, tube | the localisation's words for an electrode at three moments: a *shaft* is a row of contacts detected in the CT, not yet named; a *lead* is an electrode as the naming reference describes it (name, number of contacts, model), to which shafts are matched; a *tube* is the metal of a lead whose contacts the CT cannot separate. In the analysis, `shaft` remains in `channel_adjacency(mode="shaft")`: the channels that are neighbours on one electrode |
| subject, patient | the same person. Tables, arguments and BIDS names say `subject` (`sub-01`); the prose says patient |
| session, run, task | as in BIDS: a session is one visit or night (`ses-01`), a run one recording of a task within it (`run-01`), a task one paradigm with its own triggers and its own `cfg.py` |
| region, ROI | a group of channels tested together at the group stage, the `roi` column of `channel_table` |
| epoch, trial | a trial is one repetition of the task; an epoch is the signal cut around one of its events. In sleep, an epoch is one 30 s window of the night |

## Names in the code

Function names use British spelling (`baseline_normalise`, `analyse_triggers`,
`generalisation_matrix`), except the `cfg.py` keys that existing configurations use
(`analyze_events_timings`, `min_inter_bloc`) and the `color` arguments of figures, which follow
matplotlib.

An argument has the same name everywhere: `sfreq` (Hz), `ch_names`, `times` (s), `n_perms`, `seed`,
`alpha`, `config` (a dataclass of thresholds; `cfg` is only ever `preprocessing/cfg.py`). In
`seegma.connectivity`, `seed` and `target` are the two sets of channels, so the random seed is
`random_state` there.

Group tests start with `group_` (`group_signflip`, `group_signflip_time`, `group_lmm`), and the
sign-flip functions contain `signflip` (`signflip_p`, `signflip_fwe`, `signflip_floor`). A p-value
is named for what it is: `p_signflip` (one region, uncorrected), `p_fdr`, `p_fwe`, `p_perm` (label
permutation), `p_wald` and `p_satterthwaite` (from a model). Earlier names: [CHANGELOG_archive.md](../CHANGELOG_archive.md).
