# Contributing to sEEGma

sEEGma is maintained by Nathan Faivre and Flore Boscher (LPNC, Grenoble). Questions, bug reports
and changes are welcome from anyone.

## Questions and bugs

Open an issue on https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma/-/issues. Anyone
can have an account on the Grenoble GitLab: members of academic institutions log in with their
institutional credentials, others register.

A useful report gives the sEEGma version or commit (`git log -1`), the operating system, what was
run (the step, or the function and its arguments) and the error with its traceback. For the
preprocessing, the step's log holds all of it:
`<dest_dir>/<study>_bids/derivatives/<pipeline>/sub-XX/ses-YY/*_stepNN.log`. Copy the lines that
matter rather than attaching the whole log, and read them first: a log names the subject folders
(`CHU_ID`), the recordings and their paths, which may carry a hospital identifier or a date.

**Never put patient data in an issue**: no recording, image, anatomy file or table, no screenshot
showing a name, a hospital identifier or a date of birth, no file name built from them. If a bug
only shows on a patient's recording, describe it, or reproduce it on the synthetic data of
`tests/pipeline_data.py`.

## Setting up

This is for changing sEEGma, on your own computer. To run it on big-volta or big-meta, use the
shared installation instead ([docs/server.md](docs/server.md#the-shared-seegma-installation)): a
change reaches it once it is in `main`.

Install the `seegma` environment as [docs/install.md](docs/install.md) describes, then from the
repository root:

```bash
pip install -e . --no-deps
pytest
```

Every test passes; a skip names what it lacks (an optional package, or the AiED sample).

While working on a change, run the tests of what it touches (`pytest tests/test_<area>.py`), or two
options make the whole suite shorter (`pip install pytest-xdist` for the second):

```bash
pytest -m "not slow"                  # leaves out the tests of 10 s or more: the simulations, the pipeline
pytest -n auto --dist loadscope       # the whole suite on every core, a test module per worker
```

The slow tests check what matters most (that a statistical test holds its level, that the pipeline
runs end to end), and the whole suite is run by gricad's pipeline (`.gitlab-ci.yml`) on every push,
in the environment of `environments/seegma-linux-64.lock.yml`: there is no need to run it all before
a commit, but a change goes into `main` only once that pipeline is green. Its result is on the
commit's page and under Build > Pipelines. A red pipeline on `main` is fixed before anything else
goes in.

Working on a shared server (big-volta, big-meta)? Its rules, and those of git on it, are in
[docs/server.md](docs/server.md).

## Proposing a change

`main` is the stable version, the one a study is run with; `dev` is where changes come together and
it is merged into `main` once the pipeline is green and the documentation matches the code. A small change
is committed to `dev` by the maintainers; a larger one, and anything from an outside contributor, is
a branch from `dev` and a merge request against `dev`, with what it changes and why. Either way, the
pipeline is green before the change goes in.

What a change is expected to follow:

- **Tests.** A new analysis function carries a runnable example in its docstring (the test suite
  runs them); a change to the pipeline keeps `tests/test_pipeline_smoke_night.py` and `tests/test_pipeline_smoke.py` passing, and comes with
  a test of its own when it changes what a step decides.
- **The configuration stays in the steps.** In `preprocessing/`, only the step scripts read
  `cfg.py`; the functions take what they need as arguments (`func.Layout.from_cfg(cfg)`,
  `func.ChannelRules.from_cfg(cfg)`...). The library (`library/seegma`) reads no configuration at
  all.
- **Where a function goes.** In the library if an analysis outside the pipeline could use it; in
  `preprocessing/functions/` if it is the pipeline's own bookkeeping (paths from the preproc table,
  step logs, dialogs). A step script calls the second as `func.name` (each module lists them in its
  `__all__`) and imports the first from `seegma`, never through `func`.
- **Code from elsewhere.** Only under a licence compatible with the project's (MIT), with an entry in
  [docs/PROVENANCE.md](docs/PROVENANCE.md) saying where it came from and what changed, and its
  licence in [licenses/](licenses/README.md) when it is not MIT.
- **Documentation.** Short, plain and factual. Run every snippet before documenting it, and quote
  its real output; say so plainly of a command that could not be run.
- **Changelog.** A change a user can see gets an entry at the top of "Unreleased" in
  [CHANGELOG.md](CHANGELOG.md): the date, what changed, the settings, files and functions it
  touches, by name, and the mark *Results change* (rerunning on the same data gives another output:
  say which) or *Results do not change*. A few lines at most: the reasons, the measurements and the
  recordings it was checked on go in the commit message, which `git log -S '<name>'` finds from a
  name of the entry. What a user must do before running again (a setting to rename, files to move,
  a step to run again) is also said, in a sentence, in the paragraph that opens the release: to
  upgrade is to read that paragraph.
- **Patient data never enters the repository**, test fixtures included: `.gitignore` excludes
  recordings, images and tables, and the localisation refuses to write inside the repository.
  Tests use synthetic data.
- **AI assistance.** Say in the commit message or the merge request when a change was written with
  an AI assistant (for example a `Co-Authored-By:` line), and review what it wrote as you would any
  other contribution.

## Licence

sEEGma is released under the MIT licence ([LICENSE](LICENSE)); a contribution is accepted under the
same licence. A few files from other projects keep their own: see [licenses/](licenses/README.md).
