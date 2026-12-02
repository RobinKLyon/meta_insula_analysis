# preprocessing

The numbered steps that take each recording from the raw file to an iEEG-BIDS dataset, band envelopes and epochs.

1. Copy `template_cfg.py` to `cfg.py` (not committed) and fill it in. It lists every setting, with
   its explanation and its default. The whole pipeline depends on this file: consider each parameter
   carefully, fill it in once at the beginning of the study and do not change it afterwards, or the
   data may have to be preprocessed again.
2. Run `check_config.py`: it reports what is wrong in `cfg.py`, the preproc table and the files they
   name, in seconds, before anything is processed.
3. Run the steps in order, from this folder, in the `seegma` environment ([docs/install.md](../docs/install.md)).
   A recording that fails is logged and skipped; the summary at the end lists it.

| recording | order |
|---|---|
| with a task | `step01` → `step02` → `step03` → `step04` → `step05_B` → `step06` (a task recorded during sleep, `cfg.sleep_task = True`: `step05_A` before `step05_B`) |
| without a task (a sleep night) | `step01` → `step03` → `step04` → `step05_A` → `step05_B` → `step06` |

`concatenate_behavior.py` (a behavioural log per block) runs before `step02`.
`create_anatomy_file_from_vera.py` builds an anatomy file from a VERA output, for patients localised
with VERA.

Documentation: [docs/preprocessing](../docs/preprocessing/README.md); a first run on synthetic
data, and what a sleep night needs: [docs/first_run.md](../docs/first_run.md). Long runs on the server:
[docs/server_jobs.md](../docs/server_jobs.md#the-long-steps). Open issues: the [gricad issues](https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma/-/issues).

`functions/` holds the study bookkeeping the steps share (paths, channel declarations, the
electrode names window, step03 and step04's inputs); the signal work is in `library/seegma/`.
`FileReader.py` reads BCI2000 `.dat` files (GPL, see [licenses](../licenses/README.md)).
