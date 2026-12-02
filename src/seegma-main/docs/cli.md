# Command-line tools

<!-- Written by docs/make_cli.py from the parsers of the tools: do not edit, run the script
     again. -->

The `seegma` environment installs three commands. `--help` prints what follows, for a tool
(`seegma-preproc --help`) or one of its commands (`seegma-preproc run --help`).

| command | what it does | guide |
|---|---|---|
| [`seegma-intake`](#seegma-intake) | Make a pseudonymised copy of a study's raw data before step01 | [Intake](preprocessing/intake.md) |
| [`seegma-localise`](#seegma-localise) | Localise and name the sEEG contacts from a CT and a T1 MRI, one TOML config per subject | [Localisation](localisation/README.md) |
| [`seegma-preproc`](#seegma-preproc) | Run the preprocessing steps from one command, on this computer or on a server through ssh | [Preprocessing](preprocessing/README.md) |

## seegma-intake

```text
usage: seegma-intake [-h] {recordings,images,scan} ...

Make a pseudonymised copy of a study's raw data before step01.
Example: seegma-intake recordings SRC DST --private DIR --names names.txt
The console names only pseudonyms; the private folder holds the key and the log.
Details: docs/preprocessing/intake.md.

positional arguments:
  {recordings,images,scan}
    recordings          copy the recordings, the preproc table and text files under pseudonyms
    images              copy NIfTI files, DICOM folders (converted to NIfTI) and JSON sidecars under
                        pseudonyms
    scan                search the staged folder for original identifiers and names

options:
  -h, --help            show this help message and exit
```

### seegma-intake recordings

```text
usage: seegma-intake recordings [-h] --private PRIVATE [--names NAMES] [--overwrite]
                                [--allow-ext [ALLOW_EXT ...]]
                                src dst

Copy the recordings, the preproc table and text files under pseudonyms, then scan the copy.

positional arguments:
  src                   source folder: one folder per subject, named by its original identifier
  dst                   staged folder to write: the study's new data_path

options:
  -h, --help            show this help message and exit
  --private PRIVATE     private folder for key.csv, files.csv and the log; keep it where no AI
                        assistant works
  --names NAMES         text file of names to search for, one per line
  --overwrite           replace staged files that already exist
  --allow-ext [ALLOW_EXT ...]
                        extensions to copy unchanged and unchecked, e.g. .mat
```

### seegma-intake images

```text
usage: seegma-intake images [-h] --private PRIVATE [--names NAMES] [--overwrite]
                            [--allow-ext [ALLOW_EXT ...]] [--deface]
                            src dst

Copy NIfTI files, DICOM folders (converted to NIfTI) and JSON sidecars under pseudonyms, then scan
the copy.

positional arguments:
  src                   source folder: one folder per subject, named by its original identifier
  dst                   staged folder to write: the study's new data_path

options:
  -h, --help            show this help message and exit
  --private PRIVATE     private folder for key.csv, files.csv and the log; keep it where no AI
                        assistant works
  --names NAMES         text file of names to search for, one per line
  --overwrite           replace staged files that already exist
  --allow-ext [ALLOW_EXT ...]
                        extensions to copy unchanged and unchecked, e.g. .mat
  --deface              remove the face of each T1 with FreeSurfer's mideface (the face only; ears,
                        forehead and back of the head kept)
```

### seegma-intake scan

```text
usage: seegma-intake scan [-h] --private PRIVATE [--names NAMES] dst

Search the staged folder for original identifiers and names.

positional arguments:
  dst                staged folder to search

options:
  -h, --help         show this help message and exit
  --private PRIVATE  private folder of the copy: its key.csv and names_found.csv say what to search
                     for
  --names NAMES      text file of names to search for, one per line
```

## seegma-localise

```text
usage: seegma-localise [-h] command ...

Localise and name the sEEG contacts from a CT and a T1 MRI, one TOML config per subject.
Example: seegma-localise init --site brno -o sub-101.toml, edit the paths, then check and run it.
Help on a command: seegma-localise <command> --help. Details: docs/localisation/README.md.

positional arguments:
  command
    init      write a commented config template for a site
    check     validate configs and their inputs before a long run
    run       run the pipeline; steps already done are skipped
    qc        rebuild the QC report
    cohort    write a summary table and figures across subjects
    view      show and name the contacts in the browser; several configs: the cohort in MNI

options:
  -h, --help  show this help message and exit
```

### seegma-localise init

```text
usage: seegma-localise init [-h] --site {brno,grenoble,grenoble-intranat,rosa,uab} -o OUTPUT
                            [--overwrite]

Write a commented config template for a site.

options:
  -h, --help            show this help message and exit
  --site {brno,grenoble,grenoble-intranat,rosa,uab}
                        site whose template to write
  -o OUTPUT, --output OUTPUT
                        config file to write
  --overwrite           replace the file if it exists
```

### seegma-localise check

```text
usage: seegma-localise check [-h] configs [configs ...]

Validate configs and their inputs before a long run.

positional arguments:
  configs     subject config files (.toml)

options:
  -h, --help  show this help message and exit
```

### seegma-localise run

```text
usage: seegma-localise run [-h] [--steps STEP [STEP ...]] [--skip STEP [STEP ...]] [--force]
                           [--jobs JOBS]
                           configs [configs ...]

Run the pipeline. Steps already done are skipped (qc and benchmark always run).
Steps: inputs brainmask coregister detect shafts name recon_all hcp anat qc benchmark.

positional arguments:
  configs               subject config files (.toml)

options:
  -h, --help            show this help message and exit
  --steps STEP [STEP ...]
                        steps to run (default: all)
  --skip STEP [STEP ...]
                        steps to leave out, e.g. recon_all
  --force               recompute steps that are already done
  --jobs JOBS           subjects run at once, one process each: the cores you use divided by
                        freesurfer.threads (recon_all's cores per subject)
```

### seegma-localise qc

```text
usage: seegma-localise qc [-h] configs [configs ...]

Rebuild the QC report.

positional arguments:
  configs     subject config files (.toml)

options:
  -h, --help  show this help message and exit
```

### seegma-localise cohort

```text
usage: seegma-localise cohort [-h] -o OUTPUT configs [configs ...]

Write a summary table and figures across subjects.

positional arguments:
  configs               subject config files (.toml)

options:
  -h, --help            show this help message and exit
  -o OUTPUT, --output OUTPUT
                        output folder
```

### seegma-localise view

```text
usage: seegma-localise view [-h] [--mni-atlas NAME=VOLUME[:TABLE]] [--port PORT] [--no-browser]
                            configs [configs ...]

Show and name the contacts in the browser; several configs: the cohort in MNI.
Details: docs/localisation/viewer.md.

positional arguments:
  configs               <subject>_localisation.toml; several: the cohort in MNI, each subject in the
                        header menu

options:
  -h, --help            show this help message and exit
  --mni-atlas NAME=VOLUME[:TABLE]
                        an extra MNI152NLin2009cAsym label volume, with an optional table of `value
                        name [r g b]` lines; repeatable
  --port PORT           port (default 8766; 0: any free one)
  --no-browser          do not open the page (on a server: open it through the tunnel)
```

## seegma-preproc

```text
usage: seegma-preproc [-h] [--pipeline PIPELINE] command ...

Run the preprocessing steps from one command, on this computer or on a server through ssh.
Example: seegma-preproc run --config cfg_brno.py --steps all
Help on a command: seegma-preproc <command> --help. Details: docs/preprocessing/README.md.

positional arguments:
  command
    steps              list the steps and mark those a configuration needs
    check              check the configuration, the preproc table and the files they name
                       (check_config.py)
    run                run the chosen steps in pipeline order; the first that fails stops the rest
    status             show the study's tracking table (status.py)
    report             write the page of each recording and the study index (report.py)
    web                check, run and follow the steps from a browser page served on 127.0.0.1

options:
  -h, --help           show this help message and exit
  --pipeline PIPELINE  preprocessing/ folder to use (default: $SEEGMA_PIPELINE, else the one in this
                       checkout)
```

### seegma-preproc steps

```text
usage: seegma-preproc steps [-h] [-c CONFIG] [--host HOST] [--remote-pipeline REMOTE_PIPELINE]
                            [--remote-python REMOTE_PYTHON]

List the steps and mark those a configuration needs.

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        configuration whose steps to mark (default: $SEEGMA_CFG)
  --host HOST           server to run on, through ssh, from its shared installation
  --remote-pipeline REMOTE_PIPELINE
                        preprocessing/ folder on the server (default: /opt/seegma/preprocessing)
  --remote-python REMOTE_PYTHON
                        python on the server (default: /opt/seegma-env/bin/python)
```

### seegma-preproc check

```text
usage: seegma-preproc check [-h] [-c CONFIG] [--dry-run] [--host HOST]
                            [--remote-pipeline REMOTE_PIPELINE] [--remote-python REMOTE_PYTHON]

Check the configuration, the preproc table and the files they name (check_config.py).

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        configuration file (default: $SEEGMA_CFG, else preprocessing/cfg.py); with
                        --host, a path on the server
  --dry-run             print the commands, run nothing
  --host HOST           server to run on, through ssh, from its shared installation
  --remote-pipeline REMOTE_PIPELINE
                        preprocessing/ folder on the server (default: /opt/seegma/preprocessing)
  --remote-python REMOTE_PYTHON
                        python on the server (default: /opt/seegma-env/bin/python)
```

### seegma-preproc run

```text
usage: seegma-preproc run [-h] [-c CONFIG] [--dry-run] [--host HOST]
                          [--remote-pipeline REMOTE_PIPELINE] [--remote-python REMOTE_PYTHON]
                          --steps STEP [STEP ...] [--runs RUNS]

Run the chosen steps in pipeline order; the first that fails stops the rest.

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        configuration file (default: $SEEGMA_CFG, else preprocessing/cfg.py); with
                        --host, a path on the server
  --dry-run             print the commands, run nothing
  --host HOST           server to run on, through ssh, from its shared installation
  --remote-pipeline REMOTE_PIPELINE
                        preprocessing/ folder on the server (default: /opt/seegma/preprocessing)
  --remote-python REMOTE_PYTHON
                        python on the server (default: /opt/seegma-env/bin/python)
  --steps STEP [STEP ...]
                        01 02 03 04 05_A 05_B 06 (or 1, 5a, step03...), or all: every step the
                        configuration needs
  --runs RUNS           limit step03 and step06 to these runs, e.g. 01,03 (no other step takes it)
```

### seegma-preproc status

```text
usage: seegma-preproc status [-h] [-c CONFIG] [--dry-run] [--host HOST]
                             [--remote-pipeline REMOTE_PIPELINE] [--remote-python REMOTE_PYTHON]
                             [--step STEP] [--all]

Show the study's tracking table (status.py).

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        configuration file (default: $SEEGMA_CFG, else preprocessing/cfg.py); with
                        --host, a path on the server
  --dry-run             print the commands, run nothing
  --host HOST           server to run on, through ssh, from its shared installation
  --remote-pipeline REMOTE_PIPELINE
                        preprocessing/ folder on the server (default: /opt/seegma/preprocessing)
  --remote-python REMOTE_PYTHON
                        python on the server (default: /opt/seegma-env/bin/python)
  --step STEP           show the columns of one step instead of the dates
  --all                 show every row and column of the table
```

### seegma-preproc report

```text
usage: seegma-preproc report [-h] [-c CONFIG] [--dry-run] [--host HOST]
                             [--remote-pipeline REMOTE_PIPELINE] [--remote-python REMOTE_PYTHON]

Write the page of each recording and the study index (report.py).

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        configuration file (default: $SEEGMA_CFG, else preprocessing/cfg.py); with
                        --host, a path on the server
  --dry-run             print the commands, run nothing
  --host HOST           server to run on, through ssh, from its shared installation
  --remote-pipeline REMOTE_PIPELINE
                        preprocessing/ folder on the server (default: /opt/seegma/preprocessing)
  --remote-python REMOTE_PYTHON
                        python on the server (default: /opt/seegma-env/bin/python)
```

### seegma-preproc web

```text
usage: seegma-preproc web [-h] [--port PORT] [--no-browser] [--host HOST]
                          [--remote-pipeline REMOTE_PIPELINE] [--remote-python REMOTE_PYTHON]

Check, run and follow the steps from a browser page served on 127.0.0.1.

options:
  -h, --help            show this help message and exit
  --port PORT           port of the page (default: 8765)
  --no-browser          do not open a browser (on a server: open the page through an ssh tunnel)
  --host HOST           server the page can run on, through ssh; repeat for several
  --remote-pipeline REMOTE_PIPELINE
                        preprocessing/ folder on the server (default: /opt/seegma/preprocessing)
  --remote-python REMOTE_PYTHON
                        python on the server (default: /opt/seegma-env/bin/python)
```
