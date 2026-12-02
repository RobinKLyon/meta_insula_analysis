# The long steps on a lab server

Commands for the long steps on big-volta or big-meta, then FreeSurfer and the secure vault. Read
[server.md](server.md) first.

## The long steps

Worth a server: step01, step03, step05_B and step06 on a sleep night (tens of GB read and written,
AiED on every contact, hours on one core), and `recon_all` (1-3 h per patient). The commands apply
unchanged to both servers.

A night takes one of two routes:

1. [read from the vault](#preprocessing-a-night-read-from-the-vault): nothing is copied in, every
   step runs on the server, and only what needs a window is done on a PC. Prefer it; it has not been
   run end to end yet.
2. [the copy route](#preprocessing-the-copy-route), for a night on your PC: copy in, run in `tmux`,
   bring the result back, delete the data, for step01 then step06. Tested on big-volta.

`recon_all` follows the copy route. A step of minutes can be started from your PC with
[`seegma-preproc run --host`](#from-your-pc-seegma-preproc-on-a-server).

### Rules

| what | where on the server |
|---|---|
| the code and its environment | the shared installation (`/opt/seegma`, `/opt/seegma-env`), used as it is |
| your configuration `cfg.py` | `/scratch/<login>/<study>/cfg/` |
| recordings read from the vault | `/mnt/securevault/...`, read where they are (`cfg.data_path`), never copied |
| recordings copied in, EDF copies, BIDS output | `/scratch/<login>/...` |
| localisation images and reconstructions | `/scratch/<login>/localisation/` while it runs, then deleted |

Delete patient data from the server as soon as the result is back. Before pasting a command, look
at the prompt: `<you>@DESKTOP-...` is your PC (Ubuntu/WSL terminal), `<login>@big-volta` a server.
In every new terminal of your PC, name the server:

```bash
SERVER=big-volta                 # or big-meta
```

### Once per machine

ssh in WSL uses its own keys: copy the Windows key of the server and the `config` that names it.

```bash
mkdir -p ~/.ssh
cp /mnt/c/Users/<you>/.ssh/<key of the server> /mnt/c/Users/<you>/.ssh/config ~/.ssh/
chmod 700 ~/.ssh && chmod 600 ~/.ssh/<key of the server> ~/.ssh/config
ssh $SERVER hostname
```

### Once per account on the server: your own clone (only if you must)

Nothing is needed per account: use [the shared installation](server.md#the-shared-seegma-installation)
and bring only your configuration. Clone sEEGma only to try a change to the code before it is
pushed, and ask Nathan first.

```bash
ssh $SERVER
git clone git@gricad-gitlab.univ-grenoble-alpes.fr:lpnc-nfaivre/seegma.git ~/seegma
cd ~/seegma
conda create -n seegma --override-channels -c conda-forge --file environments/seegma-linux-64.explicit.txt
conda activate seegma
pip install --no-deps -r environments/seegma-linux-64.pip.txt
pip install -e . --no-deps
```

The clone needs the server's [GitLab key](server.md#git-on-a-server). `--override-channels` gets
around big-volta's conda, which forces the `defaults` channels and refuses `conda env create`. In
the commands below, replace `/opt/seegma` and `/opt/seegma-env` by `~/seegma` and `seegma`.

### Preprocessing: a night read from the vault

`data_path` names the night's folder in the [vault](#the-labs-secure-vault), which the steps only
read, and `dest_dir` a folder of yours on `/scratch`. This route has not been run end to end yet:
tell Nathan what the first night needs changed.

**The configuration**, with the preproc table, goes in `/scratch/<login>/<study>/cfg/`. Besides what
a night needs ([first_run.md](first_run.md#a-sleep-night)), set:

```python
data_path = r"/mnt/securevault/<path to the study>/"          # only read: <data_path>/<CHU_ID>/ses-XX/
dest_dir = r"/scratch/<login>/<study>/output/"                # everything the steps write
preproc_table = r"/scratch/<login>/<study>/cfg/preproc_table.csv"
anat_name_matching = 'file'      # no names window on a server: the table of names is filled in by hand
crop_manually = False            # no crop window
check_baseline = False           # no baseline window ('only' is for your PC, below)
```

Without a screen, step03 and step06 apply their automatic decision, to review later on a PC. An
anatomy file named by its full path in `anat_file` is read where it is.

**The electrode names.** step01 writes `<dest_dir>/sub-XX/sub-XX_electrode_names.csv` and copies
nothing of a subject until every row is decided: write `yes`, `no` or `ignored` in its `validated`
column ([electrode names](preprocessing/README.md#electrode-names)), on the server or on your PC
(with its figure), then run step01 again.

**Run** on the server (set the variables inside the tmux session, which does not inherit them):

```bash
tmux new -s <login>-night
conda activate /opt/seegma-env
export MPLBACKEND=Agg; unset DISPLAY
mkdir -p /scratch/$USER/tmp; export TMPDIR=/scratch/$USER/tmp
findmnt /mnt/securevault                         # the vault is mounted
git -C /opt/seegma log -1 --format='%h %cd'      # note the version with the result
CFG=/scratch/$USER/<study>/cfg/cfg.py
STEPS=/opt/seegma/preprocessing
python $STEPS/check_config.py --config $CFG
python $STEPS/step01_clean_and_export_edf.py --config $CFG
python $STEPS/step03_check_channels_quality.py --config $CFG
python $STEPS/step04_create_bids_dataset.py --config $CFG
python $STEPS/step05_A_score_sleep_stages.py --config $CFG
python $STEPS/step05_B_referencing_filtering.py --config $CFG
python $STEPS/step06_check_epochs_quality.py --config $CFG
```

`seegma-preproc run --config $CFG --steps all` runs the same steps and stops at the first failure.
The logs are under `<dest_dir>/<study>_bids/derivatives/`, one per recording and step
(`*_step03.log`).

**step03 is the long step**: hours for a night of 100 contacts on one core; `cfg.n_jobs` sets its
cores ([server.md](server.md#cpu-and-memory-look-first-then-take-your-share)). AiED's weights are
fetched into `~/.cache/seegma` on first use ([install.md](install.md#optional-packages)); if the
server cannot fetch them, copy your PC's: `rsync -av ~/.cache/seegma/ $SERVER:~/.cache/seegma/`.
step06 then takes over the detection of step03 (`cfg.force_ied_epochs = False`).

**On a PC**, for what needs a window: bring `dest_dir` back, with its dates (`rsync -rt`, to a Linux,
macOS or WSL-Ubuntu disk), and point the PC configuration's `dest_dir` at it. The steps recognise an
input by its size and modification time (`file_fingerprint`): without dates, step03 on the PC
detects the IEDs again, for hours. The PC's `data_path` must show the session folders the server
read: the vault, or the empty files of
[*A night whose files the preproc table does not list*](#preprocessing-step06-on-a-sleep-night).

- Bad channels: run step03 with `visual_inspection = True` and answer **No** to marking them again:
  the viewer opens on the server's decision. If they change, run step04 and the later steps again.
- Baseline: `check_baseline = 'only'` makes step05_B show each night's baseline and compute nothing.
  A period drawn there is kept in `<session>_baseline_marked.tsv`: send it to the same folder on the
  server, where the next step05_B takes it. To check the baseline before the envelopes are computed,
  stop the server after step05_A.
- Bad epochs: as in [*Check by eye on your PC*](#preprocessing-step06-on-a-sleep-night).

Then `rm -rf /scratch/$USER/<study>` on the server.

### Preprocessing: the copy route

For a night on your PC and not in the vault: the recordings go to the server for step01, the EDF
copies come back, steps 03 to 05_B run on your PC, and step06 goes to the server with what it reads.
In the commands, `SUBJECT` is the subject's data folder (its CHU_ID) and `SUB` its name in the
outputs (`sub-XX`).

### Preprocessing: step01 on a sleep night

**Decide the electrode names on your PC first**: run step01 there until
`<dest_dir>/sub-XX/sub-XX_electrode_names.csv` holds a decision on every row (or the figure exists,
when nothing needed deciding). **Check the room**: `du -sh $DATA/$SUBJECT/*/*` on your PC,
`df -h /scratch` on the server; send one night at a time.

**Copy** (on your PC; set the variables in every new terminal):

```bash
SUBJECT=<CHU_ID>                         # the subject's data folder
SUB=sub-XX                               # the subject in the outputs
DATA=/mnt/e/<study>                      # cfg.data_path, the Ubuntu way; only /, never a backslash
OUT=/mnt/e/<study>/output                # cfg.dest_dir
WORK=/scratch/<login>/<study>            # the server's login
ssh $SERVER "mkdir -p $WORK/data $WORK/output/$SUB $WORK/cfg"
rsync -av --progress --partial $DATA/preproc_table.csv $SERVER:$WORK/data/
rsync -av --progress --partial $DATA/$SUBJECT/ $SERVER:$WORK/data/$SUBJECT/
rsync -av $OUT/$SUB/${SUB}_electrode_names.csv $SERVER:$WORK/output/$SUB/   # the names decided
rsync -av ~/<path to>/seegma/preprocessing/cfg.py $SERVER:$WORK/cfg/cfg.py
```

Copy too an anatomy file named by its full path in `anat_file`, and write its server path in the
table.

**Point `cfg.py` at /scratch and switch the windows off** (on the server):

```bash
WORK=/scratch/$USER/<study>
CFG=$WORK/cfg/cfg.py
sed -i "s|^data_path = .*|data_path = r\"$WORK/data/\"|" $CFG
sed -i "s|^dest_dir = .*|dest_dir = r\"$WORK/output/\"|" $CFG
sed -i "s|^anat_name_matching = .*|anat_name_matching = 'file'|" $CFG
sed -i "s|^crop_manually = .*|crop_manually = False|" $CFG
grep -E "^(data_path|dest_dir|anat_name_matching|crop_manually|include) =" $CFG
```

**Run** (on the server):

```bash
tmux new -s preproc
conda activate /opt/seegma-env
export MPLBACKEND=Agg; unset DISPLAY
git -C /opt/seegma log -1 --format='%h %cd'      # note the version with the result
python /opt/seegma/preprocessing/step01_clean_and_export_edf.py --config $CFG
```

*Ctrl+B* then *D* detaches; `tmux attach -t preproc` comes back. The log:
`tail -f $WORK/output/*_bids/derivatives/*/sub-*/ses-*/*_step01.log`.

**Bring the output back**, EDF copies in `$WORK/output/$SUB/ses-XX/` included (on your PC; from the
lab if possible: from outside the campus the link runs at a few hundred kB/s). Use `-r`, not `-a`:
WSL cannot set dates on a Windows drive.

```bash
until rsync -rvh --progress --append-verify --size-only -e 'ssh -x' $SERVER:$WORK/output/ $OUT/
do echo "cut, resuming in 60 s"; sleep 60; done
ls -lh $OUT/$SUB/*/*.edf
ssh $SERVER "rm -rf $WORK/data/$SUBJECT"
```

step03 and its IED detection (hours for a night) then run on your PC: without their dates, the
copies would not match a detection made on the server. To have the server detect the IEDs, use
[the vault route](#preprocessing-a-night-read-from-the-vault).

### Preprocessing: step06 on a sleep night

The server measures every 30 s epoch and detects the IEDs with AiED (the detection of step03,
`<run>_ied-<tag>_*_contacts.tsv`, is not copied, so step06 says it cannot take it over). It saves
both beside the signal, named after its set `SS` (`<run>_bipolar-SS_ied-<tag>_detections.tsv`,
`<run>_bipolar-SS_epoch_measures.npz`), and your PC reads them back for the check by eye. The
commands are given for one run (`--runs 01`, to try settings) and for the whole night.

**torch.** AiED needs `torch`, which the shared environment holds:

```bash
conda activate /opt/seegma-env
python -c "import torch, torchvision; print(torch.__version__)"     # 2.10.0
```

To add it to an environment that lacks it, use the CPU index (from PyPI, Linux's torch pulls some
3 GB of CUDA):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**Copy** (on your PC; set the variables in every new terminal):

```bash
SUB=sub-XX                               # the subject in the outputs
WORK=/scratch/<login>/<study>            # the server's login
OUT=/mnt/e/<study>/output                # cfg.dest_dir, the Ubuntu way
DATA=/mnt/e/<study>/data                 # cfg.data_path
DERIV=<study>_bids/derivatives/ieeg_preproc/$SUB/ses-01/ieeg
SLEEP=<study>_bids/derivatives/sleep_scoring/$SUB/ses-01/ieeg
SS=01                                    # the last set of the night, step05_B (<run>_bipolar-SS_raw.fif)
ssh $SERVER "mkdir -p $WORK/cfg $WORK/data $WORK/output/<study>_bids/$SUB $WORK/output/$DERIV $WORK/output/$SLEEP ~/.cache/seegma"
rsync -av $DATA/preproc_table.csv $SERVER:$WORK/data/
rsync -av $OUT/<study>_bids/dataset_description.json $OUT/<study>_bids/participants.tsv $SERVER:$WORK/output/<study>_bids/
# the configuration, and the weights of AiED (fetched on first use on your PC)
rsync -av /mnt/c/Users/<you>/<path to>/seegma/preprocessing/<cfg>.py $SERVER:$WORK/cfg/
rsync -av /mnt/c/Users/<you>/.cache/seegma/ $SERVER:~/.cache/seegma/
```

Then the subject's BIDS dataset: the `channels.tsv` of every run, and the EDF of each run judged.

```bash
# one run: every channels.tsv, the EDF of run 01 only
rsync -av --progress --include='*run-01_ieeg.edf' --exclude='*_ieeg.edf' $OUT/<study>_bids/$SUB/ $SERVER:$WORK/output/<study>_bids/$SUB/
# the whole night
rsync -av --progress $OUT/<study>_bids/$SUB/ $SERVER:$WORK/output/<study>_bids/$SUB/
```

And from the derivatives: the sleep stages, the bipolar signal of the last set of step05_B, the IEDs
already detected and the decisions already taken (the server numbers its own after them):

```bash
rsync -av $OUT/$SLEEP/*_sleepstages* $SERVER:$WORK/output/$SLEEP/   # the sets and their table
# one run
rsync -avm --progress --include='*/' --include="*run-01_bipolar-${SS}_raw*.fif" --include="*run-01_bipolar-${SS}_ied*" \
      --include="*run-01_bipolar-${SS}_bad_epochs*" --exclude='*' $OUT/$DERIV/ $SERVER:$WORK/output/$DERIV/
# the whole night
rsync -avm --progress --include='*/' --include="*_bipolar-${SS}_raw*.fif" --include="*_bipolar-${SS}_ied*" \
      --include="*_bipolar-${SS}_bad_epochs*" --exclude='*' $OUT/$DERIV/ $SERVER:$WORK/output/$DERIV/
```

`*_raw*.fif` takes every part of a signal over 2 GB (`_raw.fif`, `_raw-1.fif`...).

**A night whose files the preproc table does not list** (`ieeg_file` empty, the usual case). step06
takes its runs from the session folder, `<data_path>/<CHU_ID>/ses-01/`. Give the server the run
numbering (`<session>_runs.tsv`) and an empty file named after each recording: step06 takes the
numbering without opening them.

```bash
# your PC: the numbering, and the names of the recordings of the session folder
rsync -av $OUT/$DERIV/*_runs.tsv $SERVER:$WORK/output/$DERIV/
ls "<data_path>/<CHU_ID>/ses-01" > recordings.txt
scp recordings.txt $SERVER:/scratch/$USER/
# the server: one empty file per recording, ALL of them even to judge a few runs (a list that
# differs from _runs.tsv stops the session)
WORK=/scratch/$USER/<study>
mkdir -p "$WORK/data/<CHU_ID>/ses-01"
while read f; do touch "$WORK/data/<CHU_ID>/ses-01/$f"; done < /scratch/$USER/recordings.txt
ls "$WORK/data/<CHU_ID>/ses-01"
```

**Point the configuration at /scratch** (on the server):

```bash
WORK=/scratch/$USER/<study>
CFG=$WORK/cfg/<cfg>.py
sed -i "s|^data_path = .*|data_path = r\"$WORK/data/\"|" $CFG
sed -i "s|^dest_dir = .*|dest_dir = r\"$WORK/output/\"|" $CFG
grep -E "^(data_path|dest_dir|include|ied_aied_threshold) =" $CFG
```

Check `ied_aied_threshold`: a value never run on your PC detects the IEDs again.

**Run** (on the server):

```bash
tmux new -s step06
conda activate /opt/seegma-env
export MPLBACKEND=Agg; unset DISPLAY
git -C /opt/seegma log -1 --format='%h %cd'      # note the version with the result
STEP06=/opt/seegma/preprocessing/step06_check_epochs_quality.py
python $STEP06 --config $CFG --runs 01     # one run
python $STEP06 --config $CFG               # the whole night
```

Without a screen, the proposal of each run is applied as it is: one decision `-NN` per run. The log:
`tail -f $WORK/output/*_bids/derivatives/*/sub-*/ses-*/*_step06.log`.

**Bring the results back, then clean the server** (on your PC, with the same variables):

```bash
# one run
rsync -rvh --progress --size-only -e 'ssh -x' --include='*/' --include="*run-01_bipolar-${SS}_ied*" \
      --include="*run-01_bipolar-${SS}_bad_epochs*" --include="*run-01_bipolar-${SS}_epoch_measures*" --exclude='*' \
      $SERVER:$WORK/output/$DERIV/ $OUT/$DERIV/
# the whole night
rsync -rvh --progress --size-only -e 'ssh -x' --include='*/' --include="*_bipolar-${SS}_ied*" \
      --include="*_bipolar-${SS}_bad_epochs*" --include="*_bipolar-${SS}_epoch_measures*" --exclude='*' \
      $SERVER:$WORK/output/$DERIV/ $OUT/$DERIV/
ssh $SERVER "rm -rf $WORK"
```

**Check by eye on your PC** (`visual_inspection = True`): run step06 as usual, with or without
`--runs 01`. The log should say `IEDs read from ...` and `Measures of the epochs read from ...`.
Answer **No** to *Mark them again from the new proposal (viewer)?*: the viewer opens on the server's
decision; closed unchanged, it writes nothing, and changed, it makes the next decision. Earlier
decisions: `--decisions` ([step06](preprocessing/README.md#earlier-decisions)).

To try other settings without the viewer (`bad_epochs_min_ied`, say), in seconds:

```bat
set MPLBACKEND=Agg
python step06_check_epochs_quality.py --config <cfg>.py
```

### From your PC: seegma-preproc on a server

[`seegma-preproc`](preprocessing/README.md#running-the-steps) starts the scripts of the shared
installation on a server through ssh, with their output on your console:

```bash
seegma-preproc check --host big-volta --config /scratch/<login>/<study>/cfg/cfg.py
seegma-preproc run --host big-volta --config /scratch/<login>/<study>/cfg/cfg.py --steps 04 05_A
seegma-preproc status --host big-volta --config /scratch/<login>/<study>/cfg/cfg.py
```

It replaces the `ssh`, `conda activate` and `python` lines above, not the copies: `--config` is a
path on the server, and `ssh <host>` must log in with a key, without a password. `seegma-preproc web
--host big-volta` offers the same from a page. Stopping the command stops the step, so use it for
steps of minutes (check, status, step04, step05_A) and run steps of hours in `tmux` on the server.
It has only been tried on a server with `--dry-run`, which prints what would run.

### Localisation: recon_all

Set up your FreeSurfer licence first ([FreeSurfer](#freesurfer)), and run the quick steps on your PC
so that `<output_dir>/<subject>/<subject>_localisation.toml` exists. These commands were tested on
big-volta with the folder in the home, not yet with the folder on `/scratch`.

```bash
# your PC
SERVER=<login>@big-volta; DATA=/mnt/c/.../anatomie; OUT=/mnt/c/.../output     # or @big-meta
LOC=/scratch/<login>/localisation                                              # the server's login
for SUBJECT in <subject1> <subject2>; do
    ssh $SERVER "mkdir -p $LOC/data $LOC/output/$SUBJECT"
    rsync -av --progress $DATA/$SUBJECT/ $SERVER:$LOC/data/$SUBJECT/
    rsync -av $OUT/$SUBJECT/ $SERVER:$LOC/output/$SUBJECT/
done
```

```bash
# the server: point each TOML at the server's paths (retype DATA and OUT as on your PC)
DATA=/mnt/c/.../anatomie; OUT=/mnt/c/.../output
LOC=/scratch/$USER/localisation
for SUBJECT in <subject1> <subject2>; do
    TOML=$LOC/output/$SUBJECT/${SUBJECT}_localisation.toml
    sed -i "s|$DATA|$LOC/data|g; s|$OUT|$LOC/output|g" $TOML
    sed -i "s|^home = .*|home = \"$FREESURFER_HOME\"|" $TOML
    sed -i "s#^models = .*/localisation/\(configs\|electrode_models\)/#models = \"/opt/seegma/localisation/electrode_models/#" $TOML
    sed -i "s#^catalogue = .*/localisation/\(configs\|electrode_models\)/#catalogue = \"/opt/seegma/localisation/electrode_models/#" $TOML
    grep -E '^(ct|t1|output_dir|subjects_dir|home|models|implantation|catalogue|julich_brain) =' $TOML
done
tmux new -s recon
LOC=/scratch/$USER/localisation          # again: the tmux session does not inherit it
conda activate /opt/seegma-env; export MPLBACKEND=Agg; unset DISPLAY
for TOML in $LOC/output/*/*_localisation.toml; do seegma-localise check $TOML; done
seegma-localise run $LOC/output/*/*_localisation.toml --steps recon_all
```

The printed paths must be in full (`/scratch/<login>/localisation/...`), with no `$LOC`, `$HOME` or
`/mnt/c`. Retype by hand a volume of `[segmentations]` or an `atlases.julich_brain` given through
`extra` (the servers' Julich-Brain: [the machines](server.md#the-machines)); `seegma-localise check`
stops on a file it does not find. Count 1-3 h per subject; `--jobs 3` after `--steps recon_all` runs
three at a time ([cores](server.md#cpu-and-memory-look-first-then-take-your-share)). Progress:
`tail -f $LOC/output/freesurfer/logs/<subject>.log`.

```bash
# your PC: bring the reconstructions back
for SUBJECT in <subject1> <subject2>; do
    mkdir -p $OUT/freesurfer/$SUBJECT
    rsync -av --progress $SERVER:$LOC/output/freesurfer/$SUBJECT/ $OUT/freesurfer/$SUBJECT/
    grep END_TIME $OUT/freesurfer/$SUBJECT/scripts/recon-all.done   # must print a line: a failed run leaves a recon-all.done holding "1"
done
```

Then run `generate_anatomy_file.py` again on your PC with `steps = []` to write the anatomy files,
and `rm -rf /scratch/$USER/localisation` on the server.

### When a command fails

| message | cause |
|---|---|
| `Permission denied (publickey)` | ssh keys not copied into WSL (*Once per machine*) |
| step06: `No 'ieeg_file' in the preproc table ... and no folder ... to enumerate` | the recordings' folder is missing: copy `_runs.tsv` and make the empty files (*step06*, *A night whose files...*) |
| `change_dir "/home/<login>/..." failed` | the server path points at your home instead of `/scratch`: check `$WORK` |
| `mkdir ... failed: No such file or directory` | rsync creates only the last folder: run the `mkdir -p` line |
| `No such device` on `/mnt/e` | WSL lost the drive: `sudo umount /mnt/e; sudo mount -t drvfs E: /mnt/e`, or `wsl --shutdown` |
| `failed to set times`, `mkstemp ... Operation not permitted` | `-a` used when bringing files back: use `-r` |
| `naming.reference must be one of (...)` at `check` | the configuration is newer than the server's code (`git -C /opt/seegma log -1`): tell Nathan, or use the version of your own computer |
| `CondaToSNonInteractiveError` | conda's `defaults` channels: use the explicit route of *your own clone* |
| `freesurfer.home ... must point to a FreeSurfer 8 install`, or no licence | `export FREESURFER_HOME=/usr/local/freesurfer/8.2.0` and `export FS_LICENSE=$HOME/license.txt` ([FreeSurfer, below](#freesurfer)) |
| `... error while loading shared libraries: libitk...` or `libvtk...` | a FreeSurfer viewer or `dmri_*` tool that 26.04 cannot run ([FreeSurfer, below](#freesurfer)); not needed for `recon_all`. In `recon-all.log` itself, a library missing from `/usr/local/lib/freesurfer-itk53`: tell the maintainer |

## FreeSurfer

Both servers have FreeSurfer 8.2.0 (build `freesurfer-linux-ubuntu24_x86_64-8.2.0-20260314-d932c45`,
with the official update `patch_data_20260625`) in `/usr/local/freesurfer/8.2.0`, read-only; on
big-volta, `/usr/local/freesurfer` is a link to `/data1/freesurfer`. Leave `home` empty in the
`[freesurfer]` table of the localisation configuration and set `FREESURFER_HOME` (below), or write
the path in `home`; `seegma-localise check <subject>_localisation.toml` tells what is missing.

Each user needs a licence file: register (free, <https://surfer.nmr.mgh.harvard.edu/registration.html>),
keep `license.txt` in your home (`chmod 600 ~/license.txt`) and point `FS_LICENSE` at it. Only
`mri_synthstrip` and `mri_info` ran without one; take every other tool, `recon-all` included, as
needing it.

```bash
echo 'export FS_LICENSE=$HOME/license.txt' >> ~/.bashrc
echo 'export FREESURFER_HOME=/usr/local/freesurfer/8.2.0' >> ~/.bashrc
source ~/.bashrc
source $FREESURFER_HOME/SetUpFreeSurfer.sh
mri_coreg --help | head -2             # must print: USAGE: mri_coreg
```

The Ubuntu 24.04 build runs on 26.04, for which FreeSurfer publishes none. The tools that sEEGma
and `recon-all` call find all their libraries. 31 programs do not start (they need the rest of ITK
5.3, VTK 9.1 or the MATLAB runtime): `freeview`, the `dmri_*` tools, the nuclei and subfield
segmentations (`segmentNuclei`, `segmentSubject*`, `SegmentThalamicNuclei`) and a few `mris_*`.
`recon-all` calls none of them; look at a reconstruction on your own computer. The first `recon-all`
of a patient on 26.04 stopped after 5 minutes, at the bias-field correction
(`AntsN4BiasFieldCorrectionFs` and `AntsDenoiseImageFs` lacked `libITKCommon-5.3.so.1`); with the
libraries below, the same run went past that step.

For the maintainer: `apt` refuses the `.deb` on 26.04 (it pins glibc to 2.39), so it was unpacked
with `dpkg-deb -x`, and the 11 files of the official update copied after checking each against
FreeSurfer's published checksum (`recon-all` is one of them). Six ITK 5.3 libraries (`libitkvnl`,
`libitkvnl_algo`, `libitkv3p_netlib`, `libITKCommon`, `libitksys`, `libitkdouble-conversion`) come
from Ubuntu 24.04's `libinsighttoolkit5.3` (5.3.0-7build4, in apt's cache on big-volta), in
`/usr/local/lib/freesurfer-itk53`, registered in `/etc/ld.so.conf.d/freesurfer-itk53.conf` (identical SHA-256 on both servers). What a
program still lacks: `ldd $FREESURFER_HOME/bin/<program> | grep "not found"`.

## The lab's secure vault

Patient data lives in the lab's secure vault, a network share, mounted read-only on
`/mnt/securevault` on both servers (`findmnt /mnt/securevault`). No vault password is kept on a
server, so the mount is lost at every reboot; mount it again with the commands below, which need a
vault account and `sudo` (ask Nathan if you lack them). A server without `cifs-utils` needs it first:
`sudo apt-get install cifs-utils`.

The files appear owned by the account that mounted them and readable by every account (mode 0755;
for `0750`, add a group's `gid` to the options). The rules of [Disk](server.md#disk-hot-data-only)
apply to what you copy out.

```bash
sudo mkdir -p /mnt/securevault
sudo mount -t cifs //sum-lpnc-nas.u-ga.fr/SecureVault /mnt/securevault -o ro,vers=3.1.1,username=<vault-login>,uid=$(id -u),gid=$(id -g),forceuid,forcegid,file_mode=0755,dir_mode=0755,soft,nounix,serverino,mapposix,cache=strict,echo_interval=60,actimeo=1
```

`mount` asks for the password of `<vault-login>`, your vault account: type it there and nowhere else.
Leave the vault mounted, others use it; unmount it only after a mount made for a single need on a
machine nobody else uses:

```bash
sudo umount /mnt/securevault
```

If the mount hangs or times out, the server cannot reach the vault (the network, or a transfer from
your computer saturating the link): wait, and do not retry in a loop. Do not copy from the vault
while a large backup to it runs over a slow link.
