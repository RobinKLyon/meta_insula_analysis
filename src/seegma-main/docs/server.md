# Working on a shared server

The lab's servers, big-volta and big-meta, are shared: a job that takes every core slows everyone
down, and a full disk stops everyone's jobs. The rules below hold for any Linux server. The commands
of the long steps, FreeSurfer and the secure vault are in [server_jobs.md](server_jobs.md).

Before and after a job, run `bash /opt/seegma/docs/server_check.sh`: load, memory, disks, your
sessions and processes (add `du` for the size of your folders).

## The machines

| | big-volta | big-meta |
|---|---|---|
| cores, memory | 32, 251 GB | 24, 125 GB |
| where to work | `/scratch/<login>`, or the same under `/data1` or `/data2` | `/scratch/<login>` |
| the system disk (`/`, your home) | small: keep nothing there | small: keep nothing there |
| git | clones and pulls from the lab's GitLab over ssh, with its own key ([Git on a server](#git-on-a-server)) | the same |
| tools | `tmux`, `screen`, `rsync`, `git`, `htop`, `nice`, `ionice` | the same |
| system | Ubuntu 26.04 LTS | Ubuntu 26.04 LTS |
| MATLAB | not installed | R2023b: `matlab` and `mex`, with the Statistics, Optimization, Global Optimization, Signal Processing, Image Processing and Parallel Computing toolboxes |
| sEEGma | [shared installation](#the-shared-seegma-installation), to use as it is: `/opt/seegma` (code) and `/opt/seegma-env` (environment) | the same |
| FreeSurfer | [8.2.0](server_jobs.md#freesurfer) in `/usr/local/freesurfer/8.2.0` (a link to `/data1/freesurfer`), with your own licence file | 8.2.0 in `/usr/local/freesurfer/8.2.0`, the same |
| Julich-Brain 3.1 | `/data1/atlases/JulichBrain_3.1` (the EBRAINS package unzipped, with its `.zip` beside it), for `atlases.julich_brain` | `/scratch/nathan/atlases/JulichBrain_3.1`, the same |
| secure vault | [mounted](server_jobs.md#the-labs-secure-vault), read-only, on `/mnt/securevault`, until the machine reboots | the same |

MATLAB takes its licence from the university's network server, which serves R2023b and older only:
a newer release stops at `Licensing Error 83`. R2019a, the former installation, may differ from
R2023b in the last digits: compare an old output with a new one before mixing them.

On another server, use `nproc`, `free -g`, `df -h` and `which tmux rsync git`, and ask its
administrator which disk is for working data. Questions about access, room or a purge: Nathan
Faivre.

## Disk: hot data only

The servers are not backed up and their disks can be purged. Copy in what a computation needs,
compute, copy the result out, delete what you copied. The only copy of anything must be elsewhere:
for patient data, [the vault](server_jobs.md#the-labs-secure-vault). A night already there is not
copied at all ([a night read from the vault](server_jobs.md#preprocessing-a-night-read-from-the-vault)).

- Work in a folder of your own on a data disk: `/scratch/<login>/<study>`, or under `/data1` or
  `/data2` on big-volta for data that must stay for weeks. Never in your home: a full system disk
  stops every user.
- Keep only the nights or subjects being processed now: not the raw copy once the cleaned one
  exists, not last month's intermediate files.
- Before a transfer, compare the room (`df -h /scratch`) with the size of what you send (`du -sh`):
  a night and its cleaned copy take a little over twice the recording, plus the outputs. A full disk
  stops a job half-way, with truncated files.
- MNE, joblib and FreeSurfer can write tens of GB to `/tmp`, on the system disk. Before a heavy job:
  `mkdir -p /scratch/$USER/tmp` and `export TMPDIR=/scratch/$USER/tmp`.
- Caches in your home count too: `conda clean -a`, `pip cache purge`, `~/.cache`.
- The day the result is back, delete what you left (`du -sh /scratch/$USER/* 2>/dev/null`).
- Your files are readable by your group (`umask` 0002): run `chmod -R go-rwx /scratch/$USER/<study>`
  on a folder that holds a patient's recording. Never copy patient data to a personal account, a
  cloud drive or another machine.

## CPU and memory: look first, then take your share

```bash
nproc; uptime; free -g          # cores, load average (1, 5, 15 min), memory
htop                            # per user and per process; q to quit; F6 sorts by CPU or memory
ps -u $USER -o pid,etime,pcpu,pmem,args     # what you are running
```

A load average close to the number of cores means a busy machine. Use about the free cores minus
two, and check the memory: if one worker peaks at 20 GB, 6 workers need 120 GB. Measure the peak of
one run with `/usr/bin/time -v python ...` ("Maximum resident set size") before multiplying. A job
that exhausts the memory is killed, sometimes with someone else's. Never ask for all the cores
(`n_jobs=-1`, `--jobs -1`): it once nearly froze a lab machine.

| where | setting | what runs in parallel |
|---|---|---|
| analysis | `n_jobs` of `permutation_cluster_1samp`, `permutation_cluster_glm`, `responsive_channels`, `permutation_cluster_nulls`, `decode`, `time_resolved_auc_null`, `generalisation_matrix_null` | the permutations; same result as on one core: `decode(X, y, n_perms=1000, n_jobs=8)` |
| analysis | `n_jobs` of `detect_ieds_aied`, `detect_ieds_janca`, `detect_ieds_seeg` | the channels |
| localisation | `seegma-localise run <output_dir>/*/*_localisation.toml --steps recon_all --jobs 3` | three subjects, each on the `freesurfer.threads` cores of its configuration (6 by default: 18 cores) |
| preprocessing | `n_jobs` in `cfg.py` | the channels of a run: step05_B's notch, envelopes and baselines (threads, no extra memory), the IEDs of step03 and step06 (processes of about 0.5 GB each); same results as on one core |

`seegma-localise run --jobs` refuses more cores than the machine has but does not see the others'
load: look at `uptime` first. A failed subject is reported at the end; running the command again
resumes.

In `cfg.py`, the default `n_jobs = 'nice'` takes every core at a lower priority (`nice` 10), giving
them back to others as soon as they ask: the one exception to "never all the cores". `None` takes
the free cores minus two. With either, the IED detection starts no more processes than half the free
memory holds, and the log says why
(`12 core(s) of 32, the memory free (12.3 GB) holding 12 worker(s) of 0.5 GB`). A number is taken as
it is (the log warns when the free memory holds fewer workers).

The steps process one recording after the other. To run subjects in parallel, make a configuration
per subject and run them with `xargs`, three at a time:

```bash
cd $WORK/cfg                              # your configuration, in your study folder
for S in <subject1> <subject2> <subject3>; do
    sed "s|^include = .*|include = {'$S': []}|" cfg.py > cfg_$S.py
done
export MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
ls cfg_*.py | xargs -P 3 -I{} sh -c 'python -u /opt/seegma/preprocessing/step01_clean_and_export_edf.py --config {} > {}.out 2>&1'
```

- `include` must be on one line in `cfg.py` (`grep -n '^include' cfg.py`).
- Concurrent writes to shared files (the BIDS participants table, step04) are untested: run step01
  to step03 this way, step04 one subject after the other.
- numpy and scikit-learn start a thread per core: with several processes at once, limit them
  (`OMP_NUM_THREADS` and the others, as above), or six processes compete like two hundred. `n_jobs`
  workers limit theirs themselves.

Start a heavy job with `nice -n 10` and a big copy with `ionice -c3`, preferably in the evening or
at the weekend. To stop a job, `kill <pid>`, not `kill -9` first (it leaves files unclosed). Never
touch other users' processes: write to them or to the lab.

## Long jobs and transfers: tmux and rsync

A dropped `ssh` session (a closed laptop, bad wifi, the VPN) kills what runs in it. Run anything
longer than a few minutes, computation or transfer, in `tmux`.

```bash
tmux new -s <login>-step01          # a name that says who and what
tmux ls                             # the sessions already there, yours and the others'
# Ctrl+B then D detaches; the job goes on
tmux attach -t <login>-step01       # come back, from any terminal, any day
```

Keep the output, since a crash before the step's log opens shows only on the screen:
`python -u step01_clean_and_export_edf.py 2>&1 | tee /scratch/$USER/<study>/step01_$(date +%F).out`.
When the job is done, `exit` the session: tmux sessions do not end by themselves.
`seegma-preproc run --host` is tied to your ssh connection, not to tmux: use it for steps of minutes
([server_jobs.md](server_jobs.md#from-your-pc-seegma-preproc-on-a-server)).

Copy with options that let a transfer resume:

```bash
rsync -av --partial --progress -e 'ssh -o ServerAliveInterval=30' $DATA/$SUBJECT/ $VOLTA:$WORK/$SUBJECT/
```

| option | |
|---|---|
| `--partial`, `--append-verify` | keep a half-copied file, and complete it (for files that only grow, such as recordings): after a cut, run the same command again, or the loop of [server_jobs.md](server_jobs.md#preprocessing-step01-on-a-sleep-night) |
| a trailing `/` on the source | copies its content; without it, the folder itself |
| `-n` | dry run: use it when in doubt, and always before `--delete`, which removes from the destination whatever the source lacks |
| `rsync -rcn --itemize-changes src/ dst/` | lists what differs and copies nothing: check the copy (or compare `ls -lh` on both sides) before deleting the source |
| `--bwlimit=20000` | limits a big transfer (in kB/s) on a shared link; run it in the evening |

The link out of the campus is slow: transfer from the lab when you can, one transfer at a time on
the same link and disk.

## The shared sEEGma installation

On big-volta and big-meta, use the installed sEEGma as it is: the `main` branch in `/opt/seegma`, its
environment in `/opt/seegma-env` (Python 3.11, torch for AiED, sEEGma installed in editable mode).
Build no environment of your own, and clone sEEGma only to try a change to the code before it is
pushed ([your own clone](server_jobs.md#once-per-account-on-the-server-your-own-clone-only-if-you-must)).
Nathan pulls `main` into `/opt/seegma` on both servers whenever `main` changes; what is only on `dev`
is not there.

```bash
conda activate /opt/seegma-env
git -C /opt/seegma log -1 --format='%h %cd'          # the version you are running
python /opt/seegma/preprocessing/step01_clean_and_export_edf.py --config /scratch/$USER/<study>/cfg/cfg.py
seegma-localise --help
```

Copy `preprocessing/template_cfg.py` (or your study's `cfg.py`) to a folder of your own
(`/scratch/<login>/<study>/cfg/`) and name it with `--config` (or `SEEGMA_CFG=<file>`); the steps
write in its `dest_dir`. In your analysis scripts, `import seegma` works once the environment is
active.

- **Note the version** (the commit and date printed above) before and after each run. An update
  changes the code for everyone at once; if it changed in the middle of a study, say so, and ask
  Nathan before rerunning subjects processed by the earlier version.
- **Install nothing in the shared environment.** Ask Nathan for a missing package.
- **Change the code on your computer** ([install.md](install.md)) and push it: it reaches
  `/opt/seegma` once it is in `main`. Before then, try it on a test subject in your own clone, and
  say so with the result.

Updates are the maintainer's job (Nathan, account `faivren`): `git -C /opt/seegma pull --ff-only` on
each server. When the lock files of `environments/` change, the environment is rebuilt under a new
name with these commands (each `pip` that of the new environment), tested with `pytest` as an
ordinary user, and swapped in:

```bash
conda create -p <new> --override-channels -c conda-forge --file environments/seegma-linux-64.explicit.txt
pip install --no-deps -r environments/seegma-linux-64.pip.txt
pip install -e /opt/seegma --no-deps
```

## Git on a server

Git holds the code, the shared configurations and the documentation; data stay on the disks,
results in the vault.

- Do not change or pull `/opt/seegma`. Your own `cfg.py` is not in git (`.gitignore`): keep it in
  your study folder on the server. Each step saves the configuration it ran with in
  `derivatives/<pipeline>/configs/`.
- Each server pulls from the lab's GitLab with its own key: big-volta's is
  `~/.ssh/id_ed25519_gricad`, named in `~/.ssh/config` for `gricad-gitlab.univ-grenoble-alpes.fr`
  (`IdentitiesOnly yes`), and big-meta's is made the same way. A pull key has no passphrase, so that
  a pull runs unattended, and anyone with `sudo` can read it: register it as a read-only deploy key
  if you can, or remove it from your profile when you leave. Never copy your private key onto a
  shared server: connect with `ssh -A <server>` (agent forwarding) instead.
- Before a commit, look at `git status` and `git diff --stat`, and add files by name, never with
  `git add .` or `git add -A`. `.gitignore` excludes recordings (`*.edf`, `*.trc`, ...), images,
  tables (`*.csv`, `*.tsv`), `.log` files and `cfg.py`: never force one past it (`git add -f`).
- Never push data or a file above a few hundred kB (a figure, a result, a model): it stays in the
  history for everyone, and patient data breaches the consent and the hospital's rules. If one went
  into a commit, even a local one, tell Nathan or Flore before pushing; removing it from history is
  a maintainer's job.
- Branches and merge requests: [CONTRIBUTING.md](../CONTRIBUTING.md). Never push to `main`
  directly, and never rebase or force-push a branch that others use. Commit messages say what
  changed and why, one idea per commit ("Reject the bad 30 s epochs of a sleep night in step06"),
  not "fix" or "wip".

A pull key, made on the server and added to your GitLab profile under SSH Keys:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_gricad
cat ~/.ssh/id_ed25519_gricad.pub                       # the public key, to paste into GitLab
ssh -T git@gricad-gitlab.univ-grenoble-alpes.fr        # "Welcome to GitLab": registered; "Permission denied (publickey)": not
```

A server without a registered key gets the code as a `git bundle`, made on a computer that reaches
GitLab and copied over, or by rsync:

```bash
git bundle create x.bundle main          # on the computer
git clone -b main x.bundle               # on the server; without -b main the clone comes out empty
git pull --ff-only x.bundle main         # or, in an existing clone
```

### Raising an issue

Open it at https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma/-/issues after searching
the open ones, with the template `Bug` or `Request` from the description menu, and fill in what it
asks. One problem per issue, no patient data (read the log before pasting it). A bug found while
working on another project is an issue here, not a local patch.

## Housekeeping and courtesy

- Before a job that takes more than half of a machine for more than a few hours, tell the others on
  the lab's channel, and name its tmux session after it.
- At the end of the week, nothing of yours still runs and nothing is left but hot data.
- On a server without a shared installation, keep one environment per project, built from the lock
  files of `environments/` and unchanged during a study. Never `pip install` into someone else's
  shared environment.
- Keep no password, key or token in a script, a `cfg.py` or a shared shell history. Protect your
  ssh keys with a passphrase (pull keys are the exception).
- When something fails and you do not know why (a full disk, a machine that does not answer, a
  process you cannot stop), write to the lab with what you saw before trying anything more.
