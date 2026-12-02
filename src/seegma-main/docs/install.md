# Install

<!-- site:skip -->

*On the lab's servers (big-volta, big-meta), sEEGma is already installed for everyone: skip this
page and see [server.md](server.md#the-shared-seegma-installation).*

<!-- /site:skip -->

## The seegma environment

One conda environment, `seegma`, runs the localisation, the preprocessing and the analysis. Install
it with [Miniforge](https://conda-forge.org/download/) rather than Anaconda, whose `defaults`
channels block `conda env create` until their terms are accepted. With an existing Anaconda,
`conda config --add channels conda-forge` then `conda config --remove channels defaults` does the
same.

Create the environment from the lock file of your system (`win-64`, `osx-arm64` for Apple silicon,
`osx-64` for Intel Macs, `linux-64`):

```bash
git clone https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma.git
cd seegma
conda env create -f environments/seegma-win-64.lock.yml     # or osx-arm64, osx-64, linux-64
conda activate seegma
pip install -e . --no-deps
pytest -m "not slow"                                        # optional quick check
```

The package is installed in editable mode, so `git pull` updates it. The full test suite (`pytest`)
takes 10-20 minutes; other ways of running it are in [CONTRIBUTING.md](../CONTRIBUTING.md). Then
go to [a first run](first_run.md).

`seegma.yml` lists the same packages without versions; to change the environment, edit it and
regenerate the lock files with the commands at its top.

### Optional packages

| package | needed for | install |
|---|---|---|
| pyvista, pyvistaqt, pyqt6 | 3D brain figures (`seegma.viz`, `mode="3d"`) | `pip install pyvista pyvistaqt pyqt6` |

Everything else (torch for the IED detector, YASA, dcm2niix, plotly) is in the lock files. If your
environment is older than these packages, create it again from the lock file.

Two files are downloaded on first use into `~/.cache/seegma` (or the folder `SEEGMA_CACHE` names):
the AiED weights (44 MB) and NiiVue (3 MB), used by `seegma-localise view`. On a machine without
internet access, copy that folder from one that has them.

## VS Code

The preprocessing steps and `localisation/generate_anatomy_file.py` are meant to be run from VS
Code, cell by cell:

1. open the repository folder;
2. install the **Python** extension;
3. *Ctrl+Shift+P* → **Python: Select Interpreter** → `seegma`.

Each part reads its configuration from its own folder (`preprocessing/cfg.py`,
`localisation/cfg_anatomy.py`), copied from the template there. These files hold local paths and are
not committed.

## FreeSurfer, for the localisation

The localisation needs FreeSurfer 8 (tested: 8.2.0), which runs on Linux and macOS only. On
Windows, it runs in Ubuntu under WSL, together with a second copy of the `seegma` environment; the
preprocessing keeps running on Windows.

### 1. Ubuntu (Windows only)

In a PowerShell run as administrator:

```
wsl --install -d Ubuntu-24.04
```

Windows drives are under `/mnt/` in Ubuntu: `C:\Users\you\Documents` is
`/mnt/c/Users/you/Documents`.

### 2. Download and install FreeSurfer

In the Ubuntu terminal, with any VPN disconnected:

```bash
cd ~
wget -c https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/8.2.0/freesurfer_ubuntu24-8.2.0_amd64.deb
ls -l ~/freesurfer_ubuntu24-8.2.0_amd64.deb       # complete when the size is 8874692082
sudo apt-get update
sudo apt-get install -y ./freesurfer_ubuntu24-8.2.0_amd64.deb
rm ~/freesurfer_ubuntu24-8.2.0_amd64.deb
```

Take the package matching your Ubuntu version (`lsb_release -ds`). If `wget` stops, run it again:
`-c` resumes the download.

### 3. Licence

Register at https://surfer.nmr.mgh.harvard.edu/registration.html (free) and copy the `license.txt`
you receive into the FreeSurfer folder:

```bash
sudo cp /mnt/c/Users/<you>/Downloads/license.txt /usr/local/freesurfer/8.2.0/
```

Alternatively, keep it anywhere and point the variable `FS_LICENSE` to it.

### 4. Shell set-up

```bash
echo 'export FREESURFER_HOME=/usr/local/freesurfer/8.2.0' >> ~/.bashrc
echo 'source $FREESURFER_HOME/SetUpFreeSurfer.sh' >> ~/.bashrc
source ~/.bashrc
mri_coreg --help | head -3           # must print: USAGE: mri_coreg
```

### 5. conda and seegma inside Ubuntu

The Windows conda cannot be used from Linux. Install Miniforge in Ubuntu, then create the
environment from the Linux lock file:

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh            # then open a new terminal: the prompt starts with (base)
cd /mnt/c/Users/<you>/Documents/seegma     # the repository, seen from Ubuntu
conda env create -f environments/seegma-linux-64.lock.yml
conda activate seegma
pip install -e . --no-deps
seegma-localise --help
```

### 6. VS Code connected to WSL

Install the **WSL** extension, then *Ctrl+Shift+P* → **WSL: Connect to WSL**, open the repository
folder (`/mnt/c/...`), install the Python extension "in WSL: Ubuntu" when offered, and select the
`seegma` interpreter.

## Machines without a screen

On a server, run the steps with `MPLBACKEND=Agg` and without `DISPLAY`:

```bash
env -u DISPLAY MPLBACKEND=Agg python step01_clean_and_export_edf.py
```

Which steps open a window, and what to set instead:
[preprocessing](preprocessing/README.md#steps-that-open-a-window).
