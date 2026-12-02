"""freesurfer.py — the FreeSurfer steps, run from Python.

FreeSurfer is an external dependency (tested with 8.2.0), not a Python package.
It needs `FREESURFER_HOME` and a license file (free registration at
surfer.nmr.mgh.harvard.edu/registration.html). Only `recon-all` and the
surface projection need the license; `mri_synthstrip` does not.

Two traps met while setting this up, handled here so nobody meets them again:

* `SetUpFreeSurfer.sh` reads unset variables and runs greps that match nothing,
  so sourcing it from a `set -euo pipefail` script kills the script silently.
  `run()` sources it in a fresh bash without strict mode.
* FreeSurfer 8's `recon-all` also computes a nonlinear SynthMorph warp to
  MNI152NLin2009cAsym, which `mni.py` uses; there is no separate normalisation step.
* FreeSurfer 8 removed `-make`, so a subject that exists but is unfinished is re-run
  from the start rather than resumed, and the lock file an interrupted run leaves
  behind is reported rather than deleted (`recon_all`).
"""

from __future__ import annotations

import glob
import os
import subprocess


def env(fs_home, subjects_dir=None, license_path=None):
    """Variables to hand FreeSurfer; its own setup script adds the rest in `run`."""
    e = dict(os.environ)
    e["FREESURFER_HOME"] = fs_home
    if subjects_dir:
        e["SUBJECTS_DIR"] = subjects_dir
    lic = license_path or e.get("FS_LICENSE") or os.path.join(fs_home, "license.txt")
    if os.path.exists(lic):
        e["FS_LICENSE"] = lic
    return e


def run(cmd, log_path, fs_home, subjects_dir=None):
    """Run a FreeSurfer command with `SetUpFreeSurfer.sh` sourced in a fresh,
    non-strict bash (the setup script is only fatal under `set -euo pipefail`)."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    wrapper = ['bash', '-c', 'source "$FREESURFER_HOME/SetUpFreeSurfer.sh" > /dev/null 2>&1; exec "$@"', "_"]
    with open(log_path, "w") as log:
        subprocess.run(wrapper + [str(c) for c in cmd], check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=env(fs_home, subjects_dir))


def check(fs_home, need_license=True):
    """List of problems (empty when FreeSurfer is usable)."""
    problems = []
    if not fs_home or not os.path.isdir(fs_home):
        return [f"FREESURFER_HOME not found: {fs_home!r}"]
    for tool in ("recon-all", "mri_synthstrip", "mri_coreg", "mri_surf2surf", "mri_aparc2aseg"):
        if not os.path.exists(os.path.join(fs_home, "bin", tool)):
            problems.append(f"missing {tool} in {fs_home}/bin")
    if need_license and not os.path.exists(env(fs_home).get("FS_LICENSE", "")):
        problems.append(f"no FreeSurfer license at {fs_home}/license.txt (or FS_LICENSE)")
    return problems


def synthstrip(t1_path, mask_path, fs_home, threads=4):
    """Skull-strip the T1 (brain mask only). ~10 s, ~6 GB RAM, no license."""
    run(["mri_synthstrip", "-i", t1_path, "-m", mask_path, "-t", str(threads)], mask_path + ".log", fs_home)


def recon_all_done(subjects_dir, subject):
    """True only for a `recon-all` that finished without error.

    `recon-all` writes `scripts/recon-all.done` on failure too, holding just "1", next to a
    `recon-all.error`; a finished run writes a summary with its END_TIME. The file's presence alone
    would count a failed run as done and skip it on the next run."""
    scripts = os.path.join(subjects_dir, subject, "scripts")
    done = os.path.join(scripts, "recon-all.done")
    if not os.path.exists(done) or os.path.exists(os.path.join(scripts, "recon-all.error")):
        return False
    with open(done) as f:
        return "END_TIME" in f.read()


def recon_all(t1_path, subject, subjects_dir, fs_home, threads=6):
    """Full `recon-all` (1-3 h per subject).

    A subject directory that exists but is not finished is re-run with `-all`, from the start:
    FreeSurfer 8 removed `-make`, the option that used to redo only what was out of date
    (`ERROR: -make is no longer supported`), and re-running everything is the supported way.

    An interrupted run leaves a lock file behind, and `recon-all` then refuses to start. Deleting
    it belongs to whoever knows that nothing is running any more, so this raises instead.
    """
    os.makedirs(subjects_dir, exist_ok=True)
    if recon_all_done(subjects_dir, subject):
        return
    subject_dir = os.path.join(subjects_dir, subject)
    lock = glob.glob(os.path.join(subject_dir, "scripts", "IsRunning*"))
    if lock:
        raise RuntimeError(
            f"{subject}: FreeSurfer lock {', '.join(os.path.basename(p) for p in lock)} in "
            f"{subject_dir}/scripts, so recon-all will not start. If no recon-all is running "
            f"(`ps -fu $USER | grep recon-all`), the lock is stale: delete it and run again.")
    if os.path.isdir(subject_dir):
        cmd = ["recon-all", "-s", subject, "-all", "-parallel", "-openmp", str(threads)]
    else:
        cmd = ["recon-all", "-s", subject, "-i", t1_path, "-all", "-parallel", "-openmp", str(threads)]
    run(cmd, os.path.join(subjects_dir, "logs", f"{subject}.log"), fs_home, subjects_dir)


def project_fsaverage_annot(subject, subjects_dir, fs_home, annot_dir, annot="HCPMMP1"):
    """fsaverage `?h.<annot>.annot` -> subject surface -> `mri/<annot>+aseg.mgz`.

    For HCP-MMP1.0 this is the route the parcellation's authors intend: areas follow
    the subject's folding through recon-all's spherical registration. Validated on one
    subject: 96 % of A1's voxels lie in FreeSurfer's transverse temporal gyrus, 96 % of
    area 44's in pars opercularis."""
    out = os.path.join(subjects_dir, subject, "mri", f"{annot}+aseg.mgz")
    if os.path.exists(out):
        return out
    fsavg = os.path.join(subjects_dir, "fsaverage")
    if not os.path.exists(fsavg):
        os.symlink(os.path.join(fs_home, "subjects", "fsaverage"), fsavg)
    logs = os.path.join(subjects_dir, subject, "scripts")
    for h in ("lh", "rh"):
        run(["mri_surf2surf", "--srcsubject", "fsaverage", "--trgsubject", subject, "--hemi", h,
              "--sval-annot", os.path.join(annot_dir, f"{h}.{annot}.annot"),
              "--tval", os.path.join(subjects_dir, subject, "label", f"{h}.{annot}.annot")],
            os.path.join(logs, f"{annot}_surf2surf_{h}.log"), fs_home, subjects_dir)
    run(["mri_aparc2aseg", "--s", subject, "--annot", annot, "--o", out],
        os.path.join(logs, f"{annot}_aparc2aseg.log"), fs_home, subjects_dir)
    return out
