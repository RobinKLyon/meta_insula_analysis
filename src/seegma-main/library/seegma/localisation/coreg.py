"""coreg.py — the CT voxel -> T1 scanner-mm transform, four ways, plus header checks.

Everything downstream works in the pre-implant T1's scanner frame (the frame of
its NIfTI affine, which is also FreeSurfer's `rawavg.mgz` frame). The only thing
the CT contributes is metal, so the one quantity needed from coregistration is a
4x4 matrix taking CT voxel indices to T1 scanner mm. Where it comes from depends
on what a site delivers:

``shared-grid``  CT and T1 already resampled onto one voxel grid (Brno's
                 `native_ct_cropped.nii` / `native_mri_cropped.nii`): the CT's own
                 affine, after checking the two grids really are identical.
``brainvisa``    an IntrAnat/BrainVISA project exists (archived Grenoble patients):
                 the chain in `brainvisa.py`, which also survives the placeholder
                 CT headers found there.
``mri_coreg``    anything else: FreeSurfer's rigid `mri_coreg` (6 dof). Benchmarked
                 2026-09-16 against BrainVISA's trusted transform on seven Grenoble
                 subjects: median 0.04-0.24 mm, worst contact 0.59 mm. MNE's
                 `compute_volume_registration(pipeline="rigids")` was benchmarked the
                 same way and was off by 0.9-17.8 mm, so it is not offered.
``matrix``       a 4x4 CT-voxel -> T1-scanner matrix computed elsewhere (text file).

`mri_coreg` trusts the CT header's orientation: a rigid registration cannot undo
a left-right mirror. `check_header` exists because the archived Grenoble CTs carry
exactly such a header (Analyze-style LAS, origin 0, identical across patients).
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np

from . import brainvisa, freesurfer


def check_header(img, name="image"):
    """Warnings (list of str) about a NIfTI header that should not be trusted as is."""
    warnings = []
    hdr = img.header
    q, s = int(hdr.get("qform_code", 0)), int(hdr.get("sform_code", 0))
    if q == 0 and s == 0:
        warnings.append(f"{name}: qform_code and sform_code are both 0 — orientation is undefined")
    if np.allclose(img.affine[:3, 3], 0):
        warnings.append(f"{name}: affine origin is exactly 0 — possibly a placeholder (Analyze-style) header")
    z = np.array(hdr.get_zooms()[:3], float)
    if z.max() / z.min() > 2.5:
        warnings.append(f"{name}: strongly anisotropic voxels {np.round(z, 3).tolist()}")
    return warnings


def shared_grid(ct_img, t1_img, atol=1e-3):
    """CT affine, after checking CT and T1 share the grid."""
    if ct_img.shape[:3] != t1_img.shape[:3] or not np.allclose(ct_img.affine, t1_img.affine, atol=atol):
        raise ValueError("coregistration.method = 'shared-grid' but CT and T1 grids differ "
                         f"(shapes {ct_img.shape[:3]} vs {t1_img.shape[:3]}); use 'mri_coreg'")
    return ct_img.affine.copy()


def from_brainvisa(brainvisa_dir):
    return brainvisa.ct_voxel_to_t1_scanner(brainvisa_dir)


def from_matrix(path):
    m = np.loadtxt(path)
    if m.shape != (4, 4):
        raise ValueError(f"{path}: expected a 4x4 matrix, got {m.shape}")
    return m


def homogeneous(m, atol=1e-5):
    """`m` with its last row exactly [0, 0, 0, 1], the form `scipy.ndimage.affine_transform` insists
    on. A 4x4 built from float32 header fields (a NIfTI whose T1 was conformed by FreeSurfer, LIA 256^3)
    can carry 0.99999994 there, and the brain mask step then stops on the whole subject (metachange
    sub-qzab). A last row farther than `atol` from that is not an affine at all and raises.

    >>> homogeneous(np.diag([1.0, 1.0, 1.0, 0.99999994]))[3].tolist()
    [0.0, 0.0, 0.0, 1.0]
    """
    m = np.array(m, float)
    if m.shape != (4, 4):
        raise ValueError(f"expected a 4x4 matrix, got {m.shape}")
    if not np.allclose(m[3], [0, 0, 0, 1], atol=atol):
        raise ValueError(f"not an affine matrix: its last row is {m[3].tolist()}, not [0, 0, 0, 1]")
    m[3] = [0.0, 0.0, 0.0, 1.0]
    return m


def read_lta(path):
    """(type, 4x4) from a FreeSurfer LTA; type 0 = vox2vox, 1 = RAS2RAS."""
    lines = open(path).read().splitlines()
    typ = int([ln for ln in lines if ln.strip().startswith("type")][0].split("=")[1].split()[0])
    i = [k for k, ln in enumerate(lines) if ln.strip().startswith("1 4 4")][0]
    return typ, np.array([[float(x) for x in lines[i + 1 + r].split()] for r in range(4)])


def with_mri_coreg(ct_path, t1_path, workdir, fs_home, threads=4, dof=6):
    """Run `mri_coreg` (CT moving, T1 reference) and return CT voxel -> T1 scanner mm.

    The LTA it writes is voxel-to-voxel (checked: reading it as RAS-to-RAS, or
    inverted, puts contacts 100-1000 mm off), so the result is T1.affine @ M."""
    os.makedirs(workdir, exist_ok=True)
    lta = os.path.join(workdir, "ct_to_t1.lta")
    freesurfer.run(["mri_coreg", "--mov", ct_path, "--ref", t1_path, "--reg", lta, "--dof", dof,
                    "--threads", threads], os.path.join(workdir, "mri_coreg.log"), fs_home)
    typ, M = read_lta(lta)
    ct, t1 = nib.load(ct_path), nib.load(t1_path)
    if typ == 0:
        return t1.affine @ M
    return M @ ct.affine
