"""brainvisa.py — read the CT->T1 transform IntrAnat/BrainVISA computed.

The Grenoble benchmark subjects carry the rigid CT->T1 registration that
produced their `_anat.csv`, which lets detection be tested against a trusted
transform before our own coregistration is trusted with anything. Using it
correctly is not obvious, and three plausible readings are wrong:

* The `.nii` headers cannot be used on their own. The CTs carry an
  Analyze-style placeholder header (LAS, origin 0, identical across five
  subjects), and taken at face value it mirrors the brain left-right.
* The `<CT>_TO_t1mri_<T1>.trm` does not connect the images' native (AIMS)
  frames, the reading its file name suggests. Its `.trm.minf` says it maps the
  CT's *scanner-based* referential to the T1's scanner-based referential.
* The CT's scanner-based referential is not its NIfTI affine. It is defined by
  the `transformations` entry of the CT's own `.nii.minf` (close to -I).

The chain that holds is therefore

    CT voxel --storage_to_memory, voxel_size--> CT AIMS mm
             --CT .nii.minf transformations--> CT scanner-based
             --CT_TO_t1mri .trm--> T1 scanner-based (= T1 NIfTI affine)

Measured 2026-09-16 on seven Grenoble subjects: 98-100 % of IntrAnat's
`T1pre Scanner Based` contacts land within 1 mm of CT metal through this chain
(median 0.3 mm). Every other convention tried put them 25-400 mm away.

The sidecars sit next to the images in a BrainVISA/IntrAnat project directory:
`ct/CTpost_*/<name>.nii.minf`, `ct/CTpost_*/registration/*_TO_t1mri_*.trm(.minf)`
and `*_TO_Scanner_Based.trm(.minf)`. Copy all of them into one folder and point
`coregistration.brainvisa_dir` at it.
"""

from __future__ import annotations

import ast
import glob
import os

import numpy as np


def read_minf(path: str) -> dict:
    """A BrainVISA `.minf` is a Python literal assigned to `attributes`."""
    with open(path) as f:
        return ast.literal_eval(f.read().split("=", 1)[1].strip())


def read_trm(path: str) -> np.ndarray:
    """AIMS `.trm`: translation on the first line, 3x3 rotation below."""
    v = np.loadtxt(path)
    m = np.eye(4)
    m[:3, 3] = v[0]
    m[:3, :3] = v[1:]
    return m


def _m44(values) -> np.ndarray:
    return np.asarray(values, float).reshape(4, 4)


def voxel_to_aims(minf: dict) -> np.ndarray:
    """Storage voxel index -> AIMS memory-frame mm."""
    return np.diag(list(minf["voxel_size"][:3]) + [1.0]) @ _m44(minf["storage_to_memory"])


def ct_voxel_to_t1_scanner(brainvisa_dir: str) -> np.ndarray:
    """4x4 affine from CT voxel indices to T1 scanner-based mm.

    Checks the referential UUIDs rather than trusting file names, so a sidecar
    set that does not chain the way the module docstring describes fails here
    instead of producing coordinates 100 mm off.
    """
    ct_minf_path = _one(brainvisa_dir, "*-CT*.nii.minf")
    trm_path = _one(brainvisa_dir, "CT-*_TO_t1mri_*.trm")
    to_sb_path = _one(brainvisa_dir, "CT-*_TO_Scanner_Based.trm")

    ct = read_minf(ct_minf_path)
    trm_minf = read_minf(trm_path + ".minf")
    to_sb_minf = read_minf(to_sb_path + ".minf")
    if to_sb_minf["source_referential"] != ct["referential"]:
        raise ValueError(f"{to_sb_path}: source is not the CT's native referential")
    if trm_minf["source_referential"] != to_sb_minf["destination_referential"]:
        raise ValueError(f"{trm_path}: source is not the CT's scanner-based referential")

    ct_aims_to_sb = _m44(ct["transformations"][0])
    return read_trm(trm_path) @ ct_aims_to_sb @ voxel_to_aims(ct)


def _one(directory: str, pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(directory, pattern)))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {pattern} in {directory}, found {len(hits)}")
    return hits[0]
