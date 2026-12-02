"""mni.py — native scanner mm -> MNI152 mm through FreeSurfer 8's own warp.

`recon-all` in FreeSurfer 8 computes a nonlinear SynthMorph registration to
MNI152 NLin2009cAsym (1 mm) and leaves two fields in
`<subject>/mri/transforms/synthmorph.1.0mm.1.0mm/`:

    warp.to.mni152.1.0mm.1.0mm.nii.gz       on the MNI grid
    warp.to.mni152.1.0mm.1.0mm.inv.nii.gz   on the subject's conformed grid (orig.mgz)

Their convention is not written down anywhere reachable, so it was measured
(2026-09-16) against IntrAnat's own MNI coordinates for seven Grenoble
subjects: reading the `.inv` field as a *displacement* in scanner mm
(MNI = native + field(native)) puts the IntrAnat contacts a median 2.0-3.0 mm
from IntrAnat's MNI (4.9 mm for P19); reading it as an absolute coordinate
gives 49-97 mm, and subtracting it 21-133 mm. A few mm is what two different
normalisations (IntrAnat's SPM versus SynthMorph) should disagree by.

The subject's scanner frame is FreeSurfer's `rawavg.mgz` frame, which matches
the T1 NIfTI affine to 1e-5 mm, so native contact coordinates go in unchanged.
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np
from scipy import ndimage

WARP = os.path.join("mri", "transforms", "synthmorph.1.0mm.1.0mm", "warp.to.mni152.1.0mm.1.0mm.inv.nii.gz")


def native_to_mni(points, fs_subject_dir):
    """(N, 3) scanner mm -> (N, 3) MNI152 NLin2009cAsym mm. NaN outside the field."""
    img = nib.load(os.path.join(fs_subject_dir, WARP))
    field = np.asarray(img.dataobj, np.float32)
    field = field.reshape(field.shape[:3] + (3,))
    P = np.atleast_2d(np.asarray(points, float))
    vox = nib.affines.apply_affine(np.linalg.inv(img.affine), P).T
    disp = np.stack([ndimage.map_coordinates(field[..., i], vox, order=1, mode="constant", cval=np.nan)
                     for i in range(3)], axis=1)
    return P + disp
