"""Electrode localisation for sEEG: CT contacts -> named, labelled positions.

Replaces IntrAnat/BrainVISA with FreeSurfer 8 plus Python. From a post-implant CT
and a pre-implant T1 it detects contacts, groups them into shafts, names them from
whatever reference a site has, places contacts hidden inside anchor bolts from the
lead's contact count, and writes native and MNI positions with atlas labels, in
IntrAnat's `_anat.csv` format (a BIDS `electrodes.tsv` is written on demand only,
with ``anat_table.write_bids_electrodes``).

Modules
-------
``coreg``       CT voxel -> T1 scanner transform (shared grid, BrainVISA, mri_coreg, matrix)
``detect``      contact candidates from the CT
``shafts``      grouping into shafts; tracking, bolt trimming, extrapolation, orientation
``naming``      reference readers (IntrAnat, Brno workbook, UAB mapping, CSV) and matching
``freesurfer``  synthstrip, recon-all, fsaverage annotation projection
``mni``         native -> MNI152NLin2009cAsym through recon-all's SynthMorph warp
``labels``      native and MNI atlas labels
``anat_table``  IntrAnat-format and BIDS writers
``benchmark``   scoring against a native reference
``qc``          automatic checks and figures
``pipeline``    config-driven steps; ``cli`` is the `seegma-localise` command

See docs/localisation/README.md (how to) and docs/localisation/reference.md (sites, configuration) and technical_details.md (method, accuracy).
"""

from . import benchmark, coreg, detect, naming, shafts  # noqa: F401
