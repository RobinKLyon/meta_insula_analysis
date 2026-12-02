# localisation

`generate_anatomy_file.py` turns a patient's post-implant CT and pre-implant T1 into the anatomy
file the preprocessing reads (contact names, native and MNI positions, labels).

1. Copy `template_cfg_anatomy.py` to `cfg_anatomy.py` (not committed) and fill it in.
2. Run the script's cells, in the `seegma` environment under Linux or WSL (FreeSurfer 8 needed).

Documentation: [docs/localisation](../docs/localisation/README.md), then
[its reference page](../docs/localisation/reference.md). The method itself is in
`library/seegma/localisation/`.

The script writes each subject's configuration and runs on it the steps of the command
`seegma-localise`, which also checks a configuration, runs several subjects at once and shows the
contacts in the browser (`seegma-localise view`, [the viewer](../docs/localisation/viewer.md)): the
way to look at a result beyond its QC report, and to name electrodes by hand.

`find_t1.py` checks the T1 of each subject's folder and, when it is not a 3D gradient echo, finds on Box
the DICOM series to copy there instead (docs/localisation/README.md, "Which T1"); it runs on Windows.

`electrode_models/` holds the electrode-model catalogues to point `electrode_models` at, one per manufacturer;
`leads_table_example.csv` is the layout of a hand-made naming table.
