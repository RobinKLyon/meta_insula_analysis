# The viewer: contacts in the browser

`seegma-localise view` shows the localisation results in the browser: a patient's contacts on the
T1 and the CT, in the patient's space or in MNI, with the parcellations; several patients in MNI,
with density maps; and a tab to name the electrodes by hand, which writes the page's only file, the
naming table. It is a prototype ([what was checked](#what-was-checked)); the code is
`seegma.localisation.view`.

## Start it

```bash
seegma-localise view <output>/<subject>/<subject>_localisation.toml
```

Give it the TOML the localisation ran with. The page opens at `http://127.0.0.1:8766` (`--port`,
`--no-browser`) and shows what the steps have made: T1 and CT after `coregister`, contacts after
`name`, labels and MNI coordinates after `anat`.

On a server, open a tunnel, start the viewer there and open the same address on your computer:

```bash
ssh -L 8766:127.0.0.1:8766 big-volta
seegma-localise view /data1/.../sub_x_localisation.toml --no-browser
```

The viewer has no password and answers 127.0.0.1 only, so the tunnel is the only way in. A page
brings across about 10 MB for the T1 and 50 MB for the CT.

The first start downloads [NiiVue](https://github.com/niivue/niivue) 0.69.0 (BSD-2-Clause, 3 MB)
into `~/.cache/seegma` (`$SEEGMA_CACHE` when set) and checks its SHA-256; offline, copy
`niivue-0.69.0.js` there from another machine.

## Look at a patient

Choose a contact in the list on the left (the search box takes a lead, a contact or a region) or
click it in the image: its row of `<subject>_anat.csv` shows on the right.

| control | |
|---|---|
| View | `all` (three planes and 3D), `3 planes`, one plane, or `3D`. The 3D view alone shows the pial surfaces as glass with the leads inside; "head from the T1" adds the head, which shows a face |
| Contacts | colour by lead, by how the contact was obtained, or by any label column; radius of the spheres; `slab`, the distance to a slice within which a contact still shows on it |
| CT | the CT over the T1 through `ct_vox_to_t1.txt`, above a threshold that starts at the one detection used: the metal should sit under the contacts and the skull on the skull |
| Parcellation | one of FreeSurfer's parcellations of the patient, filled or as outlines; the parcel under the cursor is named under the image |
| Surfaces | pial and white surfaces of each hemisphere |
| radiological | unticked (the default), the left of the image is the patient's left; ticked, it is the patient's right, as on a radiology console. Check it before judging a side |

The wheel changes the slice; with Shift held, the wheel zooms and a right-drag pans. In 3D, drag to
turn the brain. The up and down arrows step through the contacts. "Reset view" restores every panel
and the zoom, puts the cursor on the contact at the middle of the implantation and turns the 3D view
to the implanted side.

## MNI, and several patients

`MNI` in the View panel shows the contacts at their MNI coordinates over MNI152NLin2009cAsym; the
CT, the surfaces and the naming stay in the patient's space. The template comes from FreeSurfer on
the machine running the viewer (`freesurfer.home`, else `$FREESURFER_HOME`): without it, `MNI` is
greyed out and there is no cohort page. Several configurations open the cohort page, every subject
in MNI, with a menu leading to each subject's own page; the subjects without MNI coordinates are
named under the image:

```bash
seegma-localise view <output>/sub_*/sub_*_localisation.toml
```

## Density maps

In MNI, the Density panel maps, at each point of the template, the number of subjects with a contact
within a radius of 2 to 15 mm, or the number of contacts within it. "save as NIfTI" saves the map
for a figure made elsewhere:

```python
from nilearn import plotting
plotting.plot_stat_map("density.nii.gz", bg_img=template_t1, threshold=0.5, cmap="viridis",
                       display_mode="z", symmetric_cbar=False)
```

Without the page: `view.density_volume(points_by_subject, affine, shape, radius_mm, measure)`.

## Which atlases show, and how to add one

In the patient's space, the Parcellation menu lists FreeSurfer's parcellations of the subject
(Desikan, DKT, Destrieux, HCP-MMP1, Julich-Brain, aseg), the deep Julich-Brain areas and the volumes
of `[segmentations]`; add a label volume there as for the anatomy file
([reference.md](reference.md#segmentations-made-outside-the-pipeline)):

```toml
[segmentations.THOMAS]
volume = "/path/to/thomas_LR.nii.gz"
lut = "/path/to/thomas_LR_lut.txt"
```

In MNI, it lists the template's segmentation and the `[atlases]`. Give any other label volume in
MNI152NLin2009cAsym on the command line, with its table if it has one (lines `value name` or
`value name r g b`):

```bash
seegma-localise view <toml> --mni-atlas "AAL3=AAL3v1_1mm.nii.gz:AAL3v1_1mm.nii.txt"
```

## Name the electrodes by hand

When nothing names the electrodes, write the naming reference yourself: the deepest and the
outermost contact of each electrode, in T1 scanner coordinates. Half an hour per patient, in the
viewer's "Name electrodes" tab or in Freeview.

### Before: the first steps, without names

In the subject's TOML (`<output_dir>/<subject>/<subject>_localisation.toml`), set
`[naming] reference = "none"` and `[counts] source = "none"`, then run
`seegma-localise run <toml> --steps inputs brainmask coregister`. When the folder holds no reference,
`generate_anatomy_file.py` already sets these (its log says "No naming reference"): stop it after
`coregister` (`steps` of `cfg_anatomy.py`).

### With the viewer

1. Start the viewer on that TOML. It opens on the tab, with the CT over the T1.
2. Press `+ electrode`, put the cursor on the deepest contact of an electrode and press `deepest`,
   then on its outermost contact and press `outermost`. Clicks move onto the metal within 1.5 mm
   (untick "snap to the metal" to prevent it).
3. Type the electrode's name as the recording spells it (not ending with a digit, which would be read
   as a contact number) and the number of its outermost contact.
4. Check the strip under the image: the CT along the lead, a ring on each click and a cross on each
   evenly spaced contact. Crosses on the beads and no bead beyond a ring mean the ends and the count
   agree with the image. The spacing turns red outside `[shafts] pitch_range` (2.5-6 mm by default,
   whatever the catalogue holds).
5. `Save the table` writes `<output>/<subject>/<subject>_leads.csv` (an earlier table is kept beside
   it); "Once it is saved" gives the lines and the command of *After*, below.

Get the count right: on the one patient tried, ends up to 5 mm off (on the neighbouring contact or
the bolt) gave the same names, but a count off by one added or removed a contact.

### A lead the detection misses or gets wrong

The CT detection fails on a lead that bends, on contacts too close together for the CT to separate,
and on a lead whose contacts come in groups with a gap between them. The lead figure of the report
shows it (`NOT MATCHED`, crosses off the beads, an `unnamed` shaft along a lead). Place such a lead
by hand:

1. Tick `place by hand` on its electrode. Its contacts are then spaced evenly along your clicks,
   whatever the detection made of the lead.
2. For a lead that bends, put the cursor on a contact where it bends and press `+ bend` (key `b`),
   as many times as needed; the strip then follows the bends.
3. Type a contact number in the box of a bend point when it sits on that contact. The contacts are
   spaced evenly between numbered clicks only: a lead with a gap needs the contacts on both sides of
   the gap numbered.
4. Check the strip, then `Save the table`. The clicks of these leads go to
   `<subject>_manual_leads.csv`; set `[naming] manual` to it (the "Once it is saved" box gives the
   line).

The `name` step then places these leads from the clicks (`kind` `manual` in `contacts.tsv` and the
anatomy file) and drops what the detection made of them, with what it reported of them (an
electrode model, a tube, contacts filled past the deep end, `naming.reverse`); the lead figure labels
them "placed by hand". On MNE-Python's sEEG sample (four leads placed this way, the other eleven named by two clicks),
every contact got the name of the sample's own localisation, a median 1.0 mm away from its position.

### A grid or a strip

A grid or strip of the reference is placed by the `name` step itself ([`[surface]`](reference.md#surface-grids-and-strips)).
One it gets wrong, or one the reference lacks, is placed by hand:

1. Tick `place by hand`, then `grid or strip`; give a grid its number of rows (its contacts numbered
   row after row: contact 1 to `n / rows` along the first row).
2. Put contact 1 (`deepest`) and the last contact (`outermost`), then each further contact with
   `+ contact` (key `b`), typing its number in its box. A grid needs a third corner; a grid that
   bends over the cortex gains from a click in its middle.
3. The preview shows the grid unrolled on the CT: the contacts follow the clicks, then move onto the
   metal. Save the table; set `[naming] manual` as for a lead.

The contacts are laid out as the reference's when it has the lead with that many contacts, otherwise
on the rows. `kind` is `manual`, as for a lead placed by hand.

### Without the viewer: Freeview

1. Give the CT the transform as its header, to view it over the T1:

   ```bash
   python -c "import nibabel as nib, numpy as np, sys; ct=nib.load(sys.argv[1]); nib.save(nib.Nifti1Image(np.asanyarray(ct.dataobj), np.loadtxt(sys.argv[2])), sys.argv[3])" <ct.nii> <output>/ct_vox_to_t1.txt <output>/ct_in_t1space.nii.gz
   freeview -v <t1.nii> <output>/ct_in_t1space.nii.gz:colormap=heat:opacity=0.5
   ```

2. Raise the lower bound of the heat scale until only metal shows. For each electrode, click its
   deepest contact, then its outermost one, and note the `RAS` line (not `TkReg RAS`).
3. Write `<subject>_leads.csv` with the recording's channel names (example:
   `localisation/leads_table_example.csv`); a click 1-2 mm off is fine:

   ```csv
   contact,x,y,z
   A1,-32.1,4.5,-20.3
   A15,-68.0,10.2,-12.9
   B'1,25.0,-10.1,5.5
   B'12,62.3,-8.0,14.1
   ```

MNE's locator (`mne_gui_addons.locate_ieeg`, on the CT resampled onto the T1 with `ct_vox_to_t1.txt`;
`pip install mne-gui-addons`) can also write a `table` reference, every contact clicked. It was never
benchmarked: treat its names as provisional.

### After: the counts, the table, the rest of the run

1. Counts: with the recording's `channels.tsv`, set `[naming] channels = ...` and
   `[counts] source = "channels"`; otherwise `source = "reference"` (the table's last contact
   numbers). Do not keep `"none"` ([why](reference.md#counts-how-many-contacts-a-lead-has)).
2. Set `[naming] reference = "table"` and `path = ".../<subject>_leads.csv"`, then run
   `seegma-localise run <toml> --steps detect shafts name qc --force`. In `leads.png` the rings are
   your clicks.
3. Run the rest with `seegma-localise run` too: `generate_anatomy_file.py` would overwrite these
   lines and does not look for the table among the results. To go on with the script instead, set
   `naming_reference = 'table'` and `reference_path` in `cfg_anatomy.py`
   ([reference](reference.md#the-script-or-seegma-localise)).

### How far to trust it

No benchmarked patient was named from clicks alone, and a click on the wrong contact shifts every
name on that lead. Treat the names as provisional until something independent confirms them
(stimulation mapping, a second person clicking the same leads). With an IntrAnat export of the same
patient, keep your table as the reference and put the export in `[benchmark] reference`:
`benchmark.png` shows what hand-naming costs.

## Save a figure

"Export PNG" saves the image without the cursor, at two pixels or more per point of the page, named
after the subject, the space and the view (`sub_x_patient_planes.png`); "transparent background"
makes the background and the air around the head transparent. A sagittal slice or the 3D head shows the patient's face.

## What was checked

On one Grenoble patient: the labels under the cursor against the anatomy file (in MNI on all 208
contacts, in the patient's space on one contact per atlas), and a table written by the page, which
gave the same 208 contacts, names and positions as a run named from IntrAnat. On the 19 FaceDuration
patients: the cohort page, and density maps equal to a direct count. The test clicks were scripted:
nobody has named a patient with the page yet. The right-drag is untested. The page cannot move a
contact or correct an end from the strip.
