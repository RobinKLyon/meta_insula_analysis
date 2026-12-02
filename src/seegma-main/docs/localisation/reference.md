# Localisation reference

Sites, configuration keys, electrode models, limits and files written. How to run the localisation:
[README.md](README.md); how the steps work and how accurate they are:
[technical_details.md](technical_details.md). Code: `library/seegma/localisation/`.

## Sites

The method is the same at every site; what differs is how the CT is brought into T1 space and where
the names come from. `seegma-localise init --site <name>` writes a commented template.

| case | `--site` | images | `[coregistration]` | `[naming]` | `[counts] source` |
|---|---|---|---|---|---|
| Grenoble, archived (IntrAnat/BrainVISA project) | `grenoble-intranat` | the CT and T1 `.nii` | `brainvisa` + `brainvisa_dir` | `intranat` | `reference` |
| Grenoble, new patient (DICOM, no IntrAnat) | `grenoble` | NIfTI from `dcm2niix` | `mri_coreg` | `table` (two clicked contacts per lead) | `channels` |
| UAB, ROSA plan | `rosa` | `CT.nii`, `MRI.nii` | `mri_coreg` | `rosa`: the folder of `Trajectory.xml` + `ElectrodeDefinition.xml`; add `[shafts] models` | `none` or `channels` |
| UAB, VERA mapping table | `uab` | `CT.nii`, `MRI.nii` | `mri_coreg` | `uab-mapping` (`03_electrode_mapping_MNI_with_region.csv`) | `reference` |
| Brno | `brno` | `native_ct_cropped.nii`, `native_mri_cropped.nii` | `shared-grid` | `brno-workbook` + `workbook_subject` | `reference` |
| anything else | | | `shared-grid` if the images share a grid, `mri_coreg` otherwise, `matrix` with a CT-voxel → T1-scanner 4×4 | the best reference there is, `table` at worst | |

- *Grenoble, archived.* Never use `mri_coreg` on these CTs: their NIfTI headers are placeholders
  that mirror left and right. The BrainVISA `.trm` maps the CT's scanner-based frame (its `.minf`)
  to the T1's (`brainvisa.py`). IntrAnat supplies names and counts, not positions, except to choose
  an electrode model ([`[tubes]`](#tubes-the-electrode-model-of-each-lead)). It numbers contacts on
  two digits (`B01`), so a lead whose name ends with a digit (`L1`) has contacts `L101`...; seegma
  reads and writes such names the same way (`naming.split_intranat_contact`, `naming.contact_name`,
  `naming.split_known_lead`).
- *Brno.* The workbook's coordinates are template-scaled and 5-8 mm off the metal (one patient
  mirrored in y): it is registered onto the detected shafts and used for names, direction and counts
  only. Ask for uncropped T1s (two of six were cropped through the brain). Two names on one
  trajectory (`B`, `Bm`) are left unnamed. Ignore a lone reference contact (`eA12`) reported as
  "recorded, not localised".
- *ROSA plan.* Each planned trajectory becomes points every 3.5 mm, registered onto the detected
  shafts; the plan decides names only. `NElectrodes` and `Spacing` in `ElectrodeDefinition.xml` are
  typed by the VERA user: they place no contact, and `NElectrodes` only breaks a tie between
  electrode models the CT fits equally. A lead planned but not implanted shows as `NOT MATCHED`.
  `.ros` files are not read.
- *ROSA plan, a lead numbered from the wrong end.* Contact 1 is the end deeper from the brain
  surface, and the QC warns when the plan disagrees. A tip lying at the surface defeats this rule
  ([example](technical_details.md#a-lead-numbered-from-its-wrong-end)): set
  `[naming] reverse = ["LTP-Occ"]` (the lead's name) and run `--steps name anat qc benchmark --force`.
  The lead is numbered from its other end, contacts tracked past the old outer end are dropped, and
  the report lists the lead as reversed. A name in `reverse` that the plan does not hold is an error;
  a plan lead left unmatched is skipped and logged.
- *VERA project.* The project's T1 (`MRI_Loader/Data/MRI.nii`) may be the stereotactic planning
  scan, a 3D turbo spin echo that FreeSurfer reconstructs with half the cortex
  ([Which T1](README.md#which-t1)). Give a 3D gradient echo of the same pre-implant session as
  `[images] t1` (`SAG MPRAGE`, `MP2RAGE PRE_UNI` at UAB). Without a recording, write the first column
  of `S0xx_segmentation_labels.xlsx` or `S0xx_ch_names_labels.xlsx` (`1LTP-Occ1`, `l^amy1`) as a
  channels.tsv, without the plan's numeric prefix and `^`, and set `[counts] source = "channels"`.
- *UAB mapping table.* Not yet run on UAB images. Check `naming.png`, `leads.png` and, if the
  electrodes are not 3.5 mm, the estimated pitch of the first patients.
- *No reference at all.* Build a `table` reference by hand, two contacts per lead
  ([viewer.md](viewer.md#name-the-electrodes-by-hand)).

## Configuration reference

The subject's TOML, as `seegma-localise` reads it. Paths are absolute or relative to the file. An
unknown section or key, or a value outside those listed, stops the run (`config.validate`).

```toml
subject = "sub-101"                   # also the FreeSurfer subject name by default
output_dir = "localisation"           # results in <output_dir>/<subject>/

[images]
ct = "..."                            # post-implant CT, NIfTI
t1 = "..."                            # pre-implant T1, NIfTI

[coregistration]
method = "mri_coreg"                  # shared-grid | brainvisa | mri_coreg | matrix
brainvisa_dir = ""                    # brainvisa: folder with the .minf / .trm files
matrix = ""                           # matrix: text file, 4x4 CT voxel -> T1 scanner mm

[freesurfer]
home = ""                             # empty: $FREESURFER_HOME
subjects_dir = ""                     # required; the script sets <output_dir>/freesurfer
subject = ""                          # default: subject
threads = 6
hcp_mmp1_annot_dir = ""               # folder with lh/rh.HCPMMP1.annot; empty: HCP-MMP1 reads N/A

[naming]
reference = "none"                    # none | intranat | brno-workbook | uab-mapping | table | rosa | preproc-anat
path = ""                             # rosa: the folder of Trajectory.xml + ElectrodeDefinition.xml
workbook_subject = ""                 # brno-workbook only
frame = "auto"                        # auto | native | other (auto: intranat, table and preproc-anat native, others registered)
channels = ""                         # optional BIDS channels.tsv
reverse = []                          # leads to number from their other end, e.g. ["LTP-Occ"] (below)
manual = ""                           # the leads placed by hand in the viewer: <subject>_manual_leads.csv
warning = ""                          # repeated at the top of the QC report (the script: copies of the reference differ)

[counts]
source = "reference"                  # reference | channels | none (rosa: channels or none)
external_max = -1                     # `external` candidates past each named lead's end; -1: 2 with a catalogue, 4 without

[detection]                           # rarely changed
mask_margin_mm = 6.0
sigma_mm = 0.5
min_sep_mm = 1.5
frac = 0.5                            # metal threshold between brain median and the upper tail

[shafts]
models = ""                           # electrode-model catalogue; empty: a free pitch is estimated
pitch_range = [2.5, 6.0]              # pitches searched without a catalogue (a lead spaced wider is fitted at half)
min_depth_mm = 5.0                    # a shaft must reach this far inside the brain
pitch_tol_mm = -1                     # > 0: drop shafts whose pitch differs from the subject's median

[tubes]                               # the electrode model of each lead (optional)
implantation = ""                     # IntrAnat .elecimplant: leads laid out on their model, those
catalogue = ""                        # spaced under pitch_range[0] placed from their metal tube
models = {}                           # lead = "model", over the .elecimplant, e.g. {K = "Alcis-2069-EPC-18E-20"}

[surface]                             # grids and strips, placed on the CT's metal from the reference (below)
grids = true                          # every reference lead whose contacts form a sheet is placed as a grid
leads = []                            # strips (and other grids) to place so, e.g. ["LBT"]
gate = 0.45                           # a contact takes a CT peak within this share of its lead's spacing
project = true                        # anatomy and MNI at each contact's projection onto the brain's envelope

[atlases]                             # empty: the atlas's column reads N/A
nilearn_data = ""
aal3 = ""
hcp_mmp1_volume = ""
julich_brain = ""                     # the Julich-Brain data package from EBRAINS, unzipped (below)

[segmentations]                       # optional, none by default: one column of the anatomy file per table
# [segmentations.THOMAS]
# volume = "/path/to/thomas_LR.nii.gz"               # a label volume made on this patient's own T1 (for THOMAS:
# lut = "/path/to/thomas_LR_lut.txt"                 # both written by labels.combine_thomas, below); `value name`
#                                                    # per line; empty: FreeSurferColorLUT.txt
# [segmentations.FS-thalamus]
# volume = "{fs_dir}/mri/ThalamicNuclei.mgz"  # {fs_dir}: this subject's recon-all folder

[benchmark]
reference = ""                        # an anatomy file of the same patient to score against
```

### What the script finds by itself

`generate_anatomy_file.py` writes each subject's TOML again at every run. Each key comes from what
`prepare.find_inputs` works out from the patient's folder, from a parameter of `cfg_anatomy.py`
([README](README.md#configuration)), from the `overrides` dict in the script (inputs given instead
of searched for; keys in `prepare.OVERRIDES`), or from the `extra` dict of `cfg_anatomy.py`. `extra`,
`{section: {key: value}}`, is merged last, into every subject of the run: `{subject}` in a text value
stands for the subject, a table inside a table is written `'segmentations.NAME'`, and an unknown
section or key stops the run before it starts. Empty values are left out, so the defaults above
apply. `vera_project` (which VERA project of a folder holding several) and `allow_spin_echo` are
parameters of `cfg_anatomy.py` with no TOML key.

| key | what the script writes | to set it by hand |
|---|---|---|
| `subject`, `output_dir` | `subjects` and `output_dir` of `cfg_anatomy.py` | those parameters |
| `images.ct`, `images.t1` | found by `find_inputs()` | the T1 alone: `t1` of `cfg_anatomy.py`, per subject ([Which T1](README.md#which-t1)); the CT: teach the script the layout ([Adding a centre](#adding-a-centre)), or set `ct` and `t1` in `overrides` |
| `coregistration.method` | `brainvisa` when the CT has a `.nii.minf`, `shared-grid` when CT and T1 share a grid, `mri_coreg` otherwise | `coregistration` in `overrides` |
| `coregistration.brainvisa_dir` | where the CT is | `brainvisa_dir` in `overrides` |
| `coregistration.matrix` | nothing | with `coregistration='matrix'`: a 4×4 CT voxel → T1 scanner mm computed elsewhere, `matrix` in `overrides` |
| `freesurfer.home`, `freesurfer.threads` | `freesurfer_home` and `threads` of `cfg_anatomy.py` | those parameters |
| `freesurfer.subjects_dir` | `<output_dir>/freesurfer` | `extra` |
| `freesurfer.subject`, `freesurfer.hcp_mmp1_annot_dir` | nothing | `extra` |
| `naming.reference`, `naming.path` | the reference found in the folder (below) | `naming_reference`, `reference_path` of `cfg_anatomy.py` |
| `naming.frame` | nothing (`auto`: `native` or `other` from the kind of reference); `other` for a table written from the electrodes of a VERA project | `naming_frame` in `overrides` |
| `naming.workbook_subject` | Brno: the digits of the subject's name | `workbook_subject` in `overrides` |
| `naming.channels` | the folder's `*channels.tsv`, when it holds exactly one | `channels` in `overrides` |
| `naming.warning` | when the copies of a reference differ (below) | |
| `naming.reverse` | nothing | `extra` |
| `counts.source` | ROSA plan: `channels` with a `channels.tsv`, `none` without; a `table` reference (not one written from a VERA project) with a `channels.tsv`: `channels`; otherwise `reference` | `counts_source` in `overrides`, or `extra` |
| `counts.external_max` | nothing | `extra` |
| `[detection]` | nothing | `extra` |
| `shafts.models`, `shafts.pitch_range` | `electrode_models` and `pitch_range` of `cfg_anatomy.py` | those parameters |
| `shafts.min_depth_mm`, `shafts.pitch_tol_mm` | nothing | `extra` |
| `[tubes]` | when the folder holds one `.elecimplant` naming a model of a catalogue ([below](#tubes-the-electrode-model-of-each-lead)) | `extra`, to set it or to empty it |
| `[atlases]`, `[segmentations]` | nothing | `extra` |
| `benchmark.reference` | the naming reference when it is an IntrAnat export or an anatomy file of the preprocessing, else the only such file of the folder | `extra` |

The naming reference is recognised from the file:

| file | read as |
|---|---|
| recognised by its header | IntrAnat export |
| recognised by its extension | Brno workbook |
| recognised by its folder | ROSA plan |
| `.csv` with `contact` (any case) and `MNI` columns, no `ElectrodeName` | UAB mapping |
| `.csv` with `Contact`, `ElectrodeName` and `MRI` (or `MNI` in older files; both hold positions in the patient's T1) | anatomy file of the preprocessing |
| `contact, x, y, z` columns | table |

Of several files of one kind (an IntrAnat export at the subject's root and its copy in
`implantation/`), the most recent is used, and the log says whether they agree. When they do not, a
warning names the leads that differ, in the log and at the top of the QC report (`[naming] warning`),
since a file's date may be that of its last copy. Files of several kinds stop the subject, as do
several ROSA plans or Brno workbooks (set `reference_path`), unless exactly one is a ROSA plan: the
leads are then named after the plan, and the other files are left to the `benchmark` step.

### The script or `seegma-localise`

The script finds and prepares the inputs, writes the TOML and runs the steps of
`seegma-localise run`, for one patient or several. Use `seegma-localise` on the TOML for what the
script has no cell for (`check`, `cohort`, `view`, `run --jobs`), on a server, where the TOML is what
travels, and for a setting of a single subject (`extra` applies to every subject of the run). The
script overwrites the TOML at every run: once you edit a TOML by hand, continue with
`seegma-localise run`, or move the setting into `cfg_anatomy.py`.

### `[counts]`: how many contacts a lead has

| `source` | each lead's contact count comes from |
|---|---|
| `"reference"` | the naming reference |
| `"channels"` | the recording's `channels.tsv` (`[naming] channels`) |
| `"none"` | the CT alone, where it ends the lead |

A ROSA plan gives no counts: use `channels` or `none` (`reference` is an error). With a reference
that numbers every contact (`config.COUNTING_REFERENCES`: IntrAnat export, contact table, Brno
workbook, UAB mapping, anatomy file), `none` is usually left over from a first run named from a ROSA
plan or without names. Each lead's length then comes from the CT alone, too long into the bolt or
too short past a missed contact. `seegma-localise check` prints a `note` and the run goes on: set
`source = "reference"`.

`external_max = -1` gives each named lead 2 `external` candidates past its end with a catalogue, 4
without. Set it to 0 for a centre that does not plug the outer contacts (Grenoble).

### `[tubes]`: the electrode model of each lead

An IntrAnat `.elecimplant` (`implantation/<name>.elecimplant` in a Grenoble project) gives each
lead's electrode model. `[tubes]` names the file (`implantation`) and the catalogue holding its
models (`catalogue`); the two go together. The script fills the section when the folder holds
exactly one `.elecimplant` and a naming reference, with the catalogue of
`localisation/electrode_models/` that names its models (`prepare.tubes_settings`; a model is
recognised with or without its maker in front, `Dixi-D08-15AM`).
`extra = {'tubes': {'implantation': '', 'catalogue': ''}}` turns it off.

The `name` step then lays each lead out on its model where the CT fit chose another geometry
(`pipeline.implantation_models`, `shafts.lay_out_model`), such as the second triplet of a Dixi
MM08-06B, 16-32 mm past the first. Without an `.elecimplant`, that lead comes out as a 9-contact lead
with contacts 4-6 on its body. Also:

- a model the CT contradicts (a contact seen deeper than its contact 1, or two past its last) is
  refused, and the QC says so; a single contact past the last is the lead's end or its bolt, and is
  dropped;
- for a lead the file gives no model, or one whose contact count is not the reference's, a reference
  in T1 space names the model: the catalogue model whose offsets reproduce its contacts within
  0.5 mm (`shafts.model_from_reference`). The QC names these leads; their benchmark is not
  independent of the reference;
- leads spaced under `pitch_range[0]` (Alcis 2069-EPC-18E-20 and 15E-20, 2 mm) are placed from their
  metal tube.

The log names the models no catalogue holds: such a lead keeps the fitted model or, spaced under
`pitch_range[0]`, is not placed until its model is added.

Without an `.elecimplant`, or to correct one, `models` gives a lead's model in the TOML, with
`catalogue` holding it: `models = {K = "Alcis-2069-EPC-18E-20", "X'" = "Alcis-2069-EPC-18E-20"}` (a
name with a prime in quotes; F' and Fp are the same lead). A lead of `models` replaces the file's.
`seegma-localise check` refuses a model that neither `catalogue` nor `[shafts] models` holds.

### `[surface]`: grids and strips

A grid or a strip lies on the cortex: the CT shows a sheet or a curved row of discs, which the search
for straight leads does not find. With a reference that places every contact (a VERA project, a
contact table), the `name` step places them from it: each reference contact moves onto the CT peak
nearest it, and the contacts the CT does not show follow their neighbours (`surface.place_surface`;
`kind` `surface` and `surface-interpolated`; how in
[technical details](technical_details.md#grids-and-strips-name)). A reference lead whose contacts form
a sheet is a grid and is placed so by default. A strip is a row like a depth lead, so it is placed so
only when `leads` names it; a reference lead no lead of the CT matched and spaced 8 mm or more is
named by the QC as a possible strip.

The T1 is taken before the implantation and the CT after it, and the brain sinks under a grid: in the T1's
frame, a grid's metal lies inside the cortex, some of its contacts in white matter. With `project = true`
the `anat` step labels each grid and strip contact, and places it in MNI, where it projects onto the
brain's envelope (the brain with its sulci filled), and the anatomy file gives that position, with
`projected_mm`, the distance from the metal. `contacts.tsv`, the lead figure and the viewer keep the
metal's position. The QC names a contact moved more than 10 mm.

A grid or strip the placement gets wrong is placed by hand in the viewer
([a grid or a strip](viewer.md#a-grid-or-a-strip)). The lead figure shows a grid unrolled: the CT
read along the surface through its contacts.

VERA lists some electrodes under two names (a grid as `GRID-Gray` and `Ant-Inf-Grid`, two strips again
as one `STRIP`). A reference lead whose every contact another lead holds is left out
(`surface.drop_aliases`); of two names, the one the recording uses (`[naming] channels`) is kept, else
the one listed first. `naming.json` lists them under `reference_aliases`, and the QC repeats it.

### Optional atlases

| atlas | key | column | source |
|---|---|---|---|
| HCP-MMP1 on fsaverage | `freesurfer.hcp_mmp1_annot_dir` | `HCP-MMP1` | figshare 3498446 |
| AAL3 | `atlases.aal3` | `MNI-AAL3` | GIN AAL page; download it in a browser (the server's certificate chain fails in scripts) |
| HCP-MMP1 MNI volume | `atlases.hcp_mmp1_volume` | `MNI-HCP-MMP1` | "The-HCP-MMP1.0-atlas-in-FSL" |
| Brodmann, Juelich, Harvard-Oxford | `atlases.nilearn_data` | `MNI-Brodmann`, `MNI-JulichBrain`, `MNI-HarvardOxford` | downloaded by nilearn |
| Julich-Brain 3.1 | `atlases.julich_brain` | three columns, next section | EBRAINS |

Destrieux, DKT, aseg and grey/white come from `recon-all` and are always there.

## Julich-Brain 3.1

Set `atlases.julich_brain` to the folder holding `fsaverage_surface/` and
`maximum-probability-maps*/` of the data package, downloaded from the EBRAINS page of the atlas
(free account, licence CC BY-NC-SA 4.0: cite Amunts et al., Science 2020) and unzipped. On the lab
servers it is in `/data1/atlases/JulichBrain_3.1` (big-volta) and
`/scratch/nathan/atlases/JulichBrain_3.1` (big-meta; [server.md](../server.md)). Three columns are
added after the IntrAnat ones:

| column | space | how a contact is labelled | use |
|---|---|---|---|
| `Julich-Brain` | patient | as HCP-MMP1: the `hcp` step projects the fsaverage labels onto the patient's surfaces, and a contact gets the nearest grey-matter label within 5 mm. Holds the 148 cortical areas, the `GapMap-*` labels (cortex between areas not yet mapped) and, in a deep structure, FreeSurfer's name for it (the package has no surface version of the deep areas) | for inference, rather than the MNI column |
| `Julich-Brain-deep` | patient | the deep areas (amygdala, hippocampal subfields, thalamic nuclei, ventral striatum, basal forebrain, cerebellum): the maximum-probability map read through the SynthMorph field, kept in `<output_dir>/<subject>/julich_deep.nii.gz` with its names in `julich_deep.lut.txt`, to open over the T1. The area of the contact's own voxel, else N/A | only as good as the warp: a guide to which area a contact is near; check the contacts that matter against the T1 |
| `MNI-Julich-Brain` | MNI | the 207-area maximum-probability map (the package's "MNI152" is ICBM152 2009c asymmetric, our space). No gap maps, so N/A where the native column reads one | agrees with the native column for about half of the cortical contacts, the usual cost of labelling after a warp |

Names carry `L_` or `R_`. `MNI-JulichBrain` is a different atlas, the older Juelich atlas that FSL
ships. The measurements: [technical details](technical_details.md#julich-brain-what-was-measured).

## Segmentations made outside the pipeline

To add a parcellation the pipeline does not compute (the thalamic nuclei, say) as a column of the
anatomy file, name it in `[segmentations]`. The table's name is the column's name (not one of
IntrAnat's), with:

- `volume`: an integer label volume made on the patient's own T1, in the scanner space of
  `images.t1` (any voxel grid: it is read through its own affine). `{fs_dir}` stands for the
  subject's FreeSurfer folder.
- `lut` (optional): `value name` per line, as in FreeSurferColorLUT.txt. Without it,
  FreeSurferColorLUT.txt names the values, which covers FreeSurfer's own thalamic segmentation.

A value with no name stops the step, as does a volume missing when `anat` runs. A contact gets its
own voxel's label, with no nearest-label rule (unlike Destrieux).

Two tools make such a volume. They use different nomenclatures, and both can be written side by
side and compared on the contacts that matter to a study
([what was measured](technical_details.md#thalamic-segmentations-what-was-measured)). Whichever you
use, check the label of the contacts in a thalamic target against the image.

### HIPS-THOMAS

[HIPS-THOMAS](https://github.com/thalamicseg/hipsthomasdocker) (research use only) runs on the T1 of
`images.t1`, from the container image `anagrammarian/sthomas` (about 15 GB as an Apptainer image).
Build the image once, then run it in a folder holding the T1 as `T1.nii.gz` and nothing else (`-t1`
for a standard T1; about 20 minutes):

```bash
apptainer build sthomas.sif docker://anagrammarian/sthomas
apptainer exec --cleanenv --bind $PWD:/data --pwd /data sthomas.sif /thomas/src/hipsthomas.sh -v -t1 -i T1.nii.gz
```

On Ubuntu 26.04, Apptainer needs an AppArmor profile allowing user namespaces for its `starter`,
which an administrator loads once per machine.

`labels.combine_thomas(folder, out_nii, out_lut)` then merges the two sides into one volume (left
keeps THOMAS's label number, right is 100 more) and writes its lookup table (`Left-CM`,
`Right-VLP`): the `volume` and `lut` of the section. It reads only the cropped images,
`left/EXTRAS/thomas_L.nii.gz` and `right/EXTRAS/thomas_R.nii.gz`: on a T1 stored as RAS (UAB, VERA's
MRI.nii) the full-size ones (`thomasfull_*`, the per-nucleus files outside EXTRAS) came out mirrored
in x and z, and the THOMAS README does not publish the numbering of the composite
`sthomas_LR_labels.nii.gz`. Compare a new run with another segmentation before using it.

### FreeSurfer's thalamic nuclei

On the finished `recon-all` subject (a few minutes; plain Python, no MATLAB runtime):

```bash
segment_subregions thalamus --cross <subject> --sd <subjects_dir> --threads 4
```

It reads `mri/norm.mgz` and `mri/aseg.mgz`, and writes `mri/ThalamicNuclei.mgz` (0.5 mm grid, 47
labels named in FreeSurferColorLUT.txt, so no `lut`), `ThalamicNuclei.FSvoxelSpace.mgz` (the same on
the 1 mm grid, which loses the smallest nuclei) and `ThalamicNuclei.volumes.txt`. Use the first:
`volume = "{fs_dir}/mri/ThalamicNuclei.mgz"`.

## Electrode models

Without a catalogue, each lead's spacing is estimated (2.5-6 mm). That fits DIXI leads and fails on
others: a 10 mm lead is fitted at 5 mm with invented contacts, a 5 mm lead with extra peaks near the
tip at 2.5 mm and cut in two, and a lead with clusters fits no single pitch.

A catalogue lists the leads a centre implants, one entry per manufacturer reference:

```toml
[[model]]
name = "MM08_09A33D09"            # as the data sheet writes it
nb_contacts = 9
contact_distance = 3.9            # centre to centre, mm
contact_length = 2                # optional
active_length = 33.2              # optional: checked = (nb_contacts - 1) * contact_distance + contact_length

[[model]]
name = "dixi-clusters-3-3"
nb_contacts = 6
contact_distance = [3.5, 3.5, 10, 3.5, 3.5]   # one distance per gap
```

| field | |
|---|---|
| `name` | the reference as the data sheet writes it; the log, `shafts.tsv` and the QC warnings show it for each lead |
| `nb_contacts` | the number of contacts |
| `contact_distance` | centre to centre: contact plus insulator, not the insulator alone (a DIXI Microdeep with 2 mm contacts and 1.5 mm of insulator is 3.5). An unevenly spaced lead takes a list of `nb_contacts - 1` distances, one per gap. Write decimals with a point (4.8), never a comma, which makes TOML read two values |
| `contact_length`, `active_length` (optional) | the length of one contact; the exploration length, first contact to the end of the last. They change nothing in a localisation (the fit works on contact centres), but are checked against the other fields when the catalogue is read, which catches a model typed from the wrong row. A lead of active length L, pitch p and contact length c has (L - c) / p + 1 contacts |

Each model is slid along each lead in both directions; the one keeping the most contacts wins, ties
going to the fewest empty contacts. When the refit of a whole lead picks an unevenly spaced model,
the evenly spaced models get one more try, stretched by up to 3% either way (a lead's spacing in the
CT departs from its data sheet's by up to about 2%), and replace it if one keeps more contacts and
leaves none empty. The contacts are the CT's peaks plus, once the lead is grouped, the maxima along
its axis that the metal threshold missed (the 3 mm cluster of an Ad-Tech thalamic lead often sits
just below it). The model adds the missing contacts and those inside the bolt: at its own distances
when it is unevenly spaced, fits the lead tip first and has the lead's contact count
(`shafts.model_steps`), at the lead's spacing in the CT otherwise.

When the CT does not resolve the group of a clustered lead, the CT alone cannot always tell its 4, 6
or 8 contacts 3 mm apart (Ad-Tech SP47X, SP48X, SP49X), and the lead can come out numbered one or two
off. With a reference that places every contact (a UAB VERA table, IntrAnat), the `name` step then
takes the model the reference's own spacing describes, when that model or the fitted one is unevenly
spaced: the catalogue model within 1 mm of the reference's contacts (at a scale of 0.94 to 1.06 for a
registered reference, which keeps a little of its frame's size; exactly, within 0.5 mm, for one in
the native frame; the reference's contacts more than 1 mm past the lead's metal in the CT, inside the
bolt, left out), 0.5 mm closer than any model of another geometry, and lays the lead out on it
(`pipeline.reference_models`; `reference_models` in `naming.json`). It also lays out a lead fitted to
that same model when the layout gives a contact the CT shows another number: a Behnke-Fried lead
(3 mm, then 5.5) whose contacts 1 and 2 form one blob in the CT had its deep end filled one 5.5 mm
step in, onto contact 2. The QC names these leads, whose benchmark is no longer independent of the
reference. A lead no model matches that closely keeps the
fitted one. The QC also names each lead in two spacings whose numbering the CT does not confirm: a contact placed
where the CT shows none, or two contacts seen at the distance the model puts between contacts one to
three numbers further on (`qc.two_spacings`); check its model against the implantation sheet. It also
names a lead seen one contact in two, the others interpolated (`qc.half_spacing`): fitted at half its
spacing, with twice its contacts, which happens without a catalogue to a lead spaced wider than
`pitch_range`.

A model's length cannot be observed: of two models differing only in length, the one matching the
ROSA plan's `NElectrodes` wins, else the shortest. List only the lengths the centre implants, from
the manufacturer actually implanted: a catalogue without the lead's spacing fits the wrong model
(UAB ans911: DIXI-spaced 3.5 mm leads came out as 7 mm Ad-Tech leads, one contact in two). Start
from `localisation/electrode_models/DIXI_models.toml`, `adTech_models.toml` or `Alcis_models.toml`
(one per manufacturer) and replace their numbers with your references.

## Known limits

- Thresholds (depth filter 5 mm, orientation rule 15 mm, bolt trimming) were tuned on seven
  patients; Brno revealed three failures, now fixed. A new site may find more: check `leads.png`.
- Deep contacts the peak search misses are recovered only on a named lead with a count.
- Contacts inside the bolt exist only as a count: a wrong count gives wrong contacts.
- Leads whose deepest contact is less than 5 mm inside the brain are dropped unless the reference
  rescues them.
- Cropped T1s degrade FreeSurfer and MNI near the cut.
- Grids and strips are placed only from a reference that places every contact, or by hand; strips must
  be named in `[surface] leads`. A grid or strip contact the CT does not show (a disc under another,
  two strips overlapping) is placed with its neighbours, and the QC names the lead.
- Names need a reference. Two leads aimed at each other across the midline and grown as one are
  split only when the matching named neither and the reference places every contact (not a ROSA
  plan); a microwire bundle on its named macro lead is left to you.

## Files written

Everything goes to `<output_dir>/<subject>/` (the reconstruction to `<output_dir>/freesurfer/`),
nothing to `data_path`.

| file | written by | |
|---|---|---|
| `<subject>_localisation.toml` | the script, at every run (`seegma-localise init` writes a template) | the run's configuration, what `seegma-localise run` takes and what travels to big-volta |
| `generate_anatomy_file.log`, `files_used.json` | the script | every message; which file was used as what |
| `nifti/`, `brainvisa_inputs/`, `naming_reference_vera.csv` | the script | inputs converted for the run: DICOM series as NIfTI, the BrainVISA transforms gathered in one folder, the electrodes of a VERA project as a naming table |
| `inputs.json` | `inputs` | what the image headers say, and the warnings repeated at the top of the report |
| `t1_brainmask.nii.gz` | `brainmask` | the brain mask of the T1 |
| `ct_vox_to_t1.txt`, `coreg/` | `coregister` | the 4×4 matrix, CT voxel → T1 scanner mm; the files of `mri_coreg`, with that method |
| `peaks.tsv`, `detection.json` | `detect` | the candidate contacts in T1 mm; the metal threshold used and the number of peaks (the report and the viewer read the threshold there) |
| `shafts.tsv`, `rejected_seeds.tsv` | `shafts` | the leads, slot by slot, with the model fitted; the seeds set aside for not reaching into the brain, which the reference may rescue |
| `contacts.tsv` | `name` | the named contacts in T1 mm, with their `kind` |
| `naming.tsv` | `name` | one row per named shaft: its reference lead, its distance to it, the direction, and `match_pass`, the pass that named it (1 the matching, 2 the leftovers, 3 a seed rescued by the reference, 4 a lead split from a shaft by the reference) |
| `naming.json` | `name` | how the naming went: the leads named and those of the reference left unmatched, the numbering direction, and, when they happened, `split_by_reference` and `joined_by_reference` (the leads the reference took out of a shaft or completed with a piece, with their shafts and contacts), `deep_filled`, `tubes`, `implantation_models`, `reference_models`, `reversed_by_configuration`, `external_candidates`, `recorded_localised`, `placed_by_hand`, `surface` and `surface_by_hand` (each grid or strip: its shape, contacts, how many on metal, how far it moved from the reference), `reference_aliases`, `unmatched_wide` (unmatched reference leads spaced as strips) |
| `native_to_reference.txt` | `name` | the transform from the T1 to the frame of the reference |
| `naming_unmatched.tsv` | `name` | with a registered reference, what was found about each reference lead left unmatched; absent when none is |
| `<output_dir>/freesurfer/<subject>/`, `<output_dir>/freesurfer/logs/<subject>.log` | `recon_all` | the reconstruction (~1 GB) and its log |
| `mri/HCPMMP1+aseg.mgz`, `mri/JulichBrain31+aseg.mgz` in the reconstruction; `julich_fsaverage/` | `hcp` | the two atlases on the patient's surfaces, each when its folder is set; Julich-Brain's fsaverage labels as an annotation |
| `<subject>_anat.csv` | `anat` | the anatomy file |
| `julich_deep.nii.gz`, `julich_deep.lut.txt` | `anat` | the deep Julich-Brain areas in the patient's space, with `atlases.julich_brain` |
| `qc/index.html` | `qc` | the report (`coregistration.png`, `leads.png`, `naming.png`, `glass_mni.png`, `summary.json`, and the two figures of `benchmark` once it has run); each figure carries the seegma that drew it in its corner |
| `benchmark.json`, `benchmark_matched.tsv`, `qc/benchmark.png`, `qc/benchmark_leads.png` | `benchmark` | scores against an existing anatomy file, the contacts paired, the figure of the errors and the same comparison lead by lead on the CT |
| `steps.json` | every step | which seegma (version and commit) made each step, and when; the QC page shows it, and warns when the steps were made by different versions |
| `<subject>_leads.csv`, `<subject>_leads.csv.before_<time>`, `<subject>_manual_leads.csv` | the [viewer](viewer.md#name-the-electrodes-by-hand) | the naming table of electrodes named by hand, and the clicks of the leads, grids and strips placed by hand (`lead, n, point, x, y, z, num, rows, surface`), the only files the page writes; a table that was there before is kept beside it, once |
| `cohort_summary.tsv`, `pitch.png`, `glass_mni_all.png` | `seegma-localise cohort`, in the folder given to `-o` | one row per subject (naming, benchmark, tissue check, warnings), the pitch of every lead by subject, every subject's contacts on one MNI glass brain |

A step is redone when its file is missing: deleting a file costs its step (`recon_all` 1-3 h, the
rest minutes).

The preprocessing builds its own BIDS `electrodes.tsv` from the anatomy file; to write one here:
`anat_table.write_bids_electrodes(anat_table.anatomy_table(contacts, fs_dir, lut), path,
frame='native'|'mni')`. The anatomy file stays in the results folder: copy it next to the recordings
(`prepare.copy_anatomy_file()` does it and refuses to write inside the repository), or give its full
path in the `anat_file` column of the preproc table.

## Adding a centre

Teach the script a folder layout it does not recognise, so that the centre's next patients are
recognised too:

1. write `find_<centre>(data_path)` in `folders.py` (next to `find_vera`, `find_brno`), returning
   `None` or a dict with `layout`, `ct`, `t1` and what else the layout gives;
2. add it to the layouts tried in `find_inputs()` (`prepare.py`); two layouts matching one folder
   is an error;
3. for a new kind of naming file, add an `is_*()` to `references.py` (and its branch in
   `reference_type` and `find_naming_references`), its reader to `naming.py` (`read_reference`), and
   its name to `REFERENCES` in both `references.py` and `config.py` (and to
   `config.COUNTING_REFERENCES` when it numbers every contact);
4. describe the layout in the docstring of `find_inputs()`.
