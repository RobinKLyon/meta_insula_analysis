# Localisation

`localisation/generate_anatomy_file.py` turns a post-implant CT and a pre-implant T1 into the
patient's anatomy file, `<subject>_anat.csv`: the name of every contact, its position in the
patient's T1 and in MNI space, and its anatomical labels. The preprocessing reads this file to know
which channels are contacts and where they are.

It needs FreeSurfer 8, so it runs on Linux or macOS, or in Ubuntu under WSL on Windows
([install.md](../install.md)). Sites, configuration keys and electrode models:
[reference.md](reference.md). Method and accuracy: [technical_details.md](technical_details.md).
Viewing the contacts in the browser, and naming electrodes by hand: [viewer.md](viewer.md).

## What it needs per patient

One folder per patient under a data folder, holding:

| file | |
|---|---|
| the post-implant CT | NIfTI, or DICOM (converted by `dcm2niix`) |
| the pre-implant T1 | a 3D gradient-echo T1 (MPRAGE, SPGR/BRAVO, MP2RAGE), about 1 mm, whole head, preferably without contrast agent ([which T1](#which-t1)) |
| a naming reference | what says which trajectory is `A` and which is `B'`: the ROSA plan (`Trajectory.xml` + `ElectrodeDefinition.xml`), an IntrAnat export, a VERA project, the Brno workbook, or a table you write ([below](#no-naming-reference-name-the-electrodes-yourself)) |

The naming reference gives names, numbering direction and contact counts, never positions:
positions come from the CT, labels and MNI coordinates from FreeSurfer. A reference a few millimetres
off, or in another space, is fine.

The script recognises the folder layout of each site. Two examples:

```
Grenoble (IntrAnat/BrainVISA files side by side)      UAB (VERA project)
<data_path>/sub-xxxx/                                <data_path>/ansXXX/VERA_<name>/
├── Gre_2026_QZAn.nii                (T1)            ├── CT_Loader/Data/CT.nii
├── Gre_2026_QZAn-CTpost_<date>.nii  (CT) + .minf    ├── MRI_Loader/Data/MRI.nii
├── CT-..._TO_Scanner_Based.trm + .minf              └── Import_ROSA_File/Data/
├── CT-..._TO_t1mri_T1pre_<date>.trm + .minf
└── Gre_2026_QZAn.csv                (IntrAnat export)
```

Every layout is listed in the docstring of `find_inputs()` (`library/seegma/localisation/prepare.py`);
to add one, see [Adding a centre](reference.md#adding-a-centre).

## Configuration

Copy `localisation/template_cfg_anatomy.py` to `localisation/cfg_anatomy.py` and fill in its first
section (`data_path`, `subjects`, `output_dir`, `electrode_models`); the rest has working defaults:

| parameter | |
|---|---|
| `data_path` | the data folder, one sub-folder per patient |
| `subjects` | the sub-folders to process; empty: all |
| `output_dir` | where results go (`<output_dir>/<subject>/`, FreeSurfer in `<output_dir>/freesurfer/`); outside `data_path` and outside the repository |
| `electrode_models` | the catalogue of the centre's electrodes, one per manufacturer in `localisation/electrode_models/`; empty: each lead's spacing is estimated from the CT |
| `freesurfer_home` | empty: `$FREESURFER_HOME` |
| `threads` | CPU threads given to FreeSurfer |
| `steps` | the steps to run; empty: all, skipping those already done |
| `force` | `True` runs again the steps already done |

Leave `electrode_models` empty rather than guess: with a catalogue that lacks the implanted
electrode, the nearest wrong model is fitted and the numbering drifts along the lead.

The SELDOM NEEDED block is for unusual runs, `t1` and `allow_spin_echo` for a T1 that will not do
([which T1](#which-t1)), and `extra` for settings without a parameter (optional atlases,
`[segmentations]`, `[naming] reverse`, `[tubes]`). Everything else is found in the patient's
folder: [What the script finds by itself](reference.md#what-the-script-finds-by-itself).

## Run it

Run the script's cells in VS Code (interpreter `seegma`) or
`python localisation/generate_anatomy_file.py`.

### 1. Find and name the electrodes (minutes)

```python
steps = ['inputs', 'brainmask', 'coregister', 'detect', 'shafts', 'name', 'qc']
```

| step | does | writes |
|---|---|---|
| `inputs` | reads the image headers; flags placeholder headers, anisotropic voxels, a T1 cropped through the brain | `inputs.json` |
| `brainmask` | brain mask of the T1 (SynthStrip, ~10 s) | `t1_brainmask.nii.gz` |
| `coregister` | CT voxel → T1 scanner mm (`shared-grid`, `brainvisa`, `mri_coreg` or a given matrix) | `ct_vox_to_t1.txt` |
| `detect` | local maxima of the smoothed CT above a metal threshold, within 6 mm of the brain | `peaks.tsv` |
| `shafts` | groups the maxima into leads, follows bends, orients them (contact 1 = deepest), trims the anchor bolt, fits an electrode model | `shafts.tsv` |
| `name` | registers the naming reference onto the leads and names each one | `contacts.tsv`, `naming.tsv` |
| `qc` | the report | `qc/index.html` |

Every file a step writes: [Files written](reference.md#files-written).

### 2. Check the report

Open `<output_dir>/<subject>/qc/index.html` and check:

- the warnings at the top (cropped T1, suspicious header, reversed numbering, reference contacts on
  metal far from any detected contact, an electrode model the CT contradicts, a lead in two spacings
  numbered where the CT does not confirm it, a lead seen one contact in two);
- `coregistration.png`: the CT metal (red) must lie inside the brain, left and right not swapped.
  If this is wrong, nothing after it is right;
- `leads.png`, the main figure: each lead resliced along its axis through the CT. Crosses (contacts
  seen in the CT) must sit on the metal; squares are placed from the electrode model; rings are the
  naming reference. `NOT MATCHED` is a reference lead with no detected shaft (missed by the
  detection if metal runs through it, wrong in the reference if not). `unnamedN` is a shaft no
  reference lead matched, usually bone or an anchor bolt; it is left out of the anatomy file;
- `naming.png`: the distance of each lead to its reference, and the spacing between contacts.

Go on only when the detection and the names are right. For a doubtful lead, the [viewer](viewer.md)
shows the contacts on the CT and the T1, slice by slice; a lead the detection missed or got wrong is
placed there by hand ([how](viewer.md#a-lead-the-detection-misses-or-gets-wrong)).

### 3. Reconstruction and anatomy file (1-3 h)

```python
steps = []
```

Finished steps are skipped, and the run goes on with:

| step | does | writes |
|---|---|---|
| `recon_all` | FreeSurfer reconstruction of the T1: surfaces, parcellations, warp to MNI (1-3 h). An unfinished run starts again from the beginning; delete the lock file an interrupted run leaves | `<output_dir>/freesurfer/<subject>/` |
| `hcp` | HCP-MMP1 and Julich-Brain on the patient's surfaces, each only if its folder is set (`freesurfer.hcp_mmp1_annot_dir`, `atlases.julich_brain`) | `mri/HCPMMP1+aseg.mgz`, `mri/JulichBrain31+aseg.mgz` |
| `anat` | MNI coordinates and labels; writes the anatomy file | `<subject>_anat.csv` |
| `qc` | the report again, with the MNI glass brain and the tissue check | `qc/` |
| `benchmark` | compares the result with an anatomy file of the same patient found in its folder (IntrAnat export, or `create_anatomy_file_from_vera.py`), pairing contacts by position | `benchmark.json`, `qc/benchmark.png` |

The computer must stay awake during `recon_all`; it can run on a server instead
([server_jobs.md](../server_jobs.md#the-long-steps)).

In the final report, check `glass_mni.png` (a plausible implantation, in the right hemisphere) and
the share of contacts that keep their tissue class after normalisation: 75-89 % is usual. Below
70 %, check the reconstruction before the MNI coordinates ([which T1](#which-t1)). The
[viewer](viewer.md) shows each contact with its labels and the parcellation under it, in the
patient's space and in MNI.

`benchmark.png` pairs contacts within 1.5 mm, so the two files need no names in common. It shows the
distance of each contact by electrode (a whole electrode far off: look at `leads.png`), the share of
contacts within each distance with the median and 90th centile (the numbers to report), and per
electrode the contacts found by only one of the two files. A constant offset on every electrode means
the files are in different spaces. The benchmark measures agreement with that file, not truth.

### Several patients at once

`seegma-localise run <output_dir>/*/*_localisation.toml --steps recon_all --jobs 3` runs three
reconstructions at a time, each with the `freesurfer.threads` of its configuration; on a shared
server, choose `--jobs` after looking at [the load](../server.md). Running the command again resumes
the subjects that failed or did not finish.

## Which T1

The labels depend on the grey/white contrast of the T1, and FreeSurfer is tuned for a 3D gradient
echo. With a spin-echo planning scan, `recon-all` ran without error but gave a cortex of 215 ml
(433 ml with the MPRAGE of the same session) and labelled 4 in 10 cortical contacts white matter
([details](technical_details.md#which-t1-the-patient-whose-planning-scan-was-a-spin-echo)). The
contact positions come from the CT and do not depend on the T1.

- The script stops a subject whose T1 is a spin echo (TE above 10 ms), reading TE from the BIDS
  JSON or the NIfTI header. When neither records it, run `mri_info <file> | grep -E "TR|TE"` on one
  DICOM file; the protocol name is no guide.
- After `recon_all`, check `CortexVol` in `freesurfer/<subject>/stats/aseg.stats` (about 400-550 ml
  in an adult) and `MeanThickness` in `lh.aparc.stats` (about 2.3-2.8 mm).
- A T1 taken after the implantation will not do: the electrodes distort the segmentation where the
  contacts are.
- `python localisation/find_t1.py`, run on Windows (WSL cannot read Box), searches the subject's
  folders under `t1_search` for DICOM series and lists them with TE, TR and TI. `--folder "<folder>"`
  lists one folder.
- To use another T1, put it in the subject's folder in place of the first (a NIfTI, or the folder of
  one DICOM series with `t1`, `mprage` or `mri` in its name), or give it in `t1` of `cfg_anatomy.py`
  (`{subject: path}`; the only way for a VERA project). When no gradient echo exists,
  `allow_spin_echo` lets the subject go on: its contacts are placed correctly, but its cortical
  labels cannot be trusted.

## The anatomy file

`<subject>_anat.csv` uses IntrAnat's layout: two preamble lines, then tab-separated columns despite
the `.csv` extension.

| column | |
|---|---|
| `contact` | the contact name |
| `T1pre Scanner Based` | position in the patient's T1 (mm) |
| `MNI` | position in MNI152NLin2009cAsym (FreeSurfer's SynthMorph warp) |
| `Destrieux`, `DKT`, `ASEG`, `GreyWhite`, `HCP-MMP1` | labels in the patient's space; the cortical atlases give the nearest grey matter within 5 mm, so a contact in the white matter next to the cortex gets the cortical area |
| `Destrieux-voxel`, `DKT-voxel` | the label of the contact's own voxel, white matter included (`DKT-voxel` is IntrAnat's `DKT`) |
| `MNI-*` | MNI atlases, N/A unless configured (`MNI-Julich-Brain` is the current Julich-Brain; `MNI-JulichBrain` the older one of FSL) |
| `Julich-Brain`, `Julich-Brain-deep`, `MNI-Julich-Brain` | Julich-Brain 3.1 in the patient's space (cortex; deep areas) and in MNI, when `atlases.julich_brain` is set ([reference](reference.md#julich-brain-31)) |
| `fov_edge_mm` | distance (mm) from the contact to the edge of the T1's field of view, negative outside it. FreeSurfer's labels are extrapolated near a T1 cropped through the brain: an analysis can blank the labels of contacts closer than 5 mm |
| `[segmentations]` columns | the label of the contact's voxel in a segmentation made outside the pipeline, such as thalamic nuclei ([reference](reference.md#segmentations-made-outside-the-pipeline)) |
| `MarsAtlas`, `Lausanne*` | always N/A (BrainVISA only, kept for compatibility) |
| `kind` | how the contact was placed, below |
| `model` | the electrode model fitted to its lead |

| `kind` | | trust |
|---|---|---|
| `detected` | a peak in the CT | measured |
| `axial` | a maximum of the CT along the lead, below the metal threshold, where the electrode model expects a contact (contacts 3 mm apart, a faint contact) | measured |
| `interpolated` | in a gap between two detected contacts | high |
| `tracked` | past the last peak, following metal in the CT | moderate |
| `tube` | on a lead the CT cannot resolve, placed from its tip at the model's spacing | ~1 mm along the lead |
| `extrapolated` | inside the anchor bolt, placed from the contact count | as good as the count |
| `external` | a candidate past the end of a named lead: 2 with an electrode catalogue, 4 without (`counts.external_max`) | may not exist: delete the rows you do not keep |

Take anatomy from the native columns: DKT for regions, HCP-MMP1 for specific areas, Destrieux for
gyri and sulci. Use MNI for figures and comparisons across patients: it is uncertain at the 2-3 mm
scale, and native and MNI HCP-MMP1 labels agreed on only 58 % of contacts.

Electrode names follow the implantation plan, without its planning number and `^` separators
(`9^LA` → `LA`, `l^ant^cg` → `lantcg`). The recording may abbreviate them (`LACG`): the
preprocessing pairs the two once per subject. `library/seegma/localisation/electrode_abbreviations.md`
lists the abbreviations.

### Using the file in the preprocessing

Make the file final first: one row per contact known for sure. The preprocessing keeps exactly the
recorded contacts the file describes and ignores `kind`, so delete the `external` rows you do not
want. Put the file in the patient's folder of the preprocessing data, or anywhere with its full
path, and name it in the `anat_file` column of the preproc table. The preprocessing also reads a
plain comma-separated table, as `create_anatomy_file_from_vera.py` writes.

The name of the position column gives the space of the positions, and `cfg.py` must agree with it:

| position column | written by | in `cfg.py` |
|---|---|---|
| `MNI` | `generate_anatomy_file.py` | `coord_frame = 'mni_tal'`, `coord_space = 'MNI152NLin2009cAsym'`, `coord_desc = ''` |
| `MNI` | IntrAnat | `coord_space` of its normalisation (`template_cfg.py` lists them) |
| `MRI` (the patient's T1, not normalised) | `create_anatomy_file_from_vera.py` | `coord_space = 'ScanRAS'` (or `'ACPC'`, `'Other'`) and a `coord_desc` naming the T1 |

step04 stops when `coord_space` contradicts the column; it checks the name only, not the positions.
A table holding positions in the patient's T1 under `MNI` must have that column renamed `MRI`
([how the header is read](../preprocessing/technical_details.md#the-space-of-the-anatomy-file)).
Positions must be in millimetres: those exported from MNE-Python are in metres, so multiply them by
1000 (step04 stops when all positions lie within 1 of the origin). Do not mix anatomy files from
different methods in one study: their MNI spaces differ.

## No naming reference: name the electrodes yourself

When nothing names the electrodes, write the reference yourself: a table `contact,x,y,z` with two
contacts per electrode, the deepest and the outermost, in T1 scanner coordinates (example:
`localisation/leads_table_example.csv`). It takes about half an hour per patient. The
[viewer](viewer.md#name-the-electrodes-by-hand) writes it from two clicks per electrode. This is
the least validated route: no benchmarked patient was named from clicks alone.

## seegma-localise

`generate_anatomy_file.py` writes a configuration per patient,
`<output_dir>/<subject>/<subject>_localisation.toml`, and runs the `seegma-localise` steps on it. The
command can also be used directly ([when](reference.md#the-script-or-seegma-localise)):

```bash
seegma-localise init --site grenoble-intranat -o sub-01.toml   # templates: brno, grenoble, grenoble-intranat, rosa, uab
seegma-localise check sub-01.toml                              # catches missing files before a 3 h run
seegma-localise run sub-01.toml                                # --steps, --skip, --force, --jobs (several configs)
seegma-localise qc sub-01.toml                                 # rebuild the report
seegma-localise cohort <output_dir>/*/*_localisation.toml -o qc_cohort             # one table and glass brain for many subjects
seegma-localise view sub-01.toml                               # the contacts in the browser; several configs: the cohort in MNI
```

A finished step is not run again without `--force`, and running a step again does not rerun the
next ones: after changing `[naming]` or `[counts]`, run `--steps name anat qc benchmark --force`;
after changing the images or the coregistration, delete the subject's results folder.

## Common errors

| message | fix |
|---|---|
| `seegma-localise: command not found` | `conda activate seegma` |
| `images.ct not found`, `images.t1 not found` | check the path with `ls`; under WSL, check that the drive is mounted |
| `expected one *-CT*.nii.minf in ..., found N` | keep exactly one of each BrainVISA file in the folder |
| `source is not the CT's native referential` | the `.minf` / `.trm` files come from different folders: copy them again from the same `CTpost` |
| `freesurfer.home ... must point to a FreeSurfer 8 install` | set it to what `echo $FREESURFER_HOME` prints |
| `no FreeSurfer license at .../license.txt` | see [install.md](../install.md#3-licence) |
| `TOMLDecodeError` | a TOML syntax error: put text values in `"..."` |
| `CalledProcessError` during `recon_all` | read the end of `freesurfer/logs/<subject>.log` (often: disk full) |
| figures fail on a server | `export MPLBACKEND=Agg; unset DISPLAY` |
| `output_dir is inside the seegma repository` | keep patient data out of the repository: choose another folder |
