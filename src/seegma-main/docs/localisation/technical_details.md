# Localisation: technical details

How the localisation works, and its accuracy against IntrAnat, VERA and the Brno workbook. To run
it, see the [README](README.md); to configure it, [reference.md](reference.md).

## Method

All work is done in the T1 scanner space, in millimetres. The CT contributes only its intensities,
through one 4×4 matrix (CT voxel → T1 mm).

### Metal (`detect`)

The CT is smoothed (0.5 mm). Peaks are local maxima at least 1.5 mm apart, above a threshold halfway
between the brain median and the upper tail, within 6 mm of the brain mask.

### Leads (`shafts`)

Each pair of peaks proposes a line; a line with at least four regularly spaced peaks becomes a seed
and grows while points fall on it. A lead that loses its end peak to another lead also loses the
interpolated slots that bridged the gap to that peak (`strip_gap` in `shafts.grow_shafts`): left at
the deep end, such a slot would become contact 1 and shift every name on the lead by one.

Seeds not reaching 5 mm into the brain are set aside (`rejected_seeds.tsv`); the reference can
rescue them. A rescued seed is grown again, and regrown leads are paired with their seeds, closest
first, each seed once.

Each lead is then fitted to an electrode model (or a pitch), oriented, trimmed of its bolt, and
followed in the CT past its last peak. Trimming drops an outer slot more than 1.5 pitches beyond its
inner neighbour (growth gives a missed contact its own slot, so only a bolt maximum lies that far
out), then an outer slot with no metal dip between it and that neighbour.

### Names (`name`)

The reference is registered onto the leads (or used as is when in T1 space), and each lead is
matched to a trajectory. Where the leads found do not follow the leads planned, a reference that
places every contact reassigns slots between leads (`naming.complete_from_reference`); no slot
moves. A ROSA plan does not qualify: its points sample the trajectories every 3.5 mm. A slot belongs
to a lead when its nearest reference contact is that lead's, within 3 mm, and any other lead's
nearest contact is at least 1.5 times farther; a slot between two tips at the midline belongs to
neither.

| case | rule |
|---|---|
| split: an unnamed lead carries the contacts of two leads the matching left unnamed (aimed at each other across the midline, grown as one) | an unmatched reference lead is split out when at least 60 % of its contacts, and at least four, are found on their slots (`match_pass = 4` in `naming.tsv`); an interpolated slot at either end of the piece, the fused lattice's guess between the two tips, is dropped |
| join: an unnamed shaft lies on a named lead's contacts (a lead detached past missed contacts, or seen in two pieces) | joined when the lead lacks at least two of its reference contacts, at least 60 % of the shaft's slots are that lead's, and two of the missing contacts hold a peak of the shaft; slots of the two within half a pitch count as one contact; the lead keeps its own electrode model; no join leaves it more than one contact above the reference count |

Splits and joins are recorded in the log and in `naming.json`
([files written](reference.md#files-written)).

A named lead short of its contact count is followed past its deep end onto the CT metal. With an
implantation file, a lead whose model the file names is laid out on that model where the CT fit
chose another, contact 1 where the model explains most of the metal along the axis
(`shafts.lay_out_model`). When the file names no model, or one whose contact count differs from the
reference's, a reference in T1 space picks the model from its own contact spacing
(`shafts.model_from_reference`). A short unnamed lead whose every contact lies within 1 mm of the
contacts found past a deep end duplicates them and is dropped. Leads matched to nothing become
`unnamedN`.

### Grids and strips (`name`)

A grid or strip is placed from the reference, lead by lead (`surface.place_lead`). The CT's local
maxima around the lead's reference contacts are taken from the run's metal threshold without the
brain mask; those of the leads already named are left out. The bone a grid lies on reaches that
threshold too (peaks of 1,300-1,700 on ang003 and ans018, contacts at 2,500-2,800 on a CT clipped at
3,071), so the search uses the peaks above halfway from the threshold to the brightest ones around.
The reference contacts are moved by the translation that puts most of them on a peak (each contact's
offset to each nearby peak is a candidate; along a grid's normal a distance counts half, since VERA
projects a grid onto the pial surface along it), then rigidly. The best few translations each go
through the pairing, and the one that pairs the most contacts is kept: on a regular grid 5 mm apart
whose reference is slightly stretched, a shift by one column lines up almost as many contacts as the
right one. A move needs half of the lead's contacts paired; with fewer than three pairs the reference
stays where it is.

Each contact then takes one peak within 0.45 of the lead's spacing (one-to-one), and the pairs bend
the reference's layout: a thin-plate spline of their displacement over the lead's own coordinates
(the plane of a grid, the distance along a strip) moves the others. A pair whose peak lies more than
0.3 of the spacing (at least 2 mm) off the sheet or line through its paired neighbours is dropped: a
contact the CT does not show takes the bone above it otherwise. Pairs then grow one step at a time,
each unpaired contact looked for one spacing from a paired neighbour in the direction the lead takes
there, since a grid bulging between its edges is not predicted from them. Last, a contact still
unpaired takes a fainter peak where its neighbours put it, on their sheet: a disc between two slices
peaks lower.

A grid or strip placed by hand goes through the same pairing, its numbered clicks bending the layout
first: the reference's, or `rows` rows numbered row after row.

For the anatomy, each grid and strip contact is moved to the nearest point of the brain's envelope
(`surface.envelope_sdf`, `surface.project_to_envelope`): FreeSurfer's `aparc+aseg` brain closed by an
8 mm ball, which fills the sulci a grid bridges, as a signed distance, and each contact stepped along its
gradient. On ang003 the contacts moved a median 4.1 and 5.8 mm (grids) and 5.0 and 5.1 mm (strips), 8.3 mm
at most; the grids came to 1.7 and 2.4 mm from VERA's projected positions (4.5 and 5.5 mm from the
metal), none of the contacts in white matter (9-25 % at the metal), and the cortical labels agree with
VERA's for 84-88 % of the grids' contacts (81-84 % at the metal). VERA leaves strips on their metal.

On ang003 (UAB; VERA), the two grids of 32 contacts 5 mm apart came out with every contact on a disc
of the CT, a median 4.5 and 5.5 mm from VERA's pial positions, in VERA's rows and columns; the
6-contact strip at 0.2 mm from VERA, the 4-contact strip with two contacts under the first strip's
(VERA puts them 0.4 and 2.8 mm apart, the CT shows one disc). On the CT of ans018, no metal lies along
VERA's basal temporal strip (LBT): it stays at VERA's positions, flagged. Placed by hand from three
corners clicked 1 mm off, a grid came out within 0.3 mm of the automatic placement, with or without
the reference's layout. The depth leads of both patients did not move.

### Anatomy (`recon_all`, `anat`)

FreeSurfer surfaces and parcellations, and a SynthMorph warp to MNI152NLin2009cAsym. Each contact
gets its voxel's label and, for the cortical atlases, the nearest grey matter within 5 mm
(IntrAnat's convention for Destrieux, applied to DKT too); the voxel's own label stays in
`Destrieux-voxel` and `DKT-voxel`.

## Accuracy

IntrAnat models every lead as a straight line at a fixed pitch, so sub-millimetre differences are at
the measurement floor. Names and numbering are checked against the reference used for naming: those
rows measure the matching, not an independent truth.

### The FaceDuration cohort (2026-10-29)

Fifteen Grenoble patients against their IntrAnat export, four UAB patients against their VERA
project, localised with seegma 0.3.0 (cb32b5b); patients changed by a later fix were rerun with it
(e805090, 29f6e94, c909d54). Rerunning all 19 patients with each fix moved no other patient's
contacts by more than 0.1 mm, except one Grenoble lead that c909d54 brings up to 0.26 mm closer to
IntrAnat than in this table.

Recall, precision, leads and numbering come from the `benchmark` step (`benchmark.json`), which pairs
contacts by position. For this table it minimised the total distance, which can only give lower
recall and precision than its current rule (as many pairs within 1.5 mm as there are). Distances
pair each named contact with the reference contact of the same name and number. Ranges and means
are over patients, medians over contacts unless stated.

| | result |
|---|---|
| leads recovered, with counts (Grenoble) | 239 / 240 (one patient 14 / 15) |
| contact recall / precision, with counts (Grenoble) | 99.4 % / 99.0 % (means over patients), 3,041 reference contacts |
| numbering and orientation (Grenoble) | every lead recovered |
| native position vs IntrAnat (Grenoble) | median 0.41 mm (0.33-0.50 per patient), 95th percentile 0.95 mm, 2 contacts over 2 mm |
| native position vs VERA (UAB, named from the ROSA plan or a table) | 65 / 65 leads, median 0.21 mm (0.14-0.28 per patient), 802 contacts, 7 over 2 mm: three outer contacts beside an anchor bolt in one patient, four where VERA swapped two pairs of contacts in another |
| MNI vs IntrAnat (14 Grenoble patients, 2,869 contacts) | median 2.5 mm (1.9-3.9 per patient, mean of the patient medians 2.6 mm); the normalisation's share was measured on the first benchmark (below) |
| label agreement with IntrAnat's voxel labels (DKT-voxel / Destrieux-voxel), contacts both call cortical | 86 / 81 % (means over 14 patients, 37-74 contacts each); 24 / 9 % in one patient, whose two FreeSurfer parcellations disagree in its right fronto-insular region |

One Grenoble patient, whose resection cavity made `recon_all` fail, has no MNI position or surface
label and is left out of the last two rows.

### The first benchmark (before 2026-10-16)

Seven Grenoble patients against IntrAnat and six Brno patients against the Brno workbook, with the
code before the localisation fixes of 2026-10-26 and 2026-10-29 (CHANGELOG).

| | result |
|---|---|
| CT → T1 coregistration, `mri_coreg` vs BrainVISA | median 0.04-0.24 mm, worst contact 0.59 mm |
| contact detection alone | 93-96 % recall, median 0.4-0.5 mm |
| shafts recovered, with counts | 109 / 109 |
| contact recall / precision, with counts | 99.4 % / 99.4 % |
| numbering and orientation | 100 % (Grenoble), 70 / 70 (Brno) |
| estimated pitch | 3.47-3.55 mm (Grenoble), 3.49-3.54 mm (Brno) |
| native position vs IntrAnat | median 0.39-0.56 mm (0.44 detected, 0.58 interpolated, 0.66 tracked, 0.88 extrapolated) |
| MNI vs IntrAnat | median 2.5 mm, almost all from the normalisation (SPM vs SynthMorph), not the position |
| label agreement with IntrAnat (Destrieux / DKT-voxel / GreyWhite) | 76 / 78 / 82 %, the same at IntrAnat's own positions: parcellation version, not position |
| `external` candidates, outermost 1-3 contacts hidden (2 UAB patients, 204 contacts) | median 0.3-0.6 mm, worst 3.8 mm |

IntrAnat's own native contacts, warped with SynthMorph, lie 2.47 mm from IntrAnat's MNI
coordinates, almost the whole 2.54 mm gap; with one warp for both, the gap is 0.51 mm. Neither
normalisation is better: tissue stays in its class equally often (84.0 vs 83.8 % on AAL3, 74.0 vs
73.5 % on Harvard-Oxford).

![Native distance to IntrAnat](img/native_error.png)
![MNI difference: total, normalisation only, localisation only](img/mni_decomposition.png)
![Benchmark by pipeline stage](img/benchmark_stages.png)

With the ROSA plan as the naming reference, all 34 leads of two UAB patients were named correctly.

Trimming the bolt tip is the only stage that trades recall for precision; extending each named lead
to its contact count recovers both (precision of those contacts from the low 60s to 98-100 %). A
wrong contact count is the easiest way to get a lead wrong. Only Grenoble has an image-derived
reference: read the numbers as validated on Grenoble/DIXI leads.

## Which T1: the patient whose planning scan was a spin echo

For UAB patient P14, VERA used the stereotactic planning scan, a 3D turbo spin echo (Siemens SPACE,
`AX 3D T1 HR 1.4 PRE`, TR 584 ms, TE 19 ms). `recon-all` ran without error but put the white surface
close to the pial one; the result looked normal until the numbers were read. The pre-implant session
also held an MPRAGE.

| T1 of P14 | cortex | cerebral white matter | mean thickness | MNI tissue check |
|---|---|---|---|---|
| SPACE (VERA's `MRI.nii`) | 215 ml | 785 ml | 1.5 mm | 58 % |
| MPRAGE of the same pre-implant session (TR 1730 ms, TE 2.3 ms) | 433 ml | 444 ml | 2.4 mm | 87 % |

The contacts did not move (they come from the CT; both runs agree with VERA to a median 1.2 mm), but
with the SPACE 4 in 10 cortical contacts were labelled white matter. A post-implantation T1 is no
substitute: one such scan (contrast-enhanced, resampled onto a CT) also broke the naming, with 4 of
14 leads named.

## A lead numbered from its wrong end

On UAB patient P14, `LTP-Occ` targets the temporal pole from the occipital lobe. Its tip lies at the
brain surface, so the rule that makes the deeper end contact 1 numbered it from the occipital end,
opposite to the plan and to VERA; `leads.png` showed the lead body running past its last contact to
the occipital bone. `[naming] reverse = ["LTP-Occ"]` numbers it from the other end, which then
matched VERA.

## Julich-Brain: what was measured

On one Grenoble subject, `GapMap-*` labels cover 26 % of the sampled cortical points. In the deep
column, 71 % of CA1 voxels and 74 % of amygdala voxels fell in FreeSurfer's hippocampus and amygdala,
and 67 % of thalamic voxels in its thalamus. On 3,000 cortical points, of those the native column
assigned to an area, the MNI column named the same area for 52 % and gave N/A for 11 %.

## Thalamic segmentations: what was measured

HIPS-THOMAS on UAB patient P13 (a 288x288x141 T1) took 18 minutes, about 280 CPU-minutes.
FreeSurfer's `segment_subregions thalamus` took 5.7 minutes with 4 threads (big-volta, FreeSurfer
8.2.0, Ubuntu 26.04, 2026-10-14). Compared with FreeSurfer's, the full-size THOMAS images came out
mirrored in x and z about the crop (a left thalamus on the right, 12 mm too low); the cropped ones,
whose header is `LAI`, matched. The composite `sthomas_LR_labels.nii.gz` is also cropped data,
numbered left 2k-1 and right 2k over the sorted labels in the THOMAS README table.

On P13, VERA places five contacts of one lead in thalamic nuclei. FreeSurfer gives VERA's nucleus for
two of them and is within 1.2 mm of it for the other three; THOMAS gives it for three and is within
2.6 mm for the other two. Their left nuclei overlap at Dice 0.4-0.6, except VLa (0.09: THOMAS makes
it much smaller). This is one patient, and VERA's labels are only a loose reference.

On conventional T1 images, a 2025 benchmark against the Morel atlas ranks HIPS-THOMAS first for
individual nuclei and FreeSurfer second, with FreeSurfer better for some medial nuclei
(centromedian) (PMC11873765; healthy and ageing cohorts, not epilepsy patients).
