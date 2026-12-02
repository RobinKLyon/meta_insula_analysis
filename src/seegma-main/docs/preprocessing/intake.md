# Intake: a pseudonymised copy of the raw data

*Draft, tested on synthetic data and on real recordings and images ([trials](#trials)).*

`seegma-intake` copies the raw data under pseudonyms before step01 and the localisation, so that no
later step, console or output names a patient. It removes identifiers from file names, recording
headers, annotations, notes, text files, image headers and, optionally, the face in a T1. Run it once,
as the person allowed to see the raw data; the copy becomes the study's `data_path`. The copy is
pseudonymised, not anonymised: under the GDPR it remains personal health data, and the key linking it
to the patients needs the same care as the raw data.

## Running it

The input is a folder laid out like `data_path` ([data organization](README.md#data-organization)),
one folder per subject named after its original identifier, with the preproc table beside them. The
output is the same layout in a staging folder, each subject renamed with a random pseudonym (`ps`
followed by six hexadecimal digits).

```bash
seegma-intake recordings /mnt/securevault/.../raw /data1/study/staged --private /data1/study_private --names /data1/study_private/names.txt
```

```bash
seegma-intake images /mnt/securevault/.../Imagerie/Grenoble /data1/study/staged_images --private /data1/study_private --names /data1/study_private/names.txt --deface
```

```bash
seegma-intake scan /data1/study/staged --private /data1/study_private --names /data1/study_private/names.txt
```

The private folder holds `key.csv` (original identifier and pseudonym), `names_found.csv` (the
names read in the raw headers), `files.csv` (each original and staged path) and a detailed log per
run. Keep it outside the staging folder, readable only by those allowed to see the raw data, and
never let an AI assistant work in it. Later runs reuse `key.csv`, so a subject keeps its pseudonym
across recordings, images and new sessions.

The console and `intake_report.tsv` (in the staging folder) name only pseudonyms and staged paths; a
file that fails is reported by number, with its original path in the private log only.

## Names and dates

The intake reads the patient's name in the raw headers: the patient field and hospital code of an
EDF, the surname and name of a Micromed file, `PatientName` and `PatientID` of a DICOM folder. It then
searches every file of that subject for these names and for those of the names file (surnames, first
names, hospital numbers, one per line, at least three characters). Each name is searched with and
without accents, composed or decomposed, in lower, upper and title case, and a compound name
(`Dupont-Durand`) also by its parts. A recording exported already anonymised gives no name: the names
file is then the only way to find a name typed in an annotation.

Dates are kept, except the patient's birth date. It is read from the headers and overwritten with X
wherever it appears, in any of these forms: `05-JUN-1980`, `05/06/1980`, `06/05/1980`, `05.06.1980`,
`05-06-1980`, `1980-06-05`, `05/06/80`.

## File by file

| file | what changes | checked after the copy |
|---|---|---|
| EDF (`.edf`, EDF+D included) | patient field `X X X X`; recording field `Startdate <date> X X X` (no hospital code, technician or equipment); names and original identifier overwritten with X in the annotations, at the same length. Start date and time kept | the signal, byte for byte |
| Micromed (`.trc`, header type 4) | surname and name `X`, birth date set to zero, names in the notes overwritten; recording date kept | the samples |
| any recording | renamed `rec-01`, `rec-02`... in its folder; files named after it (a hypnogram) follow | |
| preproc table | `CHU_ID` becomes the pseudonym; file columns follow the renamed files (`rec-01_seg-02.EDF` for an EDF+D run); identity columns (`name`, `nom`, `prenom`, `birth`, `naissance`, `ipp`, `nip`, `ssn`, `address`, `phone`, `email`...) dropped; `age`, `sex`, `hand` kept | |
| text (`.csv`, `.tsv`, `.txt`, `.json`, `.toml`, `.mrk`, `.log`, `.xml`, `.md`) | original identifier becomes the pseudonym, names become X; JSON sidecars lose the DICOM keys on the patient and hospital staff (`PatientName`, `PatientID`, `PatientBirthDate`, physicians, accession number...), their dates kept | |
| NIfTI | header only: `aux_file` and `db_name` cleared, names removed from `descrip` | the voxels |
| DICOM folder | converted with `dcm2niix -ba o` (identity stripped, dates kept), then cleaned as NIfTI; secondary captures (screenshots) left out | |

Other files (spreadsheets, `.mat`, PDFs, Word files, and the recording formats not handled yet:
BrainVision, FIF, Neuralynx, BDF) are not copied and are listed in the report. `--allow-ext` copies
the extensions it names unchanged, marked unchecked in the report.

## Defacing

Defacing is off by default; the report then says `defaced=no`. With `--deface`, every image whose
name contains `t1`, `mprage` or `mri` goes through FreeSurfer's `mideface`, set to remove the face
only and keep the ears, forehead and back of the head
(`mideface --i <T1> --o <T1> --odir <tmp> --no-ears --no-post`). Set up FreeSurfer first
(`source $FREESURFER_HOME/SetUpFreeSurfer.sh`); it is installed on both servers. The CT is never
defaced.

Defacing changes what the CT is registered to: on the T1 tried, `mri_coreg` on the defaced T1 moved
brain points by up to 0.49 mm. So, when a subject has exactly one CT (name holding `ct`, `scanner` or
`tdm`) and one T1, the intake first registers the CT to the original T1 with the localisation's own
`mri_coreg` call, then defaces the T1, checking that its grid is unchanged. The matrix (CT voxel to T1
scanner mm) is staged beside the T1 as `ct_vox_to_t1.txt`; use it in the subject's localisation file:

```toml
[coregistration]
method = "matrix"
matrix = "<staged folder>/<pseudonym>/ct_vox_to_t1.txt"
```

With several CTs or T1s, no matrix is computed, and the console says so.

## Limits

The intake cannot find a name glued to other letters (`DupontJ`), a name inside a binary file copied
with `--allow-ext`, text burned into image pixels, or the face in a CT. A name that is in neither a
header nor the names file is not found: a file name holding it is still replaced by the renaming, but
the same name typed in an annotation is not. In a Micromed header, only the patient fields and the
notes are changed; the rest is searched but not changed.

## Trials

| date | data | result |
|---|---|---|
| 18 November 2026 | one UAB subject on big-volta, from the vault: a Natus EDF+D of 1.9 GB, the VERA project's T1 (1 mm, 248 × 282 × 226) and CT | the recording staged in 27 s as `rec-01.EDF`, signal identical; the 48 other files of its folder (videos, Natus files) not copied; no name in its already anonymised header, and the final scan found none. `mideface` took about 2.5 min and changed 3.1 % of the volume (6.1 % of the head), no voxel inside the `mri_synthstrip` brain mask, the closest change 11.3 mm from it. CT voxels unchanged. `mri_coreg` (identical over two runs on the original T1) moved brain points by 0.25 mm on average and 0.49 mm at most on the defaced T1, of the order of the method's own error against BrainVISA (median 0.04 to 0.24 mm, worst contact 0.59 mm) |
| 19 November 2026 | a Micromed file (header type 4, 256 channels, 358 MB) on big-volta | staged in 4 s; two names found, no valid birth date, no note. Samples, channels and recording date identical with `micromed_io`; header identical field for field in `seegma.io.micromed.parse_trc_header`; in the first 200 kB only the patient fields changed (offsets 64 to 111) |
| 19 November 2026 | a synthetic study with a name, a hospital number and a birth date planted in its file names, EDF header, annotations, notes and preproc table, then step01, step03 and step04 | none appeared in the staged folder, the outputs or any console; on the raw folder the same steps printed the name and the `CHU_ID` and wrote the name into their logs, the EDF copy and the BIDS events. step01's EDF copy had the same signal, date and bad channels in both runs |
| 19 November 2026 | a UAB T1 DICOM series from the vault (180 files) | staged in 36 s; NIfTI voxels and affine identical to a plain `dcm2niix` conversion; the sidecar lost 16 keys (patient name, identifier, birth date, sex, age, size, weight, referring physician, station, institution, study and series identifiers); a note planted beside it lost the patient's code and birth date and kept its other date. The series held no acquisition date, so keeping dates with `-ba o` was not observed on real data |

Not tested yet: `recon_all` on a defaced T1, the contact labels after defacing, a person looking at a
defaced head, a DICOM series holding acquisition dates, a Micromed file whose notes name the patient.

## Working with an AI assistant

An assistant works only in the staging folder and the outputs of the steps, never in the raw data,
the private folder, the vault or Box:

- do not mount the vault on the machine where the assistant works while it is working;
- do not let it browse the vault or Box in a browser;
- give it pseudonyms only;
- show it the console output of `seegma-intake`, which names nobody.

First ask the data protection officer whether sending even pseudonymised data to the assistant's
provider is covered by the study's legal basis.
