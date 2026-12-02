"""folders.py - what a subject's folder on disk holds, and where to look in it.

The imaging software of each centre leaves its own layout, and the localisation has to find one CT,
one T1 and a naming reference in it without anything being moved or renamed. Each `find_*` recognises
one layout and returns the files it uses, or None when the folder is not of that kind:

    find_brainvisa      an IntrAnat/BrainVISA project (ct/CTpost_*, t1mri/T1pre_*, the .trm chain)
    find_vera           a VERA project (CT_Loader, MRI_Loader, its ROSA import or its .dat electrodes)
    find_brno           Brno's native_ct_cropped.nii + native_mri_cropped.nii, on one voxel grid
    find_generic        one CT and one T1 anywhere, recognised by the words of their path

The rest answers where to look: which subjects there are (`subjects_to_process`), and which folders
hold results rather than images (`is_results_folder`, `input_search_dir`) - results left inside a
subject's folder would otherwise be read back as inputs, `t1_brainmask.nii.gz` counting as a second T1.

`prepare.py` assembles all of it; nothing here decides anything about a run.
"""

import glob
import os
import re

# words of a path (lower case, split on anything not a letter or a digit) that make an image a CT or a T1
CT_WORD = re.compile(r'^(post)?ct(post|scan)?\d*$')
T1_WORD = re.compile(r'^(t1|t1w|t1pre|t1mri|rawt1|mprage|mri)\d*$')

# the two files VERA's ROSA import leaves side by side (naming.read_rosa reads them)
ROSA_FILES = ('Trajectory.xml', 'ElectrodeDefinition.xml')

# the sub-folder the images are looked for in when the results land in the subject folder itself
INPUTS_FOLDER = 'inputs'

# how deep in a subject folder results of an earlier run are looked for (0 = its root only)
RESULTS_DEPTH = 2


def is_inside(path, folder):
    path, folder = os.path.realpath(path), os.path.realpath(folder)
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:                          # not on the same drive
        return False

def _one(pattern, what):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f'Expected exactly one {what} ({pattern}), found {len(hits)}: '
                                f'{[os.path.basename(h) for h in hits]}')
    return hits[0]

def _walk(data_path, max_depth=None, exclude=()):
    """(folder, files) under data_path, hidden folders skipped, at most max_depth folders below it.

    `exclude` holds folders to stay out of - the results folder, when it sits inside the patient
    folder: its images (t1_brainmask.nii.gz) and tables would otherwise be taken for inputs.
    """
    root_depth = os.path.normpath(data_path).count(os.sep)
    skip = {os.path.realpath(p) for p in (exclude or ())}
    for folder, dirs, files in os.walk(data_path):
        if os.path.realpath(folder) in skip:
            dirs[:] = []
            continue
        dirs[:] = sorted(d for d in dirs if not d.startswith('.')
                         and os.path.realpath(os.path.join(folder, d)) not in skip)
        if max_depth is not None and os.path.normpath(folder).count(os.sep) - root_depth >= max_depth:
            dirs[:] = []
        yield folder, sorted(files)

def _first_lines(path, n):
    try:
        with open(path, errors='replace') as f:
            return [next(f, '') for _ in range(n)]
    except OSError:
        return [''] * n

def _shown(path, data_path):
    return os.path.relpath(path, data_path) if is_inside(path, data_path) else path

def _words(path):
    return set(re.split(r'[^a-z0-9]+', path.lower()))

def _is_vector_field(path):
    """True for a NIfTI file holding a vector per voxel (x, y, z, [1,] 3): a deformation or displacement
    field written by a registration (SPM's y_*, ANTs' *Warp, FSL's warpfields), never a T1 or a CT."""
    import nibabel as nib
    try:
        shape = nib.load(path).shape
    except Exception:                                                   # noqa: BLE001 - not an image: kept, as before
        return False
    return len(shape) > 3 and shape[-1] == 3

def _spm_originals(folder, names):
    """The images of `names` (in `folder`) that are no output of a registration or a normalisation: the
    vector fields left out on their content, whatever their name, and of the others the names no other
    name ends with (SPM writes its outputs under an image's name with a prefix: w..., c1..., m...)."""
    names = [n for n in names if not _is_vector_field(os.path.join(folder, n))]
    return [n for n in names if not any(o != n and n.endswith(o) for o in names)]

def is_rosa_folder(files):
    """naming.read_rosa: VERA's ROSA import, Trajectory.xml and ElectrodeDefinition.xml side by side."""
    return all(name in files for name in ROSA_FILES)

def is_results_folder(folder):
    """True for a folder this script has written its results into: it left its own marks there."""
    return (os.path.isfile(os.path.join(folder, 'files_used.json'))
            or bool(glob.glob(os.path.join(folder, '*_localisation.toml'))))

def input_search_dir(subject_path, subject_dir):
    """(folder to look for inputs in, folders to skip, notes).

    Normally the whole subject folder is searched, and every RESULTS folder in it skipped: the one of
    this run (subject_dir), and any left by an earlier one, recognised by the files it wrote
    (`is_results_folder`). That matters whatever output_dir is now: results left inside the subject
    folder would otherwise come back as inputs - `t1_brainmask.nii.gz` alone counts as a second T1,
    since its name holds `t1`.

    When the results folder IS the subject folder - `<output_dir>/<subject>` resolving to it, the way
    to keep a patient's images and its localisation together - there is nothing left to skip, so the
    images have to be one level down, in `<subject>/inputs/`, and that is what gets searched. Without
    that sub-folder the two cannot be told apart, and the run stops rather than read its own outputs.
    """
    leftovers = [folder for folder, _ in _walk(subject_path, RESULTS_DEPTH)
                 if os.path.realpath(folder) != os.path.realpath(subject_path) and is_results_folder(folder)]
    if os.path.realpath(subject_dir) != os.path.realpath(subject_path) and not is_results_folder(subject_path):
        notes = [f'results of an earlier run left in the subject folder: {leftovers} - left out of the '
                 f'search for inputs'] if leftovers else []
        return subject_path, [subject_dir] + leftovers, notes
    inputs = os.path.join(subject_path, INPUTS_FOLDER)
    if not os.path.isdir(inputs):
        whose = ('is where this run writes its results'
                 if os.path.realpath(subject_dir) == os.path.realpath(subject_path)
                 else 'holds results of an earlier run')
        raise ValueError(
            f'{subject_path} {whose}, so the inputs must be in {inputs}, which does not exist. Move the '
            f'CT, the T1 and the naming reference there, or remove the old results from the subject folder.')
    return inputs, leftovers, [f'{subject_path} holds results as well as images: the CT, the T1 and the naming '
                               f'reference are looked for in {inputs} only']

def subjects_to_process(data_path, subjects=()):
    """The subjects to run, checked: `subjects` as given, or every sub-folder of data_path.

    data_path holds one folder per subject, as cfg.data_path does in the preproc pipeline, and the
    folder's name IS the subject's name: it names the results folder, the FreeSurfer subject and every
    output file, so it must be the pseudonymised identifier, never the patient's name.
    """
    if not os.path.isdir(data_path):
        raise FileNotFoundError(f'data_path is not a folder: {data_path!r}')
    if subjects:
        missing = [s for s in subjects if not os.path.isdir(os.path.join(data_path, s))]
        if missing:
            raise FileNotFoundError(f'no folder for {missing} in {data_path}. It holds: '
                                    f'{sorted(d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d)))}')
        return list(subjects)
    found = sorted(d for d in os.listdir(data_path)
                   if os.path.isdir(os.path.join(data_path, d)) and not d.startswith('.'))
    if not found:
        raise FileNotFoundError(f'{data_path} holds no sub-folder: it must hold one per subject')
    return found

def brainvisa_files_for_ct(ct_nii, registration=None):
    """(role, path) of the BrainVISA files seegma.localisation.brainvisa chains, next to a BrainVISA CT.

    `registration` is where the two .trm sit: the project's `registration/` folder next to the CT, or
    the folder itself once the eight files have been copied flat (see `find_brainvisa_flat`).
    """
    registration = registration or os.path.join(os.path.dirname(ct_nii), 'registration')
    to_t1 = _one(os.path.join(registration, 'CT-*_TO_t1mri_*.trm'), 'CT -> T1 transform (BrainVISA)')
    to_scanner = _one(os.path.join(registration, 'CT-*_TO_Scanner_Based.trm'),
                      'CT -> scanner-based transform (BrainVISA)')
    files = [('CT scanner-based referential', ct_nii + '.minf'),
             ('CT -> T1 transform', to_t1), ('CT -> T1 transform, referentials', to_t1 + '.minf'),
             ('CT -> scanner-based transform', to_scanner),
             ('CT -> scanner-based transform, referentials', to_scanner + '.minf')]
    missing = [os.path.basename(path) for _, path in files if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f'BrainVISA transforms of {ct_nii}: missing {missing}')
    return files

def find_brainvisa(data_path):
    """An IntrAnat/BrainVISA project (ct/CTpost_*, t1mri/T1pre_*), or None."""
    ct_dirs = sorted(d for d in glob.glob(os.path.join(data_path, 'ct', 'CTpost_*')) if os.path.isdir(d))
    if not ct_dirs and not os.path.isdir(os.path.join(data_path, 't1mri')):
        return None
    if len(ct_dirs) != 1:
        raise FileNotFoundError(f'IntrAnat/BrainVISA project: expected one ct/CTpost_* folder in {data_path}, found '
                                f'{[os.path.basename(d) for d in ct_dirs]}. Set ct and t1 to choose.')
    ct_nii = _one(os.path.join(ct_dirs[0], '*.nii'), 'CT image')
    brainvisa_files = brainvisa_files_for_ct(ct_nii)

    # the T1 is the one the CT registration points to (..._TO_t1mri_<T1 folder>.trm)
    to_t1 = brainvisa_files[1][1]
    t1_folder = re.search(r'_TO_t1mri_(.+)\.trm$', os.path.basename(to_t1)).group(1)
    t1_dir = os.path.join(data_path, 't1mri', t1_folder)
    if not os.path.isdir(t1_dir):
        raise FileNotFoundError(f'The CT is registered to {t1_folder}, but there is no t1mri/{t1_folder} folder')
    originals = _spm_originals(t1_dir, sorted(os.path.basename(p) for p in glob.glob(os.path.join(t1_dir, '*.nii'))))
    if len(originals) != 1:
        raise FileNotFoundError(f'Expected one original T1 in {t1_dir} (deformation fields and SPM outputs such as w* aside), '
                                f'found {originals}')
    return dict(layout='IntrAnat/BrainVISA project', ct=ct_nii, t1=os.path.join(t1_dir, originals[0]),
                coregistration='brainvisa', brainvisa_files=brainvisa_files)

def find_brainvisa_flat(data_path):
    """The eight files of an IntrAnat/BrainVISA project, copied side by side in one folder, or None.

    This is what a Grenoble subject folder looks like once the files have been taken out of the
    project tree: the CT and its `.nii.minf`, the two `.trm` with their `.minf`, the T1, and the
    IntrAnat export. The CT is the image the `.minf` names; the T1 is the only other NIfTI, and
    nothing in its name says so - `Gre_2026_QZAn.nii` holds no `t1`, which is why `find_generic`
    cannot recognise this folder and this function has to.
    """
    minfs = sorted(glob.glob(os.path.join(data_path, '*-CT*.nii.minf')))
    if len(minfs) != 1:
        return None
    ct_nii = minfs[0][:-len('.minf')]
    if not os.path.isfile(ct_nii):
        raise FileNotFoundError(f'{minfs[0]} has no image next to it ({ct_nii})')
    others = [os.path.join(data_path, n) for n in
              _spm_originals(data_path, sorted(os.path.basename(p) for p in glob.glob(os.path.join(data_path, '*.nii'))))
              if os.path.join(data_path, n) != ct_nii]
    if len(others) != 1:
        raise FileNotFoundError(f'BrainVISA files in {data_path}, but {len(others)} image(s) besides the CT '
                                f'{[os.path.basename(p) for p in others]}: expected exactly one, the T1. Set '
                                f'ct and t1 to choose.')
    return dict(layout='IntrAnat/BrainVISA project, flat folder', ct=ct_nii, t1=others[0],
                coregistration='brainvisa', brainvisa_files=brainvisa_files_for_ct(ct_nii, data_path))


def find_vera(data_path, vera_project, logger):
    """A VERA project (VERA_*/CT_Loader, MRI_Loader, and Import_ROSA_File/Data or DataOutput/*_Electrodes),
    in data_path or its 'Electrodes' folder, or None.

    Of VERA's outputs, only two can name the leads: its ROSA import (the implantation plan, which needs
    nothing else of VERA) and its localised electrodes (.dat, the end of VERA's pipeline). The ROSA plan
    is preferred; the .dat files are used when there is no ROSA import."""
    roots = [data_path, os.path.join(data_path, 'Electrodes')]
    projects = sorted(d for root in roots for d in glob.glob(os.path.join(root, 'VERA_*')) if os.path.isdir(d))
    if not projects:
        return None

    def inputs(project):
        rosa = os.path.join(project, 'Import_ROSA_File', 'Data')
        electrodes = sorted(glob.glob(os.path.join(project, 'DataOutput', '*_Electrodes')))
        found = dict(ct=os.path.join(project, 'CT_Loader', 'Data', 'CT.nii'),
                     t1=os.path.join(project, 'MRI_Loader', 'Data', 'MRI.nii'),
                     rosa=rosa if os.path.isdir(rosa) and is_rosa_folder(os.listdir(rosa)) else '',
                     electrodes=electrodes[0] if electrodes and glob.glob(os.path.join(electrodes[0], '*.dat')) else '')
        missing = [k for k in ('ct', 't1') if not os.path.isfile(found[k])]
        if not found['rosa'] and not found['electrodes']:
            missing.append('Import_ROSA_File/Data (Trajectory.xml, ElectrodeDefinition.xml) or '
                           'DataOutput/*_Electrodes/*.dat')
        return found, missing

    status = {os.path.basename(p): inputs(p) for p in projects}
    if vera_project:
        if vera_project not in status:
            raise FileNotFoundError(f'vera_project = {vera_project!r}: not among {sorted(status)}')
        chosen = vera_project
    else:
        complete = [name for name, (_, missing) in status.items() if not missing]
        if len(complete) != 1:
            raise FileNotFoundError(
                f'VERA: {len(complete)} complete project(s) among '
                f'{ {name: missing or "complete" for name, (_, missing) in status.items()} }. '
                f'Set vera_project to the one matching the recordings.')
        chosen = complete[0]
    found, missing = status[chosen]
    if missing:
        raise FileNotFoundError(f'VERA project {chosen}: missing {missing}')
    for name, (_, other_missing) in status.items():
        if name != chosen:
            logger.warning(f'VERA project {name} left out ({"missing " + str(other_missing) if other_missing else "complete"}): '
                           f'the anatomy file describes the implantation of {chosen} only - make sure the '
                           f'recordings it will be used with come from that implantation')
    return dict(layout=f'VERA project {chosen}', ct=found['ct'], t1=found['t1'], coregistration='mri_coreg',
                vera_rosa=found['rosa'], vera_electrodes=found['electrodes'])

def find_brno(data_path, exclude=()):
    """Brno's native_ct_cropped.nii + native_mri_cropped.nii (one voxel grid), or None."""
    cts, mris = [], []
    for folder, files in _walk(data_path, exclude=exclude):
        cts += [os.path.join(folder, f) for f in files if f.lower().startswith('native_ct_cropped.nii')]
        mris += [os.path.join(folder, f) for f in files if f.lower().startswith('native_mri_cropped.nii')]
    if not cts and not mris:
        return None
    if len(cts) != 1 or len(mris) != 1:
        raise FileNotFoundError(f'Brno: expected one native_ct_cropped.nii and one native_mri_cropped.nii in '
                                f'{data_path}, found {len(cts)} and {len(mris)}. Set ct and t1 to choose.')
    return dict(layout='Brno (CT and MRI on one grid)', ct=cts[0], t1=mris[0], coregistration='shared-grid')

def _is_dicom_folder(folder, files):
    if 'DICOMDIR' in files or any(f.lower().endswith(('.dcm', '.ima')) for f in files):
        return True
    bare = [f for f in files if '.' not in f]
    if not bare:
        return False
    try:
        with open(os.path.join(folder, bare[0]), 'rb') as f:
            return f.read(132)[128:132] == b'DICM'       # the DICOM preamble
    except OSError:
        return False

def find_generic(data_path, exclude=(), need=('ct', 't1')):
    """One CT and one T1 anywhere in data_path, NIfTI files or DICOM folders, recognised by the words
    of their path (CT_WORD, T1_WORD). Only the kinds in `need` must be found once: with the T1 set by
    hand, the folder may hold no T1, or several. One not needed is '' unless exactly one is found."""
    candidates = {'ct': [], 't1': []}
    for folder, files in _walk(data_path, exclude=exclude):
        images = [os.path.join(folder, n) for n in _spm_originals(folder, [f for f in files if f.lower().endswith(('.nii', '.nii.gz'))])]
        if _is_dicom_folder(folder, files):
            images.append(folder)
        for path in images:
            words = _words(os.path.relpath(path, data_path))
            is_ct, is_t1 = any(CT_WORD.match(w) for w in words), any(T1_WORD.match(w) for w in words)
            if is_ct != is_t1:
                candidates['ct' if is_ct else 't1'].append(path)
    problems = [f'{len(paths)} {kind.upper()} candidates {[_shown(p, data_path) for p in paths]}'
                for kind, paths in candidates.items() if kind in need and len(paths) != 1]
    if problems:
        raise FileNotFoundError(
            f'{data_path}: no known layout (IntrAnat/BrainVISA, VERA, Brno), and the search by name (ct, t1, '
            f'T1w, mprage, mri) found {"; ".join(problems)}. Leave one CT and one T1 in the folder, or set '
            f'the T1 in cfg_anatomy.t1 (docs/localisation/README.md, "Which T1").')
    one = {kind: paths[0] if len(paths) == 1 else '' for kind, paths in candidates.items()}
    return dict(layout='CT and T1 found by name', ct=one['ct'], t1=one['t1'])

def _share_grid(ct, t1):
    """True when CT and T1 are NIfTI files on one voxel grid (the check of coregistration 'shared-grid')."""
    if os.path.isdir(ct) or os.path.isdir(t1):
        return False
    import nibabel as nib
    from seegma.localisation import coreg
    try:
        coreg.shared_grid(nib.load(ct), nib.load(t1))
        return True
    except ValueError:
        return False
