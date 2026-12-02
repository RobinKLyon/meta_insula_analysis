"""prepare.py - one subject's folder, turned into a localisation ready to run.

What `generate_anatomy_file.py` calls before anything runs: find the inputs of a subject's folder
(`find_inputs`, which asks `folders` about the layout and `references` about the naming reference),
prepare them (`prepare_inputs`), then write and check the configuration of seegma.localisation.
Running the steps is the script's business, and the steps themselves are `pipeline.py`'s.

Kept out of preprocessing/functions on purpose: those modules import cfg.py and mne, while the
anatomy file is generated under Linux (WSL on Windows), where no cfg.py exists.

    linux_path, check_output_dir, setup_logger    parameters and log
    find_inputs                 which file is the CT, the T1, the CT -> T1 transform, the naming reference
    choose_reference_copy       which of several copies of a naming reference, and whether they differ
    report_files_used           the exact list of the files used, in the log and in files_used.json
    prepare_inputs              DICOM -> NIfTI, BrainVISA transforms in one folder, VERA naming table
    t1_status, subject_folders, list_dicom_series
                                whether a subject's T1 will do, and which series to take instead (find_t1.py)
    tubes_settings              [tubes] from the implantation found: the catalogue that holds its models
    merge_sections              the settings of cfg_anatomy.py's `extra` added to what the script found
    write_localisation_config   the TOML file seegma.localisation reads
    check_localisation_config   everything that would stop the run, before anything long starts
    copy_anatomy_file           the anatomy file, where the preproc pipeline reads it

`folders` and `references` are re-exported here, so that the script keeps calling everything through
this one module. Nothing here localises anything: the method is seegma.localisation's, called as
it is.
"""

import filecmp
import fnmatch
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .folders import (ROSA_FILES, _is_dicom_folder, _share_grid, _shown, _walk, brainvisa_files_for_ct,  # noqa: F401
                      find_brainvisa, find_brainvisa_flat, find_brno, find_generic, find_vera, input_search_dir,
                      is_inside, is_results_folder, subjects_to_process)
from .references import (BENCHMARK_REFERENCES, REFERENCES, find_naming_references, reference_type,  # noqa: F401
                         vera_naming_table)

# <repo>/library/seegma/localisation/prepare.py -> <repo>: results must never be written inside it
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# the electrode model catalogues, among which `tubes_settings` finds the one of an implantation
MODELS_DIR = os.path.join(REPO_ROOT, 'localisation', 'electrode_models')

# what may be set by hand instead of being found in the patient's folder. The configuration of
# generate_anatomy_file.py fills in the few that are used in practice; the others stay empty (see
# docs/localisation/reference.md, 'What the script finds by itself')
OVERRIDES = ('ct', 't1', 'coregistration', 'brainvisa_dir', 'matrix', 'naming_reference', 'reference_path',
             'naming_frame', 'workbook_subject', 'channels', 'counts_source', 'vera_project')
PATH_OVERRIDES = ('ct', 't1', 'brainvisa_dir', 'matrix', 'reference_path', 'channels')

# the values seegma.localisation.config accepts
METHODS = ('shared-grid', 'brainvisa', 'mri_coreg', 'matrix')
FRAMES = ('auto', 'native', 'other')
COUNTS = ('reference', 'channels', 'none')


def linux_path(path):
    """A Windows path (Y:\\a\\b) as WSL mounts it (/mnt/y/a/b); anything else unchanged."""
    path = str(path or '').strip()
    match = re.match(r'^([A-Za-z]):[\\/](.*)$', path)
    if os.name == 'nt' or not match:
        return path
    return f"/mnt/{match.group(1).lower()}/{match.group(2).replace(chr(92), '/')}".rstrip('/')

def check_output_dir(output_dir, data_path, subject=''):
    """Where the results may go. Returns the notes to log; raises only on what cannot work.

    Nothing may be written inside the seegma repository: patient data must stay out of it.

    Keeping the results WITH the patient, on the other hand, is a legitimate way to work - the images
    in `<patient>/inputs/`, the results in `<patient>/` - and is allowed, whether output_dir is inside
    data_path or <output_dir>/<subject> is data_path itself. What it costs is that a later run
    would find its own outputs while looking for inputs (`t1_brainmask.nii.gz` alone would count as a
    second T1 candidate, since its name holds `t1`). `find_inputs` is therefore given the results
    folder and skips it; this function only says so, and warns when the two folders are the same, as
    happens unnoticed when output_dir is the parent of data_path and `subject` is left empty.
    """
    if not output_dir:
        raise ValueError('output_dir is empty: set where the results go (a secure location)')
    if is_inside(output_dir, REPO_ROOT):
        raise ValueError(f'output_dir is inside the seegma repository ({REPO_ROOT}): patient data must '
                         f'stay out of it')
    notes, results = [], os.path.join(output_dir, subject) if subject else output_dir
    if is_inside(results, data_path) or is_inside(output_dir, data_path):
        notes.append(f'the results are written inside the patient folder ({results}). That is allowed; they '
                     f'are left out of the search for inputs, so a later run cannot read them back as images '
                     f'or as a naming reference.')
    return notes

def setup_logger(log_path, name=''):
    """Logger writing to log_path and to the console; extra={'to_console': False} keeps a message off the console.

    `name` separates the loggers when several subjects run in one session: without it they would share
    one logger, and the handlers of the last one would collect every subject's messages.
    """
    logger = logging.getLogger('generate_anatomy_file' + (f'.{name}' if name else ''))
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(lambda record: getattr(record, 'to_console', True))
    logger.addHandler(file_handler)
    logger.addHandler(console)
    return logger

def find_inputs(data_path, subject, overrides, logger, exclude=()):
    """Every input of the localisation of one patient, from its folder and the overrides.

    Returns a dict: layout, ct, t1, coregistration, brainvisa_dir, brainvisa_files, matrix, vera_electrodes,
    naming (reference, path, frame, workbook_subject, channels), counts_source, benchmark, implantation (an
    IntrAnat .elecimplant, or ''), and files: the (role, path) of every file used.

    Folders recognised with no other parameter than the data folder:

      IntrAnat / BrainVISA project (Grenoble, archived patient)
          ct/CTpost_<date>/<name>.nii  + <name>.nii.minf
          ct/CTpost_<date>/registration/CT-<...>_TO_t1mri_T1pre_<date>.trm  + .trm.minf
          ct/CTpost_<date>/registration/CT-<...>_TO_Scanner_Based.trm  + .trm.minf
          t1mri/T1pre_<date>/<name>.nii     (the T1 the .trm points to, not SPM's w*/y_* outputs)
          an IntrAnat export, if any (.csv whose 3rd line has the columns 'contact' and 'T1pre Scanner Based')
          implantation/<name>.elecimplant, if any (the electrode model of each lead)
        -> coregistration 'brainvisa' (the CT's NIfTI header is a placeholder that mirrors left-right);
           names from the IntrAnat export, which is also the benchmark; the .elecimplant, when it is the
           folder's only one and there is a naming reference, is `implantation` (see `tubes_settings`)

      IntrAnat / BrainVISA project, the same eight files copied side by side in the subject's folder
          <name>-CTpost_<date>.nii  + .nii.minf, the two CT-<...>.trm + .trm.minf, the T1 <name>.nii,
          and the IntrAnat export .csv
        -> the same as above. The T1 is recognised as the image the CT's .minf does not name: nothing in
           `Gre_2026_QZAn.nii` says T1

      VERA project (UAB) - the subject folder or its 'Electrodes' folder
          VERA_<name>/CT_Loader/Data/CT.nii, VERA_<name>/MRI_Loader/Data/MRI.nii
          VERA_<name>/Import_ROSA_File/Data/Trajectory.xml + ElectrodeDefinition.xml (the ROSA plan)
          and/or VERA_<name>/DataOutput/VERA_<name>_Electrodes/<n>^<electrode>.dat
        -> coregistration 'mri_coreg'; names from the ROSA plan (the planned trajectory of each named lead,
           registered onto the leads found in the CT), or from VERA's electrodes when there is no ROSA import
           (naming_reference = 'table' to prefer them). With the ROSA plan, contacts per lead come from the
           recording (a *channels.tsv) or, without one, from the CT only

      Brno
          native_ct_cropped.nii + native_mri_cropped.nii (one voxel grid); the contacts workbook
          (*kontakty*.xls) in the folder, or given in reference_path
        -> coregistration 'shared-grid'; names from the workbook

      Anything else (Grenoble new patient, UAB, a BIDS folder...)
          one CT and one T1, NIfTI (.nii, .nii.gz) or DICOM folders, recognised by the words of their path
          (ct, CTpost / t1, T1w, mprage, mri);
          a naming reference within two folder levels: IntrAnat export, Brno workbook, UAB
          03_electrode_mapping_MNI_with_region.csv, a table with the columns contact, x, y, z, or a folder
          holding a ROSA plan (Trajectory.xml + ElectrodeDefinition.xml, copied from VERA's Import_ROSA_File/Data);
          a *channels.tsv, if there is exactly one
        -> coregistration 'shared-grid' when CT and T1 share a voxel grid, 'mri_coreg' otherwise

    A folder that none of these describes is a new centre to teach (docs/localisation/reference.md, "Adding a
    centre"): one find_*() in folders.py and one line below.
    """
    unknown = sorted(set(overrides) - set(OVERRIDES))
    if unknown:
        raise ValueError(f'overrides {unknown} unknown: choose among {list(OVERRIDES)}')
    o = dict.fromkeys(OVERRIDES, '')                    # the ones not given are simply searched for
    o.update({k: linux_path(v) if k in PATH_OVERRIDES else str(v or '').strip() for k, v in overrides.items()})
    for key in PATH_OVERRIDES:
        if o[key] and not os.path.exists(o[key]):
            raise FileNotFoundError(f'{key} = {o[key]!r}: not found')

    # --- CT and T1: set by hand, or a known layout, or found by name. A T1 set alone replaces the layout's
    # (its planning scan may be a spin echo, docs/localisation/README.md 'Which T1'); the CT is still found
    if o['ct'] and o['t1']:
        inputs = dict(layout='CT and T1 set by hand', ct=o['ct'], t1=o['t1'])
    elif o['ct']:
        raise ValueError('Set ct with t1, or t1 alone (the CT is then found in the folder)')
    else:
        layouts = [known for known in (find_brainvisa(data_path), find_brainvisa_flat(data_path),
                                       find_vera(data_path, o['vera_project'], logger),
                                       find_brno(data_path, exclude)) if known]
        if len(layouts) > 1:
            raise ValueError(f'{data_path} holds several layouts ({[f["layout"] for f in layouts]}): point '
                             f'data_path at one of them, or set ct and t1')
        inputs = layouts[0] if layouts else find_generic(data_path, exclude, need=('ct',) if o['t1'] else ('ct', 't1'))
        if o['t1']:
            if inputs.get('coregistration') == 'brainvisa' or os.path.isfile(inputs['ct'] + '.minf'):
                raise ValueError("t1 set alone, with a BrainVISA CT: its transform goes to the project's own T1 "
                                 "only. Set ct too, or leave t1 empty")
            logger.info(f'T1 set by hand, instead of {_shown(inputs["t1"], data_path) if inputs.get("t1") else "none"}')
            inputs = dict(inputs, layout=inputs['layout'] + ', T1 set by hand', t1=o['t1'])
            inputs.pop('coregistration', None)                 # shared-grid was the old T1's: worked out again
    logger.info(f'Patient folder: {inputs["layout"]}')
    ct, t1 = inputs['ct'], inputs['t1']
    files = [('CT (post-implant)', ct), ('T1 (pre-implant)', t1)]

    # --- coregistration: CT voxel -> T1 scanner mm
    method = (o['coregistration'] or ('matrix' if o['matrix'] else '') or ('brainvisa' if o['brainvisa_dir'] else '')
              or inputs.get('coregistration') or ('brainvisa' if os.path.isfile(ct + '.minf') else '')
              or ('shared-grid' if _share_grid(ct, t1) else 'mri_coreg'))
    if method not in METHODS:
        raise ValueError(f'coregistration = {method!r}: choose among {METHODS}')
    brainvisa_dir, brainvisa_files, matrix = '', [], ''
    if method == 'brainvisa':
        if o['brainvisa_dir']:
            brainvisa_dir = o['brainvisa_dir']
            files.append(('BrainVISA transforms (folder)', brainvisa_dir))
        else:
            brainvisa_files = inputs.get('brainvisa_files') or brainvisa_files_for_ct(ct)
            files += brainvisa_files
    elif method == 'matrix':
        if not o['matrix']:
            raise ValueError("coregistration = 'matrix' needs matrix: a text file, 4x4 CT voxel -> T1 scanner mm")
        matrix = o['matrix']
        files.append(('CT voxel -> T1 scanner matrix', matrix))
    elif method == 'mri_coreg' and os.path.isfile(ct + '.minf'):
        raise ValueError(f'The CT comes from a BrainVISA project ({os.path.basename(ct)}.minf next to it): its NIfTI '
                         f'header is a placeholder that mirrors the brain left-right, which mri_coreg cannot undo. '
                         f"Use coregistration = 'brainvisa' (see docs/localisation/reference.md, Sites).")
    logger.info(f'Coregistration: {method}')

    # --- naming reference
    found = find_naming_references(data_path, logger, exclude)   # every reference the folder holds
    naming_warning = ''                                # for the QC report, when copies of a reference differ
    vera_table = bool(inputs.get('vera_electrodes'))   # a VERA project whose .dat files can name the leads
    if o['naming_reference']:
        reference, path = o['naming_reference'], o['reference_path']
        if reference not in REFERENCES:
            raise ValueError(f'naming_reference = {reference!r}: choose among {REFERENCES}')
        if reference == 'rosa' and not path:
            path = inputs.get('vera_rosa', '')
        if reference != 'none' and not path and not (reference == 'table' and vera_table):
            raise ValueError(f'naming_reference = {reference!r} needs reference_path')
    elif o['reference_path']:
        reference, path = reference_type(o['reference_path']), o['reference_path']
    elif inputs.get('vera_rosa'):
        reference, path = 'rosa', inputs['vera_rosa']  # the ROSA plan: nothing else of VERA is used
        if vera_table:
            logger.info("VERA's localised electrodes (.dat) are not used: the leads are named after the ROSA plan. "
                        "Set naming_reference = 'table' to name them after the .dat files instead.")
    elif vera_table:
        reference, path = 'table', ''                  # written from the .dat files by prepare_inputs
    else:
        plans = [f for f in found if f[0] == 'rosa']
        if len(found) > 1 and len(plans) == 1:
            # the implantation plan is what the centre named the leads with; the other files found
            # are localisations, which the step `benchmark` compares ours with instead
            reference, path = plans[0]
            logger.info(f'the leads are named after the ROSA plan; also found, not used for naming: '
                        f'{[(r, _shown(p, data_path)) for r, p in found if r != "rosa"]} (set reference_path to '
                        f'name them after one of those instead)')
        elif len(found) > 1:
            # copies of one export (Grenoble: one at the subject's root, one in implantation/) are common:
            # the most recent is taken, loudly when they do not place the contacts alike
            chosen = choose_reference_copy(found, data_path, logger)
            if chosen is None:
                raise ValueError(f'Several naming references in {data_path}: '
                                 f'{[(r, _shown(p, data_path)) for r, p in found]}. Set reference_path to the one '
                                 f'to use.')
            reference, path, naming_warning = chosen
            if naming_warning:
                for line in ('=' * 90, naming_warning, '=' * 90):
                    logger.warning(line)
        else:
            reference, path = found[0] if found else ('none', '')
    if reference == 'none':
        logger.warning('No naming reference: the leads are found and numbered but not named, so the recording '
                       'channels cannot be matched to them, and no contact is placed in the anchor bolts. Set '
                       'reference_path, e.g. to a contact,x,y,z table (docs/localisation/README.md, "No naming '
                       'reference").')
    if vera_table and reference == 'table' and not path:
        files.append(('naming reference (VERA electrodes)', inputs['vera_electrodes']))
    elif reference == 'rosa':
        files += [(f'naming reference (ROSA plan, {name})', os.path.join(path, name)) for name in ROSA_FILES]
    elif path:
        files.append((f'naming reference ({reference})', path))

    workbook_subject = o['workbook_subject']
    if reference == 'brno-workbook' and not workbook_subject:
        digits = re.findall(r'\d+', subject)
        if not digits:
            raise ValueError(f'Brno workbook: set workbook_subject, the workbook\'s code of {subject} (e.g. "101")')
        workbook_subject = digits[0]
        logger.info(f'Brno workbook subject: {workbook_subject} (from the subject name; set workbook_subject otherwise)')

    frame = o['naming_frame'] or ('other' if vera_table and reference == 'table'
                                  and (not path or not o['naming_reference']) else '')
    if frame and frame not in FRAMES:
        raise ValueError(f'naming_frame = {frame!r}: choose among {FRAMES}')

    # --- recorded channels: which contacts were recorded, and possibly how many a lead has
    channels = o['channels']
    if not channels:
        tsv = [os.path.join(folder, f) for folder, names in _walk(data_path, exclude=exclude) for f in names
               if f.lower().endswith('channels.tsv')]
        if len(tsv) == 1:
            channels = tsv[0]
        elif tsv:
            logger.info(f'{len(tsv)} *channels.tsv in {data_path}: none used (set channels to choose one)')
    if channels:
        files.append(('recorded channels', channels))

    if reference == 'rosa':             # a plan gives trajectories, not counts: the recording's, or the CT's
        default_counts = 'channels' if channels else 'none'
    else:
        default_counts = 'channels' if reference == 'table' and channels and not vera_table else 'reference'
    counts_source = o['counts_source'] or default_counts
    if reference == 'rosa' and counts_source == 'none':
        logger.info('No channels.tsv: each lead keeps the contacts seen in the CT, extended to the length of '
                    'the electrode model when one is fitted (counts.external_max proposes candidates past '
                    'its end, or past the last contact seen without a model). The preproc pipeline keeps what the recording has.')
    if counts_source not in COUNTS:
        raise ValueError(f'counts_source = {counts_source!r}: choose among {COUNTS}')
    if counts_source == 'channels' and not channels:
        raise ValueError("counts_source = 'channels' needs a channels.tsv: set channels")

    # --- benchmark: a file whose NATIVE positions can be trusted, scored against ours by the last
    # step. It is not the naming reference: a ROSA plan names the leads but cannot score them, while
    # an anatomy file made earlier for the same patient scores them without naming anything.
    benchmark = path if reference in BENCHMARK_REFERENCES else ''
    if not benchmark:
        scorable = [p for kind, p in found if kind in BENCHMARK_REFERENCES and p != path]
        if len(scorable) == 1:
            benchmark = scorable[0]
        elif scorable:
            logger.info(f'{len(scorable)} files could be the benchmark ({[_shown(p, data_path) for p in scorable]}): '
                        f'none used. Set [benchmark] reference in the .toml of the subject to choose one.')
    if benchmark:
        files.append((f'benchmark ({reference_type(benchmark)})', benchmark))
    logger.info(f'Naming reference: {reference}; contact counts from: {counts_source}'
                + (f'; benchmark against {_shown(benchmark, data_path)}' if benchmark else ''))

    # --- IntrAnat's implantation: the electrode model of each lead, which [tubes] needs (`tubes_settings`)
    implants = [os.path.join(folder, f) for folder, names in _walk(data_path, exclude=exclude) for f in names
                if f.lower().endswith('.elecimplant')]
    implantation = implants[0] if len(implants) == 1 and reference != 'none' else ''
    if len(implants) > 1:
        logger.info(f'{len(implants)} .elecimplant files in {data_path}: none used (set [tubes] implantation in the '
                    f'`extra` of cfg_anatomy.py to choose one)')
    if implantation:
        files.append(('implantation (IntrAnat, electrode models)', implantation))

    inputs.update(coregistration=method, brainvisa_dir=brainvisa_dir, brainvisa_files=brainvisa_files, matrix=matrix,
                  naming=dict(reference=reference, path=path, frame=frame, workbook_subject=workbook_subject,
                              channels=channels, warning=naming_warning),
                  counts_source=counts_source, benchmark=benchmark, implantation=implantation, files=files)
    inputs.setdefault('vera_electrodes', '')
    inputs.setdefault('vera_rosa', '')
    return inputs

# the references whose copies are compared contact by contact: a ROSA plan is a folder, and a Brno workbook
# holds every patient, read with the subject's code
COMPARABLE_REFERENCES = ('intranat', 'uab-mapping', 'preproc-anat', 'table')

def choose_reference_copy(found, data_path, logger, tolerance_mm=0.01):
    """(reference, path, warning) when the naming references `found` are copies of one kind of reference;
    None when they are of several kinds, or of a kind not compared (COMPARABLE_REFERENCES), or one cannot
    be read: the caller then asks for reference_path.

    The most recent file (by its modification date) is used. When every copy has the same contacts at the
    same places, within tolerance_mm, which copy does not matter and the warning is ''. Otherwise the
    warning says which leads differ, to be repeated in the log and at the top of the QC report: the date
    of a file is that of its last copy as much as of its last edit, so the choice must be looked at."""
    from .naming import read_reference
    kinds = {kind for kind, _ in found}
    if len(kinds) != 1 or not kinds <= set(COMPARABLE_REFERENCES):
        return None
    kind = kinds.pop()
    paths = sorted((p for _, p in found), key=os.path.getmtime, reverse=True)
    try:
        tables = {p: read_reference(p, kind).drop_duplicates('contact').set_index('contact') for p in paths}
    except Exception as error:                                          # noqa: BLE001
        logger.info(f'{len(paths)} {kind} references, not compared ({error})')
        return None
    newest = paths[0]

    def dated(path):
        return f'{_shown(path, data_path)} ({time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))})'

    differences = []
    for other in paths[1:]:
        a, b = tables[newest], tables[other]
        common = a.index.intersection(b.index)
        moved = pd.Series(np.linalg.norm(a.loc[common, ['x', 'y', 'z']].to_numpy(float)
                                         - b.loc[common, ['x', 'y', 'z']].to_numpy(float), axis=1), index=common)
        moved = moved[moved > tolerance_mm]
        what = [f'{shaft} moved by up to {mm:.1f} mm'
                for shaft, mm in moved.groupby(a.loc[moved.index, 'shaft']).max().items()]
        only_newest = sorted(set(a.loc[a.index.difference(b.index), 'shaft']))
        only_other = sorted(set(b.loc[b.index.difference(a.index), 'shaft']))
        what += [f'contacts of {only_newest} only in the one used'] if only_newest else []
        what += [f'contacts of {only_other} only in this one'] if only_other else []
        if what:
            differences.append(f'{dated(other)}: {"; ".join(what)}')
    others = [dated(p) for p in paths[1:]]
    if not differences:
        if others:
            logger.info(f'{len(paths)} copies of one {kind} reference, with the same contacts at the same places: '
                        f'{dated(newest)} used, the same as {others}')
        return kind, newest, ''
    warning = (f'{len(paths)} {kind} naming references that differ: the most recent, {dated(newest)}, is used. '
               f'Differences from it: {" | ".join(differences)}. A date is that of the last copy as much as of '
               f'the last edit: check that this is the right one, or set reference_path to another')
    return kind, newest, warning

def report_files_used(inputs, data_path, subject_dir, logger):
    """The exact files used, in the log and in <subject_dir>/files_used.json."""
    logger.info('Files used (nothing else is):')
    for role, path in inputs['files']:
        logger.info(f'    {role:<45} {_shown(path, data_path)}')
    with open(os.path.join(subject_dir, 'files_used.json'), 'w') as f:
        json.dump([dict(role=role, path=path) for role, path in inputs['files']], f, indent=2)

def find_dcm2niix(fs_home='', why='dcm2niix is needed'):
    """The dcm2niix of the environment, also when its python is run without activating it (VS Code): beside
    python (Linux, macOS) or in Library\\bin (Windows); else FreeSurfer's."""
    env = os.path.dirname(sys.executable)
    exe = (shutil.which('dcm2niix') or shutil.which('dcm2niix', path=env)
           or shutil.which('dcm2niix', path=os.path.join(env, 'Library', 'bin')))
    if not exe and fs_home and os.path.isfile(os.path.join(fs_home, 'bin', 'dcm2niix')):
        exe = os.path.join(fs_home, 'bin', 'dcm2niix')
    if not exe:
        raise RuntimeError(f'{why}, and dcm2niix is not installed: conda install -n seegma -c conda-forge dcm2niix')
    return exe

# the words of a series' name that say it is no T1 for FreeSurfer: contrast (+C, gado), MP2RAGE's
# inversions and its UNI image (a noisy background that breaks the skull strip), and the other contrasts
NOT_T1_WORDS = re.compile(r'\+c\b|\bgad|\bpost\b|contrast|uni\b|uni_|_uni|inv1|inv2|fgatir|flair|\bt2|petra|swi|dwi|'
                          r'diff|tof|localizer|\bloc\b|scout|survey|smartbrain|_nd\b', re.I)
# the names of the 3D T1 gradient echoes of each manufacturer: the ones to prefer
T1_GRADIENT_NAMES = re.compile(r'mp-?rage|tfe|fspgr|spgr|bravo|\bffe\b|3d.?t1|t1.?3d', re.I)

def t1_series_verdict(meta, n_files):
    """Whether a series is a T1 FreeSurfer can use, from its BIDS JSON (dcm2niix): ('yes' | 'maybe' | 'no',
    why). Yes: a 3D gradient echo, TE 1-6 ms, no contrast, at least 100 images, slices of 1.5 mm at most. Pre- or post-implantation
    the header does not say (the dates are anonymised): that is for the user to check."""
    from seegma.localisation import qc
    name = f"{meta.get('SeriesDescription', '')} {meta.get('ProtocolName', '')}"
    te = meta.get('EchoTime') * 1000 if isinstance(meta.get('EchoTime'), (int, float)) else None
    scanning = meta.get('ScanningSequence', '')
    scanning = set(scanning if isinstance(scanning, list) else str(scanning).split('\\'))
    if meta.get('Modality') not in (None, 'MR'):
        return 'no', f"{meta.get('Modality')}, not MR"
    if qc.t1_sequence_check(dict(te_ms=te, scanning_sequence='\\'.join(sorted(scanning)), source='')):
        return 'no', 'spin echo'
    if meta.get('ContrastBolusAgent'):
        return 'no', 'contrast'
    if NOT_T1_WORDS.search(name):
        return 'no', f'its name: {NOT_T1_WORDS.search(name).group(0).strip()}'
    if te is not None and not 1 <= te <= 6:
        return 'no', f'TE {te:g} ms'
    if meta.get('MRAcquisitionType') == '2D':
        return 'no', '2D'
    if n_files < 100:
        return 'no', f'{n_files} images'
    if isinstance(meta.get('SliceThickness'), (int, float)) and meta['SliceThickness'] > 1.5:
        return 'no', f"slices of {meta['SliceThickness']:g} mm"
    if 'GR' in scanning and te is not None:
        return 'yes', '3D gradient echo' + (', ' + T1_GRADIENT_NAMES.search(name).group(0)
                                             if T1_GRADIENT_NAMES.search(name) else '')
    return 'maybe', 'sequence not recorded: check it'

def _dicom_images(files):
    """The files of a folder that may be DICOM images (DICOMDIR, documents and NIfTI left out)."""
    return sorted(f for f in files if f != 'DICOMDIR' and not f.lower().endswith(
        ('.txt', '.xml', '.json', '.jpg', '.jpeg', '.png', '.pdf', '.nii', '.gz', '.csv', '.zip', '.ini', '.trc',
         '.edf', '.ncs', '.nev', '.mat', '.fif', '.tsv', '.docx', '.pptx', '.xlsx', '.mp4', '.avi')))

def _series_meta(exe, folder, images, tmp, full=False):
    """The BIDS JSON of the series of one DICOM folder, read by dcm2niix: from its first file (one series per
    folder), or from every file (full)."""
    import tempfile
    out = tempfile.mkdtemp(dir=tmp)
    target = folder if full else os.path.join(folder, images[0])
    subprocess.run([exe, '-b', 'o', '-f', '%s_%d', '-d', '0', '-o', out] + ([] if full else ['-s', 'y']) + [target],
                   capture_output=True, check=False)
    metas = []
    for sidecar in sorted(glob.glob(os.path.join(out, '*.json'))):
        with open(sidecar) as f:
            metas.append(json.load(f))
    return metas

def t1_status(t1, fs_home=''):
    """('yes' | 'maybe' | 'no', why) for the T1 a subject's folder holds: a NIfTI, from what qc.t1_sequence
    reads in it; a DICOM folder, from its first file (t1_series_verdict)."""
    import tempfile
    from seegma.localisation import qc
    if os.path.isdir(t1):
        images = _dicom_images(os.listdir(t1))
        if not images:
            return 'no', 'no image in the folder'
        with tempfile.TemporaryDirectory() as tmp:
            metas = _series_meta(find_dcm2niix(fs_home, 'The T1 is a DICOM folder'), t1, images, tmp)
        return t1_series_verdict(metas[0], len(images)) if metas else ('maybe', 'dcm2niix read nothing')
    seq = qc.t1_sequence(t1)
    if qc.t1_sequence_check(seq):
        return 'no', f"spin echo (TE {seq['te_ms']:g} ms)" if seq['te_ms'] else 'spin echo'
    if seq['te_ms'] is None and seq['tr_s'] is not None and seq['tr_s'] < qc.GRADIENT_ECHO_TR_S:
        return 'yes', f"gradient echo (TR {seq['tr_s'] * 1000:.3g} ms; TE not recorded)"
    if seq['te_ms'] is None:
        return 'maybe', 'sequence not recorded in the file'
    if not 1 <= seq['te_ms'] <= 6:
        return 'no', f"TE {seq['te_ms']:g} ms"
    return 'yes', f"gradient echo (TE {seq['te_ms']:g} ms)"

def subject_folders(root, subject, max_depth=4):
    """The folders under root, at most max_depth levels below it, whose name is the subject's: the same
    number after the same letters, or the end of them (ans905: ans905, AnS905, S905, not G905, which is
    ang905), or the name itself when it has no number. The search does not go below a folder found, nor
    deeper than max_depth: a Box tree is too big to walk whole."""
    named = re.fullmatch(r'([a-z]+)[_-]?0*(\d+)', subject, re.I)

    def same(name):
        if not named:
            return re.search(rf'(?<![a-z0-9]){re.escape(subject)}(?![a-z0-9])', name, re.I) is not None
        letters, number = named.group(1).lower(), int(named.group(2))
        return any(int(n) == number and (letters.endswith(lead.lower()) or lead.lower().endswith(letters))
                   for lead, n in re.findall(r'([a-z]+)[_-]?(\d+)', name, re.I))

    depth0 = os.path.normpath(root).count(os.sep)
    found = []
    for folder, dirs, _ in os.walk(root):
        dirs.sort()
        for d in [d for d in dirs if same(d)]:
            found.append(os.path.join(folder, d))
            dirs.remove(d)
        if os.path.normpath(folder).count(os.sep) - depth0 >= max_depth - 1:
            dirs[:] = []
    return found

def list_dicom_series(root, full=False, fs_home=''):
    """Every DICOM series under root, one row each: folder, series, TE, TR, TI, sequence, images, the verdict of
    t1_series_verdict. dcm2niix reads ONE file per folder (a series per folder, as PACS exports are laid out),
    which keeps a Box or network folder from being downloaded whole; full=True reads every file, for folders
    that mix series. A folder holding only a DICOMDIR (the index, the images missing) is listed as such."""
    import tempfile

    import pandas as pd
    exe = find_dcm2niix(fs_home, 'Listing DICOM series')
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for folder, dirs, files in os.walk(root):
            dirs.sort()
            images = _dicom_images(files)
            if not images:
                if 'DICOMDIR' in files:
                    rows.append(dict(folder=os.path.relpath(folder, root), series='(DICOMDIR only: the images are '
                                     'missing)', verdict='no', why='no image to read'))
                continue
            if not full and not _is_dicom_folder(folder, images):
                continue
            for meta in _series_meta(exe, folder, images, tmp, full):
                n = len(images)            # of the folder: with full=True, all its series together
                verdict, why = t1_series_verdict(meta, n)
                ms = lambda k: round(meta[k] * 1000, 2) if isinstance(meta.get(k), (int, float)) else None  # noqa: E731
                rows.append(dict(folder=os.path.relpath(folder, root), series=meta.get('SeriesDescription', ''),
                                 number=meta.get('SeriesNumber'), TE_ms=ms('EchoTime'), TR_s=meta.get('RepetitionTime'),
                                 TI_ms=ms('InversionTime'), sequence=meta.get('ScanningSequence'),
                                 slice_mm=meta.get('SliceThickness'), images=n,
                                 scanner=f"{meta.get('Manufacturer', '')} {meta.get('ManufacturersModelName', '')}".strip(),
                                 verdict=verdict, why=why))
    table = pd.DataFrame(rows, columns=['folder', 'series', 'number', 'TE_ms', 'TR_s', 'TI_ms', 'sequence', 'slice_mm',
                                        'images', 'scanner', 'verdict', 'why'])
    # the order: verdict; a manufacturer's T1 name; the acquisition itself, then its reformat in the plane it was
    # acquired in (SAG MPRAGE -> its _MPR_Sag), then the other reformats
    series = table.series.fillna('').astype(str)
    plane = {'sag': 'sag', 'ax': 'tra', 'tra': 'tra', 'cor': 'cor'}
    acquired = series.str.lower().str.extract(r'^(sag|ax|tra|cor)\b', expand=False).map(plane)
    reformat = series.str.lower().str.extract(r'_mpr_(sag|tra|cor)', expand=False)
    reformat = reformat.where(~series.str.contains(r'\bREF\b', case=False), 'ref')     # GE's reformats
    rank = (reformat.notna() & (reformat != acquired)).astype(int) + reformat.notna().astype(int)
    order = table.verdict.map({'yes': 0, 'maybe': 1, 'no': 2})
    preferred = series.str.contains(T1_GRADIENT_NAMES)
    return (table.assign(_o=order, _p=~preferred, _r=rank).sort_values(['_o', '_p', '_r', 'folder'])
            .drop(columns=['_o', '_p', '_r']).reset_index(drop=True))

def dicom_to_nifti(dicom_dir, out_dir, name, fs_home, logger):
    """<out_dir>/<name>.nii.gz from a DICOM folder holding one series, with dcm2niix (correct headers), and its
    BIDS JSON <out_dir>/<name>.json (TE, TR, TI, series: what qc.t1_sequence reads). Converted again when the
    folder is not the one converted last (<out_dir>/<name>_source.txt), so that a T1 changed in the
    configuration never leaves the previous one in place."""
    out = os.path.join(out_dir, f'{name}.nii.gz')
    source = os.path.join(out_dir, f'{name}_source.txt')
    if os.path.isfile(out) and os.path.isfile(source) and open(source).read().strip() == dicom_dir:
        logger.info(f'{name}: {out} already converted from {dicom_dir}')
        return out
    exe = find_dcm2niix(fs_home, f'{name} is a DICOM folder')
    work = os.path.join(out_dir, f'{name}_dcm2niix')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    with open(os.path.join(out_dir, f'{name}_dcm2niix.log'), 'w') as log:
        subprocess.run([exe, '-z', 'y', '-b', 'y', '-f', name, '-o', work, dicom_dir], check=True, stdout=log,
                       stderr=subprocess.STDOUT)
    series = sorted(glob.glob(os.path.join(work, '*.nii*')))
    if len(series) != 1:
        raise ValueError(f'{dicom_dir} holds {len(series)} series once converted ({work}): set {name} to the '
                         f'folder of one series, or to one of the converted files')
    shutil.move(series[0], out)
    if os.path.isfile(os.path.join(out_dir, f'{name}.json')):
        os.remove(os.path.join(out_dir, f'{name}.json'))          # the previous series'
    sidecar =series[0][:-7] + '.json' if series[0].endswith('.nii.gz') else os.path.splitext(series[0])[0] + '.json'
    if os.path.isfile(sidecar):
        shutil.move(sidecar, os.path.join(out_dir, f'{name}.json'))
    shutil.rmtree(work)
    with open(source, 'w') as f:
        f.write(dicom_dir + '\n')
    logger.info(f'{name}: {dicom_dir} converted to {out}')
    return out

def gather_brainvisa(brainvisa_files, dest, logger):
    """The BrainVISA files in one folder, as seegma.localisation.brainvisa expects them."""
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    for _, path in brainvisa_files:
        name = os.path.basename(path)
        if name.endswith('.nii.minf') and not fnmatch.fnmatch(name, '*-CT*.nii.minf'):
            name = 'BrainVISA-CT_' + name           # the name brainvisa.ct_voxel_to_t1_scanner looks for
        shutil.copy2(path, os.path.join(dest, name))
    logger.info(f'BrainVISA transforms gathered in {dest}')
    return dest

def prepare_inputs(inputs, subject_dir, fs_home, logger):
    """Everything seegma.localisation reads, in the form it reads it. Writes in subject_dir only."""
    for key in ('ct', 't1'):
        if os.path.isdir(inputs[key]):
            inputs[key] = dicom_to_nifti(inputs[key], os.path.join(subject_dir, 'nifti'), key, fs_home, logger)
    if inputs['coregistration'] == 'brainvisa' and not inputs['brainvisa_dir']:
        inputs['brainvisa_dir'] = gather_brainvisa(inputs['brainvisa_files'], os.path.join(subject_dir, 'brainvisa_inputs'),
                                                   logger)
    if inputs['vera_electrodes'] and inputs['naming']['reference'] == 'table' and not inputs['naming']['path']:
        inputs['naming']['path'] = vera_naming_table(inputs['vera_electrodes'],
                                                     os.path.join(subject_dir, 'naming_reference_vera.csv'), logger)
    return inputs

def tubes_settings(implantation, pitch_range, logger, models_dir=MODELS_DIR):
    """The [tubes] section of a subject, {implantation, catalogue}, or {} when it changes nothing.

    `implantation` is the IntrAnat .elecimplant `find_inputs` found ('' for none): the electrode model of each
    lead, which the `name` step lays the lead out on when a catalogue holds it (`pipeline.implantation_models`),
    and which places a lead spaced closer than `pitch_range[0]` (the default range when empty) from its metal
    tube. The catalogue is the one of `models_dir` naming such a fine model, the one naming most of the
    implantation's models when several do; without a fine model, the one naming most of them. A model is named
    with or without its maker in front (`tubes.catalogue_model`: IntrAnat writes `Dixi-D08-15AM` where the
    catalogue says `D08-15AM`). When no catalogue names any model the section stays empty, so that the TOML of
    such a subject does not change. Models no catalogue names are listed in the log: such a lead keeps the
    model the CT fit chooses, and is not placed at all when spaced under the range."""
    from .config import DEFAULTS
    from .models import load_catalogue
    from .tubes import catalogue_model, unresolved_leads, read_implantation
    if not implantation:
        return {}
    min_pitch = float((list(pitch_range) if pitch_range else DEFAULTS['shafts']['pitch_range'])[0])
    by_lead = read_implantation(implantation)
    wanted = set(by_lead.values())
    known, best, best_named, best_fine, fine = set(), '', set(), False, set()
    for path in sorted(glob.glob(os.path.join(models_dir, '*.toml'))):
        try:
            full = load_catalogue(path)
        except (OSError, ValueError) as error:
            logger.info(f'note: catalogue {os.path.basename(path)} not read: {error}')
            continue
        found = {w: catalogue_model(w, full) for w in wanted}
        found = {w: m for w, m in found.items() if m is not None}
        known |= set(found)
        unres = set(unresolved_leads(found, min_pitch))
        if (bool(unres), len(found)) > (best_fine, len(best_named)):
            best, best_named, best_fine, fine = path, set(found), bool(unres), unres
    missing = sorted(wanted - known)
    if missing:
        logger.info(f'note: electrode models of {os.path.basename(implantation)} in no catalogue of {models_dir}: '
                    f'{missing} (such a lead keeps the model the CT fits; spaced under {min_pitch:g} mm it is '
                    f'placed only when its model is in one)')
    if not best:
        return {}
    leads = sorted(lead for lead, model in by_lead.items() if model in fine)
    logger.info(f'[tubes]: {len(best_named)} of the {len(wanted)} electrode models of the implantation are in '
                f'{os.path.basename(best)}; the leads are laid out on them'
                + (f'; {leads} space their contacts under {min_pitch:g} mm ({sorted(fine)}): placed from their '
                   f'metal tube' if leads else ''))
    return dict(implantation=implantation, catalogue=best)

def merge_sections(sections, extra, subject):
    """`sections` (what the script works out) with `extra` (cfg_anatomy.py: the optional settings it has no parameter
    for - atlases, segmentations, naming.reverse, tubes...), both {section: {key: value}}. A table of a table is
    written 'segmentations.THOMAS'. `{subject}` in a text value stands for the subject, so that one `extra`
    serves every subject of the run. A section or key that seegma.localisation does not read is an error, not a
    setting silently ignored."""
    from seegma.localisation import config
    merged = {section: dict(values) for section, values in sections.items()}
    for section, values in extra.items():
        head = section.split('.')[0]
        known = config.DEFAULTS.get(head)
        if not isinstance(known, dict):
            raise ValueError(f'extra: section {section!r} unknown: choose among '
                             f'{[k for k, v in config.DEFAULTS.items() if isinstance(v, dict)]}')
        unknown = sorted(set(values) - set(known)) if known and head == section else []
        if unknown:
            raise ValueError(f'extra[{section!r}]: unknown key(s) {unknown}: choose among {list(known)}')
        fill = lambda v: v.replace('{subject}', subject) if isinstance(v, str) else v         # noqa: E731
        merged.setdefault(section, {}).update(
            {k: [fill(x) for x in v] if isinstance(v, (list, tuple)) else fill(v) for k, v in values.items()})
    return merged

def write_localisation_config(path, sections):
    """The TOML file of seegma.localisation (docs/localisation/reference.md, Configuration reference). Empty values
    are left out, so that seegma's defaults apply."""
    lines = ['# written by generate_anatomy_file.py from cfg_anatomy.py (its `extra` holds the optional settings): '
             'edit that file, not this one']
    def toml(value):                       # JSON strings, numbers and lists are TOML; a table is written inline
        if isinstance(value, dict):
            return '{' + ', '.join(f'{json.dumps(str(k))} = {toml(v)}' for k, v in value.items()) + '}'
        return json.dumps(value)

    for section, values in sections.items():
        values = {k: v for k, v in values.items() if v not in (None, '') and not (isinstance(v, dict) and not v)}
        if section and values:
            lines.append('\n[' + '.'.join(json.dumps(part) if '.' in section else part
                                          for part in section.split('.')) + ']')
        lines += [f'{key} = {toml(value)}' for key, value in values.items()]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

def check_localisation_config(config_path, logger, allow_spin_echo=False):
    """The configuration as seegma.localisation loads it, after the checks of `seegma-localise check`. A
    spin-echo T1 stops the subject here, before recon-all spends hours on it, unless allow_spin_echo: then
    it is a warning, repeated in the QC report."""
    import nibabel as nib
    from seegma.localisation import config as loc_config
    from seegma.localisation import freesurfer as loc_freesurfer
    from seegma.localisation import qc

    cfg = loc_config.load(config_path)
    errors, notes = loc_config.validate(cfg)
    if cfg['freesurfer']['home']:
        errors += loc_freesurfer.check(cfg['freesurfer']['home'], need_license=True)
    for note in notes:
        logger.info(f'note: {note}')
    if errors:
        for error in errors:
            logger.error(error)
        raise RuntimeError(f'{len(errors)} problem(s) to fix before the localisation can run (see above)')
    seq = qc.t1_sequence(cfg['images']['t1'])
    report, warnings = qc.input_checks(nib.load(cfg['images']['ct']), nib.load(cfg['images']['t1']), t1_seq=seq)
    size = lambda v: 'x'.join(f'{x:.2f}' for x in v)                                  # noqa: E731
    logger.info(f"CT {report['ct_shape']} @ {size(report['ct_zooms'])} mm {report['ct_axcodes']}; "
                f"T1 {report['t1_shape']} @ {size(report['t1_zooms'])} mm {report['t1_axcodes']}")
    known = {k: v for k, v in seq.items() if v not in (None, '') and k != 'source'}
    logger.info(f"T1 sequence: {known} (from {seq['source']})" if known else
                'T1 sequence: not recorded with the image (no BIDS JSON, no TE in its header) - check it by hand: '
                'docs/localisation/README.md, "Which T1"')
    for warning in warnings:
        logger.warning(warning)
    spin_echo = qc.t1_sequence_check(seq)
    if spin_echo and not allow_spin_echo:
        raise RuntimeError(f"{spin_echo[0]}. Set this subject's T1 in cfg_anatomy.t1, or add the subject to "
                           f"cfg_anatomy.allow_spin_echo to go on with this one")
    logger.info(f'Localisation configuration: {config_path}')
    return cfg

def copy_anatomy_file(anat_path, anat_dest, logger):
    """The anatomy file copied to anat_dest (a folder, or a .csv path). Never overwrites a different file."""
    dest = anat_dest if anat_dest.lower().endswith('.csv') else os.path.join(anat_dest, os.path.basename(anat_path))
    if is_inside(dest, REPO_ROOT):
        raise ValueError(f'anat_dest is inside the seegma repository ({REPO_ROOT}): patient data must stay out of it')
    if os.path.isfile(dest):
        if filecmp.cmp(anat_path, dest, shallow=False):
            logger.info(f'Anatomy file already copied to {dest}')
            return dest
        raise FileExistsError(f'{dest} already exists and differs from {anat_path}: remove or rename it, then run '
                              f'the script again (every step is cached)')
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    shutil.copy2(anat_path, dest)
    logger.info(f'Anatomy file copied to {dest}')
    return dest
