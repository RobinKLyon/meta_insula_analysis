"""
Generate the anatomy file (<subject>_anat.csv) of ONE OR SEVERAL patients from their post-implant CT
and their pre-implant T1, with the electrode localisation of seegma (seegma.localisation).
See docs/localisation/README.md, and docs/localisation/reference.md for the details.

LINUX OR MACOS (Ubuntu under WSL on Windows): FreeSurfer 8 does not run on Windows. Installation, once per
machine: docs/install.md. Then, in VS Code connected to WSL, select the `seegma`
interpreter, copy template_cfg_anatomy.py to cfg_anatomy.py, fill it in and run this file cell by
cell. NOTHING IS SET HERE: the whole configuration is cfg_anatomy.py.

Like the other steps of the preproc pipeline, it works on a DATA FOLDER holding one sub-folder per
subject (`data_path`, as in cfg.py) and a list of the subjects to process. Each subject's results go
to <output_dir>/<subject>/, and every cell below runs its step for every subject in turn: a subject
whose step fails is reported and left out of the rest, the others carry on.

What it does, per subject:

    1. find the inputs    which file is the CT, the T1, the CT -> T1 transform and the naming reference, in
                          <data_path>/<subject> as the imaging software left it (the layouts recognised:
                          docstring of prepare.find_inputs). The files used are written to the log and to
                          <output_dir>/<subject>/files_used.json.
    2. prepare them       DICOM -> NIfTI (dcm2niix), BrainVISA transforms gathered in one folder, VERA
                          electrodes turned into a naming table
    3. configuration      what `seegma-localise` would read (<subject>_localisation.toml), checked before
                          anything long runs
    then the 11 steps of seegma.localisation, in order (docs/localisation/README.md says what each does):
       inputs -> brainmask -> coregister -> detect -> shafts -> name -> recon_all -> hcp -> anat -> qc -> benchmark

A folder that no layout describes is a new centre to teach the script (docs/localisation/reference.md,
"Adding a centre"), rather than paths set by hand. What can be set by hand all the same: the same page,
"What the script finds by itself".

Nothing is written in data_path: everything goes to <output_dir>/<subject>/, and the FreeSurfer
reconstructions to <output_dir>/freesurfer/. Keep output_dir OUTSIDE data_path; the results are
skipped when looking for inputs, but a separate folder is what makes a run repeatable. The anatomy
file is <output_dir>/<subject>/<subject>_anat.csv, next to the QC report qc/index.html, TO LOOK AT
BEFORE USING IT. Its MNI coordinates are in MNI152NLin2009cAsym: set cfg.coord_space accordingly in
the preproc pipeline.

Every step is cached: running the script again resumes where it stopped (recon-all takes 1-3 h per
subject), so a first run can stop after the quick steps (cfg_anatomy.steps).

The configuration of each subject is written again at every run: a setting goes in cfg_anatomy.py, not in
the .toml (docs/localisation/reference.md, "The script or seegma-localise"). To look at a result beyond its
report, and to name electrodes by hand: `seegma-localise view <output_dir>/<subject>/<subject>_localisation.toml`
(docs/localisation/viewer.md).
"""

#%% Imports
import os
import time
import traceback

from seegma.localisation import prepare as prep
from seegma.localisation.pipeline import STEPS, Subject

#%% Configuration and checks
# Everything is in cfg_anatomy.py, next to this file: copy template_cfg_anatomy.py to it and edit
# the copy. Nothing is set here, so that a run can be repeated from its configuration alone.
try:
    import cfg_anatomy as cfg
except ImportError as error:
    raise SystemExit(f'{error}. Copy template_cfg_anatomy.py to cfg_anatomy.py, in the same folder as this '
                     f'script, and fill it in: it holds every parameter of the run.')

if os.name == 'nt':
    raise RuntimeError('This script runs under Linux only (FreeSurfer 8): open the repository in VS Code connected '
                       'to WSL and select the seegma interpreter - see docs/install.md')
data_path = prep.linux_path(cfg.data_path)
output_dir = prep.linux_path(cfg.output_dir)
freesurfer_home = prep.linux_path(cfg.freesurfer_home)
electrode_models = prep.linux_path(cfg.electrode_models)
steps, force, threads = list(cfg.steps), bool(cfg.force), cfg.threads
pitch_range = list(cfg.pitch_range) if cfg.pitch_range else ''
unknown = [s for s in steps if s not in STEPS]
if unknown:
    raise ValueError(f'steps {unknown} unknown: choose among {STEPS}')
subjects = prep.subjects_to_process(data_path, cfg.subjects)
print(f'{len(subjects)} subject(s): {subjects}')

#%% 1-3. Per subject: find the inputs, prepare them, write and check the configuration
# Nothing long runs here. A subject whose inputs cannot be found is reported and left out of the steps
# below; the others carry on, which is what makes a run of several subjects worth starting.
#
# `overrides` holds the few things that may be set by hand instead of being found (cfg_anatomy.py,
# SELDOM NEEDED); everything else find_inputs works out from the patient's folder - see docs/localisation/reference.md.
overrides = dict(naming_reference=cfg.naming_reference, reference_path=cfg.reference_path,
                 vera_project=cfg.vera_project)
extra = getattr(cfg, 'extra', {})            # absent from a cfg_anatomy.py copied before it existed
prep.merge_sections({}, extra, '')            # a section or key that does not exist stops the run here, not subject by subject
t1_by_subject = dict(getattr(cfg, 't1', None) or {})       # these two as well
allow_spin_echo = list(getattr(cfg, 'allow_spin_echo', None) or [])
unknown = sorted(set(t1_by_subject) - set(subjects)) + sorted(set(allow_spin_echo) - set(subjects))
if unknown:
    print(f'note: t1 / allow_spin_echo name subject(s) not processed in this run: {unknown}')
runs, failed = [], {}
for subject in subjects:
    subject_path = os.path.join(data_path, subject)
    subject_dir = os.path.join(output_dir, subject)
    os.makedirs(subject_dir, exist_ok=True)
    logger = prep.setup_logger(os.path.join(subject_dir, 'generate_anatomy_file.log'), subject)
    logger.info('_' * 90)
    logger.info(f'Anatomy file of {subject} | data_path = {data_path} | output_dir = {output_dir} | '
                f'steps = {steps or "all"} | force = {force}')
    try:
        for note in prep.check_output_dir(output_dir, subject_path, subject):
            logger.info(f'note: {note}')
        # the results are skipped when looking for inputs: this run's outputs must never come back as
        # the next run's images or naming reference
        search_dir, skip, notes = prep.input_search_dir(subject_path, subject_dir)
        for note in notes:
            logger.info(f'note: {note}')
        inputs = prep.find_inputs(search_dir, subject, dict(overrides, t1=t1_by_subject.get(subject, '')), logger,
                                  exclude=skip)
        prep.report_files_used(inputs, subject_path, subject_dir, logger)
        inputs = prep.prepare_inputs(inputs, subject_dir, freesurfer_home, logger)

        # The same file `seegma-localise run <subject>_localisation.toml` would read
        # (docs/localisation/reference.md, "Configuration reference"). Empty values are left out: seegma's
        # defaults apply.
        config_path = os.path.join(subject_dir, f'{subject}_localisation.toml')
        sections = {
            '': dict(subject=subject, output_dir=output_dir),
            'images': dict(ct=inputs['ct'], t1=inputs['t1']),
            'coregistration': dict(method=inputs['coregistration'], brainvisa_dir=inputs['brainvisa_dir'],
                                   matrix=inputs['matrix']),
            'freesurfer': dict(home=freesurfer_home, subjects_dir=os.path.join(output_dir, 'freesurfer'),
                               threads=threads),
            'naming': inputs['naming'],
            'shafts': dict(models=electrode_models,
                           pitch_range=pitch_range),
            'counts': dict(source=inputs['counts_source']),
            'benchmark': dict(reference=inputs['benchmark']),
            # leads spaced closer than the peak search resolves, placed from their metal tube: only when the
            # implantation names one (Alcis 2069-EPC-18E-20, 15E-20); `extra` may still set or empty it
            'tubes': prep.tubes_settings(inputs['implantation'], pitch_range, logger),
        }
        prep.write_localisation_config(config_path, prep.merge_sections(sections, extra, subject))
        localisation_cfg = prep.check_localisation_config(config_path, logger,
                                                          allow_spin_echo=subject in allow_spin_echo)
        runs.append(dict(subject=subject, dir=subject_dir, logger=logger,
                         localisation=Subject(localisation_cfg)))
    except Exception as error:                                          # noqa: BLE001
        logger.error(f'{subject}: {error}')
        logger.info(traceback.format_exc(), extra={'to_console': False})
        failed[subject] = f'inputs/configuration: {error}'
print(f'ready: {[r["subject"] for r in runs]}' + (f' | failed: {list(failed)}' if failed else ''))


def run_all(step):
    """One step of seegma.localisation, for every subject still running: skipped when it is not in
    `steps`, or when it is already done and force is False (that part is the pipeline's own). A subject
    that raises is reported, recorded in `failed`, and left out of the steps after this one."""
    for run in [r for r in runs if r['subject'] not in failed]:
        logger = run['logger']
        if steps and step not in steps:
            logger.info(f'Step {step}: not in steps, not run')
            continue
        try:
            logger.info(f'Step {step}')
            start = time.time()
            run['localisation'].run(steps=[step], force=force)
            logger.info(f'Step {step}: finished in {time.time() - start:.0f} s', extra={'to_console': False})
        except Exception as error:                                      # noqa: BLE001
            logger.error(f'{run["subject"]}: step {step} failed: {error}')
            logger.info(traceback.format_exc(), extra={'to_console': False})
            failed[run['subject']] = f'{step}: {error}'
    done = [r['subject'] for r in runs if r['subject'] not in failed]
    print(f'step {step}: {len(done)} subject(s) done{", failed: " + str(list(failed)) if failed else ""}')


#%% Step inputs - check the images
# Reads the CT and T1 headers (placeholder origin, anisotropic voxels, missing orientation); the warnings
# are repeated at the top of the QC report. Writes inputs.json.
run_all('inputs')

#%% Step brainmask - brain mask of the T1
# SynthStrip (~10 s, no licence): limits the search for contacts and gives each its depth in the brain; a
# brain touching the image edge means a T1 cropped through it. Writes t1_brainmask.nii.gz.
run_all('brainmask')

#%% Step coregister - put the CT in T1 space
# One 4x4 matrix, CT voxel -> T1 scanner mm, by the method of the configuration: shared-grid, brainvisa,
# mri_coreg or matrix (docs/localisation/reference.md, "Sites"). Writes ct_vox_to_t1.txt.
run_all('coregister')

#%% Step detect - find the contacts in the CT
# Local maxima of the smoothed CT above a metal threshold, near the brain: candidate contacts, in T1 scanner
# mm. Writes peaks.tsv, detection.json.
run_all('detect')

#%% Step shafts - group the contacts into electrodes
# Rows of regularly spaced peaks become shafts, followed along their bends, oriented (contact 1 = the
# deepest), trimmed of the anchor bolt, and fitted to a model of the catalogue if there is one.
# Writes shafts.tsv, rejected_seeds.tsv.
run_all('shafts')

#%% Step name - name and number the contacts
# Each shaft is matched to a lead of the naming reference, which decides the names, the numbering direction and
# the contact count, never the positions. A named shaft is extended to its count ('extrapolated' contacts in the
# bolt), then by 'external' candidates past its end (counts.external_max); a shaft matched to nothing is
# unnamed<N>. Writes contacts.tsv, naming.tsv, naming.json, native_to_reference.txt.
run_all('name')

#%% Step recon_all - FreeSurfer reconstruction of the T1 (1-3 h per subject)
# Surfaces, parcellations and the SynthMorph warp to MNI; needs the FreeSurfer licence. An unfinished run starts
# again from the beginning (FreeSurfer 8 has no -make), and a lock file left by an interrupted one stops the step. Writes <output_dir>/freesurfer/<subject>/.
run_all('recon_all')

#%% Step hcp - HCP-MMP1 and Julich-Brain on the patient's brain
# Projects the fsaverage parcellations onto the patient's surfaces; does nothing for one whose folder is not
# set (`extra` of cfg_anatomy.py). Waits for recon_all.
run_all('hcp')

#%% Step anat - coordinates and labels: THE ANATOMY FILE
# Per contact: T1 scanner mm, MNI152NLin2009cAsym, the labels of the patient's space and of the MNI atlases
# configured, one column per [segmentations] table (they must exist by now). Waits for recon_all.
# Writes <subject>_anat.csv (IntrAnat's format).
run_all('anat')

#%% Step qc - quality control report
# qc/index.html: coregistration, leads, naming, glass brain, warnings. How to read it: docs/localisation/README.md.
# Always recomputed.
run_all('qc')

#%% Step benchmark - comparison with an anatomy file made earlier
# Runs when the patient's folder holds an IntrAnat export or a file written by create_anatomy_file_from_vera.py;
# contacts are paired by position, so no name need be common. Writes benchmark.json, qc/benchmark.png.
run_all('benchmark')

#%% The anatomy files
for run in runs:
    subject, subject_dir, logger = run['subject'], run['dir'], run['logger']
    anat_path = os.path.join(subject_dir, f'{subject}_anat.csv')
    if os.path.isfile(anat_path):
        logger.info(f'Anatomy file: {anat_path}')
        logger.info(f'Look at the QC report before using it: {os.path.join(subject_dir, "qc", "index.html")}')
        logger.info("Its MNI coordinates are in MNI152NLin2009cAsym: cfg.coord_space = 'MNI152NLin2009cAsym'")
    else:
        logger.warning(f'No anatomy file yet ({anat_path}): a step did not run or did not finish - see the '
                       f'messages above (anat needs recon_all). Run the script again to resume.')
# a subject that failed its inputs/configuration is in `failed` but never in `runs`: not subtracted twice
print(f'\n{sum(r["subject"] not in failed for r in runs)} of {len(subjects)} subject(s) finished the steps that were run.')
for subject, why in failed.items():
    print(f'   {subject}: {why}')
