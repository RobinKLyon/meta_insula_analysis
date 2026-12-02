"""Configuration of generate_anatomy_file.py: copy this file to cfg_anatomy.py, in this folder (it is
not committed), and fill in its first section.

    cp template_cfg_anatomy.py cfg_anatomy.py

The patient folders are recognised on their own. The settings: docs/localisation/README.md
("Configuration"); what the script finds and how to override it: docs/localisation/reference.md.
"""

######### FILL IN ######################################################################
data_path = r""         # data folder, one sub-folder per subject; a Windows (E:\...) or Linux (/mnt/e/...) path
subjects = []           # sub-folders to process, also the names of their results, e.g. ['P01', 'P02']; empty: all
output_dir = r""        # results, <output_dir>/<subject>/ and <output_dir>/freesurfer/: a secure folder outside data_path and the repository
electrode_models = r""  # the centre's catalogue in localisation/electrode_models/ (DIXI, adTech, Alcis); empty: spacing estimated

######### RUN ##########################################################################
# the steps, in order: inputs brainmask coregister detect shafts name recon_all hcp anat qc benchmark.
# Empty: all, skipping those done. Check the CT and the names (minutes) before recon_all (1-3 h per subject)
steps = ['inputs', 'brainmask', 'coregister', 'detect', 'shafts', 'name', 'qc']
force = False           # True: run the steps above again even when they are done
freesurfer_home = '/usr/local/freesurfer/8.2.0'   # empty: $FREESURFER_HOME
threads = 6             # CPU threads given to FreeSurfer

######### T1, when the subject's folder has none that will do (README, "Which T1") ####
t1 = {}                 # another T1, {subject: NIfTI file or the folder of one DICOM series}; not on Box (WSL cannot read it)
t1_search = r""         # where find_t1.py (Windows) looks for DICOM series; empty: all of Box, 4 folder levels deep
allow_spin_echo = []    # subjects whose spin-echo T1 is used anyway: contacts placed, cortical labels not to be trusted

######### OPTIONAL #####################################################################
# settings with no parameter here, {section: {key: value}} of the subject's TOML, merged last into every
# subject of the run (reference.md, "Configuration reference"). For example:
#   extra = {'atlases': {'julich_brain': '/data1/atlases/JulichBrain_3.1'},
#            'naming': {'reverse': ['LTP-Occ']},
#            'segmentations.FS-thalamus': {'volume': '{fs_dir}/mri/ThalamicNuclei.mgz'}}
extra = {}

######### SELDOM NEEDED: each replaces what the script finds, for every subject of the run
pitch_range = []        # [low, high] mm searched without a catalogue; empty: [2.5, 6.0], which fits DIXI leads
vera_project = ''       # VERA: the project to use when the subject's folder holds several; empty: the only one
naming_reference = ''   # 'none', 'intranat', 'brno-workbook', 'uab-mapping', 'table', 'preproc-anat' or 'rosa'; empty: found
reference_path = ''     # the reference file ('rosa': the folder of Trajectory.xml and ElectrodeDefinition.xml); empty: found
