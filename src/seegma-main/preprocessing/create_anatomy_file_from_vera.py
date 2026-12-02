"""
Created: April 2026
@author: Shiva Mahdian, Flore Boscher

This script extracts the electrode mapping from the VERA electrode .dat and segmentation labels files
and creates a `_anat.csv` file for each subject.

The resulting anatomy file contains:
- Contact:              SEEG channel name (e.g. 'LA1', 'LSPL1')
- MRI:                  coordinates parsed from VERA electrode .dat files, in the patient's own T1
                        (scanner mm), NOT normalised to a template: hence MRI, not MNI. step04 then
                        needs coord_space = 'ScanRAS' (or 'Other') and a coord_desc naming the T1,
                        and refuses a template name (seegma.bids.check_positions_space)
- ElectrodeName:        VERA electrode name from segmentation labels (e.g. '9^LA1')
- ElectrodeLabel:       anatomical label from segmentation labels (e.g. 'Basal-nucleus')
- MarsAtlasDescription: Obtained from marsatlas_list.csv
- ROI:                  Obtained from marsatlas_list.csv
CAREFUL: marsatlas_list.csv contains Desikan-Killiany labels

Subjects without VERA outputs (no *segmentation_labels.xlsx or no *electrodes folder in their data
folder - e.g. a Grenoble subject, whose anatomy comes from IntrAnat) are skipped with a warning.
"""


#%% Imports
import os
import numpy as np
import pandas as pd
import functions as func
from seegma.io.tables import load_table
from logger_config import setup_logger, initialise_logger, setup_global_exception_handler

cfg = func.load_config()  # cfg.py, completed (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are

#%% Parameters of this script (not in cfg.py: only the anatomy file creation uses them)
# ElectrodeLabel -> MarsAtlasDescription / ROI mapping, merged on ElectrodeLabel
marsatlas_file = os.path.join(cfg.data_path, 'marsatlas_list.csv')
# Column names accepted in the VERA segmentation labels file (first match wins, case-insensitive)
seg_elec_name = ['ElectrodeName', 'Electrode_Name']
seg_elec_label = ['ElectrodeLabel', 'Electrode_Label']

#%% Loading patient information from the csv file "preproc_table"
patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude) # Loading patient information from the csv file "preproc_table"
# One shared file for every subject: checked once, before any subject is processed
if not os.path.isfile(marsatlas_file):
    raise FileNotFoundError(f'marsatlas file not found: {marsatlas_file}. Put marsatlas_list.csv in '
                            f'cfg.data_path, or change marsatlas_file at the top of this script.')

func.register_subjects(patients_info)  # the logs write sub-XX for the CHU_IDs (redaction.py)

for sub in np.unique(patients_info['CHU_ID']):
    label = func.subject_label(patients_info, sub)  # sub-XX: what the log is named by, never the CHU_ID
    log_path = func.anat_log_path(label, layout)  # the log get_anat_paths writes to, in <dest_dir>/sub-XX/
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = setup_logger('main - create_anatomy_file_from_vera', log_path) # Set-up log file
    setup_global_exception_handler(logger)  # Set up the global handler to keep track of unpredicted errors.
    # This function allows to track any unexpected error in the log file, including errors occurring in functions.py, considering they run on the same process
    # If multiprocessing or subprocesses are added later, we should set the handler in each child process
    # print(f"PID: {os.getpid()}") allows to print the process ID (to check a function of interest for instance)
    initialise_logger(logger, cfg) # Initialize log file with information from the config file
    logger.info(f'Creating the anatomy file of {sub}')
    paths = func.get_anat_paths(sub, layout, label)
    if paths is None:
        logger.warning(f'{sub}: no VERA output (*segmentation_labels.xlsx and *electrodes folder) in '
                       f'{os.path.join(cfg.data_path, sub)}: no anatomy file created for this subject')
        continue
    seg_df = func.load_segmentation_labels(paths['log1'], paths['seg_labels'],
                                           name_columns=seg_elec_name, label_columns=seg_elec_label)
    mri_coord = func.get_elec_coordinates(paths['log1'], paths['elec'])
    if len(seg_df) != len(mri_coord):
        logger.error(f'Not the same number of contacts in the segmentation ({len(seg_df)}) and .dat ({len(mri_coord)}) files')
        raise ValueError(f'{sub}: {len(seg_df)} contacts in {paths["seg_labels"]} but {len(mri_coord)} '
                         f'in the .dat files of {paths["elec"]}')
    try:
        anat = pd.merge(mri_coord,seg_df,on='ElectrodeName',how='left')
        logger.info('Successfully merged MRI coordinates and segmentation file on ElectrodeName')
    except Exception as e:
        logger.error(f'Failed to merge mri_coord and segmentation file on ElectrodeName: {e}', exc_info=True)
        raise
    marsatlas = load_table(marsatlas_file)
    try:
        anat = pd.merge(anat, marsatlas, on='ElectrodeLabel', how='left')
        logger.info('Successfully merged electrodes coordinates and marsatlas on ElectrodeLabel')
    except Exception as e:
        logger.error(f'Failed to merge electrodes coordinates and marsatlas on ElectrodeLabel: {e}', exc_info=True)
        raise
    # labels present in the segmentation but absent from marsatlas_list.csv get no ROI: say which ones
    unmapped = sorted(anat.loc[anat['ROI'].isna(), 'ElectrodeLabel'].dropna().unique())
    if unmapped:
        logger.warning(f'{len(unmapped)} ElectrodeLabel(s) absent from {marsatlas_file}, left without ROI: {unmapped}')

    anat = anat.reindex(columns=['Contact', 'MRI', 'ElectrodeName', 'ElectrodeLabel', 'MarsAtlasDescription', 'ROI'])
    anat.to_csv(paths['anat'], index=False)
    logger.info(f"{paths['anat']} saved successfully, positions in the patient's own T1 (column MRI): "
                f"step04 needs coord_space = 'ScanRAS' (or 'Other') and a coord_desc naming the T1")
