"""Merge the behavioural logs of a task, one per block, into one file per session and task, for step02.

Run it before step02, like a step: for each session cfg.py selects, it reads the block logs in
data_path/<CHU_ID>/ses-XX/behav/ (a .tsv per block with its .mat beside it, as the consciousNap
paradigm writes them) and writes sub-<patient_number>_ses-XX_<group>_concatenated_beh.tsv in the
session folder; write that name in the behav_file column of the preproc table. What the file holds and
what stops a session: docs/preprocessing/README.md, "A behavioural log per block". Another paradigm
needs its own reader in place of func.read_block_log (one block file in, one row per trial out).

    python concatenate_behavior.py [--config cfg.py]

Code: functions/behavior.py, functions/paths.py, seegma.io.behav.load_session.
"""

import os
import numpy as np
import functions as func
from logger_config import setup_logger

cfg = func.load_config()  # cfg.py, completed (functions/config.py)
layout = func.Layout.from_cfg(cfg)  # where the files of the study are
patients_info = func.load_patient_info(cfg.preproc_table, cfg.include, cfg.exclude)
runs = func.Runs('concatenate_behavior', cfg)  # one session failing does not stop the others
console = setup_logger('main - concatenate_behavior')

for sub in np.unique(patients_info['CHU_ID']):
    for session in func.sessions_of(patients_info, sub):  # each once, even on several rows
        with runs.recording(sub, session):
            paths = func.get_behaviour_paths(patients_info, sub, session, layout)
            if not os.path.isdir(paths['blocks']):
                console.info(f"{sub} ses-{session}: no folder {paths['blocks']}, nothing to concatenate")
                continue
            for label, (log_sub, log_ses) in func.block_groups(paths['blocks']).items():
                name = func.concatenated_behav_name(patients_info, sub, session, label)
                path = os.path.join(paths['session'], name)
                if os.path.isfile(path):
                    console.info(f"{path} already exists: skipping (delete it to make it again)")
                else:
                    table = func.concatenate_group(paths['blocks'], log_sub, log_ses)
                    for companion in table.attrs['companions_without_block']:
                        console.warning(f'{companion} has no .tsv beside it: that block is not in '
                                        f'the {label} file')
                    if table.attrs.get('exact_from_mat'):
                        console.info(f"{label}: {table.attrs['exact_from_mat']} taken from the .mat, "
                                     f"which the .tsv rounds")
                    if table.attrs.get('mat_disagrees'):
                        console.warning(f"{label}: {table.attrs['mat_disagrees']} hold other values in "
                                        f"the .mat than in the .tsv: the .tsv kept")
                    if table.attrs.get('coarse'):
                        console.warning(f"{label}: {table.attrs['coarse']} written to 6 decimals in the "
                                        f".tsv, fewer than 4 significant digits below 1e-3, and not in the "
                                        f".mat under that name: check whether the precision matters")
                    table.to_csv(path, sep='\t', index=False)
                    console.info(f"{sub} ses-{session} {label}: {table['run'].nunique()} block(s), "
                                 f"{len(table)} trials -> {path}")
                if name not in paths['table']:
                    console.warning(f"{sub} ses-{session}: no behav_file cell of the preproc table names "
                                    f"{name}. Write it on the row of the recording with the {label} "
                                    f"blocks, so step02 reads it.")

runs.summary()
