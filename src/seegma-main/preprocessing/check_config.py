"""Check the configuration before a run: cfg.py, the preproc table and the files they name.

Reports, without processing anything: the settings cfg.py refuses, lacks or holds that no step reads
(with the closest existing name); the preproc table's missing columns, empty required fields,
duplicate patient_number, and cfg.include / cfg.exclude entries it lacks; and for every recording
selected, its file, format, anatomy and behavioural files, and header (channels, rate, duration,
channels not in a voltage unit, cfg.freqs against the rate). It reads headers only, so it takes
seconds, and writes nothing. Errors end it with exit status 1 once all are reported; warnings do not.

    python check_config.py [--config cfg.py]

The checks are in functions/check.py.
"""

import functions as func
from functions.check import check_all

CFG_FILE = None  # None: the file --config or SEEGMA_CFG names, else the cfg.py of this folder.
                 # Or the path of another configuration file

cfg = func.read_config(CFG_FILE)
report = check_all(cfg)
print(report.text(f'check_config: {cfg.__file__}'))
if report.errors:
    raise SystemExit(f'check_config: {len(report.errors)} error(s), listed above')
