'''
The pages of a study's recordings and their index, written again from what the steps wrote.

Each step writes the pages of the sessions it processed at its end; this writes them for every run of
the tracking table, for outputs computed before the pages existed or copied from a server. Run it like
a step, from this folder or through `seegma-preproc report`. It reads the configuration (the file
--config or SEEGMA_CFG names, else cfg.py), computes nothing and writes only the pages:

    <dest_dir>/<study>_bids/derivatives/<pipeline>/report_<task>.html                       the index
    <dest_dir>/<study>_bids/derivatives/<pipeline>/sub-XX/ses-XX/sub-XX_ses-XX_task-<task>_report.html

    python report.py --config cfg_brno.py
'''
import argparse
import os

import functions as func
from functions import tracking
from functions._cfg_defaults import of_run


def main():
    parser = argparse.ArgumentParser(description="Write the pages of the study's recordings and their index.")
    parser.add_argument('--config', help='the configuration file (else SEEGMA_CFG, else cfg.py)')
    parser.parse_args()
    cfg = func.load_config()                    # the file --config names (functions/config.py)
    layout = func.Layout.from_cfg(cfg)
    written = func.write_reports(layout, run_label=lambda run: of_run('run_labels', cfg.run_labels, run))
    if not written:
        raise SystemExit(f'Nothing to report: no run of {cfg.study} / {cfg.task} in the tracking table '
                         f'({tracking.table_path(layout)}). Run step01 first.')
    for path in written:
        print(os.path.relpath(path, cfg.dest_dir))


if __name__ == '__main__':
    main()
