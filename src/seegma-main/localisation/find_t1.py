"""
Is the T1 in each subject's folder one FreeSurfer can use? If not, which DICOM series to copy there instead.

FreeSurfer needs a 3D GRADIENT ECHO T1 (MPRAGE, SPGR, "3D T1", TE 2-5 ms), without contrast, taken before
the implantation; generate_anatomy_file.py stops a subject whose T1 is a spin echo. For each subject of
cfg_anatomy.py (data_path, subjects, t1), this:

    1. checks the T1 the subject's folder holds (a NIfTI or a DICOM folder): its TE, from its header;
    2. when it is not a gradient echo, or says nothing of its sequence, looks for the subject's folders
       under cfg_anatomy.t1_search (S000, AnS000, ans000... - the same number), lists every DICOM series
       they hold with its TE, TR, TI and number of images, and gives the FOLDER OF THE SERIES TO COPY into
       the subject's folder, in place of the T1 there.

A series is proposed when it is a 3D gradient echo, TE 1-6 ms, without contrast, with at least 100 images
and slices of 1.5 mm at most, MPRAGE-like names first and an acquisition before its reformats
(SAG MPRAGE -> its _MPR_Sag before its _MPR_Cor). Whether it was taken before the implantation the
header does not say (the dates are anonymised): the electrodes show as dark holes in a T1 taken after.

RUN IT ON WINDOWS for a Box folder (WSL cannot read Box Drive), in the seegma environment:

    python localisation/find_t1.py                       # the subjects of cfg_anatomy.py
    python localisation/find_t1.py ans000 ans901         # these ones
    python localisation/find_t1.py --folder "<folder>"   # every series of one folder
    --full                                               # read every file (folders mixing series)

dcm2niix reads one file per folder, so that an examination is not downloaded whole from Box.
"""

import argparse
import logging
import os
import sys

import pandas as pd

from seegma.localisation import prepare as prep

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('subjects', nargs='*', help='the subjects to check (default: those of cfg_anatomy.py)')
parser.add_argument('--folder', help='list every series of this folder instead')
parser.add_argument('--full', action='store_true', help='read every file, for folders that mix series')
args = parser.parse_args()
COLUMNS = ['verdict', 'series', 'number', 'TE_ms', 'TR_s', 'TI_ms', 'sequence', 'slice_mm', 'images', 'why', 'folder']


def show(table):
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250,
                           'display.max_colwidth', 70):
        print(table[COLUMNS].to_string(index=False))


if args.folder:
    table = prep.list_dicom_series(args.folder, full=args.full)
    if table.empty:
        raise SystemExit(f'No DICOM series under {args.folder}')
    show(table)
    best = table[table.verdict == 'yes']
    print(f'\nSeries to use (check it was taken before the implantation):\n    '
          f'{os.path.join(args.folder, best.folder.iloc[0])}' if len(best) else
          '\nNo series is a 3D gradient-echo T1 without contrast')
    raise SystemExit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import cfg_anatomy as cfg
except ImportError as error:
    raise SystemExit(f'{error}. Copy template_cfg_anatomy.py to cfg_anatomy.py, or give --folder')
data_path = cfg.data_path
search_root = getattr(cfg, 't1_search', '') or os.path.expanduser(os.path.join('~', 'Box'))
t1_by_subject = dict(getattr(cfg, 't1', None) or {})
subjects = prep.subjects_to_process(data_path, args.subjects or cfg.subjects)
quiet = logging.getLogger('find_t1')
quiet.addHandler(logging.NullHandler())
quiet.propagate = False

to_copy = {}
for subject in subjects:
    print(f'\n{"=" * 100}\n{subject}')
    folder = os.path.join(data_path, subject)
    try:
        t1 = prep.find_inputs(folder, subject, dict(t1=t1_by_subject.get(subject, '')), quiet)['t1']
    except Exception:                                                   # noqa: BLE001
        try:                                                            # a T1, whatever else the folder lacks
            t1 = prep.find_generic(folder, need=('t1',))['t1']
        except Exception as error:                                      # noqa: BLE001
            t1, why = '', str(error).split('. ')[-1]
    if t1:
        verdict, why = prep.t1_status(t1)
        print(f'  T1 of the folder: {t1}\n  -> {verdict}: {why}')
        if verdict == 'yes':
            continue
    else:
        print('  No single T1 in the folder: none, or several')
    if not os.path.isdir(search_root):
        print(f'  t1_search is not a folder ({search_root}): set it in cfg_anatomy.py')
        continue
    places = prep.subject_folders(search_root, subject)
    print(f'  Looking in {search_root}: {len(places)} folder(s) of {subject}' +
          ''.join(f'\n      {p}' for p in places))
    tables = []
    for place in places:
        table = prep.list_dicom_series(place, full=args.full)
        tables.append(table.assign(folder=[os.path.join(place, f) for f in table.folder]))
    found = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COLUMNS)
    good = found[found.verdict == 'yes']
    if len(good):
        print(f'  {len(good)} series FreeSurfer can use, the best first:')
        show(good.head(6))
        to_copy[subject] = good.folder.iloc[0]
    else:
        unknown = found[found.verdict == 'maybe']
        missing = found.series.astype(str).str.startswith('(DICOMDIR only').sum()
        print(f'  No 3D gradient-echo T1 among {len(found)} series' +
              (f' ({len(unknown)} say nothing of their sequence)' if len(unknown) else '') +
              (f'; {missing} folder(s) hold only a DICOMDIR, their images missing' if missing else '') + '.')
        if t1 and verdict == 'maybe':
            print('  The T1 of the folder may well do: check its sequence by hand (mri_info on one DICOM file of '
                  'its series), or the cortex recon-all gives it (the qc step warns when it is too small)')
        else:
            print('  Ask the centre for one (MPRAGE, SPGR, 3D T1 TFE), or go on with this T1: '
                  'cfg_anatomy.allow_spin_echo')

print(f'\n{"=" * 100}')
if to_copy:
    print('Copy each folder below into the subject\'s folder of data_path, and move the T1 there out of it '
          '(check the series was taken before the implantation):')
    for subject, path in to_copy.items():
        print(f'  {subject}:\n      {path}\n   -> {os.path.join(data_path, subject)}')
else:
    print('Nothing to copy.')
