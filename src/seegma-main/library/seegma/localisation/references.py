"""references.py - which file can name the electrodes, and what reads it.

Geometry cannot say which trajectory is called what: that comes from a file a centre already has.
Each `is_*` here answers one question - is this file the kind `naming.read_*` expects? - by reading
its first lines and nothing more:

    is_intranat_export   IntrAnat's export (tab-separated, `contact` and `T1pre Scanner Based`)
    is_uab_mapping       UAB's electrode mapping (`contact` and `MNI` as "[x, y, z]", no ElectrodeName)
    is_preproc_anat      the preproc pipeline's anatomy file (`Contact`, `MRI` or `MNI`, `ElectrodeName`; native positions)
    is_contact_table     any table with contact, x, y, z
    is_rosa_folder       a ROSA plan, imported by VERA (folders.ROSA_FILES)
    is_seegma_anat   an anatomy file we wrote ourselves: IntrAnat's layout, but not a reference

`reference_type` names the kind of a file given by hand, `find_naming_references` finds every
reference a subject's folder holds, and `vera_naming_table` turns VERA's .dat electrodes into the
`contact,x,y,z` table `naming.read_contact_table` reads.
"""

import glob
import os

import pandas as pd

from .folders import ROSA_FILES, _first_lines, _shown, _walk, is_rosa_folder  # noqa: F401
from .naming import rosa_shaft_name

# the values seegma.localisation.config accepts for [naming] reference
REFERENCES = ('none', 'intranat', 'brno-workbook', 'uab-mapping', 'table', 'preproc-anat', 'rosa')

# references whose positions are the patient's own (T1 scanner mm) and cover whole leads: the step
# `benchmark` scores the localisation against one of them, whatever named the electrodes
BENCHMARK_REFERENCES = ('intranat', 'preproc-anat')

# how deep in a subject folder a naming reference is looked for (0 = its root only)
REFERENCE_DEPTH = 2


def is_intranat_export(path):
    """naming.read_intranat: two preamble lines, then a tab-separated header with the native positions."""
    columns = [c.strip() for c in _first_lines(path, 3)[2].split('\t')]
    return 'contact' in columns and 'T1pre Scanner Based' in columns

def is_seegma_anat(path):
    """An anatomy file written by seegma.localisation itself: IntrAnat's layout, but not a reference."""
    return 'seegma.localisation' in _first_lines(path, 2)[1]

def is_uab_mapping(path):
    """naming.read_uab_mapping: comma-separated, columns contact (whatever its case) and MNI
    ("[x, y, z]") - and no ElectrodeName column, which the anatomy file of the preproc pipeline has:
    the two share contact and MNI, and the case of a header is not what tells them apart."""
    columns = [c.strip() for c in _first_lines(path, 1)[0].split(',')]
    return 'contact' in [c.lower() for c in columns] and 'MNI' in columns and 'ElectrodeName' not in columns

def is_preproc_anat(path):
    """naming.read_preproc_anat: the anatomy file of the preproc pipeline (create_anatomy_file_from_vera.py),
    comma-separated, columns `Contact`, `MRI` and `ElectrodeName`. A file the script wrote before
    2026-10-23 names that column `MNI`; both hold native positions."""
    columns = [c.strip() for c in _first_lines(path, 1)[0].split(',')]
    return 'Contact' in columns and ('MRI' in columns or 'MNI' in columns) and 'ElectrodeName' in columns

def is_contact_table(path):
    """naming.read_contact_table: columns contact, x, y, z (tab-separated for .tsv/.txt, comma otherwise)."""
    sep = '\t' if path.endswith(('.tsv', '.txt')) else ','
    columns = [c.strip() for c in _first_lines(path, 1)[0].split(sep)]
    return {'contact', 'x', 'y', 'z'} <= set(columns)

def reference_type(path):
    """The naming.reference a file (or, for a ROSA plan, a folder) given by hand is read as."""
    if os.path.isdir(path) or os.path.basename(path) in ROSA_FILES:
        return 'rosa'
    if os.path.basename(path).lower().endswith(('.xls', '.xlsx')):
        return 'brno-workbook'
    if is_intranat_export(path):
        return 'intranat'
    if path.lower().endswith('.csv') and is_uab_mapping(path):
        return 'uab-mapping'
    if path.lower().endswith('.csv') and is_preproc_anat(path):
        return 'preproc-anat'
    if is_contact_table(path):
        return 'table'
    raise ValueError(f'reference_path = {path!r}: not a recognised naming reference (IntrAnat export, Brno '
                     f'.xls workbook, UAB electrode mapping with contact and MNI columns, contact/x/y/z '
                     f'table, preprocessing anatomy file, ROSA import folder). If it is one of these, set '
                     f'naming_reference.')

def find_naming_references(data_path, logger, exclude=()):
    """(reference, path) of every naming reference within REFERENCE_DEPTH folder levels of data_path.
    Only the first three lines of the .csv/.tsv/.txt files are opened, to recognise them."""
    found = []
    for folder, files in _walk(data_path, REFERENCE_DEPTH, exclude):
        if is_rosa_folder(files):
            found.append(('rosa', folder))
        for name in files:
            path, low = os.path.join(folder, name), name.lower()
            if 'kontakty' in low and low.endswith(('.xls', '.xlsx')):
                found.append(('brno-workbook', path))
            elif not low.endswith(('.csv', '.tsv', '.txt')):
                continue
            elif is_intranat_export(path):
                if is_seegma_anat(path):
                    logger.info(f'{_shown(path, data_path)}: written by seegma.localisation, not used as a '
                                f'naming reference')
                else:
                    found.append(('intranat', path))
            elif low.endswith('.csv') and is_uab_mapping(path):
                found.append(('uab-mapping', path))
            elif low.endswith('.csv') and is_preproc_anat(path):
                found.append(('preproc-anat', path))
            elif is_contact_table(path):
                found.append(('table', path))
    return found

def vera_naming_table(electrodes_dir, out_csv, logger):
    """contact,x,y,z from VERA's electrode files (<n>^<electrode>.dat: one 'x y z' line per contact,
    contact 1 first, then an 'info' line). The coordinates are only used to name the detected shafts,
    after registration (frame 'other'), so their exact frame does not matter."""
    rows = []
    for path in sorted(glob.glob(os.path.join(electrodes_dir, '*.dat'))):
        # the same rule as the ROSA plan: '9^LA' -> 'LA', 'l^ant^cg' -> 'lantcg' (naming.rosa_shaft_name)
        electrode = rosa_shaft_name(os.path.splitext(os.path.basename(path))[0])
        number = 0
        with open(path) as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                if parts[0].lower().startswith('info'):
                    break
                try:
                    x, y, z = map(float, parts[:3])
                except ValueError:
                    continue
                number += 1
                # lead and num too: a name ending with a digit (ang003's STRIP1, STRIP2) made STRIP11...,
                # read as contact 11 of a lead STRIP that merged the two strips
                rows.append(dict(contact=f'{electrode}{number}', lead=electrode, num=number, x=x, y=y, z=z))
        logger.info(f'{electrode}: {number} contacts', extra={'to_console': False})
    if not rows:
        raise ValueError(f'No contact coordinates read from the .dat files of {electrodes_dir}')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    logger.info(f'Naming reference from VERA: {len(rows)} contacts on '
                f'{len({r["lead"] for r in rows})} electrodes -> {out_csv}')
    return out_csv
