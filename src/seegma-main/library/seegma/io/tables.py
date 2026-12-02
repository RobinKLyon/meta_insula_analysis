"""
Tables a person edits or a task program writes: read whatever touched them last.

The anatomy table of a subject (one row per contact: Contact, MNI or MRI, region columns) is read here
too, whichever tool wrote it (read_anat_table), with what is read off it (position_column, regions_of,
parse_coordinates).

Provenance: preprocessing/functions/io.py (read_edited_csv, load_file), moved here with the
logging going through the ``seegma.io.tables`` logger; anatomy.load_anat_table (its reading part,
as read_anat_table) and electrode_matching.regions_of / _coordinates (parse_coordinates), the naming
convention an argument (all by Flore Boscher).
"""
import logging
import os

import numpy as np
import pandas as pd

from ..naming import electrode_contacts

__all__ = ["read_edited_csv", "load_table", "read_anat_table", "ANAT_KINDS", "POSITION_COLUMNS",
           "position_column", "OLD_VERA_COLUMNS", "REGION_COLUMNS", "regions_of", "parse_coordinates"]

logger = logging.getLogger(__name__)


def read_edited_csv(path, **kwargs):
    """A .csv the USER edits (the preproc table, the electrode names table), read whatever Excel did
    to it.

    The pipeline writes every .csv with ',' and every .tsv with a tab. But saving a .csv from Excel in
    French or Spanish - where ',' is the decimal mark - rewrites it with ';', possibly in Windows' own
    encoding, and with a byte-order mark for "CSV UTF-8". So the separator is detected (sep=None) and
    the encoding tried in turn, rather than refusing a file the user only opened and saved.
    `kwargs` go to pandas.read_csv.

    >>> import tempfile, os
    >>> from seegma.io.tables import read_edited_csv
    >>> path = os.path.join(tempfile.mkdtemp(), "table.csv")
    >>> _ = open(path, "w", encoding="cp1252").write("CHU_ID;session;note\\nGRE_01;1;réveil\\n")
    >>> read_edited_csv(path).to_dict("records")
    [{'CHU_ID': 'GRE_01', 'session': 1, 'note': 'réveil'}]
    """
    try:
        return pd.read_csv(path, sep=None, engine='python', encoding='utf-8-sig', **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=None, engine='python', encoding='cp1252', **kwargs)


def load_table(filepath):
    """A behavioural or atlas table: a .tsv read with tabs, anything else with its delimiter detected.

    Raises FileNotFoundError when there is no such file, and ValueError (naming the file) when pandas
    cannot read it.
    """
    if not os.path.isfile(filepath):
        logger.error(f'File {filepath} does not exist or is not a file.')
        raise FileNotFoundError(f'File {filepath} does not exist or is not a file.')
    try:
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.tsv':
            table = pd.read_csv(filepath, sep='\t', header=0)
        else:
            # sep=None + engine='python' lets pandas auto-detect the delimiter
            table = pd.read_csv(filepath, sep=None, engine='python', header=0)
        logger.info(f'File {filepath} successfully loaded', extra={'to_console': False})
    except Exception as e:
        logger.error(f'Failed to load file {filepath}: {e}')
        raise ValueError(f'Failed to load file {filepath}: {e}') from e
    return table


ANAT_KINDS = ('monopolar', 'bipolar', 'all')


def _bipolar_rows(contacts):
    """Which rows of an anatomy table are IntrAnat's bipolar pairs (B01-B02, B'01-B'02), as a boolean
    Series - and the names that look like a pair without being one.

    The shape of a name is not enough: an electrode may carry a hyphen in its own name (VERA's
    'LTP-Occ1' is the first contact of the electrode LTP-Occ). A row is a pair only when its name
    holds ONE hyphen, between two contacts of the SAME electrode, both listed in the file as
    contacts themselves. Compared case-insensitively, the electrode being the name without its
    trailing number (seegma.naming.electrode_of) - no naming convention needed.

    >>> import pandas as pd
    >>> from seegma.io.tables import _bipolar_rows
    >>> contacts = pd.Series(['B01', 'B02', 'C1', 'B01-B02', 'B01-C1', 'LTP-Occ1', 'A1-A2-A3'])
    >>> pair, look_alike = _bipolar_rows(contacts)
    >>> list(contacts[pair]), look_alike
    (['B01-B02'], ['B01-C1', 'LTP-Occ1', 'A1-A2-A3'])
    """
    from ..naming import electrode_of
    names = {c.lower() for c in contacts}
    pair, look_alike = [], []
    for contact in contacts:
        halves = contact.lower().split('-')
        is_pair = len(halves) == 2 and all(h in names for h in halves) \
            and electrode_of(halves[0]) == electrode_of(halves[1]) != halves[0]
        pair.append(is_pair)
        if '-' in contact and not is_pair:
            look_alike.append(contact)
    return pd.Series(pair, index=contacts.index, dtype=bool), look_alike


# The columns of an anatomy file that hold the contact positions ('[x, y, z]', mm), named after
# their space: MNI a template (IntrAnat, seegma.localisation), MRI the patient's own T1, not
# normalised (create_anatomy_file_from_vera: VERA's .dat files). See position_column.
POSITION_COLUMNS = ('MNI', 'MRI')

# The header create_anatomy_file_from_vera.py wrote until 2026-10-23, its positions in the patient's
# T1 under 'MNI' (read_anat_table reads that column as MRI)
OLD_VERA_COLUMNS = ('Contact', 'MNI', 'ElectrodeName', 'ElectrodeLabel', 'MarsAtlasDescription', 'ROI')


def position_column(anat):
    """The column of the anatomy table that holds its contact positions: 'MNI' (a template) when it
    has one, else 'MRI' (the patient's own T1). The name is what tells step04 which space the
    positions are in (seegma.bids.check_positions_space). ValueError when it has neither.

    >>> import pandas as pd
    >>> from seegma.io.tables import position_column
    >>> position_column(pd.DataFrame(columns=['Contact', 'MRI', 'ROI']))
    'MRI'
    """
    column = next((c for c in POSITION_COLUMNS if c in anat.columns), None)
    if column is None:
        raise ValueError(f'The anatomy table has no column of contact positions ({" or ".join(POSITION_COLUMNS)}): '
                         f'columns found {list(anat.columns)}.')
    return column


def read_anat_table(anat_path, kind='monopolar'):
    """The anatomy file as a DataFrame with its columns named Contact / MNI or MRI, whatever its layout.

    Two layouts are in use, and knowing which one a file has is nobody's business but this function's:
      - the one create_anatomy_file_from_vera writes: a plain CSV, columns 'Contact' and 'MRI' (the
        positions in the patient's own T1: VERA's .dat files are not normalised);
      - the IntrAnat export: two preamble lines before the header, column 'contact'.
    Reading them in one place is what lets a subject's anatomy be used whichever tool produced it -
    before, the Micromed path could only read the second and the UAB path only the first.

    A file create_anatomy_file_from_vera wrote before it named its column MRI holds the same native
    positions under 'MNI': its column is read as MRI, and the log says so - read as MNI, step04 would
    publish them under the name of a template. Such a file is told by its header, the one the script
    always wrote, exactly (OLD_VERA_COLUMNS). Any other file is read as its column says: other tables
    with an ElectrodeName column hold either space under 'MNI' (the UAB tables of 2026, built from VERA
    or from the localisation, are native for three patients and template for the others), and the
    header cannot tell them apart, so the log asks to name the column MRI when it holds T1 positions.

    Contact names are stripped, and the rows without one dropped. Returns None when the file does
    not exist; raises when it exists but has no contact column. (The pipeline's load_anat_table then
    applies the electrode names validated in its names table.)

    An IntrAnat export lists, after the contacts, one row per pair of neighbouring contacts (B01-B02),
    about as many again. `kind` chooses the rows: 'monopolar' (the default) the contacts only, so
    that counting or iterating rows counts contacts; 'bipolar' the pairs only, with IntrAnat's own
    coordinates and labels for them; 'all' both. IntrAnat places a pair at the midpoint of its two
    contacts (checked to 0.001 mm over 1,177 pairs of six subjects), as seegma does for its bipolar
    channels, so its labels can be read rather than recomputed. A pair is told from a contact whose
    electrode has a hyphen in its name (VERA's 'LTP-Occ1') by its two halves being contacts of one
    electrode listed in the file (_bipolar_rows): read as a contact, a pair would be renamed by the
    naming convention to its first contact (B01-B02 -> b01 under 'grenoble') and give it its midpoint.

    >>> import os, tempfile
    >>> from seegma.io.tables import read_anat_table
    >>> folder = tempfile.mkdtemp()
    >>> plain, intranat = os.path.join(folder, 'plain.csv'), os.path.join(folder, 'intranat.csv')
    >>> _ = open(plain, 'w').write('Contact,MNI\\nA1,"[1, 2, 3]"\\n,\\n')
    >>> _ = open(intranat, 'w').write('preamble\\npreamble\\ncontact\\tMNI\\tDKT\\nop01\\t[1, 2, 3]\\tinsula\\n')
    >>> read_anat_table(plain).to_dict('records'), list(read_anat_table(intranat).columns)
    ([{'Contact': 'A1', 'MNI': '[1, 2, 3]'}], ['Contact', 'MNI', 'DKT'])
    >>> header = 'Contact,MNI,ElectrodeName,ElectrodeLabel,MarsAtlasDescription,ROI\\n'
    >>> _ = open(plain, 'w').write(header + 'LA1,"[-20, 20, 13]",9^LA1,Left-Amygdala,,amygdala\\n')
    >>> list(read_anat_table(plain).columns)[:2]
    ['Contact', 'MRI']
    >>> _ = open(intranat, 'a').write('op02\\t[1, 2, 5]\\tinsula\\nop01-op02\\t[1, 2, 4]\\tinsula\\n')
    >>> [list(read_anat_table(intranat, k)['Contact']) for k in ('monopolar', 'bipolar', 'all')]
    [['op01', 'op02'], ['op01-op02'], ['op01', 'op02', 'op01-op02']]
    """
    if kind not in ANAT_KINDS:
        raise ValueError(f'kind must be one of {ANAT_KINDS}, got {kind!r}')
    if not anat_path or not os.path.isfile(anat_path):
        logger.info(f'No anatomy file ({anat_path})')
        return None
    for header in (0, 2):
        for sep in (',', '\t'):
            try:
                df = pd.read_csv(anat_path, sep=sep, header=header)
            except Exception:
                continue
            names = {c.strip().lower(): c for c in df.columns}
            if 'contact' in names and len(df.columns) > 1:
                df = df.rename(columns={names['contact']: 'Contact'})
                df = df.rename(columns={names[c.lower()]: c for c in POSITION_COLUMNS if c.lower() in names})
                if 'MNI' in df and 'MRI' not in df and list(df.columns) == list(OLD_VERA_COLUMNS):
                    logger.warning(f'{anat_path} was written by create_anatomy_file_from_vera.py before it '
                                   f'named its column MRI: its MNI column holds positions in the '
                                   f"patient's own T1 (VERA's .dat files), read as MRI. Run the script "
                                   f'again to name the column in the file itself.')
                    df = df.rename(columns={'MNI': 'MRI'})
                elif 'MNI' in df and 'MRI' not in df and 'ElectrodeName' in df:
                    logger.warning(f'{anat_path}: its MNI column is read as positions in the MNI template. '
                                   f"If it holds positions in the patient's own T1 (some VERA tables do), "
                                   f'name the column MRI in the file.')
                # fillna BEFORE astype: pandas 3 keeps an empty cell missing (NaN) through astype(str),
                # and the row would escape the filter below
                df['Contact'] = df['Contact'].fillna('').astype(str).str.strip()
                df = df[df['Contact'].str.lower().ne('nan') & df['Contact'].ne('')]
                bipolar, look_alike = _bipolar_rows(df['Contact'])
                if look_alike:
                    logger.info(f'{len(look_alike)} name(s) with a hyphen read as contacts, not as '
                                f'bipolar pairs (not two contacts of one electrode listed in the '
                                f'file): {look_alike[:5]}{"..." if len(look_alike) > 5 else ""}')
                if kind != 'all':
                    df = df[bipolar if kind == 'bipolar' else ~bipolar]
                logger.info(f'{len(df)} {"rows" if kind == "all" else kind + " rows"} read from '
                            f'{anat_path} (header line {header + 1}, columns {list(df.columns)[:4]}'
                            f'{f"; {int(bipolar.sum())} bipolar rows left out" if kind == "monopolar" and bipolar.any() else ""})', extra={'to_console': False})
                return df.reset_index(drop=True)
    logger.error(f'No contact column found in {anat_path}')
    raise ValueError(f'No contact column found in the anatomy file {anat_path}: it must list the '
                     f'contacts under a column named Contact, with their coordinates under MNI (a '
                     f"template) or MRI (the patient's own T1).")


# The label shown next to each contact of the anatomy electrode: the first of these columns the
# anatomy file holds (the localisation writes DKT/Destrieux, VERA ROI/ElectrodeLabel, IntrAnat MarsAtlas)
REGION_COLUMNS = ('DKT', 'Destrieux', 'ROI', 'MarsAtlas', 'MarsAtlasDescription', 'ElectrodeLabel',
                  'ASEG', 'MNI-AAL3', 'GreyWhite')


def regions_of(anat, electrode, convention):
    """([(contact, region)], column) of an anatomy electrode, from the first of REGION_COLUMNS the
    table holds ('n/a' when it holds none). Contacts are named under `convention`
    (seegma.naming.electrode_contacts).

    >>> import pandas as pd
    >>> from seegma.io.tables import regions_of
    >>> anat = pd.DataFrame({'Contact': ['A2', 'A1', 'B1'], 'DKT': ['insula', None, 'cuneus']})
    >>> regions_of(anat, 'A', 'plain')
    ([('A1', 'n/a'), ('A2', 'insula')], 'DKT')
    """
    rows = electrode_contacts(anat, electrode, convention)
    column = next((c for c in REGION_COLUMNS if c in anat.columns), None)
    # fillna BEFORE astype: pandas 3 keeps a missing value missing (a float NaN) through astype(str)
    regions = rows[column].fillna('n/a').astype(str) if column else pd.Series(['n/a'] * len(rows),
                                                                             index=rows.index)
    return list(zip(rows['Contact'], regions)), column


def parse_coordinates(values):
    """(N, 3) array from '[x, y, z]' strings (the MNI column); NaN rows where a value cannot be read.

    >>> from seegma.io.tables import parse_coordinates
    >>> parse_coordinates(['[1, 2, 3]', 'n/a']).tolist()
    [[1.0, 2.0, 3.0], [nan, nan, nan]]
    """
    out = np.full((len(values), 3), np.nan)
    for i, value in enumerate(values):
        try:
            xyz = [float(v) for v in str(value).strip('[] ').split(',')]
        except ValueError:
            continue
        if len(xyz) == 3:
            out[i] = xyz
    return out
