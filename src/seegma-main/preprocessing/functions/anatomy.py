from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from seegma.io.tables import read_anat_table, parse_coordinates, position_column, POSITION_COLUMNS

__all__ = ['load_anat_table', 'without_hyphens', 'check_coordinates', 'load_segmentation_labels',
           'get_elec_coordinates']


def load_anat_table(log_path, anat_path):
    """The anatomy file (seegma.io.tables.read_anat_table: Contact / MNI or MRI columns, whatever its
    layout), its contacts named as the pipeline names them: without hyphens (without_hyphens).

    The anatomy's names are the pipeline's: step01 writes the recording electrodes validated under
    another name with the anatomy's (electrode_matching.anatomy_names), so every step finds each
    contact here as it is.

    The file is final when the pipeline reads it: one row per contact known for sure, each with its
    coordinates, MNI or MRI (check_coordinates). Any other column, such as the `kind` of the localisation, is
    not read.

    Returns None when the file does not exist; raises when it exists but has no contact column, or a
    contact without coordinates.
    """
    anat = read_anat_table(anat_path)
    if anat is None:
        return None
    check_coordinates(log_path, anat, anat_path)
    return without_hyphens(log_path, anat, anat_path)


def without_hyphens(log_path, anat, anat_path):
    """The anatomy table, the hyphens of its contact names removed: VERA's 'LTP-Occ1' is LTPOcc1.

    A channel named with a hyphen would be read as a bipolar pair by the montage of step05_B and by the
    analyses (seegma.stats.adjacency.parse_bipolar: LTP-Occ01-LTP-Occ02 does not parse), losing its
    position and its neighbours. The file itself is not modified. Two contacts that would end up with
    one name (LTP-Occ1 and LTPOcc1) stop the step.
    """
    if not anat['Contact'].str.contains('-').any():
        return anat
    logger = setup_logger('functions - load_anat_table', log_path)
    contacts = anat['Contact'].str.replace('-', '', regex=False)
    clashes = sorted(c for c, n in Counter(contacts.str.lower()).items() if n > 1)
    if clashes:
        logger.error(f'Contacts of {anat_path} named alike once their hyphens are removed: {clashes}')
        raise ValueError(f'Some contacts of the anatomy file {anat_path} have the same name once their '
                         f'hyphens are removed ({clashes}): the pipeline names its channels without '
                         f'hyphens, which a bipolar montage uses. Rename them in the anatomy file.')
    electrodes = sorted({re.sub(r'\d+$', '', c) for c in anat['Contact'] if '-' in c})
    logger.info(f'Anatomy electrodes named without their hyphens: '
                f'{ {e: e.replace("-", "") for e in electrodes} }')
    return anat.assign(Contact=contacts)


def check_coordinates(log_path, anat, anat_path):
    """Stop when a contact of the anatomy file has no coordinates ('[x, y, z]' in its MNI column, or
    MRI when they are in the patient's own T1: seegma.io.tables.position_column): the pipeline keeps
    exactly the contacts the file describes, and one without a position could not be placed in the
    BIDS dataset nor given a region."""
    logger = setup_logger('functions - check_coordinates', log_path)
    if not any(c in anat.columns for c in POSITION_COLUMNS):
        logger.error(f'No MNI or MRI column in {anat_path}')
        raise ValueError(f'The anatomy file {anat_path} has no MNI column (or MRI, for positions in the '
                         f"patient's own T1): every contact must have its coordinates there, as [x, y, z].")
    column = position_column(anat)
    missing = anat.loc[np.isnan(parse_coordinates(anat[column].tolist())).any(axis=1), 'Contact'].tolist()
    if missing:
        logger.error(f'{len(missing)} contact(s) without {column} coordinates in {anat_path}: {missing}')
        raise ValueError(f'{len(missing)} contact(s) of the anatomy file {anat_path} have no {column} '
                         f'coordinates (empty, or not [x, y, z]): {missing}. Fill in their coordinates, '
                         f'or delete their rows if these contacts are not to be kept.')


def _electrode_name_to_contact(electrode_name: str) -> str:
    """
    Convert a VERA ElectrodeName like '9^LA1' or 'l^ant^cg3' to a contact name:
    - drop the leading planning number ('9^'),
    - remove the '^' that separate the parts of the name itself, keeping all of them:
      '9^LA1' -> 'LA1', '1^LSPL3' -> 'LSPL3', 'l^amy1' -> 'lamy1', 'l^ant^cg3' -> 'lantcg3'.

    Keeping only the last part (what this did before) dropped the side and the region of the
    names UAB writes that way: 'l^amy1' became 'amy1', and 'l^ant^cg' and 'r^ant^cg' became the
    same electrode. This is the rule seegma.localisation.naming.rosa_shaft_name applies to the
    ROSA plan, so generate_anatomy_file.py and this script name the electrodes alike; the two must
    stay in step. It does not change the '<n>^<NAME>' names, which had no '^' left to remove.
    """
    if not isinstance(electrode_name, str):
        electrode_name = str(electrode_name)
    name = re.sub(r"[\^\s]", "", re.sub(r"^\d+\^", "", electrode_name.strip()))
    # the planning number also comes glued to the name, with no caret at all: VERA's electrode files
    # are '9^LA.dat' for one patient and '10pof.dat', '1LTP-Occ.dat' for the next. A leading number
    # is dropped only when a LETTER follows, so a lead whose whole name is a number keeps it.
    return re.sub(r"^\d+(?=[A-Za-z])", "", name)


def load_segmentation_labels(log_path: str, seg_path: str,
                             name_columns=('ElectrodeName', 'Electrode_Name'),
                             label_columns=('ElectrodeLabel', 'Electrode_Label')) -> pd.DataFrame:
    """
    Load segmentation labels and normalize column names to:
      - 'Contact'
      - 'ElectrodeName'
      - 'ElectrodeLabel'
    The Excel file may use slightly different column names; we try several.

    Args:
        log_path (str): Path to log file
        seg_path (str): Path to Excel fil containing segmentation labels
                        This file must contain at least 2 columns amongst which:
                       - ElectrodeName (or something close like "electrode_name")
                       - ElectrodeLabel (ou something close like "electrode_label")
        name_columns, label_columns: the column names accepted for each, first match wins
                       (case-insensitive). They used to be cfg.seg_elec_name / cfg.seg_elec_label;
                       the defaults are the values those fields had.

    Returns:
        pd.DataFrame: DataFrame with normalized columns:
            - 'Contact' (str): Contact extracted from ElectrodeName.
            - 'ElectrodeName' (str): cleaned electrode name
            - 'ElectrodeLabel' (str): cleaned electrode label

    Raises:
        KeyError: If columns required in the Excel file are not found 
        FileNotFoundError: if Excel file is not found
    """
    
    logger = setup_logger('functions - load_segmentation_labels', log_path)
    logger.info(f"Loading segmentation labels: {seg_path}")
    try:
        df = pd.read_excel(seg_path)
        logger.info(f'Excel file {seg_path} loaded successfully')
    except Exception as e:
        logger.error(f'Failed to read {seg_path}: {e}', exc_info=True)
        raise  
    col_map = {c.lower(): c for c in df.columns}
    logger.info(f'Found columns {col_map.values()}', extra={'to_console': False})

    def pick_column(candidates: List[str], what: str) -> str:
        for name in candidates:
            key = name.lower()
            if key in col_map:
                return col_map[key]
        logger.error(f"Could not find a column for {what}. Available columns: {list(df.columns)}")
        raise KeyError(f"Could not find a column for {what}. Available columns: {list(df.columns)}")

    ename_col = pick_column(name_columns, 'ElectrodeName')     # raises if none is found
    elabel_col = pick_column(label_columns, 'ElectrodeLabel')
    base_cols = [ename_col, elabel_col]
    seg_df = df[base_cols].rename(columns={ename_col: "ElectrodeName", elabel_col: "ElectrodeLabel"})
    logger.info(f'Electrodes names: {seg_df["ElectrodeName"]}')
    logger.info(f'Number of contacts: {len(seg_df["ElectrodeName"])}')
    idx_nans = np.where(seg_df["ElectrodeName"].isna())[0]
    if len(idx_nans):   # not `if idx_nans`: ambiguous, hence an error, as soon as there are two
        logger.info(f'Found {len(idx_nans)} NaNs in electrodes names')
        logger.info('Removing lines with NaNs')
        seg_df = seg_df.dropna(subset=["ElectrodeName"])
        logger.info(f'Final number of contacts: {len(seg_df)}')
    logger.info('Renaming electrodes to...')
    seg_df["Contact"] = seg_df["ElectrodeName"].apply(_electrode_name_to_contact)
    logger.info(f'{seg_df["Contact"]}')
    seg_df["ElectrodeName"] = seg_df["ElectrodeName"].astype(str).str.strip()
    seg_df["Contact"] = seg_df["Contact"].astype(str).str.strip()
    seg_df["ElectrodeLabel"] = seg_df["ElectrodeLabel"].astype(str).str.strip()
    
    return seg_df


def get_elec_coordinates(log_path: str, elec_path: str) -> Dict[str, Tuple[float, float, float]]:
    """
    Parse all VERA electrode .dat files in a directory and extract their coordinates, in the
    patient's own T1 (scanner mm): VERA's .dat files are not normalised to a template. The column
    is named MRI for that reason (seegma.io.tables.POSITION_COLUMNS).
    
    Each .dat file is expected to contain lines of 3D coordinates (x, y, z),
    followed by an "info" line marking the end of the data. 
    The electrode name is constructed as "{base}{idx}", where:
    - base: filename without extension (e.g., "9^LA" for "9^LA.dat")
    - idx: line index (1-based) in the file.

    Args:
        log_path (str): Path to the log file for logging messages.
        elec_path (str): Directory containing the .dat file for each electrode.

    Returns:
        Dict[str, Tuple[float, float, float]]:
            A DataFrame with columns ElectrodeName (e.g., '9^LA1') and MRI, its coordinates [x, y, z].

    Raises:
        ValueError: If a file cannot be parsed or contains invalid data.
        FileNotFoundError: If `elec_path` does not exist or is not a directory.
        
    """
    logger = setup_logger('functions - get_elec_coordinates', log_path)
    if not os.path.isdir(elec_path):
        logger.error(f"Electrodes folder not found: {elec_path}")
        raise FileNotFoundError(f"Directory not found: {elec_path}")
    
    logger.info(f"Parsing electrode .dat files in: {elec_path}")
    dat_files = [f for f in os.listdir(elec_path) if f.lower().endswith('.dat')] # Select .dat files
    logger.info(f'Found {len(dat_files)} .dat files')
    if not dat_files:
        logger.error(f'No .dat files found in directory: {elec_path}')
        raise FileNotFoundError(f'No .dat files found in directory: {elec_path}')
    mri_coord = []
    for file in sorted(dat_files):
        logger.info(f'Processing file: {file}', extra={'to_console': False})
        base = os.path.splitext(file)[0]  # e.g. '9^LA'
        path = os.path.join(elec_path, file)
        try:
            with open(path, "r") as f:
                idx = 0
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if line.lower().startswith("info"):
                        break # Stop at line 'info'
                    # A contact is named by its line: a line skipped would give the next contacts the
                    # names of the previous ones, and their positions to the wrong contacts
                    parts = line.split()
                    try:
                        x, y, z = map(float, parts[:3])
                    except ValueError:      # fewer than 3 fields, or one that is not a number
                        raise ValueError(f'{base}{idx+1}: expected 3 coordinates, got {line!r}') from None
                    logger.info(f'{base}{idx+1}: successfully read coordinates (x, y, z) = ({x},{y},{z})', extra={'to_console': False})
                    idx += 1
                    ename = f"{base}{idx}"  # e.g. '9^LA1'
                    mri_coord.append({'ElectrodeName': ename, 'MRI': [x, y, z]})

            logger.info(f"Parsed {file}: {idx} contacts", extra={'to_console': False})
            
        except Exception as e:
            logger.error(f'Failed to parse {path}: {e}', exc_info=True)
            raise ValueError(f'Failed to parse {path}: {e}') from e
        
    logger.info(f"Total electrode contacts with MRI coords: {len(mri_coord)}")
    anat = pd.DataFrame(mri_coord, columns=['ElectrodeName', 'MRI'])
    
    return anat
