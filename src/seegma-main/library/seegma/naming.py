"""
How a channel is NAMED, which electrode it belongs to, and whether a recording and an anatomy file
name the same electrodes.

Channel names come from the acquisition software ("o'1-G2", 'PUL6'), contact names from the
implantation plan or the localisation ('op01', 'PUL06'): before the two can be compared, both are
normalised by ONE rule, chosen by a naming convention (NAMING_CONVENTIONS):

    normalise_channel_name    the name a contact is known by once prepared (o'1-G2 -> op01)
    strip_reference           the name of a channel that is not a contact (MG-G2 -> MG)
    rename_channels           those names given to the channels of a recording before it is written
    electrode_key / electrodes_of   (electrode, contact number), and the contacts of each electrode
    split_hundreds / split_leads    several leads written under one prefix (L101-L115, L201-L215),
                                    one electrode per lead (L1xx, L2xx)
    check_anat_matches_recording    do the two files describe the same electrodes? Stops when too
                                    many electrodes of the anatomy are missing from the recording
    name_similarity / propose_matches   electrodes left unmatched, paired by the likeness of their
                                    names (abbreviations expanded) and their numbers of contacts
    pair_by_position                the same, from the positions of their contacts, when a table
                                    named like the recording has them (VERA's, against the localisation)

The convention is always an argument: 'grenoble' for the Micromed montage names of Grenoble, 'plain'
for names that are already clean. Not to be confused with seegma.localisation.naming, which names
the shafts DETECTED on a CT after a reference table.

Provenance: preprocessing/functions/naming.py, plus the name helpers of channels.py (_name_forms,
_contact_forms, _matches, now public as name_forms, contact_forms, matches_declaration),
cleaning.rename_channels, the recording/anatomy check of anatomy.py (check_anat_matches_recording
with _report_contacts) and the name matching of
electrode_matching.py (expansions, name_similarity, propose_matches, electrode_contacts) - all by
Flore Boscher. What changed on the way: the convention, which every function read from
cfg.channel_naming, is an argument; log_path arguments are gone (the ``seegma.naming`` logger);
_electrode_of is public as electrode_of; check_anat_matches_recording takes the path of the electrode
names table (`names_table`) instead of deriving it from the anatomy path, and its tolerance as
`max_missing`. What stayed in the pipeline: the decisions table, its window and check_anatomy_names
(which drives them), and the reading of the anatomy file.
"""
import logging
import re
from collections import Counter
from difflib import SequenceMatcher
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = ["NAMING_CONVENTIONS", "SCALP_TYPES", "INTRACRANIAL_TYPES", "CONTACT_TYPES", "strip_reference",
           "normalise_channel_name", "name_forms", "contact_forms", "matches_declaration",
           "rename_channels", "electrode_of", "electrode_key", "electrodes_of", "split_hundreds",
           "split_leads", "split_electrode_name", "electrode_contacts", "ANAT_MISMATCH_LIMIT",
           "check_anat_matches_recording", "ABBREVIATIONS",
           "expansions", "name_similarity", "propose_matches", "POSITION_MAX_MM", "POSITION_MIN_SHARE",
           "PositionPair", "pair_by_position"]

logger = logging.getLogger(__name__)

# The channel naming conventions normalise_channel_name knows
NAMING_CONVENTIONS = ('grenoble', 'plain')

# Channel types worn on the scalp: one electrode = one channel. The intracranial types are the ones
# where many contacts share a shaft, and are grouped by shaft (see electrode_of).
SCALP_TYPES = ('eeg', 'eog', 'emg', 'ecg')
INTRACRANIAL_TYPES = ('seeg', 'ecog', 'dbs')
# The intracranial contacts the pipeline judges in step03 and references in step05_B: the sEEG, and the
# ECoG grids and strips (the electrodes of cfg.ecog_electrodes)
CONTACT_TYPES = ('seeg', 'ecog')

_WILDCARDS = '*?['


# ======================================================================
# Normalisation
# ======================================================================

def _pad_contact(name):
    """Zero-pad a single trailing 1-9 in a channel/contact name (e.g. PUL6 -> PUL06, LA1 -> LA01)."""
    return re.sub(r'(?<!\d)([1-9])$', r'0\1', str(name))


def strip_reference(name, convention):
    """The name a channel that is NOT a contact is known by once prepared: the reference the
    amplifier appends cut off, and nothing else - no contact number added, the case kept.

    In the pipeline these are the channels cfg.dict_chans and cfg.stim_chans declare (scalp eeg,
    eog, ecg, emg, markers...): they are not contacts, so the contact rule of normalise_channel_name
    has nothing to do with them - it would read 'MG' as an electrode M and give it a contact number
    (m0g), and pad a plain 'ECG1' into 'ECG01'.

    'grenoble' : everything from the first '-' cut off (MG-G2 -> MG, MKR1+-MKR1- -> MKR1+).
    'plain'    : the name as it is.

    >>> from seegma.naming import strip_reference
    >>> strip_reference('MG-G2', 'grenoble'), strip_reference('eogD-G2', 'grenoble'), strip_reference('ECG1', 'plain')
    ('MG', 'eogD', 'ECG1')
    """
    raw_name = str(name).strip()
    if convention == 'plain':
        return raw_name
    if convention != 'grenoble':
        raise ValueError(f'Unknown channel naming convention {convention!r}: expected one of '
                         f'{NAMING_CONVENTIONS}')
    return raw_name.split('-')[0].strip() or raw_name


def normalise_channel_name(name, convention):
    """The name a CONTACT is known by once prepared, for either naming convention.

    Extracted so that step01 - which compares the channel names of the SOURCE file with the contacts
    of the anatomy file to decide what to keep, then renames them - applies exactly the same rule as
    the reading of the anatomy file. Two names that must match are therefore normalised by one piece
    of code. A channel that is not a contact is named by strip_reference instead.

    'grenoble' : the montage names of the Grenoble recordings (Micromed). The reference appended by
                 the amplifier is cut off, the apostrophe of a prime electrode becomes a 'p', and the
                 contact number is zero-padded (o'1-G2 -> op01). The padding is decided from the
                 LENGTH of the name, case by case, so this rule only holds for names shaped like the
                 Grenoble ones. Returns None for the '.....' placeholder some recordings carry.
    'plain'    : the name is already clean, only the contact number is padded (PUL6 -> PUL06).

    Recordings named another way need a convention of their own: add a branch here and its name to
    NAMING_CONVENTIONS.

    >>> from seegma.naming import normalise_channel_name
    >>> normalise_channel_name("o'1-G2", 'grenoble'), normalise_channel_name('PUL6', 'plain')
    ('op01', 'PUL06')
    """
    raw_name = str(name).strip()
    if convention == 'plain':
        return _pad_contact(raw_name)
    if convention != 'grenoble':
        raise ValueError(f'Unknown channel naming convention {convention!r}: expected one of '
                         f'{NAMING_CONVENTIONS}')
    temp_ch = raw_name.lower().split('-')[0].replace("'", 'p')
    if temp_ch.endswith('z'):          # scalp EEG (fz, cz, pz)
        return temp_ch
    if temp_ch == '.....':             # placeholder seen on some recordings: to be dropped
        return None
    if len(temp_ch) <= 4 and not temp_ch[-1:].isdigit() and not (
            len(temp_ch) == 4 and ('ecg' in temp_ch or 'eog' in temp_ch)):
        # No contact number (MG-G2 -> mg): not a contact, and padding would invent one (m0g), which
        # a second pass would pad again (m00g). The name is left to the caller, as an irregular one.
        raise ValueError(f'Channel name with no contact number: {name}')
    if len(temp_ch) == 2:
        return temp_ch[0] + '0' + temp_ch[1]
    if len(temp_ch) == 3:
        return temp_ch if temp_ch[1:].isdigit() else temp_ch[0:2] + '0' + temp_ch[2:]
    if len(temp_ch) == 4:
        if 'ecg' in temp_ch or 'eog' in temp_ch or temp_ch[2:].isdigit():
            return temp_ch
        return temp_ch[0:3] + '0' + temp_ch[3:]
    if len(temp_ch) == 5:              # etp10, mkr1+, delg1
        return temp_ch
    raise ValueError(f'Irregular channel name: {name}')


def name_forms(name, convention):
    """The spellings a channel can be declared under: the one in the file, the one without its
    reference (strip_reference: the name of a declared channel in the EDF copy), and the normalised
    one (the name of a contact).

    Returns (set of lower-cased spellings, normalised name or None).

    >>> from seegma.naming import name_forms
    >>> sorted(name_forms("o'1-G2", 'grenoble')[0])
    ["o'1", "o'1-g2", 'op01']
    """
    forms = {str(name).strip().lower(), strip_reference(name, convention).lower()}
    try:
        normalised = normalise_channel_name(name, convention)
    except ValueError:          # an irregular name the convention cannot normalise: not a contact
        normalised = None
    if normalised:
        forms.add(str(normalised).strip().lower())
    return forms, normalised


def contact_forms(contacts, convention):
    """The contact names of the anatomy file, normalised the way the channel names are.

    >>> from seegma.naming import contact_forms
    >>> sorted(contact_forms(["A'1", "OF12", "B3"], "grenoble"))       # a set: as the channel names of the recording are normalised
    ['ap01', 'b03', 'of12']
    """
    forms = set()
    for contact in contacts:
        try:
            normalised = normalise_channel_name(contact, convention)
        except ValueError:
            normalised = None
        forms.add(str(normalised if normalised else contact).strip().lower())
    return forms


def matches_declaration(declaration, forms):
    """Does any spelling of a channel answer to this declaration? Case-insensitive, always.

    A declaration holding none of * ? [ is an EXACT name; one holding any of them is a pattern
    (fnmatch). `forms` are the lower-cased spellings of the channel (name_forms).

    fnmatchcase is used rather than fnmatch because fnmatch folds case ACCORDING TO THE OS: the
    same declaration would match on Windows and not on Linux. Lowering both sides is deterministic.

    >>> from seegma.naming import matches_declaration
    >>> matches_declaration('DEL*', {'delt1-g2', 'delg1'}), matches_declaration('FZ', {'cz'})
    (True, False)
    """
    pattern = declaration.lower()
    if any(w in declaration for w in _WILDCARDS):
        return any(fnmatchcase(form, pattern) for form in forms)
    return pattern in forms


def rename_channels(source, convention, declared=(), renames=None):
    """Give the channels of a recording opened by seegma.io.export.open_recording their final
    names, which the pipeline's EDF copy is then written with. Returns the same dict, its 'ch_names'
    replaced.

    The contacts are normalised (normalise_channel_name under `convention`: o'1-G2 -> op01,
    PUL6 -> PUL06). The channels of `declared` - those that are not contacts (in the pipeline, the
    ones cfg.dict_chans and cfg.stim_chans declare) - only lose their reference (strip_reference:
    MG-G2 -> MG, ECG1 stays ECG1). `renames` ({channel: name}) names a contact otherwise before it is
    normalised: in the pipeline, an electrode the recording spells otherwise than the anatomy file,
    written under the anatomy's name (LTP3 -> LTPOcc3 -> LTPOcc03).

    Done once, here, so that every later step reads the names it uses: the bad channels, the events
    and the BIDS dataset all name a channel the way the copy does, and step04 can hand the copy to
    mne-bids as it is. Only the NAMES change: the channels are still read by their index.

    A name the convention cannot normalise is kept as it is, and so is one it leaves unchanged. Two
    channels ending up with the same name stop the step: the copy would no longer tell them apart.

    >>> from seegma.naming import rename_channels
    >>> rename_channels({'ch_names': ["o'1-G2", "o'2-G2", 'ECG1-G2', 'MG-G2']}, 'grenoble',
    ...                 declared=['ECG1-G2', 'MG-G2'])['ch_names']
    ['op01', 'op02', 'ECG1', 'MG']
    """
    declared, renames = set(declared), renames or {}
    new_names = []
    for ch in source['ch_names']:
        if ch in declared:
            new_names.append(strip_reference(ch, convention))
            continue
        name = renames.get(ch, ch)
        try:
            new = normalise_channel_name(name, convention)
        except ValueError:
            new = None
        if not new:
            logger.warning(f'{name} cannot be normalised (naming convention {convention!r}): '
                           f'kept as it is')
            new = name
        new_names.append(str(new))
    counts = Counter(new_names)
    clashes = {name: [ch for ch, new in zip(source['ch_names'], new_names) if new == name]
               for name, n in counts.items() if n > 1}
    if clashes:
        logger.error(f'Several channels get the same name: {clashes}')
        raise ValueError(f'Several channels would be written under the same name in the EDF copy: '
                         f'{clashes}. Check the naming convention, or the channels kept '
                         f'(in the pipeline, cfg.channel_naming and cfg.dict_chans).')
    renamed = {ch: new for ch, new in zip(source['ch_names'], new_names) if ch != new}
    # one line per channel, in the log file only: a few hundred of them would bury the console
    for ch, new in renamed.items():
        logger.info(f'{ch} -> {new}', extra={'to_console': False})
    logger.info(f'{len(renamed)} channels renamed for the EDF copy (one line each in the log)')
    source['ch_names'] = new_names
    return source

# ======================================================================
# Electrodes
# ======================================================================

def electrode_of(ch_name, ch_type='seeg'):
    """The electrode a channel belongs to, as the PSD figure groups and colours them.

    An INTRACRANIAL contact is named after its shaft plus its number along it, so the shaft is the
    name without that trailing number: op01 -> op, A12 -> A, PUL06 -> PUL. All the contacts of one
    electrode then share a colour, and a trace that stands out is read as 'this electrode'.

    A SCALP channel (eeg/eog/emg/ecg) IS its own electrode - F04 and F08 are two different sites, not
    two contacts of one shaft - so its name is kept whole. Without this they would be lumped into a
    single 'F' group, and the legend would name almost none of them.

    >>> from seegma.naming import electrode_of
    >>> electrode_of('op01'), electrode_of('PUL06'), electrode_of('F04', 'eeg')
    ('op', 'PUL', 'F04')
    """
    # stripped on both ends AND after the number is removed: a recording sometimes carries a space in
    # a channel name ('AIN-GP ', 'AIN-GP 1'), which would otherwise split one electrode into two -
    # two legend entries and two colours on the PSD, two names in the anatomy check.
    name = str(ch_name).strip()
    if ch_type in SCALP_TYPES:
        return name
    return re.sub(r'\d+$', '', name).strip() or name


def electrode_key(name, convention):
    """(electrode, contact number) of a contact, as the recording and the anatomy file are compared.

    Both sides are normalised by the SAME rule before being compared - the recording writes a name as
    the amplifier does ("o'1-G2"), the anatomy as the implantation plan does ('op01') - then
    upper-cased: 'o'1-G2' -> ('OP', 1), 'LAI03' -> ('LAI', 3). A name the convention cannot normalise is
    compared as it is. Returns None for an empty name or the '.....' placeholder; the number is None
    when the name carries none.

    >>> from seegma.naming import electrode_key
    >>> electrode_key("o'1-G2", 'grenoble'), electrode_key('LAI03', 'plain')
    (('OP', 1), ('LAI', 3))
    """
    name = str(name).strip()
    if not name:
        return None
    try:
        normalised = normalise_channel_name(name, convention)
    except ValueError:
        normalised = name
    if not normalised:
        return None
    normalised = str(normalised).strip().upper()
    number = re.search(r'(\d+)$', normalised)
    return electrode_of(normalised), int(number.group(1)) if number else None


def electrodes_of(names, convention):
    """{electrode: sorted contact numbers} of a list of contact / channel names (see electrode_key).

    >>> from seegma.naming import electrodes_of
    >>> electrodes_of(['A1', 'A2', 'A10', 'B3', 'TRIG'], 'plain')
    {'A': [1, 2, 10], 'B': [3], 'TRIG': []}
    """
    electrodes = {}
    for name in names:
        key = electrode_key(name, convention)
        if key is None:
            continue
        numbers = electrodes.setdefault(key[0], set())
        if key[1] is not None:
            numbers.add(key[1])
    return {electrode: sorted(numbers) for electrode, numbers in electrodes.items()}


def split_hundreds(numbers):
    """{lead: [contact numbers]} when the contact numbers of ONE anatomy electrode encode several
    leads by their hundreds (L101-L115, L201-L215: lead 1 contacts 1-15, lead 2 contacts 1-15),
    None otherwise.

    Some IntrAnat exports write several leads under one prefix this way, while the recording names
    them apart (l1_1 ... l4_12). The pattern is recognised, never applied on a guess: each lead is an
    electrode of its own, named `<electrode><lead>xx` (split_electrode_name, split_leads), and is
    proposed for the recording electrode of that prefix and lead (propose_matches: L1xx for l1_),
    to be validated in the electrode names table. Every number must be above 100 and none a multiple
    of 100.

    >>> from seegma.naming import split_hundreds
    >>> split_hundreds([101, 102, 103, 201, 202, 203])
    {1: [1, 2, 3], 2: [1, 2, 3]}
    >>> split_hundreds([1, 2, 3, 10]) is None, split_hundreds([101, 200]) is None
    (True, True)
    """
    numbers = list(numbers)
    if not numbers or any(n <= 100 or n % 100 == 0 for n in numbers):
        return None
    leads = {}
    for n in sorted(numbers):
        leads.setdefault(n // 100, []).append(n % 100)
    return leads


_SPLIT_NAME = re.compile(r'^(.*?)(\d+)xx$', re.IGNORECASE)


def split_electrode_name(electrode, lead=None):
    """The anatomy name of one lead of an electrode split by hundreds (split_hundreds), or, given
    such a name, (electrode, lead); None when it is not one.

    >>> from seegma.naming import split_electrode_name
    >>> split_electrode_name('L', 1), split_electrode_name('L1xx'), split_electrode_name('LAI')
    ('L1xx', ('L', 1), None)
    """
    if lead is not None:
        return f'{electrode}{int(lead)}xx'
    match = _SPLIT_NAME.match(str(electrode).strip())
    return (match.group(1), int(match.group(2))) if match and match.group(1) else None


def split_leads(anat_electrodes, rec_electrodes=()):
    """The electrodes of the anatomy file, those absent from the recording whose contact numbers
    encode several leads (split_hundreds) replaced by one electrode per lead, named
    split_electrode_name: {'L': [101, 102, 201, 202]} -> {'L1xx': [1, 2], 'L2xx': [1, 2]}. An
    electrode the recording names as the anatomy does is left whole.

    >>> from seegma.naming import split_leads
    >>> split_leads({'L': [101, 102, 201, 202], 'A': [1, 2]}, {'L1_': [1, 2], 'A': [1, 2]})
    {'L1xx': [1, 2], 'L2xx': [1, 2], 'A': [1, 2]}
    """
    out = {}
    for electrode, numbers in anat_electrodes.items():
        leads = None if electrode in rec_electrodes else split_hundreds(numbers)
        if leads:
            out.update({split_electrode_name(electrode, lead): n for lead, n in leads.items()})
        else:
            out[electrode] = numbers
    return out


def electrode_contacts(anat, electrode, convention):
    """The rows of the anatomy table (a Contact column) belonging to one electrode, in contact order.
    A lead of an electrode split by hundreds (split_leads: 'L1xx') holds the contacts L101..L199.

    >>> import pandas as pd
    >>> from seegma.naming import electrode_contacts
    >>> anat = pd.DataFrame({'Contact': ['A10', 'B1', 'A2', 'A1', 'L102', 'L201', 'L101']})
    >>> list(electrode_contacts(anat, 'A', 'plain')['Contact'])
    ['A1', 'A2', 'A10']
    >>> list(electrode_contacts(anat, 'L1xx', 'plain')['Contact'])
    ['L101', 'L102']
    """
    keys = [electrode_key(c, convention) for c in anat['Contact']]
    rows = [(k[1] if k[1] is not None else 0, i) for i, k in enumerate(keys) if k and k[0] == electrode]
    split = split_electrode_name(electrode)
    if not rows and split:
        prefix, lead = split[0].upper(), split[1]
        rows = [(k[1], i) for i, k in enumerate(keys)
                if k and k[0] == prefix and k[1] is not None and k[1] // 100 == lead]
    return anat.iloc[[i for _, i in sorted(rows)]]

# ======================================================================
# Do the recording and the anatomy file describe the same electrodes?
# ======================================================================

# Share of the ELECTRODES OF THE ANATOMY FILE that may be missing from the recording before the two
# are considered not to describe the same implantation. A few unmatched electrodes happen (one not
# recorded, one named differently); most of them unmatched means the two files name the same
# electrodes differently - or belong to different subjects - and going on would attach the wrong
# anatomy to a contact, which is worse than stopping. Counted on the anatomy side, because the
# recording side also holds the filler channels of the amplifier (C1..C256, DC...), which are not
# electrodes and must not weigh in the decision.
ANAT_MISMATCH_LIMIT = 0.2


def _report_contacts(matched, rec_contacts, anat_contacts):
    """Contact by contact, for the electrodes both files have: how many are in both, recorded with
    no anatomy, described but not recorded.

    The electrode counts above say whether the two files describe the same implantation; these say
    how much of it lines up. A contact RECORDED WITH NO ANATOMY is dropped by the pipeline
    (channels.classify_channels): the anatomy file is final, and that contact would have no
    coordinates and no region. A contact of the anatomy that is not recorded is normal - the
    outermost ones sit in the anchor bolt and are often not plugged in.
    """
    lines, both, rec_only, anat_only = [], 0, 0, 0
    for electrode in matched:
        in_rec, in_anat = set(rec_contacts[electrode]), set(anat_contacts[electrode])
        shared, extra, missing = in_rec & in_anat, in_rec - in_anat, in_anat - in_rec
        both, rec_only, anat_only = both + len(shared), rec_only + len(extra), anat_only + len(missing)
        if extra or missing:
            lines.append(f'    {electrode:<12} {len(shared):>3} in both'
                         + (f', {len(extra)} recorded with no anatomy {sorted(extra)}' if extra else '')
                         + (f', {len(missing)} in the anatomy only {sorted(missing)}' if missing else ''))
    logger.info(f'Contacts of those electrodes: {both} in both, {rec_only} recorded with no anatomy, '
                f'{anat_only} in the anatomy but not recorded')
    if lines:
        logger.info('Electrodes whose contacts do not line up:\n' + '\n'.join(lines))
    return dict(both=both, recording_only=rec_only, anatomy_only=anat_only)


def check_anat_matches_recording(ch_names, anat_contacts, convention, names_table=None,
                                 max_missing=ANAT_MISMATCH_LIMIT):
    """Check that the anatomy file describes the electrodes the recording actually holds.

    The two files are written by different tools - the anatomy from the ROSA/VERA implantation plan,
    the channel names by the acquisition software - and nothing forces them to spell an electrode the
    same way. When they disagree, every contact of the electrodes concerned silently loses its
    coordinates and its ROI (and, where the anatomy decides which channels to keep, is dropped).
    So they are matched BY NAME here (electrodes_of, both sides normalised under `convention`), and
    what does not match is named in the log.

    `ch_names` are the channels of the recording the anatomy is supposed to describe (the scalp and
    stimulus channels are legitimately absent from an anatomy file). `anat_contacts` is the Contact
    column of that file; `names_table`, when given, is the electrode names table the error points to.

    Returns (matched, only_in_recording, only_in_anat), three sorted lists of ELECTRODE names.
    Raises ValueError when more than `max_missing` (ANAT_MISMATCH_LIMIT) of the ANATOMY FILE's electrodes are absent
    from the recording. The electrodes found only in the recording are reported, not counted: they are
    as often the filler channels of the amplifier as misspelled electrodes - and a misspelled electrode
    is also missing on the anatomy side, where it counts.

    >>> from seegma.naming import check_anat_matches_recording
    >>> check_anat_matches_recording(['A1', 'A2', 'B1', 'C1'], ['A1', 'A2', 'B1', 'B2'], 'plain')
    (['A', 'B'], ['C'], [])
    >>> check_anat_matches_recording(['A1'], ['A1', 'B1', 'D1'], 'plain')  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: 2 of the 3 electrodes of the anatomy file are absent from the recording: ['B', 'D']...
    """
    rec_contacts, anat_contacts_of = electrodes_of(ch_names, convention), electrodes_of(anat_contacts, convention)
    rec, anat = set(rec_contacts), set(anat_contacts_of)
    matched = sorted(rec & anat)
    only_rec, only_anat = sorted(rec - anat), sorted(anat - rec)
    logger.info(f'{len(matched)} of the {len(anat)} electrodes of the anatomy file are in the '
                f'recording: {matched}')
    _report_contacts(matched, rec_contacts, anat_contacts_of)
    if only_rec:
        logger.warning(f'{len(only_rec)} recorded electrode(s) not in the anatomy file: {only_rec}. '
                       f'Expected for amplifier filler channels; an implanted electrode here would get '
                       f'no coordinates and no region.')
    if not only_anat:
        return matched, only_rec, only_anat

    share = len(only_anat) / len(anat) if anat else 1.0
    message = (f'{len(only_anat)} of the {len(anat)} electrodes of the anatomy file are absent from the '
               f'recording: {only_anat}. The two files name these electrodes differently, the recording '
               f'does not hold them, or the two files do not describe the same implantation.')
    if share > max_missing:
        logger.error(message)
        table = f' ({names_table})' if names_table else ''
        raise ValueError(
            message + f' That is {share:.0%} of them, over the {max_missing:.0%} allowed. If they are '
            f'named differently, validate the matches the pipeline proposes (propose_matches) in the '
            f'electrode names table{table}.')
    logger.warning(message)
    return matched, only_rec, only_anat

# ======================================================================
# Electrodes spelled differently: proposals
# ======================================================================

# Below this likeness of the two names (0 to 1, abbreviations expanded), a pair is not proposed:
# 'LACG'/'lantcg' and 'LBT'/'lbasaltemp' are 1.00, 'LAIN'/'LAI' 0.86, 'LPMCG'/'lmidcg' 0.75,
# 'LAH'/'lmidhc' 0.67, two unrelated names of a montage rarely reach 0.5.
MIN_NAME_SIMILARITY = 0.5

# Two electrodes whose numbers of contacts differ by more than this ratio (smaller / larger) are not
# the same electrode. It keeps the filler channels of an amplifier (C1..C256) away from any proposal,
# while allowing a recording that leaves a few contacts of an electrode unrecorded.
MIN_CONTACTS_RATIO = 0.5

# What the letters of a recording name stand for, and how the implantation plan spells the same
# thing: the recording abbreviates ('LACG'), the plan nearly spells out ('lantcg'), and comparing
# the two as strings pairs an amygdala lead with a cingulate one as readily as with the right lead.
# Each code maps to the plan's word(s); a code with two readings ('a' = anterior or amygdala) is
# tried both ways and the best reading wins. `library/seegma/localisation/electrode_abbreviations.md`
# is the same table, written out.
ABBREVIATIONS = {
    'l': ('l',), 'r': ('r',),                                        # side
    'a': ('ant', 'amy'), 'm': ('mid',), 'p': ('post',),              # position along the structure
    's': ('sup',), 'i': ('inf',), 'b': ('bas',),
    'amy': ('amy',), 'am': ('amy',),                                 # structures
    'h': ('hc', 'hip'), 'hc': ('hc', 'hip'), 'hip': ('hip', 'hc'),
    'cg': ('cg', 'cing'), 'cing': ('cing', 'cg'),
    'in': ('ins',), 'ins': ('ins',),
    'of': ('ofc', 'of'), 'ofc': ('ofc',),
    'bt': ('basaltemp', 'bt'), 'tb': ('basaltemp',), 'tp': ('temppole', 'tp'),
    'sma': ('sma',), 'prcg': ('precg',), 'pocg': ('postcg',),
}
_LONGEST_CODE = max(len(code) for code in ABBREVIATIONS)


@lru_cache(maxsize=4096)
def expansions(name, limit=64):
    """The name as it is, plus every way of reading it as abbreviations: 'LACG' -> 'lantcg', and
    'LA' -> 'lant' and 'lamy', since 'a' has two readings. Letters the table does not know stop a
    reading, so a name it cannot read at all comes back as itself.

    >>> from seegma.naming import expansions
    >>> sorted(expansions("LA"))                                # "a" reads as anterior or amygdala
    ['la', 'lamy', 'lant']
    >>> expansions("XQZ")                                       # nothing the table knows: itself
    ('xqz',)
    """
    name = ''.join(c for c in str(name).lower() if c.isalnum())
    out = {name}

    def walk(rest, built):
        if len(out) >= limit:
            return
        if not rest:
            out.add(built)
            return
        for size in range(min(_LONGEST_CODE, len(rest)), 0, -1):
            for word in ABBREVIATIONS.get(rest[:size], ()):
                walk(rest[size:], built + word)

    walk(name, '')
    return tuple(out)


# Parts of a name that give the electrode MODEL, not its place: they are left out of the comparison
ELECTRODE_MODELS = {'bf'}       # Behnke-Fried (macro-micro electrode)


# An electrode added to the implantation after the first ones is named NEW^<planning number>^<name>
# in the plan ('NEW^1^PST', contact 'NEW1PST1' in the anatomy file): neither part says where it is
_ADDED_LATER = re.compile(r'^new\^?\d*\^?(?=[a-z])', re.IGNORECASE)


def _cores(name):
    """The forms of a name that are compared: the name without the mark of an electrode added later
    and its planning number ('NEW1PST' -> 'PST'), without its electrode-model parts
    ('RPI-PUL-CM-BF' -> 'RPI-PUL-CM'), and its part before the first dash ('RPI'), which is the
    electrode itself - what follows names the structures its deep contacts aim at.

    Only the COMPARISON drops 'NEW' and the number: the anatomy keeps its names, which they keep
    apart (NEW1PST and NEW2PST are two electrodes)."""
    name = _ADDED_LATER.sub('', str(name))
    parts = [p for p in name.split('-') if p.lower() not in ELECTRODE_MODELS] or [name]
    return tuple(dict.fromkeys(('-'.join(parts), parts[0])))


def name_similarity(a, b):
    """How alike two electrode names are, 0 to 1, the abbreviations expanded first.

    >>> from seegma.naming import name_similarity
    >>> round(name_similarity('LACG', 'lantcg'), 2), round(name_similarity('LAIN', 'LAI'), 2)
    (1.0, 0.86)

    The plain string ratio is kept as a floor, so two names that already agree still score as they
    did. On one UAB subject this pairs 14 electrodes of 14 correctly, where the ratio alone paired
    8 and missed a ninth. It RANKS proposals; it never decides one - that is what the window is for.
    """
    return max(SequenceMatcher(None, x, y).ratio()
               for a_core in _cores(a) for b_core in _cores(b)
               for x in expansions(a_core) for y in expansions(b_core))


def propose_matches(rec_electrodes, anat_electrodes, excluded_pairs=()):
    """One-to-one pairs (recording electrode, anatomy electrode, similarity) worth proposing.

    rec_electrodes / anat_electrodes: {electrode: contact numbers} of the electrodes left unmatched on
    each side. A pair is possible when the names are alike enough (MIN_NAME_SIMILARITY) and the numbers
    of contacts compatible (MIN_CONTACTS_RATIO); among the possible pairs, the most alike are kept, each
    electrode in one pair at most. `excluded_pairs`: (recording, anatomy) pairs already refused.

    A lead of an electrode split by hundreds (split_leads: L1xx) is proposed for the recording
    electrode of that prefix and lead (L1_).

    >>> from seegma.naming import propose_matches
    >>> propose_matches({'LAIN': [1, 2, 3], 'C': list(range(1, 257))}, {'LAI': [1, 2, 3]})
    [('LAIN', 'LAI', 0.86)]
    >>> propose_matches({'L1_': [1, 2], 'L2_': [1, 2]}, {'L1xx': [1, 2], 'L2xx': [1, 2]})
    [('L1_', 'L1xx', 1.0), ('L2_', 'L2xx', 1.0)]
    """
    rec, anat = sorted(rec_electrodes), sorted(anat_electrodes)
    if not rec or not anat:
        return []
    impossible = 10.0
    cost = np.full((len(rec), len(anat)), impossible)
    similarities = {}
    for i, r in enumerate(rec):
        for j, a in enumerate(anat):
            if (r, a) in excluded_pairs:
                continue
            n_rec, n_anat = max(len(rec_electrodes[r]), 1), max(len(anat_electrodes[a]), 1)
            similarity = similarities[r, a] = _electrode_similarity(r, a)
            if similarity >= MIN_NAME_SIMILARITY and min(n_rec, n_anat) / max(n_rec, n_anat) >= MIN_CONTACTS_RATIO:
                # equal numbers of contacts break a tie between two equally alike names
                cost[i, j] = -similarity - 0.01 * (n_rec == n_anat)
    rows, cols = linear_sum_assignment(cost)
    return [(rec[i], anat[j], round(similarities[rec[i], anat[j]], 2))
            for i, j in zip(rows, cols) if cost[i, j] < impossible]


def _electrode_similarity(recording, anatomy):
    """name_similarity, except for a lead of an electrode split by hundreds (split_leads), compared
    under its prefix and lead (L1xx as L1): 1 for the recording electrode that writes the same prefix
    and lead, its separators aside (L1_, L1-, L01)."""
    split = split_electrode_name(anatomy)
    if not split:
        return name_similarity(recording, anatomy)
    prefix, lead = split
    bare = re.sub(r'[^A-Z0-9]', '', str(recording).upper())
    if re.fullmatch(rf'{re.escape(prefix.upper())}0*{lead}', bare):
        return 1.0
    return name_similarity(recording, f'{prefix}{lead}')

# ======================================================================
# Electrodes named differently: pairs from the positions of their contacts
# ======================================================================

# Two contacts, one of each table, are taken for the same contact when each is the other's nearest
# and they lie at most this far apart (mm). In the patient's T1, sEEGma's localisation and VERA place
# the same contact 0.17 mm apart (median of ans903, 246 of its 250 contacts paired); two neighbouring
# contacts of a lead are 3.5 mm apart or more, so a pair cannot slip by one contact - except on the
# two closely spaced Alcis models of the catalogue (2 mm, this distance itself), where it can.
POSITION_MAX_MM = 2.0

# The share of the contacts of the table named like the recording that must find their contact in
# the anatomy file before the positions are trusted at all. Below it the two tables are not in one
# space: two normalisations to MNI (several mm apart), two T1 images, or two patients.
POSITION_MIN_SHARE = 0.5


class PositionPair(NamedTuple):
    """Where the contacts of one electrode of a table named like the recording lie in the anatomy file
    (pair_by_position)."""
    recording: str      # the electrode, as the recording (and the table named like it) names it
    anatomy: str        # the anatomy electrode most of its paired contacts belong to
    paired: int         # its contacts paired with the contact of `anatomy` numbered k + shift
    contacts: int       # its contacts with a position
    others: int         # its other contacts paired: with another anatomy electrode, or another number
    median_mm: float    # median distance of the `paired` contacts
    shift: int          # contact number in the anatomy minus in the recording, that of most of its
                        # paired contacts (0: numbered alike)

    @property
    def proposable(self):
        """Whether the positions alone make the pair a proposal: most of its contacts found
        (POSITION_MIN_SHARE, two at least), nearly all of them on that one anatomy electrode, and
        numbered alike - a pair renames the electrode and keeps the contact numbers
        (rename_channels), so contact k must be contact k of both."""
        return (self.shift == 0 and self.paired >= max(2, POSITION_MIN_SHARE * self.contacts)
                and self.paired >= 0.8 * (self.paired + self.others))

    def describe(self):
        """'8/8 at 0.17 mm' (the `positions` column of the electrode names table)."""
        return f'{self.paired}/{self.contacts} at {self.median_mm:.2f} mm'


def pair_by_position(named, named_xyz, anat, anat_xyz, convention, max_mm=POSITION_MAX_MM):
    """Pair the electrodes of two tables by the positions of their contacts, whatever their names.

    `named`: the contact names of a table that names the electrodes as the recording does (VERA's
    table of a UAB patient, 'PUL1'), `named_xyz` their positions (N x 3, NaN where unknown); `anat`,
    `anat_xyz`: those of the anatomy file, which may name them after the surgical plan ('LPI-STN1',
    '1-RPI1'). Both in the SAME space - the patient's own T1 at best: two normalisations to MNI differ by
    several mm. Name likeness cannot pair such tables (propose_matches): the plan's M may be the
    recording's PUL, while another lead of the plan is called RSTG-PUL.

    Each contact is paired with the contact of the other table that is its nearest, when it is also
    the nearest of that one, at most `max_mm` apart. Each electrode of `named` then takes the anatomy
    electrode most of its paired contacts belong to, and the numbering most of them agree on (a contact
    VERA places 1.4 mm from the next contact of the localisation leaves the others paired). Returns (pairs, share): a PositionPair per
    electrode of `named` with at least one contact paired, and the share of the contacts of `named`
    with a position that were paired - below POSITION_MIN_SHARE the two tables are not in one space,
    and the pairs mean nothing. PositionPair.proposable tells which pairs to propose.

    >>> import numpy as np
    >>> from seegma.naming import pair_by_position
    >>> lead = np.c_[np.arange(1, 4) * 3.5, np.zeros(3), np.zeros(3)]
    >>> pairs, share = pair_by_position(['PUL1', 'PUL2', 'PUL3'], lead + [0.2, 0, 0],
    ...                                 ['M1', 'M2', 'M3', 'RSTG-PUL1'], np.r_[lead, [[0, 40, 0]]], 'plain')
    >>> [(p.recording, p.anatomy, p.describe(), p.proposable) for p in pairs], share
    ([('PUL', 'M', '3/3 at 0.20 mm', True)], 1.0)
    """
    from scipy.spatial import cKDTree

    def usable(names, xyz):
        keys = [electrode_key(n, convention) for n in names]
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        rows = [i for i, k in enumerate(keys) if k and k[1] is not None and np.isfinite(xyz[i]).all()]
        return [keys[i] for i in rows], xyz[rows]

    named_keys, named_pos = usable(named, named_xyz)
    anat_keys, anat_pos = usable(anat, anat_xyz)
    if not named_keys or not anat_keys:
        return [], 0.0
    distance, nearest = cKDTree(anat_pos).query(named_pos)
    _, back = cKDTree(named_pos).query(anat_pos)
    found = {}                   # named electrode: [(its number, anatomy electrode, its number, mm)]
    counted = Counter(k[0] for k in named_keys)
    n_paired = 0
    for i, (j, d) in enumerate(zip(nearest, distance)):
        if back[j] == i and d <= max_mm:
            n_paired += 1
            (electrode, number), (other, other_number) = named_keys[i], anat_keys[j]
            found.setdefault(electrode, []).append((number, other, other_number, d))
    pairs = []
    for electrode in sorted(found):
        contacts = found[electrode]
        anatomy = Counter(c[1] for c in contacts).most_common(1)[0][0]
        # the most common shift; on a tie, the smallest (0 first)
        shift = min(Counter(c[2] - c[0] for c in contacts if c[1] == anatomy).most_common(),
                    key=lambda item: (-item[1], abs(item[0])))[0]
        on_it = [c for c in contacts if c[1] == anatomy and c[2] - c[0] == shift]
        pairs.append(PositionPair(recording=electrode, anatomy=anatomy, paired=len(on_it),
                                  contacts=counted[electrode], others=len(contacts) - len(on_it),
                                  median_mm=float(np.median([c[3] for c in on_it])), shift=shift))
    return pairs, n_paired / len(named_keys)
