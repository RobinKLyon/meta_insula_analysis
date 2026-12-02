"""What the outputs must not say: the CHU_ID of a subject, and the names of its files.

Everything the steps write in cfg.dest_dir names a subject by its number (sub-12), never by the
identifier of the hospital (the CHU_ID of the preproc table): the only link between the two is the
preproc table, in cfg.data_path. The names of the recordings and of the anatomy files are left out
too: they often hold the CHU_ID, the initials of the patient or the date of the recording
('ans904 Dream Study Day 2 Evening 01-02-2000.EDF').

The file names are made without them (paths.get_sub_session_paths). What a step writes as TEXT - its
log, the configuration it saved, the tracking table - may still quote them, in a message, a path, a
setting (cfg.include): it is written through `redact`, which replaces each text registered here by
its pseudonym. The log files are (logger_config: every line, those of mne and seegma too); the console
is not, the screen of the person running the steps.

    add({'ans904': 'sub-12', 'ans904 Dream Study Day 2 Evening 01-02-2000': 'sub-12_ses-02_..._run-01'})
    redact('Loading E:/data/ans904/ses-02/ans904 Dream Study Day 2 Evening 01-02-2000.EDF')
      -> 'Loading E:/data/sub-12/ses-02/sub-12_ses-02_..._run-01.EDF'

A text is found whatever its case (AnS017_LOC for ans906), and only as a whole: not inside a longer
word ('ans01' is not replaced in 'ans904'). Of two texts starting at the same place, the longer wins:
the name of a recording before the CHU_ID it starts with. Too short a text (under MIN_LENGTH) is not
registered: it would be found in words that have nothing to do with it.

A text made of digits alone (a recording '001.TRC', a CHU_ID '2023') is never replaced inside a
larger number: not in 0.001, 2023-04-05 or 1,001. Under NUMBER_ANYWHERE characters it is replaced only
in a path or a file name ('/data/001/', '001.TRC', '001_step01.edf'), not where it stands alone: there
'100' or '500' is a value of a table as often as a name, and so short a number names nobody.

This module imports nothing of the pipeline: logger_config and the functions package both read it.
"""
import re

# The shortest text registered: a CHU_ID of 1 or 2 characters ('A', in the tests) would be found
# everywhere
MIN_LENGTH = 3

# A text of digits (and separators) alone, from this length on, is replaced wherever it stands; a
# shorter one in a path or a file name only (_alternative)
NUMBER_ANYWHERE = 6
_NUMBER = re.compile(r'[0-9][0-9 .,:_-]*\Z')

_REPLACEMENTS = {}      # {text, lower-cased: its pseudonym}
_pattern = None         # the regular expression of every text registered, made again when one is added


def add(mapping):
    """Register {text: pseudonym}: `redact` replaces each text by its pseudonym from now on. A text
    shorter than MIN_LENGTH, or equal to its pseudonym, is left out."""
    global _pattern
    changed = False
    for text, pseudonym in mapping.items():
        text = str(text).strip()
        if len(text) < MIN_LENGTH or text.lower() == str(pseudonym).lower():
            continue
        if _REPLACEMENTS.get(text.lower()) != pseudonym:
            _REPLACEMENTS[text.lower()] = str(pseudonym)
            changed = True
    if changed:
        _pattern = None


def clear():
    """Forget every text registered (the tests)."""
    global _pattern
    _REPLACEMENTS.clear()
    _pattern = None


def registered():
    """{text, lower-cased: pseudonym} of every text registered."""
    return dict(_REPLACEMENTS)


def _alternative(text):
    """The regular expression of one text: the text itself, or, for a number, the text where it is
    not a piece of a larger number and, under NUMBER_ANYWHERE characters, in a path or a file name."""
    body = re.escape(text)
    if not _NUMBER.match(text):
        return body
    body = r'(?<![0-9][.,:-])' + body + r'(?![.,:-][0-9])'
    if len(text) < NUMBER_ANYWHERE:
        # after a folder, or before an extension, a folder or the rest of a file name
        body = r'(?:(?<=[/\\])' + body + '|' + body + r'(?=\.[A-Za-z]|[/\\]|_[A-Za-z]))'
    return body


def _pattern_of(texts):
    # the longest first: at one place, the alternation takes the first that matches
    texts = sorted(texts, key=len, reverse=True)
    return re.compile(r'(?<![A-Za-z0-9])(?:' + '|'.join(_alternative(t) for t in texts)
                      + r')(?![A-Za-z0-9])', re.IGNORECASE)


def _compiled():
    global _pattern
    if _pattern is None and _REPLACEMENTS:
        _pattern = _pattern_of(_REPLACEMENTS)
    return _pattern


def pseudonym(text):
    """The pseudonym of `text` when it is registered as a whole (a CHU_ID of a table, a number
    included), `redact(text)` otherwise."""
    key = str(text).strip().lower()
    return _REPLACEMENTS[key] if key in _REPLACEMENTS else redact(text)


def redact(text, replacements=None):
    """`text` with every text registered (add), or of `replacements` ({text: pseudonym}) when given,
    replaced by its pseudonym.

    >>> redact('ans904 Day 2.EDF of ans904, not ans0123', {'ans904': 'sub-12', 'ans904 Day 2': 'run-01'})
    'run-01.EDF of sub-12, not ans0123'
    >>> redact('E:/data/001.TRC: 0.001 s, 001 runs', {'001': 'run-01'})
    'E:/data/run-01.TRC: 0.001 s, 001 runs'
    """
    if replacements is not None:
        table = {str(k).strip().lower(): str(v) for k, v in replacements.items()
                 if len(str(k).strip()) >= MIN_LENGTH and str(k).strip().lower() != str(v).lower()}
        if not table:
            return text
        pattern = _pattern_of(table)
    else:
        table, pattern = _REPLACEMENTS, _compiled()
        if pattern is None:
            return text
    return pattern.sub(lambda m: table[m.group(0).lower()], text)
