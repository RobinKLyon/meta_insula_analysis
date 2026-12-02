"""When the recording and the anatomy file spell an electrode differently: propose, validate, rename.

The two files are written by different tools - the anatomy by VERA, IntrAnat or the localisation, the
channel names by the acquisition software - and nothing forces them to agree: the recording may call
'LAIN' the electrode the anatomy file calls 'LAI'. Left alone, the contacts of that electrode lose
their coordinates, or are dropped by step02.

Nothing is renamed on a guess. The electrodes left unmatched on each side are paired by the likeness
of their names AND by their number of contacts, and every pair is PROPOSED, with a figure showing
where the anatomy electrode lies and which structures its contacts cross. The likeness is measured
on the names with their ABBREVIATIONS EXPANDED - the recording writes 'LACG' where the plan writes
'lantcg', and as plain strings those look no closer than 'LACG' and 'lantmidcg'. A name alone is not enough:
'LPOCG' (postcentral gyrus) and 'LPRCG' (precentral gyrus) look alike, yet name two different gyri -
the regions are what tell them apart.

The decisions live in ONE table per subject, with what step01 writes for it in cfg.dest_dir (never
next to the anatomy file, whose folder other studies may read too, and which may be read-only):

    <dest_dir>/sub-XX/sub-XX_electrode_names.csv
        recording, anatomy, name_similarity, paired_by, contacts_recording, contacts_anatomy,
        recordings, figure, validated, positions
        a PAIR (both names):        validated yes / no / empty = to decide
                                    name_similarity: the likeness of the two names, computed
                                    whoever made the pair; paired_by: 'proposal' (the script, from
                                    the names), 'position' (the script, from the positions of the
                                    contacts: `positions` says '13/14 at 0.10 mm') or 'manual' (two
                                    electrodes paired by hand)
        an electrode in ONE FILE    validated ignored (no is read as ignored) / empty = not seen yet
        ONLY (the other name empty)
        `figure` names the figure, which is written with the subject's results (see
        proposals_figure_path). The regions the contacts cross
        are on the figure, where the decision is taken; the table only records the names paired.

When the two files name the electrodes from unrelated lists - the localisation after the surgical plan
(LPI-STN, RSTG-PUL), the recording otherwise (STN, PUL, the plan's M) - no likeness of names helps. A
table that names them as the recording does and gives their contact positions (VERA's: the preproc
table's `recording_anat_file`) then pairs them by position, before any name is compared
(position_proposals, seegma.naming.pair_by_position): 'position' in the paired_by column, how many
contacts were found and how far apart in `positions`. Such a pair is proposed and validated like the
others; the electrodes it places are not proposed by name.

Every electrode of the two files is shown, not only the proposals: an electrode left in one file only
has to be seen once, and is then ignored - unless it is paired by hand with one of the other file.
To see an ignored electrode again, decide the names again from scratch (see below).
The filler channels of an amplifier (C1..C256) are an electrode of the recording only, to ignore
like any other: their count keeps them out of every proposal (seegma.naming.propose_matches).

cfg.anat_name_matching says how the decisions are taken:
    'file'        the step stops and says which rows to decide; fill in `validated`, then run again
    'interactive' ONE window: a panel per proposal, all validated to begin with - click the ones that
                  are wrong to refuse them; beside them, every electrode and where it stands - to
                  pair two electrodes left in one file only, click the [pair] box in front of each;
                  the others are ignored; then press Done

Either way everything is drawn in ONE figure per SUBJECT, saved with its results in the derivatives
(<deriv_root>/sub-XX/sub-XX_electrode_names.png), with what was decided on it. It is
the record of that decision: once written, nothing redraws it.

step01 decides the names of EVERY subject before it copies anything (its pass 1): the windows come one
subject after another at the start of the run, or every table is written in the same run, and the
copies then need nobody; while a name waits (NamesToDecide), its subject is not copied, the others are.
The names are decided ONCE per subject, on EVERY recording of it step01 is about to copy - every
session and run, which read the same anatomy file: one window, one table. An electrode one recording
spells otherwise than the others (LTP_OCC where they write LTP) is proposed for its anatomy electrode
like any other, and SEVERAL recording names may be validated for one anatomy electrode. In the
figure, an electrode some recordings lack says how many hold it ('2/3'); in the table, the
`recordings` column names them. Once an EDF copy of the subject exists, its channels selected and
named from the decisions, a recording that would need a new decision (an electrode neither matched
nor already in the table) stops step01 with an error rather than reopen the window: delete the
copies of the subject and run step01 again, its recordings are then decided together, the decisions
already in the table kept. The table is written only when there is something to record: a subject
whose files agree from the start has the figure alone.
To decide again from scratch, delete the table and the figure, then copy every recording of the
subject again.
Step04 decides nothing either: it only checks that the copy names its electrodes as the anatomy does
(check_names_decided).

An anatomy file may write several leads under one prefix, their number in the hundreds (L101-L115,
L201-L215) where the recording names them apart (l1_1, l2_1): each lead is then an electrode of its
own, named after the prefix, the lead and xx (L1xx, seegma.naming.split_leads), and is proposed for
the recording electrode of that prefix and lead (L1_ -> L1xx), to be validated like any proposal.

A validated pair is applied when step01 writes the EDF copy (anatomy_names, then
seegma.naming.rename_channels): the channels of the recording electrode take the ANATOMY's name - one
name per electrode, whichever recording and however it spelled it - so step02, step03 and step04
see the same names, and find each contact in the anatomy as it is. The anatomy's name is read
without its hyphens (anatomy.load_anat_table: 'LTP-Occ' is LTPOcc), a hyphen in a channel name being
read as a bipolar pair. Neither file is ever modified. A refused pair is not proposed again.
"""
from ._common import *  # shared imports (os, np, pd, plt, cfg, setup_logger, re, ...)
from collections import Counter
from matplotlib.widgets import Button
from seegma.viz.brain import brain_groups_2d
from seegma.viz.layout import fit_to_screen, fit_text_blocks, text_block
from seegma.naming import (electrode_key, electrodes_of, electrode_contacts, name_similarity, propose_matches,
                           split_electrode_name, split_leads, pair_by_position, POSITION_MAX_MM, POSITION_MIN_SHARE)
from seegma.io.tables import read_edited_csv, regions_of, parse_coordinates, position_column, POSITION_COLUMNS
from seegma.version import stamp

__all__ = ['NAME_COLUMNS', 'MATCHING_MODES', 'NamesToDecide', 'names_table_path', 'legacy_names_table_name',
           'read_names_table',
           'settle_ignored_pairs', 'proposals_figure_path', 'canonical_anatomy_name', 'validated_aliases',
           'anatomy_names', 'STATE_COLOURS', 'STATE_WORDS', 'RECORD_WORDS', 'NEXT_STATE', 'NEW_COLOUR',
           'IGNORED_COLOUR', 'PAIR_COLOURS', 'PAIR_BOX', 'ask_all', 'check_names_decided',
           'NATIVE_COLUMNS', 'TEMPLATE_COLUMNS', 'positions_in_common', 'position_proposals',
           'resolve_electrode_names']


# `positions` last: a table written before it existed reads back with the columns in this order
# (read_names_table appends the missing ones), so it is not rewritten - nor its figure redrawn - for it
NAME_COLUMNS = ['recording', 'anatomy', 'name_similarity', 'paired_by', 'contacts_recording',
                'contacts_anatomy', 'recordings', 'figure', 'validated', 'positions']

# The columns of an anatomy table that may hold the positions of its contacts, by space: the patient's
# own T1 first - the localisation writes it as 'T1pre Scanner Based' (IntrAnat's name), VERA's table as
# 'MRI' - then a template. Two tables are compared in the first space they share
# (positions_in_common).
NATIVE_COLUMNS, TEMPLATE_COLUMNS = ('MRI', 'T1pre Scanner Based'), ('MNI',)

MATCHING_MODES = ('file', 'interactive')


class NamesToDecide(ValueError):
    """Electrode names wait for the user: rows to fill in the decisions table ('file' mode), the
    window closed without Done ('interactive'), or a recording naming its electrodes otherwise than
    decided for its subject. step01 gets the names of EVERY subject decided before it copies anything,
    and does not copy a subject while its names wait."""


# ======================================================================
# The table of decisions
# ======================================================================

def names_table_path(subject_dir, label):
    """<subject_dir>/sub-XX_electrode_names.csv: the decisions for the subject `label` (sub-XX), in
    its folder of cfg.dest_dir (paths.Layout.subject_dir). Named by its number: the name of the
    anatomy file, which it was named after before 2026-11, may hold the CHU_ID (redaction.py)."""
    return os.path.join(subject_dir, f'{label}_electrode_names.csv')


def legacy_names_table_name(anat_path):
    """<anatomy file stem>_electrode_names.csv: what the table was named before 2026-11
    (functions/anonymity.py renames it)."""
    return os.path.splitext(os.path.basename(anat_path))[0] + '_electrode_names.csv'


def read_names_table(names_table):
    """The decisions taken so far, from the table `names_table` (names_table_path); an empty table
    when there is none."""
    path = names_table
    if not os.path.isfile(path):
        return pd.DataFrame(columns=NAME_COLUMNS)
    # written with ',' like every .csv of the pipeline, but read back whatever Excel did to it
    table = read_edited_csv(path, dtype=str, keep_default_na=False)
    for column in NAME_COLUMNS:
        if column not in table:
            table[column] = ''
    table['validated'] = table['validated'].str.strip().str.lower()
    # the names as the pipeline compares them: a table written before the anatomy names lost their
    # hyphens says 'LTP-OCC' where the anatomy is now read as LTPOCC (anatomy.load_anat_table)
    table['recording'] = table['recording'].str.strip().str.upper()
    table['anatomy'] = [canonical_anatomy_name(a) if a.strip() else '' for a in table['anatomy']]
    # a table written before paired_by existed said 'manual' in name_similarity, and left paired_by
    # empty: the pairs it holds were proposals unless it said otherwise
    pair = (table['recording'] != '') & (table['anatomy'] != '')
    manual = table['name_similarity'].str.strip().str.lower() == 'manual'
    table.loc[manual, 'paired_by'] = 'manual'
    table.loc[pair & (table['paired_by'] == ''), 'paired_by'] = 'proposal'
    table.loc[manual, 'name_similarity'] = [f'{name_similarity(r, a):.2f}' for r, a in
                                            zip(table.loc[manual, 'recording'], table.loc[manual, 'anatomy'])]
    # an electrode of one file only has nothing to refuse: `no` on it can only mean "not this one"
    table.loc[~pair & (table['validated'] == 'no'), 'validated'] = 'ignored'
    return settle_ignored_pairs(table)


def settle_ignored_pairs(table):
    """A pair marked `ignored` is refused AND both of its electrodes ignored, in one decision: it
    becomes a refused pair (`no`) and a row for each electrode, ignored, so that neither is proposed
    again, nor has to be seen. Leaves `table.attrs['settled']` True when it changed anything, for
    the caller to write the table back."""
    pair = (table['recording'] != '') & (table['anatomy'] != '')
    dropped = table[pair & (table['validated'] == 'ignored')]
    if dropped.empty:
        return table
    table = table.copy()
    table.loc[dropped.index, 'validated'] = 'no'
    new_rows, made = [], set()
    for _index, row in dropped.iterrows():
        for side, other in (('recording', 'anatomy'), ('anatomy', 'recording')):
            if (side, row[side]) in made:
                continue
            made.add((side, row[side]))
            single = table[(table[side] == row[side]) & (table[other] == '')]
            if len(single):
                table.loc[single.index, 'validated'] = 'ignored'
                continue
            kept = {'recording': ('contacts_recording', 'recordings'), 'anatomy': ('contacts_anatomy',)}[side]
            new_rows.append({**{c: '' for c in NAME_COLUMNS}, side: row[side], 'figure': row['figure'],
                             'validated': 'ignored', **{c: row[c] for c in kept}})
    if new_rows:
        table = pd.concat([table, pd.DataFrame(new_rows)], ignore_index=True)
    table.attrs['settled'] = True
    return table


def proposals_figure_path(log_path, names_table):
    """Where the figure goes: with the SUBJECT's results in the derivatives -
    `<deriv_root>/sub-XX/sub-XX_electrode_names.png`.

    One per subject, like the decisions table it illustrates: the names are decided once, at the
    first recording of the subject, and the figure is not redrawn afterwards. Built from the run's
    log, which lives in <deriv_root>/sub-XX/ses-YY/ (paths.get_sub_session_paths), and named after the
    table `names_table`.
    """
    subject_dir = os.path.dirname(os.path.dirname(os.path.abspath(log_path)))
    return os.path.join(subject_dir, os.path.basename(names_table).replace('.csv', '.png'))


def _write_names_table(table, names_table):
    os.makedirs(os.path.dirname(os.path.abspath(names_table)), exist_ok=True)
    table[NAME_COLUMNS].to_csv(names_table, index=False)


def canonical_anatomy_name(name):
    """An anatomy electrode as the pipeline compares it: upper-cased and without its hyphens, as
    anatomy.load_anat_table reads the contacts ('LTP-Occ' -> 'LTPOCC'); one lead of an electrode
    split by hundreds keeps its xx (seegma.naming.split_electrode_name: 'l1xx' -> 'L1xx').

    >>> canonical_anatomy_name('LTP-Occ'), canonical_anatomy_name('l1xx')
    ('LTPOCC', 'L1xx')
    """
    split = split_electrode_name(name)
    if split is not None:
        return split_electrode_name(split[0].replace('-', '').strip().upper(), split[1])
    return str(name).replace('-', '').strip().upper()


def validated_aliases(table):
    """{recording electrode: anatomy electrode} of the pairs validated in the decisions table. Several
    recording names may lead to one anatomy electrode: the recordings of a subject do not always
    spell an electrode alike (LTP in one, LTP_OCC in the next)."""
    return {r: a for r, a, v in zip(table['recording'], table['anatomy'], table['validated'])
            if v == 'yes' and r and a}


def _spelling(anat, electrode, naming):
    """How the anatomy file writes an electrode it names `electrode` (its contacts without their
    number): 'pof' for POF, "o'" for OP."""
    for contact in anat['Contact']:
        key = electrode_key(contact, naming)
        if key is not None and key[0] == electrode:
            digits = re.search(r'(\d+)$', contact)
            return contact[:digits.start()] if digits else contact
    return electrode


def anatomy_names(log_path, rec_names, anat, names_table, naming):
    """{channel: name} of the recording's channels whose electrode was validated under the name the
    anatomy file gives it: the name step01 writes them under in the EDF copy (seegma.naming.
    rename_channels), so that every recording of a subject names an electrode alike - the anatomy's
    way - and every later step finds its contacts in the anatomy as they are.

    The electrode is spelled as the anatomy file writes it, without its hyphens ('LTP-Occ' gives
    LTPOcc: a hyphen in a channel name would be read as a bipolar pair), and the contact number is
    the recording's: LTP3 -> LTPOcc3 when LTP -> LTPOCC was validated. A lead of an electrode split
    by hundreds gets its hundreds back: l1_3 -> L103 when L1_ -> L1xx was validated.
    `anat` is the anatomy as read (anatomy.load_anat_table), `names_table` the table of the decisions
    (names_table_path).
    """
    aliases = validated_aliases(read_names_table(names_table))
    renames, spelled, applied = {}, {}, {}
    for ch in rec_names:
        key = electrode_key(ch, naming)
        if key is None or key[1] is None or key[0] not in aliases:
            continue
        split = split_electrode_name(aliases[key[0]])
        electrode = split[0] if split else aliases[key[0]]
        if electrode not in spelled:
            spelled[electrode] = _spelling(anat, electrode, naming).replace('-', '')
        renames[ch] = f'{spelled[electrode]}{split[1] * 100 + key[1] if split else key[1]}'
        applied[key[0]] = spelled[electrode] + (f'{split[1]}xx' if split else '')
    if applied:
        logger = setup_logger('functions - anatomy_names', log_path)
        logger.info(f'Recording electrodes written under their anatomy name, as validated in '
                    f'{names_table}: {applied} (recording -> anatomy)')
    return renames


# ======================================================================
# The figure
# ======================================================================

def _save(fig, path, logger=None):
    """The proposals figure, with the run's results: what was proposed, and what was decided."""
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        stamp(fig)
        fig.savefig(path, dpi=110)
    except Exception as error:                                        # noqa: BLE001
        if logger:
            logger.warning(f'Could not save the electrode names figure to {path}: {error}')


# The decision window: every proposal at once. One panel per pair, clicked to decide, so that the
# pairs are compared with each other - which is how a wrong proposal is usually spotted (two
# recording electrodes competing for the same anatomy one, a region that belongs to the neighbour).
STATE_COLOURS = {'yes': '#2ca02c', 'no': '#d62728', 'ignored': '#555555', 'proposed': '#1f77b4'}
STATE_WORDS = {'yes': 'VALIDATED - click to refuse', 'no': 'REFUSED - click to ignore both',
               'ignored': 'REFUSED, BOTH IGNORED - click to validate'}
# The figure of 'file' mode has no window to click in: what it says is where each pair stands in the table
RECORD_WORDS = {'yes': 'VALIDATED', 'no': 'REFUSED', 'ignored': 'REFUSED, BOTH IGNORED',
                'proposed': 'PROPOSED - to decide in the table'}
NEXT_STATE = {'yes': 'no', 'no': 'ignored', 'ignored': 'yes'}


def _panel(fig, grid, anat, row, coords_grey, naming):
    """One proposal: a glass brain with its anatomy electrode, and what is known about the pair."""
    anatomy = row['anatomy']
    rows = electrode_contacts(anat, anatomy, naming)
    regions, region_column = regions_of(anat, anatomy, naming)
    ax_brain = fig.add_subplot(grid[0])
    ax_text = fig.add_subplot(grid[1])
    ax_text.axis('off')
    if coords_grey is not None:
        # small markers on purpose: a panel is a thumbnail, and what is read on it is WHERE the
        # electrode runs, not each contact - fat dots merge into one blob and hide the trajectory
        brain_groups_2d(coords_grey=coords_grey, grey_size=4,
                        colored=[{'coords': parse_coordinates(rows[position_column(anat)]), 'color': '#EE3377', 'size': 9}],
                        figure=fig, axes=ax_brain, title='')
    else:
        ax_brain.axis('off')
        ax_brain.text(0.5, 0.5, 'no MNI or MRI column:\nno position to show', ha='center', va='center', fontsize=9)
    # Under the brain, in two columns: the pair, and the structures the lead crosses - not one line per
    # contact: that is what the decision rests on, and it fits under a thumbnail
    counted = Counter(r for _c, r in regions).most_common(5)
    shown = [f'{r[:22]:<22} x{n}' for r, n in counted]
    if len({r for _c, r in regions}) > 5:
        shown.append('...')
    by_position = row.get('paired_by') == 'position' and row.get('positions')
    ax_text.text(0.0, 1.0, '\n'.join(([f"positions {row['positions']}"] if by_position else [])
                                     + [f"similarity {row['name_similarity']}",
                                        f"contacts rec {row['contacts_recording']}",
                                        f"         anat {row['contacts_anatomy']}"]),
                 va='top', ha='left', family='monospace', transform=ax_text.transAxes)
    ax_text.text(0.42, 1.0, '\n'.join([f'regions ({region_column or "none"}):'] + shown),
                 va='top', ha='left', family='monospace', transform=ax_text.transAxes)
    return ax_brain, ax_text


NEW_COLOUR, IGNORED_COLOUR = '#d62728', '#555555'     # an electrode in one file only, seen for the first time / before
# One colour per pair made by hand, the first green: the two [pair] boxes of a pair share it
PAIR_COLOURS = ('#2ca02c', '#1f77b4', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22')
PAIR_BOX = '[pair]'


def _overview_lines(overview):
    """The right-hand panel, as (text, colour, index of the table row, side) lines: every electrode
    of the two files, and where it stands. `index` and `side` are set on the electrodes left in one
    file only - the lines a [pair] box is drawn in front of - and None elsewhere."""
    lines = []
    if overview.get('recordings', 1) > 1:
        lines.append((f'{overview["recordings"]} RECORDINGS decided together', 'black', None, None))
        lines.append(('', 'black', None, None))
    matched = [m for m in overview['matched'] if m[1] <= m[2]]
    differ = [m for m in overview['matched'] if m[1] > m[2]]
    lines.append((f'MATCHED ({len(matched)})', 'black', None, None))
    cells = [f'{name} {n_rec}/{n_anat}' for name, n_rec, n_anat in matched]
    for k in range(0, len(cells), 3):
        lines.append(('  ' + '   '.join(f'{c:<13}' for c in cells[k:k + 3]).rstrip(), '#2ca02c', None, None))
    if differ:
        # one name, more contacts recorded than described: the others are dropped, and nobody is asked
        lines.append(('', 'black', None, None))
        lines.append((f'SAME NAME, MORE CONTACTS RECORDED ({len(differ)})', 'black', None, None))
        lines.append(('  recording / anatomy: the surplus is left out', '#ff7f0e', None, None))
        for name, n_rec, n_anat in differ:
            lines.append((f'  {name} {n_rec}/{n_anat}', '#ff7f0e', None, None))
    for side, title in (('recording', 'RECORDING ONLY'), ('anatomy', 'ANATOMY ONLY')):
        rows = overview['unpaired'][side]
        lines.append(('', 'black', None, None))
        lines.append((f'{title} ({len(rows)})', 'black', None, None))
        for index, name, detail, state in rows:
            lines.append((f'{name:<8} {detail}', IGNORED_COLOUR if state == 'ignored' else NEW_COLOUR,
                          index, side))
    return lines


def ask_all(anat, pending, naming, logger=None, default='yes', save_to=None, show=True, overview=None,
            decided=None):
    """Every pending proposal, and every electrode of the two files, in ONE window; returns
    {index of the table row: decision}.

    Left, a panel per proposed pair, VALIDATED to begin with: click the ones that are wrong. Right,
    the whole picture (`overview`, see resolve_electrode_names): the electrodes matched, those left in
    one file only. An electrode left in one file only can be PAIRED by
    hand: click the [pair] box in front of it, then the one in front of its match in the other list -
    both take the colour of the pair; clicking a coloured box undoes its pair. Then press Done.

    Decisions: 'yes' / 'no' / 'ignored' (refused, and neither electrode proposed again) for a proposal; for an electrode left in one file only, ('pair', index of
    the row of its match) when paired by hand, 'ignored' otherwise.

    Nothing is decided unless Done is pressed: closing the window returns nothing, and the step then
    stops as it would in 'file' mode, rather than validating a montage nobody looked at.

    `save_to` keeps the figure next to the run's log, with the decisions on it - what was validated
    and what was refused, in the state they were left. `show=False` only draws and saves it, which
    is what 'file' mode wants - the same picture to decide from, without a window - and what a run
    with nothing left to decide wants. Without a window the proposals say they are PROPOSED (nothing is
    validated until the table says so), and the pairs `decided` earlier in the table (its rows, with
    their `validated`) are drawn after them in the state the table gives: the figure then keeps the
    record of every pair, not only of those still to decide.
    """
    from matplotlib.text import Annotation
    # the state each panel starts in: validated for a proposal in the window; without one, a proposal is
    # only PROPOSED, and a pair decided earlier is in the state the table gives
    default_of = {i: (default if show else 'proposed') for i in pending.index}
    if decided is not None and len(decided) and not show:
        default_of.update({i: v for i, v in decided['validated'].items()})
        pending = pd.concat([pending, decided])
    words = STATE_WORDS if show else RECORD_WORDS
    n = len(pending)
    ncols = 1 if n <= 1 else (2 if n <= 4 else 3)
    nrows = max(1, int(np.ceil(n / ncols)))
    lines = _overview_lines(overview) if overview else []
    right = 0.62 if lines else 0.99
    width = (min(5.6 * ncols, 18) if n else 6) + (7 if lines else 0)
    height = max(min(2.9 * nrows + 1.3, 11), 0.17 * len(lines) + 2.4)
    fig = plt.figure(figsize=(min(width, 22), min(height, 12)))
    grid = fig.add_gridspec(nrows, ncols, left=0.02, right=right, top=0.86, bottom=0.11,
                            hspace=0.35, wspace=0.06)
    column = next((c for c in POSITION_COLUMNS if c in anat), None)  # MNI, or MRI (the patient's own T1)
    coords_grey = parse_coordinates(anat[column]) if column else None
    state, panels = {}, {}
    for k, (index, row) in enumerate(pending.iterrows()):
        r, c = divmod(k, ncols)
        axes = _panel(fig, grid[r, c].subgridspec(2, 1, height_ratios=[1.3, 1.0], hspace=0.04),
                      anat, row, coords_grey, naming)
        state[index] = default_of[index]                # validated unless you say otherwise
        panels[index] = (axes, fig.text(0, 0, '', ha='center'))
        for ax in axes:
            ax._pair_index = index                      # noqa: SLF001  what a click lands on
    no_proposal = None
    if not n:
        no_proposal = fig.text(right / 2, 0.5, 'No electrode name\nto propose', ha='center',
                               va='center', color='#555555')

    # The overview, one line each. An electrode left in one file only gets a [pair] box in front of
    # it, and its name is anchored to the right of that box, so that the two follow each other
    # whatever size the text takes (see seegma.viz.layout.fit_text_blocks).
    overview_texts, boxes, side_of = [], {}, {}
    step = min(0.03, 0.76 / max(len(lines), 1))     # one line of the overview, as a share of the height
    longest = max((len(text) + (len(PAIR_BOX) + 3 if index is not None else 0)
                   for text, _c, index, _s in lines), default=1)
    for k, (text, colour, index, side) in enumerate(lines):
        y = 0.86 - k * step
        weight = 'bold' if colour == 'black' else 'normal'
        if index is None:
            overview_texts.append(fig.text(right + 0.02, y, text, va='top', ha='left', family='monospace',
                                           color=colour, fontweight=weight))
            continue
        box = fig.text(right + 0.03, y, PAIR_BOX, va='top', ha='left', family='monospace',
                       color='#444444', picker=True)
        name = Annotation(text, xy=(1, 1), xycoords=box, xytext=(6, 0), textcoords='offset points',
                          va='top', ha='left', family='monospace', color=colour)
        fig.add_artist(name)
        overview_texts += [box, name]
        boxes[index], side_of[index] = box, side

    # Pairs made by hand: {index: (index of its match, colour)}, and the box clicked first, waiting
    # for its match in the other list
    paired, waiting = {}, {}

    def paint(index, colour):
        box = boxes[index]
        if colour:
            box.set_bbox(dict(facecolor=colour, edgecolor=colour, boxstyle='round,pad=0.15'))
            box.set_color('white')
        else:
            box.set_bbox(None)
            box.set_color('#444444')

    def free_colour():
        used = {colour for _other, colour in paired.values()} | set(waiting.values())
        return next((c for c in PAIR_COLOURS if c not in used), PAIR_COLOURS[len(paired) // 2 % len(PAIR_COLOURS)])

    def on_pair_box(index):
        if index in paired:                                     # a coloured box: undo its pair
            other, _colour = paired.pop(index)
            paired.pop(other, None)
            paint(index, None)
            paint(other, None)
        elif index in waiting:                                  # the waiting box again: cancel it
            waiting.clear()
            paint(index, None)
        elif waiting and side_of[next(iter(waiting))] != side_of[index]:   # its match: a pair
            first, colour = waiting.popitem()
            paired[first], paired[index] = (index, colour), (first, colour)
            paint(index, colour)
        else:                                                   # a first box, or another in the same list
            for previous in list(waiting):
                paint(previous, None)
            waiting.clear()
            waiting[index] = free_colour()
            paint(index, waiting[index])

    def draw(index):
        (ax_brain, ax_text), title = panels[index]
        row = pending.loc[index]
        box = ax_brain.get_position()
        title.set_position(((box.x0 + box.x1) / 2, box.y1 + 0.005))
        title.set_text(f"{row['recording']}  ->  {row['anatomy']}\n{words[state[index]]}")
        title.set_color(STATE_COLOURS[state[index]])
        # the glass brain draws over any frame or background of its axes, so the state is carried
        # by the title alone: green and plain when validated, red and bold when refused
        title.set_fontweight('normal' if state[index] in ('yes', 'proposed') else 'bold')
        ax_text.set_visible(True)

    def on_click(event):
        index = getattr(event.inaxes, '_pair_index', None)
        if index is None:
            return
        state[index] = NEXT_STATE[state[index]]
        draw(index)
        fig.canvas.draw_idle()

    def on_pick(event):
        for index, box in boxes.items():
            if event.artist is box:
                on_pair_box(index)
                fig.canvas.draw_idle()
                return

    for index in state:
        draw(index)
    suptitle = fig.suptitle('Which recording electrode is which anatomy electrode?', fontweight='bold')
    if show:
        text_1 = ('Proposals are VALIDATED (green): click a wrong one to REFUSE it (red; the electrodes may be '
                  'proposed again), click again to ignore both (grey). Click [pair] on each side to pair '
                  'two electrodes. Then press Done.')
        text_2 = ('Decide on the REGIONS of the contacts, not on the names alone. Closing '
                  'this window without pressing Done decides nothing.')
    else:
        text_1 = ('Decisions are written in the "validated" column of the table of names (yes, no, or '
                  'ignored); run the step again, and this figure shows them.')
        text_2 = 'Decide on the REGIONS of the contacts, not on the names alone.'
    help_1 = fig.text(0.02, 0.045, text_1)
    help_2 = fig.text(0.02, 0.015, text_2, style='italic', color='#555555')

    # Every text sized for its own space, so that the figure reads the same on a laptop and on a large
    # screen, and follows the window when it is resized (see seegma.viz.layout.fit_text_blocks)
    blocks = [text_block([suptitle], 0.95, 0.07, 15), text_block([help_1], 0.80, 0.028, 10),
              text_block([help_2], 0.80, 0.028, 10)]
    if no_proposal is not None:
        blocks.append(text_block([no_proposal], right * 0.8, 0.2, 14))
    if panels:
        (ax_brain, ax_text), _title = next(iter(panels.values()))
        brain, side = ax_brain.get_position(), ax_text.get_position()
        blocks.append(text_block([title for _axes, title in panels.values()], brain.width, 0.065, 11))
        # the two columns under each brain (see _panel), each sized for its own width
        blocks.append(text_block([axes[1].texts[0] for axes, _title in panels.values()],
                             side.width * 0.40, side.height, 10))
        blocks.append(text_block([axes[1].texts[1] for axes, _title in panels.values()],
                             side.width * 0.56, side.height, 10))
    if overview_texts:
        blocks.append((overview_texts, 1 - right - 0.05, step, longest, 1, 10))
    if not show:                                  # 'file' mode, or nothing to decide: no window
        fit_text_blocks(fig, blocks)
        _save(fig, save_to, logger)
        plt.close(fig)
        return {}
    confirmed = {}
    done = Button(fig.add_axes([0.85, 0.02, 0.12, 0.05]), 'Done')
    done.on_clicked(lambda _event: (confirmed.setdefault('yes', True), plt.close(fig)))
    blocks.append(text_block([done.label], 0.10, 0.04, 12))
    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('pick_event', on_pick)
    refit = fit_text_blocks(fig, blocks)
    _save(fig, save_to, logger)                   # saved before, in case the window is closed
    fit_to_screen(fig)                           # a laptop screen may be smaller than the figure
    refit()                                       # a window not shown yet sends no resize event
    plt.show(block=True)
    _save(fig, save_to, logger)                   # and again, with the decisions on it
    if not confirmed:
        if logger:
            logger.info('Window closed without pressing Done: no electrode name decided')
        return {}
    if logger:
        refused = [index for index, value in state.items() if value != 'yes']
        n_ignored = sum(value == 'ignored' for value in state.values())
        logger.info(f'{n - len(refused)} proposal(s) validated, {len(refused)} refused in the window '
                    f'({n_ignored} of them with both electrodes ignored); '
                    f'{len(paired) // 2} pair(s) made by hand, {len(boxes) - len(paired)} electrode(s) in '
                    f'one file only ignored')
    decisions = dict(state)
    for index in boxes:
        decisions[index] = ('pair', paired[index][0]) if index in paired else 'ignored'
    return decisions


# ======================================================================
# Resolution
# ======================================================================

def _recording_electrodes(rec_names, naming, aliases):
    """{electrode: contact numbers} of a recording, each electrode validated under another name
    (validated_aliases) counted under its anatomy name."""
    electrodes = {}
    for electrode, numbers in electrodes_of(rec_names, naming).items():
        target = aliases.get(electrode, electrode)
        electrodes[target] = sorted(set(electrodes.get(target, [])) | set(numbers))
    return electrodes


def _anatomy_electrodes(anat, naming, rec_electrodes):
    """{electrode: contact numbers} of the anatomy file, an electrode holding several leads numbered
    by their hundreds split into one electrode per lead (seegma.naming.split_leads: L101, L201 ->
    L1xx, L2xx)."""
    return split_leads(electrodes_of(anat['Contact'], naming), rec_electrodes)


def check_names_decided(log_path, rec_names, anat, names_table, rules, renamed=False):
    """Stop when an electrode of a recording is neither in the anatomy file nor decided - the check
    made instead of resolve_electrode_names once the names are decided.

    The names are decided in the first pass of step01, on every recording of the subject at once;
    nothing after it may decide them again, nor redraw the figure that records the decision. Two
    checks follow:
      - step01, on each recording it copies (renamed=False): every electrode of the recording is
        an electrode of the anatomy, under its own name or through a pair validated in the table,
        or is ignored there (it is then left out of the copy);
      - step04, on the EDF copy (renamed=True): the copy names its contacts the anatomy's way
        (anatomy_names), so every electrode of the copy is an electrode of the anatomy, as named.
        One that is not means the copy was made with other names - before a pair was validated,
        or by a version of step01 that kept the recording's names - and the step stops, saying to
        copy the recording again, rather than leave its contacts without coordinates.
    An electrode of the anatomy missing from a recording is not a question: the recordings of a
    subject need not all hold every electrode, and its absence takes nothing from the others.

    `anat` is the anatomy as read (anatomy.load_anat_table). `rules`: the channel rules
    (channels.ChannelRules: naming).
    """
    logger = setup_logger('functions - check_names_decided', log_path)
    table = read_names_table(names_table)
    aliases = {} if renamed else validated_aliases(table)
    rec_electrodes = _recording_electrodes(rec_names, rules.naming, aliases)
    anat_electrodes = _anatomy_electrodes(anat, rules.naming, rec_electrodes)
    ignored = {r for r, a, v in zip(table['recording'], table['anatomy'], table['validated'])
               if v == 'ignored' and r and not a}
    undecided = sorted(e for e in rec_electrodes if e not in anat_electrodes
                       and (renamed or e not in ignored))
    if not undecided:
        logger.info(f'Electrode names: every electrode of the {"copy" if renamed else "recording"} '
                    f'is decided in {names_table}')
        return
    if renamed:
        message = (f'The EDF copy has channels on electrodes the anatomy file does not name: '
                   f'{undecided}. step01 writes the copy with the names of the anatomy file (a pair '
                   f'validated in {names_table} renames the recording electrode): '
                   f'this copy was made with other names - before the pair was validated, or by a '
                   f'version of step01 that kept the names of the recording. Delete the EDF copy and '
                   f'run step01 again (then step03 for the bad channels, and this step).')
    else:
        message = (f'Electrode names not decided in {names_table}: in the recording '
                   f'only {undecided}. They are decided in the first pass of step01, on every '
                   f'recording of the subject: run step01 again.')
    logger.error(message)
    raise ValueError(message)


def positions_in_common(named, anat):
    """(space, positions of `named`, positions of `anat`): the contact positions of the two tables in
    the first space both hold (NATIVE_COLUMNS, then TEMPLATE_COLUMNS), each an N x 3 array; None when
    they share none."""
    for space, columns in (("the patient's T1", NATIVE_COLUMNS), ('MNI', TEMPLATE_COLUMNS)):
        found = [next((c for c in columns if c in table.columns), None) for table in (named, anat)]
        if all(found):
            return (f'{space} ({found[0]} / {found[1]})', parse_coordinates(list(named[found[0]])),
                    parse_coordinates(list(anat[found[1]])))
    return None


def position_proposals(logger, named, anat, naming, rec_electrodes, anat_electrodes):
    """The pairs the positions of the contacts propose, when a table names the electrodes as the
    recording does and holds their positions (`named`, the preproc table's `recording_anat_file`).

    `rec_electrodes`: {electrode: contact numbers} of the recordings, `anat_electrodes` those of the
    anatomy. Returns (proposals, positioned): {recording electrode: PositionPair} of the pairs to propose
    (seegma.naming.pair_by_position, PositionPair.proposable), and the recording electrodes the
    positions speak for - every one `named` places - which are not proposed by name: when the positions
    say an electrode lies nowhere near the one its name resembles, its name is not evidence. Logged:
    the space compared, an electrode named alike in both files whose contacts lie on another electrode
    of the anatomy (its contacts would take that one's positions), and an electrode the positions pair
    without proposing it (numbered otherwise, spread over several anatomy electrodes), to pair by hand.
    Nothing is proposed when the two tables share no space, or when fewer than POSITION_MIN_SHARE of
    the contacts find one another: they are then not in one space.
    """
    common = positions_in_common(named, anat)
    if common is None:
        logger.warning(f'The table named like the recording has no contact positions in a space the '
                       f'anatomy file has too ({NATIVE_COLUMNS + TEMPLATE_COLUMNS}): no pair proposed '
                       f'from positions, only from names.')
        return {}, set()
    space, named_xyz, anat_xyz = common
    pairs, share = pair_by_position(list(named['Contact']), named_xyz, list(anat['Contact']), anat_xyz,
                                    naming)
    if share < POSITION_MIN_SHARE:
        logger.warning(f'Only {share:.0%} of the contacts of the recording_anat_file table lie within '
                       f'{POSITION_MAX_MM:g} mm of an anatomy-file contact in {space}: the two tables are '
                       f'not in one space (two T1s, two normalisations, or T1 positions in an MNI column). '
                       f'Pairs proposed from names only.')
        return {}, set()
    logger.info(f'Contacts paired by position, in {space}: {share:.0%} of those of the table named like '
                f'the recording, within {POSITION_MAX_MM:g} mm')
    positioned = {p.recording for p in pairs} & set(rec_electrodes)
    proposals, aside = {}, []
    for pair in pairs:
        if pair.recording not in rec_electrodes:
            continue
        if pair.recording in anat_electrodes:
            if pair.proposable and pair.anatomy != pair.recording:
                logger.warning(f'{pair.recording} is named alike in the recording and the anatomy file, '
                               f'but the contacts of the recording_anat_file table lie on '
                               f'{pair.anatomy} of the anatomy ({pair.describe()}): its contacts will take '
                               f'the positions of the anatomy\'s {pair.recording}. Check the two files.')
            continue
        if not pair.proposable or pair.anatomy not in anat_electrodes:
            if pair.anatomy not in anat_electrodes:
                why = 'a lead of an electrode numbered by hundreds'
            elif pair.shift != 0:
                why = f'contact k of the recording is contact k{pair.shift:+d} of the anatomy'
            elif pair.paired < max(2, POSITION_MIN_SHARE * pair.contacts):
                why = 'too few of its contacts found'
            else:
                why = 'its contacts spread over several electrodes, or numbers, of the anatomy'
            aside.append(f'{pair.recording} ~ {pair.anatomy} ({pair.describe()}; {why})')
            continue
        proposals[pair.recording] = pair
    # an anatomy electrode the positions give to two recording electrodes is proposed for neither
    taken = Counter(p.anatomy for p in proposals.values())
    for recording in [r for r, p in proposals.items() if taken[p.anatomy] > 1]:
        pair = proposals.pop(recording)
        aside.append(f'{recording} ~ {pair.anatomy} ({pair.describe()}; another electrode lies there too)')
    if aside:
        logger.warning(f'Electrodes the positions pair but do not propose, to pair by hand if right: '
                       f'{"; ".join(aside)}')
    return proposals, positioned


def resolve_electrode_names(log_path, recordings, anat, names_table, rules, locked=None, named=None):
    """Propose the pairs of unmatched electrodes and get them decided, per cfg.anat_name_matching -
    and show, every time, where every electrode of the recordings and of the anatomy stands.

    recordings: the channels the anatomy is supposed to describe, of EVERY recording of the subject
    step01 is about to copy, as {label: channel names} - a plain list of names for a single one.
    They are decided together, in one window or one table: an electrode one recording spells
    otherwise (LTP_OCC where the others write LTP) is proposed for its anatomy electrode like any
    other, and several recording names may be validated for one anatomy electrode. The labels name
    the recordings in the `recordings` column of the table, and in the figure an electrode missing
    from some of them is shown with how many hold it ('2/3'). anat: the anatomy table as read
    (anatomy.load_anat_table). names_table: the table of the decisions (names_table_path). rules: the
    channel rules (channels.ChannelRules: naming, name_matching). Returns True when a pair was validated or made by hand now.

    An electrode left in one file only is written to the decisions table too, one side empty, and
    has to be seen once: it opens the window, where it is either paired by hand with an electrode of
    the other file (a validated pair, paired_by 'manual') or IGNORED ('ignored' in the validated column).
    The filler channels of an amplifier (C1..C256) are one of them, never proposed for their count.
    On the anatomy side, that is an electrode NO recording holds: one missing from some recordings
    only is matched in the others, and only shown. The figure is saved whenever something is
    decided, and once, with the whole picture, when nothing is: a figure already written is never
    redrawn just to say that nothing changed.

    `locked`: whether the names may no longer be decided anew - step01 passes True once an EDF copy
    of the subject exists, its channels selected and named from the decisions. A recording that then
    needs a new decision stops the step (see the module docstring). Left None, the names are locked
    once the table or the figure exists.

    `named`: a table naming the electrodes as the recordings do, with the positions of their contacts
    (read_anat_table; the preproc table's `recording_anat_file`), or None. Its electrodes are paired with
    those of the anatomy by the positions of their contacts (position_proposals), ahead of the names:
    'position' in the paired_by column, how many contacts were found and how far apart in `positions`.
    The electrodes it places are not proposed by name.
    """
    logger = setup_logger('functions - resolve_electrode_names', log_path)
    if not isinstance(recordings, dict):
        recordings = {'': list(recordings)}
    table = read_names_table(names_table)
    if table.attrs.get('settled'):                  # pairs marked `ignored` by hand: written as what they mean
        _write_names_table(table, names_table)
    aliases = validated_aliases(table)
    per_recording = {label: _recording_electrodes(names, rules.naming, aliases)
                     for label, names in recordings.items()}
    rec_electrodes = {}
    for electrodes in per_recording.values():
        for electrode, numbers in electrodes.items():
            rec_electrodes[electrode] = sorted(set(rec_electrodes.get(electrode, [])) | set(numbers))
    anat_electrodes = _anatomy_electrodes(anat, rules.naming, rec_electrodes)
    n_recordings = len(per_recording)

    def holding(electrode):
        """The labels of the recordings holding this electrode."""
        return [label for label, electrodes in per_recording.items() if electrode in electrodes]

    only_rec = {e: n for e, n in rec_electrodes.items() if e not in anat_electrodes}
    # an anatomy electrode some recording lacks may be the one it spells otherwise: proposable; one
    # no recording holds is in the anatomy only, to be seen
    missing = {e: n for e, n in anat_electrodes.items() if len(holding(e)) < n_recordings}
    only_anat = {e: n for e, n in anat_electrodes.items() if e not in rec_electrodes}
    if locked is None:
        # decided at an earlier recording: either file says so - the table when there was something
        # to record, the figure always (the table is not written empty)
        locked = os.path.isfile(names_table) or \
            os.path.isfile(proposals_figure_path(log_path, names_table))

    def is_pair(row):
        return bool(row['recording']) and bool(row['anatomy'])

    def undecided(row):
        return is_pair(row) and row['validated'] not in ('yes', 'no') \
            and row['recording'] in only_rec and row['anatomy'] in missing

    def pending_of(table):
        return table[table.apply(undecided, axis=1)] if len(table) else table

    pending = pending_of(table)
    busy = set(pending['recording']) | set(pending['anatomy'])
    # the pairs already decided, validated or refused: drawn again in the figure of a run without a window
    decided_pairs = table[(table['recording'] != '') & (table['anatomy'] != '')
                          & table['validated'].isin(['yes', 'no'])]
    refused = {(r, a) for r, a, v in zip(table['recording'], table['anatomy'], table['validated'])
               if v == 'no'}
    # An anatomy electrode may be proposed for several recording names, one per spelling, as long as
    # no recording holds two of them side by side (they would be two electrodes): the proposals are
    # made in rounds, each anatomy electrode remembering the recordings it is already found in
    covered = {a: set(holding(a)) for a in missing}
    for r, a in zip(pending['recording'], pending['anatomy']):
        covered.setdefault(a, set()).update(holding(r))
    # an electrode ignored once (alone, or with the pair it was refused in) is not proposed again
    skipped = {e for r, a, v in zip(table['recording'], table['anatomy'], table['validated'])
               if v == 'ignored' for e in (r, a) if e}
    remaining = {e: n for e, n in only_rec.items() if e not in busy and e not in skipped}
    proposable = {a: n for a, n in missing.items() if a not in skipped}
    proposals = []                          # (recording, anatomy, name similarity, PositionPair or None)
    if named is not None and remaining:
        by_position, positioned = position_proposals(logger, named, anat, rules.naming, rec_electrodes,
                                                     anat_electrodes)
        for r, pair in sorted(by_position.items()):
            a = pair.anatomy
            if r not in remaining or (r, a) in refused:
                continue
            if a in proposable and len(covered[a]) < n_recordings and not set(holding(r)) & covered[a]:
                proposals.append((r, a, name_similarity(r, a), pair))
                covered[a] |= set(holding(r))
                del remaining[r]
            else:
                logger.warning(f'The positions place {r} on {a} of the anatomy ({pair.describe()}), which '
                               f'the recordings already hold under its own name or a validated one: not '
                               f'proposed. Check the two files.')
        remaining = {r: n for r, n in remaining.items() if r not in positioned}
    while remaining:
        found = [(r, a, s) for r, a, s in propose_matches(
                     remaining, {a: n for a, n in proposable.items() if len(covered[a]) < n_recordings}, refused)
                 if not set(holding(r)) & covered[a]]
        if not found:
            break
        for r, a, s in found:
            proposals.append((r, a, s, None))
            covered[a] |= set(holding(r))
            del remaining[r]
    # one figure for every proposal, written with the run (below), not one thumbnail per pair next to
    # the patient's anatomy file: that folder holds the data, and a picture of a decision is not data
    figure_path = proposals_figure_path(log_path, names_table)

    def held_by(electrode):
        """The `recordings` column: the recordings holding a recording electrode, when there are several."""
        return '; '.join(holding(electrode)) if n_recordings > 1 else ''

    new_rows = []
    for recording, anatomy, similarity, pair in proposals:
        new_rows.append(dict(recording=recording, anatomy=anatomy, name_similarity=f'{similarity:.2f}',
                             paired_by='position' if pair else 'proposal',
                             positions=pair.describe() if pair else '',
                             contacts_recording=str(len(only_rec[recording])),
                             contacts_anatomy=str(len(missing[anatomy])),
                             recordings=held_by(recording),
                             figure=os.path.basename(figure_path), validated=''))
    if new_rows and not locked:
        logger.info(f'{len(new_rows)} electrode name(s) proposed in {names_table}: '
                    f'{[(r["recording"], r["anatomy"]) for r in new_rows]}')

    # The electrodes left in one file only once the proposals are made: a row each, one side empty
    in_pairs = busy | {r['recording'] for r in new_rows} | {r['anatomy'] for r in new_rows}
    known_single = {(r, a) for r, a in zip(table['recording'], table['anatomy']) if not (r and a)}
    for side, electrodes in (('recording', only_rec), ('anatomy', only_anat)):
        for electrode in sorted(e for e in electrodes if e not in in_pairs):
            key = (electrode, '') if side == 'recording' else ('', electrode)
            if key in known_single:
                continue
            count = str(len(electrodes[electrode]))
            new_rows.append(dict(recording=key[0], anatomy=key[1], name_similarity='', paired_by='', positions='',
                                 contacts_recording=count if side == 'recording' else '',
                                 contacts_anatomy=count if side == 'anatomy' else '',
                                 recordings=held_by(electrode) if side == 'recording' else '',
                                 figure=os.path.basename(figure_path), validated=''))
    if new_rows and locked:
        # the names were decided before a copy of the subject was made, and this recording names its
        # electrodes differently: nothing is decided again under a copy made from the decisions
        pairs = [f"{r['recording']} -> {r['anatomy']}" for r in new_rows if r['recording'] and r['anatomy']]
        rec_only = [r['recording'] for r in new_rows if r['recording'] and not r['anatomy']]
        anat_only = [r['anatomy'] for r in new_rows if r['anatomy'] and not r['recording']]
        found = [part for part in (f'new pair(s) to decide {pairs}' if pairs else '',
                                   f'in the recording only {rec_only}' if rec_only else '',
                                   f'in the anatomy only {anat_only}' if anat_only else '') if part]
        message = (f'The electrode names of this recording differ from those decided for this subject '
                   f'in {names_table}: {"; ".join(found)}. They were decided when the '
                   f'first EDF copies of the subject were made, which were selected and named from '
                   f'them. To decide them again with every recording of the subject, delete its EDF '
                   f'copies and run step01 again: its recordings are then decided together, the '
                   f'decisions already in the table kept.')
        logger.error(message)
        raise NamesToDecide(message)
    if new_rows:
        table = pd.concat([table, pd.DataFrame(new_rows)], ignore_index=True)
        _write_names_table(table, names_table)
    elif list(table.columns) != NAME_COLUMNS:
        # a table written by an earlier version (regions_anatomy, 'manual' in name_similarity, no
        # `recordings`): brought up to date, its decisions unchanged
        _write_names_table(table, names_table)
    pending = pending_of(table)
    busy = set(pending['recording']) | set(pending['anatomy'])
    # the pairs already decided, validated or refused: drawn again in the figure of a run without a window
    decided_pairs = table[(table['recording'] != '') & (table['anatomy'] != '')
                          & table['validated'].isin(['yes', 'no'])]

    def still_alone(row):
        """A one-sided row whose electrode is still in one file only, and in no pending pair."""
        if row['recording'] and not row['anatomy']:
            return row['recording'] in only_rec and row['recording'] not in busy
        if row['anatomy'] and not row['recording']:
            return row['anatomy'] in only_anat and row['anatomy'] not in busy
        return False

    alone = table[table.apply(still_alone, axis=1)] if len(table) else table
    to_see = alone[alone['validated'] != 'ignored']

    # The whole picture, for the right-hand panel of the figure. An electrode the recordings name
    # otherwise than the anatomy, through a pair validated earlier, is listed as matched, under the
    # anatomy's name then the recordings' ('LTPOCC=LTP/LTP_OCC'); one some recordings lack says how
    # many hold it ('2/3')
    names_of = {}
    for recording, anatomy in aliases.items():
        names_of.setdefault(anatomy, []).append(recording)

    def shown(electrode):
        held = len(holding(electrode))
        name = f'{electrode}={"/".join(sorted(names_of[electrode]))}' if electrode in names_of else electrode
        return name + (f' {held}/{n_recordings}' if held < n_recordings else '')

    matched = [(shown(e), len(rec_electrodes[e]), len(anat_electrodes[e]))
               for e in sorted(set(rec_electrodes) & set(anat_electrodes))]
    unpaired = {'recording': [], 'anatomy': []}
    for index, row in alone.iterrows():
        side = 'recording' if row['recording'] else 'anatomy'
        name = row[side]
        detail = f'{len((only_rec if side == "recording" else only_anat)[name])} contacts'
        if side == 'recording' and len(holding(name)) < n_recordings:
            detail += f', {len(holding(name))}/{n_recordings} recordings'
        if side == 'anatomy':
            common = Counter(r for _c, r in regions_of(anat, name, rules.naming)[0]).most_common(1)
            detail += f', {common[0][0][:22]}' if common else ''
        unpaired[side].append((index, name, detail, 'ignored' if row['validated'] == 'ignored' else ''))
    overview = {'matched': matched, 'unpaired': unpaired, 'recordings': n_recordings}
    # one name, so nothing to decide - but contacts recorded with no anatomy have no coordinates and are
    # dropped (contacts the anatomy lists and the recording lacks are not recorded: the usual case)
    differ = [f'{name} ({n_rec} contacts in the recording, {n_anat} in the anatomy)'
              for name, n_rec, n_anat in matched if n_rec > n_anat]
    if differ:
        logger.warning(f'Electrodes with more contacts in the recording than in the anatomy file: '
                       f'{"; ".join(differ)}. The contacts the anatomy lacks are left out of the copy '
                       f'(see {figure_path})')

    if pending.empty and to_see.empty:
        # nothing to decide: the figure is drawn once, as the record of where the electrodes stood
        # when this recording was copied - never over a figure that already records a decision.
        # In 'file' mode the decisions were written in the table after the figure was drawn: it is
        # drawn again then, with the pairs in the state the table gives them
        edited = (rules.name_matching == 'file' and len(decided_pairs) and os.path.isfile(figure_path)
                  and os.path.getmtime(names_table) > os.path.getmtime(figure_path))
        if edited or not os.path.isfile(figure_path):
            ask_all(anat, pending, rules.naming, logger, save_to=figure_path, show=False, overview=overview,
                    decided=decided_pairs)
        return False

    pairs = '; '.join(f'{r} -> {a} ({nr} / {na} contacts)' for r, a, nr, na in
                      zip(pending['recording'], pending['anatomy'], pending['contacts_recording'],
                          pending['contacts_anatomy']))
    single = ', '.join(r or a for r, a in zip(to_see['recording'], to_see['anatomy']))
    parts = []
    if pairs:
        parts.append(f'{pairs} (recording -> anatomy, contacts in the recording / in the anatomy: write yes, no, '
                     f'or ignored in the "validated" column; ignored refuses the pair and drops both electrodes)')
    if single:
        parts.append(f'{single} (in one file only: write ignored in the "validated" column once seen, '
                     f'or pair two of them by hand in a new row, recording and anatomy filled in, '
                     f'validated yes)')
    message = (f'Electrode names to decide in {names_table}: {"; ".join(parts)}. Look '
               f'at {figure_path} - the regions of the contacts, not only the names - then run the '
               f'step again.')
    if rules.name_matching == 'file':
        ask_all(anat, pending, rules.naming, logger, save_to=figure_path, show=False, overview=overview,
                decided=decided_pairs)
        logger.error(message)
        raise NamesToDecide(message)

    decided = ask_all(anat, pending, rules.naming, logger, save_to=figure_path, overview=overview)
    logger.info(f'Electrode name proposals and their decisions: {figure_path}')
    if not decided:
        # the window was closed without Done: stop as 'file' mode does, rather than carry on with an
        # anatomy whose electrodes are half matched
        logger.error(message)
        raise NamesToDecide(message)
    manual, merged = [], set()
    for index, answer in decided.items():
        if index in pending.index:
            table.loc[index, 'validated'] = answer
            logger.info(f'{table.loc[index, "recording"]} -> {table.loc[index, "anatomy"]}: '
                        f'{ {"yes": "validated", "no": "refused", "ignored": "refused, both electrodes ignored"}[answer] }')
        elif answer == 'ignored':
            table.loc[index, 'validated'] = 'ignored'
            logger.info(f'{table.loc[index, "recording"] or table.loc[index, "anatomy"]} (in one file '
                        f'only): ignored')
        elif table.loc[index, 'recording']:             # a pair made by hand, taken from its recording side
            other = answer[1]
            recording, anatomy = table.loc[index, 'recording'], table.loc[other, 'anatomy']
            manual.append(dict(recording=recording, anatomy=anatomy,
                               name_similarity=f'{name_similarity(recording, anatomy):.2f}',
                               paired_by='manual', positions='',
                               contacts_recording=table.loc[index, 'contacts_recording'],
                               contacts_anatomy=table.loc[other, 'contacts_anatomy'],
                               recordings=table.loc[index, 'recordings'],
                               figure=os.path.basename(figure_path), validated='yes'))
            merged |= {index, other}
            logger.info(f'{recording} -> {anatomy}: paired by hand')
    # the two one-sided rows of a pair made by hand give way to the pair itself
    table = table.drop(index=list(merged))
    if manual:
        table = pd.concat([table, pd.DataFrame(manual)], ignore_index=True)
    table = settle_ignored_pairs(table)
    _write_names_table(table, names_table)
    return bool(manual) or any(decided.get(i) == 'yes' for i in pending.index)
