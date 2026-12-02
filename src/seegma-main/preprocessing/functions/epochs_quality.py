"""Step06: rejection of the bad epochs of a task (a night: night_quality.py, which uses the
numbered decisions and the IEDs of this module).

What step06 does, in the order it does it (see step06_check_epochs_quality.py):

    step05_epoch_files      the epochs files step05_B wrote for this run: the bipolar signal and one
                            per band of cfg.freqs and normalisation of cfg.baseline_mode
    inspected_file          the envelope step06 reads for the trials of the run (its table, its
                            clean epochs): the highest of cfg.freqs, first normalisation
    plot_decision_figures   the figures of a decision: the evoked response on the bipolar signal
                            beside the proposal, and the response in each envelope, one file each
    propose_bad_epochs      the epochs out of bounds on at least cfg.bad_epochs_artefact_share of the
                            channels that do not respond, judged on the bipolar signal (broadband),
                            not the envelope
    ied_epochs              the epochs holding an interictal discharge (IED) on at least
                            cfg.bad_epochs_ied_share of their channels, detected on the bipolar
                            channels of the run (ied_detection.bipolar_ieds)
    inspect_epochs          the MNE viewer on the bipolar signal, the proposed epochs already
                            rejected and the channels holding an IED in red: click to keep one, or
                            to reject another
    session_number          the number of the decision: that of the same settings, else the next of
                            epochs, else the next
    write_clean_epochs      every file of step05_B without the rejected epochs, so that they all keep
                            the same trials, under the number of the decision

The proposal must not see the response, or it removes the trials that respond most. The former rule
(the mean envelope over the channels above 1.3 times the mean of all the epochs, at any time) did:
on a simulated session with 5 responsive channels out of 12, it proposed two thirds of the clean
trials, those with the largest responses (22.7 against 9.7 uV of high gamma for the trials kept).

The proposal is therefore made on the bipolar signal of step05_B, before any envelope, with
seegma.preprocess.reject_trials: a channel is out of bounds in an epoch when its peak absolute
amplitude exceeds that channel's median over the epochs plus 6 robust SD. An artefact of the epoch
(movement, muscle, amplifier saturation) puts many channels out at once. A response does too on the
channels that respond, when it carries a large evoked potential: so those channels do not vote. A
channel responds when its average over the epochs (its evoked response) is more than EVOKED_RATIO
times larger, in RMS, after the stimulus than before it; an epoch is proposed when at least
cfg.bad_epochs_artefact_share of the OTHER channels are out of bounds (0.25 by default); the 6 robust
SD and the ratio of the evoked response are cfg.bad_epochs_robust_sd and
cfg.bad_epochs_evoked_ratio. On the
simulated session, with evoked potentials up to 1 mV, every artefact was proposed and no clean trial,
the largest responses included (tests/test_step06_proposal.py). A response that is not phase-locked
(induced) has no evoked response, and its channels keep their vote; the viewer is there for what
the proposal misses.

An epoch is proposed too when an interictal epileptiform discharge (IED) falls in it on at least
cfg.bad_epochs_ied_share of its channels (0.1 by default), detected by step06 itself on the bipolar
channels of the run, those the epochs are judged and shown on (ied_detection.py). An IED is local, so
counting a share of the channels rather than any channel keeps the sporadic detections of a large
montage from proposing nearly every epoch. The table says why each epoch was proposed (`reason`).

Each decision has a NUMBER, shared by the runs of a session (session_number): <epochs>_bad_epochs-<NN>.tsv
holds it, one row per epoch (its index in the files of step05_B, its trial, its event, whether it was
proposed, whether it is rejected), and its .json how it was taken. <epochs>_bad_epochs.txt, the format
of the bad channels file, says which epochs each run of the step removed, and under which number:

    date: 2026-10-08 14:03:12 \t file 01 \t epochs removed: [3, 17, 42]

A number stands for the settings of a proposal: the same settings take it again, other settings the
next number of the session, and a table is never written over by another (settle_decision): the same
settings giving another table - corrected by eye, other stages - take the next number too. The epochs
left, <file>_clean-<NN>-epo.fif, are written once per set of epochs rejected: a decision rejecting the
same epochs as an earlier one reads its files, whose number its .json and its line of the bad epochs
file give (CleanEpochs; 'clean 03'). On a new run, the user is asked whether to keep the last decision
or to mark the epochs again; where no window can be shown (a server), they are proposed again and the
proposal applied - the earlier decisions stay beside it.
"""
import filecmp
from dataclasses import dataclass

from ._common import *  # shared imports (os, np, pd, mne, setup_logger, re, ...)
from seegma.dialogs import ask_yes_no
from seegma.io.epochs import decision_clean, decision_method, decision_sidecar_path, last_decision, set_decisions
from seegma.preprocess.baseline import check_baseline_modes
from seegma.preprocess.epochs import EVOKED_RATIO, ied_concentration, _channel_electrode
from ._cfg_defaults import check_freqs
from .paths import band_label
from seegma.version import stamp

__all__ = ['EPOCH_COLOR', 'PROPOSED_COLOR', 'IED_COLOR', 'CLEAN_SUFFIX', 'BadEpochSettings',
           'step05_epoch_files', 'inspected_file', 'inspect_epochs', 'bad_epochs_path', 'bad_epochs_log_path',
           'last_decision_path', 'write_decision_method', 'write_decision_sidecar',
           'number_of_decision', 'write_changed_decision', 'next_number', 'session_number', 'settle_decision',
           'settle_changed_decision', 'clean_number', 'decision_note', 'decision_log', 'decision_detection',
           'decision_settings', 'log_bad_epochs', 'read_bad_epochs', 'previous_bad_epochs',
           'write_bad_epochs', 'MODE_UNITS', 'plot_bad_epochs', 'plot_band_response', 'plot_decision_figures', 'plot_ied_epochs', 'artefact_excess',
           'artefact_epochs_figure', 'plot_artefact_epochs', 'decision_reasons', 'table_reasons',
           'clean_path',
           'write_clean_epochs']


# Colours of the epochs in the viewer: the others, and those proposed as bad; in red, the channels
# holding an IED in an epoch
EPOCH_COLOR = '#88543C'
PROPOSED_COLOR = '#F5753A'
IED_COLOR = '#D62728'


# Suffix of the files written without the rejected epochs: X-epo.fif -> X_clean-epo.fif
CLEAN_SUFFIX = '_clean'


@dataclass(frozen=True)
class BadEpochSettings:
    """How step06 proposes the bad epochs: the settings of cfg.py it gathers once
    (`settings = func.BadEpochSettings.from_cfg(cfg)`) and passes on.

    share         artefacts: an epoch is proposed when at least this share of the channels voting
                  are out of bounds (cfg.bad_epochs_artefact_share); None: no artefact proposed
    robust_sd     out of bounds: a peak above the channel's median over the epochs plus this many
                  robust SD (cfg.bad_epochs_robust_sd)
    evoked_ratio  a channel whose evoked response is this many times larger (RMS) after the stimulus
                  than before does not vote (cfg.bad_epochs_evoked_ratio)
    ied_share     IEDs: an epoch is proposed when at least this share of its channels hold an IED
                  (cfg.bad_epochs_ied_share); None: not looked for
    ied_margin    seconds added on each side of the epoch to look for those IEDs
                  (cfg.bad_epochs_ied_margin)
    min_artefact  without a task: a 30 s epoch is proposed when its windows out of bounds last
                  at least this many seconds (cfg.bad_epochs_min_artefact; night_quality)
    min_ied       without a task: a 30 s epoch is proposed when its windows of 1 s holding a
                  discharge last at least this many seconds (cfg.bad_epochs_min_ied)
    """
    share: object = None
    robust_sd: float = 6.0
    evoked_ratio: float = EVOKED_RATIO
    ied_share: object = None
    ied_margin: float = 0.0
    min_artefact: float = 1.0
    min_ied: float = 1.0

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of the configuration a step loaded (func.load_config)."""
        return cls(share=cfg.bad_epochs_artefact_share, robust_sd=cfg.bad_epochs_robust_sd,
                   evoked_ratio=cfg.bad_epochs_evoked_ratio, ied_share=cfg.bad_epochs_ied_share,
                   ied_margin=cfg.bad_epochs_ied_margin, min_artefact=cfg.bad_epochs_min_artefact,
                   min_ied=cfg.bad_epochs_min_ied)


def _epo(stem):
    return f'{stem}-epo.fif'


def step05_epoch_files(log_path, paths, freqs, baseline_mode):
    """{name: path} of the epochs files step05_B wrote for this run, in the order it wrote them:
    'raw', then '<band>_<mode>' for each band of `freqs` (cfg.freqs) and normalisation of
    `baseline_mode` (cfg.baseline_mode).

    Built from the cfg rather than found on disk, so that a file left by an older configuration is
    never taken for a current one. A missing file stops the step.
    """
    logger = setup_logger('functions - step05_epoch_files', log_path)
    files = {'raw': _epo(f"{paths['epochs']}_raw")}
    if not os.path.isfile(files['raw']):
        logger.error(f"{files['raw']} not found")
        raise FileNotFoundError(f"{files['raw']} not found: run step05_B first.")
    sfreq = mne.io.read_info(files['raw'], verbose='error')['sfreq']
    for sub_bands in check_freqs(log_path, freqs, sfreq):
        for mode in check_baseline_modes(baseline_mode):
            files[f'{band_label(sub_bands)}_{mode}'] = _epo(f"{paths['epochs']}_{band_label(sub_bands)}_{mode}")
    missing = [path for path in files.values() if not os.path.isfile(path)]
    if missing:
        logger.error(f'Epochs files of step05_B missing: {missing}')
        raise FileNotFoundError(f'{len(missing)} epochs file(s) of step05_B missing for the current '
                                f'cfg.freqs / cfg.baseline_mode: {missing}. Run step05_B again.')
    logger.info(f'{len(files)} epochs files of step05_B: {list(files)}', extra={'to_console': False})
    return files


def inspected_file(log_path, files):
    """(name, mode) of the envelope step06 reads for the trials of a run (the rows of its table, its
    clean epochs): the band of cfg.freqs reaching the highest frequency, in the first normalisation of
    cfg.baseline_mode. The figures show every envelope (plot_decision_figures)."""
    logger = setup_logger('functions - inspected_file', log_path)
    bands = [name for name in files if name != 'raw']
    top = max(bands, key=lambda name: float(re.match(r'band-([\d.]+)-([\d.]+)Hz', name).group(2)))
    mode = top.split('_', 1)[1]
    logger.info(f'Response shown for {top} ({os.path.basename(files[top])})', extra={'to_console': False})
    return top, mode


def _mark_bad_epochs(browser, indices):
    """Mark the epochs `indices` (their position in the browser) bad in `browser`, the epochs viewer
    of mne-qt-browser, as a click on them would: shown in its bad colour, and dropped on closing.
    Reads the inside of mne-qt-browser (browser.mne: bad_epochs, epoch_color_ref, overview_bar,
    traces), not its API: an AttributeError when they are not there - another version."""
    from matplotlib.colors import to_rgba_array
    state = browser.mne
    indices = np.asarray(indices, int)
    state.bad_epochs = sorted(set(state.bad_epochs) | set(state.inst.selection[indices].tolist()))
    state.epoch_color_ref[:, indices] = to_rgba_array(state.epoch_color_bad)
    state.overview_bar.update_bad_epochs()
    for trace in state.traces:
        trace.update_color()
        trace.update_data()


def inspect_epochs(log_path, epochs, proposed, touched=None, rejected=None):
    """The MNE viewer, the proposed epochs already marked bad, and in red the channels holding an
    IED in an epoch (`touched`, from ied_epochs): the user clicks an epoch to keep it - in orange
    then, a proposed epoch kept -, or to reject another one, then closes it. Returns a boolean
    array, True for each epoch rejected. `epochs` are the bipolar epochs of step05_B: what the
    proposal judges. `rejected`: the epochs marked bad when it opens instead of the proposal - an
    earlier decision kept, to review it (cfg.visual_inspection).

    With the browser of matplotlib rather than mne-qt-browser, or when the epochs cannot be marked
    in it, none is marked: the proposed ones are in orange, rejected only if clicked.

    Clicking a channel name would mark the whole channel bad: it is ignored here, a bipolar channel
    is not rejected at this step - mark the contact causing it in step03 and run step04-05 again.
    """
    from .night_baseline import _wait_closed
    logger = setup_logger('functions - inspect_epochs', log_path)
    shown = epochs.copy()
    shown.metadata = None          # the viewer only needs the signal; the index is kept below
    n_channels = len(shown.ch_names)
    if touched is None:
        touched = np.zeros((len(proposed), n_channels), bool)
    colors = [[IED_COLOR if ied else PROPOSED_COLOR if bad else EPOCH_COLOR for ied in row]
              for bad, row in zip(proposed, touched)]
    if mne.viz.get_browser_backend() != 'qt':
        logger.warning(f'Proposed epochs are marked bad in advance only with mne-qt-browser, not '
                       f'{mne.viz.get_browser_backend()!r}. In the window:\n'
                       '  click an epoch to reject it (proposed: orange; channels with an IED: red)\n'
                       '  close the window when done')
        shown.plot(scalings='auto', epoch_colors=colors, block=True)
    else:
        browser = shown.plot(scalings='auto', epoch_colors=colors, block=False)
        try:
            _mark_bad_epochs(browser, np.flatnonzero(proposed if rejected is None else rejected))
        except Exception as error:      # the inside of mne-qt-browser changed
            logger.warning(f'The epochs could not be marked bad in the viewer ({error!r}). In the window:\n'
                           '  click an epoch: reject it (proposed ones in orange)\n'
                           '  close the window when done')
        else:
            logger.info(f'Viewer open on the bipolar signal: the '
                        f'{"proposed epochs" if rejected is None else "epochs of the decision kept"} are already rejected '
                        '(in red); the channels holding an IED are in red. In the window:\n'
                        '  click a rejected epoch: keep it (orange then)\n'
                        '  click another epoch: reject it\n'
                        '  close the window when done')
        _wait_closed(browser)
    # selection: the epochs left, by their original index - those of `epochs` missing from it are
    # the ones clicked
    rejected = ~np.isin(epochs.selection, shown.selection)
    if shown.info['bads']:
        logger.warning(f'Channels clicked in the viewer ignored ({shown.info["bads"]}): a bipolar '
                       f'channel is not rejected at this step - mark the faulty contact in step03')
    logger.info(f'{int(rejected.sum())} epochs rejected in the viewer: {np.flatnonzero(rejected).tolist()}'
                f'; proposed but kept: {np.flatnonzero(proposed & ~rejected).tolist()}')
    return rejected


def bad_epochs_path(paths, number):
    """The table of decision `number` ('01'): <epochs>_bad_epochs-01.tsv."""
    return f"{paths['epochs']}_bad_epochs-{number}.tsv"


def bad_epochs_log_path(paths):
    """What each run of step06 removed, one line per run: <epochs>_bad_epochs.txt."""
    return f"{paths['epochs']}_bad_epochs.txt"


def _decision_numbers(paths):
    """The numbers of the decisions already written for this run, in order."""
    return set_decisions(paths['epochs'], None)


def last_decision_path(paths):
    """The table of the last decision of this run - the number of the last line of the bad epochs
    file, else the highest number (seegma.io.epochs.last_decision, the rule an analysis reads it by) -;
    None when the epochs were never marked."""
    number = last_decision(paths['epochs'], None)
    return None if number is None else bad_epochs_path(paths, number)


def write_decision_method(table_path, method):
    """Write beside the table of a decision of a night the scoring method whose stages it judged the
    epochs by (cfg.sleep_scoring_method; 'expert' without cfg.automatic_scoring)."""
    write_decision_sidecar(table_path, method)


def write_decision_sidecar(table_path, method=None, proposal=None, clean=None):
    """The .json beside the table of a decision: 'ScoringMethod', the scoring method whose stages it
    judged the epochs by (a night, a task recorded during sleep; left out for a task without - None),
    and 'Proposal', how the epochs were proposed (step06.SessionBounds.proposal: the bounds of each
    channel per stage over every run of the session, the thresholds). `proposal` None keeps the
    Proposal the .json holds: a decision kept as it was says how it was proposed then. `clean`: the
    number of the clean epochs of a task when they are those of an earlier decision (CleanEpochs,
    seegma.io.epochs.decision_clean). Nothing written when there is nothing to say."""
    path = decision_sidecar_path(table_path)
    content = {}
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            content = json.load(f)
    content.pop('ScoringMethod', None)
    content = {**({'ScoringMethod': method} if method else {}), **content}
    if proposal is not None:
        content['Proposal'] = proposal
    if clean is not None and clean != number_of_decision(table_path):
        content['CleanEpochs'] = clean
    if content:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(content, f, indent=2)


def number_of_decision(table_path):
    """The number of the decision whose table is `table_path`: '<...>_bad_epochs-03.tsv' -> '03'."""
    return re.search(r'_bad_epochs-(\d+)\.tsv$', table_path).group(1)


def write_changed_decision(log_path, kept, path, rejected):
    """The table `path` of a decision kept and changed in the viewer: the table `kept`, every column as
    it stands - the proposal is the one that decision was taken on, nothing is computed again -, but
    `rejected` and the reason of the epochs not proposed ('visual' when rejected by eye, as
    write_bad_epochs and write_night_bad_epochs give it, none when no more)."""
    logger = setup_logger('functions - write_changed_decision', log_path)
    table = pd.read_csv(kept, sep='	', dtype=str, keep_default_na=False)
    rejected = np.asarray(rejected, bool)
    table['reason'] = np.where(table['proposed'] == 'True', table['reason'], np.where(rejected, 'visual', ''))
    table['bad'] = rejected
    table.to_csv(path, sep='	', index=False)
    logger.info(f'Bad epochs written in {path}, from {os.path.basename(kept)}')


def next_number(decisions):
    """The next number of a session, whose runs `decisions` are (their paths): one above the highest
    of any of them, '01' for the first."""
    numbers = [int(n) for paths in decisions for n in _decision_numbers(paths)]
    return str(max(numbers, default=0) + 1).zfill(2)


def session_number(log_path, decisions, method, proposal):
    """The number of the decisions of this run of step06 on a session (`decisions`, the paths of each
    of its runs): that of a decision of any run taken with the same `proposal` (SessionBounds.proposal)
    and the same scoring method `method` (decision_method), else the next one. Chosen once for the
    session, so that its runs share it, those left out by --runs included."""
    logger = setup_logger('functions - session_number', log_path)
    wanted = json.loads(json.dumps(proposal))
    same = sorted({number for paths in decisions for number in _decision_numbers(paths)
                   if decision_method(bad_epochs_path(paths, number)) == method
                   and _sidecar(bad_epochs_path(paths, number)).get('Proposal') == wanted}, key=int)
    if same:
        logger.info(f'The settings of decision {same[0]}: that number again')
        return same[0]
    number = next_number(decisions)
    logger.info(f'New settings: number {number}')
    return number


def _sidecar(table_path):
    """The .json of a decision as a dict, {} when there is none."""
    path = decision_sidecar_path(table_path)
    if not os.path.isfile(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def settle_decision(log_path, paths, number, decisions, write):
    """(number, new) of the table of a decision of a run, `write(path)` writing it: `number`
    (session_number) when the run has no such table yet, or the very same one - nothing written then,
    `new` False -; the next number of the session (`decisions`) when it holds another: a table is
    never written over."""
    logger = setup_logger('functions - settle_decision', log_path)
    tsv = bad_epochs_path(paths, number)
    if not os.path.isfile(tsv):
        write(tsv)
        return number, True
    draft = f'{tsv}.new'
    write(draft)
    if filecmp.cmp(tsv, draft, shallow=False):
        os.remove(draft)
        logger.info(f'The same table as decision {number}: its files are left as they are')
        return number, False
    number = next_number(decisions)
    os.replace(draft, bad_epochs_path(paths, number))
    logger.info(f'The settings of an earlier decision, another table: a new decision, number {number}')
    return number, True


def settle_changed_decision(log_path, paths, kept, rejected, method, decisions):
    """(number, new) of a decision `kept` changed in the viewer (write_changed_decision): that of a
    decision of the run with the very same table and scoring method `method`, its files left as they
    are (`new` False), else the next number of the session (`decisions`)."""
    logger = setup_logger('functions - settle_changed_decision', log_path)
    draft = f'{kept}.new'
    write_changed_decision(log_path, kept, draft, rejected)
    for number in _decision_numbers(paths):
        path = bad_epochs_path(paths, number)
        if decision_method(path) == method and filecmp.cmp(path, draft, shallow=False):
            os.remove(draft)
            logger.info(f'The same table as decision {number}: that number again')
            return number, False
    number = next_number(decisions)
    os.replace(draft, bad_epochs_path(paths, number))
    logger.info(f'A new decision: number {number}')
    return number, True


def clean_number(log_path, paths, files, epochs, rejected):
    """The number of the clean epochs of a task already written for these `rejected` epochs of the
    same trials (read_bad_epochs), checked on disk: every file of step05_B (`files`) has them, and they
    hold the epochs left. None when they are to be written."""
    left = int(np.sum(~np.asarray(rejected, bool)))
    for number in _decision_numbers(paths):
        path = bad_epochs_path(paths, number)
        previous = read_bad_epochs(log_path, path, epochs, quiet=True)
        if previous is None or not np.array_equal(previous, rejected):
            continue
        clean = decision_clean(path)
        written = [clean_path(file, clean) for file in files.values()]
        if all(os.path.isfile(file) for file in written) and \
                len(mne.read_epochs(written[0], preload=False, verbose='error')) == left:
            return clean
    return None


def decision_note(proposal, paths=None):
    """The settings of a decision in a line, for the title of its figures: `proposal`, the Proposal
    of its .json. '' for a decision that does not record them. With `paths` (those of the run), a
    detection asked to be taken from step03 where it can says which it was for this run - 'IEDs
    taken from step03' or 'IEDs detected by step06' -, read in the .json of its detections
    (detection_source); without them, or that .json gone, the settings alone ('where it can')."""
    words = (('ArtefactShare', 'artefact share'), ('MinArtefact', 'min artefact'), ('RobustSd', 'robust SD'),
             ('IedShare', 'IED share'), ('IedMargin', 'IED margin'), ('MinIed', 'min IED'))
    parts = [f'{word} {proposal[key]:g}' for key, word in words if proposal.get(key) is not None]
    record = proposal.get('Detection') or {}
    detection = record.get('Description')
    source = detection_source(paths, record.get('Tag')) if detection and paths and record.get('FromStep03') else None
    if source:
        detection = detection.replace(', taken from step03 where it can', '') + (
            ', IEDs taken from step03' if source.startswith('step03') else ', IEDs detected by step06')
    return ', '.join(([detection] if detection else []) + parts)


def detection_source(paths, tag):
    """Where the IEDs of the detection `tag` of a run come from, as the .json of its detections says
    (bipolar_ieds: 'step03: <its file>' or 'step06'); None when it says nothing, or is not there."""
    from .ied_detection import bipolar_ied_paths
    if not tag or 'continuous' not in paths:
        return None
    sidecar = bipolar_ied_paths(paths, tag)['sidecar']
    try:
        with open(sidecar, encoding='utf-8') as f:
            return json.load(f).get('Source')
    except (OSError, ValueError):
        return None


def decision_log(paths):
    """The lines of the bad epochs file of a run, oldest first: [{'date', 'file', 'clean', 'removed',
    'settings'}], `file` the number of the decision, `clean` that of its clean epochs (its own without
    one), `removed` how many epochs it rejected. [] when the step never ran on it."""
    path = bad_epochs_log_path(paths)
    if not os.path.isfile(path):
        return []
    lines = []
    with open(path, encoding='utf-8') as f:
        for line in f.read().splitlines():
            fields = {}
            for field in (part.strip() for part in line.split('\t')):
                name, _, value = field.partition(': ' if ': ' in field else ' ')
                fields[name] = value
            if 'file' not in fields:
                continue
            removed = fields.get('epochs removed', '').strip('[]')
            lines.append({'date': fields.get('date', ''), 'file': fields['file'],
                          'clean': fields.get('clean', fields['file']),
                          'removed': len(removed.split(',')) if removed else 0,
                          'settings': fields.get('settings', '')})
    return lines


def detector_words(settings):
    """The detector a line of the bad epochs file names, in words (describe_detector), None when it
    names none: 'scoring=..., ied=aied (P(IED) > 0.7, montage car), bounds over...'."""
    found = re.search(r'\bied=(.+?\))(?:, |$)', settings or '')
    return found.group(1) if found else None


def decision_detection(paths, table_path):
    """(tag, description) of the detection the decision `table_path` was taken on: its tag, from its
    .json; for a decision older than that, the words of the last line of the bad epochs file that
    decided it (None, None when none does)."""
    record = (_sidecar(table_path).get('Proposal') or {}).get('Detection')
    if record:
        return record.get('Tag'), record.get('Description')
    number = number_of_decision(table_path)
    for line in reversed(decision_log(paths)):
        words = detector_words(line['settings'])
        if line['file'] == number and words:
            return None, words
    return None, None


def decision_settings(settings, ied=None, kept=None, changed=False):
    """What a run of step06 decided with, for its line of the bad epochs file: the settings of the
    proposal (`settings`, BadEpochSettings) and the detector of the IEDs (`ied`, IedDetection) -
    'bad_epochs_artefact_share=0.25, bad_epochs_robust_sd=6, ..., ied=aied (P(IED) > 0.7, montage car)' -, or, when the
    last decision was kept, `kept`: 'kept: <its table>', followed by ', changed in the viewer' when
    `changed` (reviewed with cfg.visual_inspection)."""
    from .ied_detection import describe_detector
    if kept:
        return f'kept: {os.path.basename(kept)}' + (', changed in the viewer' if changed else '')
    names = (('share', 'bad_epochs_artefact_share'), ('robust_sd', 'bad_epochs_robust_sd'),
             ('evoked_ratio', 'bad_epochs_evoked_ratio'), ('min_artefact', 'bad_epochs_min_artefact'),
             ('ied_share', 'bad_epochs_ied_share'), ('ied_margin', 'bad_epochs_ied_margin'),
             ('min_ied', 'bad_epochs_min_ied'))
    text = ', '.join(f'{cfg_name}={getattr(settings, field)!r}' for field, cfg_name in names)
    return text + (f', ied={describe_detector(ied)}' if ied is not None and settings.ied_share is not None else '')


def log_bad_epochs(log_path, paths, number, rejected, settings='', clean=None):
    """Add the line of this run to the bad epochs file (bad_epochs_log_path): the date, the number of
    the decision, `clean` the number of its clean epochs when it is not its own (a task), the epochs
    it removed (their index in the files of step05_B) and what it decided with (`settings`,
    decision_settings)."""
    logger = setup_logger('functions - log_bad_epochs', log_path)
    path = bad_epochs_log_path(paths)
    removed = ', '.join(str(i) for i in np.flatnonzero(rejected))
    with open(path, 'a', encoding='utf-8') as f:
        f.write(f"date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} \t file {number} \t "
                + (f"clean {clean} \t " if clean is not None and clean != number else '')
                + f"epochs removed: [{removed}]" + (f" \t settings: {settings}" if settings else '') + "\n")
    logger.info(f'Decision {number} written in {path}', extra={'to_console': False})


def read_bad_epochs(log_path, path, epochs, quiet=False):
    """The rejected epochs of an earlier run (boolean array), or None when its table does not match
    the epochs of step05_B any more (step05_B run again on other trials): they must be marked again.
    `quiet`: nothing logged when it does not match. `epochs` may be the table of the 30 s epochs of a
    night (night_quality.night_epochs): they match by their onsets then."""
    logger = setup_logger('functions - read_bad_epochs', log_path)
    table = pd.read_csv(path, sep='\t')
    if isinstance(epochs, pd.DataFrame):
        same = (len(table) == len(epochs) and 'onset' in table
                and np.allclose(table['onset'].to_numpy(float), epochs['onset'].to_numpy(float),
                                atol=1e-3))
    else:
        same = (len(table) == len(epochs) and 'trial' in table
                and (epochs.metadata is None or 'trial' not in epochs.metadata
                     or np.array_equal(table['trial'].to_numpy(), epochs.metadata['trial'].to_numpy())))
    if not same:
        if quiet:
            return None
        logger.warning(f'{path} does not match the epochs of step05_B any more (step05_B was run again): '
                       f'the epochs are marked again')
        return None
    return table['bad'].to_numpy(bool)


def previous_bad_epochs(log_path, path, epochs, visual_inspection=False, method=None):
    """The rejected epochs of an earlier run of this step, if the user chooses to keep them - asked
    before anything is computed for the run (step06.kept_night_decision, kept_task_decision); None
    when there are none, or they are to be marked again - always when no window can be shown
    (_common.can_show_windows): a step run again is run to apply its settings anew, and the earlier
    decision stays beside the new one, under its own number (session_number). Never those of a
    decision taken with the stages of another scoring method than `method` (a night: they were judged
    by other stages). `visual_inspection` (cfg.visual_inspection) only words the question: step06 then
    opens the viewer on a decision kept too, its epochs already bad - to check by eye a decision taken
    on a server."""
    logger = setup_logger('functions - previous_bad_epochs', log_path)
    if not path or not os.path.isfile(path):
        return None
    if decision_method(path) != method:
        logger.info(f'{os.path.basename(path)} was decided with the stages of {decision_method(path)!r}, not '
                    f'{method!r}: the epochs are marked again')
        return None
    previous = read_bad_epochs(log_path, path, epochs)
    if previous is None:
        return None
    if not can_show_windows():
        logger.info(f'Bad epochs of {path} found, and no window can be shown: proposed again with the '
                    f'settings of this run (the earlier decision kept beside it)')
        return None
    keep = not ask_yes_no(
        'Bad epochs already marked',
        f'{int(previous.sum())} epochs were already rejected for this run:\n'
        f'{np.flatnonzero(previous).tolist()}\n\n'
        f'Mark them again from the new proposal (viewer)?\nNo keeps those of {os.path.basename(path)}'
        f'{" (already bad in the viewer, which opens either way)" if visual_inspection else ""}.')
    if not keep:
        logger.info(f'Bad epochs of {path} found: marking them again')
        return None
    logger.info(f'Keeping the bad epochs of {path}: {np.flatnonzero(previous).tolist()}')
    return previous


def write_bad_epochs(log_path, path, epochs, proposed, rejected, share_out=None, ied_share=None,
                     reason=None, stage=None, judged=None):
    """One row per epoch of step05_B: its index, trial, event, the share of its channels out of bounds
    (propose_bad_epochs) and of those holding an IED (ied_epochs), whether it was proposed and why
    (proposal_reasons; 'visual' for an epoch rejected by eye without being proposed), whether it is
    rejected. For a task recorded during sleep, `stage` (the stage of each epoch, by the method of
    cfg.sleep_scoring_method) and `judged` (propose_bad_epochs with stages) come after the event."""
    logger = setup_logger('functions - write_bad_epochs', log_path)
    names = {code: name for name, code in epochs.event_id.items()}
    proposed, rejected = np.asarray(proposed, bool), np.asarray(rejected, bool)
    reason = np.full(len(epochs), '', dtype=object) if reason is None else np.asarray(reason, object)
    table = pd.DataFrame({
        'epoch': np.arange(len(epochs)),
        'trial': (epochs.metadata['trial'].to_numpy() if epochs.metadata is not None
                  and 'trial' in epochs.metadata else np.full(len(epochs), -1)),
        'event': [names.get(code, str(code)) for code in epochs.events[:, 2]],
        **({} if stage is None else {'stage': ['n/a' if pd.isna(v) else v for v in stage],
                                     'judged': np.asarray(judged, bool)}),
        'share_out': (np.round(share_out, 3) if share_out is not None
                      else np.full(len(epochs), np.nan)),
        'ied_share': (np.round(ied_share, 3) if ied_share is not None
                      else np.full(len(epochs), np.nan)),
        'proposed': proposed,
        'reason': np.where(rejected & ~proposed, 'visual', reason),
        'bad': rejected,
    })
    table.to_csv(path, sep='\t', index=False)
    logger.info(f'Bad epochs written in {path}')


# Unit of each normalisation of cfg.baseline_mode, and its value at the baseline
# ('log' has none: the plot then centres each channel on its own pre-stimulus mean)
MODE_UNITS = {'ratio': ('ratio to baseline', 1.0), 'db': ('dB', 0.0), 'db_block': ('dB', 0.0),
              'pct': ('% change', 0.0), 'log': ('dB, no baseline', None)}


def _response_map(fig, ax, epochs, rejected, unit, centre, reference, title, scale=1.0, responding=None):
    """The response of each channel of `epochs` (rows, in the order of the files: electrode by
    electrode, step05_B montage_channels), averaged over the epochs KEPT, centred on `centre`; with
    `centre` None, each channel against its own pre-stimulus mean. `responding`: the channels that
    do not vote (evoked_ratio), their names in grey."""
    times, n_ch = epochs.times, len(epochs.ch_names)
    if rejected.all():
        ax.text(0.5, 0.5, 'every epoch rejected', ha='center', va='center', transform=ax.transAxes)
    else:
        response = epochs.get_data(copy=False)[~rejected].mean(axis=0) * scale
        if centre is None:
            response = response - response[:, times < 0].mean(axis=1, keepdims=True)
            centre, reference = 0.0, "each channel's pre-stimulus mean"
        span = np.percentile(np.abs(response - centre), 99) or 1.0
        im = ax.imshow(response, aspect='auto', origin='upper', cmap='RdBu_r',
                       extent=(times[0], times[-1], n_ch - 0.5, -0.5),
                       vmin=centre - span, vmax=centre + span, interpolation='nearest')
        fig.colorbar(im, ax=ax, label=f'mean over the epochs kept ({unit}; {centre:g} = {reference})', pad=0.01)
    ax.axvline(0, color='k', lw=0.8, ls=':')
    ax.set_yticks(np.arange(n_ch))
    ax.set_yticklabels(epochs.ch_names, fontsize=6)
    if responding is not None:
        for label, resp in zip(ax.get_yticklabels(), responding):
            if resp:
                label.set_color('0.6')
    ax.set(xlabel='time (s)', ylabel='channel', title=f'{title}, {int((~rejected).sum())} epochs kept')


def plot_bad_epochs(log_path, broadband, share_out, threshold, proposed, rejected, path,
                    ied_share=None, ied_threshold=None, note='', responding=None, reason=None):
    """Left: the evoked response of each channel on the bipolar signal of step05_B (`broadband`, that
    of the proposal), averaged over the epochs KEPT, in uV against its pre-stimulus mean - a large
    artefact left in a kept epoch stands out as a sharp peak; the channels that respond (`responding`,
    one per channel: evoked_responding) and so do not vote, their names in grey. The response of each
    envelope is in its own figure (plot_band_response). Right: the share of the channels out of
    bounds in every epoch (propose_bad_epochs) against the threshold (cfg.bad_epochs_artefact_share),
    and the share of those holding an IED (ied_epochs) against its own (cfg.bad_epochs_ied_share),
    each proposed and rejected epoch marked on the curve that made it proposed, with its number
    (_mark_epochs; `reason`, the reason column of the table, tells the epochs rejected by eye).
    """
    logger = setup_logger('functions - plot_bad_epochs', log_path)
    n, n_ch = len(broadband), len(broadband.ch_names)
    fig, (ax_img, ax_peak) = plt.subplots(1, 2, figsize=(14, max(5, n_ch * 0.14)),
                                          gridspec_kw={'width_ratios': [3, 1]})
    voting = '' if responding is None or not np.any(responding) else \
        f' (in grey: {int(np.sum(responding))} responding, not voting)'
    _response_map(fig, ax_img, broadband, rejected, 'uV', None, None,
                  f'Evoked response per channel, bipolar signal{voting}', scale=1e6, responding=responding)

    idx = np.arange(n)
    ax_peak.plot(share_out, idx, color='0.6', lw=0.8,
                 label='share out of bounds\n(bipolar signal, channels voting)')
    # an epoch marked on the curve that made it proposed: that of the IEDs when only they reached their
    # threshold, else that of the artefacts (also an epoch rejected by eye, proposed by neither)
    where = np.asarray(share_out, float).copy()
    if ied_share is not None and ied_threshold is not None:
        by_ied = (np.nan_to_num(ied_share) >= ied_threshold) & ~(
            (np.nan_to_num(share_out) >= threshold) if threshold is not None else False)
        where[by_ied] = np.asarray(ied_share, float)[by_ied]
    eye = None if reason is None else np.array([str(r) == 'visual' for r in reason], bool)
    _mark_epochs(ax_peak, where, idx, proposed, rejected, eye, vertical=True)
    if threshold is not None:
        ax_peak.axvline(threshold, color='red', ls='--', lw=1, label='out-of-bounds threshold')
    if ied_share is not None and np.isfinite(ied_share).any():
        ax_peak.plot(ied_share, idx, color=IED_COLOR, lw=0.8, alpha=0.7,
                     label='share holding an IED')
        if ied_threshold is not None:
            ax_peak.axvline(ied_threshold, color=IED_COLOR, ls=':', lw=1, label='IED threshold')
    ax_peak.set(xlabel='share of the channels', ylabel='epoch',
                xlim=(-0.02, 1.02), ylim=(-0.5, n - 0.5),
                title=f'{int(rejected.sum())} of {n} epochs rejected')
    ax_peak.invert_yaxis()
    ax_peak.legend(loc='lower right', fontsize=8)
    if note:
        fig.suptitle(note, fontsize=8)
    # room for the suptitle above the titles of the panels, which it overlapped
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()) if note else None)
    stamp(fig)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    logger.info(f'Figure saved: {path}')


def plot_band_response(log_path, epochs, name, rejected, path, note=''):
    """The response of each channel in the envelope `name` of step05_B (band-70-148Hz_db: its band and
    normalisation, MODE_UNITS), averaged over the epochs KEPT, centred on the baseline - what the
    analysis will see once the decision is applied, and a channel that stays off the baseline all
    along (a baseline holding an event of the task)."""
    logger = setup_logger('functions - plot_band_response', log_path)
    band = re.match(r'band-([\d.]+)-([\d.]+)Hz_(.+)$', name)
    mode = band.group(3) if band else name.split('_', 1)[-1]
    unit, centre = MODE_UNITS[mode]
    reference = 'baseline' if centre is not None else None
    title = f'Response per channel, {band.group(1)}-{band.group(2)} Hz envelope ({mode})' if band else name
    n_ch = len(epochs.ch_names)
    fig, ax = plt.subplots(figsize=(11, max(5, n_ch * 0.14)))
    _response_map(fig, ax, epochs, rejected, unit, centre, reference, title)
    if note:
        fig.suptitle(note, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()) if note else None)
    stamp(fig)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    logger.info(f'Figure saved: {path}')


def plot_decision_figures(log_path, files, tsv, share_out, threshold, proposed, rejected, ied_share=None,
                          ied_threshold=None, note='', responding=None):
    """The figures of a decision of a task (its table `tsv`): <tsv>.png, the evoked response on the
    bipolar signal beside the proposal (plot_bad_epochs), and <tsv>_<band>.png, the response in each
    envelope of step05_B (`files`, step05_epoch_files: 'raw' and one per band and normalisation;
    plot_band_response), each file read in turn. `responding`: the names of the channels that do not
    vote (the RespondingChannels of the decision's .json)."""
    stem = tsv[:-len('.tsv')]
    broadband = mne.read_epochs(files['raw'], preload=True, verbose='error')
    mask = None if responding is None else np.isin(broadband.ch_names, list(responding))
    reason = table_reasons(tsv) if os.path.isfile(tsv) else None
    plot_bad_epochs(log_path, broadband, share_out, threshold, proposed, rejected, stem + '.png',
                    ied_share, ied_threshold, note, responding=mask, reason=reason)
    del broadband
    for name in (n for n in files if n != 'raw'):
        epochs = mne.read_epochs(files[name], preload=True, verbose='error')
        plot_band_response(log_path, epochs, name, rejected, f'{stem}_{name}.png', note)
        del epochs


# Colour of each reason of a rejection in the strip above the maps of the epochs (_epochs_map_figure);
# 'artefact + ied' draws both, one above the other
EYE_COLOR = '#2CA02C'           # an epoch rejected by eye, not proposed: green on every figure of a decision
REASON_COLORS = {'artefact': '#1F4E9C', 'ied': IED_COLOR, 'visual': EYE_COLOR}
REASON_LABELS = {'artefact': 'rejected: artefact', 'ied': 'rejected: IED', 'visual': 'rejected: by eye'}
# the epochs proposed or rejected have their number written beside their marker, up to this many: beyond,
# the numbers would overlap (a night) - they are in the table of the decision
MAX_NUMBERED = 40


def _mark_epochs(ax, x, y, proposed, rejected=None, eye=None, vertical=False):
    """The epochs of a decision marked on a curve (`x`, `y`, one value per epoch), the same on every
    figure: proposed and rejected, an orange dot crossed in black; proposed and kept (unmarked in the
    viewer), an orange circle, empty; rejected by eye without being proposed (`eye`; None: every epoch
    rejected and not proposed), a green cross. `rejected` None: the proposal, before the viewer, the
    proposed ones only. The number of each of them beside it (up to MAX_NUMBERED of them), as in the
    viewer and the table. `vertical`: the epochs along the y axis (plot_bad_epochs)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    proposed = np.asarray(proposed, bool)
    if rejected is None:
        groups = [(proposed, dict(color=PROPOSED_COLOR, s=18, label='proposed'), PROPOSED_COLOR)]
        shown = proposed
    else:
        rejected = np.asarray(rejected, bool)
        eye = rejected & ~proposed if eye is None else np.asarray(eye, bool) & rejected
        taken, kept = proposed & rejected, proposed & ~rejected
        groups = [(taken, dict(color=PROPOSED_COLOR, s=18, label='proposed'), 'k'),
                  (taken, dict(marker='x', color='k', s=24, label='rejected'), None),
                  (kept, dict(facecolors='none', edgecolors=PROPOSED_COLOR, s=30, lw=1.2, label='proposed, kept'),
                   PROPOSED_COLOR),
                  (eye, dict(marker='x', color=EYE_COLOR, s=30, lw=1.5, label='rejected by eye'), EYE_COLOR)]
        shown = proposed | eye
    for which, style, _ in groups:
        if which.any():
            ax.scatter(x[which], y[which], zorder=4, **style)
    if shown.sum() <= MAX_NUMBERED:
        for which, _, color in groups:
            for i in np.flatnonzero(which) if color else ():
                if np.isfinite(x[i]) and np.isfinite(y[i]):
                    ax.annotate(str(i), (x[i], y[i]), xytext=(5, 0) if vertical else (0, 5),
                                textcoords='offset points', fontsize=6, color=color, zorder=5,
                                ha='left' if vertical else 'center', va='center' if vertical else 'bottom',
                                rotation=0 if vertical else 90)


def decision_reasons(reason, proposed, rejected):
    """The `reason` column of the table of a decision: why each epoch was proposed (proposal_reasons),
    'visual' for an epoch rejected by eye without being proposed."""
    return np.where(np.asarray(rejected, bool) & ~np.asarray(proposed, bool), 'visual',
                    np.asarray(reason, dtype=object))


def table_reasons(tsv):
    """The `reason` column of the table of a decision `tsv`, '' where empty."""
    return pd.read_csv(tsv, sep='\t', dtype=str, keep_default_na=False)['reason'].to_numpy(object)


def _rejection_reasons(rejected, reason):
    """Per epoch, the reasons of its rejection ({'artefact', 'ied', 'visual'}; empty when kept).
    `reason` None (not known): an epoch rejected counts as rejected by eye."""
    rejected = np.asarray(rejected, bool)
    if reason is None:
        return [{'visual'} if r else set() for r in rejected]
    return [set(str(why).replace(' ', '').split('+')) - {''} if r else set()
            for r, why in zip(rejected, reason)]


def _epochs_map_figure(kind, ch_names, image, cmap, norm, colorbar_label, share, threshold, share_label,
                       threshold_label, proposed, rejected, reason, title, note, colorbar_ticks=None,
                       grey_rows=None):
    """The layout the figures of the artefacts and of the IEDs of a decision share, the epochs in
    columns, numbered as in the viewer and the table of the decision:

    top     a strip: each epoch rejected in the colour of its reason (REASON_COLORS), each epoch
            proposed and kept hatched in orange (empty before the viewer, `rejected` None)
    middle  `image` (n_channels, n_epochs) of every channel (rows, electrode by electrode, an
            electrode between two lines); the columns of the epochs rejected for `kind` ('artefact',
            'ied') or by eye darkened - those rejected for the other reason are left as they are, their
            reason in the strip
    bottom  `share` of the channels in each epoch against `threshold`, the epochs proposed for `kind`
            and those rejected by eye marked, with their number (_mark_epochs)

    `grey_rows`: the rows whose labels are greyed (the channels that do not vote). Returns the figure."""
    n_ch, n = image.shape
    rejected = None if rejected is None else np.asarray(rejected, bool)
    proposed = np.asarray(proposed, bool)
    why = _rejection_reasons(rejected, reason) if rejected is not None else [set()] * n
    eye = kept = np.zeros(n, bool)
    if rejected is not None:        # rejected by eye, not proposed; proposed (for either reason) and kept
        if reason is None:
            eye, kept = rejected & ~proposed, proposed & ~rejected
        else:
            eye = rejected & np.array([str(r) == 'visual' for r in reason], bool)
            kept = ~rejected & np.array([str(r) not in ('', 'visual') for r in reason], bool)
    if reason is not None:           # proposed for this reason, not the other one
        proposed = proposed & np.array([kind in str(r) for r in reason], bool)
    electrodes = [_channel_electrode(ch) for ch in ch_names]
    # in inches: the strip and the shares keep their height whatever the number of channels
    strip, rows, shares = 0.3, max(3.0, n_ch * 0.14), 1.8
    fig = plt.figure(figsize=(14, strip + rows + shares + 1.5), layout='constrained')
    grid = fig.add_gridspec(3, 1, height_ratios=[strip, rows, shares])
    ax_why = fig.add_subplot(grid[0])
    ax_map = fig.add_subplot(grid[1], sharex=ax_why)
    ax_ep = fig.add_subplot(grid[2], sharex=ax_why)

    # the reasons of the rejections
    for i, reasons in enumerate(why):
        order = [r for r in REASON_COLORS if r in reasons]
        for k, r in enumerate(order):
            ax_why.add_patch(matplotlib.patches.Rectangle((i - 0.5, k / len(order)), 1, 1 / len(order),
                                                          color=REASON_COLORS[r], lw=0))
    kept_style = dict(facecolor='none', edgecolor=PROPOSED_COLOR, hatch='////', lw=0)
    for i in np.flatnonzero(kept):
        ax_why.add_patch(matplotlib.patches.Rectangle((i - 0.5, 0), 1, 1, **kept_style))
    ax_why.set(ylim=(0, 1), yticks=[])
    ax_why.tick_params(labelbottom=False, bottom=False)
    ax_why.set_ylabel('decision', rotation=0, ha='right', va='center', fontsize=7)
    handles = [matplotlib.patches.Patch(color=REASON_COLORS[r], label=REASON_LABELS[r])
               for r in REASON_COLORS if any(r in w for w in why)]
    if kept.any():
        handles.append(matplotlib.patches.Patch(label='proposed, kept', **kept_style))
    if handles:
        ax_why.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, 1), ncol=len(handles), fontsize=7,
                      frameon=False, borderaxespad=0.2)

    extent = (-0.5, n - 0.5, n_ch - 0.5, -0.5)
    im = ax_map.imshow(image, aspect='auto', origin='upper', cmap=cmap, norm=norm, extent=extent,
                       interpolation='nearest')
    darkened = np.array([kind in w or 'visual' in w for w in why], bool)
    if darkened.any():
        veil = np.zeros((n_ch, n, 4))
        veil[:, darkened, 3] = 0.6
        ax_map.imshow(veil, aspect='auto', origin='upper', extent=extent, interpolation='nearest')
    bar = fig.colorbar(im, ax=[ax_why, ax_map, ax_ep], extend='both' if colorbar_ticks is None else 'neither',
                       fraction=0.02, pad=0.01, label=colorbar_label,
                       shrink=1.0 if colorbar_ticks is None else 0.25)
    if colorbar_ticks is not None:
        bar.set_ticks(list(colorbar_ticks))
        bar.set_ticklabels(list(colorbar_ticks.values()))
    for j in range(1, n_ch):                        # a line between two electrodes
        if electrodes[j] != electrodes[j - 1]:
            ax_map.axhline(j - 0.5, color='0.5', lw=0.6)
    ax_map.set_yticks(np.arange(n_ch))
    ax_map.set_yticklabels(ch_names, fontsize=6)
    ax_map.set_ylim(n_ch - 0.5, -0.5)
    if grey_rows is not None:
        for label, grey in zip(ax_map.get_yticklabels(), grey_rows):
            if grey:
                label.set_color('0.55')
    ax_map.set(ylabel='channel', xlim=(-0.5, n - 0.5))
    ax_map.tick_params(labelbottom=False)
    if rejected is not None:
        title += (f'\n{int(rejected.sum())} rejected, {int(darkened.sum())} of them for '
                  f'{"an artefact" if kind == "artefact" else "IEDs"} or by eye (darkened)')
    ax_map.set_title(title, fontsize=10)

    idx = np.arange(n)
    ax_ep.plot(idx, share, color='0.4', lw=0.8)
    # those rejected for the other reason are not marked here: the strip says why
    _mark_epochs(ax_ep, idx, share, proposed, rejected, eye)
    if threshold is not None:
        ax_ep.axhline(threshold, color='red', ls='--', lw=1, label=threshold_label)
    top = np.nanmax(share) if np.isfinite(share).any() else 0.0
    ax_ep.set(xlabel='epoch (its number in the viewer)', ylabel=share_label,
              ylim=(0, max(0.05, top * 1.3, (threshold or 0) * 1.2)))   # room for the numbers above
    ax_ep.legend(loc='best', fontsize=8, framealpha=0.6)    # where it hides no epoch
    if note:
        fig.suptitle(note, fontsize=8)
    return fig


def _save(log_path, fig, path, what=''):
    stamp(fig)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    setup_logger('functions - epoch figures', log_path).info(f'Figure saved: {path}{what}')


def plot_ied_epochs(log_path, ch_names, touched, ied_share, threshold, proposed, rejected, path, note='',
                    reason=None):
    """Where the IEDs fall in the epochs, to tell a high threshold from a high epileptic activity when
    many epochs are proposed for their IEDs (cfg.bad_epochs_ied_share); the layout of the figure of the
    artefacts (_epochs_map_figure).

    The map: every channel in every epoch, in red where it holds an IED (ied_epochs' `touched`). A
    focus draws a few full rows, on the electrodes of the focus; an artefact, or a discharge on the
    reference, draws full columns, every electrode at once. Below: the share of the channels holding
    one in each epoch, against the threshold. The title says how many electrodes hold 80 % of them
    (ied_concentration).

    `rejected` None: the proposal, saved before the viewer (<epochs>_bad_epochs-NN_ied_proposal.png).
    `reason`: the reason column of the table of the decision (decision_reasons, table_reasons), so that
    only the epochs rejected for their IEDs, or by eye, are darkened; None: every one rejected."""
    n, n_ch = touched.shape
    focus, n_electrodes = ied_concentration(ch_names, touched)
    where = (f'80 % of them on {len(focus)} of {n_electrodes} electrodes ({", ".join(focus)})'
             if focus else 'none')
    cmap = matplotlib.colors.ListedColormap(['white', IED_COLOR])
    fig = _epochs_map_figure(
        'ied', ch_names, touched.T.astype(float), cmap, matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5], 2),
        'IED in the epoch', np.asarray(ied_share, float), threshold, 'share of the channels\nholding an IED',
        None if threshold is None else f'threshold (bad_epochs_ied_share = {threshold:g})', proposed, rejected,
        reason, f'IEDs in the epochs: {int(touched.any(axis=1).sum())} of {n} epochs hold one on at least one '
                f'channel; {where}', note, colorbar_ticks={0: 'none', 1: 'IED'})
    _save(log_path, fig, path, f' (IEDs: {where})')


def artefact_excess(broadband, bounds, stages=None):
    """(n_epochs, n_channels): how far the peak absolute amplitude of each channel of `broadband` (the
    bipolar epochs of step05_B) in each epoch stands above that channel's median, in robust SD, against
    `bounds` (stage_bounds, those of the session) - out of bounds above bounds.robust_sd
    (StageBounds.excess). NaN in an epoch not judged."""
    peaks = np.nanmax(np.abs(broadband.get_data(copy=False)), axis=2)
    return bounds.excess(peaks, stages)


def artefact_epochs_figure(ch_names, excess, voting, share_out, threshold, robust_sd, proposed, rejected=None,
                           note='', reason=None):
    """Which channels put each epoch out of bounds, to tell an artefact of the epoch (a full column)
    from a noisy channel (a full row) - the counterpart of plot_ied_epochs, in its layout
    (_epochs_map_figure).

    The map: every channel in every epoch, coloured by how far its peak on the bipolar signal stands
    above its median, in robust SD (artefact_excess), from 0 to `robust_sd` (cfg.bad_epochs_robust_sd);
    in red above it, out of bounds. The channels that do not vote (`voting` False: an evoked response)
    and the epochs not judged are in grey. Below: the share of the voting channels out of bounds in each
    epoch (`share_out`) against `threshold` (cfg.bad_epochs_artefact_share).

    `rejected` None: the proposal, saved before the viewer. Given: the decision, the epochs rejected
    for an artefact or by eye darkened (`reason`, as in plot_ied_epochs), so that what is left in the
    epochs kept stands out - a red cell in a bright column. Returns the figure."""
    n, n_ch = excess.shape
    voting = np.ones(n_ch, bool) if voting is None else np.asarray(voting, bool)
    shown = np.where(voting[None, :], excess, np.nan)       # the channels that do not vote: grey
    cmap = matplotlib.colormaps['Blues'].with_extremes(over='red', under='white', bad='0.82')
    silent = (f'; {int((~voting).sum())} channel(s) with an evoked response do not vote (grey)'
              if (~voting).any() else '')
    proposed = np.asarray(proposed, bool)
    return _epochs_map_figure(
        'artefact', ch_names, shown.T, cmap, matplotlib.colors.Normalize(0, robust_sd),
        f'peak above the median (robust SD); red: out of bounds (> {robust_sd:g})', np.asarray(share_out, float),
        threshold, 'share of the voting\nchannels out of bounds',
        None if threshold is None else f'threshold (bad_epochs_artefact_share = {threshold:g})', proposed,
        rejected, reason, f'Out of bounds on the bipolar signal: {int(proposed.sum())} of {n} epochs proposed '
                          f'for an artefact{silent}', note, grey_rows=~voting)


def plot_artefact_epochs(log_path, path, *args, **kwargs):
    """artefact_epochs_figure saved in `path`: <epochs>_bad_epochs-NN_artefacts_proposal.png (the
    proposal, every epoch) or <epochs>_bad_epochs-NN_artefacts.png (the decision)."""
    _save(log_path, artefact_epochs_figure(*args, **kwargs), path)


def clean_path(path, number):
    """X-epo.fif -> X_clean-01-epo.fif, for decision `number`."""
    return path[:-len('-epo.fif')] + f'{CLEAN_SUFFIX}-{number}-epo.fif'


def write_clean_epochs(log_path, files, rejected, number):
    """Every file of step05_B without the rejected epochs, next to it, under the number of the decision
    (clean_path). The files of step05_B are left as they are, so that the rejection can be done again."""
    logger = setup_logger('functions - write_clean_epochs', log_path)
    drop = np.flatnonzero(rejected)
    for name, path in files.items():
        epochs = mne.read_epochs(path, preload=True, verbose='error')
        if len(epochs) != len(rejected):
            logger.error(f'{path} holds {len(epochs)} epochs, {len(rejected)} expected')
            raise ValueError(f'{path} holds {len(epochs)} epochs where the other files of step05_B hold '
                             f'{len(rejected)}: run step05_B again.')
        epochs.drop(drop, reason='step06', verbose='error')
        out = clean_path(path, number)
        epochs.save(out, overwrite=True, verbose='error')
        logger.info(f'{name}: {len(epochs)} epochs saved in {out}')
        del epochs
        gc.collect()
