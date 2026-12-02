"""step03's quality check of the EDF copy (check_data_quality: automatic rejection, then by eye in the
browser, then the figures of the contacts and of the PSD, all in seegma.preprocess.data_quality),
and the bad-channels file it writes (get_latest_channels_removed reads it back).

With cfg.detect_ied_chans, the interictal discharges (IEDs) of the contacts are detected over the
whole run (ied_detection.contact_ieds, the detector of step06), their rate written in the table, and,
with cfg.reject_ied_chans, a contact proposed bad from cfg.ied_chans_rate IEDs per minute.
"""
from dataclasses import dataclass, fields

from ._common import *  # shared imports (os, np, pd, mne, setup_logger, ...)
from seegma.preprocess.data_quality import (ChunkRejectConfig, reject_channels_by_chunk,
                                                check_reject_eog, ChannelSpectra, psd_picks, save_psd,
                                                save_session_psd,
                                                inspect_channels, add_quality_panel, SCALP_REJECT_TYPES,
                                                SCALP_TABLE_COLUMNS, EEG_WINDOW_SEC)
from seegma.io.edf import load_edf_copy
from seegma.naming import INTRACRANIAL_TYPES
from seegma.triggers import get_raw_task
from seegma.dialogs import ask_yes_no
from .channels import ChannelRules, set_channel_types
from .ied_detection import contact_ieds, plot_session_contact_ieds

__all__ = ['Step03Settings', 'TABLE_COLUMNS', 'get_latest_channels_removed', 'run_decision', 'bad_channel_reasons',
           'prepare_run', 'display_picks', 'check_data_quality', 'inspect_session', 'ask_remark',
           'run_is_checked', 'visual_session_decision', 'check_session_quality', 'write_bad_channels_session',
           'scalp_over_session']


@dataclass(frozen=True)
class Step03Settings:
    """The settings of step03, gathered once by the script (`s = func.Step03Settings.from_cfg(cfg)`).

    rules              how the channels are named, typed and kept (ChannelRules)
    reject             the automatic rejection of the bad channels (ChunkRejectConfig)
    line_freq          the line noise frequency (Hz) written in the recording's info
    visual_inspection  whether the viewer opens on the session, once its runs are marked (inspect_session)
    has_task           a task: the recording is cut to its experimental blocks (step02's events)
                       before it is judged and shown
    min_inter_bloc     the gap (s) between two triggers that separates two blocks
    ied                the detection of the IEDs of the contacts (ied_detection.IedDetection, that of
                       step06, on the contacts: contact_detection); None: not looked for
                       (cfg.detect_ied_chans False)
    ied_rate           with `ied`, a contact is proposed bad, reason 'ied', from this many IEDs per
                       minute over the run (cfg.ied_chans_rate); None: none is (cfg.reject_ied_chans
                       False), their rate only written
    scalp_bad_fraction a scalp EEG / EOG is bad for the whole session when bad over more than this
                       share of it, its runs pooled (cfg.scalp_bad_fraction, the share that rejects
                       it from a run too; check_session_quality); None: bad when bad in one run, as a
                       contact - None too when neither cfg.reject_eeg nor cfg.reject_eog judges them
    """
    rules: ChannelRules
    reject: ChunkRejectConfig
    line_freq: float
    visual_inspection: bool
    has_task: bool = False
    min_inter_bloc: float = None
    ied: object = None
    ied_rate: float = None
    scalp_bad_fraction: float = None

    @classmethod
    def from_cfg(cls, cfg):
        """The settings of step03 of the configuration a step loaded (func.load_config)."""
        reject = ChunkRejectConfig.from_settings({f.name: getattr(cfg, f.name)
                                                  for f in fields(ChunkRejectConfig) if hasattr(cfg, f.name)})
        from .ied_detection import IedDetection, contact_detection
        ied = contact_detection(IedDetection.from_cfg(cfg))
        detect, reject_ied, rate = cfg.detect_ied_chans, cfg.reject_ied_chans, float(cfg.ied_chans_rate)
        # the scalp channels judged over the session only when judged in their runs
        scalp_fraction = getattr(cfg, 'scalp_bad_fraction', None)
        return cls(rules=ChannelRules.from_cfg(cfg), reject=reject, line_freq=cfg.line_freq,
                   visual_inspection=cfg.visual_inspection, has_task=cfg.has_task,
                   min_inter_bloc=getattr(cfg, 'min_inter_bloc', None),
                   ied=ied if detect else None, ied_rate=rate if detect and reject_ied else None,
                   scalp_bad_fraction=scalp_fraction if reject.reject_eeg or reject.reject_eog else None)


# The columns of *_bad_channels.tsv that are not the verdict of a chunk
TABLE_COLUMNS = ('type', 'bad_fraction', 'bad', 'proposed', 'reason', 'ied_per_min', 'noise_x_median',
                 'amp_x_median', 'line_x_median', 'slope', 'corr_neighbour', 'rel_delta', 'rel_theta',
                 'rel_alpha', 'rel_beta', 'rel_gamma', 'psd_distance_db', 'psd_slope', 'psd_offset',
                 *SCALP_TABLE_COLUMNS, 'chunk_sec')
# The scalp channels judged over the session rather than run by run (check_session_quality)
SCALP_SESSION_TYPES = ('eeg', 'eog')
# The method of the line check_session_quality adds to the bad-channels file of each run: the decision
# over the session, the one step04 reads (the last line). The run's own decision is the line before.
SESSION_METHOD = 'session'


# ======================================================================
# step03: the quality check of the EDF copy
# ======================================================================

def get_latest_channels_removed(log_path, file_path):
    logger = setup_logger('functions - get_latest_channels_removed', log_path)
    with open(file_path, 'r') as file:
        lines = file.readlines()
        if not lines:
            logger.error(f"File {file_path} is empty")
            raise ValueError(f"File {file_path} is empty")    

        # Get the last line and strip any leading/trailing whitespace
        last_line = lines[-1].strip()

        # Extract the channels removed part
        if "channels removed: " in last_line:
            channels_removed_str = last_line.split("channels removed: ")[1]
            try:
                channels_removed_list = ast.literal_eval(channels_removed_str)
                return channels_removed_list
            except (ValueError, SyntaxError):
                logger.error(f"Unexpected format in file {file_path}: channels removed = {channels_removed_str}")
                raise ValueError(f"Unexpected format in file {file_path}: channels removed = {channels_removed_str}")  
        else:
            logger.error(f"Column 'channels removed' not found in file {file_path}")
            raise ValueError(f"Column 'channels removed' not found in file {file_path}")


def _decision_lines(file_path):
    """The lines of a bad-channels file of a run that hold a decision."""
    with open(file_path, 'r') as file:
        return [line for line in file if 'channels removed: ' in line]


def run_decision(log_path, file_path):
    """The bad channels the run itself decided (automatic, then visual): the last line of its
    bad-channels file that is not the decision over the session check_session_quality adds after
    it (get_latest_channels_removed reads that one, the decision in force)."""
    logger = setup_logger('functions - run_decision', log_path)
    lines = [line for line in _decision_lines(file_path) if f'method: {SESSION_METHOD}' not in line]
    if not lines:
        logger.error(f'No decision of the run in {file_path}')
        raise ValueError(f'No decision of the run in {file_path}: run step03 on it again')
    text = lines[-1].strip().split('channels removed: ')[1]
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        logger.error(f'Unexpected format in file {file_path}: channels removed = {text}')
        raise ValueError(f'Unexpected format in file {file_path}: channels removed = {text}')


def _set_session_line(file_path, bads, why=None):
    """The decision over the session as the last line of a run's bad-channels file, every earlier one
    removed (one left above a decision of the run made since is stale); `bads` None removes them (the
    run's own decision is then the one in force)."""
    with open(file_path, 'r') as file:
        lines = [line for line in file if f'method: {SESSION_METHOD}' not in line]
    if bads is not None:
        lines.append(f'date: {datetime.now()} \t method: {SESSION_METHOD} ({why}) \t channels removed: '
                     f'{sorted(bads)} \n')
    with open(file_path, 'w') as file:
        file.writelines(lines)


def bad_channel_reasons(log_path, path_table, bads, path_night=None):
    """Why each channel is bad, for the status_description of channels.tsv: {channel: text}.

    `bads`: the final bad channels of step03 (get_latest_channels_removed); `path_table`: its table
    (*_bad_channels.tsv), whose `reason` says why the automatic rejection proposed each one
    (`proposed`). A bad channel gets that reason, or 'visual' when only the browser marked it. A
    channel proposed and kept by the browser says so: 'flagged auto (hf noise), kept after visual
    inspection'. Without the table, nothing is said: a channel with no known reason is not called
    'visual'.

    `path_night`: the scalp channels judged over the session (<session>_scalp_night.tsv,
    check_session_quality), when it exists: one bad for the session says the share of it, one bad in
    this run but kept for the session says so too.
    """
    logger = setup_logger('functions - bad_channel_reasons', log_path)
    if not os.path.isfile(path_table):
        logger.info(f'No table of the bad channels ({path_table}): no reason written for them')
        return {}
    table = pd.read_csv(path_table, sep='\t', index_col='channel', keep_default_na=False)
    table.index = table.index.astype(str)
    auto = {str(ch): table.at[ch, 'reason'] for ch in table.index[table['proposed'].astype(str) == 'True']}
    reasons = {ch: auto.get(ch, 'visual') for ch in bads}
    reasons.update({ch: f'flagged auto ({text}), kept after visual inspection'
                    for ch, text in auto.items() if ch not in bads})
    if path_night and os.path.isfile(path_night):
        night = pd.read_csv(path_night, sep='\t', index_col='channel', keep_default_na=False)
        for ch, r in night.iterrows():
            ch, share = str(ch), 100 * float(r['share'])
            limit = f"{100 * float(r['fraction']):g}%"
            run_bad = ch in table.index and str(table.at[ch, 'bad']) == 'True'
            run_why = table.at[ch, 'reason'] if ch in table.index else ''
            if ch in bads and str(r['bad']) == 'True':
                reasons[ch] = (f'bad over {share:.0f}% of the session (more than {limit})'
                               + (f'; in this run: {run_why}' if run_bad and run_why else ''))
            elif ch not in bads and run_bad:
                reasons[ch] = (f'bad in this run ({run_why or "visual"}), kept: bad over {share:.0f}% of the '
                               f'session only (not more than {limit})')
    return reasons


def _note_reasons(log_path, path_table):
    """The proposal of the automatic rejection, in its table (*_bad_channels.tsv): its verdict `bad`
    becomes `proposed`, followed by `reason`, the commonest verdict of the bad chunks of each channel
    proposed ('hf noise', 'dead', 'flat', ...), and `bad`, the proposal until the visual inspection
    decides (_note_decision)."""
    logger = setup_logger('functions - check_data_quality', log_path)
    table = pd.read_csv(path_table, sep='\t', index_col='channel', keep_default_na=False)
    chunks = [c for c in table.columns if c not in TABLE_COLUMNS]
    proposed = table.pop('bad').astype(str) == 'True'
    reason = pd.Series('', index=table.index, dtype=object)
    for ch in table.index[proposed]:
        verdicts = [v for v in table.loc[ch, chunks] if v]
        reason[ch] = Counter(verdicts).most_common(1)[0][0] if verdicts else 'chunks'
    position = table.columns.get_loc('bad_fraction') + 1
    table.insert(position, 'proposed', proposed)
    table.insert(position + 1, 'reason', reason)
    table.insert(position + 2, 'bad', proposed)
    table.to_csv(path_table, sep='\t', index_label='channel')
    for why, chs in reason[reason != ''].groupby(reason).groups.items():
        logger.info(f'Proposed ({why}): {list(chs)}', extra={'to_console': False})


def _note_decision(log_path, path_table, bads):
    """The final bad channels `bads` in the table of step03 (*_bad_channels.tsv): `bad`, and `reason`
    'visual' for a channel the browser marked without the automatic rejection proposing it."""
    logger = setup_logger('functions - check_data_quality', log_path)
    if not os.path.isfile(path_table):
        logger.info(f'No table of the bad channels ({path_table}): the decision is only in the .txt')
        return
    table = pd.read_csv(path_table, sep='\t', index_col='channel', keep_default_na=False)
    missing = sorted(set(bads) - set(table.index.astype(str)))
    if missing:
        logger.info(f'{missing} are bad but not judged by the automatic rejection: not in {path_table}')
    proposed = table['proposed'].astype(str) == 'True'
    bad = table.index.astype(str).isin(list(bads))
    table['bad'] = bad
    table['reason'] = np.where(proposed, table['reason'], np.where(bad, 'visual', ''))
    table.to_csv(path_table, sep='\t', index_label='channel')
    logger.info(f'Final bad channels written in {path_table}', extra={'to_console': False})


def _noise_proposed(path_table, bads):
    """The channels the automatic rejection proposed for their noise, from its table (those it
    proposed for their IEDs, reason 'ied', left aside); `bads` without the table."""
    if not os.path.isfile(path_table):
        return list(bads)
    table = pd.read_csv(path_table, sep='\t', index_col='channel', keep_default_na=False)
    proposed = (table['proposed'].astype(str) == 'True') & (table['reason'].astype(str) != 'ied')
    return list(table.index[proposed].astype(str))


def _note_ieds(log_path, path_table, rates, threshold=None):
    """The IEDs per minute of each contact (`rates`, ied_detection.contact_ieds) in the table of
    step03 (*_bad_channels.tsv), `ied_per_min` - empty for a channel not looked at (proposed for its
    noise, a scalp channel) -; with `threshold` (cfg.ied_chans_rate), every contact at that rate or
    above is proposed bad, reason 'ied'. Returns those it proposed."""
    logger = setup_logger('functions - check_data_quality', log_path)
    if not os.path.isfile(path_table):
        logger.info(f'No table of the bad channels ({path_table}): the IEDs of the contacts are only in '
                    f'their own files, and no contact is proposed for them')
        return []
    table = pd.read_csv(path_table, sep='\t', index_col='channel', keep_default_na=False)
    per_min = dict(zip(rates['channel'].astype(str), rates['per_min'].astype(float)))
    column = [round(per_min[ch], 3) if ch in per_min else '' for ch in table.index.astype(str)]
    if 'ied_per_min' in table.columns:
        table['ied_per_min'] = column
    else:
        table.insert(table.columns.get_loc('bad') + 1, 'ied_per_min', column)
    added = []
    if threshold is not None:
        added = [ch for ch in table.index.astype(str)
                 if per_min.get(ch, 0.0) >= threshold and str(table.at[ch, 'proposed']) != 'True']
        for ch in added:
            table.at[ch, 'proposed'], table.at[ch, 'reason'], table.at[ch, 'bad'] = True, 'ied', True
        logger.info(f'Proposed (ied, {threshold:g} IEDs per minute or more): {added}' if added else
                    f'No contact proposed for its IEDs ({threshold:g} per minute or more)')
    table.to_csv(path_table, sep='\t', index_label='channel')
    return added


def prepare_run(log_path, raw, paths, rules, has_task=False, min_inter_bloc=None):
    """The channels of the EDF copy `raw` of a run typed (cfg.channel_naming: they already carry their
    final names, from step01), and, for a recording with a task (`has_task`), the signal cut to its
    experimental blocks, separated by more than `min_inter_bloc` seconds: what step03 judges and
    shows. Returns (that signal, the whole run typed).

    The triggers of a task come from the events file step02 wrote, which holds every event of both
    sources (the annotations of the copy and the stimulus channels, triggers.get_events): setting them
    replaces the annotations of the copy rather than adding to them, which would duplicate those
    step02 read from there in the first place."""
    logger = setup_logger('functions - check_data_quality', log_path)
    set_channel_types(log_path, raw, rules)
    whole = raw
    if has_task:
        if os.path.isfile(paths['events_file']):
            ev = pd.read_csv(paths['events_file'])
            events = ev[['sample', 'prev', 'code']].to_numpy().astype(int)
            event_desc = {int(c): str(n) for c, n in zip(ev['code'], ev['name'])}
            raw.set_annotations(mne.annotations_from_events(events=events, event_desc=event_desc,
                                                            sfreq=raw.info['sfreq'],
                                                            orig_time=raw.annotations.orig_time))
            logger.info(f'{len(events)} triggers read from {paths["events_file"]}', extra={'to_console': False})
        else:
            logger.warning(f'No events file ({paths["events_file"]}): run step02 first to inspect the '
                           f'signal bloc by bloc. Falling back on the annotations of the copy.')
        if len(raw.annotations) > 0:
            logger.info(f'Triggers shown for inspection: {sorted(set(raw.annotations.description))}', extra={'to_console': False})
            logger.info('Cropping to the experimental blocs (get_raw_task) for the quality check', extra={'to_console': False})
            raw = get_raw_task(raw, min_inter_bloc)
        else:
            logger.warning('No annotations found on the raw: displaying the whole recording')
    return raw, whole


def display_picks(raw, reject):
    """The channel types the inspection shows, in their order: the EEG / EOG that cfg.reject_eeg /
    cfg.reject_eog judge - first, on the first screen of the browser rather than behind a few hundred
    contacts -, then the contacts; 'data' when the recording holds none of them."""
    present = set(raw.get_channel_types())
    wanted = tuple(t for t in SCALP_REJECT_TYPES if getattr(reject, f'reject_{t}')) + INTRACRANIAL_TYPES
    picks = [t for t in wanted if t in present]
    return picks or 'data'


def check_data_quality(log_path, raw, paths, rules, reject, remark=True, has_task=False,
                       min_inter_bloc=None, ied=None, ied_rate=None):
    """Type the channels of a run, mark its bad ones automatically, and save them, with the spectra of
    its channels for the PSD of the session.

    `rules`: the channel rules (channels.ChannelRules). `reject`: the settings of the automatic
    rejection (seegma.preprocess.data_quality.ChunkRejectConfig, which also says which scalp channels
    are judged). `remark` False keeps the decision already in the run's bad-channels file (its last
    automatic line), none judged again. A recording with a task (`has_task`) is judged on its
    experimental blocs, separated by more than `min_inter_bloc` seconds (cfg.min_inter_bloc). The
    visual inspection is that of the session (inspect_session), once all its runs are checked: no
    window opens here, nor any figure of the run is drawn - the PSD and the panel of the session are
    drawn from what is saved here.

    With `ied` (Step03Settings.ied), the IEDs of the contacts are detected over the whole run, the
    blocks of a task included (ied_detection.contact_ieds: read back when detected already), on the
    contacts the rejection of the noise did not propose, and their rate written in the table
    (`ied_per_min`); with `ied_rate`, a contact at that rate or above is proposed bad, reason 'ied'
    - only when the bad channels are marked again, not when those of the file are kept.

    Nothing here is dispatched on the acquisition site: the channel names are the final ones step01
    wrote, and the triggers are taken from the events file step02 wrote, whatever their source.
    """
    logger = setup_logger('functions - check_data_quality', log_path)
    raw, whole = prepare_run(log_path, raw, paths, rules, has_task, min_inter_bloc)
    check_reject_eog(reject.reject_eog)   # a reject_eog of the old form ('bipolar') stops here, even when no rejection runs
    if not remark and not os.path.isfile(paths['bad_channels']):
        remark = True
    if not remark:
        bads = run_decision(log_path, paths['bad_channels'])
        logger.info(f'Bad channels kept from {os.path.basename(paths["bad_channels"])}: {bads}')
    elif os.path.isfile(paths['bad_channels']):
        logger.info(f'Bad channels file found ({run_decision(log_path, paths["bad_channels"])}): marking them '
                    f'again{" (no window can be shown: the earlier lines kept in the file)" if not can_show_windows() else ""}')
    # The spectra of the PSD of the session, over the whole recording: gathered while the automatic
    # rejection reads it chunk by chunk, so that the file is read once for both (save_psd reads only
    # what the rejection did not - everything, when it does not run)
    spectra = ChannelSpectra(raw.info['sfreq'], raw.n_times)
    if remark:
        bads = reject_channels_by_chunk(raw, reject, paths['bad_channels_tsv'], psd=spectra,
                                        psd_picks=psd_picks(raw), path_windows=paths.get('scalp_windows'))
        # why each channel is proposed goes into the table
        _note_reasons(log_path, paths['bad_channels_tsv'])
    if ied is not None:
        # the IEDs of the contacts left by the rejection of the noise (those of the file kept: the
        # contacts it proposed for their noise), on the whole run; a contact discharging too often is
        # proposed with them when they are marked again
        noise = bads if remark else _noise_proposed(paths['bad_channels_tsv'], bads)
        contacts = [ch for ch, kind in zip(whole.ch_names, whole.get_channel_types())
                    if kind in INTRACRANIAL_TYPES and ch not in noise]
        _, rates = contact_ieds(log_path, whole, contacts, ied, paths)
        added = _note_ieds(log_path, paths['bad_channels_tsv'], rates, ied_rate if remark else None)
        bads = list(bads) + [ch for ch in added if ch not in bads]
    if remark:
        # The method label goes BEFORE the list: every reader splits on "channels removed: " and
        # evaluates what follows (see get_latest_channels_removed)
        with open(paths['bad_channels'], mode='a') as file:
            file.write('date: %s \t method: auto \t channels removed: %s \n' % (datetime.now(), bads))
    logger.info(f'Bad channels of the run (automatic, before the inspection of the session): {bads}')
    _note_decision(log_path, paths['bad_channels_tsv'], bads)
    # the spectra of every data channel, none left out: the decision is that of the session, which
    # draws its PSD on the channels it keeps (check_session_quality)
    raw.info['bads'] = []
    save_psd(raw, None, spectra, spectra_path=paths['PSD_spectra'])


# The method of the line of the session's bad-channels file that holds the decision of its visual
# inspection (inspect_session), after the automatic one: the last line, the one step05_B reads
VISUAL_SESSION_METHOD = 'visual (the inspection of the session)'


def write_bad_channels_session(recap_path, per_run, why='bad in at least one run', auto=None):
    """Write the bad channels of a session to `recap_path` (rewritten each time): one line per run
    with its bad channels, then a last line with their union - in the form of the bad-channels file of
    a run, so that get_latest_channels_removed reads the union from it. `per_run`: [(run, bads)].
    `auto`, when the visual inspection of the session changed the decision: the automatic one, written
    on the line before the union, which is then that of the inspection (VISUAL_SESSION_METHOD).
    Returns the union, sorted."""
    now = datetime.now()
    lines = [f"date: {now} \t run: {run} \t channels removed: {sorted(bads)} \n" for run, bads in per_run]
    union = sorted(set().union(*[set(bads) for _, bads in per_run]))
    if auto is None:
        lines.append(f'date: {now} \t method: session ({why}) \t channels removed: {union} \n')
    else:
        lines.append(f'date: {now} \t method: session ({why}) \t channels removed: {sorted(auto)} \n')
        lines.append(f'date: {now} \t method: {VISUAL_SESSION_METHOD} \t channels removed: {union} \n')
    with open(recap_path, 'w') as file:
        file.writelines(lines)
    return union


def visual_session_decision(path):
    """The decision of the last visual inspection of a session, from its bad-channels file `path`
    (write_bad_channels_session): its last line when it is that of the inspection, else None."""
    if not os.path.isfile(path):
        return None
    lines = _decision_lines(path)
    if not lines or f'method: {VISUAL_SESSION_METHOD}' not in lines[-1]:
        return None
    return ast.literal_eval(lines[-1].strip().split('channels removed: ')[1])


def run_is_checked(paths):
    """Whether a run has what step03 leaves of it: its decision, its table and its spectra - kept as
    they are when its bad channels are not marked again, nothing read."""
    return all(os.path.isfile(paths[key]) for key in ('bad_channels', 'bad_channels_tsv', 'PSD_spectra'))


def ask_remark(runs):
    """Whether to mark again the bad channels of a session whose `runs` already have them: asked once
    for the session, where a window can be shown; marked again without asking where none can (a
    server) - a step run again is run to apply its settings anew. True when no run has them."""
    if not runs:
        return True
    if not can_show_windows():
        return True
    return ask_yes_no('Bad channels already marked',
                      f'Bad channels were already marked for run(s) {runs} of this session.\n\n'
                      f'Mark them again from scratch (automatic rejection)?\n'
                      f'No keeps them, nothing read again, and goes straight to the inspection of the session.')


def _chunk_seconds(table, chunks):
    """The duration (s) of the chunks of a table of step03: its column `chunk_sec`; for a table older
    than it, the gap between the starts of the chunks (HH:MM); None for one chunk."""
    if 'chunk_sec' in table.columns and str(table['chunk_sec'].iloc[0]) not in ('', 'nan'):
        return float(table['chunk_sec'].iloc[0])
    starts = [int(h) * 3600 + int(m) * 60 for h, m in (c.split(':') for c in chunks)]
    return (starts[-1] - starts[0]) / (len(starts) - 1) if len(starts) > 1 else None


def _bad_stretches(bad):
    """The (first, stop) of each stretch of consecutive True of `bad`."""
    stretches, start = [], None
    for k, value in enumerate(list(bad) + [False]):
        if value and start is None:
            start = k
        elif not value and start is not None:
            stretches.append((start, k))
            start = None
    return stretches


def _scalp_units(table, ch, chunks, sec, windows):
    """(onsets, durations, verdicts) of the scalp channel `ch` in one run: its windows of EEG_WINDOW_SEC
    for an EEG of the run's `windows` file ({channel: its rows}), its chunks otherwise (an EOG, an EEG
    judged by a step03 older than the windows)."""
    if windows is not None and ch in windows:
        rows = windows[ch]
        onsets = rows['onset_sec'].to_numpy(float)
        return onsets, np.full(len(onsets), float(EEG_WINDOW_SEC)), rows['reason'].astype(str).to_numpy()
    return (np.arange(len(chunks)) * sec, np.full(len(chunks), float(sec)),
            table.loc[ch, chunks].astype(str).to_numpy())


def scalp_over_session(log_path, session_paths, fraction):
    """The scalp EEG / EOG over the whole session: the share of it each is bad over, its runs pooled,
    and the decision - bad for the whole session above `fraction` (cfg.scalp_bad_fraction), kept in
    every run otherwise.

    In each run, the windows of 5 s the automatic rejection found an EEG bad in (<run>_scalp_windows.tsv),
    the chunks for an EOG (*_bad_channels.tsv): `share_auto`, what the measures say. The decision
    (`share`) follows the visual inspection of the run: its whole run when the inspection marked it bad
    without the rejection proposing it, none of it when the inspection kept a channel the rejection had
    proposed - it was looked at -, its bad windows or chunks otherwise.

    Returns (night, periods, present): `night` one row per scalp channel (type, runs, runs_bad,
    session_h, bad_h, share, share_auto, fraction, bad), `periods` one row per bad stretch, by the
    measures, of a channel kept (channel, type, run, onset_sec, duration_sec from the start of the
    run's signal - of its blocks, for a task -, reason, run_decision: auto, kept by eye or bad by eye),
    `present` {run: the scalp channels of its table}. (None, None, None) when a run has no table, or a
    table with no chunk duration: the scalp channels then follow the contacts (bad in one run, bad in
    all)."""
    logger = setup_logger('functions - check_session_quality', log_path)
    rows, periods, present = {}, [], {}
    for paths in session_paths:
        run = paths['ieeg'].run
        table_path = paths.get('bad_channels_tsv')
        if not table_path or not os.path.isfile(table_path):
            logger.warning(f'Run {run} has no table of step03 ({table_path}): the scalp channels of the session '
                           f'are bad when bad in one run, as the contacts')
            return None, None, None
        table = pd.read_csv(table_path, sep='\t', index_col='channel', keep_default_na=False)
        table.index = table.index.astype(str)
        run_bads = set(run_decision(log_path, paths['bad_channels']))
        chunks = [c for c in table.columns if c not in TABLE_COLUMNS]
        sec = _chunk_seconds(table, chunks)
        if sec is None:
            logger.warning(f'Run {run}: {table_path} gives no chunk duration (no chunk_sec, one chunk): the '
                           f"session's scalp channels are judged like the contacts, bad in all runs when bad "
                           f'in one. Run step03 on this run again to judge them over the session.')
            return None, None, None
        windows_path = paths.get('scalp_windows')
        windows = None
        if windows_path and os.path.isfile(windows_path):
            windows = pd.read_csv(windows_path, sep='\t', keep_default_na=False, dtype={'channel': str})
            windows = dict(tuple(windows.groupby('channel')))
        scalp = table.index[table['type'].isin(SCALP_SESSION_TYPES)]
        present[run] = set(scalp)
        for ch in scalp:
            onsets, durations, verdicts = _scalp_units(table, ch, chunks, sec, windows)
            auto = verdicts != ''
            proposed, final = str(table.at[ch, 'proposed']) == 'True', ch in run_bads
            if final and not proposed:
                decided, decision = np.ones(len(auto), bool), 'bad by eye'
            elif proposed and not final:
                decided, decision = np.zeros(len(auto), bool), 'kept by eye'
            else:
                decided, decision = auto, 'auto'
            row = rows.setdefault(ch, {'type': table.at[ch, 'type'], 'runs': 0, 'runs_bad': 0,
                                       'session_sec': 0.0, 'bad_sec': 0.0, 'auto_sec': 0.0})
            row['runs'] += 1
            row['runs_bad'] += int(final)
            row['session_sec'] += durations.sum()
            row['bad_sec'] += durations[decided].sum()
            row['auto_sec'] += durations[auto].sum()
            for first, stop in _bad_stretches(auto):
                periods.append({'channel': ch, 'type': row['type'], 'run': run,
                                'onset_sec': round(float(onsets[first]), 3),
                                'duration_sec': round(float(onsets[stop - 1] + durations[stop - 1] - onsets[first]), 3),
                                'reason': ', '.join(sorted(set(verdicts[first:stop]) - {''})),
                                'run_decision': decision})
    night = pd.DataFrame.from_dict(rows, orient='index')
    night.index.name = 'channel'
    if night.empty:
        return night, pd.DataFrame(), present
    night['share'] = (night['bad_sec'] / night['session_sec']).round(3)
    night['share_auto'] = (night.pop('auto_sec') / night['session_sec']).round(3)
    night['bad'] = night['share'] > fraction
    night['session_h'] = (night.pop('session_sec') / 3600).round(3)
    night['bad_h'] = (night.pop('bad_sec') / 3600).round(3)
    night['fraction'] = fraction
    night = night[['type', 'runs', 'runs_bad', 'session_h', 'bad_h', 'share', 'share_auto', 'fraction', 'bad']]
    periods = pd.DataFrame(periods, columns=['channel', 'type', 'run', 'onset_sec', 'duration_sec', 'reason',
                                             'run_decision'])
    periods = periods[periods['channel'].isin(night.index[~night['bad']])]
    return night, periods, present


def _run_spans(paths, offset, duration):
    """{channel: [(start, end, reason)]} of one run, on the axis of the session (`offset`, s): the bad
    stretches the automatic rejection found - the windows of 5 s of an EEG, the chunks of the others,
    the whole run for a contact proposed for its IEDs -, and the duration of the chunks (None without
    a table)."""
    if not os.path.isfile(paths['bad_channels_tsv']):
        return {}, None
    table = pd.read_csv(paths['bad_channels_tsv'], sep='\t', index_col='channel', keep_default_na=False)
    table.index = table.index.astype(str)
    chunks = [c for c in table.columns if c not in TABLE_COLUMNS]
    sec = _chunk_seconds(table, chunks) or duration
    windows = None
    if paths.get('scalp_windows') and os.path.isfile(paths['scalp_windows']):
        windows = pd.read_csv(paths['scalp_windows'], sep='\t', keep_default_na=False, dtype={'channel': str})
        windows = dict(tuple(windows.groupby('channel')))
    spans = {}
    for ch in table.index:
        onsets, durations, verdicts = _scalp_units(table, ch, chunks, sec, windows)
        spans[ch] = [(offset + onsets[a], offset + min(onsets[b - 1] + durations[b - 1], duration),
                      ', '.join(sorted(set(verdicts[a:b]) - {''})))
                     for a, b in _bad_stretches(verdicts != '')]
        if str(table.at[ch, 'reason']) == 'ied':
            spans[ch] = [(offset, offset + duration, 'ied')]
    return spans, sec


def inspect_session(log_path, session_paths, settings, proposal):
    """The visual inspection of a session, once all its runs are checked: its runs one after the other
    in mne's browser, read from their EDF copies as the browser goes (the scalp channels only loaded,
    to filter the EOG: inspect_channels), the channels of `proposal` (the automatic decision of the
    session, or that of its last inspection) pre-selected, a line at the start of each run, and a
    panel under the signals (add_quality_panel): where each scalp channel is bad and why, and the
    contacts bad somewhere, or how many are bad at each moment. `settings`: Step03Settings.

    Returns the channels bad for the session as left in the browser - with those of `proposal` the
    browser does not show -, or None when no window can be shown (a server: the decision stands, to
    inspect later where one can, step03 run again there, No to marking the runs again)."""
    logger = setup_logger('functions - check_session_quality', log_path)
    if not can_show_windows():
        logger.warning(f'cfg.visual_inspection = True but no window can be shown here: no visual '
                       f'inspection of the session, bad channels = {sorted(proposal)}. Run step03 again '
                       f'where a window can be shown (answer No to marking the runs again)')
        return None
    raws, boundaries, spans, counts_t, counts_v, offset = [], [], {}, [], [], 0.0
    for paths in session_paths:
        run = paths['ieeg'].run
        raw = load_edf_copy(paths['edf'])
        raw, _ = prepare_run(log_path, raw, paths, settings.rules, settings.has_task, settings.min_inter_bloc)
        picks = display_picks(raw, settings.reject)
        raw = raw.copy().pick(picks)
        if picks != 'data':
            types = raw.get_channel_types()
            raw.reorder_channels([raw.ch_names[i] for i in sorted(range(len(types)), key=lambda i: picks.index(types[i]))])
        raw.info['bads'] = []
        duration = raw.n_times / raw.info['sfreq']
        run_spans, sec = _run_spans(paths, offset, duration)
        for ch, s in run_spans.items():
            spans.setdefault(ch, []).extend(s)
        # the contacts bad at each moment, chunk by chunk
        if sec:
            contacts = [s for ch, s in run_spans.items() if ch in raw.ch_names
                        and raw.get_channel_types(picks=[ch])[0] in INTRACRANIAL_TYPES]
            for t in np.arange(0, duration, sec):
                counts_t.append(offset + t)
                counts_v.append(sum(any(a <= offset + t < b for a, b, _ in s) for s in contacts))
        boundaries.append((offset, f'run {run}'))
        raws.append(raw)
        offset += duration
    common = [ch for ch in raws[0].ch_names if all(ch in r.ch_names for r in raws[1:])]
    if len(common) < len(raws[0].ch_names) or any(len(r.ch_names) != len(common) for r in raws):
        logger.warning(f'The runs of the session do not show the same channels: only the {len(common)} '
                       f'they all have are shown')
        raws = [r.pick(common) for r in raws]
    session = mne.concatenate_raws(raws, verbose='ERROR') if len(raws) > 1 else raws[0]
    session.info['bads'] = [ch for ch in proposal if ch in session.ch_names]
    logger.info(f'Inspection of the session: {len(session_paths)} run(s), {offset / 3600:.2f} h, the bad '
                f'channels of the session pre-selected: {session.info["bads"]}')
    types = dict(zip(session.ch_names, session.get_channel_types()))

    def panel(browser, names):
        rows = [(ch, spans.get(ch, [])) for ch in names
                if ch in types and (types[ch] in SCALP_REJECT_TYPES or spans.get(ch))]
        contacts = any(types.get(ch) in INTRACRANIAL_TYPES for ch in names)
        add_quality_panel(browser, rows, boundaries,
                          counts=(np.array(counts_t), np.array(counts_v)) if contacts and counts_t else None,
                          title='Bad stretches found by the automatic rejection')

    inspect_channels(session, settings.reject.LFfilt_eog, settings.reject.LFfilt_eog_bipolar, panel=panel)
    hidden = [ch for ch in proposal if ch not in session.ch_names]
    bads = sorted(set(session.info['bads']) | set(hidden))
    logger.info(f'Bad channels of the session after its inspection: {bads}')
    return bads


def check_session_quality(log_path, session_paths, ied=None, ied_rate=None, scalp_bad_fraction=None,
                          review=None, keep_visual=True):
    """step03, once every run of a session is checked: the channels bad in at least one of its runs,
    left out of all of them (the runs of a session are analysed together, with a task as without),
    written to its bad-channels file (bad_channels_session), and the PSD of the session drawn on the
    channels left (PSD_session_fig), from the spectra of its runs (save_session_psd) - nothing is
    read again. `session_paths`: the paths of every run of the session (get_sub_session_paths).

    With `scalp_bad_fraction` (cfg.scalp_bad_fraction), the scalp EEG / EOG are judged over the
    whole session instead (scalp_over_session): bad in all its runs when bad over more than that share
    of it, kept in all of them otherwise - a channel bad over a stretch of one run is not lost for the
    night. That decision is added as the last line of the bad-channels file of each run (method
    'session', the one step04 reads; the run's own stays above it: run_decision), the share of each in
    <session>_scalp_night.tsv and the bad stretches of those kept in <session>_scalp_bad_periods.tsv.
    The contacts stay bad in all the runs when bad in one.

    `review`, the visual inspection of the session (inspect_session, as a callable of the decision it
    pre-selects), changes that decision: a channel it marks is bad in every run, one it keeps in none.
    The decision of the last inspection, when `keep_visual` (the runs not marked again since), is
    pre-selected instead of the automatic one - and stands when no inspection opens. The session's
    bad-channels file then holds the automatic decision, then that of the inspection (its last line).

    Returns the union, or None when a run has no bad-channels file (never checked): nothing is
    written then, a union of some runs only would be wrong. The figure is left out, with a warning,
    when a run has no spectra - checked by a step03 older than them: run step03 on it again.

    With `ied` (Step03Settings.ied), the figure of the IEDs of the contacts over the whole session
    too (ied_detection.plot_session_contact_ieds: their detections read, nothing detected), the
    rejection `ied_rate` in its title, and a second on the contacts kept, the bad channels of the
    session left out (*_contacts_kept.png)."""
    logger = setup_logger('functions - check_session_quality', log_path)
    first = session_paths[0]
    unchecked = [p['ieeg'].run for p in session_paths if not os.path.isfile(p['bad_channels'])]
    if unchecked:
        logger.warning(f"Run(s) {unchecked} have no bad-channels file: the session's bad channels "
                       f"({os.path.basename(first['bad_channels_session'])}) and PSD are not written. "
                       f"Run step03 on these runs.")
        return None
    per_run = [(p['ieeg'].run, run_decision(log_path, p['bad_channels'])) for p in session_paths]
    night = periods = present = None
    if scalp_bad_fraction is not None:
        night, periods, present = scalp_over_session(log_path, session_paths, scalp_bad_fraction)
    why = 'bad in at least one run'
    if night is not None:
        scalp = set(night.index)
        bad_scalp = set(night.index[night['bad']]) if len(night) else set()   # no scalp channel in the session
        why = (f'a contact bad in at least one run, a scalp channel over more than {scalp_bad_fraction:g} '
               f'of the session')
        per_run = [(run, sorted({ch for ch in bads if ch not in scalp} | (bad_scalp & present[run])))
                   for run, bads in per_run]
        if len(night):
            lines = [f"    {ch:<8} {r['type']:<4} bad over {100 * r['share']:5.1f}% of the session "
                     f"({r['bad_h']:.2f} h of {r['session_h']:.2f}; {100 * r['share_auto']:.1f}% by the measures "
                     f"alone; bad in {r['runs_bad']} of its {r['runs']} runs)"
                     f"{'   -> BAD for the session' if r['bad'] else ''}" for ch, r in night.iterrows()]
            logger.info(f'Scalp channels over the session, bad above {scalp_bad_fraction:g} of it '
                        f'(cfg.scalp_bad_fraction):\n' + '\n'.join(lines))
        for key, data in (('scalp_night', night), ('scalp_bad_periods', periods)):
            if first.get(key):
                data.to_csv(first[key], sep='\t', index=key == 'scalp_night', na_rep='n/a')
                logger.info(f'Written: {first[key]}', extra={'to_console': False})
    else:
        for key in ('scalp_night', 'scalp_bad_periods'):
            if first.get(key) and os.path.isfile(first[key]):
                os.remove(first[key])
                logger.info(f'Removed (no decision of the scalp channels over the session now): {first[key]}')
    # the visual inspection of the session, the automatic decision (or that of its last inspection)
    # pre-selected: a channel it marks is bad in every run, one it keeps in none
    auto = sorted(set().union(*[set(b) for _, b in per_run]))
    previous = visual_session_decision(first['bad_channels_session']) if keep_visual else None
    proposal = previous if previous is not None else auto
    final = review(proposal) if review is not None else None
    if final is None and previous is not None:
        logger.info(f'Decision of the last inspection of the session kept: {previous}')
        final = previous
    if final is not None:
        added = set(final) - set(auto)
        per_run = [(run, sorted((set(b) & set(final)) | added)) for run, b in per_run]
    if night is not None or final is not None:
        line_why = why if final is None else f'{why}; then the visual inspection of the session'
        for paths, (run, b) in zip(session_paths, per_run):
            _set_session_line(paths['bad_channels'], b, line_why)
    else:
        # the run's own decision in force again (a decision over the session from an earlier run left out)
        for paths in session_paths:
            _set_session_line(paths['bad_channels'], None)
    bads = write_bad_channels_session(first['bad_channels_session'], per_run, why,
                                      auto=auto if final is not None else None)
    logger.info(f'{len(bads)} channel(s) bad for the session ({why}'
                f'{", then the visual inspection" if final is not None else ""}), left out of all its runs: '
                f"{bads} ({first['bad_channels_session']})")
    no_spectra = [p['ieeg'].run for p in session_paths if not os.path.isfile(p['PSD_spectra'])]
    if no_spectra:
        logger.warning(f"No PSD of the session ({os.path.basename(first['PSD_session_fig'])}): run(s) "
                       f"{no_spectra} have no spectra (*_PSD_allChannels.npz), checked by an older step03 "
                       f"or their PSD failed: run step03 on them again")
    else:
        save_session_psd([p['PSD_spectra'] for p in session_paths], bads, first['PSD_session_fig'])
    if ied is not None:
        rejection = (f'contacts rejected from {ied_rate:g} IEDs per minute over their run' if ied_rate is not None
                     else 'no contact rejected on them')
        plot_session_contact_ieds(log_path, session_paths, ied, rejection)
        # the same, on the contacts left by step03: the bad channels of the session left out
        plot_session_contact_ieds(log_path, session_paths, ied,
                                  f'contacts kept by step03, the {len(bads)} bad in at least one run left out; '
                                  f'{rejection}', bads=bads)
    return bads
