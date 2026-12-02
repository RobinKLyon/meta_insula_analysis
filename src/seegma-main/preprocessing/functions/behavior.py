"""step02: the behavioural file, read, filtered, saved, and compared with the triggers - and, before
it, concatenate_behavior.py: the logs of the blocks of a session made into that file
(block_groups, concatenate_group, read_block_log; seegma.io.behav does the concatenation).

The functions read no configuration: the task settings travel together as a TaskDesign
(triggers.py), which step02 builds once from its cfg and passes on.
"""
from ._common import *  # shared imports (os, np, pd, mne, plt, setup_logger, ...)
from ._cfg_defaults import _as_columns
from .triggers import select_epoching_events
from seegma.io.behav import load_mat_block, load_session
from seegma.version import stamp

__all__ = ['BLOCK_LOG', 'TSV_ROUNDING', 'COARSE_BELOW', 'coarse_columns', 'read_block_log', 'block_groups',
           'concatenate_group', 'check_cmp_config', 'save_behavior', 'select_trials', 'compare_behav_ephy',
           'MAX_CLOCK_DRIFT_PPM', 'DRIFT_AGREEMENT_PPM']


# ======================================================================
# concatenate_behavior.py: one behavioural file per session from the logs of its blocks
# ======================================================================

# sub-<id>_ses-<id>_run-<n>_<anything>.tsv: the log of one block of one session
BLOCK_LOG = re.compile(r'^(sub-[^_]+)_(ses-[^_]+)_run-\d+_.*\.tsv$')


# A number the .tsv logs write rounded: they keep 6 decimals, which leaves fewer than 4 significant
# digits below 1e-3 (a sound intensity of 0.000123). TSV_ROUNDING is that rounding, COARSE_BELOW the
# magnitude under which it costs those digits
TSV_ROUNDING = 1e-6
COARSE_BELOW = 1e-3


def _exact_from_mat(block, mat):
    """`block` (the trials of a .tsv) with each numeric column the .mat also holds, under the same
    name, taken from the .mat: the .tsv rounds its numbers (TSV_ROUNDING), the .mat does not. Taken
    only when the two agree within that rounding - the same quantity, more precisely -, else the
    .tsv is kept. block.attrs['exact_from_mat']: the columns taken, ['mat_disagrees']: the others."""
    taken, disagree = [], []
    for column in block.columns:
        if column in ('actual_start', 'k_in_block') or column not in mat.columns:
            continue
        tsv = pd.to_numeric(block[column], errors='coerce')
        exact = pd.to_numeric(mat[column], errors='coerce').to_numpy(float)
        both = tsv.notna().to_numpy() & np.isfinite(exact)
        if not both.any() or np.array_equal(tsv.to_numpy(float)[both], exact[both]):
            continue                       # not a number, or nothing to gain
        if np.allclose(tsv.to_numpy(float)[both], exact[both], rtol=TSV_ROUNDING, atol=TSV_ROUNDING):
            block[column] = np.where(np.isfinite(exact), exact, tsv.to_numpy(float))
            taken.append(column)
        else:
            disagree.append(column)
    block.attrs['exact_from_mat'], block.attrs['mat_disagrees'] = taken, disagree
    return block


def coarse_columns(table, exclude=()):
    """The numeric columns of `table` written at TSV_ROUNDING with values below COARSE_BELOW: fewer
    than 4 significant digits left. Integers (codes, counts) are not."""
    coarse = []
    for column in table.columns:
        if column in exclude:
            continue
        values = pd.to_numeric(table[column], errors='coerce').dropna().to_numpy(float)
        values = values[values != 0]
        if not len(values) or np.all(values == np.round(values)):
            continue
        steps = values / TSV_ROUNDING
        if np.abs(values).min() < COARSE_BELOW and np.allclose(steps, np.round(steps), atol=1e-6):
            coarse.append(column)
    return coarse


def read_block_log(tsv_path):
    """The trials of one block of the consciousNap logs: the rows of its .tsv that are trials (their
    `sub` column names the subject; the others are timing lines), with the actual_start of each - the
    onset of the trial, a Unix timestamp - from the .mat beside it (P.T(k).actual_start). A number
    the .mat holds too, under the same name, is taken from it: the .tsv rounds it (_exact_from_mat).

    Another paradigm writing its logs another way needs a reader of its own: one block file in, one
    row per trial out (seegma.io.behav.load_session, `read_block`)."""
    mat_path = os.path.splitext(tsv_path)[0] + '.mat'
    name = os.path.basename(tsv_path)
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(f'{name} has no .mat beside it ({os.path.basename(mat_path)}), which holds '
                                f'the trial onsets. Put the .mat there, or move the block out of the '
                                f'folder and the session goes without it.')
    block = pd.read_csv(tsv_path, sep='	')
    if 'sub' in block.columns:
        block = block[block['sub'].astype(str).str.match(r'^sub-.+')].reset_index(drop=True)
    mat = load_mat_block(mat_path)          # every field of every trial
    if len(mat) != len(block):
        raise ValueError(f'{name}: {len(block)} trial(s) in the .tsv and {len(mat)} in its .mat. '
                         f'Which onset goes with which trial cannot be told: check the block.')
    if 'actual_start' not in mat:
        raise ValueError(f'{name}: its .mat holds no actual_start (P.T(k).actual_start): the onsets of '
                         f'this block are lost')
    block = block.assign(actual_start=mat['actual_start'].to_numpy(), k_in_block=mat['k_in_block'])
    return _exact_from_mat(block, mat)


def block_groups(blocks_dir):
    """{label: (subject, session)} of the block logs of `blocks_dir` (paths.get_behaviour_paths: the
    behav folder of a session), one group per session written in their names, its label that session
    without 'ses-': sub-xxxx_ses-nap_run-07_... and sub-xxxx_ses-psychometric_run-05_... are the
    groups 'nap' and 'psychometric', when one recording session holds the blocks of two tasks.
    Raises when there is none, or when the logs name several subjects."""
    groups = sorted({BLOCK_LOG.match(name).groups() for name in os.listdir(blocks_dir)
                     if BLOCK_LOG.match(name)})
    if not groups:
        raise FileNotFoundError(f'No block log in {blocks_dir} (sub-<id>_ses-<id>_run-<n>_<...>.tsv)')
    subjects = sorted({sub for sub, _ses in groups})
    if len(subjects) > 1:
        raise ValueError(f'{blocks_dir} holds the logs of several subjects {subjects}')
    return {ses[len('ses-'):]: (sub, ses) for sub, ses in groups}


def concatenate_group(blocks_dir, sub, ses, read_block=read_block_log):
    """The block logs of one group of `blocks_dir` (block_groups), concatenated in run order by
    seegma.io.behav.load_session - nothing skipped -, with the columns run, log_file, k_in_block and
    trial. A block with no .mat, a restarted block (two files with one run number) or onsets out of
    order stop it. A .mat without its .tsv is listed in table.attrs['companions_without_block'] - not
    those whose name extends a block's (sub-xxxx_ses-nap_run-07_..._soundvect.mat): files of that
    block. table.attrs also lists the columns taken from the .mat for their precision
    ('exact_from_mat'), those the .mat holds with other values ('mat_disagrees', the .tsv kept) and
    those left with fewer than 4 significant digits ('coarse', coarse_columns)."""
    pattern = os.path.join(blocks_dir, f'{sub}_{ses}_run-*.tsv')
    notes = {'exact_from_mat': set(), 'mat_disagrees': set()}

    def read(path):
        block = read_block(path)
        for key in notes:
            notes[key].update(block.attrs.get(key, ()))
        return block

    table = load_session(pattern, read_block=read, onset='actual_start', companions=('.mat',))
    for key, columns in notes.items():
        table.attrs[key] = sorted(columns)
    table.attrs['coarse'] = coarse_columns(table, exclude=notes['exact_from_mat'])
    stems = [os.path.splitext(name)[0] for name in table['log_file'].unique()]
    table.attrs['companions_without_block'] = [
        name for name in table.attrs['companions_without_block']
        if not any(os.path.splitext(name)[0].startswith(stem) for stem in stems)]
    return table


def _sum_columns(log_path, behav_raw, names, field):
    """The behav column named by a cfg field, or the sum of them when the field names several.

    Summing is how a time is rebuilt from the pieces a PsychoPy export writes (e.g. a reaction time
    plus the onset it is counted from). Missing columns are named in the error, with the ones the
    file does have, because a renamed column in an export is the usual cause.
    """
    logger = setup_logger('functions - save_behavior', log_path)
    cols = _as_columns(names)
    if not cols:
        logger.error(f'cfg.{field} is empty: the behav event to compare with the ephy file must be named')
        raise ValueError(f'cfg.{field} is empty: name the behav column holding the compared event')
    missing = [c for c in cols if c not in behav_raw.columns]
    if missing:
        logger.error(f'cfg.{field} column(s) {missing} are absent from the behav file. '
                     f'Columns available: {list(behav_raw.columns)}')
        raise ValueError(f'cfg.{field} column(s) {missing} are absent from the behav file.')
    if len(cols) == 1:
        logger.info(f'cfg.{field}: {cols[0]!r}', extra={'to_console': False})
        return behav_raw[cols[0]]
    logger.info(f'cfg.{field}: {cols} summed', extra={'to_console': False})
    return behav_raw[cols].sum(axis=1)


def check_cmp_config(log_path, design):
    """Validate the behav/ephy comparison fields of cfg before they are used.

    The reference the compared event is expressed against is declared, not computed: cmp_behav_ref
    (a behav column) and cmp_ephy_ref (a trigger name) name an event of the SAME TRIAL, and leaving
    them empty means the reference is the first trial instead - the same 'nothing configured means
    nothing done' contract as cfg.stim_chans or cfg.correct_sequence. Two ways to get it wrong are
    worth catching here rather than as a puzzling result.
    """
    logger = setup_logger('functions - check_cmp_config', log_path)
    # A reference on one side only would compare a within-trial interval with a time since the start
    # of the task: two different quantities.
    if bool(design.cmp_behav_ref) != bool(design.cmp_ephy_ref):
        named, empty = ('cmp_behav_ref', 'cmp_ephy_ref') if design.cmp_behav_ref else ('cmp_ephy_ref', 'cmp_behav_ref')
        logger.error(f'cfg.{named} is set but cfg.{empty} is empty')
        raise ValueError(
            f'cfg.{named} is set but cfg.{empty} is empty: a same-trial reference needs both. '
            f'Fill cfg.{empty} too, or leave both empty to time both files from their first trial.')
    # Which events belong to the same trial is what cfg.correct_sequence establishes (see
    # triggers.extract_good_trials): without it every event carries trial=0 and there is no trial to
    # take a reference from.
    if design.cmp_ephy_ref and not design.correct_sequence:
        logger.error('cfg.cmp_ephy_ref needs cfg.correct_sequence, which is empty')
        raise ValueError(
            "cfg.cmp_ephy_ref = {!r}: a reference in the same trial needs the trials numbered by "
            'cfg.correct_sequence, which is empty. Give the trigger sequence of a trial there, or '
            'leave cmp_ephy_ref and cmp_behav_ref empty.'.format(design.cmp_ephy_ref))
    if design.cmp_ephy_ref and design.cmp_ephy_ref not in design.original_mapping.values():
        logger.error(f'cfg.cmp_ephy_ref = {design.cmp_ephy_ref!r} is not a trigger of cfg.original_mapping')
        raise ValueError(f'cfg.cmp_ephy_ref = {design.cmp_ephy_ref!r} is not one of the trigger names of '
                         f'cfg.original_mapping: {sorted(map(str, design.original_mapping.values()))}')
    if design.cmp_behav_ref:
        logger.info(f'Comparison against {design.cmp_ephy_ref!r} / {design.cmp_behav_ref} of the SAME trial')
    else:
        logger.info('Comparison against the first trial of each file', extra={'to_console': False})


def save_behavior(log_path, behav_raw, output_path, design):
    """Build the derivative behav table from the columns named in the task configuration and save it.

    Only the columns of interest are read from behav_raw - the values of cfg.columns_behav, plus
    cfg.cmp_behav and cfg.cmp_behav_ref - so the returned behav_data already holds nothing but them.
    The rows that are empty in ALL of those columns are then dropped:
    a behavioural file (typically a PsychoPy export)
    has one row per routine iteration, so its instruction/training/calibration rows are blank in every
    task column and must go before the epoching triggers are compared with the ephys file. A real
    trial missing a single value is kept (how='all').
    """
    logger = setup_logger('functions - save_behavior', log_path)
    behav_data = pd.DataFrame() # Initialize new dataFrame
    if not design.columns_behav:
        logger.error('No behavior to save according to cfg.columns_behav. '
                     'Triggers needs to be saved for further processing.')
        raise ValueError('No behavior to save according to cfg.columns_behav. '
                         'Triggers needs to be saved for further processing.')
    # Iterating over the columns of interest (cfg.columns_behav)
    for key, val in design.columns_behav.items():
        val = _as_columns(val)      # one column ('condition') or several summed (['rt', 'onset'])
        missing = [c for c in val if c not in behav_raw.columns]
        if missing:
            logger.error(f'Column(s) {missing} of columns_behav["{key}"] are absent from the '
                         f'behav file. Columns available: {list(behav_raw.columns)}')
            raise ValueError(f'Column(s) {missing} of columns_behav["{key}"] are absent from '
                             f'the behav file.')
        if len(val) == 1:
            behav_data[key] = behav_raw[val[0]]
            logger.info(f'"{val[0]}" saved in "{key}" in the new behav file', extra={'to_console': False})
        else:
            behav_data[key] = behav_raw[val].sum(axis=1) # Sums columns of the original behav file in the corresponding column of the new file
            logger.info(f'"{val}" have been summed in "{key}" in the new behav file', extra={'to_console': False})

    # Create a column 'cmp_ephy' in the behav file containing the timing of the trigger that will be compared with the ephy file
    behav_data['cmp_ephy'] = _sum_columns(log_path, behav_raw, design.cmp_behav, 'cmp_behav')
    # And, when the behavioural clock restarts at each trial, the reference of the SAME trial that
    # event is expressed against (cfg.cmp_behav_ref). Added before the row-dropping below so that it
    # stays aligned with the trials it belongs to.
    if design.cmp_behav_ref:
        behav_data['cmp_ref'] = _sum_columns(log_path, behav_raw, design.cmp_behav_ref, 'cmp_behav_ref')

    # behav_data now holds only the columns of interest: drop the rows that are empty in ALL of them
    # (the instruction / training / calibration rows at the top of a PsychoPy export, blank in every
    # task column) so that what is saved and compared with the ephys file is one row per task trial.
    # how='all', not 'any': a real trial with a single missing value (e.g. no response) is kept.
    n_before = len(behav_data)
    behav_data = behav_data.dropna(how='all').reset_index(drop=True)
    logger.info(f'{n_before - len(behav_data)} fully-empty row(s) dropped from the behav file, '
                f'{len(behav_data)} trial(s) left', extra={'to_console': n_before > len(behav_data)})

    # Express the compared event against its reference. Both cases are the same subtraction, the
    # reference is simply a series or a scalar (see the note on cmp_behav_ref in cfg.py):
    #   cmp_behav_ref filled -> an event of the SAME trial, when the behavioural clock restarts at
    #                           every trial (FaceDuration) and a difference to the first trial would
    #                           mean nothing;
    #   cmp_behav_ref empty  -> the first trial, when the behavioural clock runs from the start of
    #                           the task (MetaMosquito, AudioWake, consciousNap).
    if design.cmp_behav_ref:
        behav_data['diff'] = behav_data['cmp_ephy'] - behav_data['cmp_ref']
        logger.info(f'Behav events expressed against {design.cmp_behav_ref} of the same trial '
                    f'(the behavioural clock restarts at each trial)', extra={'to_console': False})
    else:
        behav_data['diff'] = behav_data['cmp_ephy'] - behav_data['cmp_ephy'][0]
        logger.info('Behav events expressed against the first trial (the behavioural clock runs '
                    'from the start of the task)', extra={'to_console': False})
    # Save new behav file
    behav_data.to_csv(path_or_buf=output_path, sep=',', index=False) 
    logger.info(f'Behavior saved in {output_path}', extra={'to_console': False})
    return behav_data


def select_trials(log_path, df, expression, field, former_name):
    """Keep the rows of `df` matching `expression`, a pandas query written in cfg.

    `expression` is a boolean condition on the COLUMNS, e.g. 'timeout == 0' or
    'modality != "catch"'. Empty or None keeps every row - the same "nothing configured means nothing
    done" contract as cfg.stim_chans or cfg.crop_display_chans.

    Written as a query rather than eval'd as Python (which is what this used to be):
      - the expression no longer has to know the name of the variable holding the dataframe, which
        made it break the moment that local was renamed or moved into a function;
      - it cannot execute arbitrary code, only filter rows;
      - an unknown column is reported by name, instead of surfacing as a NameError from inside eval.

    `former_name` is the variable the old expressions referred to ('behav_raw', 'meta'), used only to
    recognise a configuration that has not been migrated and say how to translate it.
    """
    logger = setup_logger('functions - select_trials', log_path)
    expr = str(expression).strip() if expression is not None else ''
    if not expr:
        logger.info(f'No cfg.{field}: every one of the {len(df)} rows is kept', extra={'to_console': False})
        return df.reset_index(drop=True)

    if re.search(rf'\b{re.escape(former_name)}\b', expr):
        logger.error(f'{field} = {expr!r} is written in the old form, as Python evaluated against '
                     f'the variable {former_name!r}')
        raise ValueError(
            f"cfg.{field} = {expr!r} is Python on '{former_name}': expected a pandas query on the "
            f"""columns, e.g. 'timeout == 0' for '{former_name}.loc[({former_name}["timeout"]==0)]'. """
            f'None keeps every trial.')

    try:
        kept = df.query(expr)
    except Exception as e:
        logger.error(f'{field} = {expr!r} could not be applied ({type(e).__name__}: {e}). '
                     f'Columns available: {list(df.columns)}')
        raise ValueError(f'cfg.{field} = {expr!r} could not be applied to this file '
                         f'({type(e).__name__}: {e}). Columns available: {list(df.columns)}')
    logger.info(f'{field} = {expr!r}: {len(kept)} of {len(df)} rows kept')
    # The index is reset because later code addresses the first row as [0]: without this, filtering
    # out the first trial would make that lookup fail.
    return kept.reset_index(drop=True)


def compare_behav_ephy(log_path, behav_data, all_events_df, output_path, design, measured_drift_ppm=None):
    """Compare the timing of the epoching triggers between the behavioural and the ephys file.

    `measured_drift_ppm` is the clock drift measured independently of the triggers, when the recording
    allows it (see _remove_clock_drift).

    `all_events_df` is the events table step02 computes (columns 'code' and 'time_s'), not the BIDS
    events.tsv: the comparison then happens in the same step that found the triggers, before the BIDS
    dataset is written, so a mismatch is seen before it is propagated.
    """
    logger = setup_logger('functions - compare_behav_ephy', log_path)
    # The events of cfg.trig_epochs in a good trial - the same selection step05_B epochs
    events_df = select_epoching_events(log_path, all_events_df, design)
    good_events_df = all_events_df[all_events_df['good_trial'] == True]
    # Check the number of correct trial according to the behav and physio file
    nbTrials_ephy = len(events_df)
    logger.info(f'Number of trials according to the ephy file: {nbTrials_ephy}')
    nbTrials_behav = len(behav_data)
    logger.info(f'Number of trials according to the behav file: {nbTrials_behav}')
    
    diff_trig = abs(nbTrials_behav - nbTrials_ephy)
    if nbTrials_ephy > nbTrials_behav:
        logger.warning(f'There are {diff_trig} more {design.trig_epochs} trigger(s) in the ephy file than in the behav file')
        logger.warning(f'{diff_trig} last {design.trig_epochs} trigger(s) removed from ephy')
        events_df = events_df[:-diff_trig]
        txt_fig = f'{diff_trig} last {design.trig_epochs} trigger(s) removed from ephy'
    elif nbTrials_ephy < nbTrials_behav:
        # In this case, no need to reduce the size of behav_data since we later loop on reworked_events
        logger.warning(f'There are {diff_trig} less {design.trig_epochs} trigger(s) in the ephy file than in the behav file')
        logger.warning(f'{diff_trig} last trials removed from behavior')
        behav_data = behav_data[:-diff_trig]
        txt_fig = f'{diff_trig} last trials removed from behavior'
    else:
        txt_fig = 'Same number of trials in the ephy and behav file'
    
    # The ephys events are expressed against the same reference as the behavioural ones (see
    # save_behavior and check_cmp_config): an event of the SAME trial when cfg.cmp_ephy_ref names one,
    # the first trial otherwise. Same subtraction in both cases - the reference is a series or a
    # scalar.
    if design.cmp_ephy_ref:
        ref_codes = [k for k, v in design.original_mapping.items() if v == design.cmp_ephy_ref]
        # earliest occurrence of the reference trigger in each trial, as the compared event is taken
        ref_by_trial = good_events_df[good_events_df['code'].isin(ref_codes)] \
            .groupby('trial')['time_s'].min()
        events_ref = events_df['trial'].map(ref_by_trial)
        orphans = events_df.loc[events_ref.isna(), 'trial'].tolist()
        if orphans:
            logger.error(f'Trial(s) {orphans} carry no {design.cmp_ephy_ref!r} event to be expressed against')
            raise ValueError(
                f'Trial(s) {orphans} carry no {design.cmp_ephy_ref!r} trigger, which cfg.cmp_ephy_ref '
                f'names as the reference of the same trial. Check that this trigger is part of '
                f'cfg.correct_sequence ({design.correct_sequence}) so that every valid trial holds one.')
        logger.info(f'Ephy events expressed against {design.cmp_ephy_ref!r} of the same trial')
        events_diff = events_df['time_s'].reset_index(drop=True) - events_ref.reset_index(drop=True)
    else:
        logger.info('Ephy events expressed against the first trial')
        events_diff = events_df['time_s'] - events_df['time_s'].iloc[0]
    behav_diff = behav_data['diff'].reset_index(drop=True).astype(float)
    events_diff = events_diff.reset_index(drop=True).astype(float)
    cmp_raw = (events_diff - behav_diff).abs()
    cmp_triggers, drift_ppm, drift_method = _remove_clock_drift(log_path, events_diff, behav_diff,
                                                                cmp_raw, design, measured_drift_ppm)
    logger.info(f'Differene between behav and ephy file: {cmp_triggers}',extra={'to_console': False})
    # Checks that differences between triggers in behav and ephys file don't exceed 50 ms (given that cfg.err=0.05)
    err_triggers = np.where(cmp_triggers > design.err)[0]
    if len(err_triggers) !=0:
        logger.info(f'CAREFUL: {len(err_triggers)} trigger(s) more than {design.err * 1000:.0f} ms apart '
                    f'between the behavioral and the electrophysiological files'
                    + (' once the clock drift is removed' if drift_ppm is not None else ''))
        logger.info(f'{cmp_triggers[err_triggers]} seconds between behav and ephy file triggers at indices {err_triggers}', extra={'to_console': False})

    # Saving the results. Every series is re-indexed before being put side by side - assigning one
    # that still carried a non-contiguous index (e.g. after slicing events_df above) would let pandas
    # align on that index instead of on position, scattering values over the wrong rows.
    check_tab = pd.DataFrame()
    check_tab['behav_diff'] = behav_diff
    check_tab['ephy_diff'] = events_diff
    check_tab['cmp_raw'] = cmp_raw              # |ephys - behav|, clock drift included
    check_tab['cmp'] = cmp_triggers             # the same, clock drift removed: what cfg.err is checked on
    if drift_ppm is not None:
        check_tab.loc[0, 'clock_drift_ppm'] = round(drift_ppm, 1)
        check_tab.loc[0, 'clock_drift_method'] = drift_method
    if nbTrials_behav != nbTrials_ephy:
        check_tab.loc[0, 'comments'] = txt_fig
        check_tab.loc[0, 'nb_trials_behav'] = nbTrials_behav
        check_tab['nb_trials_behav'] = check_tab['nb_trials_behav'].astype('Int64')
        check_tab.loc[0, 'nb_trials_ephy'] = nbTrials_ephy
        check_tab['nb_trials_ephy'] = check_tab['nb_trials_ephy'].astype('Int64')
    check_tab.to_csv(output_path, sep=',', index=False)
    logger.info(f'Comparison saved in {output_path}', extra={'to_console': False})
    
    # Plotting the results
    plt.figure()
    # Both curves, always: the grey one is the difference as it is, the blue one what cfg.err is
    # checked on - the same one when no drift was removed
    plt.plot(cmp_raw, color='0.6', label='raw difference')
    plt.plot(cmp_triggers, color='C0',
             label=(f'clock drift removed ({drift_ppm:+.1f} ppm, {drift_method})' if drift_ppm is not None
                    else 'no drift removed'))
    for err in err_triggers:
        plt.plot(err,cmp_triggers[err],'ro')
        plt.text(err,cmp_triggers[err],'err='+str(round(cmp_triggers[err],3))+' (index=' + str(err) + ')')
    plt.axhline(design.err, color='r', linestyle=':', linewidth=1)
    plt.xlabel('trial')
    plt.ylabel('|ephys - behav| (s)')
    plt.legend(fontsize=8)
    plt.title(txt_fig)
    stamp(plt.gcf())
    plt.savefig(output_path.replace('.csv', '.png'))
    plt.close()
    logger.info(f'Figure saved in {output_path.replace(".csv", ".png")}')


# A clock drift between the amplifier and the stimulation PC is a few tens of ppm (45 ppm measured on
# a UAB recording: its "2048 Hz" is 2048.09 Hz by the PC clock); quartz clocks are rated within about
# +/-100 ppm, so two of them differ by 200 ppm at most. Beyond that the fitted "drift" is no clock: the
# two files do not describe the same trials (a trial missing or added on one side), and removing it
# would hide exactly what the comparison is there to reveal.
MAX_CLOCK_DRIFT_PPM = 200

# How far the drift fitted on the triggers may be from the one measured on the clocks before the
# difference is reported. The fit is precise to a few ppm (15 ms of jitter over 20 minutes and 150
# trials): beyond this, part of the trend of the triggers is not explained by the clocks.
DRIFT_AGREEMENT_PPM = 10


def _remove_clock_drift(log_path, events_diff, behav_diff, cmp_raw, design,
                        measured_drift_ppm=None):
    """The ephys - behav differences once the drift between the two CLOCKS is removed.

    The recording is timed by the amplifier's clock, the behavioural file by the stimulation PC's.
    No two quartz clocks run at exactly the same rate, so compared against the FIRST trial the two time
    bases drift apart linearly - 2.7 ms per minute at 45 ppm, over 50 ms after 20 minutes - although
    every trigger is where it should be. With ephys times e and behavioural times b (both from the
    first trial), e = (1 + drift) * b + offset + jitter, and the jitter is what cfg.err is checked on.

    The drift is taken, by order of preference:
      - MEASURED on the clocks themselves, when the recording holds the PC time (BCI2000 SourceTime):
        independent of the triggers, it leaves them nothing to absorb. The drift fitted on the
        triggers is still computed, and a disagreement between the two reported: it would mean that
        part of the trend of the triggers is not the clocks;
      - otherwise FITTED on the triggers (straight line, least squares), and only when it is a
        plausible clock drift (MAX_CLOCK_DRIFT_PPM).
    The offset is fitted in both cases: it also absorbs the jitter of the first trial, which taking
    that trial as the reference would otherwise add to every other one.

    Not applied to a comparison against an event of the SAME trial (cfg.cmp_ephy_ref / cmp_behav_ref):
    the compared durations are a few seconds long, over which a drift is negligible.

    Returns (differences to check, drift in ppm or None when none was removed, 'SourceTime' / 'fitted').
    """
    logger = setup_logger('functions - remove_clock_drift', log_path)
    if design.cmp_ephy_ref or len(events_diff) < 3 or float(np.ptp(behav_diff)) == 0:
        return cmp_raw, None, None
    fitted_slope, _ = np.polyfit(behav_diff, events_diff, 1)
    fitted_ppm = (fitted_slope - 1) * 1e6

    if measured_drift_ppm is not None:
        drift_ppm, method = measured_drift_ppm, 'SourceTime'
        if abs(fitted_ppm - measured_drift_ppm) > DRIFT_AGREEMENT_PPM:
            logger.warning(f'The triggers drift by {fitted_ppm:+.1f} ppm against the behavioural file but '
                           f'the clocks by {measured_drift_ppm:+.1f} ppm (SourceTime): the clocks do not '
                           f'explain the whole trend. Check the raw difference (grey curve) for triggers '
                           f'increasingly delayed.')
        else:
            logger.info(f'The triggers drift by {fitted_ppm:+.1f} ppm, as the clocks do '
                        f'({measured_drift_ppm:+.1f} ppm, SourceTime): the trend is the clocks alone')
    elif abs(fitted_ppm) > MAX_CLOCK_DRIFT_PPM:
        logger.warning(f'The ephys and behav times differ by a rate of {fitted_ppm:+.0f} ppm, beyond any '
                       f'clock drift ({MAX_CLOCK_DRIFT_PPM} ppm at most): the two files probably do not '
                       f'describe the same trials. The raw differences are checked, uncorrected.')
        return cmp_raw, None, None
    else:
        drift_ppm, method = fitted_ppm, 'fitted'

    slope = 1 + drift_ppm * 1e-6
    offset = float(np.mean(events_diff - slope * behav_diff))   # least squares for a fixed slope
    residuals = (events_diff - (slope * behav_diff + offset)).abs()
    logger.info(f'Clock drift between the recording and the behavioural file: {drift_ppm:+.1f} ppm '
                f'({method}, {drift_ppm * 60e-3:+.2f} ms per minute), offset {offset * 1000:+.1f} ms - '
                f'removed before checking cfg.err. Largest difference: {cmp_raw.max() * 1000:.0f} ms raw, '
                f'{residuals.max() * 1000:.0f} ms without the drift.')
    return residuals, drift_ppm, method
