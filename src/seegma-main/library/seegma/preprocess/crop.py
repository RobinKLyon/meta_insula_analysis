"""Manual selection of the period of interest of a recording, before it is copied.

Cropping before the copy rather than later means the copy holds only the period that matters: one
single time base for the whole analysis, a smaller file, and no stimulus artefact from outside the
task to confuse the trigger detection. Nothing is lost - the source recording is untouched, so a
period chosen wrongly is undone by deleting the copy and making it again (the pipeline's step01):
the window reopens with the period chosen before already drawn, to keep, change or delete.

crop_manually narrows the export window of a recording opened by seegma.io.export.open_recording:
the samples outside the chosen period are simply never read. It opens mne's browser (the mne-qt
browser where Qt runs: ``pip install seegma[gui]``); nothing here imports Qt itself.

Provenance: preprocessing/functions/crop.py (Flore Boscher), whole. What changed on the way: no
log_path (the ``seegma.preprocess.crop`` logger); cfg.channel_naming, cfg.crop_display_chans and
cfg.stim_chans are the arguments convention, display_chans and stim_chans; the cfg.crop_manually gate
is the caller's (step01).
"""
import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd

import mne

from ..chunking import memory_budget_bytes
from ..io.formats import read_source_annotations, read_source_chunk
from ..naming import name_forms
from .cleaning import get_unit_factors

__all__ = ["crop_manually", "PREVIOUS_CROP"]

logger = logging.getLogger(__name__)

DISPLAY_SFREQ = 128  # the browser is only used to pick a period: no need for the full rate


def crop_manually(recording, crop_path, convention, display_chans=None, stim_chans=None):
    """Narrow the export window of `recording` (from seegma.io.export.open_recording) to a period of
    interest chosen by hand, or leave it whole. Returns the same dict.

    `convention` names the channels (seegma.naming), `display_chans` and `stim_chans` choose
    those shown (see _display_channels; cfg.crop_display_chans and cfg.stim_chans in the pipeline,
    which calls this only when cfg.crop_manually is True).

    Opens the recording in the mne-qt browser and WAITS (block=True). The period runs from
    the FIRST annotation drawn to the END of the LAST one, so it can be marked two ways:
      - one drag over the whole period, when it fits on screen;
      - a SHORT DRAG at its start and another at its end, scrolling in between. This is the practical
        one for a long period: the browser shows 30 s at a time.

    Marks have to be DRAGGED, not clicked: mne-qt-browser only creates an annotation from a drag
    (_widgets.py, mouseDragEvent) and its click handler does nothing in annotation mode. Keep the two
    marks well apart: on finishing a drag the browser merges any annotation of the SAME description
    that overlaps the new one, so two marks drawn close together become one (which is also why a
    second mark can look like it deleted the first).

    Closing the window without annotating means "keep the whole recording" - not an error. The
    decision, including that one, is written to `crop_path`. When the copy is made again (after it
    was deleted), the window opens with that period already drawn, as PREVIOUS_CROP - as step03
    pre-selects the bad channels marked the time before: closing keeps it, new marks replace it,
    deleting it (right-click on it, in annotation mode) and closing keeps the whole recording.
    """
    period = _get_crop_period(recording, crop_path, convention, display_chans, stim_chans)
    if period is None:
        return recording
    onset, duration = period
    return _apply(recording, onset, duration)


# ======================================================================
# Choosing the period
# ======================================================================

# Description of the period chosen the previous time, drawn back in the browser when the copy is redone
PREVIOUS_CROP = 'PREVIOUS_CROP'


def _get_crop_period(recording, crop_path, convention, display_chans, stim_chans):
    """(onset, duration) in seconds, or None to keep the recording whole.

    Asked for in the browser and saved to `crop_path`. When that file already exists - the copy is
    being made again - the period it holds is drawn in the browser as PREVIOUS_CROP, and closing the
    window without drawing anything keeps it.
    """
    previous = pd.read_csv(crop_path).iloc[0] if os.path.isfile(crop_path) else None
    previous_period = previous is not None and str(previous['mode']) == 'period'

    display, full_duration = _display_raw(recording, convention, display_chans, stim_chans)
    if previous_period:
        display.annotations.append(float(previous['onset']), float(previous['duration']), PREVIOUS_CROP)
    before = {(round(o, 6), round(d, 6), desc) for o, d, desc
              in zip(display.annotations.onset, display.annotations.duration,
                     display.annotations.description)}
    if previous_period:
        logger.info(f"The period kept last time ({previous['defined_on']}: "
                    f"{float(previous['onset']):.2f}s - "
                    f"{float(previous['onset']) + float(previous['duration']):.2f}s) is drawn as "
                    f"{PREVIOUS_CROP}. In the window:\n"
                    "  keep it: close the window\n"
                    "  choose another period: drag new marks (they replace it), then close\n"
                    "  keep the whole recording: press 'a' (annotation mode), right-click the period, "
                    "then close")
    else:
        if previous is not None:
            logger.info(f"The whole recording was kept last time ({previous['defined_on']}).")
        logger.info('Mark the period to keep. In the window:\n'
                    '  drag over the whole period, or\n'
                    '  drag a short mark at its start and another at its end (scroll in between)\n'
                    '  a plain click creates nothing: marks must be dragged\n'
                    '  close the window: the period marked is kept, or the whole recording if none is')
    display.plot(duration=30, n_channels=DISPLAY_N_CHANNELS, block=True)

    after = list(zip(display.annotations.onset, display.annotations.duration,
                     display.annotations.description))
    new = sorted((o, d, desc) for o, d, desc in after
                 if (round(o, 6), round(d, 6), desc) not in before and desc != PREVIOUS_CROP)
    if not new and previous_period and any(desc == PREVIOUS_CROP for _o, _d, desc in after):
        logger.info(f"Nothing new drawn: the period kept last time is kept "
                    f"({float(previous['onset']):.2f}s, {float(previous['duration']):.2f}s long)")
        return float(previous['onset']), float(previous['duration'])
    if not new:
        logger.info('No annotation drawn: the whole recording is kept')
        _save(crop_path, 'whole', 0.0, full_duration, '')
        return None

    onset = float(min(o for o, _, _ in new))
    end = float(max(o + d for o, d, _ in new))
    logger.info(f'{len(new)} annotation(s) drawn -> period {onset:.2f}s - {end:.2f}s: '
                f'{[(round(o, 2), round(d, 2), desc) for o, d, desc in new]}')
    if end - onset <= 0:
        logger.warning(f'Everything drawn sits at {onset:.2f}s, so no period is defined: the whole recording '
                       'is kept. A plain click makes no annotation in mne-qt-browser; drag over the period, '
                       'or drag a short mark at its start and one at its end.')
        _save(crop_path, 'whole', 0.0, full_duration, '')
        return None

    description = ' | '.join(desc for _, _, desc in new)
    _save(crop_path, 'period', onset, end - onset, description)
    return onset, end - onset


def _save(crop_path, mode, onset, duration, description):
    """Record the decision: it is drawn back in the browser if the copy is ever made again."""
    pd.DataFrame([{'mode': mode, 'onset': onset, 'duration': duration, 'description': description,
                   'defined_on': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]
                 ).to_csv(crop_path, index=False)
    logger.info(f'Crop decision ({mode}) saved to {crop_path}')


# ======================================================================
# What the browser shows
# ======================================================================

DISPLAY_N_CHANNELS = 20  # shown at once, scroll for the rest - as in data_quality.inspect_channels


class _CollectWarnings(logging.Filter):
    """Swallow the records a reader emits on the ROOT logger, keeping them to report once.

    micromed_io warns 'MKR channel(s) is not close to 50mV' on every single read, so scanning a
    4600 s recording in 30 s windows printed it 150 times. The warning is about the recording, not
    about each window: collected here and logged once, with its count.
    """

    def __init__(self):
        super().__init__()
        self.messages = []

    def filter(self, record):
        self.messages.append(record.getMessage())
        return False


def _display_channels(ch_names, convention, display_chans, stim_chans):
    """Which channels to put on screen to choose the period, and why.

    In order:
      1. display_chans, when it matches channels this recording has. An entry matches a
         channel name outright, or as its PREFIX (case-insensitive), so 'MKR' selects the whole
         MKR1+-MKR1- ... MKR4+-MKR4- family of a Micromed recording without naming each one;
      2. the stim_chans channels (photodiode, trigger line): a UAB recording shows the task at a
         glance on them;
      3. every channel, otherwise. Nothing is hidden - the rate is lowered instead if that is a lot
         of signal (see DISPLAY_MAX_BYTES).

    The window opens on the SOURCE recording, before step01 gives the channels their final names
    (seegma.naming.rename_channels), while the cfg names them the final way ('DC01' for the source's
    'DC1'): each channel is therefore matched under both spellings.
    """
    forms = {ch: name_forms(ch, convention)[0] for ch in ch_names}   # lower-cased, as recorded and normalised
    wanted = display_chans
    if isinstance(wanted, str):     # a single entry, e.g. 'MKR'
        wanted = [wanted]
    if wanted:
        low = [str(w).lower() for w in wanted]
        picks = [ch for ch in ch_names
                 if any(f == w or f.startswith(w) for w in low for f in forms[ch])]
        if picks:
            logger.info(f'Displaying {picks} (display_chans = {list(wanted)})')
            return picks
        logger.warning(f'display_chans = {list(wanted)} matches no channel of this '
                       f'recording: falling back on the default choice')
    declared = {str(c).lower() for info in (stim_chans or {}).values() for c in info['channel']}
    stim = [ch for ch in ch_names if forms[ch] & declared]
    if stim:
        logger.info(f'Displaying the stimulus channels {stim} (stim_chans)')
        return stim
    logger.info(f'No display_chans and no stimulus channel: displaying all '
                f'{len(ch_names)} channels')
    return list(ch_names)


def _subsample_step(sfreq, n_channels, n_samples):
    """How many samples to skip for the display: enough to reach ~DISPLAY_SFREQ, and more if that
    would not fit the memory budget.

    Displaying every channel (rule 3 of _display_channels) is a lot of signal - 276 channels of a
    sleep night would be 9 GB at 128 Hz - and unlike step03, which lazy-loads from an EDF, this Raw
    is built in memory. Rather than hide channels, the rate drops until it fits: picking a period
    needs shape, not resolution. The budget is the one the rest of the pipeline uses
    (seegma.chunking.memory_budget_bytes), so a roomy machine keeps a finer display.
    """
    q = max(1, int(round(sfreq / DISPLAY_SFREQ)))
    budget = memory_budget_bytes()
    if n_channels * (n_samples / q) * 8 > budget:
        q = int(np.ceil(n_channels * n_samples * 8 / budget))
        logger.warning(f'Displaying {n_channels} channels of {n_samples / sfreq:.0f}s at '
                       f'{DISPLAY_SFREQ} Hz needs '
                       f'{n_channels * n_samples * 8 * DISPLAY_SFREQ / sfreq / 1024 ** 3:.1f} GB, '
                       f'over the {budget / 1024 ** 3:.1f} GB budget: shown at {sfreq / q:.1f} Hz '
                       f'instead. For a finer rate, show fewer channels (display_chans, '
                       f'cfg.crop_display_chans).')
    return q


def _display_raw(recording, convention, display_chans, stim_chans):
    """A small Raw to pick the period on, and the full duration in seconds.

    Shows the channels _display_channels selects, with the recording ANNOTATIONS alongside: on a file
    whose triggers are annotations rather than a stimulus channel, they are the only thing that
    reveals where the task is.
    """
    data, picks, sfreq, annotations, full_duration = _source_display_data(recording, convention,
                                                                          display_chans, stim_chans)
    return _build_display(data, picks, sfreq, annotations), full_duration


def _source_display_data(source, convention, display_chans, stim_chans):
    """The display material: reads only the displayed channels, one bounded window at a time, and
    SUBSAMPLES EACH WINDOW as it goes.

    Subsampling during the read, not after, is what keeps this bounded: holding every window at full
    rate before thinning would put a whole sleep night in memory - 4 GB for 8 channels at 2048 Hz -
    which is precisely what step01 avoids everywhere else.
    """
    header, ch_names = source['header'], source['ch_names']
    picks = _display_channels(ch_names, convention, display_chans, stim_chans)
    idx = np.array([source['ch_indices'][ch_names.index(ch)] for ch in picks])
    sfreq = float(header['sfreq_per_ch'][idx[0]])
    n_samples = int(header['n_samples_per_ch'][idx].min())
    q = _subsample_step(sfreq, len(picks), n_samples)
    # A whole number of subsampling steps per window, so the phase does not drift between windows
    step = max(q, int(30 * sfreq) // q * q)
    logger.info(f'Reading {len(picks)} channels over {n_samples / sfreq:.0f}s in {step / sfreq:.0f}s '
                f'windows, subsampled {q}x as they are read (never held in memory whole)')

    quiet = _CollectWarnings()
    logging.getLogger().addFilter(quiet)
    try:
        blocks = [read_source_chunk(source['filepath'], header, idx,
                                    start, min(start + step, n_samples))[:, ::q]
                  for start in range(0, n_samples, step)]
    finally:
        logging.getLogger().removeFilter(quiet)
    if quiet.messages:
        # One line instead of one per window - the warning is about the recording, not the window
        logger.warning(f'The reader emitted the same warning on each of the {len(quiet.messages)} '
                       f'windows read: {quiet.messages[0]}')
    data = np.hstack(blocks) if blocks else np.empty((len(idx), 0))

    # read_source_chunk returns the file's OWN unit (µV for most recordings); mne draws a trace
    # assuming Volts, so without this the amplitude on screen would be meaningless.
    units = [str(header['unit_per_ch'][i]).strip() for i in idx]
    factors, _, _, _ = get_unit_factors(units, picks)
    data = data * factors[:, None]

    # The triggers are what makes the task period recognisable, so they must be on screen. They come
    # from the header (no signal read), and their onsets are in SECONDS, so subsampling cannot move
    # them.
    annotations = read_source_annotations(source['filepath'], header)
    return data, picks, sfreq / q, annotations, n_samples / sfreq


def _build_display(data, picks, display_sfreq, annotations):
    """The Raw handed to the browser: already subsampled, typed, with the annotations attached.

    SUBSAMPLED rather than resampled: a recording that is never loaded whole cannot be low-pass
    filtered before thinning. It costs nothing here: the period is read back in SECONDS, so at ~128 Hz
    it is still picked to within 8 ms, far finer than the boundary of an experimental block.

    Channels are typed 'seeg' so mne scales them like intracranial data. EDF stores no channel type
    anyway - the real ones are assigned on reload in step03.
    """
    info = mne.create_info(list(picks), display_sfreq, ch_types='seeg')
    display = mne.io.RawArray(np.ascontiguousarray(data), info, verbose='ERROR')
    onsets, durations, descriptions = annotations
    if len(onsets):
        display.set_annotations(mne.Annotations(onsets, durations, descriptions))
    logger.info(f'Display: {len(picks)} channels at {display_sfreq:.0f} Hz, '
                f'{display.n_times / display_sfreq:.0f}s, {len(onsets)} annotations, '
                f'{data.nbytes / 1024 ** 2:.0f} MB')
    return display


# ======================================================================
# Applying the period
# ======================================================================

def _apply(recording, onset, duration):
    """Narrow the export window of `recording` to [onset, onset + duration] seconds: the samples
    outside it are simply never read."""
    header, idx = recording['header'], recording['ch_indices']
    sfreq = float(header['sfreq_per_ch'][idx[0]])
    n_samples = int(header['n_samples_per_ch'][idx].min())
    start = max(0, int(round(onset * sfreq)))
    stop = min(n_samples, int(round((onset + duration) * sfreq)))
    recording['crop_start'], recording['crop_stop'] = start, stop
    logger.info(f'Exporting only samples {start} - {stop} ({(stop - start) / sfreq:.2f}s kept out of '
                f'{n_samples / sfreq:.2f}s): the rest is never read')
    return recording
