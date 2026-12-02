"""
A recording kept on disk rather than in memory, one channel after the other: for the passes that need
each channel on its WHOLE duration - a filter, a Hilbert envelope, a mean over a night - on recordings
too long to hold all their channels at once (a night of sEEG in float64: ~20 GB).

    RawOnDisk          an mne Raw whose samples are a float32 .npy file (channels x samples), read
                       on demand. It is saved, epoched and read like any other Raw, without ever
                       being loaded whole, and a group of channels is read over the whole recording
                       at the cost of those channels only
    montage_on_disk    the montage of the good contacts of a recording - bipolar for the sEEG,
                       bipolar or common average for the ECoG -, its line noise notched, written to
                       a RawOnDisk: one pass over the recording in chunks of time (it is read in the
                       order it is stored), then one per group of channels
    map_channels       a function of each channel over its whole duration (an envelope, a sliding
                       mean...), a group of channels at a time, from one RawOnDisk to another - at
                       the same rate or down-sampled; on `n_jobs` threads over the channels, the
                       same result as on one
    decimated_info     the info of a signal down-sampled by a whole factor
    channel_groups_for the groups of channels a pass over the whole duration can hold in memory
    free_cores         the cores a job may take on a shared machine (the free ones minus two), for
                       the settings that are None: automatic
    plan_cores         cfg.n_jobs as a number of cores: a number, None (free_cores) or 'nice' (every
                       core, the process at a lower priority: lower_priority), workers that each hold
                       their own memory kept to what the RAM free holds
    check_free_space   stop before a pass that the disk cannot hold, rather than hours into it

Why a file of channels, and not the source itself: an EDF (or a FIF) stores its samples time after
time, all channels together. Reading one channel over the whole recording reads the whole file;
reading the channels group by group would read it once per group. The file here is read once, in the
order it is stored, and written in the order the next passes read it.

float32 on disk: 24 bits of mantissa, against the 16 bits of the EDF copy the recording comes from -
the rounding (~1e-7 of the value) is far below the resolution of the signal. Every computation reads
it back in float64.
"""
import logging
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mne
import numpy as np
from mne.io import BaseRaw

__all__ = ["RawOnDisk", "montage_on_disk", "map_channels", "channel_groups_for", "check_free_space",
           "check_n_jobs", "check_n_jobs_setting", "plan_cores", "resolve_n_jobs", "lower_priority",
           "free_cores", "machine_cores", "apply_by_slices", "decimated_info"]

logger = logging.getLogger(__name__)

# Working copies of a channel, in float64 over its whole duration, while a group of channels is
# processed: the signal, its filtered copy and the padding of the filter, the complex analytic signal
# and the workspace of its FFT, its amplitude, the running sum of the sub-bands. MEASURED on the
# envelope of 7 sub-bands of 2 h of 100 channels at 512 Hz (private bytes, groups of 2 and 10
# channels, 2026-10-15): 0.23 GB more per channel of a group, 7.9 copies of its 0.03 GB.
WHOLE_DURATION_COPIES = 8
# Channels a function is applied to at a time inside a group, and between two progress lines: small
# enough to follow a night and to share between threads, large enough not to lose time between calls
# (the envelope works on blocks of 16 channels anyway, seegma.preprocess.envelope)
SLICE_CHANNELS = 16


class RawOnDisk(BaseRaw):
    """An mne Raw whose samples are a float32 .npy file of (channels x samples) at `path`, read on
    demand - never loaded whole unless asked to.

    save() writes a FIF buffer by buffer, mne.Epochs reads only the epochs, get_data(picks=...)
    reads only the channels picked. RawOnDisk.create() makes an empty one, write() fills it.

    >>> import mne, numpy as np, tempfile, os
    >>> from seegma.io.ondisk import RawOnDisk
    >>> info = mne.create_info(['A1-A2', 'A2-A3'], 100.0, 'seeg')
    >>> raw = RawOnDisk.create(os.path.join(tempfile.mkdtemp(), 'x.npy'), info, n_times=500)
    >>> raw.write(['A2-A3'], np.ones((1, 500)))
    >>> float(raw.get_data(picks=['A2-A3']).sum()), float(raw.get_data(picks=['A1-A2']).sum())
    (500.0, 0.0)
    """

    def __init__(self, path, info, first_samp=0, verbose=None):
        path = os.fspath(path)
        values = np.load(path, mmap_mode='r')
        if values.ndim != 2 or values.shape[0] != info['nchan']:
            raise ValueError(f'{path} holds {values.shape} samples, for {info["nchan"]} channels')
        n_times = values.shape[1]
        del values
        # the file's own first_samp, kept in raw_extras: mne asks _read_segment_file for samples
        # counted from it (the FIF convention), and crop() moves first_samps but not the file
        super().__init__(info, preload=False, first_samps=[int(first_samp)],
                         last_samps=[int(first_samp) + n_times - 1], filenames=[path],
                         raw_extras=[{'path': path, 'ch_names': list(info['ch_names']),
                                      'first_samp': int(first_samp)}],
                         orig_format='single', verbose=verbose)

    @classmethod
    def create(cls, path, info, n_times, first_samp=0):
        """An empty RawOnDisk of `n_times` samples for the channels of `info`, at `path` (.npy), to be
        filled with write()."""
        path = os.fspath(path)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                  shape=(info['nchan'], int(n_times))).flush()
        return cls(path, info.copy(), first_samp)     # its own info: a description set on it stays its own

    @property
    def path(self):
        return self._raw_extras[0]['path']

    @property
    def offset(self):
        """Where this Raw's first sample lies in its file: 0, or more once cropped."""
        return self.first_samp - self._raw_extras[0]['first_samp']

    def write(self, channels, values, start=0):
        """Write `values` (len(channels) x n) for the channels named `channels`, from sample `start`
        of the file."""
        values = np.asarray(values)
        names = self._raw_extras[0]['ch_names']
        rows = [names.index(ch) for ch in channels]
        out = np.load(self.path, mmap_mode='r+')
        if rows == list(range(rows[0], rows[0] + len(rows))):     # a block of rows: no copy
            out[rows[0]:rows[0] + len(rows), start:start + values.shape[1]] = values
        else:
            out[rows, start:start + values.shape[1]] = values
        out.flush()
        del out

    def delete(self):
        """Remove the file. The Raw cannot be read afterwards."""
        if os.path.isfile(self.path):
            os.remove(self.path)

    def _read_segment_file(self, data, idx, fi, start, stop, cals, mult):
        # opened at each read rather than kept open: mne copies a Raw (pick, crop...) by deep copy,
        # which would load an open memmap into memory
        values = np.load(self._raw_extras[fi]['path'], mmap_mode='r')
        start = start - self._raw_extras[fi]['first_samp']      # mne counts from first_samp, the file from 0
        n = data.shape[1]
        if mult is not None:
            data[:] = mult @ np.asarray(values[:, start:start + n], np.float64)
        else:
            data[:] = values[idx, start:start + n] * cals
        del values


def channel_groups_for(n_channels, n_times, copies=WHOLE_DURATION_COPIES, memory_fraction=0.5):
    """The channels (indices) in groups that a pass over their WHOLE duration (`n_times` samples, with
    `copies` working copies in float64) can hold in memory_fraction of the available RAM
    (seegma.chunking.channel_groups). One group of every channel when it fits; one channel per group
    at worst - and MemoryError, saying what is missing, when not even one fits."""
    import psutil

    from ..chunking import channel_groups

    per_channel = n_times * 8 * copies
    available = psutil.virtual_memory().available * memory_fraction
    if per_channel > available:
        raise MemoryError(f'Not enough RAM: one channel of {n_times} samples needs '
                          f'~{per_channel / 1024 ** 3:.1f} GB ({copies} float64 copies), over the '
                          f'{available / 1024 ** 3:.1f} GB allowed ({memory_fraction:.0%} of the available '
                          f'RAM). Close other programs or use a machine with more memory.')
    groups = channel_groups(n_channels, n_times, copies, memory_fraction)
    logger.info(f'{n_channels} channels of {n_times} samples processed {len(groups[0])} at a time '
                f'({len(groups)} group(s), at most ~{len(groups[0]) * per_channel / 1024 ** 3:.1f} GB of '
                f'working memory each: {copies} copies of a channel in float64 - the signal itself is '
                f'{n_channels * n_times * 4 / 1024 ** 3:.1f} GB in float32)', extra={'to_console': False})
    return groups


def check_n_jobs(n_jobs, setting='n_jobs'):
    """`n_jobs` as a number of cores, 1 or more: ValueError (naming `setting`) for anything else,
    -1 included, which takes every core of a shared machine."""
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1:
        raise ValueError(f'{setting} = {n_jobs!r}: expected a number of cores, 1 or more (1: one core; '
                         f'never -1, which takes every core of a shared machine)')
    return int(n_jobs)


def free_cores(reserve=2):
    """How many cores a job may take on a shared machine: those this process may run on, minus the load
    of the last minute (the cores others are using), minus `reserve` left to them, and at least 1 -
    the rule of docs/server.md, "about the free cores minus two", read at the moment it is asked.

    >>> from seegma.io.ondisk import free_cores
    >>> free_cores() >= 1
    True
    """
    load = os.getloadavg()[0] if hasattr(os, 'getloadavg') else 0.0
    return max(1, int(machine_cores() - load) - reserve)


def machine_cores():
    """The cores this process may run on (all those of the machine, unless it is bound to some)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


# cfg.n_jobs = 'nice': every core of the machine, the process at a lower priority (Unix `nice`), which
# gives the cores back to any other user's job that asks for them
NICE = 'nice'
# how much the priority is lowered, on the 0 (normal) to 19 (lowest) scale of `nice`
NICE_INCREMENT = 10


def check_n_jobs_setting(n_jobs, setting='n_jobs'):
    """`n_jobs` as cfg.py may give it: a number of cores (check_n_jobs), None (the free cores minus
    two, free_cores) or 'nice' (every core, at a lower priority); ValueError naming `setting` for
    anything else.

    >>> from seegma.io.ondisk import check_n_jobs_setting
    >>> check_n_jobs_setting(4), check_n_jobs_setting(None), check_n_jobs_setting('nice')
    (4, None, 'nice')
    """
    if n_jobs is None or n_jobs == NICE:
        return n_jobs
    if isinstance(n_jobs, str):
        raise ValueError(f"{setting} = {n_jobs!r}: expected a number of cores, None (the free cores minus "
                         f"two) or 'nice' (every core, at a lower priority)")
    return check_n_jobs(n_jobs, setting)


# Share of the RAM available when a computation starts that its worker processes may take together
# (plan_cores' per_job_bytes): the rest is left to the process that feeds them - which holds the signal
# they work on - and to what the others start meanwhile
WORKERS_MEMORY_FRACTION = 0.5


def _available_bytes():
    import psutil
    return psutil.virtual_memory().available


def plan_cores(n_jobs, setting='cfg.n_jobs', per_job_bytes=None):
    """(cores, words): `n_jobs` as a number of cores, and how it was decided, for the log.

    None: the free cores minus two (free_cores); 'nice': every core of the machine (machine_cores; the
    process at a lower priority, lower_priority, gives them back to others as they ask); a number: that
    many (check_n_jobs_setting). The priority does not share the memory: for workers that each hold
    `per_job_bytes` (processes - threads share theirs), None and 'nice' take no more of them than
    WORKERS_MEMORY_FRACTION of the RAM available now holds, and a number that needs more is said.

    >>> from seegma.io.ondisk import plan_cores
    >>> plan_cores(4)
    (4, '4 core(s)')
    >>> cores, words = plan_cores('nice', per_job_bytes=1e15)       # a petabyte each: one fits
    >>> cores, words.startswith('1 core(s) of ')
    (1, True)
    """
    if n_jobs is None:
        cores, words = free_cores(), f'the free ones minus two ({setting} = None)'
    elif n_jobs == NICE:
        cores, words = machine_cores(), f"every one, at a lower priority ({setting} = 'nice')"
    else:
        cores = check_n_jobs_setting(n_jobs, setting)
        words = None
    if per_job_bytes:
        available = _available_bytes()
        fit = max(1, int(WORKERS_MEMORY_FRACTION * available // per_job_bytes))
        memory = (f'the memory free ({available / 1024 ** 3:.1f} GB) holding {fit} worker(s) of '
                  f'{per_job_bytes / 1024 ** 3:.1f} GB')
        if words is None and cores > fit:
            return cores, f'{cores} core(s) - more than {memory}: lower {setting} if the machine swaps'
        if words is not None and cores > fit:
            return fit, f'{fit} core(s) of {cores}, {memory} ({setting} = {n_jobs!r})'
    return cores, f'{cores} core(s)' + (f', {words}' if words else '')


def resolve_n_jobs(n_jobs, setting='n_jobs', per_job_bytes=None):
    """`n_jobs` as a number of cores (plan_cores, without the words)."""
    return plan_cores(n_jobs, setting, per_job_bytes)[0]


def lower_priority(increment=NICE_INCREMENT):
    """Lower the priority of this process, and of the threads and processes it starts after, which
    inherit it: `nice` by `increment` on Linux and macOS (not below 19, the lowest), the class 'below
    normal' on Windows (psutil). Done once: a process already at that priority or lower is left as it
    is (a priority lowered cannot be raised again without the administrator's rights). Returns what it
    did, in words, or why it could not (no psutil on Windows), for the log."""
    if hasattr(os, 'nice'):
        now = os.nice(0)
        if now >= increment:
            return f'priority already lowered (nice {now})'
        return f'priority lowered (nice {os.nice(increment - now)})'
    try:
        import psutil
    except ImportError:
        return 'priority not lowered: psutil is not installed'
    process = psutil.Process()
    if process.nice() in (psutil.BELOW_NORMAL_PRIORITY_CLASS, psutil.IDLE_PRIORITY_CLASS):
        return 'priority already lowered (below normal)'
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return 'priority lowered (below normal)'


def apply_by_slices(function, values, names, n_jobs=1, what=None):
    """`function(values, names)` on slices of SLICE_CHANNELS channels of `values` (n_channels x
    n_times) at a time, on `n_jobs` threads, put back together in the order of the channels: the same
    as `function(values, names)` for a function that treats each channel on its own, whatever the
    number of threads. Threads, not processes: the work is numpy and scipy, which release the GIL, and
    nothing is copied. A progress line (`what`, the channels done) each tenth of the way, only with `what`."""
    n_jobs = check_n_jobs(n_jobs)
    n = len(names)
    slices = [slice(i, min(i + SLICE_CHANNELS, n)) for i in range(0, n, SLICE_CHANNELS)]
    start, done, tenth = time.time(), [0], [0]

    def one(sl):
        out = function(values[sl], names[sl])
        done[0] += sl.stop - sl.start       # a progress count only: a lost update shows a line late
        if what and int(10 * done[0] / n) > tenth[0]:
            tenth[0] = int(10 * done[0] / n)
            logger.info(f'{what}: {done[0]}/{n} channels, {time.time() - start:.0f} s')
        return out

    if n_jobs == 1 or len(slices) == 1:
        parts = [one(sl) for sl in slices]
    else:
        with ThreadPoolExecutor(max_workers=min(n_jobs, len(slices))) as pool:
            parts = list(pool.map(one, slices))
    return np.concatenate(parts, axis=0)


def map_channels(raw, function, path=None, copies=WHOLE_DURATION_COPIES, n_jobs=1, what=None, decim=1):
    """`function(values, ch_names)` applied to every channel of `raw` over its whole duration, a group
    of channels at a time (channel_groups_for): `values` (n_group x n_times, float64) is what it
    returns, of the same shape. Written to a new RawOnDisk at `path`, with the info and annotations
    of `raw` - or, with `path` None, to `raw` itself, a RawOnDisk changed in place.

    With `decim` (and a `path`), `function` returns one sample in `decim` of each channel, from the
    first - ceil(n_times / decim), low-passed by it beforehand -, and the new RawOnDisk is at
    sfreq / decim (decimated_info), its first sample at first_samp / decim.

    `function` must treat each channel on its own: it is called on slices of SLICE_CHANNELS channels
    (apply_by_slices), on `n_jobs` threads (1: one core; the result is the same), and must be safe to
    call from several threads at once (an MNE `Info` is not: `pick_info`, `copy` and the checks of an
    info unlock it by a flag of the object itself - pick or copy it under a lock). With `what` (a few words), the log says how far it is, and how
    long reading a group of channels from the disk took."""
    n_jobs = check_n_jobs(n_jobs)
    if path is None:
        if not isinstance(raw, RawOnDisk):
            raise TypeError('map_channels changes in place a RawOnDisk only: give a path')
        if decim != 1:
            raise ValueError('map_channels down-samples to a new RawOnDisk only: give a path')
        out = raw
    else:
        if raw.first_samp % decim:
            raise ValueError(f'first sample {raw.first_samp} not a multiple of {decim}: the down-sampled '
                             f'signal would not start at the same time')
        out = RawOnDisk.create(path, decimated_info(raw.info, decim), -(-raw.n_times // decim),
                               raw.first_samp // decim)
        out.set_annotations(raw.annotations)
    for group in channel_groups_for(len(raw.ch_names), raw.n_times, copies=copies):
        names = [raw.ch_names[i] for i in group]
        start = time.time()
        data = raw.get_data(picks=names)
        if what:
            logger.info(f'{what}: {len(names)} channels read in {time.time() - start:.0f} s, computed on '
                        f'{n_jobs} core(s)', extra={'to_console': False})
        values = apply_by_slices(function, data, names, n_jobs, what)
        del data
        out.write(names, values, start=out.offset)      # in place on a cropped RawOnDisk: where it lies
        del values
    return out


def decimated_info(info, decim):
    """A copy of `info` at sfreq / `decim`, its low-pass at most the new Nyquist frequency (what an
    anti-aliased signal keeping one sample in `decim` holds). `decim` 1: a copy.

    >>> import mne
    >>> from seegma.io.ondisk import decimated_info
    >>> info = decimated_info(mne.create_info(['A1-A2'], 512.0, 'seeg'), 4)
    >>> info['sfreq'], info['lowpass']
    (128.0, 64.0)
    """
    info = info.copy()
    if decim != 1:
        with info._unlock():
            info['sfreq'] = info['sfreq'] / decim
            info['lowpass'] = min(info['lowpass'], info['sfreq'] / 2)
    return info


def check_free_space(folder, needed_bytes, what):
    """OSError when `folder` has less than `needed_bytes` free (with a 5 % margin), naming `what`
    needs them: a pass that would fill the disk hours into a night stops before it starts."""
    os.makedirs(folder, exist_ok=True)
    free = shutil.disk_usage(folder).free
    gb = 1024 ** 3
    if free < 1.05 * needed_bytes:
        raise OSError(f'{what} needs ~{needed_bytes / gb:.1f} GB in {folder}, which has '
                      f'{free / gb:.1f} GB free: free some space on that disk (or move the outputs '
                      f'already written), then run the step again')
    logger.info(f'{what}: ~{needed_bytes / gb:.1f} GB needed, {free / gb:.1f} GB free in {folder}', extra={'to_console': False})


def montage_on_disk(raw, convention, line_freq, path, n_jobs=1, reference=None, car_exclude=()):
    """The montage of the contacts of `raw` (an mne Raw, not loaded: the good sEEG / ECoG contacts
    only), `line_freq` and its harmonics notched (seegma.preprocess.cleaning.notch_line_noise), as a
    RawOnDisk at `path` (.npy) - the same signal as notch_line_noise then bipolar_reference on the
    loaded recording, without ever holding it whole.

    Each type of contact is referenced as `reference` ({type: 'bipolar' or 'car'}, cfg.reference)
    says, the sEEG bipolar when it does not (seegma.preprocess.referencing.montage_channels): a
    bipolar channel is the difference of its two contacts, a common-average one its contact minus the
    mean of the contacts of its type but those of `car_exclude`, which stay channels. The channels
    follow the types in the order they appear in `raw`.

    Two passes:
      1. through the recording in chunks of time, as it is stored: each channel is computed from the
         contacts and written to the file;
      2. through the file in groups of channels over their whole duration (channel_groups_for): the
         notch, a FIR filter that needs each channel whole - the montage is linear, so notching its
         channels is notching the contacts. On `n_jobs` threads over the channels (the result is the
         same as on one).

    The channels, their positions (halfway between the contacts of a bipolar one) and the annotations
    are those of bipolar_reference; the annotations of `raw` are kept.
    """
    from ..chunking import chunk_bounds
    from ..preprocess.cleaning import notch_line_noise
    from ..preprocess.referencing import bipolar_reference, montage_channels

    sfreq = raw.info['sfreq']
    types = raw.get_channel_types()
    montage = montage_channels(raw.ch_names, types, convention, reference, car_exclude)
    names = montage.names
    if not names:
        logger.error('No channel could be formed')
        raise ValueError('No two neighbouring good contacts on the same electrode: no bipolar montage.')
    # the channels and positions of the montage, from one second of the signal: bipolar_reference for
    # the bipolar types, the contacts' own for the others
    head = raw.copy().crop(tmax=min(1.0, (raw.n_times - 1) / sfreq)).load_data(verbose='error')
    parts = []
    for kind, mode in montage.modes.items():
        of_kind = head.copy().pick([ch for ch, t in zip(head.ch_names, types) if t == kind])
        parts.append(bipolar_reference(of_kind, convention) if mode == 'bipolar' else of_kind)
    info = parts[0].add_channels(parts[1:], force_update_info=True).info if len(parts) > 1 else parts[0].info
    del head
    if list(info['ch_names']) != names:
        raise RuntimeError(f'The montage is {info["ch_names"]}, the channels are {names}')
    if montage.means:
        info['description'] = 'Common average of ' + '; '.join(
            f'the {kind} contacts' + (f' but {montage.left_out[kind]}' if montage.left_out[kind] else '')
            for kind in montage.means) + ', bipolar for the others'
    out = RawOnDisk.create(path, info, raw.n_times, raw.first_samp)

    # --- 1. the channels, through the recording in chunks of time
    index = {ch: i for i, ch in enumerate(raw.ch_names)}
    row = 0
    steps = []              # (first row, contacts, contacts subtracted, the mean subtracted)
    for kind, mode in montage.modes.items():
        channels = [c for c in montage.channels if types[index[c[0]]] == kind]
        a = np.array([index[c[0]] for c in channels])
        if mode == 'bipolar':
            steps.append((row, a, np.array([index[c[1]] for c in channels]), None))
        else:
            steps.append((row, a, None, np.array([index[ch] for ch in montage.means[kind]])))
        row += len(channels)
    chunks = chunk_bounds(raw.n_times, sfreq, chunk_sec=None, n_channels=len(raw.ch_names))
    for chunk in chunks:
        contacts = raw.get_data(start=chunk.start, stop=chunk.stop)
        block = np.empty((len(names), contacts.shape[1]))
        for first, a, c, mean in steps:
            if c is not None:
                block[first:first + len(a)] = contacts[a] - contacts[c]
            else:
                block[first:first + len(a)] = contacts[a] - contacts[mean].mean(axis=0)
        out.write(names, block, start=chunk.start)
        del contacts, block
    logger.info(f'{len(names)} channels written to {path} ({len(chunks)} chunk(s) of the '
                f'recording)', extra={'to_console': False})

    # --- 2. the notch, a group of channels at a time over the whole duration
    n_jobs = check_n_jobs(n_jobs)
    index_of = {ch: i for i, ch in enumerate(names)}
    pick_lock = threading.Lock()    # mne.pick_info checks, and briefly unlocks, the info it is given: on one
                                    # info from several threads it fails at random (RuntimeError: ch_names
                                    # cannot be set directly)

    def notch(values, picked):
        with pick_lock:
            part_info = mne.pick_info(info, [index_of[ch] for ch in picked])
        part = mne.io.RawArray(values, part_info, first_samp=raw.first_samp, verbose='error')
        part.set_annotations(raw.annotations)       # the notch is split where they say (edge, skip)
        notch_line_noise(part, line_freq)
        return part.get_data()

    for group in channel_groups_for(len(names), raw.n_times):
        picked = [names[i] for i in group]
        start = time.time()
        data = out.get_data(picks=picked)
        logger.info(f'Notch filter: {len(picked)} channels read in {time.time() - start:.0f} s, computed on '
                    f'{n_jobs} core(s)', extra={'to_console': False})
        out.write(picked, apply_by_slices(notch, data, picked, n_jobs, 'Notch filter'))
        del data
    out.set_annotations(raw.annotations)
    return out
