"""The interictal epileptiform discharges (IEDs) step06 rejects the epochs holding: found on the
bipolar channels of the run, those the epochs are judged and shown on - detected on them, or on the
contacts (cfg.ied_montage) and brought onto them.

    IedDetection            the detector and its settings: cfg.ied_aied_threshold (Quon et al. 2022) -
                            by default above the published value, as benchmarks/README.md measured it -
                            and the cores it takes, cfg.n_jobs, from cfg.py; the detector, the
                            montage it sees and the settings of Janca et al. (2015), constants of the
                            pipeline (cfg.ied_detector 'aied', cfg.ied_montage 'car', cfg.ied_janca_k1,
                            cfg.ied_janca_band: _cfg_defaults.CONSTANTS)
    referential_contacts    the good contacts of a run and the pair of each bipolar channel: what the
                            detector sees with cfg.ied_montage 'car' or 'cmr'
    bipolar_ieds            the IEDs of every bipolar channel of a run, over the whole run, read in
                            chunks; written with a .json saying how, and read back on a run of step06
                            with the same detector, settings, montage and channels instead of detected
                            again
    plot_ied_rates          the IEDs per minute over the run, in all and channel by channel
    plot_session_ieds       the figure of the rates for a whole night of several runs, from the
                            detections of each run
    contact_ieds            step03: the IEDs of the contacts of a run, over the whole run, for their
                            rate (cfg.detect_ied_chans); written with a .json, and read back when
                            the detector, its settings, the contacts and the EDF copy are the same
    plot_session_contact_ieds  step03: the figure of the rates of the contacts over a whole session

The bipolar channels are those of step05_B: the good contacts of the session, each with its
neighbour on the same electrode. A discharge seen on a bipolar channel is what the viewer of step06
shows in red on it, and what the share of the channels holding one counts.

cfg.ied_montage says what the detector sees. 'car' (the default, with AiED) / 'cmr': each good
contact minus the average / median of all of them, as AiED was trained ('car'); a discharge of a
contact then marks both pairs holding it, also one where it cancels out. The bipolar signal of
step05_B no longer holds the contacts one by one: they are read again from the BIDS dataset, the
line noise notched chunk by chunk as step05_B notches them before its bipolar montage. 'bipolar':
the bipolar channels themselves, so a discharge counts where it is in the signal analysed; one
reaching both contacts of a pair cancels there, and is missed.
"""
import shutil
import time
from dataclasses import dataclass, field, replace
from functools import partial

from ._common import *  # shared imports (os, np, pd, mne, setup_logger, json, datetime, ...)
from seegma.chunking import chunk_bounds, check_chunk_fits
from seegma.io.ondisk import NICE, check_n_jobs_setting, machine_cores, plan_cores, resolve_n_jobs
from seegma.preprocess.ied import AIED_WORKER_BYTES
from seegma.preprocess.ied import (JANCA_MARGIN_SEC, contacts_to_pairs, detect_ieds_aied, detect_ieds_janca,
                                   detect_ieds_seeg, ied_channel_rates)
from seegma.naming import CONTACT_TYPES
from seegma.preprocess.referencing import montage_channels
from seegma.viz.ied import plot_ied_rates, plot_session_ied_rates

__all__ = ['IED_CHUNK_SEC', 'IED_MONTAGES', 'IedDetection', 'describe_detector', 'detector_tag',
           'ied_detector', 'ied_settings', 'bipolar_ied_paths', 'detection_paths', 'decision_detection_paths', 'detection_record', 'read_ieds', 'read_kept_ieds', 'bipolar_ieds',
           'referential_contacts',
           'plot_session_ieds', 'task_bipolar_signal', 'contact_detection', 'contact_ied_paths', 'contact_ieds',
           'candidate_tag', 'candidate_settings', 'above_threshold', 'bipolar_candidate_paths',
           'contact_candidate_paths',
           'session_contact_ied_figure', 'plot_session_contact_ieds']


# Seconds of signal per chunk the IEDs are detected in (equal chunks: 200 to 450 s), the same on every
# machine - the RAM does not decide it, since where the junctions fall can move a detection. Read on
# each side of a chunk, and thrown away once its discharges are found: the margin Janca's detector
# reads around its own segments (seegma.preprocess.ied.JANCA_MARGIN_SEC), for either detector
IED_CHUNK_SEC = 300
# What the detector may see (cfg.ied_montage): the bipolar channels, or the contacts minus their
# common average or median, the IEDs then brought onto the bipolar pairs
IED_MONTAGES = ('bipolar', 'car', 'cmr')


@dataclass(frozen=True)
class IedDetection:
    """How the IEDs are detected: the settings of cfg.py gathered once
    (`detection = func.IedDetection.from_cfg(cfg)`) and passed on.

    detector        'aied' (Quon et al. 2022, the default) or 'janca' (Janca et al. 2015)
                    (cfg.ied_detector)
    janca_k1        'janca': a discharge is an envelope above this many times its local background
                    (cfg.ied_janca_k1; 5.5 - 3.65, the published value, detects mostly other things
                    than IEDs, benchmarks/README.md)
    janca_band      'janca': the band (Hz) of that envelope (cfg.ied_janca_band; (10, 60))
    aied_threshold  'aied': the probability of IED from which a candidate is a discharge
                    (cfg.ied_aied_threshold; 0.7 - the published 0.5 detects a fifth more false ones
                    for nearly as many IEDs, benchmarks/README.md)
    line_freq       the power line frequency, notched by the detector (cfg.line_freq)
    montage         what the detector sees (cfg.ied_montage): 'car' (the default), 'cmr' or 'bipolar'
                    (IED_MONTAGES)
    n_jobs          the channels of a chunk detected on this many cores (cfg.n_jobs; 'nice', the
                    default: every core, at a lower priority; None: the cores free on the machine
                    minus two, free_cores - for both, chosen when the detection starts and no more
                    workers than the memory free holds, plan_cores).
                    Only the time it takes: the detections are the same, so it is neither compared nor
                    written with them
    from_step03     step06 takes over the detection step03 made on the contacts of the run
                    (contact_ieds) when it can - the same detector and settings, the contacts step06
                    sees among those step03 saw, the run as long -, brought onto the bipolar pairs,
                    instead of detecting them again; it detects them itself where it cannot. True
                    unless cfg.force_ied_epochs, and never with the montage 'bipolar'. Its detections
                    are kept apart from step06's own (`-s03` in their tag)
    """
    detector: str = 'aied'
    janca_k1: float = 5.5
    janca_band: tuple = (10, 60)
    aied_threshold: float = 0.7
    line_freq: float = 50
    montage: str = 'car'
    n_jobs: object = field(default=NICE, compare=False)
    from_step03: bool = False

    @classmethod
    def from_cfg(cls, cfg):
        """The detection settings of the configuration a step loaded (func.load_config)."""
        return cls(detector=cfg.ied_detector, janca_k1=cfg.ied_janca_k1,
                   janca_band=tuple(cfg.ied_janca_band), aied_threshold=cfg.ied_aied_threshold,
                   line_freq=cfg.line_freq, montage=cfg.ied_montage,
                   n_jobs=cfg.n_jobs, from_step03=not cfg.force_ied_epochs and cfg.ied_montage != 'bipolar')


def describe_detector(ied):
    """The detector and its settings, in words (the log, the figures): "janca (k1 3.65, 10-60 Hz)",
    "aied (P(IED) > 0.5, montage car)" - the montage said when it is not the bipolar one."""
    if ied.detector == 'janca':
        text = f'janca (k1 {ied.janca_k1:g}, {ied.janca_band[0]:g}-{ied.janca_band[1]:g} Hz'
    else:
        text = f'aied (P(IED) > {ied.aied_threshold:g}'
    text += f', montage {ied.montage}' if ied.montage != 'bipolar' else ''
    return text + (', taken from step03 where it can)' if ied.from_step03 else ')')


def detector_tag(ied):
    """The detector and its settings as a file-name tag: 'janca-k1-3.65-10-60Hz', 'aied-p0.5-car';
    '-s03' at the end for a detection taken from step03 where it could be (from_step03)."""
    if ied.detector == 'janca':
        tag = f'janca-k1-{ied.janca_k1:g}-{ied.janca_band[0]:g}-{ied.janca_band[1]:g}Hz'
    else:
        tag = f'aied-p{ied.aied_threshold:g}'
    return tag + (f'-{ied.montage}' if ied.montage != 'bipolar' else '') + ('-s03' if ied.from_step03 else '')


def ied_detector(ied, candidates=False):
    """The function detecting the IEDs of one chunk, with the settings of `ied` - checked here,
    before anything is read. Janca's detector works at 200 Hz: its band stays below 100 Hz.
    `candidates`: AiED keeps every candidate, with its `p_ied`, its threshold left to apply
    (above_threshold); nothing changes for Janca's.

    Montage 'bipolar': (data, sfreq, ch_names, line_freq) -> (spikes, events), on the bipolar
    channels. 'car' / 'cmr': (data, sfreq, ch_names, pairs, line_freq) -> (spikes, events,
    contact_spikes), `data` the contacts `ch_names`, the spikes those of the bipolar `pairs`, the
    contact spikes those the detector found on the contacts (seegma detect_ieds_seeg)."""
    name, settings = detector_settings(ied)
    if candidates and name == 'aied':
        settings['threshold'] = None
    settings['n_jobs'] = resolve_n_jobs(ied.n_jobs, 'cfg.n_jobs', worker_bytes(ied))
    if ied.montage != 'bipolar':
        return partial(detect_ieds_seeg, montage=ied.montage, detector=name, return_contacts=True, **settings)
    return partial(detect_ieds_janca if name == 'janca' else detect_ieds_aied, **settings)


def worker_bytes(ied):
    """The memory each worker process of the detector of `ied` holds, which an automatic cfg.n_jobs
    (None, 'nice') keeps the workers to (plan_cores): AiED's, measured (AIED_WORKER_BYTES); None for
    Janca's, a filter and an envelope of one channel of a chunk."""
    return AIED_WORKER_BYTES if ied.detector == 'aied' else None


def detector_settings(ied):
    """(the detector of the library, its settings) for `ied`, checked."""
    if ied.detector not in ('janca', 'aied'):
        raise ValueError(f"cfg.ied_detector = {ied.detector!r}: expected 'janca' or 'aied'")
    if ied.montage not in IED_MONTAGES:
        raise ValueError(f'cfg.ied_montage = {ied.montage!r}: expected one of {IED_MONTAGES} (what the '
                         f'detector sees: the bipolar channels, or the contacts minus their common '
                         f'average or median)')
    check_n_jobs_setting(ied.n_jobs, 'cfg.n_jobs')
    if ied.detector == 'janca':
        low, high = ied.janca_band
        if not ied.janca_k1 > 0:
            raise ValueError(f'cfg.ied_janca_k1 = {ied.janca_k1!r}: expected a factor above 0 (5.5, the '
                             f'default; 3.65, the published value)')
        if not 0 < low < high < 100:
            raise ValueError(f'cfg.ied_janca_band = {ied.janca_band!r}: expected (low, high) Hz, 0 < low < '
                             f'high < 100 - the detector works at 200 Hz ((10, 60), the published value)')
        return 'janca', dict(k1=ied.janca_k1, bandwidth=(low, high))
    if not 0 < ied.aied_threshold < 1:
        raise ValueError(f'cfg.ied_aied_threshold = {ied.aied_threshold!r}: expected a probability between '
                         f'0 and 1 (0.7, the default; 0.5, the published value)')
    import importlib.util
    missing = [m for m in ('torch', 'torchvision') if importlib.util.find_spec(m) is None]
    if missing:
        raise ModuleNotFoundError(f"The IED detector AiED needs {' and '.join(missing)}, missing from "
                                  f'this environment: create the seegma environment again from its lock '
                                  f'file (docs/install.md).')
    return 'aied', dict(threshold=ied.aied_threshold)


def ied_settings(ied):
    """The settings of the detector, as written in the .json of its detections and in the bad
    epochs file of step06."""
    out = {'Detector': ied.detector}
    out.update({'JancaK1': ied.janca_k1, 'JancaBand': [float(f) for f in ied.janca_band]}
               if ied.detector == 'janca' else {'AiedThreshold': ied.aied_threshold})
    out['Montage'] = ied.montage
    if ied.from_step03:
        out['FromStep03'] = True
    return out


# ----------------------------------------------------------------------
# AiED's candidates: every one its template found, with its P(IED), whatever the threshold. The
# classifier is what takes the time; once they are written, another cfg.ied_aied_threshold is a
# filter on `p_ied`, nothing detected again
# ----------------------------------------------------------------------

def candidate_tag(ied):
    """The tag of AiED's candidates: that of the detection without its threshold ('aied-car'; 'aied'
    with the montage 'bipolar'). None for Janca's detector, which has no probability to filter on."""
    if ied.detector != 'aied':
        return None
    return 'aied' + (f'-{ied.montage}' if ied.montage != 'bipolar' else '')


def candidate_settings(ied):
    """ied_settings without what the candidates do not depend on: the threshold, and where step06
    took its detection from."""
    return {key: value for key, value in ied_settings(ied).items() if key not in ('AiedThreshold', 'FromStep03')}


def above_threshold(candidates, ied):
    """The detections among AiED's candidates (`channel`, `time_s`, `p_ied`): P(IED) above
    ied.aied_threshold, as the detector run with that threshold finds them."""
    keep = candidates['p_ied'].to_numpy(float) > ied.aied_threshold
    return candidates[keep][['channel', 'time_s', 'p_ied']].reset_index(drop=True)


def _read_candidates(logger, files, wanted):
    """AiED's candidates written at `files` (contact_candidate_paths, bipolar_candidate_paths) when
    their .json says what `wanted` asks, else None."""
    if not (os.path.isfile(files['sidecar']) and os.path.isfile(files['candidates'])):
        return None
    with open(files['sidecar'], encoding='utf-8') as f:
        sidecar = json.load(f)
    if not _same_detection(sidecar, wanted):
        logger.info(f"AiED's candidates of {os.path.basename(files['candidates'])} found on other channels or "
                    f"another recording: detected again")
        return None
    candidates = pd.read_csv(files['candidates'], sep='\t')
    logger.info(f"AiED's candidates read from {files['candidates']} (found on {sidecar.get('Date')}): "
                f"{len(candidates)}, the threshold applied to them, nothing detected again")
    return candidates


def _write_candidates(files, candidates, wanted):
    """Writes AiED's candidates and their .json (`wanted`, the date)."""
    os.makedirs(os.path.dirname(files['candidates']) or '.', exist_ok=True)
    candidates[['channel', 'time_s', 'p_ied']].to_csv(files['candidates'], sep='\t', index=False)
    with open(files['sidecar'], 'w', encoding='utf-8') as f:
        json.dump({**wanted, 'Date': datetime.now().isoformat(timespec='seconds')}, f, indent=2)


def bipolar_ied_paths(paths, tag=None):
    """Where the IEDs of the bipolar channels of a run are written, beside its signals of step05_B,
    one set of files per setting of the detector, `tag` (detector_tag) in their names:
    <run>_bipolar_ied-<tag>_detections.tsv (and .json), _rates.tsv, <run>_bipolar_ied-<tag>.png
    and, detected on the contacts (cfg.ied_montage 'car', 'cmr'), those of the contacts themselves:
    _detections_contacts.tsv. `tag` None: the files of a detection written before the tag was in
    their names (adopted by detection_paths)."""
    stem = f"{paths['continuous']}_ied" + (f'-{tag}' if tag else '')
    return {'detections': f'{stem}_detections.tsv', 'sidecar': f'{stem}_detections.json',
            'contacts': f'{stem}_detections_contacts.tsv',
            'rates': f'{stem}_rates.tsv', 'figure': f'{stem}.png'}


def detection_paths(log_path, paths, tag):
    """bipolar_ied_paths of the detection `tag`. The files of a detection written before the tag was
    in their names are renamed first, when theirs is this one: their content does not change, and
    nothing is detected again."""
    new, old = bipolar_ied_paths(paths, tag), bipolar_ied_paths(paths)
    if os.path.isfile(new['sidecar']) or not os.path.isfile(old['sidecar']):
        return new
    with open(old['sidecar'], encoding='utf-8') as f:
        if json.load(f).get('Tag') != tag:
            return new
    for key in ('detections', 'contacts', 'rates', 'figure', 'sidecar'):
        if os.path.isfile(old[key]):
            os.replace(old[key], new[key])
    setup_logger('functions - detection_paths', log_path).info(
        f"IEDs of {os.path.basename(old['detections'])}: renamed {os.path.basename(new['detections'])}")
    return new


def detection_record(ied):
    """What the .json of a decision says of the detection it was taken on: its tag, its settings, in
    words too. The link between a decision and the files of its detection."""
    return {'Tag': detector_tag(ied), 'Description': describe_detector(ied), **ied_settings(ied)}


def _detections_on_disk(paths):
    """[(the detections of a run, its .json as a dict)]: every detection kept beside its signal."""
    import glob
    found = []
    for path in sorted(glob.glob(glob.escape(paths['continuous']) + '_ied*_detections.tsv')):
        sidecar = {}
        if os.path.isfile(path[:-len('.tsv')] + '.json'):
            with open(path[:-len('.tsv')] + '.json', encoding='utf-8') as f:
                sidecar = json.load(f)
        found.append((path, sidecar))
    return found


def _same_detection(sidecar, wanted):
    """Whether the detections a .json describes are those `wanted` asks for: the same detector and
    settings, on the same channels of the same signal."""
    return all(sidecar.get(key) == value for key, value in wanted.items())


def _wanted(ied, paths, ch_names, n_times, sfreq):
    """What the .json of the detections must say for them to be read back (bipolar_ieds)."""
    wanted = {**ied_settings(ied), 'LineFreq': float(ied.line_freq), 'Channels': list(ch_names),
              'NTimes': int(n_times), 'SamplingFrequency': float(sfreq)}
    if 'ieeg' in paths:     # the recording the contacts, and the bipolar signal, come from
        from .epochs import file_fingerprint
        wanted['Input'] = file_fingerprint(paths['ieeg'].fpath)
    if ied.from_step03:     # the detection of step03 it was taken from, if any: another one takes it again
        import hashlib
        record, _ = _step03_record(ied, paths, n_times, sfreq)
        # its whole .json, hashed: its contacts and copy as well as its date (two within a second)
        wanted['Step03Detection'] = (hashlib.sha1(json.dumps(record, sort_keys=True).encode()).hexdigest()[:12]
                                     if record else None)
    return wanted


def _step03_record(ied, paths, n_times, sfreq):
    """(the .json of the detection step03 made on the contacts of the run, with the path of its
    detections, `Detections`; None) when step06 can take it over for a signal of `n_times` samples
    at `sfreq` Hz - the same detector, settings, montage and line frequency, the run at that rate and
    as long or longer (the BIDS copy of step04 may end a few samples apart: its last detections are
    left out) -; else (None, why). With AiED, when step03 detected them with another threshold only,
    its candidates (contact_candidate_paths): `Detections` is their file, `Candidates` True, the
    threshold still to apply."""
    if 'bad_channels_tsv' not in paths:
        return None, 'no file of step03 for this run'
    wanted = replace(ied, from_step03=False)
    files = contact_ied_paths(paths, detector_tag(wanted))
    record, why = None, f"no detection of step03 with these settings ({os.path.basename(files['sidecar'])})"
    if os.path.isfile(files['sidecar']) and os.path.isfile(files['detections']):
        with open(files['sidecar'], encoding='utf-8') as f:
            record = json.load(f)
        if _same_detection(record, {**ied_settings(wanted), 'LineFreq': float(ied.line_freq)}):
            record = {**record, 'Detections': files['detections']}
        else:
            record, why = None, 'step03 detected them with other settings'
    cand = contact_candidate_paths(paths, wanted)
    if record is None and cand and os.path.isfile(cand['sidecar']) and os.path.isfile(cand['candidates']):
        # AiED's candidates step03 wrote with another threshold: the detections of this one are among them
        with open(cand['sidecar'], encoding='utf-8') as f:
            found = json.load(f)
        if _same_detection(found, {**candidate_settings(wanted), 'LineFreq': float(ied.line_freq)}):
            record = {**found, 'Detections': cand['candidates'], 'Candidates': True}
    if record is None:
        return None, why
    if record.get('SamplingFrequency') != float(sfreq) or record.get('NTimes', 0) < n_times - sfreq:
        return None, (f"step03 detected them on {record.get('NTimes')} samples at {record.get('SamplingFrequency')} "
                      f"Hz, this run has {n_times} at {sfreq:g} Hz")
    return record, ''


def read_ieds(log_path, ied, paths, ch_names, n_times, sfreq, quiet=False):
    """The IEDs bipolar_ieds detected already as `ied` asks, on the bipolar channels `ch_names` of a
    signal of `n_times` samples at `sfreq` Hz, read back - {bipolar channel: sorted times} -; None
    when there are none, or detected otherwise (`quiet`: nothing logged then). Asked before the
    signal is built, it spares building it (step06, for a task: the continuous bipolar signal of the
    run, built again from the BIDS dataset)."""
    logger = setup_logger('functions - bipolar_ieds', log_path)
    out = detection_paths(log_path, paths, detector_tag(ied))
    if not (os.path.isfile(out['sidecar']) and os.path.isfile(out['detections'])):
        return None
    with open(out['sidecar'], encoding='utf-8') as f:
        sidecar = json.load(f)
    if not _same_detection(sidecar, _wanted(ied, paths, ch_names, n_times, sfreq)):
        if not quiet:
            logger.info(f"IEDs of {out['detections']} detected with other settings or channels: detected again")
        return None
    spikes = pd.read_csv(out['detections'], sep='\t')
    logger.info(f"IEDs read from {out['detections']} ({describe_detector(ied)}, detected on "
                f"{sidecar.get('Date')}): {len(spikes)} on {len(ch_names)} bipolar channels")
    return _by_channel(spikes)


def read_kept_ieds(log_path, paths, tag=None, description=None):
    """The IEDs a decision was taken on - {bipolar channel: sorted times} -, whatever cfg.py says now:
    a decision kept or reviewed is shown with its own detection, and nothing is detected for it.
    `tag` (the .json of a decision written with it) or `description` (the words of the bad epochs file,
    a decision older than the tag) say which; neither, the only detection on disk. None, with a
    warning, when that detection is not there any more: another one is never shown in its place."""
    logger = setup_logger('functions - read_kept_ieds', log_path)
    found = _detections_on_disk(paths)
    if tag:
        found = [(path, sidecar) for path, sidecar in found
                 if sidecar.get('Tag') == tag or os.path.basename(path).endswith(f'_ied-{tag}_detections.tsv')]
    elif description:
        found = [(path, sidecar) for path, sidecar in found if sidecar.get('Description') == description]
    if len(found) != 1:
        logger.warning(f"The detection of this decision ({tag or description or 'not recorded'}) is not on disk "
                       f"for {os.path.basename(paths['continuous'])} ({len(found)} found): no IED shown in the "
                       f"viewer, and no _ied.png if the decision is changed there. Nothing is detected for it")
        return None
    path, sidecar = found[0]
    spikes = pd.read_csv(path, sep='	')
    logger.info(f"IEDs read from {path} ({sidecar.get('Detector')}, montage "
                f"{sidecar.get('Montage')}, detected on {sidecar.get('Date')}): {len(spikes)}")
    return _by_channel(spikes)


def bipolar_ieds(log_path, raw, ied, paths, contacts=None, rates_figure=True):
    """{bipolar channel: sorted times (s from the first sample of `raw`)} of the IEDs of every
    channel of `raw` - the bipolar signal of a run, continuous, read in chunks of about
    IED_CHUNK_SEC overlapping by JANCA_MARGIN_SEC, never whole -, by the detector of `ied`
    (IedDetection), on the montage it asks for: `raw` itself ('bipolar'), or `contacts`
    ('car', 'cmr': referential_contacts, the same recording), its IEDs brought onto the pairs.

    Written to bipolar_ied_paths(paths, detector_tag(ied)), with a .json saying how - the detector and its settings,
    the montage, the line frequency notched, the channels, the length of the signal, the BIDS
    recording it comes from (paths['ieeg']: its size and time of last change), the date. A run of
    step06 asking for the same detection reads them back instead of detecting them again - whatever
    its `ied.n_jobs`, which changes the time and not the detections; another detector, other
    settings or another montage are another detection, in its own files, the earlier one kept and read
    back if asked for again. Other channels (step05_B run again) or a recording written again (step04
    run again: same channels and length, another signal) detect them anew, and replace those of this
    tag. AiED's candidates are written too, whatever its threshold (bipolar_candidate_paths): another
    cfg.ied_aied_threshold on the same channels of the same recording detects nothing again. The
    rates of the channels and their figure are written with them (plot_ied_rates) -
    `rates_figure` False leaves it out: a night of several runs has the figure of the whole session;
    'own' draws it only for a detection of step06's own (`Source` 'step06'): one taken from step03
    has its figure there, on the contacts (a task, step06).

    With ied.from_step03 (cfg.force_ied_epochs False, the default), the detection step03 made on the
    contacts of the run - or, made with another threshold, its candidates - is taken over where it can
    be (_taken_from_step03), nothing detected; where it
    cannot, step06 detects them itself, and the .json says which (`Source`)."""
    logger = setup_logger('functions - bipolar_ieds', log_path)
    detector_settings(ied)   # the settings are checked before anything is read
    n_jobs, cores = plan_cores(ied.n_jobs, 'cfg.n_jobs', worker_bytes(ied))
    if ied.n_jobs not in (None, NICE) and n_jobs > machine_cores():
        logger.warning(f'cfg.n_jobs = {ied.n_jobs}: this machine has {machine_cores()} cores')
    detect = ied_detector(replace(ied, n_jobs=n_jobs), candidates=True)
    if ied.montage != 'bipolar' and contacts is None:
        raise ValueError(f'cfg.ied_montage = {ied.montage!r}: the detector sees the contacts, and none '
                         f'were given (referential_contacts)')
    out = detection_paths(log_path, paths, detector_tag(ied))
    sfreq = raw.info['sfreq']
    wanted = _wanted(ied, paths, raw.ch_names, raw.n_times, sfreq)
    read = read_ieds(log_path, ied, paths, raw.ch_names, raw.n_times, sfreq)
    if read is not None:
        return read

    taken = (_taken_from_step03(logger, ied, paths, contacts, raw.n_times, sfreq)
             if ied.from_step03 and contacts is not None else None)
    if taken is not None:
        spikes, found_contacts, source = taken
    else:
        spikes, found_contacts = _own_detection(logger, raw, ied, paths, contacts, detect, cores)
        source = 'step06'
    minutes = raw.n_times / sfreq / 60
    rates = ied_channel_rates(spikes, minutes=minutes, channels=list(raw.ch_names))
    rates = rates.sort_values('per_min', ascending=False, ignore_index=True)
    os.makedirs(os.path.dirname(out['detections']) or '.', exist_ok=True)
    spikes.to_csv(out['detections'], sep='\t', index=False)
    if found_contacts is not None:
        found_contacts.to_csv(out['contacts'], sep='\t', index=False)
    elif os.path.isfile(out['contacts']):   # from an earlier detection on the contacts: not this one's
        os.remove(out['contacts'])
    rates.round({'per_min': 3}).to_csv(out['rates'], sep='\t', index=False)
    with open(out['sidecar'], 'w', encoding='utf-8') as f:
        json.dump({'Description': describe_detector(ied), 'Tag': detector_tag(ied), **wanted, 'Source': source,
                   'Date': datetime.now().isoformat(timespec='seconds')}, f, indent=2)
    if rates_figure is True or (rates_figure == 'own' and source == 'step06'):
        plot_ied_rates(spikes, list(raw.ch_names), raw.n_times / sfreq, describe_detector(ied), out['figure'])
    highest = ', '.join(f'{ch} {r:.1f}' for ch, r in zip(rates['channel'][:5], rates['per_min'][:5]))
    logger.info(f"{len(spikes)} IEDs in {minutes:.1f} min; per bipolar channel (per minute): highest "
                f"{highest}. Written to {out['detections']}"
                + (f" (those of the contacts: {out['contacts']})" if found_contacts is not None else ''))
    return _by_channel(spikes)


def _taken_from_step03(logger, ied, paths, contacts, n_times, sfreq):
    """(spikes on the pairs, spikes on the contacts, where they come from) of the detection step03
    made on the contacts of the run (contact_ieds), taken over by step06 (ied.from_step03): those of
    the contacts step06 sees (`contacts`, referential_contacts: (raw, pairs)), brought onto its bipolar
    pairs (contacts_to_pairs), those past the end of the run left out. None, saying why, when it
    cannot be: no detection of step03 with these settings, another length or rate, or a contact step06
    sees that step03 left out (proposed for its noise there, kept by eye) - step06 then detects them
    itself. The reference differs a little: step03's common average holds the contacts the session
    later rejected (for their IEDs, by eye), step06's does not."""
    source, pairs = contacts
    record, why = _step03_record(ied, paths, n_times, sfreq)
    if record is not None:
        missing = sorted(set(source.ch_names) - set(record.get('Channels', [])))
        if missing:
            record, why = None, (f'step03 did not look at {len(missing)} contact(s) step06 sees '
                                 f'({", ".join(missing[:5])}{"..." if len(missing) > 5 else ""})')
    if record is None:
        logger.warning(f'IEDs: the detection of step03 cannot be taken over ({why}): step06 detects them '
                       f'itself (cfg.force_ied_epochs = True does it always)')
        return None
    found = pd.read_csv(record['Detections'], sep='\t')
    if record.get('Candidates'):
        found = above_threshold(found, ied)
    found = found[found['channel'].isin(source.ch_names) & (found['time_s'] < n_times / sfreq)]
    found = found.sort_values('time_s', ignore_index=True)
    spikes = contacts_to_pairs(found, [tuple(p) for p in pairs])
    logger.info(f"IEDs taken from step03 ({os.path.basename(record['Detections'])}, detected on "
                f"{record.get('Date')}): {len(found)} on {len(source.ch_names)} contacts, brought onto the "
                f"{len(pairs)} bipolar channels")
    return spikes, found, f"step03: {os.path.basename(record['Detections'])}"


def bipolar_candidate_paths(paths, ied):
    """Where step06 writes AiED's candidates of a run, beside its detections:
    <run>_bipolar_ied-<candidate_tag>_candidates.tsv (and .json) - on the contacts with the montage
    'car' or 'cmr', on the bipolar channels with 'bipolar'. None for Janca's detector."""
    tag = candidate_tag(ied)
    if tag is None:
        return None
    stem = f"{paths['continuous']}_ied-{tag}"
    return {'candidates': f'{stem}_candidates.tsv', 'sidecar': f'{stem}_candidates.json'}


def _own_detection(logger, raw, ied, paths, contacts, detect, cores):
    """(spikes on the bipolar channels, spikes on the contacts or None) step06 detects itself
    (bipolar_ieds). AiED: from its candidates (bipolar_candidate_paths), read back when they were
    found on the same channels of the same recording - another threshold detects nothing again -,
    else found (`detect` built with `candidates`, ied_detector) and written; those above the
    threshold kept, then brought onto the pairs (montage 'car', 'cmr')."""
    files = bipolar_candidate_paths(paths, ied)
    if files is None:
        return _detect_run(logger, raw, ied, contacts, detect, cores)
    sfreq = raw.info['sfreq']
    wanted = {key: value for key, value in
              _wanted(replace(ied, from_step03=False), paths, raw.ch_names, raw.n_times, sfreq).items()
              if key != 'AiedThreshold'}
    if contacts is not None:
        wanted['Contacts'] = list(contacts[0].ch_names)
    candidates = _read_candidates(logger, files, wanted)
    if candidates is None:
        spikes, found_contacts = _detect_run(logger, raw, ied, contacts, detect, cores)
        candidates = spikes if ied.montage == 'bipolar' else found_contacts
        _write_candidates(files, candidates, wanted)
    found = above_threshold(candidates, ied)
    if ied.montage == 'bipolar':
        return found, None
    return contacts_to_pairs(found, [tuple(p) for p in contacts[1]]), found


def _detect_run(logger, raw, ied, contacts, detect, cores):
    """(spikes, contact spikes) of the whole run `raw` (bipolar_ieds), detected in chunks by `detect`
    on the bipolar channels, or on `contacts` (montage 'car', 'cmr'), brought onto the pairs."""
    sfreq = raw.info['sfreq']
    chunks = chunk_bounds(raw.n_times, sfreq, chunk_sec=IED_CHUNK_SEC, overlap_sec=JANCA_MARGIN_SEC,
                          equal_sizes=True)
    if ied.montage == 'bipolar':
        check_chunk_fits(chunks, len(raw.ch_names), sfreq)
        logger.info(f'IEDs: detector {describe_detector(ied)} on the {len(raw.ch_names)} bipolar channels, '
                    f'{len(chunks)} chunk(s) of the run, {cores}')
    else:
        source, pairs = contacts
        if source.n_times != raw.n_times or source.info['sfreq'] != sfreq:
            raise ValueError(f"The contacts ({source.n_times} samples at {source.info['sfreq']:g} Hz) are not "
                             f"the recording of the bipolar signal ({raw.n_times} at {sfreq:g} Hz)")
        check_chunk_fits(chunks, len(source.ch_names), sfreq)
        # notched as step05_B notches the contacts (cleaning.notch_line_noise), chunk by chunk: the
        # filter (a few seconds) is shorter than the margin read around each chunk
        notches = np.arange(ied.line_freq, sfreq / 2, ied.line_freq)
        logger.info(f'IEDs: detector {describe_detector(ied)} on the {len(source.ch_names)} contacts, '
                    f'brought onto the {len(pairs)} bipolar channels, {len(chunks)} chunk(s) of the run, '
                    f'{cores}')
    def search(chunk):
        if ied.montage == 'bipolar':
            data = raw.get_data(start=chunk.read_start, stop=chunk.read_stop) * 1e6   # V -> uV
            spikes, _events = detect(data, sfreq, ch_names=list(raw.ch_names), line_freq=ied.line_freq)
            return spikes, None
        data = source.get_data(start=chunk.read_start, stop=chunk.read_stop)
        data = mne.filter.notch_filter(data, sfreq, notches, verbose='error') * 1e6   # V -> uV
        spikes, _events, contact_spikes = detect(data, sfreq, list(source.ch_names), pairs,
                                                 line_freq=ied.line_freq)
        return spikes, contact_spikes

    spikes, found_contacts = _search_chunks(logger, chunks, sfreq, search)
    return spikes, found_contacts


def _search_chunks(logger, chunks, sfreq, search):
    """(spikes, contact spikes) of every chunk of `chunks` (chunk_bounds), on the clock of the
    recording (s from its first sample): `search(chunk)` returns those of the samples it read
    (chunk.read_start to chunk.read_stop, its margin included) - its contact spikes None when it has
    none -, and only those of the chunk itself are kept, not of the margin read around it. The log
    says how far it is, after the first chunk and every tenth."""
    def own(spikes, chunk):
        times = spikes['time_s'].to_numpy(float) + chunk.read_start / sfreq
        mine = (times >= chunk.start / sfreq) & (times < chunk.stop / sfreq)
        return spikes[mine].assign(time_s=times[mine])

    def joined(parts):
        return pd.concat(parts, ignore_index=True).sort_values('time_s', ignore_index=True)

    found, found_contacts = [], []
    started = time.time()
    for k, chunk in enumerate(chunks):
        spikes, contact_spikes = search(chunk)
        found.append(own(spikes, chunk))
        if contact_spikes is not None:
            found_contacts.append(own(contact_spikes, chunk))
        if k == 0 or (k + 1) % 10 == 0 or k + 1 == len(chunks):
            took = time.time() - started
            left = took / (k + 1) * (len(chunks) - k - 1)
            logger.info(f'{k + 1}/{len(chunks)} chunks searched for IEDs, {_minutes(took)} so far'
                        + (f', about {_minutes(left)} to go' if k + 1 < len(chunks) else ''))
    return joined(found), (joined(found_contacts) if found_contacts else None)


def _minutes(seconds):
    """A duration for the log: '45 s', '12 min', '1 h 05 min'."""
    seconds = int(round(seconds))
    if seconds < 90:
        return f'{seconds} s'
    if seconds < 3600:
        return f'{round(seconds / 60)} min'
    hours, minutes = divmod(round(seconds / 60), 60)
    return f'{hours} h {minutes:02d} min'


def referential_contacts(log_path, paths, session_paths, naming, ch_names, reference=None, car_exclude=()):
    """(raw, channels): the good sEEG and ECoG contacts of a run in the BIDS dataset, not loaded - those
    step05_B builds its montage from (epochs.good_contacts), the channels bad in a run of the session
    (`session_paths`) left out -, and the contacts each channel `ch_names` is made of ((anode, cathode)
    of a bipolar channel, (contact,) of one referenced to a common average), named per `naming`
    (cfg.channel_naming) and referenced per `reference` (cfg.reference, cfg.car_exclude). What the
    detector sees with cfg.ied_montage 'car' or 'cmr'. ValueError when the channels of these
    contacts are not `ch_names`: the bad channels changed since step05_B ran."""
    from mne_bids import read_raw_bids
    from .epochs import session_bad_channels
    bads = session_bad_channels(log_path, session_paths)
    raw = read_raw_bids(paths['ieeg'], verbose='error')
    raw.info['bads'] = sorted(set(raw.info['bads']) | (set(bads) & set(raw.ch_names)))
    raw.pick(list(CONTACT_TYPES), exclude='bads')
    montage = montage_channels(raw.ch_names, raw.get_channel_types(), naming, reference, car_exclude)
    if montage.names != list(ch_names):
        raise ValueError(f"The run's good-contact channels ({len(montage.names)}) differ from those of "
                         f'step05_B ({len(ch_names)}): the bad channels changed since step05_B ran. Run '
                         f'step05_B again, then step06.')
    setup_logger('functions - referential_contacts', log_path).info(
        f'{len(raw.ch_names)} good contacts: the IEDs detected on them, minus their common reference', extra={'to_console': False})
    return raw, montage.channels


def _inside(times, starts, stops):
    """Whether each of `times` falls in one of the windows [starts, stops] (bounds included, as
    seegma.preprocess.epochs.ied_windows counts them; the windows may overlap)."""
    order = np.argsort(starts)
    starts, ends = starts[order], np.maximum.accumulate(stops[order])
    k = np.searchsorted(starts, times, 'right') - 1
    return (k >= 0) & (times <= ends[np.clip(k, 0, None)])


def _covered_s(starts, stops):
    """Seconds covered by the windows [starts, stops], an overlap counted once."""
    total, end = 0.0, -np.inf
    for a, b in sorted(zip(starts, stops)):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def plot_session_ieds(log_path, runs, path, note='', leave_out=None):
    """The figure of the rates (plot_ied_rates) for a session of several runs, from the detections
    each run of step06 wrote (bipolar_ied_paths) - read, nothing detected: `runs` [{'run': '01',
    'ied': bipolar_ied_paths of its signal, 'start': its first sample on the clock of the recording
    (None: unknown), 'end': its last epoch's end, s from its start (None: unknown)}], in order. On
    the clock of the recording (the gaps between runs left blank) or, when a start is unknown, the
    runs end to end; a white dotted line where each run begins (plot_session_ied_rates). A run whose
    IEDs were never detected, and a gap between runs, are drawn in light grey; no figure when no run
    has any. `note`: the settings of the decisions shown, for the title; the detectors without it.
    `leave_out`: channels not drawn, their IEDs out of the total too."""
    logger = setup_logger('functions - plot_session_ieds', log_path)
    leave_out = set(leave_out or ())
    clock = all(r['start'] is not None for r in runs)
    origin = min(r['start'] for r in runs) if clock else None
    offset, shown, channels, described = 0.0, [], [], []
    for r in runs:
        sidecar = {}
        if os.path.isfile(r['ied']['sidecar']) and os.path.isfile(r['ied']['detections']):
            with open(r['ied']['sidecar'], encoding='utf-8') as f:
                sidecar = json.load(f)
        spikes = pd.read_csv(r['ied']['detections'], sep='	') if sidecar else None
        if spikes is not None and leave_out:
            spikes = spikes[~spikes['channel'].isin(leave_out)].reset_index(drop=True)
        duration = (sidecar['NTimes'] / sidecar['SamplingFrequency']
                    if sidecar.get('NTimes') and sidecar.get('SamplingFrequency') else r['end'])
        if duration is None:
            duration = float(spikes['time_s'].max()) if spikes is not None and len(spikes) else 0.0
        begin = (r['start'] - origin).total_seconds() / 60 if clock else offset
        offset = begin + duration / 60
        shown.append({'run': r['run'], 'begin_min': begin, 'duration_s': float(duration), 'spikes': spikes})
        if spikes is None:
            logger.info(f"run-{r['run']}: no IEDs detected ({r['ied']['detections']}), left in grey")
            continue
        channels += [ch for ch in sidecar.get('Channels', pd.unique(spikes['channel']))
                     if ch not in channels and ch not in leave_out]
        if sidecar.get('Description') and sidecar['Description'] not in described:
            described.append(sidecar['Description'])
    if not channels:
        logger.info(f'No IEDs detected in any run of this night: no figure of its IEDs ({path})')
        return
    plot_session_ied_rates(shown, channels, note or '; '.join(described), path, origin=origin)
    logger.info(f'Figure of the IEDs of the whole night saved: {path}')


def decision_detection_paths(log_path, paths, tag, description, ied=None):
    """bipolar_ied_paths of the detection of a decision (epochs_quality.decision_detection): by its
    `tag`, or its words `description` for a decision older than the tag; neither, that of `ied`
    (IedDetection). Paths of no file when it is not on disk any more."""
    if not tag and description:
        tags = [sidecar.get('Tag') for _, sidecar in _detections_on_disk(paths)
                if sidecar.get('Description') == description]
        tag = tags[0] if tags else 'not-on-disk'
    return detection_paths(log_path, paths, tag or detector_tag(ied))


def _by_channel(spikes):
    return {ch: np.sort(g['time_s'].to_numpy(float)) for ch, g in spikes.groupby('channel')}


def task_bipolar_signal(log_path, paths, session_paths, line_freq, naming, ch_names, n_jobs=1, reference=None,
                        car_exclude=()):
    """The continuous signal of the montage of a run with a task, the IEDs are detected on: step05_B writes
    only its epochs, so it is built again as step05_B builds it (seegma.io.ondisk.montage_on_disk,
    `reference` and `car_exclude` those of cfg.reference and cfg.car_exclude), the channels bad in a run
    of the session (`session_paths`) left out. A RawOnDisk, in a temporary
    file beside the outputs (epochs.continuous_tmp_path): call it inside epochs.continuous_tmp, which
    removes it. `n_jobs`: the threads of its notch (cfg.n_jobs). ValueError when its channels are
    not `ch_names`, those of the epochs of step05_B: the bad channels changed since, run step05_B again."""
    from seegma.io.ondisk import montage_on_disk
    from .epochs import continuous_tmp_path, good_contacts, session_bad_channels
    bads = session_bad_channels(log_path, session_paths)
    raw = montage_on_disk(good_contacts(log_path, paths, bads), naming, line_freq,
                          continuous_tmp_path(paths, 'bipolar'),
                          n_jobs=resolve_n_jobs(n_jobs, 'cfg.n_jobs'), reference=reference,
                          car_exclude=car_exclude)
    if list(raw.ch_names) != list(ch_names):
        raise ValueError(f"The run's channels ({len(raw.ch_names)}) differ from those of the step05_B "
                         f'epochs ({len(ch_names)}): the bad channels changed since step05_B ran. Run '
                         f'step05_B again, then step06.')
    return raw


# ======================================================================
# step03: the IEDs of the contacts, for their rate (cfg.detect_ied_chans, cfg.reject_ied_chans)
# ======================================================================

def contact_detection(ied):
    """The detection step03 runs on the contacts: that of `ied` (IedDetection: the detector of
    step06, its settings), on the contacts minus their common average ('car', the default) or median
    ('cmr') - what step06 sees with that montage, so that it can take the detection over
    (cfg.force_ied_epochs). 'bipolar' means nothing on the contacts: 'car' then."""
    return replace(ied, montage=ied.montage if ied.montage != 'bipolar' else 'car', from_step03=False)


def contact_ied_paths(paths, tag):
    """Where step03 writes the IEDs of the contacts of a run, beside its bad-channels table, one set of
    files per setting of the detector (`tag`, detector_tag): <run>_ied-<tag>_detections_contacts.tsv
    (and .json), <run>_ied-<tag>_rates_contacts.tsv."""
    stem = _contact_stem(paths, tag)
    return {'detections': f'{stem}_detections_contacts.tsv', 'sidecar': f'{stem}_detections_contacts.json',
            'rates': f'{stem}_rates_contacts.tsv'}


def contact_candidate_paths(paths, ied):
    """Where step03 writes AiED's candidates on the contacts of a run, whatever its threshold:
    <run>_ied-<candidate_tag>_candidates_contacts.tsv (and .json). None for Janca's detector."""
    tag = candidate_tag(contact_detection(ied))
    if tag is None:
        return None
    stem = _contact_stem(paths, tag)
    return {'candidates': f'{stem}_candidates_contacts.tsv', 'sidecar': f'{stem}_candidates_contacts.json'}


def _contact_stem(paths, tag):
    table = paths['bad_channels_tsv']
    return (table[:-len('_bad_channels.tsv')] if table.endswith('_bad_channels.tsv') else table) + f'_ied-{tag}'


def session_contact_ied_figure(paths, tag, kept=False):
    """The figure of the IEDs of the contacts of a whole session, beside its bad-channels file:
    <session>_ied-<tag>_contacts.png, every contact they were detected on; `kept`,
    <session>_ied-<tag>_contacts_kept.png, those left by step03 only."""
    recap = paths['bad_channels_session']
    stem = recap[:-len('_bad_channels_session.txt')] if recap.endswith('_bad_channels_session.txt') else recap
    return f'{stem}_ied-{tag}_contacts{"_kept" if kept else ""}.png'


def _contact_wanted(ied, contacts, n_times, sfreq, edf_path):
    """What the .json of the IEDs of the contacts must say for them to be read back (contact_ieds)."""
    from .epochs import file_fingerprint
    return {**ied_settings(ied), 'LineFreq': float(ied.line_freq), 'Channels': list(contacts),
            'NTimes': int(n_times), 'SamplingFrequency': float(sfreq), 'Input': file_fingerprint(edf_path)}


def contact_ieds(log_path, raw, contacts, ied, paths):
    """The IEDs of the contacts `contacts` of `raw` - the EDF copy of a run (paths['edf']), whole: the
    blocks of a task are not cut out, as step06 detects on the whole run - by the detector of `ied`
    (contact_detection), on those contacts minus their common average or median (over them only:
    the caller leaves out the contacts the automatic rejection proposed for their noise, as a broken
    contact would enter the reference in full), their line noise notched first, as step06 does; read
    in chunks of IED_CHUNK_SEC, never whole. Returns (spikes, rates): `channel`, `time_s` (s from the
    first sample of `raw`) and the detector's columns; `channel`, `n`, `per_min` over the run, the
    highest first, a contact without any at 0.

    Written to contact_ied_paths(paths, detector_tag), with a .json saying how - the detector and its
    settings, the montage, the line frequency, the contacts, the length of the signal, the EDF copy
    (its size and time of last change), the clock time of the first sample, the date. A step03 run
    again asking for the same detection on the same contacts reads them back: another threshold of
    the IED rejection detects nothing again; other contacts (another rejection of the noise) or
    another EDF copy detect them again, and replace those of this tag. AiED's candidates are written
    too, whatever its threshold (contact_candidate_paths): another cfg.ied_aied_threshold on the same
    contacts of the same copy keeps those above it, nothing detected again."""
    logger = setup_logger('functions - contact_ieds', log_path)
    ied = contact_detection(ied)
    detector_settings(ied)
    out = contact_ied_paths(paths, detector_tag(ied))
    sfreq = raw.info['sfreq']
    contacts = list(contacts)
    wanted = _contact_wanted(ied, contacts, raw.n_times, sfreq, paths['edf'])
    minutes = raw.n_times / sfreq / 60
    if os.path.isfile(out['sidecar']) and os.path.isfile(out['detections']):
        with open(out['sidecar'], encoding='utf-8') as f:
            sidecar = json.load(f)
        if _same_detection(sidecar, wanted):
            spikes = pd.read_csv(out['detections'], sep='\t')
            logger.info(f"IEDs of the contacts read from {out['detections']} ({describe_detector(ied)}, detected "
                        f"on {sidecar.get('Date')}): {len(spikes)} on {len(contacts)} contacts")
            return spikes, _contact_rates(spikes, minutes, contacts)
        logger.info(f"IEDs of {os.path.basename(out['detections'])} detected on other contacts or another "
                    f"copy: detected again")
    if len(contacts) < 2:
        raise ValueError(f'{len(contacts)} contact(s) left after the noise rejection: a common reference '
                         f'needs at least 2, so no contact IEDs can be detected. To skip this detection, set '
                         f'cfg.detect_ied_chans and cfg.reject_ied_chans to False.')
    # AiED: its candidates, whatever the threshold - read back when only the threshold changed
    cand_files = contact_candidate_paths(paths, ied)
    settings = ied_settings(ied)
    cand_wanted = {**candidate_settings(ied), **{k: v for k, v in wanted.items() if k not in settings}}
    candidates = _read_candidates(logger, cand_files, cand_wanted) if cand_files else None
    if candidates is None:
        found = _detect_contacts(logger, raw, contacts, ied)
        if cand_files:
            _write_candidates(cand_files, found, cand_wanted)
            candidates = found
    spikes = above_threshold(candidates, ied) if candidates is not None else found
    rates = _contact_rates(spikes, minutes, contacts)
    os.makedirs(os.path.dirname(out['detections']) or '.', exist_ok=True)
    spikes.to_csv(out['detections'], sep='\t', index=False)
    rates.round({'per_min': 3}).to_csv(out['rates'], sep='\t', index=False)
    meas_date = raw.info.get('meas_date')
    with open(out['sidecar'], 'w', encoding='utf-8') as f:
        json.dump({'Description': describe_detector(ied), 'Tag': detector_tag(ied), **wanted,
                   'MeasDate': meas_date.isoformat() if meas_date is not None else None,
                   'Date': datetime.now().isoformat(timespec='seconds')}, f, indent=2)
    highest = ', '.join(f'{ch} {r:.1f}' for ch, r in zip(rates['channel'][:5], rates['per_min'][:5]))
    logger.info(f"{len(spikes)} IEDs in {minutes:.1f} min; per contact (per minute): highest {highest}. "
                f"Written to {out['detections']}")
    return spikes, rates


def _detect_contacts(logger, raw, contacts, ied):
    """The IEDs of `contacts` over the whole run `raw` (contact_ieds), in chunks; AiED's are all its
    candidates, the threshold left to apply (ied_detector, `candidates`)."""
    sfreq = raw.info['sfreq']
    n_jobs, cores = plan_cores(ied.n_jobs, 'cfg.n_jobs', worker_bytes(ied))
    detect = ied_detector(replace(ied, n_jobs=n_jobs), candidates=True)
    chunks = chunk_bounds(raw.n_times, sfreq, chunk_sec=IED_CHUNK_SEC, overlap_sec=JANCA_MARGIN_SEC,
                          equal_sizes=True)
    check_chunk_fits(chunks, len(contacts), sfreq)
    notches = np.arange(ied.line_freq, sfreq / 2, ied.line_freq)
    singles = [(c,) for c in contacts]   # each contact reported under its own name
    logger.info(f'IEDs of the contacts: detector {describe_detector(ied)} on {len(contacts)} contacts, '
                f'{len(chunks)} chunk(s) of the run, {cores}')

    def search(chunk):
        data = raw.get_data(picks=contacts, start=chunk.read_start, stop=chunk.read_stop)
        data = mne.filter.notch_filter(data, sfreq, notches, verbose='error') * 1e6   # V -> uV
        _spikes, _events, contact_spikes = detect(data, sfreq, contacts, singles, line_freq=ied.line_freq)
        return contact_spikes, None

    spikes, _ = _search_chunks(logger, chunks, sfreq, search)
    return spikes


def _contact_rates(spikes, minutes, contacts):
    """The IEDs per minute of each contact over the run, the highest first."""
    rates = ied_channel_rates(spikes, minutes=minutes, channels=list(contacts))
    return rates.sort_values('per_min', ascending=False, ignore_index=True)


def plot_session_contact_ieds(log_path, session_paths, ied, note='', bads=None):
    """step03, once every run of a session is checked: the figure of the IEDs of its contacts
    (plot_session_ieds), each run as its .json of contact_ieds says - read, nothing detected -, on
    the clock of the recording (the date of each run's first sample) or, when one is unknown, the
    runs end to end; a run without them in grey. Written beside the bad channels of the session
    (session_contact_ied_figure). `note`: the rejection, for the title. `bads`: the bad channels
    of the session, left out - the figure of the contacts kept (session_contact_ied_figure, kept);
    None: every contact the IEDs were detected on."""
    ied = contact_detection(ied)
    tag = detector_tag(ied)
    runs = []
    for p in session_paths:
        files = contact_ied_paths(p, tag)
        start = None
        if os.path.isfile(files['sidecar']):
            with open(files['sidecar'], encoding='utf-8') as f:
                meas_date = json.load(f).get('MeasDate')
            start = pd.Timestamp(meas_date) if meas_date else None
        runs.append({'run': p['ieeg'].run, 'ied': files, 'start': start, 'end': None})
    if any(r['start'] is None for r in runs):
        for r in runs:
            r['start'] = None
    plot_session_ieds(log_path, runs, session_contact_ied_figure(session_paths[0], tag, kept=bads is not None),
                      note or describe_detector(ied), leave_out=bads)
