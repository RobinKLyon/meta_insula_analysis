# Ported by seegma (2026-09-29) from the AiED notebooks, github.com/ecoglab/aied at commit
# cfa17cc656bc2b12214285d26aaa53488bbc72de (notebooks/preprocessing.ipynb, notebooks/aied.ipynb).
# Copyright (c) 2021 Dartmouth Epilepsy and Cognition Lab; MIT licence, copied to
# licenses/aied-LICENSE.txt, at the root of the repository. Changes are marked `[seegma]`.
"""AiED (Quon et al. 2022): template matching, then a CNN on spectrogram images.

Quon RJ, Meisenhelter S, Camp EJ, et al. AiED: Artificial intelligence for the detection of
intracranial interictal epileptiform discharges. Clinical Neurophysiology 133:1-8 (2022).
doi:10.1016/j.clinph.2021.09.018

Two stages, both at 200 Hz. A template matcher (a 60 ms triangle, twice differentiated,
cross-correlated with the channel; peaks above 7 robust SD) proposes candidates. For each one,
a 2-s spectrogram (0-100 Hz) is rendered by matplotlib exactly as the network was trained on it,
and a ResNet-18 calls it IED or not. Use :func:`seegma.preprocess.ied.detect_ieds_aied` for a
montage and :func:`seegma.preprocess.ied.detect_ieds_seeg` to choose the montage.

What is reproduced, including the notebook's quirks:

* the image is centred on the candidate's *start* (the template peak - 60 ms), not its peak;
* a candidate within 1 s of the start of the signal is dropped (the notebook raises on it inside a
  try/except, a ``np.array(cushstart, temp)`` typo); one within 1 s of the end is padded with the
  channel mean;
* the candidate gate tests positive excursions (``np.any(abs(z > thresh))``) and then finds peaks
  on ``|z|``;
* the preprocessing: notch at the mains and harmonics, low-pass 250 Hz, high-pass 1 Hz, resample
  to 200 Hz (MNE, as the notebook).

Changes, all `[seegma]`: ``line_freq`` replaces the hard-coded 60 Hz (US mains); the
notebook's common average reference and variance-based channel rejection are left to the caller,
because they are montage decisions (:func:`~seegma.preprocess.ied.detect_ieds_seeg`); images are
rendered to memory on a ``Figure``, not through pyplot to disk; the network runs in batches (it is
in eval mode, so this changes nothing); the notebook's ``dataCleaner`` (3-s bins across channels,
events on >= 12 channels rejected) is not applied. Detections are reported per channel, and the
caller decides how to merge them.

Verified on the repository's sample recording: 422 of its 441 published events are reproduced to
the sample, 432 within 50 ms (see docs/PROVENANCE.md).

The weights (44 MB) are not shipped. :func:`load_aied_model` downloads the published file from
the pinned commit on first use, checks its SHA-256, and caches a plain state dict next to it. The
published file is a whole pickled model, which only loads with ``weights_only=False``; that
unsafe load happens only after the hash check.
"""

from __future__ import annotations

import hashlib
import io
import os

import numpy as np
from scipy import signal

FS = 200                    # AiED works at 200 Hz throughout
PAD = 1                     # seconds either side of the candidate in the image
THRESH = 7.0                # candidate threshold, robust SD of the template correlation
AIED_COMMIT = "cfa17cc656bc2b12214285d26aaa53488bbc72de"
AIED_URL = f"https://github.com/ecoglab/aied/raw/{AIED_COMMIT}/model_aied.pt"
AIED_SHA256 = "b60dd6555a756f72e9a83e7e05ae76dd935a7997f1bbcc425ba2340bbff6419c"
# SEEG_TOOLS_CACHE: the name of the variable before sEEGma, still read
CACHE = (os.environ.get("SEEGMA_CACHE") or os.environ.get("SEEG_TOOLS_CACHE")
         or os.path.join(os.path.expanduser("~"), ".cache", "seegma"))


# ---------------------------------------------------------------- stage 1: template matching

def _detect_peaks(x, mph=None, mpd=1):
    """The notebook's detect_peaks with edge='rising', threshold=0, kpsh=False, valley=False."""
    x = np.atleast_1d(x).astype("float64")
    if x.size < 3:
        return np.array([], dtype=int)
    dx = x[1:] - x[:-1]
    ind = np.where((np.hstack((dx, 0)) <= 0) & (np.hstack((0, dx)) > 0))[0]
    if ind.size and ind[0] == 0:
        ind = ind[1:]
    if ind.size and ind[-1] == x.size - 1:
        ind = ind[:-1]
    if ind.size and mph is not None:
        ind = ind[x[ind] >= mph]
    if ind.size and mpd > 1:
        ind = ind[np.argsort(x[ind])][::-1]
        idel = np.zeros(ind.size, dtype=bool)
        for i in range(ind.size):
            if not idel[i]:
                idel = idel | (ind >= ind[i] - mpd) & (ind <= ind[i] + mpd)
                idel[i] = 0
        ind = np.sort(ind[~idel])
    return ind


def _med_std(x, window_len):
    w = np.zeros(window_len) + 1 / float(window_len)
    return np.sqrt(np.median(np.convolve(np.square(x), w, "valid") - np.square(np.convolve(x, w, "valid"))))


def template():
    """The matched template: a 60 ms triangle, twice convolved with a derivative kernel."""
    t = signal.windows.triang(int(np.round(FS * 0.06)))          # [seegma] signal.triang is gone
    k = np.array([-2, -1, 1, 2]) / 8.0
    return np.convolve(k, np.convolve(t, k, "valid"), "full")


def aied_candidates(x, thresh=THRESH):
    """Candidate starts, in samples, on one channel already at 200 Hz.

    The notebook's ``detect`` at 200 Hz, where its resampling factor is exactly 1. The notebook
    keeps ``(peak - n, peak + n)`` for a template of length ``n``; this returns ``peak - n``,
    the sample its images are centred on. The template centre is ``start + n``.
    """
    tpl = template()
    n = len(tpl)
    x = signal.detrend(np.asarray(x, float), type="constant")
    cc = np.convolve(x, tpl, "valid")
    sd = _med_std(cc, FS)
    if not sd > 0:
        return np.array([], dtype=int)
    z = (cc - np.mean(cc)) / sd
    z[1] = 0
    z[-1] = 0
    if not np.any(abs(z > thresh)):
        return np.array([], dtype=int)
    peaks = _detect_peaks(abs(z), mph=thresh, mpd=n) + int(np.ceil(n / 2.0))
    peaks = np.array([p for p in peaks if n < p <= len(x) - n], dtype=int)
    return peaks - n


# ---------------------------------------------------------------- stage 2: images and the CNN

def _notch(x, line_freq):
    b, a = signal.iirnotch(float(line_freq), 30.0, FS)
    return signal.filtfilt(b, a, x)


def _clip(x, start):
    """The 2-s window around `start`, or None where the notebook's own code raises."""
    lo, hi = start - PAD * FS, start + PAD * FS
    if lo < 0:
        return None
    if hi > len(x) - 1:                              # the notebook pads past max(index) with the mean
        return np.concatenate([x[lo:len(x) - 1], np.full(hi - (len(x) - 1), np.mean(x))])
    return x[lo:hi]


def render_spectrogram(seg):
    """The notebook's image: a 3 x 3 in figure at 300 dpi, YlOrRd, 0-100 Hz, axes off, as RGB."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image
    nfft = 128 * (FS / 500)
    fig = Figure(figsize=(3, 3))                     # [seegma] no pyplot: no global state, no backend switch
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.specgram(seg, NFFT=int(nfft), Fs=FS, noverlap=int(nfft / 2), detrend="linear", cmap="YlOrRd")
    ax.axis("off")
    ax.set_xlim(0, PAD * 2)
    ax.set_ylim(0, 100)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomically(final, write):
    """Write `final` through a temporary file of its own in the same folder, then rename it into place.

    [seegma] Processes fetching the weights at the same time (the workers of
    :func:`~seegma.preprocess.ied.detect_ieds_aied` on an empty cache, or two runs of step06) each
    write their own file, so none renames or reads another's half-written one; the last rename wins,
    with the same content. A shared ``model_aied.pt.part`` made all but the first fail (issue #25).
    """
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(final), prefix=os.path.basename(final) + ".",
                               suffix=".part")
    os.close(fd)
    umask = os.umask(0)
    os.umask(umask)
    try:
        write(tmp)
        os.chmod(tmp, 0o666 & ~umask)                # mkstemp's 0600 would hide a shared $SEEGMA_CACHE
        os.replace(tmp, final)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _fetch_published(tmp):
    """Download the published file to `tmp` and check its SHA-256 before it enters the cache."""
    import urllib.request
    urllib.request.urlretrieve(AIED_URL, tmp)
    digest = _sha256(tmp)
    if digest != AIED_SHA256:
        raise ValueError(f"{AIED_URL}: SHA-256 {digest} is not the published AiED model's ({AIED_SHA256})")


def aied_weights(path=None):
    """Path to a state dict of the published network, downloading and converting it if needed.

    `path` may be a state dict (returned as is) or the published ``model_aied.pt`` (checked
    against its SHA-256, converted, and the state dict cached beside it). With no `path`, the
    file is fetched from the pinned commit into ``$SEEGMA_CACHE`` (default
    ``~/.cache/seegma``), and fetched again if the cached one is damaged. Several processes may
    call it at once on an empty cache.
    """
    import torch
    if path is None:
        os.makedirs(CACHE, exist_ok=True)
        state = os.path.join(CACHE, "aied_resnet18_state.pt")
        if os.path.exists(state):
            return state
        path = os.path.join(CACHE, "model_aied.pt")
        if not os.path.exists(path) or _sha256(path) != AIED_SHA256:
            _write_atomically(path, _fetch_published)
    else:
        try:
            torch.load(path, map_location="cpu", weights_only=True)
            return path                              # already a state dict
        except Exception:
            state = os.path.splitext(path)[0] + "_state.pt"
            if os.path.exists(state):
                return state
    digest = _sha256(path)
    if digest != AIED_SHA256:
        raise ValueError(f"{path}: SHA-256 {digest} is not the published AiED model's ({AIED_SHA256}); "
                         "refusing to unpickle it")
    model = torch.load(path, map_location="cpu", weights_only=False)   # safe: the file is the published one
    _write_atomically(state, lambda tmp: torch.save(model.state_dict(), tmp))
    return state


_MODELS = {}


def load_aied_model(path=None):
    """The ResNet-18, in eval mode (cached per process)."""
    import torch
    import torchvision
    state = aied_weights(path)
    if state not in _MODELS:
        m = torchvision.models.resnet18(num_classes=2)
        m.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
        _MODELS[state] = m.eval()
    return _MODELS[state]


def aied_classify(images, model_path=None, batch=32):
    """P(IED) for each image; the notebook's argmax is P > 0.5 (class 0 is IED)."""
    import torch
    from torchvision import transforms
    if not len(images):
        return np.array([])
    tf = transforms.Compose([transforms.Resize(224), transforms.Pad(1, fill=0, padding_mode="constant"),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    m, out = load_aied_model(model_path), []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.stack([tf(im) for im in images[i:i + batch]])
            out.append(torch.softmax(m(x), 1)[:, 0].numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- one channel

def aied_preprocess(data, sfreq, line_freq=50.0):
    """The notebook's filtering, on (n_channels, n_times) or one channel: notch at `line_freq` and
    harmonics, low-pass 250 Hz (when the rate allows), high-pass 1 Hz, resample to 200 Hz."""
    import mne
    x = np.atleast_2d(np.asarray(data, float))
    freqs = np.arange(line_freq, int(sfreq / 2) - 1, line_freq)
    if freqs.size:
        x = mne.filter.notch_filter(x, sfreq, freqs, verbose="ERROR")
    if sfreq / 2 > 250:
        x = mne.filter.filter_data(x, sfreq, None, 250.0, verbose="ERROR")
    x = mne.filter.filter_data(x, sfreq, 1.0, None, verbose="ERROR")
    x = mne.filter.resample(x, up=FS, down=sfreq, npad="auto", verbose="ERROR")
    return x


def detect_spikes_aied(x, sfreq, line_freq=50.0, threshold=0.5, model_path=None, preprocessed=False,
                       classifier=None):
    """AiED on one channel.

    Parameters
    ----------
    x : 1-d signal.
    sfreq : its sampling rate (resampled to 200 Hz here, unless `preprocessed`).
    line_freq : mains frequency, notched with its harmonics (the notebook's is 60 Hz).
    threshold : P(IED) above which a candidate is a detection (0.5 is the notebook's argmax);
        None: every candidate is one, for a threshold chosen afterwards on ``p_ied``.
    model_path : weights (see :func:`aied_weights`); default: download once and cache.
    preprocessed : `x` is already :func:`aied_preprocess`'s output, at 200 Hz.
    classifier : optional ``images -> P(IED)`` callable replacing the network (for testing).

    Returns
    -------
    DataFrame, one row per candidate: ``time_s`` (the template centre, comparable to a peak time),
    ``p_ied``, ``detected`` (``p_ied > threshold``; all True with `threshold` None).
    """
    import pandas as pd
    y = np.asarray(x, float) if preprocessed else aied_preprocess(x, sfreq, line_freq)[0]
    starts = aied_candidates(y)
    yn = _notch(y, line_freq)
    keep, imgs = [], []
    for s in starts:
        seg = _clip(yn, int(s))
        if seg is not None:
            keep.append(int(s))
            imgs.append(render_spectrogram(seg))
    p = classifier(imgs) if classifier is not None else aied_classify(imgs, model_path)
    t = (np.array(keep, dtype=float) + len(template())) / FS
    p = np.asarray(p, float)
    detected = np.ones(len(p), bool) if threshold is None else p > threshold
    return pd.DataFrame({"time_s": t, "p_ied": p, "detected": detected})
