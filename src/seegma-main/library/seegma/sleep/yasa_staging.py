"""
YASA: the sleep stage of each 30 s epoch, from a scalp EEG channel - and, if given, an EOG and an EMG.

    yasa_stages     the stage and confidence of every epoch of one recording

YASA (Vallat & Walker, 2021, eLife) picks the classifier trained on the channels it is given: EEG
alone, EEG + EOG, EEG + EMG or all three, with the age and sex of the subject when both are known.
Without the EOG it is somewhat less accurate, REM sleep above all. The epochs are YASA's: 30 s from
the first sample given, so the caller starts the signal where it wants the first epoch.

yasa is part of the seegma environment; it is imported when called.

Provenance: seeg_automaticsleepscoring/pythonScripts/yasaAutomaticScoring.py, yasaConvertIntoInt.py,
yasaExtractConfidence.py (J.-B. Eichenlaub, F. Boscher): on arrays rather than an EDF file, the EOG
optional, an EMG possible.
"""
import logging

import numpy as np

__all__ = ["yasa_stages"]

logger = logging.getLogger(__name__)

# YASA's stage names -> the codes of seegma.sleep.sleepseeg.STAGES
_CODES = {"W": 0, "WAKE": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4}


def _import_yasa():
    try:
        import yasa
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "yasa is needed to score the sleep stages from the scalp EEG; it is part of the seegma environment "
            "(or set the scoring to 'sleepseeg' only)", name="yasa") from error
    return yasa


def yasa_stages(eeg, sfreq, eog=None, emg=None, age=None, male=None, with_proba=False):
    """(stage, confidence) of every 30 s epoch of one recording, from its first sample; with
    `with_proba`, a third: the probability of each stage, (n_epochs, 5), wake, N1, N2, N3, REM.

    `eeg`, `eog`, `emg` (n_times,): one channel each, in VOLTS (a bipolar one is the difference of
    two, made by the caller); `eog` and `emg` None when not used. `age` (years) and `male` (1, 0):
    given to YASA when both are known. stage: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM (as
    seegma.sleep.sleepseeg.STAGES); confidence: the probability of that stage.

    `eeg`, `eog`: one scalp channel each, in volts, 256 Hz. Not run by the test suite, which has no yasa:

    >>> from seegma.sleep import yasa_stages
    >>> stage, confidence = yasa_stages(eeg, 256.0, eog=eog, age=34, male=1)    # doctest: +SKIP
    >>> stage[:5].tolist()                                                      # doctest: +SKIP
    [0, 0, 1, 2, 2]
    """
    yasa = _import_yasa()
    import mne

    signals, names, types = [np.asarray(eeg, dtype=np.float64)], ["EEG"], ["eeg"]
    for signal, name, kind in ((eog, "EOG", "eog"), (emg, "EMG", "emg")):
        if signal is not None:
            signals.append(np.asarray(signal, dtype=np.float64))
            names.append(name)
            types.append(kind)
    raw = mne.io.RawArray(np.vstack(signals), mne.create_info(names, sfreq, types), verbose="error")
    metadata = None
    if age is not None and male is not None and np.isfinite(age) and np.isfinite(male):
        metadata = {"age": float(age), "male": int(male)}
    staging = yasa.SleepStaging(raw, eeg_name="EEG", eog_name="EOG" if eog is not None else None,
                                emg_name="EMG" if emg is not None else None, metadata=metadata)
    predicted = staging.predict()
    if hasattr(predicted, "as_int"):            # yasa >= 0.7: a Hypnogram
        stage = np.asarray(predicted.as_int(), dtype=int)
    else:
        stage = np.array([_CODES[str(s).upper()] for s in predicted], dtype=int)
    # yasa >= 0.7 keeps the probabilities on the Hypnogram; predict_proba, older, is gone from 0.8
    proba = getattr(predicted, "proba", None)
    if proba is None:
        proba = staging.predict_proba()
    confidence = np.asarray(proba.max(axis=1), dtype=float)
    logger.info(f"YASA on {names}{' with age and sex' if metadata else ''}: {len(stage)} epochs, "
                f"{np.bincount(stage, minlength=5).tolist()} wake/N1/N2/N3/REM")
    if not with_proba:
        return stage, confidence
    # the columns of YASA, named as its stages ('W' or 'WAKE', 'R' or 'REM'), in the order of STAGES
    columns = {_CODES[str(c).upper()]: c for c in proba.columns if str(c).upper() in _CODES}
    out = np.zeros((len(stage), 5))
    for code, column in columns.items():
        out[:, code] = np.asarray(proba[column], dtype=float)
    return stage, confidence, out
