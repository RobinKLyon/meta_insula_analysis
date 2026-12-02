"""Sleep staging of a night: SleepSEEG on the intracranial contacts, YASA on the scalp EEG.

    sleepseeg       the stage of each 30 s epoch from the bipolar sEEG channels (SleepSEEG v2.2,
                    von Ellenrieder et al.; its pretrained models in models/)
    features        the 24 features SleepSEEG scores an epoch on
    model           its decision trees, as exported from MATLAB
    yasa_staging    the stage of each epoch from a scalp EEG (+ EOG, EMG) channel (YASA; optional)
    expert          the scoring of an expert (a hypnogram file), brought onto the epochs of the pipeline
    signal          what both read: demeaned, line noise notched, 256 Hz
    hypnogram       the artefacts of the scalp EEG, the agreement of the two methods, the stage kept,
                    the most stable stretch of wake (a baseline period to suggest)
    plots           hypnograms, confusion matrix, donuts
    table           the table of the stages of a night (step05_A): the stage of a method, the
                    baseline period to suggest, the agreement of two scorings, annotations
    events          spindles and slow waves (YASA's detectors; optional), their density per stage, and
                    whether stimuli evoke them

Stages are coded 0 wake, 1 N1, 2 N2, 3 N3, 4 REM (sleepseeg.STAGES), as the scoring pipeline of
seeg_automaticsleepscoring wrote them.

References: von Ellenrieder N, et al. (2022) SleepSEEG: automatic sleep scoring using intracranial
EEG recordings only. J Neural Eng 19:026057. Vallat R, Walker MP (2021) An open-source,
high-performance tool for automated sleep staging. eLife 10:e70092.
"""
from .hypnogram import (UNSCORED_LABELS, SCORING_METHODS, artefact_index, cohen_kappa, combine_stages, confusion_matrix, final_stage,
                        epoch_window_std, epochs_window_std, stable_wake, stability_index, window_std)
from .signal import SCORING_RATE, lowpass, notch_bands, prepare_signal
from .sleepseeg import (EPOCH_SEC, EPOCH_STARTS, MARGIN_SEC, SLEEPSEEG_CODES, STAGES, count_epochs,
                        epoch_features, epoch_start, first_epoch, is_epoch_offset, score_night, sleepseeg_pairs)
from .expert import EXPERT_LABELS, expert_codes, read_expert
from .yasa_staging import yasa_stages
from .table import (SLEEP_STAGES, add_annotations, agreement, clock_minutes, expert_codes_of, expert_stage_codes, kept_stages,
                    last_wake_baseline, longest_wake, night_clock, night_epochs, night_start, period_stages, sleep_onset,
                    stability_column, stage_annotations, stage_column, suggest_baseline)
from .events import (detect_slow_waves, detect_spindles, event_density, events_after, evoked_events,
                     peak_locked, sham_onsets, stage_intervals, stage_of, stage_table)

__all__ = [
    "STAGES", "SLEEPSEEG_CODES", "EPOCH_SEC", "MARGIN_SEC", "EPOCH_STARTS", "sleepseeg_pairs",
    "epoch_start", "is_epoch_offset", "first_epoch", "count_epochs", "epoch_features", "score_night",
    "yasa_stages", "EXPERT_LABELS", "read_expert", "expert_codes",
    "SCORING_RATE", "notch_bands", "prepare_signal", "lowpass",
    "SCORING_METHODS", "UNSCORED_LABELS", "window_std", "artefact_index", "combine_stages", "final_stage", "confusion_matrix",
    "cohen_kappa", "epoch_window_std", "epochs_window_std", "stability_index", "stable_wake",
    "stage_table", "detect_spindles", "detect_slow_waves", "stage_of", "stage_intervals", "event_density",
    "peak_locked",
    "events_after", "sham_onsets", "evoked_events",
    "stage_column", "stability_column", "kept_stages", "suggest_baseline", "longest_wake",
    "SLEEP_STAGES", "night_epochs", "clock_minutes", "night_start", "sleep_onset", "night_clock", "last_wake_baseline",
    "expert_stage_codes", "expert_codes_of", "agreement", "stage_annotations", "add_annotations", "period_stages",
]
