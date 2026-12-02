"""Channel/epoch rejection, band envelopes, baselining, IED detection."""
from .baseline import (BASELINE_DESCRIPTIONS, BASELINE_MODES, baseline_level, baseline_level_from_db,
                       baseline_normalise, baseline_window, add_segments_to_night_sums,
                       add_to_night_sums, check_baseline_modes, night_means, sliding_mean,
                       subtract_night_mean, suggest_baseline_window, to_db)
from .channels import (ChannelRejectConfig, compute_metrics, detect_bad_channels, flag_channels,
                       hf_noise_channels, robust_z, sample_windows)
from .envelope import (BANDS, HIGH_GAMMA, band_envelope, band_epochs, band_epochs_by_group,
                       continuous_band_db, epoch_array,
                       sub_band_envelope)
from .epochs import (ALL_EPOCHS, EVOKED_RATIO, MIN_STAGE_EPOCHS, EpochRejectConfig, StageBounds, amplitude_threshold,
                     envelope_outliers, evoked_responding, ied_concentration, ied_epochs, ied_windows,
                     proposal_reasons, propose_bad_epochs, reject_epochs, reject_trials, responding_channels,
                     stage_bounds)
from .night_epochs import measure_night_epochs, night_epochs, night_ied, propose_night_epochs
from .ied import (contacts_to_pairs, detect_ieds_synchronous, detect_ieds_aied, detect_ieds_janca, detect_ieds_seeg,
                  ied_bad_channels, ied_channel_rates, ied_epoch_table, ied_events, ied_stage_counts, apply_montage,
                  trials_overlapping_ieds)

__all__ = [
    "BASELINE_DESCRIPTIONS", "BASELINE_MODES", "baseline_level", "baseline_level_from_db", "baseline_normalise",
    "baseline_window", "check_baseline_modes",
    "sliding_mean", "suggest_baseline_window", "to_db", "add_segments_to_night_sums",
    "add_to_night_sums", "night_means",
    "subtract_night_mean",
    "ChannelRejectConfig", "compute_metrics", "detect_bad_channels",
    "flag_channels", "hf_noise_channels", "robust_z",
    "sample_windows",
    "BANDS", "HIGH_GAMMA", "band_envelope", "band_epochs", "band_epochs_by_group", "continuous_band_db",
    "epoch_array",
    "sub_band_envelope",
    "EpochRejectConfig", "amplitude_threshold", "envelope_outliers",
    "reject_epochs", "reject_trials", "EVOKED_RATIO", "responding_channels", "propose_bad_epochs", "ied_epochs",
    "StageBounds", "stage_bounds", "evoked_responding", "MIN_STAGE_EPOCHS", "ALL_EPOCHS",
    "ied_windows", "proposal_reasons", "ied_concentration",
    "night_epochs", "measure_night_epochs", "propose_night_epochs", "night_ied",
    "detect_ieds_synchronous", "detect_ieds_janca", "detect_ieds_aied", "detect_ieds_seeg", "apply_montage",
    "contacts_to_pairs", "ied_events", "ied_channel_rates", "ied_stage_counts", "ied_bad_channels", "ied_epoch_table", "trials_overlapping_ieds",
]
