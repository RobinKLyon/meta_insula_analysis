"""Mass-univariate, cluster, group and sensitivity statistics."""
from .adjacency import (chain_adjacency, channel_adjacency, describe_adjacency,
                        mni_adjacency, parse_bipolar, shaft_adjacency)
from .cluster import (TFCE_DEFAULT, cluster_channel_max, cluster_point_scores, combined_graph,
                      permutation_cluster_1samp, permutation_cluster_glm,
                      permutation_cluster_nulls, responsive_channels)
from .diagnostics import (fit_checks, mixed_residual_checks, refit_optimisers, residual_checks,
                          residual_dispersion, residual_outliers, residual_trend,
                          residual_uniformity, scaled_residuals, simulate_mixed)
from .group import (channel_table, correspondence, fit_mixedlm, group_signflip,
                    group_signflip_time, nuisance_design, signflip_floor, signflip_fwe,
                    signflip_p)
from .injection import (detection_threshold, fir_event_weights, fir_injection_curve,
                        injection_curve, plant, projection_gains, subsample_power,
                        template_weights)
from .lmm import calibrate_group_lmm, group_lmm, null_regressor, satterthwaite
from .multitest import fdr_bh, maxstat_p
from .prevalence import prevalence_inference
from .searchlight import SearchlightResult, searchlight_signflip, searchlight_t
from .splits import folds, permute_within, split_halves
from .ols import (design_matrix, fit_formula, marginal_effect_centring,
                  ols_tvals)

# What an analysis calls. The helpers the tests are built from (adjacency by shaft or by distance,
# cluster scores, the designs of the nulls, the residual checks one by one, the weights of an
# injection) are importable from here too, and documented in their modules.
__all__ = [
    # within a patient: the model, then the test over channels and time
    "design_matrix", "marginal_effect_centring", "ols_tvals", "fit_formula",
    "channel_adjacency", "describe_adjacency",
    "permutation_cluster_1samp", "permutation_cluster_glm", "permutation_cluster_nulls",
    "responsive_channels",
    # multiple comparisons
    "fdr_bh", "maxstat_p",
    # across patients: one number, or one time course, per patient and region
    "channel_table", "group_signflip", "group_signflip_time", "signflip_p", "signflip_floor",
    "prevalence_inference", "correspondence",
    # across patients, without regions: a searchlight over channel positions
    "searchlight_signflip", "searchlight_t",
    # across patients: all the trials in one mixed model, and the checks of a fit
    "group_lmm", "calibrate_group_lmm", "fit_mixedlm", "satterthwaite",
    "fit_checks", "refit_optimisers", "mixed_residual_checks",
    # what a null result bounds
    "injection_curve", "detection_threshold", "subsample_power",
    # the trials resampled with their groups, as the decoders and the RDMs do
    "folds", "permute_within", "split_halves",
]
