# Provenance

**New here? You do not need this file.** It is a record for whoever has to reconcile these tools
against the projects they came from: where each one came from, and what changed on the way in.
Everything you need to *use* the library is in the README, the docstrings and
`docs/analysis/tutorial.py`.

The detailed write-up of each module (the defects found, the validations and their numbers) is in
the history: `git show 2925dd4:docs/PROVENANCE.md`.

The source repositories are private to the group, so the links will not resolve for everyone.
Nothing in the library depends on them. All under `gitlab.com/nfaivre` unless noted:

| short name | repository | role here |
|---|---|---|
| `pink_absence` | pink_absence | the best-engineered source; most modules start here |
| `perithr_hug_sleep` | perithr_hug_sleep | sleep/ECoG + Utah array; rejection and IED work |
| `conscious_nap` | conscious_nap | alignment tooling and the vectorised OLS |
| `metachange` | metachange | shares the `seeg_scripts` preprocessing lineage; the 3D brain renderer |
| `seeg_preprocessing` | seeg_preprocessing | the upstream pipeline these all descend from |
| `anesth_uab` | anesth_uab | anaesthesia group pipeline; the spectral and connectivity features |
| `seeg_automaticsleepscoring` | jb.eichenlaub/seeg_automaticsleepscoring | the sleep-scoring toolbox (SleepSEEG, YASA) behind `sleep` |
| `meta_rdk_seegma` | meta_rdk_seegma | the mixed models of trials and their diagnostics |
| `bimodal_confidence` | bimodal_confidence | the 2D glass brain |

## Library

| module | from | changed on the way in |
|---|---|---|
| `io.trc`, `io.align` | `conscious_nap/alignment/` | docstrings generalised; algorithm unchanged; validated on nine patients (one sample of agreement, every manual correction reproduced) |
| `io.behav` | `conscious_nap/alignment/behav_log.py` | field, struct and file names as arguments; any block reader; refuses the same faults |
| `preprocess.channels` | `pink_absence` `autoreject_channels.py`; spike metric and run rule from `perithr_hug_sleep` | spike rate on median/MAD; line ratio computed, not used by default; `max_bad_fraction` kept |
| `preprocess.epochs` | `pink_absence` `autoreject_epochs.py`; per-contact bound from `perithr_hug_sleep` | envelope criterion on the pre-stimulus window; the baseline-stability guard not ported; trial × channel granularity |
| `preprocess.envelope`, `preprocess.baseline` | `pink_absence` `step03_epochs.py` (modes: Hayat et al. 2022, `pink_absence`, `seeg_scripts`, `perithr_hug_sleep`) | second-order sections; the baseline ends before the filter smear, measured |
| `preprocess.ied` | `perithr_hug_sleep` `02b_detect_ieds.py` | median/MAD; not for sEEG (`detect_ieds_seeg` is) |
| `preprocess.ied_janca` | Janca et al. (2015) via epycom 0.3 (Apache 2.0) | resampling, buffering and line frequency fixed, each marked `[seegma]`; dead code removed |
| `preprocess.ied_aied` | AiED, Quon et al. (2022), `github.com/ecoglab/aied` at `cfa17cc` (MIT) | line frequency; montage and channel rejection left to the caller; batched; weights downloaded and checked, not shipped |
| `preprocess.ied` (`detect_ieds_seeg`) | new | detection montage (bipolar, `car`, `cmr`) decoupled from the analysis channels |
| `spectral` | `anesth_uab` `features.py`, `epoch_spectrograms.py` | arrays instead of `Raw`; band power per channel; out-of-range bands raise; `fit_ok` and `error` for failed fits |
| `connectivity` | `anesth_uab` `features.py` | arrays; tidy table; unknown metrics and seed = target raise; `connectivity_permutation` added |
| `rsa` | `perithr_hug_sleep` `06ac_bifurcation_update.py` | named model RDMs; partial beta and Spearman r both returned; one-trial conditions raise; time course as functions |
| `stats.ols` | `conscious_nap` `analysis_utils.py` | verified against statsmodels' GLM to 1e-14 |
| `stats.adjacency`, `stats.cluster` | `pink_absence` `spatiotemporal_cluster.py` (after `perithr_hug_sleep`) | `permutation_cluster_1samp` as a self-contained driver |
| `stats.group` | `pink_absence` `group_mixed.py`; `correspondence` from the `conscious_nap` plan | Powell's method; covariates in the sign-flip null (Freedman-Lane) |
| `stats.lmm` | `meta_rdk_seegma` `group_lmm.py` | random effects built from names; uncorrelated slope by default; checked against lmerTest |
| `stats.diagnostics` | `meta_rdk_seegma` `mm_diagnostics.py` (DHARMa's residuals) | renamed tests; random effects predicted without inverting their covariance |
| `stats.injection` | `pink_absence` `simulate_selection.py`, `subsample_power.py` | a caller-supplied test |
| `stats.multitest` | reimplemented | the sources' BH lacked the step-up monotonicity |
| `stats.searchlight` | `pink_absence` `consolidate_q1q2.py` (`searchlight`) | one sign pattern per draw for all centres, as there; every pattern enumerated with few patients; reproduces its centres' t and `p_fwe` to 1e-15 with its seed |
| `decoding.decode` | `pink_absence` `decoding.py`, `roi_decoding.py`; `transfer_correlation` from the `conscious_nap` plan | unchanged method |
| `fir.design` | `pink_absence` `fir_design_vif.py`, `fir_encoding.py`, `fir_kernels.py` | `vif` and `contrast_efficiency` reimplemented (pinv hid redundant columns) |
| `spikes.mua` | `perithr_hug_sleep` Utah-array scripts | generalised; quality metrics consolidated |
| `viz.brain` (2D) | `bimodal_confidence` `brain_plots.py`, `figure_panels.py`, `roi_palette.py` | groups split by hemisphere; non-significant channels in grey; `brain_values_2d` added |
| `viz.brain` (3D) | `metachange` `anatomy_utils.py` | signatures of the 2D pair; continuous colour; lazy fsaverage; explicit view angles |
| `viz.timecourse` | the recurring figures of `pink_absence`, `perithr_hug_sleep`, `conscious_nap` | `model_timecourse`: curve and markers from one model |
| `viz.slices` | `pink_absence` `searchlight_maps.py` (Fig. 4d of the paper) | any slice, box, atlas and regions; template and map on voxel centres (0.5 mm off before); atlas voxels outside the box left out, not piled on its edges |
| `sleep` | `seeg_automaticsleepscoring` (SleepSEEG v2.2, von Ellenrieder et al. 2022, doi:10.5281/zenodo.15065944, CC BY 4.0: `licenses/README.md`; YASA called) | arrays; models exported from MATLAB to JSON; against the MATLAB pipeline on one night, under 1 % of epochs differ, all ambiguous; three deliberate departures (second harmonic notch, unscored YASA epochs, epoch grid) |
| `sleep.events` | `perithr_hug_sleep` `06j_evoked_kc_spindles.py`, `06m_graphoelement_supp.py` | sham onsets drawn inside the stages, away from the stimuli; permutation p |

## Not carried over

- The `seeg_scripts` preprocessing pipeline itself (steps 01–05), upstream of everything here.
- `perithr_hug_sleep`'s multi-scorer hypnogram reconciliation.
- Anatomy/ROI assignment: the three `anatomy_utils.py` disagree about atlases.
- Behavioural modelling (psychometric fits, SDT, race models).

## preprocessing/FileReader.py

BCPy2000's `FileReader.py` (revision 5752, 2018), GPL 3.0 or later (`licenses/README.md`). The
pipeline uses its header parsers only. One change, marked `[seegma]`: the sort of the parameter
listing takes a `key` instead of `cmp=`, which Python 3 removed.

## localisation

From `pink_absence/analysis/localisation/` (September 2026), written to replace IntrAnat/BrainVISA,
benchmarked there, and generalised here: project paths removed, site inputs behind a config file,
naming generalised to any reference table. Validated end to end after packaging (2026-09-16) on a
Brno and a Grenoble patient (recall = precision = 0.984).

| module | from | changed on the way in |
|---|---|---|
| `detect`, `shafts`, `brainvisa`, `mni` | same files | docstrings only; `shafts` is byte-identical to the benchmarked version |
| `naming` | `name_shafts.py` | reference readers for IntrAnat, UAB and generic tables; `register=False` for native references; `apply_names`, `recorded_from_channels` |
| `labels`, `anat_table` | `anat_csv.py` | split; project-specific contact builders removed; BIDS `electrodes.tsv` writer added |
| `coreg`, `freesurfer` | new | `mri_coreg` benchmarked against BrainVISA on seven Grenoble patients (median 0.04-0.24 mm) |
| `benchmark` | `benchmark_detection.py`, `benchmark_shafts.py` | scoring only; no paths |
| `qc` | `figures.py`, `normalisation_check.py` | per-subject report; automatic checks |
| `config`, `pipeline`, `cli` | new | |
