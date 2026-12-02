# Full Hall-thruster potential study: potential_v1_20261202

Completed analysis recorded 2026-12-02T04:40:57.201742-05:00. Root: `/home/jimmy/Desktop/DM_project`. CPU, one numerical-library thread. No new dependencies were required.

Source evidence: [T1 partition/exposure audit](../../../results/full_project/potential_v1_20261202/tables/partition_sizes.csv), [T2 full-training results](../../../results/full_project/potential_v1_20261202/tables/official_full_training.csv), [T3 paired contrasts](../../../results/full_project/potential_v1_20261202/tables/paired_comparisons.csv), [T4 five-subset results](../../../results/full_project/potential_v1_20261202/tables/five_subset_summary.csv), [T5 local errors](../../../results/full_project/potential_v1_20261202/tables/local_error_summary.csv), [T5 timing](../../../results/full_project/potential_v1_20261202/tables/timing_summary.csv), [ablations](../../../results/full_project/potential_v1_20261202/tables/ablation_summary.csv), [controlled support](../../../results/full_project/potential_v1_20261202/tables/support_removal.csv), [frozen protocol](../../../results/full_project/potential_v1_20261202/frozen_protocol.json), [verification](../../../results/full_project/potential_v1_20261202/artifact_verification.json). All figures below also have vector PDF versions in `figures/`.

## Question, hypothesis and direct answer

**Question:** When does regularized local linear regression improve Hall-thruster potential-profile prediction over distance-weighted kNN, and how do missing input-space regions and reduced training data affect error, local profile distortion and inference cost?

**One falsifiable primary hypothesis:** the development-selected local linear model has lower mean potential relative L2 error than development-selected inverse-distance kNN on the fixed official D5 test cases. Primary Δ = mean error(kNN) − mean error(local linear), in percentage points; positive favors local linear.

**Answer:** this experiment supports the prespecified numerical hypothesis: D5 Δ = **3.6196 pp**, 95% paired BCa interval **[3.4984, 3.7483] pp**. The paired interval lies entirely above zero. The relative reduction is 80.87% of the tuned-kNN mean error. This is a result for these fitted models and released simulator cases, not a general physical guarantee.

## CRISP-DM mapping and proposal primitives

| CRISP-DM phase | Concrete work and evidence |
|---|---|
| Business/research understanding | Fixed surrogate question, one D5 primary hypothesis and cost/distortion tradeoffs |
| Data understanding | Release/provenance checks, composite-key overlap/exposure audit and grid/unit verification |
| Data preparation | Protected P pool; input-only random/gap designs; train-only standardization; physical-unit targets |
| Modeling | Four models, bounded equal local-candidate search, slope-only penalties and mathematical checks |
| Evaluation | Frozen official batch, paired case bootstrap, genuine repeated subsets, controlled support and diagnostics |
| Deployment/reproducibility | Versioned artifacts, resumable runner, figures/tables and local Git handoff; no deployed predictor |

| Five-primitives proposal item | This study |
|---|---|
| Task-relevant data | Four operating inputs and 202-position potential [V], SPT-100 released simulator data |
| Knowledge to mine | Relative strengths/failures of mean, global affine ridge, local averaging and local slope fits |
| Background knowledge | Fixed official partitions, physical units, channel exit at 25 mm; no enforced monotonicity assumption |
| Interestingness/evaluation measures | Whole-profile mean relative L2; paired Δ, upper tail, local residual/variation, inference cost |
| Pattern presentation | Tables T1–T5, input coverage, scarcity/support curves, diagnostic distributions and objective examples |

## Data, provenance and historical exposure (T1)

| partition | n_train | n_test | purpose | qualification |
|---|---|---|---|---|
| D1 | 9600 | 1200 | interpolation | D1 five-field mean baseline previously evaluated |
| D2h | 4800 | 1200 | half-density interpolation | D1 five-field mean baseline previously evaluated |
| D2q | 2400 | 1200 | quarter-density interpolation | D1 five-field mean baseline previously evaluated |
| D5 | 10668 | 1200 | one missing interior region | primary; no known adaptive proposed-model test use |
| D6 | 10622 | 1200 | five missing interior regions | historical pilot exposure; secondary exploratory |

The protected development pool P contains **7,784** composite keys: D1_train ∩ D5_train ∩ D6_train, excluding the union of all selected test sets. It is not intersected with D2h/D2q. Sources are joined by (source_dataset, integer run_id), with fixed official CSV membership authoritative. D2q ⊂ D2h ⊂ D1 training and shared D1 test keys were verified. Inputs are V_a [V], mdot [kg/s], P_b [Torr], B_hat [dimensionless]; target potential is in volts, on the unchanged common 202-point 0–80 mm grid.

D6 is a secondary exploratory extension: stage-one pilot used 174 D6 test rows in fitting and 12 in validation. The new exclusion does not erase that historical exposure. D5 had zero pilot fitting/validation overlap; no known adaptive D5 proposed-model evaluation occurred. The five-field D1 mean fitted some other-partition test rows incidentally; those counts are separately recorded, not described as adaptive D5 local-model selection. All selected test labels were previously accessed for stage-one numerical integrity checks; that differs from proposed-model tuning/evaluation.

The archived benchmark is v1.0.0, commit `30d45b23b4fc444b95490a7d161d0f102da212e7`, DOI [10.5281/zenodo.22758006](https://doi.org/10.5281/zenodo.22758006). Data release 1.0.0 is DOI [10.5281/zenodo.21986782](https://doi.org/10.5281/zenodo.21986782), generated with HallThruster.jl v0.18.7, CC-BY-4.0. Fresh checksums passed for the four HDF5 files. Source hashes and stage-one artifact hashes remained unchanged. Citation metadata is saved as `citation_*.json`; no author reading is inferred from these records.

**Historical stage one, separate evidence:** the five-field D1 mean baseline was 35.907216% (potential alone 25.976814%). It was verified from its saved interface and actual successful scorer log, not rerun. The old potential-only pilot used 2,000/200 cases, k=32, λ=.001, and mean errors 3.979003%/1.375853%. The five-field headline is never used as the denominator for a potential-only improvement.

## Development, selection and frozen evaluation

Seeds 42/43/44 each define a 200-case random validation and a 200-case gap validation, with nested fitting budgets [2400, 4800]. Boxes were built from normalized published physical-domain input coordinates, using the first feasible saved candidate center in [.3,.7]^4 and at least 400 base-box points. All inside points are excluded from base-gap fitting; extra inside cases form a withheld buffer. Expanded boxes checked largest-removal feasibility. The same saved priority order supplies every support condition and nested budget. See `development_splits.json`, `tables/geometry_candidates.csv`, `development_sizes.csv` and `input_coverage.csv` for exact realized counts/geometry.

![F1 coverage](figures/F1_input_coverage.png)

**Selection:** equal-weight average of six gap-validation mean errors (three realizations × two budgets). Six random scores are descriptive. M1 had five α values; M2 and M3 each had twelve candidates. Ties within 1e-10 percentage points use smaller k, then stronger local regularization. The selected-candidate development scores participated in selection and are not unbiased generalization estimates.

```json
{
  "M0": {
    "model": "M0"
  },
  "M1": {
    "alpha": 1e-05,
    "model": "M1"
  },
  "M2": {
    "k": 6,
    "model": "M2",
    "weighting": "inverse"
  },
  "M3": {
    "k": 16,
    "lambda": 0.0001,
    "model": "M3",
    "weighting": "inverse"
  }
}
```

Requested development evaluations: 360 tuning, 96 support, 138 ablations; **474 unique** split/config computations, 120 duplicate references reused. Recorded unique-run wall time was 24.91 s. These are bounded, predeclared experiments; diagnostics did not initiate a second selection round.

M0 is an arithmetic training mean. M1 minimizes mean squared multi-output residual plus α times slope norm squared, with an unpenalized intercept. M3 minimizes normalized inverse-distance weighted residual plus λ times slope norm squared, centered on the query. Both regressions use augmented multi-right-hand-side least squares, without explicit inverses. Predictive population standardizers use fitting rows only; zero-variance columns have scale one and are recorded. Exact matches are averaged equally by both local methods; deterministic ties use training-key order. No target transformations, clipping, smoothing or physics projection are used. Affine recovery, constants, exact matches, kNN envelopes, high-ridge limits and rank-deficient behavior passed focused checks.

The protocol was frozen before new final-target access; SHA-256 `0d3abe5b4ce26726a82eea609ffd3ff2e9f663e3946468f2f9fcee55dc83ac47`. It records all source/data hashes, selected configurations, full composite-key table, final splits/runs, metrics, diagnostic definitions, timing and uncertainty. Each official partition/model fits its own complete authorized training set and scaler; cross-partition test membership does not remove otherwise authorized training rows. The same selected configuration is used for every partition and subset, without claiming per-partition optimality.

A recorded post-freeze reporting/orchestration amendment added interpretation, explicit per-run configuration hashes and resume artifact-presence checks. The frozen protocol, numerical source, predictions, metrics, bootstrap and diagnostic computations were unchanged; prior source hashes and analysis-stage signature were retained in `reporting_amendment.json`.

## Official full-training results (T2)

| model | D1 | D2h | D2q | D5 | D6 |
|---|---|---|---|---|---|
| M0 | 25.9768 | 25.9402 | 25.9243 | 10.5669 | 23.6015 |
| M1 | 5.3250 | 5.3232 | 5.3413 | 5.5968 | 5.4719 |
| M2 | 1.8990 | 2.4449 | 2.9608 | 4.4757 | 2.9401 |
| M3 | 0.6282 | 0.8509 | 1.0667 | 0.8561 | 1.0694 |

Values are potential-only mean relative L2 percentages; lower is better. Exact mean/median/p95/per-case standard deviation/max/MAE and acceleration-region scores are in `tables/official_full_training.csv`. The official metric API and its 1e-30 true-norm floor were used; independent direct norm calculations checked fixed rows. The official acceleration mask is derived separately from each query batch's true electric field, saved with exact mask and bounds; the 20–30 mm diagnostic window is a separate fixed definition.

| partition | model | fitting_count | mean_error_percent | median_error_percent | p95_error_percent |
|---|---|---|---|---|---|
| D1 | M0 | 9600 | 25.9768 | 21.9943 | 62.7597 |
| D1 | M1 | 9600 | 5.3250 | 5.5284 | 9.2186 |
| D1 | M2 | 9600 | 1.8990 | 1.6839 | 4.3466 |
| D1 | M3 | 9600 | 0.6282 | 0.2800 | 2.2352 |
| D2h | M0 | 4800 | 25.9402 | 21.8971 | 62.5457 |
| D2h | M1 | 4800 | 5.3232 | 5.4898 | 9.1957 |
| D2h | M2 | 4800 | 2.4449 | 2.0247 | 5.8844 |
| D2h | M3 | 4800 | 0.8509 | 0.4109 | 2.8190 |
| D2q | M0 | 2400 | 25.9243 | 21.9322 | 62.4648 |
| D2q | M1 | 2400 | 5.3413 | 5.4963 | 9.3406 |
| D2q | M2 | 2400 | 2.9608 | 2.4008 | 7.2647 |
| D2q | M3 | 2400 | 1.0667 | 0.5854 | 3.5114 |
| D5 | M0 | 10668 | 10.5669 | 9.9982 | 16.7396 |
| D5 | M1 | 10668 | 5.5968 | 5.8982 | 7.3755 |
| D5 | M2 | 10668 | 4.4757 | 4.3407 | 8.8049 |
| D5 | M3 | 10668 | 0.8561 | 0.5763 | 2.4829 |
| D6 | M0 | 10622 | 23.6015 | 19.3887 | 55.9992 |
| D6 | M1 | 10622 | 5.4719 | 5.6126 | 7.5118 |
| D6 | M2 | 10622 | 2.9401 | 2.6638 | 6.1896 |
| D6 | M3 | 10622 | 1.0694 | 0.4991 | 3.3914 |

![F2 scarcity](figures/F2_official_scarcity.png)

On the shared official interpolation cases, increasing fitting size from 2,400 to 9,600 reduced kNN mean error from 2.9608% to 1.8990% and local-linear error from 1.0667% to 0.6282%. Global affine ridge stayed near 5.33%, consistent with a limitation of this fixed global mapping on these cases. This is the official scarcity curve, distinct from the repeated fitting subsets below.

## Primary paired contrast and matched neighborhoods (T3)

| partition | comparison | mean_difference_pp | ci95_low_pp | ci95_high_pp | win_fraction_M3 | loss_fraction_M3 | relative_mean_error_reduction_percent |
|---|---|---|---|---|---|---|---|
| D1 | M2-M3 | 1.2708 | 1.2008 | 1.3575 | 0.9083 | 0.0917 | 66.9203 |
| D1 | M2_matched-M3 | 1.2642 | 1.1786 | 1.3529 | 0.9250 | 0.0750 | 66.8049 |
| D2h | M2-M3 | 1.5940 | 1.4918 | 1.7095 | 0.9067 | 0.0933 | 65.1975 |
| D2q | M2-M3 | 1.8941 | 1.7775 | 2.0352 | 0.8925 | 0.1075 | 63.9722 |
| D5 | M2-M3 | 3.6196 | 3.4984 | 3.7483 | 0.9942 | 0.0058 | 80.8718 |
| D5 | M2_matched-M3 | 3.7173 | 3.6058 | 3.8352 | 0.9925 | 0.0075 | 81.2805 |
| D6 | M2-M3 | 1.8708 | 1.7940 | 1.9498 | 0.9575 | 0.0425 | 63.6282 |
| D6 | M2_matched-M3 | 1.5219 | 1.4565 | 1.5857 | 0.9550 | 0.0450 | 58.7315 |

D5 matched-neighbor Δ = 3.7173 pp, interval [3.6058, 3.8352] pp. Its direction agrees with the practical separately tuned comparison. That control uses M3's selected k, the same scaler/neighbors/inverse weights, and changes only local slope fitting. Bootstrap draws 2,000 paired RUN-index resamples with seed 20261202. The BCa interval is conditional on these fitted models and released cases; it does not measure fitting-subset or hardware uncertainty. D1/D2h/D2q share test rows and are not pooled as independent datasets. Secondary intervals are descriptive; D5 remains the prespecified primary contrast.

## Actual fitting-subset variation (T4)

For each D1/D5/D6 and seed 101–105, 200 official-training rows were reserved for internal validation; the remaining priority supplied nested 2,400/4,800 fits. Four models per subset produced 120 main model/subset fits, each evaluated on internal validation and the same 1,200 official test cases. Validation lies in the available training geometry, including outside the official D5/D6 gaps. Those validation rows can have prior selection exposure, so these are post-selection diagnostics. Test standard deviations reflect changing fitting subsets on fixed cases; validation variation also includes changing validation cases. Neither is five independent test datasets.

| partition | fitting_budget | model | validation_mean_percent | validation_sample_std_percent | test_mean_percent | test_sample_std_percent |
|---|---|---|---|---|---|---|
| D1 | 2400 | M0 | 26.3680 | 1.0781 | 26.0199 | 0.1000 |
| D1 | 2400 | M1 | 5.3029 | 0.1817 | 5.3377 | 0.0236 |
| D1 | 2400 | M2 | 2.8951 | 0.1104 | 2.8834 | 0.0469 |
| D1 | 2400 | M3 | 1.0620 | 0.1187 | 1.0862 | 0.0124 |
| D1 | 4800 | M0 | 26.3249 | 1.0874 | 25.9664 | 0.0701 |
| D1 | 4800 | M1 | 5.2902 | 0.1729 | 5.3188 | 0.0200 |
| D1 | 4800 | M2 | 2.3627 | 0.0901 | 2.3625 | 0.0222 |
| D1 | 4800 | M3 | 0.8233 | 0.0882 | 0.8431 | 0.0136 |
| D5 | 2400 | M0 | 28.1728 | 1.0754 | 10.5522 | 0.1756 |
| D5 | 2400 | M1 | 5.3163 | 0.0838 | 5.6175 | 0.0539 |
| D5 | 2400 | M2 | 3.0003 | 0.1745 | 5.1684 | 0.2210 |
| D5 | 2400 | M3 | 0.9668 | 0.0786 | 1.3655 | 0.0357 |
| D5 | 4800 | M0 | 28.1266 | 1.1171 | 10.6246 | 0.1002 |
| D5 | 4800 | M1 | 5.3154 | 0.0944 | 5.6028 | 0.0478 |
| D5 | 4800 | M2 | 2.4088 | 0.1871 | 4.8618 | 0.0847 |
| D5 | 4800 | M3 | 0.7311 | 0.0559 | 1.0830 | 0.0331 |
| D6 | 2400 | M0 | 26.9841 | 2.1739 | 23.6010 | 0.1127 |
| D6 | 2400 | M1 | 5.3406 | 0.2386 | 5.4677 | 0.0583 |
| D6 | 2400 | M2 | 2.8046 | 0.1733 | 3.4361 | 0.0736 |
| D6 | 2400 | M3 | 0.9671 | 0.0767 | 1.7872 | 0.0567 |
| D6 | 4800 | M0 | 26.9973 | 2.1825 | 23.6087 | 0.0951 |
| D6 | 4800 | M1 | 5.3409 | 0.2462 | 5.4458 | 0.0220 |
| D6 | 4800 | M2 | 2.2207 | 0.1436 | 3.1562 | 0.0553 |
| D6 | 4800 | M3 | 0.7266 | 0.0636 | 1.3990 | 0.0365 |

## Controlled nearby-support removal and ablations

The four support conditions hold query identities and fitting counts fixed per realization: available nearby support, base gap, +.025 and +.05 normalized half-width. Membership changes according to one saved priority; budgets remain nested within each condition. All three realizations are visible below. These are development/sensitivity results after base-gap selection, not a new independent confirmation or additional official D5 score. Subtracting D5 and D6 cannot isolate a causal effect of the number of holes because their query locations differ.

| budget | support | M0 | M1 | M2 | M3 |
|---|---|---|---|---|---|
| 2400 | base | 20.9745 | 5.4601 | 4.6894 | 1.5256 |
| 2400 | expanded | 21.2101 | 5.5478 | 5.4352 | 1.7436 |
| 2400 | larger | 21.5969 | 5.6673 | 6.2654 | 1.8593 |
| 2400 | nearby | 20.6468 | 5.3243 | 2.9927 | 1.2021 |
| 4800 | base | 20.8730 | 5.3874 | 4.2459 | 1.3076 |
| 4800 | expanded | 21.0908 | 5.4556 | 4.9968 | 1.4610 |
| 4800 | larger | 21.4468 | 5.5874 | 5.9092 | 1.6711 |
| 4800 | nearby | 20.6141 | 5.2617 | 2.4202 | 0.9424 |

![F3 support](figures/F3_controlled_support.png)

At 4,800 fitting rows, mean error across the same three fixed-query realizations rose from 2.4202% to 5.9092% for kNN and 0.9424% to 1.6711% for local linear when nearby support was removed through the largest gap. Local linear retained a lower average error while both methods deteriorated. The smaller-budget table shows the corresponding size sensitivity; individual realization points remain visible rather than being replaced by only an aggregate.

Neighborhood k=8/16/32/64/128, local λ=0 through 1, and uniform-versus-inverse weighting were evaluated on all six larger-budget random/base-gap conditions with other choices fixed. Zero-ridge ranks/conditioning are explicitly recorded in `tables/unregularized_rank_conditioning.csv`. Upper-tail and local-distortion results are in `ablation_summary.csv`; neither the primary weights nor selected configurations were replaced based on these results.

![F4 sensitivity](figures/F4_neighborhood_ridge_sensitivity.png)

The selected α, local k and λ are at the lower edges of their declared grids; they are winners within those bounded choices, not proven global optima. The zero/very-small-ridge ablation slightly improves the larger-budget base-gap mean, while λ=.001 lowers its upper-tail error at a somewhat higher mean; these diagnostic observations did not change selection. Large penalties move local fits toward averaging and increased error in these gap conditions. Uniform weighting was also less accurate on average in the saved larger-budget base-gap comparison. See the source table for all random conditions and realization variation.

## Local profile deviations, failures and coverage (T5 diagnostics)

In the fixed 20–30 mm diagnostic window, O_plus is the maximum positive prediction residual; U is the sum of positive successive curve increments, with excess max(0,U(pred)−U(true)). Thresholds >10/>20/>50 V are descriptive, not physical limits. A local rise or an excursion outside the actual neighbor envelope is not automatically a physical violation. Counts use denominators explicitly; representative extremes illustrate cases and do not estimate prevalence.

| partition | model | denominator | O_plus_gt_10V_count | O_plus_gt_20V_count | O_plus_gt_50V_count | O_plus_p95_V | excess_upward_gt_1e-8V_count | excess_upward_p95_V |
|---|---|---|---|---|---|---|---|---|
| D1 | M2 | 1200 | 220 | 93 | 6 | 26.4563 | 3 | 0.0000 |
| D1 | M3 | 1200 | 227 | 50 | 2 | 18.9991 | 4 | 0.0000 |
| D2h | M2 | 1200 | 313 | 126 | 10 | 30.2271 | 3 | 0.0000 |
| D2h | M3 | 1200 | 321 | 116 | 4 | 26.0369 | 13 | 0.0000 |
| D2q | M2 | 1200 | 374 | 163 | 19 | 34.3694 | 2 | 0.0000 |
| D2q | M3 | 1200 | 395 | 187 | 11 | 31.7069 | 27 | 0.0000 |
| D5 | M2 | 1200 | 603 | 440 | 88 | 53.5162 | 0 | 0.0000 |
| D5 | M3 | 1200 | 384 | 108 | 1 | 23.2339 | 7 | 0.0000 |
| D6 | M2 | 1200 | 419 | 192 | 21 | 39.6476 | 0 | 0.0000 |
| D6 | M3 | 1200 | 358 | 91 | 0 | 21.4749 | 0 | 0.0000 |

![F6 distributions](figures/F6_D5_local_distributions.png)

For D5 local linear, O_plus exceeded 10/20/50 V in 384/108/1 of 1,200 cases; the tuned kNN counts were 603/440/88. Local-linear excess upward variation exceeded the 1e-8 V numerical tolerance in 7/1,200 cases. The frequent positive residuals and much rarer excess upward variation are different diagnostics, neither a count of proven physical violations. Local linear lost the practical whole-profile comparison in 7/1,200 D5 cases. Its largest paired degradation was run 9349: 1.4559% versus kNN 0.6359% (Δ=-0.8200 pp). This unfavorable case is retained below.

Original pilot arrays were available. Run 32 has local-linear O_plus=59.877 V, at the 98.5th empirical percentile among its original 200 cases; its whole-profile error is at the 99.5th percentile. Full old-pilot counts and diagnostics are in `tables/historical_pilot_summary.csv` and `historical_pilot_local_errors.csv`; the original split/configuration remains unchanged.

![Historical run32](figures/F6_historical_run32.png)

Typical (nearest median), largest paired improvement, largest paired degradation and largest positive-residual cases were selected by fixed numeric rules with composite-key tie breaks and duplicate merging. All five partitions have representative figures and saved actual neighbor curves/ranges. These include unfavorable local-linear cases.

![D5 examples](figures/F6_profiles_D5.png)

![D6 examples](figures/F6_profiles_D6.png)

Nearest/kth standardized distances, fit rank/condition, slope norms, effective linear weights and negative weight mass were recorded. Effective weights reproduce the predictions and sum approximately to one for the penalized fits. Input-only within-partition distance quartiles and descriptive associations with envelope/error measures are saved; they are not causal explanations or proof of the mechanism behind run 32.

![F5 distances](figures/F5_error_difference_distance.png)

## Cost, storage and numerical stability (T5 timing)

| partition | model | median_batch_seconds | batch_IQR_seconds | amortized_ms_per_query | queries_per_second | preparation_seconds | retained_model_bytes |
|---|---|---|---|---|---|---|---|
| D1 | M0 | 0.000109 | 0.000007 | 0.000091 | 11013878.051892 | 0.002546 | 1680 |
| D1 | M1 | 0.000207 | 0.000023 | 0.000172 | 5804307.264843 | 0.029051 | 8144 |
| D1 | M2 | 0.017740 | 0.000620 | 0.014783 | 67644.177828 | 0.006154 | 16045112 |
| D1 | M3 | 0.096621 | 0.001347 | 0.080517 | 12419.667254 | 0.007513 | 16045112 |
| D1 | M2_matched | 0.021271 | 0.000857 | 0.017726 | 56415.736432 | 0.010402 | 16045112 |
| D5 | M0 | 0.000097 | 0.000007 | 0.000081 | 12339200.735474 | 0.002916 | 1680 |
| D5 | M1 | 0.000186 | 0.000021 | 0.000155 | 6435022.514884 | 0.024908 | 8144 |
| D5 | M2 | 0.018495 | 0.000049 | 0.015413 | 64881.181312 | 0.006797 | 17813720 |
| D5 | M3 | 0.097639 | 0.000233 | 0.081365 | 12290.233751 | 0.007663 | 17813720 |
| D5 | M2_matched | 0.022537 | 0.000114 | 0.018781 | 53244.641815 | 0.012832 | 17813720 |
| D6 | M0 | 0.000099 | 0.000012 | 0.000083 | 12089956.990952 | 0.002889 | 1680 |
| D6 | M1 | 0.000191 | 0.000016 | 0.000159 | 6296086.605688 | 0.020510 | 8144 |
| D6 | M2 | 0.017827 | 0.000198 | 0.014856 | 67314.263659 | 0.005353 | 17737544 |
| D6 | M3 | 0.096696 | 0.000234 | 0.080580 | 12410.080959 | 0.004693 | 17737544 |
| D6 | M2_matched | 0.021298 | 0.000281 | 0.017748 | 56343.617647 | 0.004370 | 17737544 |

Timing used two warmup and ten measured calls per method on each full D1/D5/D6 batch, alternating forward/reverse order. It includes transforms, real neighbor retrieval, weights, local solves and output construction, excluding I/O/scoring. Amortized batch ms/query is not single-request service latency. Retained model bytes count owned arrays plus packed KD-tree buffers, including training profiles, and exclude Python/allocator overhead; process peak RSS is recorded separately. CPU/RAM, versions, BLAS configuration, threads and timing samples are saved. No simulator speedup ratio is inferred from another machine's simulation times. Artifact verification found 0 prediction/failure cases; unregularized conditioning and unfavorable local-linear errors remain visible rather than being dropped.

![F7 cost](figures/F7_accuracy_cost.png)

On the measured D5 batch, local-linear prediction cost was 5.28 times tuned-kNN cost per amortized query. Both local models retained about 17.81 MB of arrays/tree buffers, compared with 8.14 kB for global ridge. Thus the measured accuracy gain trades computation and training-profile storage for error reduction; the global affine model is cheaper but less accurate here.

## Limits and what remains uncertain

This is a surrogate for one simulator/device setup using time-averaged one-dimensional profiles, one chosen output, fixed finite input domains and a finite released test realization. The D6 historical modeling exposure qualifies its evidence. Case bootstrap uncertainty is conditional; five real fitting-subset repeats describe a different variation source. Selected validation errors are optimistic for selection; post-selection internal validation is not an unbiased external estimate. No physics constraints are enforced, and neither local slopes nor gap improvement guarantee plausible individual profiles. Different gap locations, simulator settings and hardware remain outside this evidence. Additional references and author interpretation are still needed for the course paper.

## Practical 4–5 page IEEE paper outline

1. **Introduction (~0.5 page):** surrogate motivation, expanded question and one falsifiable D5 hypothesis; distinguish approximation error from physical validity.
2. **Data/protocol (~0.75 page):** T1, provenance, exposure qualification, protected validation and freeze; concise F1 design.
3. **Methods (~0.75 page):** normalized ridge objectives, weighted neighborhoods, exact matches, bounded selection and matched-k control.
4. **Results (~1.5–2 pages):** T2/T3 primary results, compact repeated-subset T4; choose F2/F3/F7 to answer distinct questions. Keep sensitivity grids and most example panels supplementary.
5. **Discussion/conclusion (~0.5 page):** local-error examples and costs, conditional uncertainty, negative cases, limits and direct hypothesis answer. Include AI-use statement and verified references.

## 20-minute final-talk outline

- 0–2 min: question, four inputs/202-point output and primary hypothesis.
- 2–5 min: verified data, official partitions, old D6 exposure and protected random/gap development.
- 5–8 min: four models, slope-only normalized ridge, fair selection and protocol freeze.
- 8–12 min: T2/T3, D5 paired interval and matched control; explain the denominator for relative reduction.
- 12–15 min: scarcity and fixed-query support removal; real fitting-subset variability.
- 15–18 min: representative favorable/unfavorable profiles, overshoot prevalence and timing/storage tradeoff.
- 18–20 min: direct answer, limits and next questions; avoid treating D6 subtraction as a causal experiment.

## Reproduce and hand off

From `/home/jimmy/Desktop/DM_project` run `.venv/bin/python -B run_full_project.py --all --resume --study-id potential_v1_20261202`. Stages `audit`, `develop`, `freeze`, `final`, `analyze`, `report` are also individually available. Matching completed runs are reused; failed runs/logs are preserved. Changed definitions require a new study ID, and frozen numerical changes are rejected. Oversized prediction/neighbor/reference bundles and run caches remain local and are regenerated by the runner; compact tables, figures, protocol and verification are retained in Git. `tables/final_run_registry.csv` maps every partition/model/budget/seed/evaluation to keyed predictions and per-case errors. Detailed output hashes and all-case metric rechecks are in `artifact_verification.json`.

After a Git-only checkout, excluded predictions/split bundles can be regenerated without overwriting the archived study by running `.venv/bin/python -B run_full_project.py --all --resume --study-id potential_v1_20261202_reproduction`. This repeats the same declared design under a new artifact ID; it is not independent new confirmatory evidence. The runner rejects missing/corrupt outputs instead of treating a completion marker alone as successful regeneration.

**Remaining course requirements:** the author must actually read and cite 10–15 relevant references, finalize the IEEE paper and 20-minute talk, include a truthful AI-use statement, and supply the private repository link/collaborator evidence. No paper submission, new slide deck, remote creation, publication or collaborator invitation was performed. Existing local remote evidence alone cannot verify privacy or collaborator membership.

**AI assistance:** Codex generated the new pipeline, numerical/identity checks, experiment orchestration, diagnostic analysis and evidence-driven report. Exact backend model identity is unavailable in this session and is not invented. Python/library versions and actual commands are recorded. Outputs were checked with official metrics, independent row calculations, split/test exclusions, saved-array/hash checks, affine/limit checks and figure inspection. The author retains responsibility for reading references and interpreting these simulator results.
