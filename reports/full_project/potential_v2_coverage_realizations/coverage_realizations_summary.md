# Coverage conditions and official realizations

**Frozen-configuration robustness analysis across official benchmark realizations.**

Recorded 2026-12-13T16:17:57.910485-05:00. Project root `/home/jimmy/Desktop/DM_project`. Original study `potential_v1_20261202` is preserved. No hyperparameter search, new model family, dependency installation or original-suite rerun was performed.

**Execution:** 350/350 model–partition–realization evaluations completed: 327 full new prediction batches and 23 verified realization-0 reuses. There were 0 failed evaluations. Reuse includes independent saved-metric checks and three-query numerical spot checks; reused values are not new independent experiments.

## Motivation and official design

The question is how the local-linear advantage changes across interpolation, reduced density, boundary extrapolation, and single/multiple interior gaps, and how consistently it appears when official membership changes. The earlier D5 realization-0 prespecified result remains the original primary comparison. This extension is additional robustness evidence, not a new ten-dataset confirmatory trial.

All 70 train/test memberships were read from the released `realization_splits` HDF5 column table using (source_dataset, integer run_id). IDs are explicit zero-based run IDs, not global positions. Every reference resolves to a direct HDF5 run group; duplicate/overlap checks passed. Realization 0 agrees with all seven fixed CSVs and the canonical HDF5 table. D3 tests use the low-pressure pool, D4 tests use the separate high-field pool; their physical ranges were checked from raw input attributes. All other tests and every training set use core data.

| partition | training_mean | training_min | training_max | test_count |
|---|---|---|---|---|
| D1 | 9600.0000 | 9600 | 9600 | 1200 |
| D2h | 4800.0000 | 4800 | 4800 | 1200 |
| D2q | 2400.0000 | 2400 | 2400 | 1200 |
| D3 | 10800.0000 | 10800 | 10800 | 1200 |
| D4 | 12000.0000 | 12000 | 12000 | 1200 |
| D5 | 10675.5000 | 10646 | 10705 | 1200 |
| D6 | 10641.4000 | 10617 | 10676 | 1200 |

**Important released-design qualification:** D2h/D2q training subsets are nested within each other and within D1 realization 0's parent training set; their test set stays fixed at D1 realization 0. D1 redraws its split. Thus same-realization D1/D2 nesting/test identity does not hold for IDs 1–9. This is explicit in the release README and unchanged official builder, whose memberships match all 70 HDF5 splits. We retained the authoritative released membership. D1/D2h/D2q realization-level variation therefore has different sources and cannot be interpreted as three matched redraws at every ID.

D1 varies the split; D2h/D2q vary fitting density on a fixed test set; D3/D4 keep their training set fixed and redraw test composition; D5/D6 move the gap placements and associated test regions. [Schema and semantics](../../../results/full_project/potential_v2_coverage_realizations/manifest_schema.md), [split audit](../../../results/full_project/potential_v2_coverage_realizations/tables/partition_realization_audit.csv), and [exact manifest registry](../../../results/full_project/potential_v2_coverage_realizations/manifests/registry.json).

## Frozen models and metrics

M0 predicts the physical-unit arithmetic training mean. M1 uses normalized mean-loss global affine ridge α=1e-5 with an unpenalized intercept. M2 uses k=6 and normalized inverse-distance weights. M3 uses k=16, λ=1e-4, a query-centered local affine fit and slope-only ridge. M2_matched uses k=16 with the same scaler, neighbors and weights as M3. The original Model class and numerical objectives were reused unchanged. Every model/realization fits its own authorized-training population standardizer. Exact matches use the existing equal-average rule; deterministic ties are preserved. Targets stay in volts without clipping, smoothing, monotonic projection, PCA or other transforms.

The official potential-only metrics API scores all 202 positions with its 1e-30 true-norm floor. Mean/median/p95/max errors, MAE [V], actual counts, failures and official acceleration-region errors are saved per evaluation. Acceleration masks use the unchanged electric-field rule for each evaluation cohort, not a fixed D1 interval. The 20–30 mm residual window is a separate descriptive diagnostic.

[Frozen extension protocol](../../../results/full_project/potential_v2_coverage_realizations/extension_protocol.json), SHA-256 `c3937ef5df4f3f7612f0ebf06774a4db43a0328a8330eb75f0fbedd35f674b64`. Exact memberships, configurations, original provenance, exposure, metrics, aggregation and figure definitions were recorded before prediction evaluation.

## Unified seven-condition results

Potential mean relative L2 error [%]: **equal-weight mean ± sample SD of ten realization-level means**, not per-case SD and not a confidence interval.

| Partition | Mean profile | Global ridge | Weighted kNN (k=6) | Local linear (k=16) |
|---|---|---|---|---|
| D1 | 26.233 ± 0.439 | 5.290 ± 0.070 | 1.869 ± 0.049 | 0.606 ± 0.017 |
| D2h | 25.969 ± 0.059 | 5.326 ± 0.010 | 2.366 ± 0.048 | 0.837 ± 0.020 |
| D2q | 25.908 ± 0.066 | 5.323 ± 0.012 | 2.858 ± 0.064 | 1.073 ± 0.019 |
| D3 | 31.222 ± 0.280 | 11.559 ± 0.034 | 5.852 ± 0.044 | 3.617 ± 0.043 |
| D4 | 28.392 ± 0.406 | 5.699 ± 0.055 | 3.614 ± 0.032 | 6.906 ± 0.206 |
| D5 | 20.957 ± 10.245 | 4.687 ± 1.789 | 4.810 ± 0.805 | 0.878 ± 1.000 |
| D6 | 25.401 ± 1.684 | 5.713 ± 0.842 | 3.155 ± 0.237 | 1.080 ± 0.322 |

Source: [all per-realization results](../../../results/full_project/potential_v2_coverage_realizations/tables/per_realization_results.csv), [mean/SD table](../../../results/full_project/potential_v2_coverage_realizations/tables/partition_mean_std.csv), [realization-0 historical agreement](../../../results/full_project/potential_v2_coverage_realizations/tables/realization0_historical_agreement.csv).

![Unified coverage comparison](figures/F8_all_partition_comparison.png)

The top panel retains the mean and global baselines on a symmetric logarithmic scale, linear within ±0.5%. The second version below uses a linear scale for the two local methods. Both show the full D5 mean−SD interval below zero: errors themselves are nonnegative, but mean±SD is a descriptive summary rather than a support or confidence interval. Error bars quantify the released realization variation, which differs in source by partition. The categories do not form a continuous increasing-gap-size variable.

![Local-method linear version](figures/F8_local_methods_comparison.png)

## Practical and matched-neighbor advantages

| partition | mean_improvement_pp | mean_per_realization_relative_reduction_percent | sample_sd_per_realization_relative_reduction_percent | local_lower_mean_realizations | mean_casewise_win_fraction | matched_mean_reduction_percent | matched_local_lower_mean_realizations |
|---|---|---|---|---|---|---|---|
| D1 | 1.2625 | 67.5519 | 0.6397 | 10 | 0.9137 | 66.4617 | 10 |
| D2h | 1.5289 | 64.6186 | 0.4980 | 10 | 0.9007 | 64.6243 | 10 |
| D2q | 1.7853 | 62.4521 | 0.7648 | 10 | 0.8842 | 63.5371 | 10 |
| D3 | 2.2346 | 38.1886 | 0.4451 | 10 | 0.9828 | 45.3765 | 10 |
| D4 | -3.2916 | -91.0975 | 6.0337 | 0 | 0.5593 | -84.0665 | 0 |
| D5 | 3.9326 | 82.8315 | 18.5182 | 10 | 0.9811 | 82.9072 | 10 |
| D6 | 2.0755 | 66.0825 | 8.8443 | 10 | 0.9406 | 62.6025 | 10 |

The mean relative reduction above is computed within each realization before averaging. It is distinct from 100×(aggregate kNN mean−aggregate local mean)/aggregate kNN mean. Both are explicitly saved in [practical summary](../../../results/full_project/potential_v2_coverage_realizations/tables/partition_improvement_summary.csv) and [matched summary](../../../results/full_project/potential_v2_coverage_realizations/tables/matched_neighbor_summary.csv); the [paired realization table](../../../results/full_project/potential_v2_coverage_realizations/tables/per_realization_paired_comparisons.csv) includes percentage-point differences, reductions and casewise win/tie/loss fractions. Negative improvements remain signed.

**Which conditions favor local linear most?** Ranked by mean per-realization relative reduction against tuned kNN, the top conditions were D5 (82.8%), D1 (67.6%), D6 (66.1%). This ranking depends on the comparison metric and these particular released conditions; it is not a ranking of intrinsic physical difficulty.

**D5/D6 consistency:** local linear had a lower mean error in 10/10 D5 realizations and 10/10 D6 realizations. The corresponding matched-k counts were 10/10 and 10/10. D5 and D6 differ in query locations, fitting membership and geometry, so their difference does not isolate the causal effect of the number of holes.

![Realization robustness](figures/F9_realization_robustness.png)

[All D5/D6 realization contrasts](../../../results/full_project/potential_v2_coverage_realizations/tables/D5_D6_realization_comparison.csv). Nonpositive practical comparisons (all retained):

| partition | realization | knn_mean_error_percent | local_mean_error_percent | absolute_improvement_pp |
|---|---|---|---|---|
| D4 | 0 | 3.6563 | 7.0197 | -3.3633 |
| D4 | 1 | 3.5738 | 7.0775 | -3.5037 |
| D4 | 2 | 3.6187 | 6.8250 | -3.2063 |
| D4 | 3 | 3.5858 | 6.7817 | -3.1958 |
| D4 | 4 | 3.5774 | 6.8489 | -3.2715 |
| D4 | 5 | 3.6430 | 7.1282 | -3.4852 |
| D4 | 6 | 3.6026 | 7.0935 | -3.4910 |
| D4 | 7 | 3.5870 | 6.8382 | -3.2512 |
| D4 | 8 | 3.6487 | 6.4405 | -2.7917 |
| D4 | 9 | 3.6460 | 7.0020 | -3.3561 |

## D3/D4 boundary extrapolation and failures

**Does local linear improve boundary extrapolation?** On D3 its mean per-realization reduction was 38.19% and it won 10/10 realization means. On D4 the reduction was -91.10% with 0/10 wins. Matched-k reductions were 45.38% and -84.07%, respectively. Thus local linear improves low-pressure extrapolation but worsens the mean error on every high-field realization. No settings were replaced after observing these conditions.

| partition | model | prediction_instances | envelope_departures | O_plus_gt_50V | max_error_percent | max_absolute_error_V | worst_condition |
|---|---|---|---|---|---|---|---|
| D3 | M2 | 12000 | 0 | 0 | 13.9629 | 184.9144 | 1.0000 |
| D3 | M2_matched | 12000 | 0 | 0 | 13.7758 | 184.5777 | 1.0000 |
| D3 | M3 | 12000 | 11169 | 5361 | 9.1402 | 167.8112 | 29.5245 |
| D4 | M2 | 12000 | 0 | 512 | 18.3690 | 116.3731 | 1.0000 |
| D4 | M2_matched | 12000 | 0 | 501 | 20.6879 | 118.8394 | 1.0000 |
| D4 | M3 | 12000 | 7679 | 3810 | 84.4141 | 935.1935 | 217.9903 |

Counts above are prediction instances across ten overlapping 1,200-case test draws, not 12,000 independent simulations. Within each extrapolation partition the training set is fixed; repeated appearances of a simulation receive the same deterministic fit/prediction. Per-instance whole-profile errors, maximum absolute errors, positive residuals, actual neighbor-envelope excursions, slope norms and conditions are saved. kNN stays in its neighbor envelope within 1e-8 V. Local linear may leave that envelope; that can be useful extrapolation and is not automatically physical invalidity. Numerical conditioning and residuals provide descriptive evidence, not a proven physical mechanism.

On D4, local linear beats kNN on about 55.9% of prediction instances, yet large tails raise its realization means. Its largest whole-profile error is 84.41%, with a maximum positive/absolute deviation of 935.19 V in the selected extreme example. All fits remain finite and the largest recorded augmented-design condition is about 217.99. Unconstrained slope extrapolation can magnify local approximation errors; the diagnostics show the tail behavior but do not establish a unique numerical or physical cause.

![D3 examples](figures/F10_D3_extrapolation_examples.png)

![D4 examples](figures/F10_D4_extrapolation_examples.png)

Examples use the case nearest median local error, greatest practical improvement, greatest degradation and greatest local error, selected over all ten realizations, with composite-key/realization tie breaks and duplicate merging. [Failure summary](../../../results/full_project/potential_v2_coverage_realizations/tables/extrapolation_failure_summary.csv), [selected example keys](../../../results/full_project/potential_v2_coverage_realizations/tables/extrapolation_example_keys.csv). These extreme illustrations do not estimate prevalence.

## Geometry, nearby support and interpretation

Exact nominal D5/D6 placements were recovered from the unchanged published builder and its master index only after its full train AND test memberships matched the HDF5 release for every realization. No replacement splits were used. The master index stores rounded original log inputs; geometric boundaries describe that definition, while predictions use full-precision HDF5 inputs. Canonical HDF5 geometry is empirical and only for realization 0. The builder provides all verified placements: D5 one 100 V×33 µTorr box, D6 five 40 V×17 µTorr boxes, spanning the full mdot/B dimensions. [Gap geometry with centers, widths, normalized volumes and counts](../../../results/full_project/potential_v2_coverage_realizations/tables/gap_geometry_summary.csv).

| partition | nearest_mean | distance_16_mean | mean_rho_nearest_error | mean_rho_nearest_improvement |
|---|---|---|---|---|
| D1 | 0.2191 | 0.4972 | 0.1062 | 0.1693 |
| D2h | 0.2645 | 0.5976 | 0.1345 | 0.1483 |
| D2q | 0.3155 | 0.7229 | 0.1314 | 0.1557 |
| D3 | 0.3733 | 0.6747 | 0.7913 | -0.1854 |
| D4 | 0.9754 | 1.1935 | 0.5288 | -0.2948 |
| D5 | 0.3589 | 0.6191 | 0.4410 | 0.3295 |
| D6 | 0.2791 | 0.5367 | 0.1888 | 0.0590 |

**Are differences consistent with nearby support?** The table reports each partition's average nearest and 16th-neighbor distances and average within-realization Spearman associations. Positive nearest/error association indicates larger errors accompanying weaker nearby support; positive nearest/improvement association indicates a larger local-linear advantage in those distance groups. Signs and magnitudes vary by partition and cannot identify a causal effect of distance alone. D5/D6 distance distributions are measured explicitly rather than inferred from the number of holes. [Per-realization coverage distances](../../../results/full_project/potential_v2_coverage_realizations/tables/coverage_distance_summary.csv), [input-only quartile groups](../../../results/full_project/potential_v2_coverage_realizations/tables/coverage_distance_quartiles.csv).

D5 has a larger average nearest distance than D6 (0.359 versus 0.279 standardized units); its nearest-distance/local-error association is also larger (mean within-realization Spearman ρ=0.441 versus 0.189). D4 has the weakest nearby support (nearest distance 0.975), with larger distance associated with larger local error (ρ=0.529) and a smaller paired local advantage (ρ=−0.295). D3 similarly combines a strong error/distance association (ρ=0.791) with declining local advantage at larger distances (ρ=−0.185), despite improving the overall mean. These associations support a coverage-related interpretation without proving causation.

**Does matched-neighbor analysis support the same conclusions?** Yes: the sign agrees in all seven conditions, with 10/10 wins in each condition except D4, which has 0/10 wins under either comparison. The matched analysis fixes k=16, input scaling, neighbors and weights, changing only local slope fitting. Practical results retain the independently selected k=6 kNN. Neither comparison was retuned for a partition.

## Historical exposure, dependence and limitations

| partition | development_mean_overlap_percent | any_prior_fitting_mean_overlap_percent | prior_heldout_mean_overlap_percent |
|---|---|---|---|
| D1 | 59.7750 | 98.8500 | 49.2583 |
| D2h | 0.0000 | 96.1667 | 100.0000 |
| D2q | 0.0000 | 96.1667 | 100.0000 |
| D3 | 0.0000 | 0.0000 | 0.0000 |
| D4 | 0.0000 | 0.0000 | 0.0000 |
| D5 | 58.4250 | 98.1917 | 49.4917 |
| D6 | 54.5833 | 98.6750 | 55.3250 |

Exposure percentages summarize overlaps identified from retained project records. The audit separates stage-one pilot fitting/validation, v1 tuning and other development roles, authorized final fitting, held-out evaluation and numerical integrity checks. The broad prior-fitting union can cover every core case because different earlier official fits legitimately used other partitions' test rows after the original freeze; that differs from adaptive selection on the original D5 test. All released simulations were previously read for numerical integrity, which is not itself model-selection exposure. No official test cases were removed from the main results and no authorized training rows were removed because of another split's test role.

| partition | mean_shared_test_rows | min_shared_test_rows | max_shared_test_rows |
|---|---|---|---|
| D1 | 121.8889 | 101 | 144 |
| D2h | 1200.0000 | 1200 | 1200 |
| D2q | 1200.0000 | 1200 | 1200 |
| D3 | 599.6444 | 568 | 632 |
| D4 | 600.8889 | 566 | 621 |
| D5 | 173.9778 | 0 | 841 |
| D6 | 161.1333 | 0 | 476 |

Realizations overlap each other and prior modeling. D2h/D2q always evaluate the same test identities; D3/D4 redraw from only 2,400 pool cases. D5/D6 overlaps depend on moving gap placements. Ten realization SDs are descriptive, not confidence intervals, and no independent-sample significance test was used. The v1 D6 pilot exposure (174 fitting/12 validation cases in D6 realization 0) remains disclosed; the new audit expands this accounting to every split. [Exposure counts/fractions](../../../results/full_project/potential_v2_coverage_realizations/tables/historical_exposure_audit.csv), [all within-partition overlap pairs](../../../results/full_project/potential_v2_coverage_realizations/tables/test_overlap_across_realizations.csv).

This remains one simulator/device setup, one time-averaged one-dimensional output and finite operating domains, without enforced physics constraints. The numerical results do not prove validity for arbitrary thrusters or input ranges. Correlations, gap differences and extrapolation-envelope excursions have multiple possible mechanisms; unsupported explanations are not asserted.

## Text for the existing IEEE report

Using the original frozen configurations, we compared four potential-profile surrogates across seven official coverage conditions and ten released realizations per condition. Local linear regression improved the realization-level mean error over tuned inverse-distance kNN in 60 of 70 partition–realization comparisons. Mean per-realization relative reductions were 82.8% on D5 and 66.1% on D6, and 38.2%/-91.1% on the low-pressure/high-field extrapolation conditions. The matched-k control separates slope fitting from neighborhood size. Reported SDs describe variation across overlapping official realizations, not confidence intervals or independent confirmations; historical exposure is audited explicitly.

## Suggested unified-figure caption

Frozen-configuration potential-profile performance across ordinary interpolation (D1), training-data scarcity (D2h/D2q), boundary extrapolation (D3/D4), and interior gaps (D5/D6). (a) Equal-weight mean of the ten realization-level mean relative L2 errors, with sample-SD error bars; labels show the plotted means. The main error axis uses a symmetric logarithmic scale, linear within ±0.5%, to retain the complete D5 mean−SD endpoint below zero; prediction errors themselves are nonnegative. (b) Mean of the per-realization relative error reductions of local linear regression versus tuned kNN (k=6) and matched kNN (k=16), with sample SD and individual realizations. Conditions are categorical; D5/D6 do not isolate a causal effect of gap count. Realizations overlap each other and prior modeling, so SD bars are descriptive, not confidence intervals.

## One-slide interpretation

- Keep the original frozen models: kNN k=6 versus local linear k=16/λ=1e-4, plus the k=16 averaging control.
- Across the released conditions, local linear wins 60/70 realization-level means; D5/D6 counts are 10/10 and 10/10.
- D3/D4 mean reductions: 38.2%/-91.1%; inspect the saved unfavorable and extreme examples.
- Error bars show realization SD, not independent-sample confidence. Exposed/overlapping cases and different gap locations limit interpretation.

## Reproduction and verification

From the project root: `.venv/bin/python -B run_coverage_realizations.py --all --resume`. Stages are `audit`, `freeze`, `evaluate`, `analyze`, `report`, `verify`. Matching completed evaluations are reused after hash checks; the original study is not rerun. New prediction/diagnostic bundles remain local and outside Git. [Artifact verification](../../../results/full_project/potential_v2_coverage_realizations/artifact_verification.json) checks all required identities, 202 positions, training-only scalers, direct metric spot checks, aggregate summaries, plot inputs and unchanged original artifacts. Detailed command/stdout/stderr and completion records are retained. The original benchmark/data revision is unchanged and no new packages are required.
