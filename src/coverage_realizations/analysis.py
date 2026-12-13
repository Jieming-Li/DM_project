"""Equal-realization summaries, paired diagnostics and saved-output verification."""
from __future__ import annotations

from .study import *
from .evaluate import run_path
import pandas as pd
from scipy.stats import spearmanr


def load_per_run(study, partition, realization, model):
    return pd.read_csv(run_path(study, partition, realization, model) / "per_run.csv")


def load_prediction(study, partition, realization, model):
    with np.load(run_path(study, partition, realization, model) / "predictions.npz", allow_pickle=False) as a:
        return a["predictions"][:, 0]


def paired(study, partition, realization, comparator):
    a = load_per_run(study, partition, realization, comparator)
    b = load_per_run(study, partition, realization, "M3")
    np.testing.assert_array_equal(a[["source_dataset", "run_id"]].to_numpy(), b[["source_dataset", "run_id"]].to_numpy())
    return a, b, a.relative_l2_percent.to_numpy() - b.relative_l2_percent.to_numpy()


def descriptive_rho(x, y):
    return float(spearmanr(x, y).statistic) if np.unique(x).size > 1 and np.unique(y).size > 1 else 0.


def analyze(study):
    study.check_protocol()
    results = pd.read_csv(study.root / "tables/per_realization_results.csv")
    complete = results[results.status == "complete"].copy()
    pairs, distances, quartiles, failures, examples = [], [], [], [], []
    for partition in PARTITIONS:
        for realization in range(10):
            group = complete[(complete.partition == partition) & (complete.realization == realization)].set_index("model")
            if not all(model in group.index for model in CONFIGS):
                continue
            practical_a, b, practical_delta = paired(study, partition, realization, "M2")
            for comparator in ("M2", "M2_matched"):
                a, local, delta = paired(study, partition, realization, comparator)
                mean_a, mean_b = a.relative_l2_percent.mean(), local.relative_l2_percent.mean()
                pairs.append({"partition": partition, "realization": realization, "comparison": "tuned_k6" if comparator == "M2" else "matched_k16",
                    "comparator_model": comparator, "n_fit": int(group.loc["M3", "n_fit"]), "n_test": len(delta),
                    "knn_mean_error_percent": mean_a, "local_mean_error_percent": mean_b,
                    "absolute_improvement_pp": float(delta.mean()), "relative_reduction_percent": float(100 * (mean_a - mean_b) / mean_a),
                    "casewise_win_fraction": float((delta > 0).mean()), "casewise_tie_fraction": float((delta == 0).mean()),
                    "casewise_loss_fraction": float((delta < 0).mean()), "local_lower_realization_mean": bool(mean_b < mean_a)})
            local_dirs = {model: run_path(study, partition, realization, model) for model in ("M2", "M3", "M2_matched")}
            with np.load(local_dirs["M3"] / "local_diagnostics.npz", allow_pickle=False) as a, np.load(local_dirs["M2_matched"] / "local_diagnostics.npz", allow_pickle=False) as c:
                np.testing.assert_array_equal(a["neighbor_indices"], c["neighbor_indices"])
                np.testing.assert_array_equal(a["neighbor_distances"], c["neighbor_distances"])
                np.testing.assert_array_equal(a["training_run_ids"], c["training_run_ids"])
                np.testing.assert_array_equal(a["training_source_datasets"], c["training_source_datasets"])
                with np.load(local_dirs["M2"] / "local_diagnostics.npz", allow_pickle=False) as d:
                    np.testing.assert_array_equal(d["neighbor_indices"], a["neighbor_indices"][:, :6])
                    np.testing.assert_array_equal(d["neighbor_distances"], a["neighbor_distances"][:, :6])
            for model in ("M2", "M3", "M2_matched"):
                frame = load_per_run(study, partition, realization, model)
                distances.append({"partition": partition, "realization": realization, "model": model, "n_test": len(frame),
                    "k": CONFIGS[model]["k"], "nearest_mean": frame.nearest_distance.mean(), "nearest_median": frame.nearest_distance.median(),
                    "nearest_p95": frame.nearest_distance.quantile(.95), "kth_mean": frame.kth_distance.mean(), "kth_median": frame.kth_distance.median(),
                    "distance_to_16th_mean": frame.kth_distance.mean() if CONFIGS[model]["k"] == 16 else None,
                    "rho_nearest_vs_error": descriptive_rho(frame.nearest_distance, frame.relative_l2_percent),
                    "rho_kth_vs_error": descriptive_rho(frame.kth_distance, frame.relative_l2_percent),
                    "rho_nearest_vs_practical_paired_improvement": descriptive_rho(frame.nearest_distance, practical_delta),
                    "mean_error_percent": frame.relative_l2_percent.mean(), "association_only": True})
                if partition in ("D3", "D4"):
                    failures.append({"partition": partition, "realization": realization, "model": model, "prediction_instances": len(frame),
                        "mean_error_percent": frame.relative_l2_percent.mean(), "median_error_percent": frame.relative_l2_percent.median(),
                        "p95_error_percent": frame.relative_l2_percent.quantile(.95), "max_error_percent": frame.relative_l2_percent.max(),
                        "maximum_absolute_error_V": frame.max_abs_error_V.max(), "O_plus_window_mean_V": frame.O_plus_V.mean(), "O_plus_window_p95_V": frame.O_plus_V.quantile(.95),
                        "O_plus_gt_50V_count": int((frame.O_plus_V > 50).sum()), "leaves_neighbor_envelope_count": int(frame.leaves_neighbor_envelope.sum()),
                        "max_above_neighbor_envelope_V": frame.above_neighbor_envelope_V.max(), "max_below_neighbor_envelope_V": frame.below_neighbor_envelope_V.max(),
                        "slope_norm_median": frame.slope_norm.median(), "slope_norm_max": frame.slope_norm.max(),
                        "condition_median": frame.condition.median(), "condition_max": frame.condition.max(),
                        "rank_below_5_count": int((frame["rank"] < 5).sum()) if model == "M3" else None,
                        "nonfinite_predictions": int(group.loc[model, "nonfinite_predictions"]), "interpretation": "descriptive deviations; not physical-invalidity counts"})
            d = b.nearest_distance.to_numpy()
            boundaries = np.quantile(d, [.25, .5, .75], method="linear")
            bins = np.searchsorted(boundaries, d, side="right")
            _, _, matched_delta = paired(study, partition, realization, "M2_matched")
            for bin_id in range(4):
                selected = bins == bin_id
                quartiles.append({"partition": partition, "realization": realization, "quartile": bin_id + 1, "n": int(selected.sum()),
                    "nearest_mean": float(d[selected].mean()), "local_mean_error_percent": float(b.relative_l2_percent.to_numpy()[selected].mean()),
                    "tuned_knn_mean_error_percent": float(practical_a.relative_l2_percent.to_numpy()[selected].mean()),
                    "practical_improvement_pp": float(practical_delta[selected].mean()), "matched_improvement_pp": float(matched_delta[selected].mean()),
                    "input_only_boundaries": canonical(boundaries.tolist())})
    save_table(study.root / "tables/per_realization_paired_comparisons.csv", pairs)
    save_table(study.root / "tables/coverage_distance_summary.csv", distances)
    save_table(study.root / "tables/coverage_distance_quartiles.csv", quartiles)
    save_table(study.root / "tables/extrapolation_failure_summary.csv", failures)
    summary_rows = []
    for (partition, model), group in complete.groupby(["partition", "model"], sort=False):
        summary_rows.append({"partition": partition, "coverage_type": COVERAGE[partition], "model": model, "realizations_completed": len(group),
            "mean_relative_l2_percent": group.mean_error_percent.mean(), "sample_sd_relative_l2_percent": group.mean_error_percent.std(ddof=1),
            "min_realization_mean_percent": group.mean_error_percent.min(), "max_realization_mean_percent": group.mean_error_percent.max(),
            "average_training_count": group.n_fit.mean(), "min_training_count": int(group.n_fit.min()), "max_training_count": int(group.n_fit.max()),
            "test_count_per_realization": int(group.n_test.iloc[0]), "nonfinite_prediction_count": int(group.nonfinite_predictions.sum()),
            "failure_count": int(group.failure_count.sum()), "aggregation_unit": "official realization-level mean, equal weights; SD is descriptive not CI"})
    save_table(study.root / "tables/partition_mean_std.csv", summary_rows)
    pair_frame = pd.DataFrame(pairs)
    reduction_rows = []
    for (partition, comparison), group in pair_frame.groupby(["partition", "comparison"], sort=False):
        reduction_rows.append({"partition": partition, "comparison": comparison, "n_realizations": len(group),
            "mean_improvement_pp": group.absolute_improvement_pp.mean(), "sample_sd_improvement_pp": group.absolute_improvement_pp.std(ddof=1),
            "mean_per_realization_relative_reduction_percent": group.relative_reduction_percent.mean(),
            "sample_sd_per_realization_relative_reduction_percent": group.relative_reduction_percent.std(ddof=1),
            "min_relative_reduction_percent": group.relative_reduction_percent.min(), "max_relative_reduction_percent": group.relative_reduction_percent.max(),
            "relative_reduction_from_aggregated_means_percent": 100 * (group.knn_mean_error_percent.mean() - group.local_mean_error_percent.mean()) / group.knn_mean_error_percent.mean(),
            "local_lower_mean_realizations": int(group.local_lower_realization_mean.sum()), "mean_casewise_win_fraction": group.casewise_win_fraction.mean(),
            "average_training_count": group.n_fit.mean(), "min_training_count": int(group.n_fit.min()), "max_training_count": int(group.n_fit.max()),
            "no_independent_realization_significance_test": True})
    reductions = pd.DataFrame(reduction_rows)
    save_table(study.root / "tables/partition_improvement_summary.csv", reductions[reductions.comparison == "tuned_k6"])
    save_table(study.root / "tables/matched_neighbor_summary.csv", reductions[reductions.comparison == "matched_k16"])
    save_table(study.root / "tables/D5_D6_realization_comparison.csv", pair_frame[pair_frame.partition.isin(["D5", "D6"])])
    # Example selection is made from all released extrapolation instances.
    for partition in ("D3", "D4"):
        frames = []
        for realization in range(10):
            a, b, delta = paired(study, partition, realization, "M2")
            frame = b.copy()
            frame["realization"] = realization
            frame["practical_improvement_pp"] = delta
            frame["knn_error_percent"] = a.relative_l2_percent.to_numpy()
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
        median = frame.relative_l2_percent.median()
        rules = {"nearest_median_local_error": np.abs(frame.relative_l2_percent.to_numpy() - median),
            "largest_improvement": -frame.practical_improvement_pp.to_numpy(), "largest_degradation": frame.practical_improvement_pp.to_numpy(),
            "largest_local_error": -frame.relative_l2_percent.to_numpy()}
        selected = {}
        for rule, values in rules.items():
            i = min(range(len(frame)), key=lambda j: (values[j], frame.source_dataset.iloc[j], int(frame.run_id.iloc[j]), int(frame.realization.iloc[j])))
            selected.setdefault(i, []).append(rule)
        for i, chosen_rules in selected.items():
            row = frame.iloc[i]
            examples.append({"partition": partition, "realization": int(row.realization), "source_dataset": row.source_dataset, "run_id": int(row.run_id),
                "selection_rules": ";".join(chosen_rules), "local_error_percent": row.relative_l2_percent, "knn_error_percent": row.knn_error_percent,
                "practical_improvement_pp": row.practical_improvement_pp, "O_plus_V": row.O_plus_V,
                "selection_population": "12000 prediction instances from overlapping released test draws; not 12000 independent simulations"})
    save_table(study.root / "tables/extrapolation_example_keys.csv", examples)
    save_json(study.root / "analysis_completion.json", {"at": now(), "pair_rows": len(pairs), "model_partition_summary_rows": len(summary_rows),
        "all_realizations_equal_weight": True, "sample_sd_ddof": 1, "significance_tests": "none: overlapping realizations are not independent samples"})
    print("Analyzed all model/realization means, practical/matched improvements, distance associations and extrapolation failures", flush=True)


def verify(study):
    protocol = study.check_protocol()
    results = pd.read_csv(study.root / "tables/per_realization_results.csv")
    expected = {(p, r, m) for p in PARTITIONS for r in range(10) for m in CONFIGS}
    actual = set(zip(results.partition, results.realization.astype(int), results.model))
    assert len(results) == 350 and actual == expected
    comparisons0 = []
    checked, failures = 0, []
    for _, row in results.iterrows():
        p, r, m = row.partition, int(row.realization), row.model
        directory = run_path(study, p, r, m)
        status = read_json(directory / "status.json")
        if status["status"] != "complete":
            failures.append({"partition": p, "realization": r, "model": m, "status": status["status"]})
            continue
        assert status["definition"]["configuration"] == CONFIGS[m]
        split = study.manifest(p, r)
        assert status["definition"]["split_hash"] == digest({role: encode(keys) for role, keys in split.items()})
        for name, value in status["artifact_hashes"].items():
            assert file_hash(directory / name) == value
        x, _, _ = study.arrays(split["train"])
        _, truth, electric = study.arrays(split["test"])
        with np.load(directory / "predictions.npz", allow_pickle=False) as a:
            assert a["predictions"].shape == (1200, 1, 202) and np.isfinite(a["predictions"]).all()
            np.testing.assert_array_equal(a["run_ids"], [k.run_id for k in split["test"]])
            np.testing.assert_array_equal(a["source_datasets"], [k.source_dataset for k in split["test"]])
            np.testing.assert_array_equal(a["training_run_ids"], [k.run_id for k in split["train"]])
            np.testing.assert_allclose(a["scaler_mean"], x.mean(axis=0), rtol=0, atol=0)
            std = x.std(axis=0, ddof=0)
            np.testing.assert_allclose(a["scaler_population_std"], np.where(std == 0, 1., std), rtol=0, atol=0)
            errors = study.metrics.relative_l2(a["predictions"], truth[:, None, :])[:, 0] * 100
            frame = pd.read_csv(directory / "per_run.csv")
            np.testing.assert_allclose(errors, frame.relative_l2_percent, rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(errors.mean(), row.mean_error_percent, rtol=1e-12, atol=1e-11)
            for i in (0, 600, 1199):
                direct = 100 * np.linalg.norm(a["predictions"][i, 0] - truth[i]) / max(np.linalg.norm(truth[i]), study.metrics.NORM_FLOOR)
                np.testing.assert_allclose(direct, errors[i], rtol=1e-12, atol=1e-11)
        if r == 0 and p in ("D1", "D2h", "D2q", "D5", "D6"):
            old = pd.read_csv(study.original / "tables/official_full_training.csv")
            previous = old[(old.partition == p) & (old.model == m)]
            if len(previous):
                difference = row.mean_error_percent - float(previous.mean_error_percent.iloc[0])
                assert abs(difference) <= 1e-10
                comparisons0.append({"partition": p, "realization": 0, "model": m, "historical_mean_percent": previous.mean_error_percent.iloc[0],
                    "extension_mean_percent": row.mean_error_percent, "difference_pp": difference, "origin": row.origin})
        checked += 1
    save_table(study.root / "tables/realization0_historical_agreement.csv", comparisons0)
    summaries = pd.read_csv(study.root / "tables/partition_mean_std.csv")
    for _, row in summaries.iterrows():
        group = results[(results.partition == row.partition) & (results.model == row.model) & (results.status == "complete")]
        np.testing.assert_allclose(group.mean_error_percent.mean(), row.mean_relative_l2_percent, rtol=1e-13)
        np.testing.assert_allclose(group.mean_error_percent.std(ddof=1), row.sample_sd_relative_l2_percent, rtol=1e-12, atol=1e-12)
    pairs = pd.read_csv(study.root / "tables/per_realization_paired_comparisons.csv")
    for _, row in pairs.iterrows():
        comparator = "M2" if row.comparison == "tuned_k6" else "M2_matched"
        a, b, delta = paired(study, row.partition, int(row.realization), comparator)
        np.testing.assert_allclose(delta.mean(), row.absolute_improvement_pp, rtol=1e-12, atol=1e-11)
        np.testing.assert_allclose(100 * delta.mean() / a.relative_l2_percent.mean(), row.relative_reduction_percent, rtol=1e-12, atol=1e-11)
    for relative, expected_hash in read_json(study.root / "original_artifact_snapshot.json").items():
        assert file_hash(ROOT / relative) == expected_hash, f"Original artifact modified: {relative}"
    for relative, expected_hash in read_json(study.original / "frozen_protocol.json")["benchmark"]["official_file_sha256"].items():
        assert file_hash(BENCHMARK / relative) == expected_hash
    tables = {str(p.relative_to(study.root)): {"bytes": p.stat().st_size, "sha256": file_hash(p)} for p in sorted((study.root / "tables").iterdir()) if p.is_file()}
    save_json(study.root / "artifact_verification.json", {"at": now(), "passed": not failures and checked == 350, "required_records_present": len(results) == 350,
        "verified_completed_evaluations": checked, "failed_evaluations": failures, "realization0_matches": len(comparisons0),
        "all_202_positions_verified": True, "scalers_training_only_verified": True, "independent_metric_spot_checks": True,
        "per_case_and_aggregate_metrics_recomputed": True, "all_original_artifacts_unchanged": True, "official_source_unchanged": True,
        "frozen_protocol_sha256": file_hash(study.root / "extension_protocol.json"), "tables": tables})
    print(f"Verification: {checked}/350 complete evaluations, {len(comparisons0)} historical agreements, {len(failures)} failures; original artifacts unchanged", flush=True)
