"""Bounded development search, deduplicated ablations and frozen final fits."""
from __future__ import annotations

from .common import *
from .design import build_development_splits
from .models import Model, mathematical_checks
import traceback


def configurations():
    return ([{"model": "M0"}]
        + [{"model": "M1", "alpha": alpha} for alpha in BASE_CONFIG["M1_alpha"]]
        + [{"model": "M2", "k": k, "weighting": "inverse"} for k in BASE_CONFIG["M2_k"]]
        + [{"model": "M3", "k": k, "lambda": ridge, "weighting": "inverse"}
           for k in BASE_CONFIG["M3_k"] for ridge in BASE_CONFIG["M3_lambda"]])


def arrays_for(data, keys):
    indices = np.array([data["index"][k] for k in keys], dtype=np.int64)
    return data["x"][indices], data["y"][indices], indices


def error_artifacts(study, prediction, truth, z, info, electric=None):
    metrics = study.metrics
    errors = metrics.relative_l2(prediction[:, None, :], truth[:, None, :])[:, 0] * 100
    official = metrics.score(prediction[:, None, :], truth[:, None, :], fields=["potential"], percent=True)
    np.testing.assert_allclose(errors.mean(), official["per_field"]["potential"], rtol=1e-14)
    for i in sorted({0, len(truth) // 2, len(truth) - 1}):
        direct = 100 * np.linalg.norm(prediction[i] - truth[i]) / max(np.linalg.norm(truth[i]), metrics.NORM_FLOOR)
        np.testing.assert_allclose(errors[i], direct, rtol=1e-12, atol=1e-12)
    window = (z >= .020) & (z <= .030)
    assert window.sum() >= 2
    residual = prediction - truth
    regional_error = metrics.relative_l2(prediction[:, None, window], truth[:, None, window])[:, 0] * 100
    up_pred = np.maximum(np.diff(prediction[:, window], axis=1), 0).sum(axis=1)
    up_true = np.maximum(np.diff(truth[:, window], axis=1), 0).sum(axis=1)
    positive = np.maximum(0., residual[:, window].max(axis=1))
    columns = {"relative_l2_percent": errors, "mae_V": np.abs(residual).mean(axis=1),
               "O_plus_V": positive, "window_mae_V": np.abs(residual[:, window]).mean(axis=1),
               "window_relative_l2_percent": regional_error, "upward_prediction_V": up_pred, "upward_truth_V": up_true,
               "excess_upward_V": np.maximum(0, up_pred - up_true)}
    for threshold in (10, 20, 50):
        columns[f"O_plus_gt_{threshold}V"] = (positive > threshold).astype(int)
    for key in ("nearest_distance", "kth_distance", "rank", "condition", "slope_norm", "negative_weight_mass", "effective_weight_sum"):
        if key in info:
            columns[key] = info[key]
    if "envelope_min" in info:
        columns["above_neighbor_envelope_V"] = np.maximum(0, (prediction - info["envelope_max"]).max(axis=1))
        columns["below_neighbor_envelope_V"] = np.maximum(0, (info["envelope_min"] - prediction).max(axis=1))
    summary = {"n": len(truth), "mean_error_percent": float(errors.mean()), "median_error_percent": float(np.median(errors)),
               "p95_error_percent": float(np.percentile(errors, 95)), "per_case_std_percent": float(errors.std(ddof=1)),
               "max_error_percent": float(errors.max()), "nonfinite_predictions": int((~np.isfinite(prediction)).sum()), "failure_count": 0,
               "mae_V": float(columns["mae_V"].mean()), "window_mae_V": float(columns["window_mae_V"].mean()),
               "window_relative_l2_percent": float(regional_error.mean()), "O_plus_mean_V": float(positive.mean()),
               "O_plus_p95_V": float(np.percentile(positive, 95)), "excess_upward_mean_V": float(columns["excess_upward_V"].mean()),
               "excess_upward_p95_V": float(np.percentile(columns["excess_upward_V"], 95)),
               "excess_upward_gt_1e-8V_count": int((columns["excess_upward_V"] > 1e-8).sum()),
               "window_bounds_mm": [float(z[window].min() * 1000), float(z[window].max() * 1000)], "window_grid_count": int(window.sum()),
               "direct_metric_audit_rows": sorted({0, len(truth) // 2, len(truth) - 1}), "direct_metric_audit_passed": True}
    for threshold in (10, 20, 50):
        summary[f"O_plus_gt_{threshold}V_count"] = int((positive > threshold).sum())
    if electric is not None:
        mask = metrics.acceleration_region_mask(electric)
        assert mask.any()
        columns["acceleration_relative_l2_percent"] = metrics.relative_l2(prediction[:, None, mask], truth[:, None, mask])[:, 0] * 100
        summary["acceleration_mean_error_percent"] = float(columns["acceleration_relative_l2_percent"].mean())
        summary["acceleration_mask"] = mask.astype(int).tolist()
        summary["acceleration_bounds_mm"] = [float(z[mask].min() * 1000), float(z[mask].max() * 1000)]
        summary["acceleration_grid_count"] = int(mask.sum())
        summary["acceleration_rule"] = "unchanged official metrics.acceleration_region_mask on this evaluation batch's true E profiles"
    return summary, columns


def run_evaluation(study, fitting_keys, query_keys, config, phase, effective=False, fit_token=None):
    split_hash = digest({"fit": encode(fitting_keys), "query": encode(query_keys)})
    payload = {"config": config, "split_hash": split_hash, "numerical_source_hash": study.numerical_source_hash(),
               "data_provenance_hash": digest(read_json(study.root / "audit.json")["data_checksums"]), "phase": phase, "effective_weights": effective}
    run_id = digest(payload)[:24]
    directory = study.root / "runs" / run_id
    directory.mkdir(exist_ok=True)
    status_path = directory / "status.json"
    if status_path.exists():
        status = read_json(status_path)
        if status.get("status") == "complete":
            assert status["definition"] == payload
            for name, value in status["artifact_hashes"].items():
                assert file_hash(directory / name) == value, f"Corrupt completed artifact: {directory / name}"
            return run_id, read_json(directory / "summary.json"), True
        save_json(directory / f"prior_failure_{time.time_ns()}.json", status)
    started = time.perf_counter()
    save_json(status_path, {"status": "running", "definition": payload, "at": now()})
    try:
        data = study.data(phase)
        assert not set(fitting_keys) & set(query_keys)
        x, y, _ = arrays_for(data, fitting_keys)
        q, truth, indices = arrays_for(data, query_keys)
        last = getattr(study, "_last_final_fit", None)
        if phase == "final" and fit_token is not None and last is not None and last[0] == fit_token:
            _, model, prep_seconds = last
        else:
            preparation = time.perf_counter()
            model = Model(x, y, config)
            prep_seconds = time.perf_counter() - preparation
            if phase == "final" and fit_token is not None:
                study._last_final_fit = (fit_token, model, prep_seconds)
        prepared = None
        search_reused = False
        if phase == "development" and config["model"] in ("M2", "M3"):
            cache_key = split_hash
            if cache_key not in study._neighbors:
                study._neighbors[cache_key] = model.lookup(q, k=min(192, len(x)))
            else:
                search_reused = True
            prepared = study._neighbors[cache_key]
        prediction_start = time.perf_counter()
        prediction, info = model.predict(q, prepared=prepared, diagnostics=config["model"] in ("M2", "M3"), effective=effective)
        prediction_seconds = time.perf_counter() - prediction_start
        if config["model"] == "M2":
            assert np.all(prediction >= info["envelope_min"] - 1e-8) and np.all(prediction <= info["envelope_max"] + 1e-8)
        electric = data["e"][indices] if data["e"] is not None else None
        summary, columns = error_artifacts(study, prediction, truth, data["z"], info, electric)
        summary.update(config=config, run_id=run_id, fitting_count=len(fitting_keys), preparation_seconds=prep_seconds,
                       prediction_seconds=prediction_seconds, development_neighbor_lookup_reused=search_reused,
                       retained_model_bytes=model.retained_bytes(), zero_variance_columns=model.zero_variance)
        np.savez_compressed(directory / "predictions.npz", predictions=prediction[:, None, :],
            source_datasets=np.array([k.source_dataset for k in query_keys]), run_ids=np.array([k.run_id for k in query_keys]),
            fields=np.array(["potential"]), z=data["z"], units=np.array("V"), config_json=np.array(canonical(config)),
            split_hash=np.array(split_hash))
        if info:
            np.savez_compressed(directory / "local_diagnostics.npz", **info,
                training_source_datasets=np.array([k.source_dataset for k in fitting_keys]), training_run_ids=np.array([k.run_id for k in fitting_keys]))
        rows = [{**key.as_dict(), **{name: float(value[i]) for name, value in columns.items()}} for i, key in enumerate(query_keys)]
        save_table(directory / "per_run.csv", rows)
        save_json(directory / "summary.json", summary)
        # Completion requires a saved-array roundtrip and saved-metric agreement.
        with np.load(directory / "predictions.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["predictions"][:, 0], prediction)
            np.testing.assert_array_equal(a["run_ids"], [k.run_id for k in query_keys])
        summary_path = directory / "summary.json"
        artifacts = ["predictions.npz", "per_run.csv", "summary.json"] + (["local_diagnostics.npz"] if info else [])
        status = {"status": "complete", "definition": payload, "at": now(), "wall_seconds": time.perf_counter() - started,
                  "artifact_hashes": {name: file_hash(directory / name) for name in artifacts},
                  "output_paths": [str((directory / name).relative_to(ROOT)) for name in artifacts]}
        save_json(status_path, status)
        study.log("evaluation_complete", run_id=run_id, config=config, split_hash=split_hash, seconds=status["wall_seconds"], phase=phase)
        return run_id, summary, False
    except Exception:
        failure = {"status": "failed", "definition": payload, "at": now(), "traceback": traceback.format_exc(), "wall_seconds": time.perf_counter() - started}
        save_json(status_path, failure)
        study.log("evaluation_failed", run_id=run_id, traceback=failure["traceback"])
        raise


def evaluation_row(study, name, split, config, experiment, **tags):
    run_id, summary, reused = run_evaluation(study, decode(split["fit"]), decode(split["query"]), config, "development")
    return {"experiment": experiment, "split_name": name, "seed": split["seed"], "geometry": split["geometry"],
        "budget": split["budget"], "model": config["model"], "config_json": canonical(config), "run_id": run_id, "reused": reused,
        "mean_error_percent": summary["mean_error_percent"], "median_error_percent": summary["median_error_percent"],
        "p95_error_percent": summary["p95_error_percent"], "window_mae_V": summary["window_mae_V"],
        "O_plus_p95_V": summary["O_plus_p95_V"], "excess_upward_p95_V": summary["excess_upward_p95_V"],
        "nearest_distance_mean": float(np.mean(np.load(study.root / "runs" / run_id / "local_diagnostics.npz")["nearest_distance"])) if config["model"] in ("M2", "M3") else None,
        **tags}


def develop(study):
    checks = mathematical_checks()
    save_json(study.root / "mathematical_checks.json", checks)
    design = build_development_splits(study)
    data = study.data("development")
    timing_split = design["splits"][f"random_42_{design['budgets'][0]}"]
    x, y, _ = arrays_for(data, decode(timing_split["fit"]))
    q, _, _ = arrays_for(data, decode(timing_split["query"]))
    timing = {}
    for cfg in ({"model": "M2", "k": 32}, {"model": "M3", "k": 32, "lambda": .001}):
        model = Model(x, y, cfg)
        start = time.perf_counter()
        model.predict(q)
        timing[cfg["model"]] = time.perf_counter() - start
    estimate = timing["M3"] * (144 + 150) + timing["M2"] * 200
    save_json(study.root / "development_timing_check.json", {"scope": "development only, 200 queries", "observed_seconds": timing,
        "rough_prediction_compute_seconds": estimate, "excludes": "I/O, compression, global fits, final diagnostics, reporting; not a duration guarantee"})
    print(f"Development-only timing: {timing}; rough development prediction workload {estimate:.1f}s, excluding I/O and other stages", flush=True)
    main_splits = {name: split for name, split in design["splits"].items() if name.startswith(("random_", "gap_"))}
    rows = []
    for i, cfg in enumerate(configurations()):
        for name, split in main_splits.items():
            rows.append(evaluation_row(study, name, split, cfg, "tuning"))
        print(f"Development candidate {i + 1}/30 complete: {cfg}", flush=True)
    save_table(study.root / "tables/selection_conditions.csv", rows)
    selection_rows, selected = [], {}
    for cfg in configurations():
        matches = [row for row in rows if row["config_json"] == canonical(cfg)]
        gap = [row["mean_error_percent"] for row in matches if row["geometry"] == "gap"]
        random = [row["mean_error_percent"] for row in matches if row["geometry"] == "random"]
        assert len(gap) == len(random) == 6
        selection_rows.append({"model": cfg["model"], "config_json": canonical(cfg), "gap_selection_mean_percent": float(np.mean(gap)),
                               "random_descriptive_mean_percent": float(np.mean(random)), "gap_conditions": 6, "random_conditions": 6})
    for method in ("M0", "M1", "M2", "M3"):
        candidates = [row for row in selection_rows if row["model"] == method]
        minimum = min(row["gap_selection_mean_percent"] for row in candidates)
        tied = [row for row in candidates if abs(row["gap_selection_mean_percent"] - minimum) <= BASE_CONFIG["tie_tolerance_percentage_points"]]
        def tie_key(row):
            cfg = json.loads(row["config_json"])
            return (cfg.get("k", 0), -cfg.get("lambda", cfg.get("alpha", 0.)))
        winner = min(tied, key=tie_key)
        selected[method] = json.loads(winner["config_json"])
    save_table(study.root / "tables/selected_candidates.csv", selection_rows)
    save_json(study.root / "selected_configs.json", {"selected": selected, "selection_rule": BASE_CONFIG["selection"],
        "tie_tolerance_percentage_points": BASE_CONFIG["tie_tolerance_percentage_points"], "not_unbiased_test_estimates": True})
    # Controlled support removal: exact same queries, budgets and saved priority.
    support_rows = []
    for seed in (42, 43, 44):
        for budget in design["budgets"]:
            for support in ("nearby", "base", "expanded", "larger"):
                name = f"gap_{seed}_{budget}" if support == "base" else f"support_{support}_{seed}_{budget}"
                split = design["splits"][name]
                for cfg in selected.values():
                    support_rows.append(evaluation_row(study, name, split, cfg, "support_removal", support=support))
    save_table(study.root / "tables/support_removal.csv", support_rows)
    # Focused ablations use all six random/base-gap realizations, large budget.
    ablations = []
    large_splits = {name: split for name, split in main_splits.items() if split["budget"] == design["budgets"][-1]}
    k_star, lambda_star = selected["M3"]["k"], selected["M3"]["lambda"]
    for name, split in large_splits.items():
        for cfg in ({"model": "M2", "k": k_star, "weighting": "inverse"}, selected["M3"]):
            ablations.append(evaluation_row(study, name, split, cfg, "ablations", ablation="matched_neighbors", value=str(k_star)))
        for k in (8, 16, 32, 64, 128):
            for method in ("M2", "M3"):
                cfg = {"model": method, "k": k, "weighting": "inverse", **({"lambda": lambda_star} if method == "M3" else {})}
                ablations.append(evaluation_row(study, name, split, cfg, "ablations", ablation="neighborhood", value=str(k)))
        for ridge in (0., 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.):
            cfg = {"model": "M3", "k": k_star, "lambda": ridge, "weighting": "inverse"}
            ablations.append(evaluation_row(study, name, split, cfg, "ablations", ablation="regularization", value=str(ridge)))
        for method in ("M2", "M3"):
            for weighting in ("inverse", "uniform"):
                cfg = {"model": method, "k": k_star, "weighting": weighting, **({"lambda": lambda_star} if method == "M3" else {})}
                ablations.append(evaluation_row(study, name, split, cfg, "ablations", ablation="weighting", value=weighting))
    save_table(study.root / "tables/ablations.csv", ablations)
    all_rows = rows + support_rows + ablations
    stats = {"completed_at": now(), "selected": selected, "development_conditions": 12,
             "candidate_counts": {"M0": 1, "M1": 5, "M2": 12, "M3": 12},
             "tuning_requested_evaluations": len(rows), "support_requested_evaluations": len(support_rows),
             "ablation_requested_evaluations": len(ablations), "unique_completed_runs": len({r["run_id"] for r in all_rows}),
             "deduplicated_references": len(all_rows) - len({r["run_id"] for r in all_rows}), "actual_budgets": design["budgets"]}
    stats["unique_compute_wall_seconds"] = sum(read_json(study.root / "runs" / rid / "status.json")["wall_seconds"] for rid in {r["run_id"] for r in all_rows})
    save_json(study.root / "development_complete.json", stats)
    print(f"Development complete: selected {selected}; {stats['unique_completed_runs']} unique runs", flush=True)


def final(study):
    protocol = study.check_freeze()
    data = study.data("final")
    key_table = decode(protocol["composite_key_table"])
    full_rows, repeat_rows, registry = [], [], []
    for number, declared in enumerate(protocol["final_runs"]):
        split = protocol["final_splits_key_table_indices"][declared["split_id"]]
        fitting = [key_table[i] for i in split["fit"]]
        for evaluate in declared["evaluate"]:
            queries = [key_table[i] for i in split[evaluate]]
            config = declared["config"]
            effective = split["budget_label"] == "official_full" and config["model"] in ("M2", "M3")
            rid, summary, reused = run_evaluation(study, fitting, queries, config, "final", effective=effective,
                fit_token=f"{declared['split_id']}:{declared['model']}")
            row = {"partition": split["partition"], "model": declared["model"], "fitting_budget": split["budget_label"],
                   "seed": split["seed"], "evaluation": evaluate, "fitting_count": len(fitting), "validation_count": len(split["validation"]),
                   "query_count": len(queries), "config_json": canonical(config), "run_id": rid,
                   "mean_error_percent": summary["mean_error_percent"], "median_error_percent": summary["median_error_percent"],
                   "p95_error_percent": summary["p95_error_percent"], "per_case_std_percent": summary["per_case_std_percent"],
                   "max_error_percent": summary["max_error_percent"], "mae_V": summary["mae_V"],
                   "acceleration_mean_error_percent": summary["acceleration_mean_error_percent"],
                   "preparation_seconds": summary["preparation_seconds"], "retained_model_bytes": summary["retained_model_bytes"],
                   "nonfinite_predictions": summary["nonfinite_predictions"], "failure_count": summary["failure_count"], "reused_identical_result": reused}
            (full_rows if split["budget_label"] == "official_full" else repeat_rows).append(row)
            registry.append({**row, "split_id": declared["split_id"], "prediction_path": str((study.root / "runs" / rid / "predictions.npz").relative_to(ROOT)),
                             "per_run_path": str((study.root / "runs" / rid / "per_run.csv").relative_to(ROOT)), "split_hash": read_json(study.root / "runs" / rid / "status.json")["definition"]["split_hash"]})
        if number % 10 == 0:
            save_table(study.root / "tables/final_run_registry.csv", registry)
            print(f"Frozen final fit {number + 1}/{len(protocol['final_runs'])}: {declared['split_id']} {declared['model']}", flush=True)
    assert len([r for r in full_rows if r["model"] != "M2_matched"]) == 20
    assert len(repeat_rows) == 240
    save_table(study.root / "tables/official_full_training.csv", full_rows)
    save_table(study.root / "tables/repeated_fits.csv", repeat_rows)
    save_table(study.root / "tables/final_run_registry.csv", registry)
    save_json(study.root / "final_complete.json", {"at": now(), "frozen_protocol_sha256": file_hash(study.root / "frozen_protocol.json"),
        "full_training_main_fits": 20, "repeated_actual_model_fits": 120, "repeated_evaluation_rows": 240,
        "matched_control_rows": 3, "all_declared_fit_combinations": len(protocol["final_runs"]), "selected": protocol["selected"]})
    print("Frozen final phase complete: 20 main full-training fits, 120 repeated fits, three matched controls", flush=True)
