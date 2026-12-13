"""Exactly 280 primary and 70 matched evaluations, with verified v1 reuse."""
from __future__ import annotations

from .study import *
from src.full_project.models import Model
from src.full_project.experiments import error_artifacts
import pandas as pd
import traceback


def run_path(study, partition, realization, model):
    return study.root / "runs" / f"{partition}_r{realization:02d}_{model}"


def reuse_candidate(study, partition, realization, label, split, truth):
    if realization != 0 or partition not in ("D1", "D2h", "D2q", "D5", "D6"):
        return None, "No matching historical realization-0 evaluation"
    registry = pd.read_csv(study.original / "tables/official_full_training.csv")
    matches = registry[(registry.partition == partition) & (registry.model == label)]
    if len(matches) != 1:
        return None, "No matching full-training primary/control row in v1"
    row = matches.iloc[0]
    cfg = CONFIGS[label]
    if json.loads(row.config_json) != cfg:
        return None, "Historical hyperparameters differ"
    original = read_json(study.original / "frozen_protocol.json")
    keys = decode(original["composite_key_table"])
    old_split = original["final_splits_key_table_indices"][f"{partition}_full"]
    if [keys[i] for i in old_split["fit"]] != split["train"] or [keys[i] for i in old_split["test"]] != split["test"]:
        return None, "Historical training/test key order differs"
    if file_hash(ROOT / "src/full_project/models.py") != original["source_files"]["src/full_project/models.py"]:
        return None, "Historical model implementation differs"
    directory = study.original / "runs" / row.run_id
    if not (directory / "status.json").is_file():
        return None, "Historical prediction bundle is unavailable"
    status = read_json(directory / "status.json")
    if status.get("status") != "complete" or status["definition"]["config"] != cfg:
        return None, "Historical completion/config verification failed"
    for name, expected in status["artifact_hashes"].items():
        path = directory / name
        if not path.is_file() or file_hash(path) != expected:
            return None, f"Historical artifact unavailable or changed: {name}; preserve and recompute here"
    with np.load(directory / "predictions.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["run_ids"], [key.run_id for key in split["test"]])
        np.testing.assert_array_equal(a["source_datasets"], [key.source_dataset for key in split["test"]])
        np.testing.assert_array_equal(a["fields"], ["potential"])
        pred = a["predictions"][:, 0]
    error = study.metrics.relative_l2(pred[:, None, :], truth[:, None, :])[:, 0] * 100
    np.testing.assert_allclose(error.mean(), row.mean_error_percent, rtol=1e-12, atol=1e-11)
    info = {}
    if cfg["model"] in ("M2", "M3"):
        with np.load(directory / "local_diagnostics.npz", allow_pickle=False) as a:
            info = {name: a[name] for name in a.files}
        np.testing.assert_array_equal(info["training_run_ids"], [key.run_id for key in split["train"]])
        np.testing.assert_array_equal(info["training_source_datasets"], [key.source_dataset for key in split["train"]])
    return {"predictions": pred, "diagnostics": info, "original_run_id": row.run_id,
        "historical_mean_percent": float(row.mean_error_percent), "original_status_sha256": file_hash(directory / "status.json")}, "Exact membership, source/scaler definition, settings, provenance, saved hashes and metric verified"


def evaluate_one(study, partition, realization, label):
    protocol = study.check_protocol()
    split = study.manifest(partition, realization)
    config = CONFIGS[label]
    directory = run_path(study, partition, realization, label)
    directory.mkdir(parents=True, exist_ok=True)
    split_hash = digest({role: encode(keys) for role, keys in split.items()})
    definition = {"partition": partition, "realization": realization, "model": label, "configuration": config,
        "configuration_hash": digest(config), "split_hash": split_hash, "source_implementation_hash": study.numerical_source_hash(),
        "protocol_sha256": file_hash(study.root / "extension_protocol.json")}
    status_path = directory / "status.json"
    if status_path.exists():
        old = read_json(status_path)
        if old["status"] == "complete":
            assert old["definition"] == definition
            for name, expected in old["artifact_hashes"].items():
                assert file_hash(directory / name) == expected, f"Corrupt completed extension artifact: {directory / name}"
            return read_json(directory / "summary.json")
        save_json(directory / f"prior_status_{time.time_ns()}.json", old)
    start = time.perf_counter()
    save_json(status_path, {"status": "running", "definition": definition, "at": now()})
    try:
        x, y, _ = study.arrays(split["train"])
        q, truth, electric = study.arrays(split["test"])
        z = study.data()["z"]
        prep_start = time.perf_counter()
        model = Model(x, y, config)
        prep_seconds = time.perf_counter() - prep_start
        reused, reuse_reason = reuse_candidate(study, partition, realization, label, split, truth)
        predict_start = time.perf_counter()
        if reused is not None:
            pred, info = reused["predictions"], reused["diagnostics"]
            positions = [0, len(q) // 2, len(q) - 1]
            checked = model.predict(q[positions])[0]
            np.testing.assert_allclose(checked, pred[positions], rtol=1e-10, atol=1e-8)
            origin = "reused_v1"
        else:
            pred, info = model.predict(q, diagnostics=config["model"] in ("M2", "M3"), effective=config["model"] in ("M2", "M3"))
            origin = "executed_extension"
        prediction_seconds = time.perf_counter() - predict_start
        assert pred.shape == (1200, 202) and np.isfinite(pred).all()
        if config["model"] == "M2":
            assert np.all(pred >= info["envelope_min"] - 1e-8) and np.all(pred <= info["envelope_max"] + 1e-8)
        summary, columns = error_artifacts(study, pred, truth, z, info, electric)
        columns["max_abs_error_V"] = np.abs(pred - truth).max(axis=1)
        if "envelope_min" in info:
            columns["leaves_neighbor_envelope"] = ((columns["above_neighbor_envelope_V"] > 1e-8) | (columns["below_neighbor_envelope_V"] > 1e-8)).astype(int)
        metadata = {"partition": partition, "realization": realization, "model": label, "estimator_family": config["model"],
            "coverage_type": COVERAGE[partition], "status": "complete", "origin": origin, "n_fit": len(x), "n_test": len(q),
            "configuration_json": canonical(config), "configuration_hash": digest(config), "split_hash": split_hash,
            "source_implementation_hash": definition["source_implementation_hash"], "prediction_path": str((directory / "predictions.npz").relative_to(ROOT)),
            "metric_path": str((directory / "summary.json").relative_to(ROOT)), "per_run_path": str((directory / "per_run.csv").relative_to(ROOT)),
            "preparation_seconds": prep_seconds, "prediction_or_reuse_check_seconds": prediction_seconds,
            "reuse_decision": reuse_reason, "original_run_id": reused["original_run_id"] if reused else None}
        summary.update(metadata)
        summary["maximum_absolute_error_V"] = float(columns["max_abs_error_V"].max())
        np.savez_compressed(directory / "predictions.npz", predictions=pred[:, None, :],
            source_datasets=np.array([key.source_dataset for key in split["test"]]), run_ids=np.array([key.run_id for key in split["test"]]),
            partition=np.array(partition), realization=np.array(realization), model=np.array(label), fields=np.array(["potential"]),
            z=z, target_units=np.array("V"), configuration_json=np.array(canonical(config)), scaler_mean=model.mean, scaler_population_std=model.scale,
            training_source_datasets=np.array([key.source_dataset for key in split["train"]]), training_run_ids=np.array([key.run_id for key in split["train"]]))
        if info:
            info["training_source_datasets"] = np.array([key.source_dataset for key in split["train"]])
            info["training_run_ids"] = np.array([key.run_id for key in split["train"]])
            np.savez_compressed(directory / "local_diagnostics.npz", **info)
        save_table(directory / "per_run.csv", [{"partition": partition, "realization": realization, "model": label,
            **key.as_dict(), **{name: float(value[i]) for name, value in columns.items()}} for i, key in enumerate(split["test"])])
        save_json(directory / "summary.json", summary)
        with np.load(directory / "predictions.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["predictions"][:, 0], pred)
            checked_errors = study.metrics.relative_l2(a["predictions"], truth[:, None, :])[:, 0] * 100
            np.testing.assert_allclose(checked_errors.mean(), summary["mean_error_percent"], rtol=1e-14)
        artifacts = ["predictions.npz", "per_run.csv", "summary.json"] + (["local_diagnostics.npz"] if info else [])
        save_json(status_path, {"status": "complete", "definition": definition, "origin": origin, "at": now(), "wall_seconds": time.perf_counter() - start,
            "artifact_hashes": {name: file_hash(directory / name) for name in artifacts}, "output_paths": [str((directory / name).relative_to(ROOT)) for name in artifacts]})
        study.log("evaluation_complete", partition=partition, realization=realization, model=label, origin=origin, seconds=time.perf_counter() - start)
        return summary
    except Exception:
        failure = {"status": "failed", "definition": definition, "at": now(), "traceback": traceback.format_exc(), "wall_seconds": time.perf_counter() - start}
        save_json(status_path, failure)
        study.log("evaluation_failed", **definition, traceback=failure["traceback"])
        return {"partition": partition, "realization": realization, "model": label, "status": "failed", "failure_count": 1,
            "n_fit": len(split["train"]), "n_test": len(split["test"]), "failure_record": str(status_path.relative_to(ROOT))}


def evaluate(study):
    study.check_protocol()
    study.data()
    results = []
    for realization in range(10):
        for partition in PARTITIONS:
            for label in CONFIGS:
                result = evaluate_one(study, partition, realization, label)
                # Keep exact masks/grid bounds in per-run summary; compact main table uses scalar metrics.
                row = {key: value for key, value in result.items() if key not in ("acceleration_mask", "acceleration_bounds_mm", "window_bounds_mm", "config", "zero_variance_columns", "direct_metric_audit_rows")}
                results.append(row)
            save_table(study.root / "tables/per_realization_results.csv", results)
        print(f"Official realization {realization}: {len(results)}/350 evaluations recorded", flush=True)
    completed = [row for row in results if row["status"] == "complete"]
    counts = {"at": now(), "required_evaluations": 350, "recorded_evaluations": len(results), "completed": len(completed),
        "executed": sum(row["origin"] == "executed_extension" for row in completed), "reused_v1": sum(row["origin"] == "reused_v1" for row in completed),
        "failed": len(results) - len(completed), "new_hyperparameter_search": False,
        "counts_meaning": "executed counts full new prediction batches; reused includes explicit preparation/three-query spot checks and metrics recomputed from saved predictions"}
    save_json(study.root / "evaluation_completion.json", counts)
    print(canonical(counts), flush=True)
