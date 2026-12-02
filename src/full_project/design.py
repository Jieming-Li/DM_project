"""Fresh audit, input-only protected designs and predeclared final-phase freeze."""
from __future__ import annotations

from .common import *


def audit(study):
    print(f"DM_PROJECT_ROOT = {ROOT}", flush=True)
    provenance = read_json(ROOT / "results/stage1/benchmark_provenance.json")
    for rel, expected in provenance["official_file_sha256"].items():
        assert file_hash(BENCHMARK / rel) == expected, f"Official source changed: {rel}"
    assert provenance["commit"] == "30d45b23b4fc444b95490a7d161d0f102da212e7"
    code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BENCHMARK, text=True).strip()
    assert code_commit == provenance["commit"]
    checksums = read_json(ROOT / "results/stage1/download_checksums.json")
    verified = []
    for item in checksums:
        p = inside(ROOT / item["path"])
        algorithm, expected = item["checksum"].split(":")
        assert p.stat().st_size == item["bytes"] and file_hash(p, algorithm) == expected
        if p.suffix == ".h5":
            with h5py.File(p, "r") as f:
                assert len(f) > 0
        verified.append({**item, "fresh_verification": True})
    m = manifests()
    assert all(k.source_dataset == CORE for parts in m.values() for keys in parts.values() for k in keys)
    expected_counts = {"D1": 9600, "D2h": 4800, "D2q": 2400, "D5": 10668, "D6": 10622}
    for part in PARTITIONS:
        assert len(m[part]["train"]) == expected_counts[part] and len(m[part]["test"]) == 1200
    assert set(m["D2q"]["train"]) < set(m["D2h"]["train"]) < set(m["D1"]["train"])
    assert set(m["D1"]["test"]) == set(m["D2h"]["test"]) == set(m["D2q"]["test"])
    pool = protected_pool(m)
    groups = {f"{p}_{s}": set(keys) for p, parts in m.items() for s, keys in parts.items()}
    overlaps = [{"left": left, "right": right, "overlap": len(a & b)} for left, a in groups.items() for right, b in groups.items()]
    save_table(study.root / "tables/cross_partition_overlap.csv", overlaps)
    with (ROOT / "results/stage1/pilot_split.csv").open(newline="") as f:
        old_rows = list(csv.DictReader(f))
    old = {role: {RunKey(r["source_dataset"], int(r["run_id"])) for r in old_rows if r["split"] == split}
           for role, split in (("pilot_fitting", "train"), ("pilot_validation", "validation"))}
    old["five_field_mean_fitting"] = set(m["D1"]["train"])
    old["five_field_mean_evaluation"] = set(m["D1"]["test"])
    exposures = [{"historical_role": role, "partition": p, "overlap_test_keys": len(keys & set(m[p]["test"])),
                  "role_count": len(keys)} for role, keys in old.items() for p in PARTITIONS]
    save_table(study.root / "tables/historical_exposure.csv", exposures)
    d6_fit = len(old["pilot_fitting"] & set(m["D6"]["test"]))
    d6_val = len(old["pilot_validation"] & set(m["D6"]["test"]))
    exposure_note = (f"D6 is a secondary exploratory extension: stage-one pilot used {d6_fit} D6 test rows in fitting and {d6_val} in validation. "
        "The new exclusion does not erase that historical exposure. D5 had zero pilot fitting/validation overlap; no known adaptive D5 proposed-model evaluation occurred. "
        "The five-field D1 mean fitted some other-partition test rows incidentally; those counts are separately recorded, not described as adaptive D5 local-model selection. "
        "All selected test labels were previously accessed for stage-one numerical integrity checks; that differs from proposed-model tuning/evaluation.")
    # Existing scores are audited as historical evidence without recomputing on test labels.
    official = official_module("score")
    pred = official.load_predictions(ROOT / "results/stage1/d1_mean_predictions.npz", [k.run_id for k in m["D1"]["test"]])
    assert np.isfinite(pred).all()
    with np.load(ROOT / "results/stage1/d1_training_mean.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(pred, np.broadcast_to(a["mean_profiles"], pred.shape))
    command = read_json(ROOT / "results/stage1/d1_scorer_command.json")
    assert command["exit_status"] == 0 and "35.907%" in command["stdout"]
    score = read_json(ROOT / "results/stage1/d1_mean_score.json")["whole_profile"]
    assert abs(score["field_avg"] - 35.907) < .0005
    snapshot = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / "results/stage1").iterdir()) if p.is_file()}
    snapshot["reports/stage1_summary.md"] = file_hash(ROOT / "reports/stage1_summary.md")
    save_json(study.root / "stage1_preservation.json", snapshot)
    # Metadata and geometry only: do not read new final-test potential values.
    xs, keys, grid = [], [], None
    with h5py.File(source_path(CORE), "r") as f:
        lower, upper = np.array(f.attrs["bounds_lower"]), np.array(f.attrs["bounds_upper"])
        np.testing.assert_allclose(lower, [200., 3e-6, 0., .85], rtol=1e-14, atol=0.)
        np.testing.assert_allclose(upper, [500., 7e-6, 1e-4, 1.15], rtol=1e-14, atol=0.)
        for i in range(12000):
            key = RunKey(CORE, i)
            g = f[key.group]
            x = np.array([g.attrs[v] for v in INPUTS], dtype=float)
            z = g["z"][:]
            assert np.isfinite(x).all() and g["potential"].shape == (202,)
            assert str(g.attrs["retcode"]) == "success"
            assert z.shape == (202,) and np.isfinite(z).all() and np.all(np.diff(z) > 0)
            if grid is None:
                grid = z
            else:
                np.testing.assert_array_equal(z, grid)
            xs.append(x)
            keys.append(key)
    x = np.array(xs)
    assert np.all(x >= lower) and np.all(x <= upper)
    np.savez(study.root / "bundles/input_metadata.npz", inputs=x, run_ids=np.arange(12000), source_dataset=np.array(CORE), z=grid, lower=lower, upper=upper)
    save_table(study.root / "tables/partition_sizes.csv", [{"partition": p, "n_train": len(m[p]["train"]), "n_test": len(m[p]["test"]),
        "purpose": {"D1": "interpolation", "D2h": "half-density interpolation", "D2q": "quarter-density interpolation", "D5": "one missing interior region", "D6": "five missing interior regions"}[p],
        "qualification": "historical pilot exposure; secondary exploratory" if p == "D6" else "D1 five-field mean baseline previously evaluated" if p in ("D1", "D2h", "D2q") else "primary; no known adaptive proposed-model test use"} for p in PARTITIONS])
    record = {"passed": True, "root": str(ROOT), "at": now(), "benchmark": provenance, "data_checksums": verified,
        "pool_count": len(pool), "pool_definition": "D1_train intersection D5_train intersection D6_train; excludes union of all five test sets; no D2 scarcity intersection",
        "input_order": list(INPUTS), "input_units": ["V", "kg/s", "Torr", "dimensionless"], "target_units": "V", "grid_shape": [202],
        "lower_bounds": lower.tolist(), "upper_bounds": upper.tolist(), "metadata_checked_runs": 12000,
        "historical_exposure": exposures, "exposure_qualification": exposure_note,
        "historical_baseline_percent": score, "historical_baseline_recomputed": False,
        "prior_experiment_records_found": [str(p.relative_to(ROOT)) for p in sorted((ROOT / "results").glob("*/stage1_run.json"))],
        "historical_pilot_arrays_available": (ROOT / "results/stage1/pilot_predictions.npz").is_file(),
        "git_project_root": subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, text=True).strip(),
        "git_metadata": subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT, text=True).strip()}
    assert Path(record["git_project_root"]).resolve() == ROOT
    assert Path(record["git_metadata"]).resolve().is_relative_to(ROOT)
    save_json(study.root / "audit.json", record)
    save_json(study.root / "environment.json", environment())
    save_json(study.root / "protected_pool.json", encode(pool))
    print(f"Audit passed: P has {len(pool)} keys; D6 historical fitting/validation exposure = {d6_fit}/{d6_val}", flush=True)


def build_development_splits(study):
    path = study.root / "development_splits.json"
    if path.exists():
        return read_json(path)
    pool = protected_pool()
    with np.load(study.root / "bundles/input_metadata.npz", allow_pickle=False) as a:
        coordinates = (a["inputs"][[k.run_id for k in pool]] - a["lower"]) / (a["upper"] - a["lower"])
    centers = {seed: np.random.default_rng(seed).uniform(.3, .7, size=(1000, 4)) for seed in (42, 43, 44)}
    accepted, attempts = None, []
    for minimum, small, large in ((400, 2400, 4800), (300, 2400, 4800), (300, 2000, 4000), (300, 1600, 3200)):
        boxes = {}
        for seed, candidates in centers.items():
            for index, center in enumerate(candidates):
                distances = np.max(np.abs(coordinates - center), axis=1)
                h = float(np.sort(distances)[minimum - 1])
                inside_count = int(np.sum(distances <= h))
                outside_count = int(np.sum(distances > h + .05))
                valid = bool(np.all(center - h - .05 > 0) and np.all(center + h + .05 < 1) and outside_count >= large)
                duplicate = any(np.array_equal(center, b["center"]) and h == b["half_width"] for b in boxes.values())
                attempts.append({"seed": seed, "minimum_inside": minimum, "large_budget": large, "candidate_index": index,
                                 **{f"center_{j}": float(center[j]) for j in range(4)}, "half_width": h,
                                 "inside_count": inside_count, "outside_expanded_count": outside_count, "accepted": valid and not duplicate})
                if valid and not duplicate:
                    boxes[seed] = {"center": center.tolist(), "half_width": h, "inside_count": inside_count,
                        "outside_expanded_count": outside_count, "candidate_index": index, "minimum_inside": minimum}
                    break
            if seed not in boxes:
                break
        if len(boxes) == 3:
            accepted, budgets = boxes, [small, large]
            break
    save_table(study.root / "tables/geometry_candidates.csv", attempts)
    np.savez(study.root / "bundles/candidate_centers.npz", **{f"seed_{seed}": value for seed, value in centers.items()})
    if accepted is None:
        raise RuntimeError("No feasible interior 4-D gap under the specified fallback ladder")
    result = {"pool": encode(pool), "budgets": budgets, "boxes": {str(k): v for k, v in accepted.items()}, "splits": {}, "priority_orders": {}}
    sizes = []
    for seed in (42, 43, 44):
        random_order = np.random.default_rng(seed).permutation(len(pool))
        validation = sorted(pool[i] for i in random_order[:200])
        remainder = [pool[i] for i in random_order[200:]]
        for n in budgets:
            result["splits"][f"random_{seed}_{n}"] = {"fit": encode(sorted(remainder[:n])), "query": encode(validation), "seed": seed, "geometry": "random", "budget": n}
        box = accepted[seed]
        d = np.max(np.abs(coordinates - box["center"]), axis=1)
        eligible_query = np.flatnonzero(d <= box["half_width"])
        chosen = np.random.default_rng(seed).choice(eligible_query, size=200, replace=False)
        queries = sorted(pool[i] for i in chosen)
        query_set = set(queries)
        candidates = [key for key in pool if key not in query_set]
        priority = [candidates[i] for i in np.random.default_rng(seed).permutation(len(candidates))]
        result["priority_orders"][str(seed)] = encode(priority)
        lookup = {key: i for i, key in enumerate(pool)}
        for support, expansion in (("nearby", None), ("base", 0.), ("expanded", .025), ("larger", .05)):
            eligible = priority if expansion is None else [key for key in priority if d[lookup[key]] > box["half_width"] + expansion]
            assert len(eligible) >= budgets[-1]
            for n in budgets:
                fitting = sorted(eligible[:n])
                key = f"gap_{seed}_{n}" if support == "base" else f"support_{support}_{seed}_{n}"
                result["splits"][key] = {"fit": encode(fitting), "query": encode(queries), "seed": seed, "geometry": "gap", "support": support, "budget": n}
                sizes.append({"seed": seed, "support": support, "fit_count": n, "query_count": 200, "base_box_count": box["inside_count"],
                    "other_withheld_in_base_box": box["inside_count"] - 200, "half_width": box["half_width"], "expansion": 0. if expansion is None else expansion,
                    "fit_key_hash": digest(encode(fitting)), "query_key_hash": digest(encode(queries))})
        for n in budgets:
            sizes.append({"seed": seed, "support": "random", "fit_count": n, "query_count": 200})
    for split in result["splits"].values():
        fit, query = set(decode(split["fit"])), set(decode(split["query"]))
        assert not fit & query and fit | query <= set(pool)
        assert len(fit) == split["budget"] and len(query) == 200
    for seed in (42, 43, 44):
        for prefix in ("random", "gap", "support_nearby", "support_expanded", "support_larger"):
            a, b = (set(decode(result["splits"][f"{prefix}_{seed}_{n}"]["fit"])) for n in budgets)
            assert a < b
    save_json(path, result)
    save_table(study.root / "tables/development_sizes.csv", sizes)
    return result


def freeze(study):
    if (study.root / "frozen_protocol.json").exists():
        study.check_freeze()
        print("Existing frozen protocol verified; unchanged", flush=True)
        return
    assert (study.root / "development_complete.json").exists()
    selected = read_json(study.root / "selected_configs.json")
    audit_record = read_json(study.root / "audit.json")
    m = manifests()
    final_splits = {}
    for part, parts in m.items():
        final_splits[f"{part}_full"] = {"fit": [k.run_id for k in parts["train"]], "validation": [], "test": [k.run_id for k in parts["test"]], "partition": part, "budget_label": "official_full", "seed": None}
        if part in ("D1", "D5", "D6"):
            ordered = sorted(parts["train"])
            for seed in BASE_CONFIG["repeated_seeds"]:
                permutation = np.random.default_rng(seed).permutation(len(ordered))
                validation = sorted(ordered[i] for i in permutation[:200])
                priority = [ordered[i] for i in permutation[200:]]
                for n in BASE_CONFIG["repeated_budgets"]:
                    fit = sorted(priority[:n])
                    assert not set(fit) & set(validation) and set(fit) | set(validation) <= set(parts["train"])
                    final_splits[f"{part}_{seed}_{n}"] = {"fit": [k.run_id for k in fit], "validation": [k.run_id for k in validation],
                        "test": [k.run_id for k in parts["test"]], "partition": part, "budget_label": str(n), "seed": seed}
    # Source is explicit in each key-table row; indices are not assumed global run IDs.
    key_table = encode([RunKey(CORE, i) for i in range(12000)])
    final_runs = []
    for name, split in final_splits.items():
        for model, cfg in selected["selected"].items():
            final_runs.append({"split_id": name, "model": model, "config": cfg,
                               "evaluate": ["test"] + (["validation"] if split["validation"] else [])})
        if split["budget_label"] == "official_full" and split["partition"] in ("D1", "D5", "D6"):
            cfg = {"model": "M2", "k": selected["selected"]["M3"]["k"], "weighting": "inverse"}
            final_runs.append({"split_id": name, "model": "M2_matched", "config": cfg, "evaluate": ["test"],
                               "reuse_tuned_M2": cfg == selected["selected"]["M2"]})
    protocol = {"study_id": study.id, "frozen_at": now(), "source_files": study.source_manifest(),
        "numerical_source_hash": study.numerical_source_hash(), "study_config_hash": digest(study.config),
        "benchmark": audit_record["benchmark"], "data_checksums": audit_record["data_checksums"],
        "selected": selected["selected"], "selection_rule": BASE_CONFIG["selection"],
        "normalized_losses": {"M1": "mean_i ||a+B*x_i-y_i||^2 + alpha||B||^2", "M3": "sum_i normalized_inverse_distance_weight_i ||a+B*(x_i-q)-y_i||^2 + lambda||B||^2; intercept unpenalized"},
        "composite_key_table": key_table, "final_splits_key_table_indices": final_splits, "final_runs": final_runs,
        "development_splits_sha256": file_hash(study.root / "development_splits.json"),
        "primary_contrast": "D5 full-training mean(e_M2 - e_M3), percentage points, positive favors M3",
        "bootstrap": {"procedure": "scipy.stats.bootstrap paired BCa over run differences", "resamples": 2000, "seed": BASE_CONFIG["bootstrap_seed"], "confidence": .95,
                      "scope": "conditional on the fitted models and released cases; not training-subset, hardware or arbitrary-future uncertainty"},
        "metric": {"api": "official metrics.relative_l2 and score(fields=['potential'])", "denominator_floor": float(study.metrics.NORM_FLOOR), "percent": True},
        "diagnostic_window_mm": [20, 30], "thresholds_V": [10, 20, 50],
        "diagnostic_definitions": "positive residual, window MAE/L2, upward variation/excess, actual pointwise neighbor envelope excursions; descriptive not physical validity tests",
        "distance_groups": BASE_CONFIG["distance_groups"],
        "paired_tie_tolerance_pp": 1e-10,
        "timing": {"warmups": 2, "measured_calls": 10, "method_order": "forward/reverse alternating each round", "scope": "same full test batch, transforms + real search + weights + solve + output; excludes scoring/I/O", "threads": 1},
        "examples": "within each partition: nearest M3 median error; max M2-M3; min M2-M3; max M3 O_plus; break ties by composite key; merge duplicates",
        "prior_exposure": audit_record["exposure_qualification"], "historical_exposure_table": audit_record["historical_exposure"],
        "no_retuning_after_freeze": True}
    path = study.root / "frozen_protocol.json"
    save_json(path, protocol)
    (study.root / "frozen_protocol.sha256").write_text(file_hash(path) + "\n")
    study.log("protocol_frozen", sha256=file_hash(path), final_fit_combinations=140, matched_controls=3)
    print("Protocol frozen before any new final-test target loading; proceeding with the entire declared batch", flush=True)
