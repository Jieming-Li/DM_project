"""Read released row tables, preserve history, audit exposure, recover verified geometry."""
from __future__ import annotations

from .study import *
import csv
import importlib.util
import subprocess
import pandas as pd


def snapshot_originals():
    paths = [ROOT / "results/stage1", ROOT / "results/full_project" / ORIGINAL_ID,
             ROOT / "reports/stage1_summary.md", ROOT / "reports/full_project" / ORIGINAL_ID,
             ROOT / "src/full_project", ROOT / "run_stage1.py", ROOT / "run_full_project.py"]
    files = []
    for path in paths:
        files.extend([path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()])
    files += [p for p in (ROOT / "src").glob("*.py")]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(set(files))}


def audit_exposure(study, memberships):
    with (ROOT / "results/stage1/pilot_split.csv").open(newline="") as f:
        pilot = list(csv.DictReader(f))
    roles = {
        "stage1_pilot_fitting": {RunKey(r["source_dataset"], int(r["run_id"])) for r in pilot if r["split"] == "train"},
        "stage1_pilot_validation": {RunKey(r["source_dataset"], int(r["run_id"])) for r in pilot if r["split"] == "validation"}}
    dev = read_json(study.original / "development_splits.json")["splits"]
    selection_names = set(pd.read_csv(study.original / "tables/selection_conditions.csv").split_name)
    roles["v1_hyperparameter_fitting"] = set().union(*(set(decode(dev[n]["fit"])) for n in selection_names))
    roles["v1_hyperparameter_validation"] = set().union(*(set(decode(dev[n]["query"])) for n in selection_names))
    roles["v1_other_development_fitting"] = set().union(*(set(decode(s["fit"])) for s in dev.values()))
    roles["v1_other_development_queries"] = set().union(*(set(decode(s["query"])) for s in dev.values()))
    old = read_json(study.original / "frozen_protocol.json")
    table = decode(old["composite_key_table"])
    splits = old["final_splits_key_table_indices"].values()
    roles["v1_authorized_final_fitting"] = {table[i] for s in splits for i in s["fit"]}
    roles["v1_official_heldout_evaluation"] = {table[i] for s in splits for i in s["test"]}
    roles["v1_postselection_internal_validation"] = {table[i] for s in splits for i in s["validation"]}
    roles["stage1_mean_fitting"] = set(memberships[("D1", 0)]["train"])
    roles["stage1_mean_heldout_evaluation"] = set(memberships[("D1", 0)]["test"])
    roles["prior_development_or_selection_union"] = set().union(*(keys for name, keys in roles.items() if name.startswith(("stage1_pilot", "v1_hyperparameter", "v1_other_development"))))
    fitting_names = [n for n in roles if "fitting" in n] + ["prior_development_or_selection_union", "v1_postselection_internal_validation"]
    roles["prior_fitting_or_selection_union"] = set().union(*(roles[n] for n in fitting_names))
    roles["prior_heldout_evaluation_union"] = roles["v1_official_heldout_evaluation"] | roles["v1_postselection_internal_validation"] | roles["stage1_mean_heldout_evaluation"]
    roles["prior_numerical_integrity_checking"] = {RunKey(source, rid) for source, count in zip(SOURCES, (12000, 2400, 2400)) for rid in range(count)}
    rows = []
    for (partition, realization), split in memberships.items():
        test = set(split["test"])
        for role, keys in roles.items():
            count = len(test & keys)
            rows.append({"partition": partition, "realization": realization, "historical_role": role,
                "role_unique_key_count": len(keys), "test_count": len(test), "overlap_count": count, "overlap_fraction": count / len(test),
                "qualification": "categories overlap; union counts are not sums; integrity scope is separate from fitting/selection"})
    assert len(roles["stage1_pilot_fitting"] & set(memberships[("D6", 0)]["test"])) == 174
    assert len(roles["stage1_pilot_validation"] & set(memberships[("D6", 0)]["test"])) == 12
    save_table(study.root / "tables/historical_exposure_audit.csv", rows)
    save_json(study.root / "historical_role_keys.json", {role: encode(sorted(keys)) for role, keys in roles.items()})
    overlaps = []
    for partition in PARTITIONS:
        for a in range(10):
            for b in range(10):
                x, y = (set(memberships[(partition, r)]["test"]) for r in (a, b))
                overlaps.append({"partition": partition, "realization_a": a, "realization_b": b, "overlap_count": len(x & y),
                    "fraction_of_a": len(x & y) / len(x), "jaccard": len(x & y) / len(x | y)})
    save_table(study.root / "tables/test_overlap_across_realizations.csv", overlaps)


def audit(study):
    print("DM_PROJECT_ROOT =", ROOT, flush=True)
    original_protocol = read_json(study.original / "frozen_protocol.json")
    assert file_hash(study.original / "frozen_protocol.json") == (study.original / "frozen_protocol.sha256").read_text().strip()
    assert original_protocol["selected"] == {name: CONFIGS[name] for name in ("M0", "M1", "M2", "M3")}
    assert original_protocol["benchmark"]["commit"] == "30d45b23b4fc444b95490a7d161d0f102da212e7"
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BENCHMARK, text=True).strip() == original_protocol["benchmark"]["commit"]
    for relative, expected in original_protocol["benchmark"]["official_file_sha256"].items():
        assert file_hash(BENCHMARK / relative) == expected
    original_numeric = digest({n: file_hash(ROOT / "src/full_project" / n) for n in ("common.py", "models.py", "design.py", "experiments.py")})
    assert original_numeric == original_protocol["numerical_source_hash"]
    save_json(study.root / "original_artifact_snapshot.json", snapshot_originals())
    provenance = original_protocol["data_checksums"]
    for item in provenance:
        path = inside(ROOT / item["path"])
        algorithm, expected = item["checksum"].split(":")
        assert path.stat().st_size == item["bytes"] and file_hash(path, algorithm) == expected
        if path.suffix == ".h5":
            with h5py.File(path, "r") as f:
                assert len(f) > 0
    available, inputs, grid = {}, {}, None
    source_metadata = {}
    for source, count in zip(SOURCES, (12000, 2400, 2400)):
        with h5py.File(source_path(source), "r") as f:
            groups = sorted(name for name in f if name.startswith("run_"))
            assert len(groups) == count
            available[source] = {int(name[4:]) for name in groups}
            assert available[source] == set(range(count)), "Zero-based direct run IDs must resolve exactly"
            source_metadata[source] = {"run_count": count, "generator": str(f.attrs["generator"]),
                "bounds_lower": np.asarray(f.attrs["bounds_lower"]).tolist(), "bounds_upper": np.asarray(f.attrs["bounds_upper"]).tolist()}
            for name in groups:
                group = f[name]
                key = RunKey(source, int(name[4:]))
                x = np.array([group.attrs[n] for n in INPUTS], dtype=float)
                assert x.shape == (4,) and np.isfinite(x).all()
                assert group["potential"].shape == group["E"].shape == (202,)
                assert str(group.attrs["retcode"]) == "success"
                z = group["z"][:]
                assert z.shape == (202,) and np.isfinite(z).all() and np.all(np.diff(z) > 0)
                if grid is None:
                    grid = z
                else:
                    np.testing.assert_array_equal(z, grid)
                inputs[key] = x
    np.testing.assert_allclose(source_metadata[CORE]["bounds_lower"], [200., 3e-6, 0., .85], rtol=1e-14, atol=0.)
    np.testing.assert_allclose(source_metadata[CORE]["bounds_upper"], [500., 7e-6, 1e-4, 1.15], rtol=1e-14, atol=0.)
    all_keys = sorted(inputs)
    np.savez(study.root / "bundles/input_metadata.npz", source_datasets=np.array([k.source_dataset for k in all_keys]), run_ids=np.array([k.run_id for k in all_keys]),
             inputs=np.stack([inputs[k] for k in all_keys]), z=grid)
    with h5py.File(DATA / "partitions_manifest.h5", "r") as f:
        g = f["realization_splits"]
        expected_columns = {"partition", "realization", "run_id", "source_dataset", "split"}
        assert set(g.keys()) == expected_columns
        columns = {name: g[name].asstr()[:] if name in ("partition", "source_dataset", "split") else g[name][:] for name in expected_columns}
        assert {len(v) for v in columns.values()} == {693169}
        assert set(columns["realization"].tolist()) == set(range(10))
        assert set(columns["partition"].tolist()) == set(PARTITIONS)
        assert set(columns["split"].tolist()) == {"train", "test"}
        canonical_columns = {name: f["canonical_partitions"][name].asstr()[:] if name != "run_id" else f["canonical_partitions"][name][:] for name in ("partition", "run_id", "source_dataset", "split")}
        metadata = {part: {name: value.item() if isinstance(value, np.generic) else value for name, value in f["canonical_partition_meta"][part].attrs.items()} for part in PARTITIONS}
        root_metadata = {name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in f.attrs.items()}
    save_json(study.root / "released_manifest_metadata.json", {"root": root_metadata, "canonical_partitions": metadata})
    memberships, registry, audit_rows, geometry = {}, [], [], []
    counts0 = dict(zip(PARTITIONS, (9600, 4800, 2400, 10800, 12000, 10668, 10622)))
    # The builder is a read-only independent check and geometry recovery tool.
    # Evaluation memberships are always selected from the released HDF5 table.
    path = BENCHMARK / "benchmark/build_partition_manifests.py"
    spec = importlib.util.spec_from_file_location("htsb_released_builder", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    master = builder.load_master_index()
    source_codes = np.array([SOURCES.index(s) for s in columns["source_dataset"]], dtype=np.int8)
    np.savez_compressed(study.root / "manifests/official_membership.npz", partition_names=np.array(PARTITIONS), source_names=np.array(SOURCES),
        partition_code=np.array([PARTITIONS.index(s) for s in columns["partition"]], dtype=np.int8), realization=columns["realization"].astype(np.int8),
        source_code=source_codes, run_id=columns["run_id"].astype(np.int32), split_code=(columns["split"] == "test").astype(np.int8))
    for realization in range(10):
        verified_build = builder.build(master, realization=realization)
        for partition in PARTITIONS:
            selected = (columns["partition"] == partition) & (columns["realization"] == realization)
            split = {}
            for role in ("train", "test"):
                mask = selected & (columns["split"] == role)
                keys = sorted(RunKey(str(s), int(i)) for s, i in zip(columns["source_dataset"][mask], columns["run_id"][mask]))
                assert len(keys) == len(set(keys)) and all(k.run_id in available[k.source_dataset] for k in keys)
                split[role] = keys
                reference = verified_build[partition]
                assert set(keys) == {RunKey(reference[f"{role}_source"], i) for i in reference[role]}, "Official builder mismatch: do not replace HDF5 membership"
                if realization == 0:
                    canonical_mask = (canonical_columns["partition"] == partition) & (canonical_columns["split"] == role)
                    expected = sorted(RunKey(str(s), int(i)) for s, i in zip(canonical_columns["source_dataset"][canonical_mask], canonical_columns["run_id"][canonical_mask]))
                    assert keys == expected
            assert len(split["test"]) == 1200 and not set(split["train"]) & set(split["test"])
            csv_matches = None
            if realization == 0:
                with (BENCHMARK / "benchmark/manifests" / f"{partition}.csv").open(newline="") as f:
                    csv_rows = list(csv.DictReader(f))
                assert all(split[role] == sorted(RunKey(r["source_dataset"], int(r["run_id"])) for r in csv_rows if r["split"] == role) for role in split)
                assert len(split["train"]) == counts0[partition]
                csv_matches = True
            memberships[(partition, realization)] = split
            rows = [{"run_id": k.run_id, "split": role, "source_dataset": k.source_dataset} for role, keys in split.items() for k in keys]
            manifest_path = study.root / "manifests" / f"{partition}_r{realization:02d}.csv"
            save_table(manifest_path, rows)
            registry.append({"partition": partition, "realization": realization, "path": str(manifest_path.relative_to(study.root)), "sha256": file_hash(manifest_path),
                "split_hash": digest({role: encode(keys) for role, keys in split.items()}), "n_train": len(split["train"]), "n_test": len(split["test"])})
            train_x, test_x = (np.stack([inputs[k] for k in split[role]]) for role in ("train", "test"))
            train_sources, test_sources = ({k.source_dataset for k in split[role]} for role in ("train", "test"))
            assert train_sources == {CORE}
            assert test_sources == {SOURCES[1] if partition == "D3" else SOURCES[2] if partition == "D4" else CORE}
            if partition == "D3":
                assert train_x[:, 2].min() >= 1e-5 and test_x[:, 2].max() < 1e-5
            if partition == "D4":
                assert train_x[:, 3].max() <= 1.15 and test_x[:, 3].min() >= 1.15 and test_x[:, 3].max() <= 1.30
            audit_rows.append({"partition": partition, "realization": realization, "coverage_type": COVERAGE[partition], "n_train": len(split["train"]), "n_test": len(split["test"]),
                "duplicate_keys": 0, "train_test_overlap": 0, "all_run_groups_exist": True, "csv_r0_matches": csv_matches,
                "published_builder_matches": True, "train_source": next(iter(train_sources)), "test_source": next(iter(test_sources)),
                "train_input_min": canonical(train_x.min(axis=0).tolist()), "train_input_max": canonical(train_x.max(axis=0).tolist()),
                "test_input_min": canonical(test_x.min(axis=0).tolist()), "test_input_max": canonical(test_x.max(axis=0).tolist())})
            if partition in ("D5", "D6"):
                for j, box in enumerate(verified_build[partition]["boxes"]):
                    v, p = box["V_a"], box["P_b_Torr"]
                    geometry.append({"partition": partition, "realization": realization, "box_index": j, "gap_count": len(verified_build[partition]["boxes"]),
                        "V_a_low_V": v[0], "V_a_high_V": v[1], "V_a_center_V": sum(v) / 2, "V_a_width_V": v[1] - v[0],
                        "P_b_low_Torr": p[0], "P_b_high_Torr": p[1], "P_b_center_Torr": sum(p) / 2, "P_b_width_Torr": p[1] - p[0],
                        "mdot_low_kg_s": 3e-6, "mdot_high_kg_s": 7e-6, "mdot_width_kg_s": 4e-6,
                        "B_hat_low": .85, "B_hat_high": 1.15, "B_hat_width": .30,
                        "normalized_4D_box_volume": (v[1] - v[0]) / 300 * (p[1] - p[0]) / 1e-4,
                        "n_train": len(split["train"]), "n_test": len(split["test"]), "whole_partition_withheld_count": 12000 - len(split["train"]),
                        "geometry_source": "pinned official builder + rounded master_index, verified against HDF5 train AND test membership; not replacement splits"})
    for row in audit_rows:
        realization, partition = row["realization"], row["partition"]
        q, h, d1 = (memberships[(p, realization)] for p in ("D2q", "D2h", "D1"))
        row.update(D2q_nested_in_D2h=set(q["train"]) < set(h["train"]), D2h_nested_in_D1_same_realization=set(h["train"]) < set(d1["train"]),
            D2h_nested_in_D1_realization0=set(h["train"]) < set(memberships[("D1", 0)]["train"]),
            D2h_D2q_test_equal=set(h["test"]) == set(q["test"]), D2_tests_equal_D1_same_realization=set(h["test"]) == set(d1["test"]))
        assert row["D2q_nested_in_D2h"] and row["D2h_nested_in_D1_realization0"] and row["D2h_D2q_test_equal"]
    save_table(study.root / "tables/partition_realization_audit.csv", audit_rows)
    save_table(study.root / "tables/gap_geometry_summary.csv", geometry)
    save_json(study.root / "manifests/registry.json", registry)
    audit_exposure(study, memberships)
    note = "D2h/D2q keep D1 realization-0's test set and parent training pool for all ten realizations; D1 redraws its split. Same-r D1/D2 nesting/shared tests fail for r=1..9 by the documented released design, not missing data. Official HDF5 rows remain authoritative."
    schema = """# Official manifest schema

`data/partitions_manifest.h5` has columnar `realization_splits/{partition,realization,run_id,source_dataset,split}` arrays (693,169 rows), plus the 69,290-row `canonical_partitions` table and `canonical_partition_meta` groups. Labels are D1/D2h/D2q/D3/D4/D5/D6 and realizations are 0–9. `run_id` is an explicit zero-based identifier, not a position in a global array. Each direct `run_NNNNN` HDF5 group and every realization-0 CSV pair was verified. Source identity is required: both pools reuse IDs 0–2399.

The 70 CSVs here are selected exclusively from the released HDF5 rows, sorted by (source_dataset, integer run_id) within train/test. `registry.json` records their exact hashes/counts. The compact `official_membership.npz` retains all released row memberships: decode `partition_code` with `partition_names`, `source_code` with `source_names`, split code 0=train/1=test; `run_id` is direct and `realization` is the released ID. This is a lossless derived key manifest, not simulation output.

All 70 memberships were independently matched against the unchanged published `build(master_index, realization)` function. That call was used only for verification and recovery of the exact D5/D6 geometry; evaluation reads HDF5-derived CSVs. The master index preserves original completion order and rounded log input values. Box membership was defined on those rounded values; do not replace official membership using full-precision HDF5 input comparisons. The released HDF5 only stores canonical empirical geometry, while the verified builder recovers all placements. Canonical metadata's `seed=1234` is retained verbatim; the source builder's documented BASE_SEED=1000+r reproduces every released table. No RNG seed substitutes for released memberships.

""" + note + "\n"
    (study.root / "manifest_schema.md").write_text(schema)
    save_json(study.root / "audit.json", {"passed": True, "at": now(), "project_root": str(ROOT), "benchmark_commit": original_protocol["benchmark"]["commit"],
        "data_provenance": provenance, "source_metadata": source_metadata, "original_protocol_sha256": file_hash(study.original / "frozen_protocol.json"),
        "original_numerical_source_hash": original_numeric, "schema_note": note, "verified_official_splits": 70, "r0_csv_matches": 7,
        "geometry_recovered_verified_splits": 20, "index_convention": "zero-based direct run_id within source", "originals_preservation_snapshot": "original_artifact_snapshot.json"})
    save_json(study.root / "environment.json", environment())
    print("Audit passed: 70 HDF5 splits, seven CSV matches, all source ranges, 20 verified gap geometries; documented D2 convention retained", flush=True)


def freeze(study):
    path = study.root / "extension_protocol.json"
    if path.exists():
        study.check_protocol()
        print("Existing extension protocol verified", flush=True)
        return
    audit_record = read_json(study.root / "audit.json")
    assert audit_record["passed"]
    membership_files = {str(p.relative_to(study.root)): file_hash(p) for p in sorted((study.root / "manifests").iterdir()) if p.is_file()}
    protocol = {"study_id": STUDY_ID, "at": now(), "analysis_type": study.config["description"], "configurations": CONFIGS,
        "source_files": study.source_manifest(), "numerical_source_hash": study.numerical_source_hash(),
        "official_realization_ids": list(range(10)), "partitions": list(PARTITIONS), "source_dataset_identities": list(SOURCES),
        "membership_files": membership_files, "membership_decode": "manifests/official_membership.npz, source_names[source_code] and direct run_id; split_code 0=train/1=test",
        "source_metadata": audit_record["source_metadata"], "data_provenance": audit_record["data_provenance"], "benchmark_commit": audit_record["benchmark_commit"],
        "original_protocol_sha256": audit_record["original_protocol_sha256"], "original_D5_r0_primary_unchanged": True,
        "metric": {"api": "official metrics.score(..., fields=['potential']) and relative_l2", "floor": float(study.metrics.NORM_FLOOR), "units": "percent"},
        "normalization": {"M1": "(1/n)sum squared residual + alpha*||B||^2; intercept unpenalized", "M3": "sum normalized inverse-distance weighted squared residual + lambda*||B||^2; query-centered; intercept unpenalized"},
        "exact_match_rule": "equal mean of selected exact matches, common to local methods; no epsilon distance adjustment", "scaler": "per authorized fitting set, per model, population std; zero variance scale one",
        "aggregation": study.config["aggregation"], "relative_reduction": study.config["improvement"], "casewise_win": study.config["casewise_win"],
        "historical_exposure_csv_sha256": file_hash(study.root / "tables/historical_exposure_audit.csv"),
        "exposure_qualification": "Additional official realizations overlap earlier development, fitting and held-out evaluation, and overlap each other. This is frozen-configuration robustness, not ten independent unseen confirmations.",
        "D2_convention": audit_record["schema_note"], "example_rules": study.config["example_rules"], "example_population": study.config["example_population"],
        "diagnostics": {"window_mm": [20, 30], "envelope_tolerance_V": 1e-8, "distance_groups": study.config["distance_groups"]},
        "figures": {"F8": "two categorical panels, four-method means/sample SD and mean per-realization relative reductions/sample SD; no condition-connecting lines; values shown",
                    "F8_local": "same comparison with two local methods and a linear error axis", "F9": "all realization IDs for D1/D5/D6 on common y range",
                    "F10": "four numerical-rule extrapolation examples for D3 and D4", "colors": {"M2": "orange", "M3": "blue", "M0_M1": "neutral"}, "formats": ["png 300 dpi", "pdf", "svg"]},
        "required_evaluations": 350, "new_tuning": False, "reuse_policy": "r0 only; exact keys/config/source/scaler/metric/provenance and saved hashes/metric recomputation verified; reused outputs are not independent experiments"}
    save_json(path, protocol)
    (study.root / "extension_protocol.sha256").write_text(file_hash(path) + "\n")
    study.log("extension_protocol_frozen", sha256=file_hash(path))
    print("Extension protocol frozen before prediction evaluation: 280 primary + 70 matched controls", flush=True)
