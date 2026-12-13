"""Isolated extension paths and reuse of the original numerical implementation."""
from __future__ import annotations

from src.runtime import ROOT, DATA, BENCHMARK, inside
from src.full_project.common import (RunKey, CORE, encode, decode, canonical, digest,
    file_hash, save_json, read_json, save_table, now, environment)
from src.data_io import INPUTS, load_runs, source_path, official_module

import json
from pathlib import Path
import sys
import time
import h5py
import numpy as np

STUDY_ID = "potential_v2_coverage_realizations"
ORIGINAL_ID = "potential_v1_20261202"
PARTITIONS = ("D1", "D2h", "D2q", "D3", "D4", "D5", "D6")
SOURCES = (CORE, "extrapolation_pools/extrap_pool_D3_2400.h5", "extrapolation_pools/extrap_pool_D4_2400.h5")
CONFIGS = {"M0": {"model": "M0"}, "M1": {"model": "M1", "alpha": 1e-5},
           "M2": {"model": "M2", "k": 6, "weighting": "inverse"},
           "M3": {"model": "M3", "k": 16, "lambda": 1e-4, "weighting": "inverse"},
           "M2_matched": {"model": "M2", "k": 16, "weighting": "inverse"}}
COVERAGE = {"D1": "Ordinary interpolation", "D2h": "Data scarcity", "D2q": "Data scarcity",
            "D3": "Pressure extrapolation", "D4": "Magnetic-field extrapolation", "D5": "Single interior gap", "D6": "Multiple interior gaps"}


class Extension:
    def __init__(self, resume=False):
        assert Path.cwd().resolve() == ROOT
        assert Path(sys.prefix).resolve() == ROOT / ".venv" and sys.version_info[:2] == (3, 11)
        self.root = inside(ROOT / "results/full_project" / STUDY_ID)
        self.report = inside(ROOT / "reports/full_project" / STUDY_ID)
        self.original = ROOT / "results/full_project" / ORIGINAL_ID
        self.cache = inside(ROOT / ".cache/full_project" / STUDY_ID)
        self.resume = resume
        for p in (self.root, self.report, self.cache, self.root / "tables", self.root / "manifests", self.root / "runs", self.root / "bundles", self.root / "logs", self.report / "figures"):
            p.mkdir(parents=True, exist_ok=True)
        self.metrics = official_module("metrics")
        self.config = {"study_id": STUDY_ID, "description": "Frozen-configuration robustness analysis across official benchmark realizations",
            "partitions": list(PARTITIONS), "realizations": list(range(10)), "configurations": CONFIGS,
            "input_order": list(INPUTS), "input_units": ["V", "kg/s", "Torr", "dimensionless"],
            "target": "potential", "target_unit": "V", "grid_points": 202,
            "aggregation": "equal-weight mean and sample SD (ddof=1) of ten realization-level means; not confidence intervals",
            "improvement": "100*(mean_error_comparison-mean_error_local)/mean_error_comparison, computed within each realization, then equal mean/sample SD",
            "casewise_win": "strict e_local < e_comparison", "new_hyperparameter_search": False,
            "window_mm": [20, 30], "envelope_tolerance_V": 1e-8, "threads": 1,
            "example_rules": ["nearest median M3 error", "largest M2-M3 improvement", "smallest M2-M3 improvement", "largest M3 error"],
            "example_population": "all ten extrapolation-realization prediction instances; ties by (source_dataset, run_id, realization)",
            "distance_groups": "per realization quartiles of M3 nearest distance, linear quantiles, searchsorted(side='right'); descriptive associations only"}
        config_path = self.root / "study_config.json"
        if config_path.exists():
            assert read_json(config_path) == self.config, "Extension settings changed; preserve this version"
        else:
            save_json(config_path, self.config)
        self._data = None
        self._protocol_cache = None

    def source_manifest(self):
        paths = [ROOT / "run_coverage_realizations.py", *(ROOT / "src/coverage_realizations").glob("*.py"),
            ROOT / "src/full_project/models.py", ROOT / "src/full_project/experiments.py", ROOT / "src/full_project/common.py",
            ROOT / "src/local_models.py", ROOT / "src/data_io.py", BENCHMARK / "benchmark/metrics.py"]
        return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths) if p.exists()}

    def numerical_source_hash(self):
        files = [ROOT / "src/coverage_realizations" / n for n in ("study.py", "audit.py", "evaluate.py", "analysis.py")]
        files += [ROOT / "src/full_project/models.py", ROOT / "src/full_project/experiments.py", ROOT / "src/local_models.py", ROOT / "src/data_io.py", BENCHMARK / "benchmark/metrics.py"]
        return digest({str(p.relative_to(ROOT)): file_hash(p) for p in files})

    def log(self, event, **values):
        with (self.root / "execution.jsonl").open("a") as f:
            f.write(json.dumps({"at": now(), "event": event, **values}, allow_nan=False) + "\n")

    def manifest(self, partition, realization):
        path = self.root / "manifests" / f"{partition}_r{realization:02d}.csv"
        import csv
        output = {"train": [], "test": []}
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                output[row["split"]].append(RunKey(row["source_dataset"], int(row["run_id"])))
        for keys in output.values():
            assert keys == sorted(keys) and len(keys) == len(set(keys))
        assert not set(output["train"]) & set(output["test"])
        return output

    def check_protocol(self):
        if self._protocol_cache is not None:
            return self._protocol_cache
        path = self.root / "extension_protocol.json"
        if not path.exists():
            raise RuntimeError("Freeze the extension protocol before prediction/target evaluation")
        assert file_hash(path) == (self.root / "extension_protocol.sha256").read_text().strip()
        protocol = read_json(path)
        assert protocol["configurations"] == CONFIGS
        assert protocol["numerical_source_hash"] == self.numerical_source_hash(), "Frozen numerical implementation changed"
        for relative, expected in protocol["membership_files"].items():
            assert file_hash(self.root / relative) == expected, f"Membership changed: {relative}"
        self._protocol_cache = protocol
        return protocol

    def data(self):
        self.check_protocol()
        if self._data is not None:
            return self._data
        keys = [RunKey(source, rid) for source, count in zip(SOURCES, (12000, 2400, 2400)) for rid in range(count)]
        signature = digest({"keys": encode(keys), "data": read_json(self.root / "audit.json")["data_provenance"]})
        path = self.cache / "all_simulations.npz"
        started = time.perf_counter()
        if path.exists():
            with np.load(path, allow_pickle=False) as a:
                assert str(a["signature"]) == signature
                x, y, electric, z = a["inputs"], a["potential"], a["electric"], a["z"]
        else:
            loaded = load_runs(keys, fields=("potential",))
            x, y, z = loaded.inputs, loaded.outputs[:, 0], loaded.z
            electric = np.empty_like(y)
            for source in SOURCES:
                with h5py.File(source_path(source), "r") as f:
                    for i, key in enumerate(keys):
                        if key.source_dataset == source:
                            electric[i] = f[key.group]["E"][:]
            assert x.shape == (16800, 4) and y.shape == electric.shape == (16800, 202)
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(electric).all()
            np.savez(path, inputs=x, potential=y, electric=electric, z=z, signature=np.array(signature))
        for a in (x, y, electric, z):
            a.flags.writeable = False
        self._data = {"keys": keys, "index": {key: i for i, key in enumerate(keys)}, "x": x, "y": y, "e": electric, "z": z}
        self.log("data_loaded_after_protocol_freeze", seconds=time.perf_counter() - started, rows=len(keys), output_scope="potential and E only")
        return self._data

    def arrays(self, keys):
        data = self.data()
        index = np.array([data["index"][key] for key in keys])
        return data["x"][index], data["y"][index], data["e"][index]
