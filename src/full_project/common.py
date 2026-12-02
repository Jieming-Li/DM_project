"""Project-local study paths, provenance, immutable artifacts and label access."""
from __future__ import annotations

from src.runtime import ROOT, DATA, BENCHMARK, inside

import csv
from datetime import datetime
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import h5py
import numpy as np
from src.data_io import RunKey, INPUTS, load_runs, source_path, official_module

PARTITIONS = ("D1", "D2h", "D2q", "D5", "D6")
DEFAULT_STUDY = "potential_v1_20261202"
CORE = "core/spt100_gbohm_12k_nc3_s42_20260617.h5"
BASE_CONFIG = {
    "schema": 1, "output": "potential", "output_unit": "V", "n_grid": 202,
    "partitions": list(PARTITIONS), "development_seeds": [42, 43, 44],
    "development_budgets": [2400, 4800], "validation_count": 200,
    "repeated_seeds": [101, 102, 103, 104, 105], "repeated_budgets": [2400, 4800],
    "M1_alpha": [1e-5, 1e-3, 1e-1, 1., 10.],
    "M2_k": [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192],
    "M3_k": [16, 32, 64, 128], "M3_lambda": [1e-4, 1e-3, 1e-2],
    "selection": "equal mean of six gap-validation means; random results excluded",
    "tie_tolerance_percentage_points": 1e-10,
    "tie_break": "smaller k, then stronger local ridge; global ridge stronger alpha",
    "bootstrap_seed": 20261202, "bootstrap_resamples": 2000, "bootstrap_method": "BCa",
    "diagnostic_window_mm": [20., 30.], "positive_residual_thresholds_V": [10., 20., 50.],
    "distance_groups": "within partition, quartiles of matched-M3-k nearest standardized distance; np.quantile(method='linear'); ties kept together with searchsorted(side='right')",
    "timing_warmups": 2, "timing_repeats": 10, "threads": 1,
    "main_outputs": "physical volts; no clipping, smoothing, transforms or constraints",
}


def now():
    return datetime.now(ZoneInfo("America/New_York")).isoformat()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def file_hash(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = inside(path.with_suffix(path.suffix + ".tmp"))
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_table(path, rows):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(rows, "to_csv"):
        rows.to_csv(path, index=False, lineterminator="\n")
        return
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refuse empty table: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def encode(keys):
    return [[k.source_dataset, int(k.run_id)] for k in keys]


def decode(rows):
    return [RunKey(s, int(i)) for s, i in rows]


def manifests():
    out = {}
    for part in PARTITIONS:
        splits = {"train": [], "test": []}
        with (BENCHMARK / "benchmark/manifests" / f"{part}.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                source_path(row["source_dataset"])
                splits[row["split"]].append(RunKey(row["source_dataset"], int(row["run_id"])))
        for keys in splits.values():
            assert len(keys) == len(set(keys))
        assert not set(splits["train"]) & set(splits["test"])
        out[part] = splits
    return out


def protected_pool(m=None):
    m = m or manifests()
    pool = sorted(set(m["D1"]["train"]) & set(m["D5"]["train"]) & set(m["D6"]["train"]))
    union_tests = set().union(*(set(s["test"]) for s in m.values()))
    assert not set(pool) & union_tests
    return pool


class Study:
    def __init__(self, study_id=DEFAULT_STUDY, resume=False):
        if not study_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in study_id):
            raise ValueError("Invalid study ID")
        assert Path.cwd().resolve() == ROOT
        assert Path(sys.prefix).resolve() == ROOT / ".venv"
        assert sys.version_info[:2] == (3, 11)
        self.id = study_id
        self.root = inside(ROOT / "results/full_project" / study_id)
        self.report = inside(ROOT / "reports/full_project" / study_id)
        self.cache = inside(ROOT / ".cache/full_project" / study_id)
        self.resume = resume
        for p in (self.root, self.report, self.cache, self.root / "tables", self.root / "runs", self.root / "bundles", self.report / "figures"):
            p.mkdir(parents=True, exist_ok=True)
        self.config = {"study_id": study_id, **BASE_CONFIG}
        p = self.root / "study_config.json"
        if p.exists():
            if read_json(p) != self.config:
                raise RuntimeError("Study settings changed; choose a new study ID")
        else:
            save_json(p, self.config)
        self.metrics = official_module("metrics")
        self._data = {}
        self._neighbors = {}
        self.rows = []

    def source_manifest(self):
        paths = [ROOT / "run_full_project.py"] + sorted((ROOT / "src/full_project").glob("*.py"))
        return {str(p.relative_to(ROOT)): file_hash(p) for p in paths if p.exists()}

    def numerical_source_hash(self):
        return digest({name: file_hash(ROOT / "src/full_project" / name) for name in ("common.py", "models.py", "design.py", "experiments.py")})

    def log(self, event, **values):
        with (self.root / "execution.jsonl").open("a") as f:
            f.write(json.dumps({"time": now(), "event": event, **values}, allow_nan=False) + "\n")

    def data(self, phase):
        if phase not in ("development", "final"):
            raise ValueError(phase)
        if phase == "final":
            self.check_freeze()
        if phase in self._data:
            return self._data[phase]
        keys = protected_pool() if phase == "development" else [RunKey(CORE, i) for i in range(12000)]
        path = self.cache / f"{phase}_arrays.npz"
        signature = digest({"keys": encode(keys), "data": read_json(self.root / "audit.json")["data_checksums"]})
        started = time.perf_counter()
        if path.exists():
            with np.load(path, allow_pickle=False) as a:
                assert str(a["signature"]) == signature
                x, y, z = a["x"], a["y"], a["z"]
                e = a["e"] if phase == "final" else None
        else:
            loaded = load_runs(keys, fields=("potential",))
            x, y, z = loaded.inputs, loaded.outputs[:, 0], loaded.z
            assert y.shape == (len(keys), 202) and np.isfinite(y).all()
            e = None
            if phase == "final":
                with h5py.File(source_path(CORE), "r") as f:
                    e = np.stack([f[k.group]["E"][:] for k in keys])
                assert e.shape == y.shape and np.isfinite(e).all()
            np.savez(path, x=x, y=y, z=z, signature=np.array(signature), **({"e": e} if e is not None else {}))
        self.log("array_loading", phase=phase, rows=len(keys), seconds=time.perf_counter() - started,
                 target_scope="P only" if phase == "development" else "frozen evaluation cache, never used by development")
        result = {"keys": keys, "index": {k: i for i, k in enumerate(keys)}, "x": x, "y": y, "z": z, "e": e}
        self._data[phase] = result
        if phase == "final" and not (self.root / "bundles/evaluation_references.npz").exists():
            np.savez_compressed(self.root / "bundles/evaluation_references.npz", source_datasets=np.array([k.source_dataset for k in keys]),
                run_ids=np.array([k.run_id for k in keys]), inputs=x, potential=y, electric_field=e, z=z,
                fields=np.array(["potential"]), input_units=np.array(["V", "kg/s", "Torr", "dimensionless"]), potential_unit=np.array("V"))
        return result

    def check_freeze(self):
        path = self.root / "frozen_protocol.json"
        if not path.exists():
            raise RuntimeError("Final label access requires frozen_protocol.json")
        protocol = read_json(path)
        assert file_hash(path) == (self.root / "frozen_protocol.sha256").read_text().strip()
        if protocol["numerical_source_hash"] != self.numerical_source_hash():
            raise RuntimeError("Numerical source changed after freeze; preserve prior outputs and use a new version")
        assert protocol["selected"] == read_json(self.root / "selected_configs.json")["selected"]
        return protocol


def environment():
    cpu = "unknown"
    cpu_path = Path("/proc/cpuinfo")
    if cpu_path.exists():
        for line in cpu_path.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    memory = Path("/proc/meminfo").read_text().splitlines()[0] if Path("/proc/meminfo").exists() else "unknown"
    with io.StringIO() as buffer:
        import contextlib
        with contextlib.redirect_stdout(buffer):
            np.show_config()
        blas = buffer.getvalue()
    return {"recorded_at": now(), "python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(), "RAM": memory,
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
            "BLAS_config": blas, "thread_settings": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}}
