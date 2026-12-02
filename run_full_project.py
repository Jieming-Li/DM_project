#!/usr/bin/env python3
"""Run the protected development, protocol freeze and full declared evaluation."""
from __future__ import annotations

from src.runtime import ROOT
from src.full_project.common import Study, DEFAULT_STUDY, now, save_json, read_json, digest

import argparse
import ast
import contextlib
import json
import sys
import time
import traceback


def stage_source(study, stage):
    if stage in ("audit", "develop", "freeze", "final"):
        return study.numerical_source_hash()
    if stage == "analyze":
        module = ast.parse((ROOT / "src/full_project/analysis.py").read_text())
        # Prose-only report edits cannot invalidate already-verified measurements.
        module.body = [node for node in module.body if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ("report", "markdown"))]
        return digest({"numerical": study.numerical_source_hash(), "analysis_functions": digest(ast.dump(module, include_attributes=False))})
    from src.full_project.common import file_hash
    return digest({"numerical": study.numerical_source_hash(), "report_module": file_hash(ROOT / "src/full_project/analysis.py")})


def verify_resume_outputs(study, stage):
    required = {"audit": ["audit.json", "protected_pool.json", "bundles/input_metadata.npz"],
                "develop": ["development_complete.json", "development_splits.json", "selected_configs.json"],
                "freeze": ["frozen_protocol.json", "frozen_protocol.sha256"],
                "final": ["final_complete.json", "tables/final_run_registry.csv"],
                "analyze": ["artifact_verification.json", "tables/paired_comparisons.csv", "tables/timing_summary.csv"],
                "report": ["report_complete.json"]}[stage]
    missing = [str(study.root / rel) for rel in required if not (study.root / rel).is_file()]
    if stage in ("develop", "final") and not missing:
        import csv
        table_names = ["selection_conditions.csv", "support_removal.csv", "ablations.csv"] if stage == "develop" else ["final_run_registry.csv"]
        run_ids = set()
        for name in table_names:
            with (study.root / "tables" / name).open(newline="") as f:
                run_ids.update(row["run_id"] for row in csv.DictReader(f))
        for run_id in run_ids:
            path = study.root / "runs" / run_id / "status.json"
            if not path.exists():
                missing.append(str(path))
                break
            status = read_json(path)
            if status["status"] != "complete":
                raise RuntimeError(f"Completed stage contains incomplete run: {path}")
            from src.full_project.common import file_hash
            for name, expected in status["artifact_hashes"].items():
                output = path.parent / name
                if not output.exists():
                    missing.append(str(output))
                    break
                if file_hash(output) != expected:
                    raise RuntimeError(f"Completed artifact checksum mismatch, preserved: {output}")
            if missing:
                break
    if missing:
        raise RuntimeError(f"Completed-stage artifacts unavailable ({missing[0]}). Preserve this study; regenerate with --all --resume --study-id {study.id}_reproduction. Oversized bundles are intentionally excluded from Git.")
    if stage == "audit":
        from src.full_project.common import file_hash
        for item in read_json(study.root / "audit.json")["data_checksums"]:
            algorithm, expected = item["checksum"].split(":")
            if file_hash(ROOT / item["path"], algorithm) != expected:
                raise RuntimeError(f"Raw release checksum changed: {item['path']}")
    if stage in ("freeze", "final", "analyze", "report"):
        study.check_freeze()


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log
    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)
    def flush(self):
        self.stream.flush()
        self.log.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "develop", "freeze", "final", "analyze", "report"))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--study-id", default=DEFAULT_STUDY)
    args = parser.parse_args()
    if bool(args.stage) == bool(args.all):
        parser.error("Choose one of --stage or --all")
    study = Study(args.study_id, resume=args.resume)
    stages = ("audit", "develop", "freeze", "final", "analyze", "report") if args.all else (args.stage,)
    log_dir = study.root / "logs"
    log_dir.mkdir(exist_ok=True)
    invocation = f"{time.time_ns()}"
    save_json(log_dir / f"command_{invocation}.json", {"argv": [sys.executable, *sys.argv], "cwd": str(ROOT), "at": now()})
    with (log_dir / f"stdout_{invocation}.txt").open("w") as stdout, (log_dir / f"stderr_{invocation}.txt").open("w") as stderr:
        with contextlib.redirect_stdout(Tee(sys.stdout, stdout)), contextlib.redirect_stderr(Tee(sys.stderr, stderr)):
            for stage in stages:
                status_file = study.root / "stage_status" / f"{stage}.json"
                source = stage_source(study, stage)
                signature = {"config_hash": digest(study.config), "source_hash": source}
                if status_file.exists():
                    previous = read_json(status_file)
                    if previous["status"] == "complete":
                        if previous["signature"] != signature:
                            raise RuntimeError(f"Completed {stage} source/settings changed; use a new study version")
                        if args.resume:
                            verify_resume_outputs(study, stage)
                            print(f"Resume: verified completed {stage}; reusing", flush=True)
                            continue
                        raise RuntimeError(f"{stage} is complete; use --resume or a new study ID")
                started = time.perf_counter()
                save_json(status_file, {"status": "running", "signature": signature, "at": now()})
                print(f"Starting {stage} at {now()}", flush=True)
                try:
                    if stage in ("audit", "freeze"):
                        from src.full_project import design
                        getattr(design, stage)(study)
                    elif stage in ("develop", "final"):
                        from src.full_project import experiments
                        getattr(experiments, stage)(study)
                    else:
                        from src.full_project import analysis
                        getattr(analysis, stage)(study)
                    save_json(status_file, {"status": "complete", "signature": signature, "at": now(), "seconds": time.perf_counter() - started})
                    print(f"Completed {stage} in {time.perf_counter() - started:.2f}s", flush=True)
                except Exception:
                    failure = {"status": "failed", "signature": signature, "at": now(), "seconds": time.perf_counter() - started, "traceback": traceback.format_exc()}
                    save_json(status_file, failure)
                    save_json(log_dir / f"failure_{stage}_{time.time_ns()}.json", failure)
                    traceback.print_exc()
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
