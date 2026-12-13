#!/usr/bin/env python3
"""Run only the all-coverage/all-official-realization extension; never rerun v1."""
from __future__ import annotations

from src.runtime import ROOT
from src.coverage_realizations.study import Extension, read_json, save_json, digest, file_hash, now

import argparse
import contextlib
import sys
import time
import traceback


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
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--stage", choices=("audit", "freeze", "evaluate", "analyze", "report", "verify"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if bool(args.all) == bool(args.stage):
        parser.error("Choose --all or --stage")
    study = Extension(resume=args.resume)
    from src.coverage_realizations import audit, evaluate, analysis, presentation
    stages = {"audit": audit.audit, "freeze": audit.freeze, "evaluate": evaluate.evaluate, "analyze": analysis.analyze,
              "report": presentation.report, "verify": analysis.verify}
    requested = list(stages) if args.all else [args.stage]
    invocation = str(time.time_ns())
    record = {"argv": [sys.executable, *sys.argv], "cwd": str(ROOT), "at": now(), "exit_status": None}
    command_path = study.root / "logs" / f"command_{invocation}.json"
    save_json(command_path, record)
    exit_status = 0
    with (study.root / "logs" / f"stdout_{invocation}.txt").open("w") as stdout, (study.root / "logs" / f"stderr_{invocation}.txt").open("w") as stderr:
        with contextlib.redirect_stdout(Tee(sys.stdout, stdout)), contextlib.redirect_stderr(Tee(sys.stderr, stderr)):
            for name in requested:
                state_path = study.root / "stage_status" / f"{name}.json"
                signature = {"configuration_hash": digest(study.config), "numerical_source_hash": study.numerical_source_hash()}
                if name == "report":
                    signature["presentation_source_hash"] = file_hash(ROOT / "src/coverage_realizations/presentation.py")
                if state_path.exists():
                    prior = read_json(state_path)
                    if prior["status"] == "complete":
                        if prior["signature"] != signature:
                            raise RuntimeError(f"Completed {name} source/settings changed; preserve the frozen study")
                        if args.resume:
                            if name in ("freeze", "evaluate", "analyze", "report", "verify"):
                                study.check_protocol()
                            if name == "evaluate":
                                rows = __import__("pandas").read_csv(study.root / "tables/per_realization_results.csv")
                                assert len(rows) == 350
                                for _, row in rows.iterrows():
                                    path = evaluate.run_path(study, row.partition, int(row.realization), row.model)
                                    status = read_json(path / "status.json")
                                    for artifact, expected in status.get("artifact_hashes", {}).items():
                                        if not (path / artifact).exists():
                                            raise RuntimeError(f"Missing completed bundle: {path / artifact}; raw data can regenerate it in a separately versioned study")
                                        assert file_hash(path / artifact) == expected
                            print(f"Resume: completed {name} verified and reused", flush=True)
                            continue
                        raise RuntimeError(f"{name} is complete; use --resume")
                    save_json(study.root / "logs" / f"prior_{name}_{time.time_ns()}.json", prior)
                start = time.perf_counter()
                save_json(state_path, {"status": "running", "signature": signature, "at": now()})
                print(f"Starting extension {name} at {now()}", flush=True)
                try:
                    stages[name](study)
                    save_json(state_path, {"status": "complete", "signature": signature, "at": now(), "wall_seconds": time.perf_counter() - start})
                    print(f"Completed extension {name} in {time.perf_counter() - start:.2f}s", flush=True)
                except Exception:
                    failure = {"status": "failed", "signature": signature, "at": now(), "wall_seconds": time.perf_counter() - start, "traceback": traceback.format_exc()}
                    save_json(state_path, failure)
                    save_json(study.root / "logs" / f"failure_{name}_{time.time_ns()}.json", failure)
                    traceback.print_exc()
                    exit_status = 1
                    break
            if (study.root / "evaluation_completion.json").exists() and read_json(study.root / "evaluation_completion.json")["failed"]:
                exit_status = 1
    record.update(exit_status=exit_status, finished_at=now())
    save_json(command_path, record)
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
