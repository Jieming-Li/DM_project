# AI assistance record

Date: 2026-10-26 (America/New_York). Assistant: Codex in this workspace. No more specific backend model identifier is asserted.

The user supplied the stage-one specification and a setup update, asked for implementation and actual execution, and restricted all writes to the existing DM_project. Codex read both requests, inspected the empty workspace and enclosing Git state, located installed Python versions, queried the official repository and actual Zenodo release APIs, and implemented separate project code and documentation. No subagents were used.

AI-generated components: read-only loader and manifest checks; checksum-verified source/data acquisition; copied-venv setup; one-run plotting; float64 mean baseline and official scorer invocation; fixed kNN/local-linear pilot; solver checks; ordered runner; evidence-driven report and reproducibility documentation.

Verification evidence is saved, rather than substituting AI estimates:

- Official release file sizes and MD5 checksums, archived source/Git tag byte agreement, release/commit provenance, and unchanged source SHA-256 hashes.
- Exhaustive required data/grid/shape/finiteness/diagnostic checks and exact D1 counts with composite-key leakage/existence checks.
- Comparison of our loader with the official loader on fixed D1 training positions; independent fsum checks of mean arithmetic; saved-prediction compatibility with the actual official scorer.
- Actual scorer subprocess stdout, stderr and exit status. Measured scores remain separate from the assignment's reference numbers.
- Saved pilot split keys and final-test exclusions; numerical affine recovery at zero ridge on asymmetric offsets; constant-intercept and duplicate exact-match checks; official metric calls with its actual denominator treatment.
- The generated figures are inspected after saving for profile count, units, run metadata, channel-exit location, shape and legibility. Final inspection findings are appended after execution.

Scientific limitation: these checks validate implementation and a small random validation experiment. They do not independently validate simulator physics or establish missing-region robustness. No claim is made that AI assistance replaces scientific review, and no scores or tool/model versions are invented.

Execution outcomes: all four data files passed release checksums and HDF5 reads; all 16,800 runs had finite required arrays, identical 202-point grids and retcode=success; the required D1 scorer exited 0. Headline error was 35.907216109854346%, agreeing with 35.907% at documented precision. The pilot's mean potential errors were 3.9790031401059403% for kNN and 1.37585299836826% for local linear, with zero official-test overlap. The affine solver check's maximum intercept error was 5.329070518200751e-15.

Visual inspection: opened both saved PNGs. Confirmed the five output panels use run 0, show the correct physical units and 0–80 mm axial range, display all four inputs and source ID, and mark the channel exit at 25 mm. Tightened the example figure's unused title spacing after inspection. The pilot plot shows true potential and both predictions for the first sorted validation key, run 32, with readable legends and units. It visibly includes a local-linear overshoot near the exit; that limitation is retained and discussed, with no clipping or favorable-example substitution.

Final artifact review reproduced the saved pilot selection exactly and recomputed the saved per-run and aggregate errors with the official metric. The staged Git whitespace check initially flagged the CSV writer's default CRLF endings. Changed the writer to LF and normalized only those four saved CSV files, preserving all parsed values. Rechecked saved artifacts afterward; no model configuration, prediction or measurement was changed.

## Full-project assistance — 2026-12-02 (America/New_York)

Assistant: Codex; exact backend model identifier is unavailable and is not asserted. No subagents were used. Python 3.11.15 and actual NumPy/SciPy/h5py/pandas/Matplotlib/BLAS/CPU/RAM details are recorded in the study's `environment.json`. No dependency was added and no external environment was modified.

Codex read the new full-project instructions and existing project/benchmark documentation, reused the stage-one loader and regression definitions, and generated the new audit/design/model/experiment/analysis modules, staged runner, result/report package and documentation. Actual executed CLI invocations, stdout/stderr, status and timings are retained under `results/full_project/potential_v1_20261202/logs/` and `stage_status/`; every evaluation has configuration/split/source hashes and verified outputs. Full mathematical checks, fresh raw-file checksums, fixed-manifest/nesting/identity checks and historical exposure counts preceded the new modeling.

All six stages actually ran: audit, develop, freeze, final, analyze and report. Development selection used the predeclared protected gap objective. Final targets were loaded only after the frozen protocol was written. The suite produced 474 unique development and 263 final evaluation artifacts; official-metric recomputation and saved-array/hash checks verified all final rows and all 737 completed runs. Both numerical success and unfavorable profile cases are retained. The paired bootstrap used run-level pairing, not axial-grid resampling; repeated-subset variation is separately labeled.

Historical exposure audit found 174/12 old-pilot fitting/validation cases in D6 test rows and qualified D6 accordingly. No old pilot fitting/validation key overlaps D5 test keys. The old five-field mean baseline remains separate from the new potential-only experiment. The original 200-case pilot predictions were analyzed directly, including run 32's percentile; no prevalence was inferred from a screenshot.

Verified the report's measured D5 difference, BCa interval, matched-neighbor result, case counts, error/cost tradeoff and worst-case examples against saved tables. A reporting/orchestration amendment added prose, explicit per-run configuration hashes and resume artifact checks after the frozen numerical phase. AST/source/hash checks showed the analysis algorithms, frozen numerical definitions and predictions were unchanged; prior/new hashes and the prior stage signature are retained in `reporting_amendment.json`.

Visual inspection opened the coverage, scarcity, controlled-support, neighborhood/ridge, distance, local-distribution, historical-run-32, D5/D6 profile and accuracy/cost PNGs. Confirmed real curves, readable units/legends, distinct grayscale line/marker styles, fixed query/support labels and unfavorable examples. F1 explicitly labels 2-D projections of 4-D geometry; projected overlap is not called full-dimensional coverage. All final figures have matching vector PDF files. Minor dense labels and zero-valued upper-tail excess-variation panels reflect the saved data; the report provides exact counts/tables.

Scientific limits remain explicit: conditional uncertainty, selected validation scores, D6 historical exposure, one simulator/device/output, finite fixed domains and unconstrained potential predictions. The author must still read 10–15 references, finish the paper/talk, supply a truthful AI-use statement and verify private-repository/collaborator requirements. No new slide deck, submission-ready paper, remote publication, push or invitations were made.

Final Git review flagged pandas' trailing header padding in two captured stdout logs. Preserved those logs byte-for-byte and added a project-local `.gitattributes` rule exempting raw log padding from the blank-at-end-of-line check; source/tables retain normal whitespace checking. All stage-one hashes, official source hashes, stage signatures, report links and the 13 PNG/PDF figure pairs were verified. Existing Git name/email and origin are configured; remote privacy/collaborator access is not established by local configuration.
