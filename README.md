# Hall-thruster surrogate modeling: stage one

Course project. Research question: **Does regularized local linear regression reduce potential-profile prediction error inside missing regions of the Hall-thruster operating-condition space compared with distance-weighted kNN?**

The intended primary measure is potential-profile mean relative L2 on D5; D1 supplies ordinary-interpolation context. Stage one performs data verification, a five-panel simulation plot, the prescribed five-output D1 mean baseline, and one small protected validation pilot. It does not evaluate the proposed models on D1/D5 test targets or perform final D5 evaluation.

## Project boundary and environment

The verified project root for this execution is `/home/jimmy/Desktop/DM_project`. Start every command here. All scripts validate the working directory and reject symlinks escaping the project. They set task-local temporary/cache paths, disable bytecode writes, use the noninteractive Matplotlib backend, and set numerical-library threads to one. They do not edit global settings or another Python environment.

Installed Python 3.11 was found at `/home/jimmy/miniconda3/envs/dl_project/bin/python` (3.11.15). It was read and used to create a copied local virtual environment; its installation was not modified. The experiment interpreter is **`/home/jimmy/Desktop/DM_project/.venv/bin/python`**. No uv download or system installation was needed.

For the existing prepared environment, reproduce all experiments with:

```bash
.venv/bin/python -B run_stage1.py
```

For initial preparation on this machine, the commands are:

```bash
# From DM_project, confirm the canonical existing directory before writes.
DM_PROJECT_ROOT="$(pwd -P)"
test "$DM_PROJECT_ROOT" = /home/jimmy/Desktop/DM_project || exit 1
export PYTHONDONTWRITEBYTECODE=1
# The Python setup scripts validate symlinks and create/set local runtime paths.
/home/jimmy/miniconda3/envs/dl_project/bin/python -B setup_environment.py --create-only
.venv/bin/python -B prepare_stage1.py --code-only
.venv/bin/python -B setup_environment.py
.venv/bin/python -B prepare_stage1.py
.venv/bin/python -B run_stage1.py
```

On another machine, use an available Python 3.11 path for the first command; do not change a system interpreter. The existing venv is inspected and reused, never blindly replaced. `setup_environment.py` invokes only its explicit `.venv/bin/python -m pip`, installs binary wheels and records the command and exit status in `results/stage1/dependency_install.txt`. The runtime sets `TMPDIR`, `TMP`, `TEMP` to `.tmp`; `PIP_CACHE_DIR` to `.cache/pip`; `MPLCONFIGDIR` to `.cache/matplotlib`; `XDG_CACHE_HOME` to `.cache`; and `UV_CACHE_DIR` to `.cache/uv`. No command repurposes HOME or CODEX_HOME.

Installed direct versions are the archived benchmark pins: NumPy 2.4.3, SciPy 1.17.1, h5py 3.16.0, pandas 3.0.1 and Matplotlib 3.10.8. The pilot uses SciPy's cKDTree and NumPy; no additional ML package is needed. All successfully installed versions, including transitive dependencies, are in `results/stage1/requirements.freeze.txt` and `environment.json`.

To verify/download releases and install requirements before rerunning experiments:

```bash
.venv/bin/python -B run_stage1.py --prepare
```

## Official code and released data

- Code: [official repository](https://github.com/gangryk/hallthruster-surrogate-benchmark), [Zenodo archived release](https://doi.org/10.5281/zenodo.22758006), release **v1.0.0**, commit **30d45b23b4fc444b95490a7d161d0f102da212e7**.
- Data: [Zenodo release 1.0.0](https://doi.org/10.5281/zenodo.21986782), simulation generator HallThruster.jl v0.18.7, dataset license CC-BY-4.0.

`prepare_stage1.py` uses the actual versioned Zenodo API metadata, checks file sizes and published MD5 checksums, and preserves complete verified downloads. Partial downloads stay beside their targets as `.part` files. An existing final file that fails verification is preserved and reported rather than overwritten. The code archive is extracted inside `.tmp` only after rejecting absolute/traversal paths, links and special files. When Git is available, its v1.0.0 checkout is byte-matched against the verified archive before attaching the checkout metadata. Default-branch contents are not assumed to match the assignment.

```text
external/hallthruster-surrogate-benchmark/  # separate official checkout, unchanged
data/RELEASE_README.md
data/core/spt100_gbohm_12k_nc3_s42_20260617.h5
data/extrapolation_pools/extrap_pool_D3_2400.h5
data/extrapolation_pools/extrap_pool_D4_2400.h5
data/partitions_manifest.h5
```

The data README illustrates the HDF5 manifest under `partitions/`; the benchmark README says the scorer does not use it and allows it elsewhere. We retain it at the requested `data/partitions_manifest.h5`. The **fixed official `benchmark/manifests/D1.csv`** selects all 9,600 training rows and 1,200 test rows. It is not reconstructed from the HDF5 manifest or a new random split.

Download and archive provenance, release API snapshots and verified checksums are saved in `results/stage1/benchmark_provenance.json`, `benchmark_git_acquisition.json`, `zenodo_*.json` and `download_checksums.json`. To obtain the same code independently with Git (after the same boundary/runtime checks), clone the official repository at tag v1.0.0 and verify `git rev-parse HEAD` equals the recorded commit. The provided preparation script also verifies agreement with the archived assignment source.

## Individual experiment commands

Run these from the project root with the local interpreter. Importing our runtime configures project-local paths before numerical libraries or subprocesses start.

```bash
.venv/bin/python -B -m src.check_setup
.venv/bin/python -B -m src.plot_one_run
.venv/bin/python -B -m src.mean_profile_baseline
.venv/bin/python -B -m src.run_pilot
.venv/bin/python -B -m src.verify_results
.venv/bin/python -B -m src.write_summary
```

`check_setup` reads raw HDF5 in read-only mode, verifies the four files, release checksums, composite-key uniqueness/separation/existence, finite values, input/output shapes, stored ui shape, exact grid equality, diagnostics and units. It writes `setup_check.json`, returning nonzero if a required check fails. No rows are silently filtered. Output order is ne, Tev, potential, ui[0], nn. Inputs use V, kg/s, Torr and a dimensionless magnetic scale; outputs use m⁻³, eV, V, m/s and m⁻³, respectively.

The example is the smallest composite key in the common D1/D5 training pool. Every panel uses the same run; axial position is in millimeters, with a 25 mm channel-exit marker. The rule, exact inputs and key are in `example_run_metadata.json`.

The baseline computes `training_outputs.mean(axis=0, dtype=float64)` over all prescribed D1 training rows in physical units, with no transforms. It saves the official `.npz` interface, checks compatibility with the official loader, then invokes the unchanged scorer using the local interpreter. The actual invocation uses the following arguments with the benchmark checkout as its working directory:

```text
/home/jimmy/Desktop/DM_project/.venv/bin/python -B benchmark/score.py \
  --predictions /home/jimmy/Desktop/DM_project/results/stage1/d1_mean_predictions.npz \
  --partition D1 \
  --json-out /home/jimmy/Desktop/DM_project/results/stage1/d1_mean_score.json
```

The runner sets `HTSB_DATA_DIR=/home/jimmy/Desktop/DM_project/data`. The baseline captures exact argv, cwd, stdout, stderr and exit status in `d1_scorer_command.json` and `d1_mean_score.txt`; a scorer failure fails the step. `d1_mean_summary.csv` keeps measured errors, assignment reference errors and percentage-point differences in separate columns. Reference agreement uses the rounding tolerance for three displayed decimals (0.0005 percentage points). The above-35% meeting check is reported independently. Lower prediction error is better for subsequent models.

## Fixed preliminary validation pilot

The runner performs the pilot only after loading and official scoring agree with the reference. Use `run_stage1.py --skip-pilot` for the required baseline alone. An unresolved reference discrepancy defers the pilot while preserving evidence.

The development pool is the composite-key intersection of official D1 and D5 training sets, ordered by source then integer run ID. With NumPy `default_rng(42)`, the first 2,200 permuted pool entries give 2,000 training and 200 validation runs; each selected split is then sorted. Keys are saved in `pilot_split.csv`, and checked against both official test sets. Only potential targets for these selected runs are loaded by the pilot.

Input means and population standard deviations are fitted on the 2,000 training runs only. Both methods use exactly the same k=32 neighbors in standardized Euclidean space and normalized inverse-distance weights. With any exact zero-distance neighbors among the selected k, both return their equal-weight mean. Otherwise kNN averages the profiles, and local linear fits `a + B(x_i-x_query)` by minimizing the normalized weighted squared residual plus `1e-3 * ||B||²`. The intercept is not penalized. `numpy.linalg.lstsq` solves the augmented weighted system; no inverse, clipping or output transformation is used.

A tiny asymmetric affine-recovery check with zero regularization distinguishes the regression solver from averaging. Constant-intercept and duplicate exact-match checks also run before interpreting results. These are synthetic **code checks**, not synthetic benchmark data. Metrics use official `metrics.score(..., fields=['potential'])` and `relative_l2`, including its 1e-30 denominator floor.

Each method's prediction timer includes input standardization, neighbor search, weights and local predictions/fits for all 200 queries. Shared model/tree construction is recorded separately; scoring and I/O are excluded. There is one configuration and one timed call per method, without tuning or repeated timing. The example plot is the first validation key in fixed sorted order. A random holdout is a **preliminary validation / implementation check** and does not demonstrate gap robustness.

## Outputs and provenance

- `reports/stage1_summary.md`: measured results, limitations, research question, success measure, five-slide outline and stage-two work.
- `results/stage1/example_run.png`, `pilot_example.png`: presentation-ready figures.
- `results/stage1/d1_mean_predictions.npz`, `d1_training_mean.npz`, `d1_mean_score.txt`, `d1_mean_score.json`, `d1_mean_summary.csv`, `d1_mean_audit.json`, `d1_mean_checks.json`: required baseline and evidence.
- `results/stage1/pilot_split.csv`, `pilot_metrics.csv`, `pilot_per_run_errors.csv`, `pilot_predictions.npz`, `pilot_config.json`, `local_solver_code_check.json`: fixed preliminary pilot and check evidence.
- `results/stage1/stage1_run.json`, `command_history.jsonl`: exact commands, outputs, exit statuses and run history. Errors are preserved; no successful execution is claimed without a successful command.
- `results/stage1/artifact_verification.json`: saved-array shapes/IDs/field order, exact split reproducibility, per-run/aggregate metric agreement, official-source integrity and result hashes.
- `decision_log.md`, `ai_log.md`: choices, actual AI assistance and checks.

No PowerPoint is created. Raw HDF5, `.tools`, `.runtime`, `.venv`, caches, temporary files and the official checkout are excluded from the project Git repository. Required prediction arrays are about 10 MB total and intentionally retained; the mean prediction archive compresses strongly in Git. A local commit is created only if existing Git identity and local permissions permit. No project remote is created and nothing is pushed; the user handles remote GitHub setup separately.

For this execution, the local commit is pending because Git `user.name` is missing. The existing email setting was left unchanged. After reviewing the staged files, supply your own name and commit locally:

```bash
git config --local user.name 'YOUR NAME'
git commit -m 'Implement and execute Hall-thruster stage-one experiments'
```

## Complete potential-profile study (2026-12-02)

The full suite is implemented in `src/full_project/` and `run_full_project.py`. It reuses the pinned benchmark, existing local Python 3.11.15 environment and checksum-verified data. Stage-one scripts/results and their historical scores are preserved. The new study predicts potential only, in volts; its scores are separate from the five-field stage-one headline.

Completed study: **`potential_v1_20261202`**.

- [Full report, CRISP-DM/primitives mapping, IEEE paper and 20-minute talk outlines](reports/full_project/potential_v1_20261202/full_project_summary.md)
- [All main/supplementary figures, PNG and vector PDF](reports/full_project/potential_v1_20261202/figures/)
- [Result tables](results/full_project/potential_v1_20261202/tables/)
- [Frozen protocol](results/full_project/potential_v1_20261202/frozen_protocol.json) and [artifact verification](results/full_project/potential_v1_20261202/artifact_verification.json)

One-command reproduction/resume from the existing project root:

```bash
.venv/bin/python -B run_full_project.py --all --resume
```

Individual stages, in execution order:

```bash
.venv/bin/python -B run_full_project.py --stage audit --resume
.venv/bin/python -B run_full_project.py --stage develop --resume
.venv/bin/python -B run_full_project.py --stage freeze --resume
.venv/bin/python -B run_full_project.py --stage final --resume
.venv/bin/python -B run_full_project.py --stage analyze --resume
.venv/bin/python -B run_full_project.py --stage report --resume
```

The full workflow actually ran: 360 requested tuning evaluations, 96 controlled-support requests and 138 focused-ablation requests deduplicated to **474 unique development evaluations**; 20 main official full-training fits, 120 genuine repeated-subset model fits and 3 matched-k controls yielded 263 final evaluation artifacts. All 737 saved evaluations passed verification. The repeated fits each evaluate validation and test cases using the same fitted model. Numerical-library threads are one and no packages were added.

The protected development pool has **7,784** D1/D5/D6-common training keys and excludes the union of all selected tests. The old pilot used 174 D6 test rows in fitting and 12 in validation; D6 is therefore a secondary exploratory extension. The audit distinguishes that exposure from stage-one integrity checks and the five-field mean baseline. No old pilot fitting/validation keys overlap D5 test keys.

Selection used equal-weight means over three gap realizations × two fitting budgets (2,400/4,800). It selected global ridge α=1e-5, inverse-distance kNN k=6, and local linear k=16/λ=1e-4. Those choices were frozen before the new final-target reads and were not replaced after ablations or test results. D5 mean potential errors were 4.475720% versus 0.856125%; the primary paired difference is 3.619595 percentage points, BCa 95% interval [3.498373, 3.748275]. The matched-k comparison agrees. These conditional numerical results do not guarantee physically plausible individual curves.

Every completed evaluation has a split/config/source hash, output paths and wall time. Prediction archives include composite-key identifiers, fields, units and the grid; `tables/final_run_registry.csv` maps each artifact to partition/model/fitting budget/seed/evaluation role. `tables/run_completion_inventory.csv` records explicit per-run configuration hashes. Matching completed stages/runs are reused after artifact checks. A changed numerical definition requires a new study ID; changed frozen configurations are rejected. Failed commands/runs preserve status and traceback evidence.

Oversized `runs/` prediction/neighbor archives, `bundles/` controlled reference arrays, the 12 MB `development_splits.json`, and the large concatenated official local per-run table remain on disk and are excluded from Git. Exact final split keys are also in the tracked frozen protocol. To regenerate excluded development splits, all keyed predictions/errors and every main table/figure after a Git-only checkout, use a new artifact ID:

```bash
.venv/bin/python -B run_full_project.py --all --resume --study-id potential_v1_20261202_reproduction
```

This repeats the same declared design; it does not supply independent new confirmatory evidence. The archived completed study is preserved. The runner reports missing/corrupt completed outputs explicitly instead of silently treating a completion marker as successful regeneration. Caches, raw data, `.venv` and the official checkout remain excluded as before.

Table/figure map: T1 `partition_sizes.csv` and exposure/overlap tables; T2 `official_full_training.csv`; T3 `paired_comparisons.csv`; T4 `five_subset_summary.csv`; T5 `ablation_summary.csv`, `local_error_summary.csv`, `timing_summary.csv` and related diagnostic tables. F1 covers input geometry, F2 official scarcity, F3 support removal, F4 sensitivity, F5 distance groups, F6 distributions/objective profiles including historical run 32, and F7 accuracy/cost. All are generated from actual arrays using Matplotlib, with PNG/PDF pairs.

A documented reporting/orchestration amendment expanded prose, added explicit run hashes and checked resume artifacts; all analysis algorithms, numerical source, frozen protocol, model configurations, predictions and measured results were verified unchanged. Its prior/new source hashes are in `reporting_amendment.json`. Saved figures were visually inspected, including unfavorable local-linear cases. The report does not infer physical violations from positive residuals or neighbor-envelope excursions.

Remaining course work: the author must actually read and cite 10–15 relevant references, finish the paper and final talk, include an accurate AI-use statement, and provide the private-repository link/collaborator evidence. Existing remote configuration can be inspected locally but does not prove repository privacy or access. This execution makes no remote or collaborator changes.


## Coverage and official-realization extension (2026-12-13)

Completed study: **`potential_v2_coverage_realizations`**, a frozen-configuration robustness analysis over D1, D2h, D2q, D3, D4, D5 and D6, using all ten released realizations. The original stage-one and `potential_v1_20261202` artifacts remain byte-for-byte unchanged. The extension reuses the existing Python 3.11 environment, datasets, benchmark v1.0.0 and tested numerical models; it performs no new tuning or original-suite rerun.

- [Complete report, seven-condition mean ± SD tables, IEEE paragraph, caption and one-slide interpretation](reports/full_project/potential_v2_coverage_realizations/coverage_realizations_summary.md)
- [F8: unified four-method comparison](reports/full_project/potential_v2_coverage_realizations/figures/F8_all_partition_comparison.png), [linear two-method version](reports/full_project/potential_v2_coverage_realizations/figures/F8_local_methods_comparison.png), [F9: split robustness](reports/full_project/potential_v2_coverage_realizations/figures/F9_realization_robustness.png)
- [F10 D3 examples](reports/full_project/potential_v2_coverage_realizations/figures/F10_D3_extrapolation_examples.png) and [F10 D4 examples](reports/full_project/potential_v2_coverage_realizations/figures/F10_D4_extrapolation_examples.png); every figure also has vector PDF/SVG and a 300-dpi PNG.
- [All result tables](results/full_project/potential_v2_coverage_realizations/tables/), [extension protocol](results/full_project/potential_v2_coverage_realizations/extension_protocol.json), [manifest schema](results/full_project/potential_v2_coverage_realizations/manifest_schema.md), [numerical verification](results/full_project/potential_v2_coverage_realizations/artifact_verification.json).

All **350 evaluations** completed with zero failures: 280 primary evaluations plus 70 matched-neighbor controls, comprising **327 new full prediction batches and 23 provenance-verified realization-0 reuses**. Every result retains composite simulation IDs, training-only scaling, all 202 potential positions, official whole-profile/acceleration metrics, hashes and completion status. Saved prediction batches are retained locally under the new study's `runs/` directory and excluded from Git.

Local linear wins 60/70 realization-level mean comparisons against tuned kNN, with the same win count against matched kNN. Mean per-realization relative reductions versus tuned/matched kNN [%] are D1 67.55/66.46, D2h 64.62/64.62, D2q 62.45/63.54, D3 38.19/45.38, **D4 −91.10/−84.07**, D5 82.83/82.91, and D6 66.08/62.60. D5 and D6 each favor local linear in all ten realizations. D3 improves in all ten; D4 worsens in all ten. Severe high-field local-linear tails remain visible and were not retuned away. The original D5 realization-0 prespecified primary result is preserved separately.

Equal-weight means and sample SDs describe the ten official realization-level means; SD is not a confidence interval. Additional tests overlap prior development, fitting and each other. The release also keeps D2h/D2q's test set and D1-r0 parent fitting set fixed, while D1 redraws its own split. Thus D1/D2 same-realization nesting and test equality do not hold for IDs 1–9. All released memberships were retained, with the qualification audited explicitly. Gap geometry was recovered only after the unchanged official builder reproduced every released train/test membership. D5/D6 differences do not isolate a causal effect of gap count.

Run or verify/resume this extension from the existing project root:

```bash
.venv/bin/python -B run_coverage_realizations.py --all --resume
```

Stages are `audit`, `freeze`, `evaluate`, `analyze`, `report`, and `verify`; use `--stage NAME --resume` for one stage. This command reuses verified completed work in the current checkout. Large prediction/neighbor/reference bundles, verbose manifest CSV copies and historical-role key JSON remain on disk outside Git; exact official membership is also retained in the compact tracked `manifests/official_membership.npz`. A Git-only checkout needs the existing data, environment and historical study artifacts before running; completion markers cannot substitute for missing prediction bundles. No new dependencies were installed and no remote settings were changed or pushed.

The presentation-only revision preserves the initial figures/report locally, exposes the complete D5 mean−SD endpoint using a clearly labeled symmetric-log main axis and a linear companion, and improves annotation spacing. Protocol, numerical code, predictions, metrics and table hashes remain unchanged; see `presentation_revision.json` and `deliverable_verification.json` in the new result directory.

The extension AI-use record is [ai_log_coverage_extension.md](ai_log_coverage_extension.md). The current deletion of `ai_log.md` is preserved pending the requested clarification.
