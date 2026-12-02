"""Post-freeze diagnostics, conditional uncertainty, timing, figures and report."""
from __future__ import annotations

from .common import *
from .experiments import arrays_for, error_artifacts
from .models import Model
import resource
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import pandas as pd
from scipy import stats

STYLE = {"M0": ("0.65", ":", "v"), "M1": ("0.4", "-.", "^"), "M2": ("0.15", "--", "o"), "M3": ("black", "-", "s")}
LABEL = {"M0": "Mean profile", "M1": "Global ridge", "M2": "Tuned kNN", "M3": "Local linear", "M2_matched": "Matched-k kNN"}


def load_table(study, name):
    return pd.read_csv(study.root / "tables" / name)


def per_run(study, run_id):
    return pd.read_csv(study.root / "runs" / run_id / "per_run.csv")


def prediction(study, run_id):
    with np.load(study.root / "runs" / run_id / "predictions.npz", allow_pickle=False) as a:
        return a["predictions"][:, 0]


def paired(a, b):
    np.testing.assert_array_equal(a[["source_dataset", "run_id"]].to_numpy(), b[["source_dataset", "run_id"]].to_numpy())
    return a.relative_l2_percent.to_numpy() - b.relative_l2_percent.to_numpy()


def interval(a, b, seed):
    with warnings.catch_warnings(record=True) as caught:
        result = stats.bootstrap((a, b), statistic=lambda x, y, axis: np.mean(x - y, axis=axis),
            paired=True, vectorized=True, n_resamples=2000, confidence_level=.95, method="BCa",
            batch=200, rng=np.random.default_rng(seed))
    low, high = float(result.confidence_interval.low), float(result.confidence_interval.high)
    method = "paired BCa, 2000 run resamples"
    if not np.isfinite([low, high]).all():
        # Preserve the genuine degeneracy and declare fallback, never invent bounds.
        result = stats.bootstrap((a, b), statistic=lambda x, y, axis: np.mean(x - y, axis=axis), paired=True,
            vectorized=True, n_resamples=2000, confidence_level=.95, method="percentile", batch=200, rng=np.random.default_rng(seed))
        low, high = float(result.confidence_interval.low), float(result.confidence_interval.high)
        method = "paired percentile fallback after BCa degeneracy"
    return low, high, method, "; ".join(str(w.message) for w in caught)


def summarize_diagnostics(frame, partition, model, **extra):
    row = {"partition": partition, "model": model, "denominator": len(frame),
        "mean_error_percent": frame.relative_l2_percent.mean(), "median_error_percent": frame.relative_l2_percent.median(),
        "O_plus_median_V": frame.O_plus_V.median(), "O_plus_p95_V": frame.O_plus_V.quantile(.95), "O_plus_max_V": frame.O_plus_V.max(),
        "window_mae_V": frame.window_mae_V.mean(), "window_relative_l2_percent": frame.window_relative_l2_percent.mean(),
        "upward_prediction_mean_V": frame.upward_prediction_V.mean(), "upward_truth_mean_V": frame.upward_truth_V.mean(),
        "excess_upward_median_V": frame.excess_upward_V.median(), "excess_upward_p95_V": frame.excess_upward_V.quantile(.95),
        "excess_upward_max_V": frame.excess_upward_V.max(), "excess_upward_gt_1e-8V_count": int((frame.excess_upward_V > 1e-8).sum()), **extra}
    for threshold in (10, 20, 50):
        row[f"O_plus_gt_{threshold}V_count"] = int((frame.O_plus_V > threshold).sum())
        row[f"O_plus_gt_{threshold}V_percent"] = 100 * (frame.O_plus_V > threshold).mean()
    for col in ("above_neighbor_envelope_V", "below_neighbor_envelope_V"):
        if col in frame:
            row[col + "_max"] = frame[col].max()
            row[col + "_gt_1e-8_count"] = int((frame[col] > 1e-8).sum())
    return row


def paired_tables(study, full):
    rows = []
    for partition in PARTITIONS:
        subset = full[full.partition == partition].set_index("model")
        for comparison in ["M2"] + (["M2_matched"] if "M2_matched" in subset.index else []):
            a, b = per_run(study, subset.loc[comparison, "run_id"]), per_run(study, subset.loc["M3", "run_id"])
            delta = paired(a, b)
            low, high, method, warning = interval(a.relative_l2_percent.to_numpy(), b.relative_l2_percent.to_numpy(), BASE_CONFIG["bootstrap_seed"])
            rows.append({"partition": partition, "comparison": f"{comparison}-M3", "n": len(delta), "mean_difference_pp": delta.mean(),
                "ci95_low_pp": low, "ci95_high_pp": high, "bootstrap_method": method, "bootstrap_seed": BASE_CONFIG["bootstrap_seed"], "warnings": warning,
                "win_fraction_M3": float((delta > 1e-10).mean()), "tie_fraction": float((np.abs(delta) <= 1e-10).mean()),
                "loss_fraction_M3": float((delta < -1e-10).mean()),
                "relative_mean_error_reduction_percent": float(100 * delta.mean() / a.relative_l2_percent.mean()),
                "reduction_denominator": "comparison kNN mean whole-profile relative L2 error", "primary": partition == "D5" and comparison == "M2"})
    save_table(study.root / "tables/paired_comparisons.csv", rows)
    return pd.DataFrame(rows)


def repeated_tables(study, repeats):
    rows = []
    for (partition, budget, model), group in repeats.groupby(["partition", "fitting_budget", "model"]):
        val, test = group[group.evaluation == "validation"], group[group.evaluation == "test"]
        assert len(val) == len(test) == 5 and test.fitting_count.nunique() == 1
        rows.append({"partition": partition, "fitting_budget": budget, "model": model, "n_fitted_models": 5,
            "fit_count": int(test.fitting_count.iloc[0]), "validation_count": 200, "test_count": 1200,
            "validation_mean_percent": val.mean_error_percent.mean(), "validation_sample_std_percent": val.mean_error_percent.std(ddof=1),
            "test_mean_percent": test.mean_error_percent.mean(), "test_sample_std_percent": test.mean_error_percent.std(ddof=1)})
    save_table(study.root / "tables/five_subset_summary.csv", rows)
    pairs = []
    for (part, budget, seed, evaluation), group in repeats.groupby(["partition", "fitting_budget", "seed", "evaluation"]):
        by_model = group.set_index("model")
        delta = paired(per_run(study, by_model.loc["M2", "run_id"]), per_run(study, by_model.loc["M3", "run_id"]))
        pairs.append({"partition": part, "fitting_budget": budget, "seed": int(seed), "evaluation": evaluation,
                      "mean_difference_pp": delta.mean(), "win_fraction_M3": (delta > 1e-10).mean()})
    save_table(study.root / "tables/repeated_paired.csv", pairs)


def support_and_ablations(study):
    support = load_table(study, "support_removal.csv")
    pairs = []
    for (seed, budget, condition), group in support.groupby(["seed", "budget", "support"]):
        models = group.set_index("model")
        a, b = per_run(study, models.loc["M2", "run_id"]), per_run(study, models.loc["M3", "run_id"])
        delta = paired(a, b)
        pairs.append({"seed": seed, "budget": budget, "support": condition, "n_queries": len(delta),
            "paired_mean_difference_pp": delta.mean(), "paired_median_difference_pp": np.median(delta), "win_fraction_M3": (delta > 1e-10).mean(),
            "nearest_M3_mean": b.nearest_distance.mean(), "kth_M3_mean": b.kth_distance.mean()})
    save_table(study.root / "tables/support_paired.csv", pairs)
    ablations = load_table(study, "ablations.csv")
    aggregated = ablations.groupby(["ablation", "geometry", "model", "value"], dropna=False).agg(
        mean_error_percent=("mean_error_percent", "mean"), mean_error_realization_std=("mean_error_percent", "std"),
        p95_error_percent=("p95_error_percent", "mean"), O_plus_p95_V=("O_plus_p95_V", "mean"),
        excess_upward_p95_V=("excess_upward_p95_V", "mean"), conditions=("run_id", "size")).reset_index()
    save_table(study.root / "tables/ablation_summary.csv", aggregated)
    ranks = []
    for _, row in ablations[ablations.ablation == "regularization"].iterrows():
        frame = per_run(study, row.run_id)
        ranks.append({"seed": row.seed, "geometry": row.geometry, "lambda": row.value,
            "rank_below_5": int((frame["rank"] < 5).sum()), "n_queries": len(frame), "condition_median": frame.condition.median(),
            "condition_max": frame.condition.max(), "slope_norm_median": frame.slope_norm.median()})
    save_table(study.root / "tables/unregularized_rank_conditioning.csv", ranks)


def local_diagnostics(study, full):
    summaries, distance_rows, correlations, instances = [], [], [], []
    for partition in PARTITIONS:
        models = full[full.partition == partition].set_index("model")
        for method in ("M2", "M3"):
            frame = per_run(study, models.loc[method, "run_id"])
            summaries.append(summarize_diagnostics(frame, partition, method))
            enriched = frame.copy()
            enriched["partition"], enriched["model"], enriched["fitting_budget"], enriched["seed"] = partition, method, "official_full", "none"
            instances.append(enriched)
            for variable in ("nearest_distance", "kth_distance", "slope_norm", "negative_weight_mass"):
                if variable not in frame or frame[variable].nunique() < 2:
                    continue
                for outcome in ("relative_l2_percent", "O_plus_V", "above_neighbor_envelope_V"):
                    rho = stats.spearmanr(frame[variable], frame[outcome]).statistic if frame[outcome].nunique() > 1 else 0.
                    correlations.append({"partition": partition, "model": method, "input_or_fit_diagnostic": variable,
                                         "outcome": outcome, "spearman_rho": rho, "n": len(frame), "interpretation": "descriptive association, not causal"})
        if "M2_matched" in models.index:
            a = per_run(study, models.loc["M2_matched", "run_id"])
            b = per_run(study, models.loc["M3", "run_id"])
            practical = per_run(study, models.loc["M2", "run_id"])
            delta = paired(a, b)
            paired(practical, b)
            distance = b.nearest_distance.to_numpy()
            boundaries = np.quantile(distance, [.25, .5, .75], method="linear")
            groups = np.searchsorted(boundaries, distance, side="right")
            for group in range(4):
                selected = groups == group
                assert selected.any()
                distance_rows.append({"partition": partition, "quartile": group + 1, "n": int(selected.sum()),
                    "nearest_distance_min": distance[selected].min(), "nearest_distance_max": distance[selected].max(), "nearest_distance_mean": distance[selected].mean(),
                    "matched_mean_difference_pp": delta[selected].mean(), "M3_mean_error_percent": b.relative_l2_percent.to_numpy()[selected].mean(),
                    "practical_mean_difference_pp": (practical.relative_l2_percent.to_numpy() - b.relative_l2_percent.to_numpy())[selected].mean(),
                    "input_only_quantile_boundaries": canonical(boundaries.tolist())})
    save_table(study.root / "tables/local_error_summary.csv", summaries)
    save_table(study.root / "tables/official_local_per_run.csv", pd.concat(instances, ignore_index=True))
    save_table(study.root / "tables/distance_quartiles.csv", distance_rows)
    save_table(study.root / "tables/diagnostic_associations.csv", correlations)
    return pd.DataFrame(summaries)


def historical_pilot(study):
    path = ROOT / "results/stage1/pilot_predictions.npz"
    if not path.exists():
        save_json(study.root / "historical_pilot_analysis.json", {"available": False, "message": "Original arrays absent; no frequency inferred from one plot"})
        return
    data = study.data("final")
    with (ROOT / "results/stage1/pilot_split.csv").open(newline="") as f:
        split = list(csv.DictReader(f))
    keys = {part: [RunKey(r["source_dataset"], int(r["run_id"])) for r in split if r["split"] == part] for part in ("train", "validation")}
    x, y, _ = arrays_for(data, keys["train"])
    q, _, _ = arrays_for(data, keys["validation"])
    summaries, rows = [], []
    with np.load(path, allow_pickle=False) as a:
        z, truth = a["z"], a["truth"]
        np.testing.assert_array_equal(a["run_ids"], [k.run_id for k in keys["validation"]])
        for method, name in (("M2", "knn"), ("M3", "local_linear")):
            model = Model(x, y, {"model": method, "k": 32, "lambda": .001, "weighting": "inverse"})
            fresh, info = model.predict(q, diagnostics=True, effective=True)
            saved = a[name]
            np.testing.assert_allclose(fresh, saved, rtol=1e-10, atol=1e-8)
            summary, columns = error_artifacts(study, saved, truth, z, info)
            frame = pd.DataFrame([{**key.as_dict(), **{col: value[i] for col, value in columns.items()}} for i, key in enumerate(keys["validation"])])
            summaries.append(summarize_diagnostics(frame, "historical_pilot", method, fitting_count=2000, k=32, ridge=.001 if method == "M3" else 0.))
            rows.append(frame.assign(model=method))
            if method == "M3":
                index = next(i for i, key in enumerate(keys["validation"]) if key.run_id == 32)
                detail = {"available": True, "historical_configuration": {"k": 32, "lambda": .001, "fit_count": 2000, "validation_count": 200},
                    "run32_O_plus_V": float(frame.O_plus_V.iloc[index]), "run32_O_plus_percentile_non_strict_ECDF": float(100 * (frame.O_plus_V <= frame.O_plus_V.iloc[index]).mean()),
                    "run32_error_percent": float(frame.relative_l2_percent.iloc[index]), "run32_error_percentile_non_strict_ECDF": float(100 * (frame.relative_l2_percent <= frame.relative_l2_percent.iloc[index]).mean()),
                    "scope": "original saved predictions, keys and configuration; not the new development split"}
                save_json(study.root / "historical_pilot_analysis.json", detail)
                np.savez_compressed(study.root / "bundles/historical_pilot_diagnostics.npz", **info)
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.plot(z * 1000, truth[index], color="black", label="True")
                ax.plot(z * 1000, a["knn"][index], color=".5", linestyle="--", label="Historical kNN")
                ax.plot(z * 1000, saved[index], color="black", linestyle="-.", label="Historical local linear")
                ax.axvline(25, color=".7", linestyle=":")
                ax.set(xlabel="Axial position [mm]", ylabel="Potential [V]", title="Historical run 32 · original 200-case pilot")
                ax.legend(frameon=False)
                save_figure(study, fig, "F6_historical_run32")
    save_table(study.root / "tables/historical_pilot_local_errors.csv", pd.concat(rows, ignore_index=True))
    save_table(study.root / "tables/historical_pilot_summary.csv", summaries)


def measure_timing(study, full):
    path = study.root / "tables/timing_summary.csv"
    if path.exists():
        return load_table(study, "timing_summary.csv")
    protocol = study.check_freeze()
    data = study.data("final")
    key_table = decode(protocol["composite_key_table"])
    samples, summary_rows = [], []
    for partition in ("D1", "D5", "D6"):
        split = protocol["final_splits_key_table_indices"][f"{partition}_full"]
        fit = [key_table[i] for i in split["fit"]]
        query = [key_table[i] for i in split["test"]]
        x, y, _ = arrays_for(data, fit)
        q, _, _ = arrays_for(data, query)
        models, preparation = {}, {}
        configs = dict(protocol["selected"])
        matched = {"model": "M2", "k": configs["M3"]["k"], "weighting": "inverse"}
        if matched != configs["M2"]:
            configs["M2_matched"] = matched
        for name, cfg in configs.items():
            start = time.perf_counter()
            models[name] = Model(x, y, cfg)
            preparation[name] = time.perf_counter() - start
        order = list(models)
        observed = {name: [] for name in order}
        for repeat in range(12):
            methods = order if repeat % 2 == 0 else list(reversed(order))
            for name in methods:
                start = time.perf_counter()
                values, _ = models[name].predict(q)
                duration = time.perf_counter() - start
                if repeat >= 2:
                    observed[name].append(duration)
                    samples.append({"partition": partition, "model": name, "measured_repeat": repeat - 2,
                                    "order_position": methods.index(name), "batch_queries": len(q), "seconds": duration})
                if repeat == 0:
                    row = full[(full.partition == partition) & (full.model == name)].iloc[0]
                    np.testing.assert_allclose(values, prediction(study, row.run_id), rtol=1e-10, atol=1e-8)
        for name, times in observed.items():
            median = float(np.median(times))
            q25, q75 = np.percentile(times, [25, 75])
            summary_rows.append({"partition": partition, "model": name, "batch_queries": len(q), "warmups": 2, "measured_calls": 10,
                "median_batch_seconds": median, "batch_q25_seconds": q25, "batch_q75_seconds": q75, "batch_IQR_seconds": q75 - q25,
                "queries_per_second": len(q) / median, "amortized_ms_per_query": median / len(q) * 1000,
                "preparation_seconds": preparation[name], "retained_model_bytes": models[name].retained_bytes(),
                "storage_definition": "retained NumPy buffers plus packed cKDTree native-node/indices/bounds buffers; excludes allocator/Python object overhead, not process RSS"})
    save_table(study.root / "tables/timing_samples.csv", samples)
    save_table(path, summary_rows)
    save_json(study.root / "timing_conditions.json", {"at": now(), "environment": read_json(study.root / "environment.json"),
        "batch_scope": "1200-query batch; two warmups and ten measured real-search calls, forward/reverse order alternating; no cached neighbors; excludes scoring/I/O",
        "max_process_RSS_kib_including_data_and_analysis": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "not_single_request_latency": True, "no_cross_hardware_simulator_speedup_claim": True})
    return pd.DataFrame(summary_rows)


def save_figure(study, fig, name):
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(study.report / "figures" / f"{name}.{suffix}", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def coverage_figure(study):
    design = read_json(study.root / "development_splits.json")
    with np.load(study.root / "bundles/input_metadata.npz", allow_pickle=False) as a:
        x = (a["inputs"] - a["lower"]) / (a["upper"] - a["lower"])
    pool = decode(design["pool"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    coverage_rows = []
    for ax, seed in zip(axes, (42, 43, 44)):
        split = design["splits"][f"gap_{seed}_{design['budgets'][-1]}"]
        fit, query = decode(split["fit"]), decode(split["query"])
        f, q = [k.run_id for k in fit], [k.run_id for k in query]
        ax.scatter(x[f, 0], x[f, 2], s=2, color=".65", alpha=.25, label="Fit exterior to 4-D box")
        ax.scatter(x[q, 0], x[q, 2], s=8, color="black", marker="x", label="200 interior queries")
        box = design["boxes"][str(seed)]
        center, h = np.array(box["center"]), box["half_width"]
        ax.add_patch(Rectangle((center[0] - h, center[2] - h), 2 * h, 2 * h, fill=False, color="black", linewidth=1))
        ax.set(title=f"Seed {seed} · 2-D projection", xlabel="Normalized anode voltage", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.15)
        for dim, name in enumerate(INPUTS):
            coverage_rows.append({"seed": seed, "input": name, "fit_normalized_min": x[f, dim].min(), "fit_normalized_max": x[f, dim].max(),
                "query_normalized_min": x[q, dim].min(), "query_normalized_max": x[q, dim].max(),
                "base_box_low": center[dim] - h, "base_box_high": center[dim] + h,
                "expanded_box_low": center[dim] - h - .05, "expanded_box_high": center[dim] + h + .05})
    axes[0].set_ylabel("Normalized pressure")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("F1 · Projections of input-only 4-D gaps; projected overlap does not imply full-dimensional support", fontsize=10)
    save_figure(study, fig, "F1_input_coverage")
    save_table(study.root / "tables/input_coverage.csv", coverage_rows)


def main_figures(study, full, timing):
    coverage_figure(study)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for method, (color, line, marker) in STYLE.items():
        values = full[(full.model == method) & full.partition.isin(["D1", "D2h", "D2q"])].sort_values("fitting_count")
        ax.plot(values.fitting_count, values.mean_error_percent, color=color, linestyle=line, marker=marker, label=LABEL[method])
    ax.set(xlabel="Official training rows", ylabel="Potential mean relative L2 [%]", title="F2 · Official scarcity curve · same 1200 D1 test cases", yscale="log", xticks=[2400, 4800, 9600])
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    save_figure(study, fig, "F2_official_scarcity")
    support = load_table(study, "support_removal.csv")
    budgets = sorted(support.budget.unique())
    conditions = ["nearby", "base", "expanded", "larger"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, budget in zip(axes, budgets):
        for method, (color, line, marker) in STYLE.items():
            values = support[(support.budget == budget) & (support.model == method)]
            means = [values[values.support == condition].mean_error_percent.mean() for condition in conditions]
            ax.plot(range(4), means, color=color, linestyle=line, marker=marker, label=LABEL[method])
            for j, condition in enumerate(conditions):
                cases = values[values.support == condition].sort_values("seed")
                ax.scatter(j + np.array([-.055, 0., .055]), cases.mean_error_percent, s=16, marker=marker, color=color, alpha=.45)
        ax.set(title=f"{budget} fitting rows · fixed queries per seed", xticks=range(4), xticklabels=["Nearby", "Base gap", "+0.025", "+0.050"], yscale="log", xlabel="Support exclusion (normalized 4-D half-width)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Potential mean relative L2 [%]")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("F3 · Support removal · small points show all three realizations", fontsize=11)
    save_figure(study, fig, "F3_controlled_support")
    ab = load_table(study, "ablation_summary.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for geometry, line in (("random", "--"), ("gap", "-")):
        for method, marker in (("M2", "o"), ("M3", "s")):
            values = ab[(ab.ablation == "neighborhood") & (ab.geometry == geometry) & (ab.model == method)].copy()
            values["k"] = values.value.astype(int)
            values = values.sort_values("k")
            for ax, field in ((axes[0, 0], "mean_error_percent"), (axes[1, 0], "p95_error_percent")):
                ax.plot(values.k, values[field], color="black" if method == "M3" else ".5", linestyle=line, marker=marker, label=f"{method} {geometry}")
        values = ab[(ab.ablation == "regularization") & (ab.geometry == geometry)].copy()
        values["ridge"] = values.value.astype(float)
        values = values.sort_values("ridge")
        for ax, field in ((axes[0, 1], "mean_error_percent"), (axes[1, 1], "p95_error_percent"), (axes[0, 2], "O_plus_p95_V"), (axes[1, 2], "excess_upward_p95_V")):
            ax.plot(values.ridge, values[field], color="black", linestyle=line, marker="o", label=geometry)
            ax.set_xscale("symlog", linthresh=1e-5)
    for ax in axes[:, 0]:
        ax.set_xlabel("k neighbors")
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128], labels=[8, 16, 32, 64, 128])
    for ax in axes[:, 1:].flat:
        ax.set_xlabel("Normalized local λ (zero included)")
    for ax, label in zip(axes.flat, ["Mean error [%]", "Mean error [%]", "Mean case-p95 positive residual [V]", "Case-p95 error [%]", "Case-p95 error [%]", "Mean case-p95 excess upward [V]"]):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=7)
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("F4 · Development sensitivity · three realizations, larger fitting budget; no reselection", fontsize=11)
    save_figure(study, fig, "F4_neighborhood_ridge_sensitivity")
    dist = load_table(study, "distance_quartiles.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, partition in zip(axes, ("D1", "D5", "D6")):
        group = full[full.partition == partition].set_index("model")
        a, b = per_run(study, group.loc["M2_matched", "run_id"]), per_run(study, group.loc["M3", "run_id"])
        delta = paired(a, b)
        ax.scatter(b.nearest_distance, delta, s=4, color=".65", alpha=.3)
        bins = dist[dist.partition == partition]
        ax.plot(bins.nearest_distance_mean, bins.matched_mean_difference_pp, "ko-", markersize=5)
        for _, row in bins.iterrows():
            ax.annotate(f"n={int(row.n)}", (row.nearest_distance_mean, row.matched_mean_difference_pp), xytext=(2, 5), textcoords="offset points", fontsize=7)
        ax.axhline(0, color="black", linewidth=.6, linestyle="--")
        ax.set(title=f"{partition}" + (" · exploratory" if partition == "D6" else ""), xlabel="Nearest standardized training distance", ylabel="Matched kNN − local error [pp]")
    fig.suptitle("F5 · Input-only distance quartiles · positive favors local linear; association is not causation", fontsize=10)
    save_figure(study, fig, "F5_error_difference_distance")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    group = full[full.partition == "D5"].set_index("model")
    for method, line in (("M2", "--"), ("M3", "-")):
        frame = per_run(study, group.loc[method, "run_id"])
        for ax, col in zip(axes, ("O_plus_V", "excess_upward_V")):
            values = np.sort(frame[col].to_numpy())
            ax.step(values, np.arange(1, len(values) + 1) / len(values), color="black", linestyle=line, label=LABEL[method])
            ax.set(ylabel="Empirical cumulative proportion", xlabel="Maximum positive residual [V]" if col == "O_plus_V" else "Excess upward variation [V]")
            ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("F6 · D5 local profile diagnostics · fixed 20–30 mm window; descriptive, not validity limits", fontsize=10)
    save_figure(study, fig, "F6_D5_local_distributions")
    fig, ax = plt.subplots(figsize=(8, 5))
    lines = {"D1": "-", "D5": "--", "D6": ":"}
    for partition, line in lines.items():
        subset = timing[(timing.partition == partition) & timing.model.isin(STYLE)]
        values = subset.merge(full[["partition", "model", "mean_error_percent"]], on=["partition", "model"])
        ax.plot(values.amortized_ms_per_query, values.mean_error_percent, color=".5", linestyle=line)
        for _, row in values.iterrows():
            ax.plot(row.amortized_ms_per_query, row.mean_error_percent, marker=STYLE[row.model][2], color="black", linestyle="none")
    handles = [Line2D([0], [0], color="black", marker=STYLE[m][2], linestyle="none", label=LABEL[m]) for m in STYLE]
    handles += [Line2D([0], [0], color=".5", linestyle=line, label=p) for p, line in lines.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8)
    ax.set(xscale="log", yscale="log", xlabel="Amortized ms/query (1200-query batch)", ylabel="Potential mean relative L2 [%]",
           title="F7 · Accuracy and CPU prediction cost · median of 10 measured calls")
    ax.grid(alpha=.2)
    save_figure(study, fig, "F7_accuracy_cost")


def representative_examples(study, full):
    data = study.data("final")
    examples = []
    for part in PARTITIONS:
        rows = full[full.partition == part].set_index("model")
        knn_id, local_id = rows.loc["M2", "run_id"], rows.loc["M3", "run_id"]
        a, b = per_run(study, knn_id), per_run(study, local_id)
        delta = paired(a, b)
        keys = [RunKey(s, int(i)) for s, i in b[["source_dataset", "run_id"]].itertuples(index=False, name=None)]
        median = b.relative_l2_percent.median()
        rules = {"typical_nearest_median": np.abs(b.relative_l2_percent.to_numpy() - median),
                 "largest_paired_improvement": -delta, "largest_paired_degradation": delta,
                 "largest_positive_residual": -b.O_plus_V.to_numpy()}
        choices = {}
        for rule, values in rules.items():
            chosen = min(range(len(keys)), key=lambda i: (values[i], keys[i]))
            choices.setdefault(chosen, []).append(rule)
        pred_knn, pred_local = prediction(study, knn_id), prediction(study, local_id)
        with np.load(study.root / "runs" / local_id / "local_diagnostics.npz", allow_pickle=False) as diag:
            training_keys = [RunKey(s, int(i)) for s, i in zip(diag["training_source_datasets"], diag["training_run_ids"])]
            fig, axes = plt.subplots(2, 2, figsize=(10, 7))
            neighbor_profiles, neighbor_ids, case_ids = [], [], []
            for ax, (i, reasons) in zip(axes.flat, choices.items()):
                key = keys[i]
                _, true, _ = arrays_for(data, [key])
                chosen_neighbors = diag["neighbor_indices"][i]
                neighbor_keys = [training_keys[j] for j in chosen_neighbors]
                _, neighbor_y, _ = arrays_for(data, neighbor_keys)
                np.testing.assert_allclose(neighbor_y.min(axis=0), diag["envelope_min"][i], rtol=0, atol=0)
                np.testing.assert_allclose(neighbor_y.max(axis=0), diag["envelope_max"][i], rtol=0, atol=0)
                ax.fill_between(data["z"] * 1000, diag["envelope_min"][i], diag["envelope_max"][i], color=".9", label="M3 actual neighbor envelope")
                ax.plot(data["z"] * 1000, true[0], color="black", linewidth=1.8, label="True")
                ax.plot(data["z"] * 1000, pred_knn[i], color=".4", linestyle="--", label="Tuned kNN")
                ax.plot(data["z"] * 1000, pred_local[i], color="black", linestyle="-.", label="Local linear")
                ax.axvline(25, color=".6", linestyle=":")
                ax.set(title=f"run {key.run_id} · Δ={delta[i]:+.2f} pp\n" + ", ".join(r.replace("largest_", "").replace("_", " ") for r in reasons),
                       xlabel="Axial position [mm]", ylabel="Potential [V]")
                ax.grid(alpha=.15)
                examples.append({"partition": part, **key.as_dict(), "rules": ";".join(reasons), "M2_error_percent": a.relative_l2_percent.iloc[i],
                    "M3_error_percent": b.relative_l2_percent.iloc[i], "paired_difference_pp": delta[i], "O_plus_V": b.O_plus_V.iloc[i],
                    "neighbor_count": len(neighbor_keys), "illustration_not_prevalence_estimate": True})
                neighbor_profiles.append(neighbor_y)
                neighbor_ids.append([k.run_id for k in neighbor_keys])
                case_ids.append(key.run_id)
            for ax in list(axes.flat)[len(choices):]:
                ax.set_visible(False)
            axes.flat[0].legend(frameon=False, fontsize=6)
            fig.suptitle(f"{part} · objective examples include unfavorable cases" + (" · exploratory historical exposure" if part == "D6" else ""), fontsize=11)
            save_figure(study, fig, f"F6_profiles_{part}")
            np.savez_compressed(study.root / "bundles" / f"example_neighbors_{part}.npz", query_run_ids=np.array(case_ids),
                neighbor_run_ids=np.array(neighbor_ids), neighbor_source_dataset=np.array(CORE), neighbor_potential=np.array(neighbor_profiles), z=data["z"], potential_unit=np.array("V"))
    save_table(study.root / "tables/representative_examples.csv", examples)


def verify_artifacts(study):
    protocol = study.check_freeze()
    for rel, expected in read_json(study.root / "stage1_preservation.json").items():
        assert file_hash(ROOT / rel) == expected, f"Stage-one evidence modified: {rel}"
    for rel, expected in protocol["benchmark"]["official_file_sha256"].items():
        assert file_hash(BENCHMARK / rel) == expected
    registry = load_table(study, "final_run_registry.csv")
    assert len(registry) == 263
    key_table = decode(protocol["composite_key_table"])
    data = study.data("final")
    for _, row in registry.iterrows():
        split = protocol["final_splits_key_table_indices"][row.split_id]
        keys = [key_table[i] for i in split[row.evaluation]]
        _, truth, _ = arrays_for(data, keys)
        values = prediction(study, row.run_id)
        errors = study.metrics.relative_l2(values[:, None], truth[:, None])[:, 0] * 100
        frame = per_run(study, row.run_id)
        np.testing.assert_array_equal(frame.run_id, [k.run_id for k in keys])
        np.testing.assert_allclose(errors, frame.relative_l2_percent, rtol=1e-12, atol=1e-11)
        np.testing.assert_allclose(errors.mean(), row.mean_error_percent, rtol=1e-12, atol=1e-11)
    run_count, failures = 0, []
    for path in sorted((study.root / "runs").glob("*/status.json")):
        status = read_json(path)
        if status["status"] != "complete":
            failures.append(str(path.relative_to(study.root)))
            continue
        for name, expected in status["artifact_hashes"].items():
            assert file_hash(path.parent / name) == expected
        run_count += 1
    assert not failures
    files = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": file_hash(p)}
             for base in (study.root / "tables", study.report / "figures") for p in sorted(base.iterdir()) if p.is_file()}
    save_json(study.root / "artifact_verification.json", {"passed": True, "at": now(), "verified_completed_runs": run_count,
        "frozen_final_registry_rows": len(registry), "all_saved_final_metrics_recomputed": True, "stage1_unchanged": True,
        "official_code_unchanged": True, "frozen_protocol_unchanged": True, "nonfinite_or_failure_count": 0, "artifacts": files})


def analyze(study):
    assert (study.root / "final_complete.json").exists()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42})
    full = load_table(study, "official_full_training.csv")
    repeated_tables(study, load_table(study, "repeated_fits.csv"))
    paired_tables(study, full)
    support_and_ablations(study)
    local_diagnostics(study, full)
    timing = measure_timing(study, full)
    main_figures(study, full, timing)
    representative_examples(study, full)
    historical_pilot(study)
    verify_artifacts(study)
    print("Analysis complete: paired BCa intervals, subset variability, local/distance diagnostics, real-search timing, PNG/PDF figures and artifact verification", flush=True)


def markdown(frame, columns=None, digits=4):
    frame = frame[columns] if columns else frame
    def value(v):
        if pd.isna(v):
            return "—"
        if isinstance(v, (float, np.floating)):
            return f"{v:.{digits}f}"
        return str(v).replace("|", "/")
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(value(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *body])


def report(study):
    verification = read_json(study.root / "artifact_verification.json")
    assert verification["passed"]
    full = load_table(study, "official_full_training.csv")
    main = full[full.model.isin(STYLE)]
    pairs = load_table(study, "paired_comparisons.csv")
    primary = pairs[(pairs.partition == "D5") & (pairs.comparison == "M2-M3")].iloc[0]
    matched = pairs[(pairs.partition == "D5") & (pairs.comparison == "M2_matched-M3")].iloc[0]
    selection = read_json(study.root / "selected_configs.json")
    development = read_json(study.root / "development_complete.json")
    audit_record = read_json(study.root / "audit.json")
    historical = read_json(study.root / "historical_pilot_analysis.json")
    local = load_table(study, "local_error_summary.csv")
    timing = load_table(study, "timing_summary.csv")
    subset = load_table(study, "five_subset_summary.csv")
    support = load_table(study, "support_removal.csv")
    support_means = support.groupby(["budget", "support", "model"]).mean_error_percent.mean().reset_index()
    scores = main.pivot(index="model", columns="partition", values="mean_error_percent").reindex(index=list(STYLE), columns=list(PARTITIONS))
    inventory = []
    for path in sorted((study.root / "runs").glob("*/status.json")):
        status = read_json(path)
        definition = status["definition"]
        inventory.append({"run_id": path.parent.name, "config_hash": digest(definition["config"]), "split_hash": definition["split_hash"],
            "source_hash": definition["numerical_source_hash"], "phase": definition["phase"], "status": status["status"],
            "wall_seconds": status["wall_seconds"], "output_paths_json": canonical(status["output_paths"])})
    save_table(study.root / "tables/run_completion_inventory.csv", inventory)
    large = int(max(development["actual_budgets"]))
    support_lookup = support_means.set_index(["budget", "support", "model"])["mean_error_percent"]
    d5_local = local[(local.partition == "D5") & (local.model == "M3")].iloc[0]
    d5_knn = local[(local.partition == "D5") & (local.model == "M2")].iloc[0]
    d5_timing = timing[timing.partition == "D5"].set_index("model")
    cost_ratio = d5_timing.loc["M3", "amortized_ms_per_query"] / d5_timing.loc["M2", "amortized_ms_per_query"]
    negative_examples = load_table(study, "representative_examples.csv")
    d5_failure = negative_examples[(negative_examples.partition == "D5") & negative_examples.rules.str.contains("largest_paired_degradation")].iloc[0]
    for record in ("21986782", "22758006"):
        meta = read_json(ROOT / "results/stage1" / f"zenodo_{record}.json")
        save_json(study.root / f"citation_{record}.json", {"doi": meta.get("doi"), "metadata": meta["metadata"]})
    answer = "supports the prespecified numerical hypothesis" if primary.mean_difference_pp > 0 else "does not support the prespecified numerical hypothesis"
    interval_interpretation = "The paired interval lies entirely above zero." if primary.ci95_low_pp > 0 else "The paired interval includes zero." if primary.ci95_high_pp >= 0 else "The paired interval lies entirely below zero."
    sources = f"../../../results/full_project/{study.id}"
    lines = [f"# Full Hall-thruster potential study: {study.id}", "", f"Completed analysis recorded {now()}. Root: `{ROOT}`. CPU, one numerical-library thread. No new dependencies were required.", "",
        f"Source evidence: [T1 partition/exposure audit]({sources}/tables/partition_sizes.csv), "
        f"[T2 full-training results]({sources}/tables/official_full_training.csv), "
        f"[T3 paired contrasts]({sources}/tables/paired_comparisons.csv), "
        f"[T4 five-subset results]({sources}/tables/five_subset_summary.csv), "
        f"[T5 local errors]({sources}/tables/local_error_summary.csv), "
        f"[T5 timing]({sources}/tables/timing_summary.csv), "
        f"[ablations]({sources}/tables/ablation_summary.csv), "
        f"[controlled support]({sources}/tables/support_removal.csv), "
        f"[frozen protocol]({sources}/frozen_protocol.json), "
        f"[verification]({sources}/artifact_verification.json). All figures below also have vector PDF versions in `figures/`.", "",
        "## Question, hypothesis and direct answer", "",
        "**Question:** When does regularized local linear regression improve Hall-thruster potential-profile prediction over distance-weighted kNN, and how do missing input-space regions and reduced training data affect error, local profile distortion and inference cost?", "",
        "**One falsifiable primary hypothesis:** the development-selected local linear model has lower mean potential relative L2 error than development-selected inverse-distance kNN on the fixed official D5 test cases. Primary Δ = mean error(kNN) − mean error(local linear), in percentage points; positive favors local linear.", "",
        f"**Answer:** this experiment {answer}: D5 Δ = **{primary.mean_difference_pp:.4f} pp**, 95% paired BCa interval **[{primary.ci95_low_pp:.4f}, {primary.ci95_high_pp:.4f}] pp**. {interval_interpretation} "
        f"The relative reduction is {primary.relative_mean_error_reduction_percent:.2f}% of the tuned-kNN mean error. This is a result for these fitted models and released simulator cases, not a general physical guarantee.", "",
        "## CRISP-DM mapping and proposal primitives", "",
        "| CRISP-DM phase | Concrete work and evidence |", "|---|---|",
        "| Business/research understanding | Fixed surrogate question, one D5 primary hypothesis and cost/distortion tradeoffs |",
        "| Data understanding | Release/provenance checks, composite-key overlap/exposure audit and grid/unit verification |",
        "| Data preparation | Protected P pool; input-only random/gap designs; train-only standardization; physical-unit targets |",
        "| Modeling | Four models, bounded equal local-candidate search, slope-only penalties and mathematical checks |",
        "| Evaluation | Frozen official batch, paired case bootstrap, genuine repeated subsets, controlled support and diagnostics |",
        "| Deployment/reproducibility | Versioned artifacts, resumable runner, figures/tables and local Git handoff; no deployed predictor |", "",
        "| Five-primitives proposal item | This study |", "|---|---|",
        "| Task-relevant data | Four operating inputs and 202-position potential [V], SPT-100 released simulator data |",
        "| Knowledge to mine | Relative strengths/failures of mean, global affine ridge, local averaging and local slope fits |",
        "| Background knowledge | Fixed official partitions, physical units, channel exit at 25 mm; no enforced monotonicity assumption |",
        "| Interestingness/evaluation measures | Whole-profile mean relative L2; paired Δ, upper tail, local residual/variation, inference cost |",
        "| Pattern presentation | Tables T1–T5, input coverage, scarcity/support curves, diagnostic distributions and objective examples |", "",
        "## Data, provenance and historical exposure (T1)", "",
        markdown(load_table(study, "partition_sizes.csv")), "",
        f"The protected development pool P contains **{audit_record['pool_count']:,}** composite keys: D1_train ∩ D5_train ∩ D6_train, excluding the union of all selected test sets. It is not intersected with D2h/D2q. "
        "Sources are joined by (source_dataset, integer run_id), with fixed official CSV membership authoritative. D2q ⊂ D2h ⊂ D1 training and shared D1 test keys were verified. "
        "Inputs are V_a [V], mdot [kg/s], P_b [Torr], B_hat [dimensionless]; target potential is in volts, on the unchanged common 202-point 0–80 mm grid.", "",
        audit_record["exposure_qualification"], "",
        "The archived benchmark is v1.0.0, commit `30d45b23b4fc444b95490a7d161d0f102da212e7`, DOI [10.5281/zenodo.22758006](https://doi.org/10.5281/zenodo.22758006). "
        "Data release 1.0.0 is DOI [10.5281/zenodo.21986782](https://doi.org/10.5281/zenodo.21986782), generated with HallThruster.jl v0.18.7, CC-BY-4.0. "
        "Fresh checksums passed for the four HDF5 files. Source hashes and stage-one artifact hashes remained unchanged. Citation metadata is saved as `citation_*.json`; no author reading is inferred from these records.", "",
        "**Historical stage one, separate evidence:** the five-field D1 mean baseline was 35.907216% (potential alone 25.976814%). It was verified from its saved interface and actual successful scorer log, not rerun. "
        "The old potential-only pilot used 2,000/200 cases, k=32, λ=.001, and mean errors 3.979003%/1.375853%. "
        "The five-field headline is never used as the denominator for a potential-only improvement.", "",
        "## Development, selection and frozen evaluation", "",
        f"Seeds 42/43/44 each define a 200-case random validation and a 200-case gap validation, with nested fitting budgets {development['actual_budgets']}. "
        "Boxes were built from normalized published physical-domain input coordinates, using the first feasible saved candidate center in [.3,.7]^4 and at least 400 base-box points. "
        "All inside points are excluded from base-gap fitting; extra inside cases form a withheld buffer. Expanded boxes checked largest-removal feasibility. "
        "The same saved priority order supplies every support condition and nested budget. See `development_splits.json`, `tables/geometry_candidates.csv`, `development_sizes.csv` and `input_coverage.csv` for exact realized counts/geometry.", "",
        "![F1 coverage](figures/F1_input_coverage.png)", "",
        "**Selection:** equal-weight average of six gap-validation mean errors (three realizations × two budgets). Six random scores are descriptive. "
        "M1 had five α values; M2 and M3 each had twelve candidates. Ties within 1e-10 percentage points use smaller k, then stronger local regularization. "
        "The selected-candidate development scores participated in selection and are not unbiased generalization estimates.", "",
        "```json", json.dumps(selection["selected"], indent=2), "```", "",
        f"Requested development evaluations: {development['tuning_requested_evaluations']} tuning, {development['support_requested_evaluations']} support, {development['ablation_requested_evaluations']} ablations; "
        f"**{development['unique_completed_runs']} unique** split/config computations, {development['deduplicated_references']} duplicate references reused. "
        f"Recorded unique-run wall time was {development['unique_compute_wall_seconds']:.2f} s. These are bounded, predeclared experiments; diagnostics did not initiate a second selection round.", "",
        "M0 is an arithmetic training mean. M1 minimizes mean squared multi-output residual plus α times slope norm squared, with an unpenalized intercept. "
        "M3 minimizes normalized inverse-distance weighted residual plus λ times slope norm squared, centered on the query. "
        "Both regressions use augmented multi-right-hand-side least squares, without explicit inverses. Predictive population standardizers use fitting rows only; zero-variance columns have scale one and are recorded. "
        "Exact matches are averaged equally by both local methods; deterministic ties use training-key order. No target transformations, clipping, smoothing or physics projection are used. "
        "Affine recovery, constants, exact matches, kNN envelopes, high-ridge limits and rank-deficient behavior passed focused checks.", "",
        f"The protocol was frozen before new final-target access; SHA-256 `{(study.root / 'frozen_protocol.sha256').read_text().strip()}`. "
        "It records all source/data hashes, selected configurations, full composite-key table, final splits/runs, metrics, diagnostic definitions, timing and uncertainty. "
        "Each official partition/model fits its own complete authorized training set and scaler; cross-partition test membership does not remove otherwise authorized training rows. "
        "The same selected configuration is used for every partition and subset, without claiming per-partition optimality.", "",
        "A recorded post-freeze reporting/orchestration amendment added interpretation, explicit per-run configuration hashes and resume artifact-presence checks. "
        "The frozen protocol, numerical source, predictions, metrics, bootstrap and diagnostic computations were unchanged; prior source hashes and analysis-stage signature were retained in `reporting_amendment.json`.", "",
        "## Official full-training results (T2)", "",
        markdown(scores.reset_index()), "",
        "Values are potential-only mean relative L2 percentages; lower is better. Exact mean/median/p95/per-case standard deviation/max/MAE and acceleration-region scores are in `tables/official_full_training.csv`. "
        "The official metric API and its 1e-30 true-norm floor were used; independent direct norm calculations checked fixed rows. "
        "The official acceleration mask is derived separately from each query batch's true electric field, saved with exact mask and bounds; the 20–30 mm diagnostic window is a separate fixed definition.", "",
        markdown(main, ["partition", "model", "fitting_count", "mean_error_percent", "median_error_percent", "p95_error_percent"]), "",
        "![F2 scarcity](figures/F2_official_scarcity.png)", "",
        f"On the shared official interpolation cases, increasing fitting size from 2,400 to 9,600 reduced kNN mean error from {scores.loc['M2','D2q']:.4f}% to {scores.loc['M2','D1']:.4f}% "
        f"and local-linear error from {scores.loc['M3','D2q']:.4f}% to {scores.loc['M3','D1']:.4f}%. Global affine ridge stayed near {scores.loc['M1','D1']:.2f}%, consistent with a limitation of this fixed global mapping on these cases. "
        "This is the official scarcity curve, distinct from the repeated fitting subsets below.", "",
        "## Primary paired contrast and matched neighborhoods (T3)", "",
        markdown(pairs, ["partition", "comparison", "mean_difference_pp", "ci95_low_pp", "ci95_high_pp", "win_fraction_M3", "loss_fraction_M3", "relative_mean_error_reduction_percent"]), "",
        f"D5 matched-neighbor Δ = {matched.mean_difference_pp:.4f} pp, interval [{matched.ci95_low_pp:.4f}, {matched.ci95_high_pp:.4f}] pp. "
        f"Its direction {'agrees' if (matched.mean_difference_pp > 0) == (primary.mean_difference_pp > 0) else 'disagrees'} with the practical separately tuned comparison. "
        "That control uses M3's selected k, the same scaler/neighbors/inverse weights, and changes only local slope fitting. "
        "Bootstrap draws 2,000 paired RUN-index resamples with seed 20261202. The BCa interval is conditional on these fitted models and released cases; it does not measure fitting-subset or hardware uncertainty. "
        "D1/D2h/D2q share test rows and are not pooled as independent datasets. Secondary intervals are descriptive; D5 remains the prespecified primary contrast.", "",
        "## Actual fitting-subset variation (T4)", "",
        "For each D1/D5/D6 and seed 101–105, 200 official-training rows were reserved for internal validation; the remaining priority supplied nested 2,400/4,800 fits. "
        "Four models per subset produced 120 main model/subset fits, each evaluated on internal validation and the same 1,200 official test cases. "
        "Validation lies in the available training geometry, including outside the official D5/D6 gaps. Those validation rows can have prior selection exposure, so these are post-selection diagnostics. "
        "Test standard deviations reflect changing fitting subsets on fixed cases; validation variation also includes changing validation cases. Neither is five independent test datasets.", "",
        markdown(subset, ["partition", "fitting_budget", "model", "validation_mean_percent", "validation_sample_std_percent", "test_mean_percent", "test_sample_std_percent"]), "",
        "## Controlled nearby-support removal and ablations", "",
        "The four support conditions hold query identities and fitting counts fixed per realization: available nearby support, base gap, +.025 and +.05 normalized half-width. "
        "Membership changes according to one saved priority; budgets remain nested within each condition. All three realizations are visible below. "
        "These are development/sensitivity results after base-gap selection, not a new independent confirmation or additional official D5 score. "
        "Subtracting D5 and D6 cannot isolate a causal effect of the number of holes because their query locations differ.", "",
        markdown(support_means.pivot(index=["budget", "support"], columns="model", values="mean_error_percent").reset_index()), "",
        "![F3 support](figures/F3_controlled_support.png)", "",
        f"At {large:,} fitting rows, mean error across the same three fixed-query realizations rose from "
        f"{support_lookup.loc[(large,'nearby','M2')]:.4f}% to {support_lookup.loc[(large,'larger','M2')]:.4f}% for kNN and "
        f"{support_lookup.loc[(large,'nearby','M3')]:.4f}% to {support_lookup.loc[(large,'larger','M3')]:.4f}% for local linear when nearby support was removed through the largest gap. "
        "Local linear retained a lower average error while both methods deteriorated. The smaller-budget table shows the corresponding size sensitivity; individual realization points remain visible rather than being replaced by only an aggregate.", "",
        "Neighborhood k=8/16/32/64/128, local λ=0 through 1, and uniform-versus-inverse weighting were evaluated on all six larger-budget random/base-gap conditions with other choices fixed. "
        "Zero-ridge ranks/conditioning are explicitly recorded in `tables/unregularized_rank_conditioning.csv`. "
        "Upper-tail and local-distortion results are in `ablation_summary.csv`; neither the primary weights nor selected configurations were replaced based on these results.", "",
        "![F4 sensitivity](figures/F4_neighborhood_ridge_sensitivity.png)", "",
        "The selected α, local k and λ are at the lower edges of their declared grids; they are winners within those bounded choices, not proven global optima. "
        "The zero/very-small-ridge ablation slightly improves the larger-budget base-gap mean, while λ=.001 lowers its upper-tail error at a somewhat higher mean; these diagnostic observations did not change selection. "
        "Large penalties move local fits toward averaging and increased error in these gap conditions. Uniform weighting was also less accurate on average in the saved larger-budget base-gap comparison. "
        "See the source table for all random conditions and realization variation.", "",
        "## Local profile deviations, failures and coverage (T5 diagnostics)", "",
        "In the fixed 20–30 mm diagnostic window, O_plus is the maximum positive prediction residual; U is the sum of positive successive curve increments, with excess max(0,U(pred)−U(true)). "
        "Thresholds >10/>20/>50 V are descriptive, not physical limits. A local rise or an excursion outside the actual neighbor envelope is not automatically a physical violation. "
        "Counts use denominators explicitly; representative extremes illustrate cases and do not estimate prevalence.", "",
        markdown(local, ["partition", "model", "denominator", "O_plus_gt_10V_count", "O_plus_gt_20V_count", "O_plus_gt_50V_count", "O_plus_p95_V", "excess_upward_gt_1e-8V_count", "excess_upward_p95_V"]), "",
        "![F6 distributions](figures/F6_D5_local_distributions.png)", "",
        f"For D5 local linear, O_plus exceeded 10/20/50 V in {int(d5_local.O_plus_gt_10V_count)}/{int(d5_local.O_plus_gt_20V_count)}/{int(d5_local.O_plus_gt_50V_count)} of 1,200 cases; "
        f"the tuned kNN counts were {int(d5_knn.O_plus_gt_10V_count)}/{int(d5_knn.O_plus_gt_20V_count)}/{int(d5_knn.O_plus_gt_50V_count)}. "
        f"Local-linear excess upward variation exceeded the 1e-8 V numerical tolerance in {int(d5_local['excess_upward_gt_1e-8V_count'])}/1,200 cases. "
        "The frequent positive residuals and much rarer excess upward variation are different diagnostics, neither a count of proven physical violations. "
        f"Local linear lost the practical whole-profile comparison in {round(primary.loss_fraction_M3 * 1200)}/1,200 D5 cases. "
        f"Its largest paired degradation was run {int(d5_failure.run_id)}: {d5_failure.M3_error_percent:.4f}% versus kNN {d5_failure.M2_error_percent:.4f}% "
        f"(Δ={d5_failure.paired_difference_pp:.4f} pp). This unfavorable case is retained below.", "",
        f"Original pilot arrays were available. Run 32 has local-linear O_plus={historical.get('run32_O_plus_V', float('nan')):.3f} V, "
        f"at the {historical.get('run32_O_plus_percentile_non_strict_ECDF', float('nan')):.1f}th empirical percentile among its original 200 cases; "
        f"its whole-profile error is at the {historical.get('run32_error_percentile_non_strict_ECDF', float('nan')):.1f}th percentile. "
        "Full old-pilot counts and diagnostics are in `tables/historical_pilot_summary.csv` and `historical_pilot_local_errors.csv`; the original split/configuration remains unchanged.", "",
        "![Historical run32](figures/F6_historical_run32.png)", "",
        "Typical (nearest median), largest paired improvement, largest paired degradation and largest positive-residual cases were selected by fixed numeric rules with composite-key tie breaks and duplicate merging. "
        "All five partitions have representative figures and saved actual neighbor curves/ranges. These include unfavorable local-linear cases.", "",
        "![D5 examples](figures/F6_profiles_D5.png)", "",
        "![D6 examples](figures/F6_profiles_D6.png)", "",
        "Nearest/kth standardized distances, fit rank/condition, slope norms, effective linear weights and negative weight mass were recorded. Effective weights reproduce the predictions and sum approximately to one for the penalized fits. "
        "Input-only within-partition distance quartiles and descriptive associations with envelope/error measures are saved; they are not causal explanations or proof of the mechanism behind run 32.", "",
        "![F5 distances](figures/F5_error_difference_distance.png)", "",
        "## Cost, storage and numerical stability (T5 timing)", "",
        markdown(timing, ["partition", "model", "median_batch_seconds", "batch_IQR_seconds", "amortized_ms_per_query", "queries_per_second", "preparation_seconds", "retained_model_bytes"], digits=6), "",
        "Timing used two warmup and ten measured calls per method on each full D1/D5/D6 batch, alternating forward/reverse order. "
        "It includes transforms, real neighbor retrieval, weights, local solves and output construction, excluding I/O/scoring. "
        "Amortized batch ms/query is not single-request service latency. Retained model bytes count owned arrays plus packed KD-tree buffers, including training profiles, and exclude Python/allocator overhead; process peak RSS is recorded separately. "
        "CPU/RAM, versions, BLAS configuration, threads and timing samples are saved. No simulator speedup ratio is inferred from another machine's simulation times. "
        f"Artifact verification found {verification['nonfinite_or_failure_count']} prediction/failure cases; unregularized conditioning and unfavorable local-linear errors remain visible rather than being dropped.", "",
        "![F7 cost](figures/F7_accuracy_cost.png)", "",
        f"On the measured D5 batch, local-linear prediction cost was {cost_ratio:.2f} times tuned-kNN cost per amortized query. "
        f"Both local models retained about {d5_timing.loc['M3','retained_model_bytes'] / 1e6:.2f} MB of arrays/tree buffers, compared with {d5_timing.loc['M1','retained_model_bytes'] / 1000:.2f} kB for global ridge. "
        "Thus the measured accuracy gain trades computation and training-profile storage for error reduction; the global affine model is cheaper but less accurate here.", "",
        "## Limits and what remains uncertain", "",
        "This is a surrogate for one simulator/device setup using time-averaged one-dimensional profiles, one chosen output, fixed finite input domains and a finite released test realization. "
        "The D6 historical modeling exposure qualifies its evidence. Case bootstrap uncertainty is conditional; five real fitting-subset repeats describe a different variation source. "
        "Selected validation errors are optimistic for selection; post-selection internal validation is not an unbiased external estimate. "
        "No physics constraints are enforced, and neither local slopes nor gap improvement guarantee plausible individual profiles. "
        "Different gap locations, simulator settings and hardware remain outside this evidence. Additional references and author interpretation are still needed for the course paper.", "",
        "## Practical 4–5 page IEEE paper outline", "",
        "1. **Introduction (~0.5 page):** surrogate motivation, expanded question and one falsifiable D5 hypothesis; distinguish approximation error from physical validity.",
        "2. **Data/protocol (~0.75 page):** T1, provenance, exposure qualification, protected validation and freeze; concise F1 design.",
        "3. **Methods (~0.75 page):** normalized ridge objectives, weighted neighborhoods, exact matches, bounded selection and matched-k control.",
        "4. **Results (~1.5–2 pages):** T2/T3 primary results, compact repeated-subset T4; choose F2/F3/F7 to answer distinct questions. Keep sensitivity grids and most example panels supplementary.",
        "5. **Discussion/conclusion (~0.5 page):** local-error examples and costs, conditional uncertainty, negative cases, limits and direct hypothesis answer. Include AI-use statement and verified references.", "",
        "## 20-minute final-talk outline", "",
        "- 0–2 min: question, four inputs/202-point output and primary hypothesis.",
        "- 2–5 min: verified data, official partitions, old D6 exposure and protected random/gap development.",
        "- 5–8 min: four models, slope-only normalized ridge, fair selection and protocol freeze.",
        "- 8–12 min: T2/T3, D5 paired interval and matched control; explain the denominator for relative reduction.",
        "- 12–15 min: scarcity and fixed-query support removal; real fitting-subset variability.",
        "- 15–18 min: representative favorable/unfavorable profiles, overshoot prevalence and timing/storage tradeoff.",
        "- 18–20 min: direct answer, limits and next questions; avoid treating D6 subtraction as a causal experiment.", "",
        "## Reproduce and hand off", "",
        f"From `{ROOT}` run `.venv/bin/python -B run_full_project.py --all --resume --study-id {study.id}`. "
        "Stages `audit`, `develop`, `freeze`, `final`, `analyze`, `report` are also individually available. "
        "Matching completed runs are reused; failed runs/logs are preserved. Changed definitions require a new study ID, and frozen numerical changes are rejected. "
        "Oversized prediction/neighbor/reference bundles and run caches remain local and are regenerated by the runner; compact tables, figures, protocol and verification are retained in Git. "
        "`tables/final_run_registry.csv` maps every partition/model/budget/seed/evaluation to keyed predictions and per-case errors. "
        "Detailed output hashes and all-case metric rechecks are in `artifact_verification.json`.", "",
        f"After a Git-only checkout, excluded predictions/split bundles can be regenerated without overwriting the archived study by running "
        f"`.venv/bin/python -B run_full_project.py --all --resume --study-id {study.id}_reproduction`. "
        "This repeats the same declared design under a new artifact ID; it is not independent new confirmatory evidence. The runner rejects missing/corrupt outputs instead of treating a completion marker alone as successful regeneration.", "",
        "**Remaining course requirements:** the author must actually read and cite 10–15 relevant references, finalize the IEEE paper and 20-minute talk, include a truthful AI-use statement, and supply the private repository link/collaborator evidence. "
        "No paper submission, new slide deck, remote creation, publication or collaborator invitation was performed. Existing local remote evidence alone cannot verify privacy or collaborator membership.", "",
        "**AI assistance:** Codex generated the new pipeline, numerical/identity checks, experiment orchestration, diagnostic analysis and evidence-driven report. "
        "Exact backend model identity is unavailable in this session and is not invented. Python/library versions and actual commands are recorded. "
        "Outputs were checked with official metrics, independent row calculations, split/test exclusions, saved-array/hash checks, affine/limit checks and figure inspection. "
        "The author retains responsibility for reading references and interpreting these simulator results.", ""]
    (study.report / "full_project_summary.md").write_text("\n".join(lines))
    primary_record = {k: None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v for k, v in primary.to_dict().items()}
    save_json(study.root / "report_complete.json", {"at": now(), "summary": str((study.report / "full_project_summary.md").relative_to(ROOT)),
        "primary_D5": primary_record, "selected": selection["selected"], "verification_passed": True})
    print(f"Report saved: {study.report / 'full_project_summary.md'}", flush=True)
    print(scores.to_string(), flush=True)
    print(f"D5 primary delta = {primary.mean_difference_pp:.6f} pp, BCa [{primary.ci95_low_pp:.6f}, {primary.ci95_high_pp:.6f}]", flush=True)
