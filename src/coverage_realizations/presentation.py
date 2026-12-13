"""Publication figures and a concise report, directly from verified-key result tables."""
from __future__ import annotations

from .study import *
from .evaluate import run_path
from .analysis import load_per_run, load_prediction
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLORS = {"M0": "#777777", "M1": "#333333", "M2": "#D55E00", "M3": "#0072B2"}
LABELS = {"M0": "Mean profile", "M1": "Global ridge", "M2": "Weighted kNN (k=6)", "M3": "Local linear (k=16)"}
MARKERS = {"M0": "v", "M1": "^", "M2": "o", "M3": "s"}


def save_figure(study, fig, name):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(study.report / "figures" / f"{name}.{suffix}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def coverage_groups(ax):
    for x, label in ((0, "Interpolation"), (1.5, "Data scarcity"), (3.5, "Extrapolation"), (5.5, "Interior gaps")):
        ax.text(x, 1.025, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=11, color="black")
    for x in (.5, 2.5, 4.5):
        ax.axvline(x, color=".85", linewidth=.8, zorder=0)


def comparison_figure(study, means, practical, matched, local_only=False):
    fig, (ax, reduction_ax) = plt.subplots(2, 1, figsize=(13.5, 9.2), gridspec_kw={"height_ratios": [1.15, 1.]})
    fig.subplots_adjust(left=.085, right=.985, top=.82, bottom=.13, hspace=.65)
    x = np.arange(7)
    methods = ("M2", "M3") if local_only else ("M0", "M1", "M2", "M3")
    offsets = [-.13, .13] if local_only else [-.27, -.09, .09, .27]
    audit_inputs = {"partitions": list(PARTITIONS), "panel_a": {}, "panel_b": {}}
    for j, (model, offset) in enumerate(zip(methods, offsets)):
        values = means[means.model == model].set_index("partition").loc[list(PARTITIONS)]
        mu = values.mean_relative_l2_percent.to_numpy()
        sd = values.sample_sd_relative_l2_percent.to_numpy()
        ax.errorbar(x + offset, mu, yerr=sd, fmt=MARKERS[model], linestyle="none", color=COLORS[model],
            markersize=7, capsize=3, elinewidth=1.3, label=LABELS[model], zorder=3)
        for xx, value, deviation in zip(x + offset, mu, sd):
            ax.annotate(f"{value:.2f}", (xx, value + deviation), xytext=(0, 5 + (j % 2) * 3), textcoords="offset points", ha="center", fontsize=9.5, color="black")
        audit_inputs["panel_a"][model] = {"mean": mu.tolist(), "sample_sd": sd.tolist()}
    plotted = means[means.model.isin(methods)]
    lower = min(-.25, float((plotted.mean_relative_l2_percent - plotted.sample_sd_relative_l2_percent).min()) - .05)
    upper = float((plotted.mean_relative_l2_percent + plotted.sample_sd_relative_l2_percent).max())
    if not local_only:
        # A symmetric log scale retains the actual D5 mean-SD endpoint below
        # zero. The descriptive SD interval is not an error-support interval.
        ax.set_yscale("symlog", linthresh=.5, linscale=.5)
        ax.set_ylim(lower, upper * 2.25)
    else:
        ax.set_ylim(lower, upper * 1.28)
    ax.set(xlim=(-.55, 6.55), xticks=x, xticklabels=PARTITIONS,
        ylabel="Mean potential relative L2 error [%]" + ("\n(symmetric log; linear within ±0.5%)" if not local_only else "\n(linear scale)"))
    ax.set_title("(a) Error across official coverage conditions", loc="left", pad=40, fontsize=14)
    coverage_groups(ax)
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.31), ncol=len(methods), fontsize=10)
    pair_values = pd.read_csv(study.root / "tables/per_realization_paired_comparisons.csv")
    all_lows, all_highs = [], []
    for comparison, frame, offset, marker, filled in (("tuned_k6", practical, -.13, "s", True), ("matched_k16", matched, .13, "D", False)):
        values = frame.set_index("partition").loc[list(PARTITIONS)]
        mu = values.mean_per_realization_relative_reduction_percent.to_numpy()
        sd = values.sample_sd_per_realization_relative_reduction_percent.to_numpy()
        label = "Local linear vs tuned kNN (k=6)" if comparison == "tuned_k6" else "Local linear vs matched kNN (k=16)"
        reduction_ax.errorbar(x + offset, mu, yerr=sd, fmt=marker, linestyle="none", color=COLORS["M3"],
            markerfacecolor=COLORS["M3"] if filled else "white", markeredgewidth=1.3, markersize=6.5, capsize=3, label=label, zorder=4)
        for xx, partition, value, deviation in zip(x + offset, PARTITIONS, mu, sd):
            points = pair_values[(pair_values.partition == partition) & (pair_values.comparison == comparison)].sort_values("realization").relative_reduction_percent.to_numpy()
            reduction_ax.scatter(xx + np.linspace(-.045, .045, len(points)), points, s=13, color=COLORS["M3"], alpha=.3, zorder=2)
            reduction_ax.annotate(f"{value:.1f}", (xx, value + deviation), xytext=(0, 6 if filled else 15), textcoords="offset points", ha="center", fontsize=9.5, color="black")
            all_lows.extend(points.tolist())
            all_highs.extend(points.tolist())
        all_lows.extend((mu - sd).tolist())
        all_highs.extend((mu + sd).tolist())
        audit_inputs["panel_b"][comparison] = {"mean_per_realization_reduction": mu.tolist(), "sample_sd": sd.tolist()}
    reduction_ax.axhline(0, color="black", linestyle="--", linewidth=1)
    reduction_ax.set(xlim=(-.55, 6.55), xticks=x, xticklabels=PARTITIONS, ylim=(min(-5, min(all_lows) - 10), max(150, max(all_highs) + 45)),
        xlabel="Official benchmark condition (categorical)", ylabel="Relative error reduction [%]\nmean ± realization SD")
    reduction_ax.set_title("(b) Local-linear advantage; positive values favor local linear", loc="left", fontsize=14, pad=12)
    reduction_ax.legend(frameon=False, loc="lower left", fontsize=10)
    reduction_ax.grid(axis="y", alpha=.18)
    fig.text(.5, .015, "Frozen configurations; additional realizations overlap earlier modeling and each other. Error bars are sample SD, not confidence intervals.",
        ha="center", fontsize=10.5, color="black")
    fig.text(.5, .042, "Errors are nonnegative. The D5 mean−SD endpoint falls below zero and is shown in full as a descriptive interval.",
        ha="center", fontsize=10, color="black")
    name = "F8_local_methods_comparison" if local_only else "F8_all_partition_comparison"
    save_figure(study, fig, name)
    return name, audit_inputs


def robustness_figure(study, results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    selected = results[results.partition.isin(["D1", "D5", "D6"]) & results.model.isin(["M2", "M3"])]
    upper = selected.mean_error_percent.max() * 1.17
    for ax, partition in zip(axes, ("D1", "D5", "D6")):
        for model in ("M2", "M3"):
            values = selected[(selected.partition == partition) & (selected.model == model)].sort_values("realization")
            ax.plot(values.realization, values.mean_error_percent, marker=MARKERS[model], color=COLORS[model], linewidth=1.5, markersize=5, label=LABELS[model])
        ax.set(title=partition, xlabel="Official realization ID", xticks=range(10), ylim=(0, upper))
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Mean potential relative L2 error [%]")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("F9 · Frozen-configuration robustness across released splits", fontsize=14)
    fig.text(.5, .015, "Realizations have overlapping test cases and historical modeling exposure; these are descriptive robustness comparisons.", ha="center", fontsize=10)
    fig.subplots_adjust(left=.07, right=.99, top=.82, bottom=.20, wspace=.08)
    save_figure(study, fig, "F9_realization_robustness")


def extrapolation_examples(study):
    examples = pd.read_csv(study.root / "tables/extrapolation_example_keys.csv")
    for partition in ("D3", "D4"):
        chosen = examples[examples.partition == partition]
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
        fig.subplots_adjust(left=.08, right=.985, top=.84, bottom=.12, hspace=.53, wspace=.25)
        bundle = []
        handles = None
        for ax, (_, row) in zip(axes.flat, chosen.iterrows()):
            r, run_id = int(row.realization), int(row.run_id)
            keys = study.manifest(partition, r)["test"]
            key = RunKey(row.source_dataset, run_id)
            i = keys.index(key)
            _, true, _ = study.arrays([key])
            z = study.data()["z"]
            knn = load_prediction(study, partition, r, "M2")[i]
            local = load_prediction(study, partition, r, "M3")[i]
            with np.load(run_path(study, partition, r, "M3") / "local_diagnostics.npz", allow_pickle=False) as a:
                lower, upper = a["envelope_min"][i], a["envelope_max"][i]
                training_keys = [RunKey(str(s), int(n)) for s, n in zip(a["training_source_datasets"], a["training_run_ids"])]
                neighbors = [training_keys[j] for j in a["neighbor_indices"][i]]
                _, neighbor_y, _ = study.arrays(neighbors)
                np.testing.assert_array_equal(lower, neighbor_y.min(axis=0))
                np.testing.assert_array_equal(upper, neighbor_y.max(axis=0))
            ax.fill_between(z * 1000, lower, upper, color=".9", label="Actual k=16 neighbor range")
            ax.plot(z * 1000, true[0], color="black", linewidth=2, label="True simulator")
            ax.plot(z * 1000, knn, color=COLORS["M2"], linestyle="--", linewidth=1.7, label="Weighted kNN (k=6)")
            ax.plot(z * 1000, local, color=COLORS["M3"], linestyle="-.", linewidth=1.7, label="Local linear (k=16)")
            ax.axvline(25, color=".45", linestyle=":", linewidth=1)
            reason = row.selection_rules.replace("nearest_median_local_error", "Typical local error").replace("largest_improvement", "Largest paired improvement").replace("largest_degradation", "Largest paired degradation").replace("largest_local_error", "Largest local error").replace(";", " / ")
            ax.set(xlabel="Axial position [mm]", ylabel="Potential [V]", xlim=(0, 80),
                title=f"r={r}, run {run_id}: {reason}\nkNN={row.knn_error_percent:.2f}%, local={row.local_error_percent:.2f}%")
            ax.tick_params(labelsize=10)
            ax.title.set_fontsize(10)
            ax.grid(alpha=.15)
            handles = ax.get_legend_handles_labels()
            bundle.append({"realization": r, "run_id": run_id, "truth": true[0], "knn": knn, "local": local, "neighbors": neighbor_y,
                           "neighbor_run_ids": [k.run_id for k in neighbors], "neighbor_sources": [k.source_dataset for k in neighbors]})
        for ax in list(axes.flat)[len(chosen):]:
            ax.set_visible(False)
        if handles:
            fig.legend(*handles, loc="lower center", bbox_to_anchor=(.5, .012), ncol=4, frameon=False, fontsize=9)
        fig.suptitle(f"{partition} · {'Low-pressure' if partition == 'D3' else 'High-field'} extrapolation: objective examples\nExtreme cases are illustrations, not prevalence estimates", fontsize=14)
        save_figure(study, fig, f"F10_{partition}_extrapolation_examples")
        np.savez_compressed(study.root / "bundles" / f"{partition}_example_references.npz", z=z,
            run_ids=np.array([b["run_id"] for b in bundle]), realizations=np.array([b["realization"] for b in bundle]),
            source_dataset=np.array(SOURCES[1] if partition == "D3" else SOURCES[2]), truth=np.array([b["truth"] for b in bundle]),
            knn=np.array([b["knn"] for b in bundle]), local=np.array([b["local"] for b in bundle]),
            neighbor_potential=np.array([b["neighbors"] for b in bundle]), neighbor_run_ids=np.array([b["neighbor_run_ids"] for b in bundle]),
            neighbor_source_datasets=np.array([b["neighbor_sources"] for b in bundle]), units=np.array("V"))


def markdown(frame):
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value).replace("|", "/")
    return "\n".join(["| " + " | ".join(frame.columns) + " |", "|" + "|".join("---" for _ in frame.columns) + "|",
                      *("| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))])


def report(study):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 13,
        "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white"})
    tables = study.root / "tables"
    means = pd.read_csv(tables / "partition_mean_std.csv")
    practical = pd.read_csv(tables / "partition_improvement_summary.csv")
    matched = pd.read_csv(tables / "matched_neighbor_summary.csv")
    results = pd.read_csv(tables / "per_realization_results.csv")
    figure_inputs = {}
    for local_only in (False, True):
        name, values = comparison_figure(study, means, practical, matched, local_only)
        figure_inputs[name] = values
    robustness_figure(study, results)
    extrapolation_examples(study)
    save_json(study.root / "figure_numeric_inputs.json", figure_inputs)
    # Explicitly check the numbers passed to the two F8 plotting panels.
    for specification in figure_inputs.values():
        for model, values in specification["panel_a"].items():
            expected = means[means.model == model].set_index("partition").loc[list(PARTITIONS)]
            np.testing.assert_array_equal(values["mean"], expected.mean_relative_l2_percent.to_numpy())
            np.testing.assert_array_equal(values["sample_sd"], expected.sample_sd_relative_l2_percent.to_numpy())
        for comparison, values in specification["panel_b"].items():
            expected = (practical if comparison == "tuned_k6" else matched).set_index("partition").loc[list(PARTITIONS)]
            np.testing.assert_array_equal(values["mean_per_realization_reduction"], expected.mean_per_realization_relative_reduction_percent.to_numpy())
            np.testing.assert_array_equal(values["sample_sd"], expected.sample_sd_per_realization_relative_reduction_percent.to_numpy())
    completion = read_json(study.root / "evaluation_completion.json")
    pair_values = pd.read_csv(tables / "per_realization_paired_comparisons.csv")
    report_table = []
    for partition in PARTITIONS:
        row = {"Partition": partition}
        for model in ("M0", "M1", "M2", "M3"):
            value = means[(means.partition == partition) & (means.model == model)].iloc[0]
            row[LABELS[model]] = f"{value.mean_relative_l2_percent:.3f} ± {value.sample_sd_relative_l2_percent:.3f}"
        report_table.append(row)
    reduction_table = practical[["partition", "mean_improvement_pp", "mean_per_realization_relative_reduction_percent", "sample_sd_per_realization_relative_reduction_percent", "local_lower_mean_realizations", "mean_casewise_win_fraction"]].copy()
    reduction_table["matched_mean_reduction_percent"] = reduction_table.partition.map(matched.set_index("partition").mean_per_realization_relative_reduction_percent)
    reduction_table["matched_local_lower_mean_realizations"] = reduction_table.partition.map(matched.set_index("partition").local_lower_mean_realizations)
    counts = pd.read_csv(tables / "partition_realization_audit.csv").groupby("partition").agg(
        training_mean=("n_train", "mean"), training_min=("n_train", "min"), training_max=("n_train", "max"), test_count=("n_test", "first")).reindex(PARTITIONS).reset_index()
    exposures = pd.read_csv(tables / "historical_exposure_audit.csv")
    exposure_summary = []
    for partition in PARTITIONS:
        row = {"partition": partition}
        for role, prefix in (("prior_development_or_selection_union", "development"), ("prior_fitting_or_selection_union", "any_prior_fitting"), ("prior_heldout_evaluation_union", "prior_heldout")):
            group = exposures[(exposures.partition == partition) & (exposures.historical_role == role)]
            row[prefix + "_mean_overlap_percent"] = group.overlap_fraction.mean() * 100
        exposure_summary.append(row)
    save_table(tables / "historical_exposure_summary.csv", exposure_summary)
    overlapping = pd.read_csv(tables / "test_overlap_across_realizations.csv")
    overlap_summary = overlapping[overlapping.realization_a < overlapping.realization_b].groupby("partition").agg(
        mean_shared_test_rows=("overlap_count", "mean"), min_shared_test_rows=("overlap_count", "min"), max_shared_test_rows=("overlap_count", "max")).reindex(PARTITIONS).reset_index()
    save_table(tables / "test_overlap_summary.csv", overlap_summary)
    distances = pd.read_csv(tables / "coverage_distance_summary.csv")
    distance_summary = distances[distances.model == "M3"].groupby("partition").agg(
        nearest_mean=("nearest_mean", "mean"), distance_16_mean=("distance_to_16th_mean", "mean"),
        mean_rho_nearest_error=("rho_nearest_vs_error", "mean"), mean_rho_nearest_improvement=("rho_nearest_vs_practical_paired_improvement", "mean")).reindex(PARTITIONS).reset_index()
    failure_summary = pd.read_csv(tables / "extrapolation_failure_summary.csv")
    failure_overview = failure_summary.groupby(["partition", "model"]).agg(prediction_instances=("prediction_instances", "sum"),
        envelope_departures=("leaves_neighbor_envelope_count", "sum"), O_plus_gt_50V=("O_plus_gt_50V_count", "sum"),
        max_error_percent=("max_error_percent", "max"), max_absolute_error_V=("maximum_absolute_error_V", "max"),
        worst_condition=("condition_max", "max")).reset_index()
    save_table(tables / "extrapolation_failure_overview.csv", failure_overview)
    practical_index, matched_index = practical.set_index("partition"), matched.set_index("partition")
    ranked = practical.sort_values("mean_per_realization_relative_reduction_percent", ascending=False)
    failed_realizations = pair_values[(pair_values.comparison == "tuned_k6") & (pair_values.absolute_improvement_pp <= 0)]
    best_text = ", ".join(f"{r.partition} ({r.mean_per_realization_relative_reduction_percent:.1f}%)" for _, r in ranked.head(3).iterrows())
    d5, d6 = practical_index.loc["D5"], practical_index.loc["D6"]
    d3, d4 = practical_index.loc["D3"], practical_index.loc["D4"]
    paragraph = ("Using the original frozen configurations, we compared four potential-profile surrogates across seven official coverage conditions and ten released realizations per condition. "
        f"Local linear regression improved the realization-level mean error over tuned inverse-distance kNN in {int(practical.local_lower_mean_realizations.sum())} of 70 partition–realization comparisons. "
        f"Mean per-realization relative reductions were {d5.mean_per_realization_relative_reduction_percent:.1f}% on D5 and {d6.mean_per_realization_relative_reduction_percent:.1f}% on D6, "
        f"and {d3.mean_per_realization_relative_reduction_percent:.1f}%/{d4.mean_per_realization_relative_reduction_percent:.1f}% on the low-pressure/high-field extrapolation conditions. "
        "The matched-k control separates slope fitting from neighborhood size. Reported SDs describe variation across overlapping official realizations, not confidence intervals or independent confirmations; historical exposure is audited explicitly.")
    caption = ("Frozen-configuration potential-profile performance across ordinary interpolation (D1), training-data scarcity (D2h/D2q), boundary extrapolation (D3/D4), and interior gaps (D5/D6). "
        "(a) Equal-weight mean of the ten realization-level mean relative L2 errors, with sample-SD error bars; labels show the plotted means. The main error axis uses a symmetric logarithmic scale, linear within ±0.5%, to retain the complete D5 mean−SD endpoint below zero; prediction errors themselves are nonnegative. "
        "(b) Mean of the per-realization relative error reductions of local linear regression versus tuned kNN (k=6) and matched kNN (k=16), with sample SD and individual realizations. "
        "Conditions are categorical; D5/D6 do not isolate a causal effect of gap count. Realizations overlap each other and prior modeling, so SD bars are descriptive, not confidence intervals.")
    source = f"../../../results/full_project/{STUDY_ID}"
    lines = ["# Coverage conditions and official realizations", "", "**Frozen-configuration robustness analysis across official benchmark realizations.**", "",
        f"Recorded {now()}. Project root `{ROOT}`. Original study `{ORIGINAL_ID}` is preserved. No hyperparameter search, new model family, dependency installation or original-suite rerun was performed.", "",
        f"**Execution:** {completion['completed']}/350 model–partition–realization evaluations completed: {completion['executed']} full new prediction batches and {completion['reused_v1']} verified realization-0 reuses. "
        f"There were {completion['failed']} failed evaluations. Reuse includes independent saved-metric checks and three-query numerical spot checks; reused values are not new independent experiments.", "",
        "## Motivation and official design", "",
        "The question is how the local-linear advantage changes across interpolation, reduced density, boundary extrapolation, and single/multiple interior gaps, and how consistently it appears when official membership changes. "
        "The earlier D5 realization-0 prespecified result remains the original primary comparison. This extension is additional robustness evidence, not a new ten-dataset confirmatory trial.", "",
        "All 70 train/test memberships were read from the released `realization_splits` HDF5 column table using (source_dataset, integer run_id). IDs are explicit zero-based run IDs, not global positions. "
        "Every reference resolves to a direct HDF5 run group; duplicate/overlap checks passed. Realization 0 agrees with all seven fixed CSVs and the canonical HDF5 table. "
        "D3 tests use the low-pressure pool, D4 tests use the separate high-field pool; their physical ranges were checked from raw input attributes. All other tests and every training set use core data.", "",
        markdown(counts), "",
        "**Important released-design qualification:** D2h/D2q training subsets are nested within each other and within D1 realization 0's parent training set; their test set stays fixed at D1 realization 0. "
        "D1 redraws its split. Thus same-realization D1/D2 nesting/test identity does not hold for IDs 1–9. This is explicit in the release README and unchanged official builder, whose memberships match all 70 HDF5 splits. "
        "We retained the authoritative released membership. D1/D2h/D2q realization-level variation therefore has different sources and cannot be interpreted as three matched redraws at every ID.", "",
        "D1 varies the split; D2h/D2q vary fitting density on a fixed test set; D3/D4 keep their training set fixed and redraw test composition; D5/D6 move the gap placements and associated test regions. "
        "[Schema and semantics](" + source + "/manifest_schema.md), [split audit](" + source + "/tables/partition_realization_audit.csv), and [exact manifest registry](" + source + "/manifests/registry.json).", "",
        "## Frozen models and metrics", "",
        "M0 predicts the physical-unit arithmetic training mean. M1 uses normalized mean-loss global affine ridge α=1e-5 with an unpenalized intercept. "
        "M2 uses k=6 and normalized inverse-distance weights. M3 uses k=16, λ=1e-4, a query-centered local affine fit and slope-only ridge. M2_matched uses k=16 with the same scaler, neighbors and weights as M3. "
        "The original Model class and numerical objectives were reused unchanged. Every model/realization fits its own authorized-training population standardizer. Exact matches use the existing equal-average rule; deterministic ties are preserved. Targets stay in volts without clipping, smoothing, monotonic projection, PCA or other transforms.", "",
        "The official potential-only metrics API scores all 202 positions with its 1e-30 true-norm floor. Mean/median/p95/max errors, MAE [V], actual counts, failures and official acceleration-region errors are saved per evaluation. "
        "Acceleration masks use the unchanged electric-field rule for each evaluation cohort, not a fixed D1 interval. The 20–30 mm residual window is a separate descriptive diagnostic.", "",
        f"[Frozen extension protocol]({source}/extension_protocol.json), SHA-256 `{(study.root / 'extension_protocol.sha256').read_text().strip()}`. "
        "Exact memberships, configurations, original provenance, exposure, metrics, aggregation and figure definitions were recorded before prediction evaluation.", "",
        "## Unified seven-condition results", "",
        "Potential mean relative L2 error [%]: **equal-weight mean ± sample SD of ten realization-level means**, not per-case SD and not a confidence interval.", "",
        markdown(pd.DataFrame(report_table)), "",
        f"Source: [all per-realization results]({source}/tables/per_realization_results.csv), [mean/SD table]({source}/tables/partition_mean_std.csv), [realization-0 historical agreement]({source}/tables/realization0_historical_agreement.csv).", "",
        "![Unified coverage comparison](figures/F8_all_partition_comparison.png)", "",
        "The top panel retains the mean and global baselines on a symmetric logarithmic scale, linear within ±0.5%. The second version below uses a linear scale for the two local methods. "
        "Both show the full D5 mean−SD interval below zero: errors themselves are nonnegative, but mean±SD is a descriptive summary rather than a support or confidence interval. "
        "Error bars quantify the released realization variation, which differs in source by partition. The categories do not form a continuous increasing-gap-size variable.", "",
        "![Local-method linear version](figures/F8_local_methods_comparison.png)", "",
        "## Practical and matched-neighbor advantages", "",
        markdown(reduction_table), "",
        "The mean relative reduction above is computed within each realization before averaging. It is distinct from 100×(aggregate kNN mean−aggregate local mean)/aggregate kNN mean. "
        f"Both are explicitly saved in [practical summary]({source}/tables/partition_improvement_summary.csv) and [matched summary]({source}/tables/matched_neighbor_summary.csv); "
        f"the [paired realization table]({source}/tables/per_realization_paired_comparisons.csv) includes percentage-point differences, reductions and casewise win/tie/loss fractions. Negative improvements remain signed.", "",
        f"**Which conditions favor local linear most?** Ranked by mean per-realization relative reduction against tuned kNN, the top conditions were {best_text}. "
        "This ranking depends on the comparison metric and these particular released conditions; it is not a ranking of intrinsic physical difficulty.", "",
        f"**D5/D6 consistency:** local linear had a lower mean error in {int(d5.local_lower_mean_realizations)}/10 D5 realizations and {int(d6.local_lower_mean_realizations)}/10 D6 realizations. "
        f"The corresponding matched-k counts were {int(matched_index.loc['D5','local_lower_mean_realizations'])}/10 and {int(matched_index.loc['D6','local_lower_mean_realizations'])}/10. "
        "D5 and D6 differ in query locations, fitting membership and geometry, so their difference does not isolate the causal effect of the number of holes.", "",
        "![Realization robustness](figures/F9_realization_robustness.png)", "",
        f"[All D5/D6 realization contrasts]({source}/tables/D5_D6_realization_comparison.csv). " +
        ("No partition–realization practical comparison had a nonpositive improvement." if failed_realizations.empty else "Nonpositive practical comparisons (all retained):\n\n" + markdown(failed_realizations[["partition", "realization", "knn_mean_error_percent", "local_mean_error_percent", "absolute_improvement_pp"]])), "",
        "## D3/D4 boundary extrapolation and failures", "",
        f"**Does local linear improve boundary extrapolation?** On D3 its mean per-realization reduction was {d3.mean_per_realization_relative_reduction_percent:.2f}% and it won {int(d3.local_lower_mean_realizations)}/10 realization means. "
        f"On D4 the reduction was {d4.mean_per_realization_relative_reduction_percent:.2f}% with {int(d4.local_lower_mean_realizations)}/10 wins. "
        f"Matched-k reductions were {matched_index.loc['D3','mean_per_realization_relative_reduction_percent']:.2f}% and {matched_index.loc['D4','mean_per_realization_relative_reduction_percent']:.2f}%, respectively. "
        "Thus local linear improves low-pressure extrapolation but worsens the mean error on every high-field realization. No settings were replaced after observing these conditions.", "",
        markdown(failure_overview), "",
        "Counts above are prediction instances across ten overlapping 1,200-case test draws, not 12,000 independent simulations. Within each extrapolation partition the training set is fixed; repeated appearances of a simulation receive the same deterministic fit/prediction. "
        "Per-instance whole-profile errors, maximum absolute errors, positive residuals, actual neighbor-envelope excursions, slope norms and conditions are saved. kNN stays in its neighbor envelope within 1e-8 V. "
        "Local linear may leave that envelope; that can be useful extrapolation and is not automatically physical invalidity. Numerical conditioning and residuals provide descriptive evidence, not a proven physical mechanism.", "",
        "On D4, local linear beats kNN on about 55.9% of prediction instances, yet large tails raise its realization means. "
        "Its largest whole-profile error is 84.41%, with a maximum positive/absolute deviation of 935.19 V in the selected extreme example. "
        "All fits remain finite and the largest recorded augmented-design condition is about 217.99. Unconstrained slope extrapolation can magnify local approximation errors; the diagnostics show the tail behavior but do not establish a unique numerical or physical cause.", "",
        "![D3 examples](figures/F10_D3_extrapolation_examples.png)", "",
        "![D4 examples](figures/F10_D4_extrapolation_examples.png)", "",
        "Examples use the case nearest median local error, greatest practical improvement, greatest degradation and greatest local error, selected over all ten realizations, with composite-key/realization tie breaks and duplicate merging. "
        f"[Failure summary]({source}/tables/extrapolation_failure_summary.csv), [selected example keys]({source}/tables/extrapolation_example_keys.csv). These extreme illustrations do not estimate prevalence.", "",
        "## Geometry, nearby support and interpretation", "",
        "Exact nominal D5/D6 placements were recovered from the unchanged published builder and its master index only after its full train AND test memberships matched the HDF5 release for every realization. "
        "No replacement splits were used. The master index stores rounded original log inputs; geometric boundaries describe that definition, while predictions use full-precision HDF5 inputs. "
        "Canonical HDF5 geometry is empirical and only for realization 0. The builder provides all verified placements: D5 one 100 V×33 µTorr box, D6 five 40 V×17 µTorr boxes, spanning the full mdot/B dimensions. "
        f"[Gap geometry with centers, widths, normalized volumes and counts]({source}/tables/gap_geometry_summary.csv).", "",
        markdown(distance_summary), "",
        "**Are differences consistent with nearby support?** The table reports each partition's average nearest and 16th-neighbor distances and average within-realization Spearman associations. "
        "Positive nearest/error association indicates larger errors accompanying weaker nearby support; positive nearest/improvement association indicates a larger local-linear advantage in those distance groups. "
        "Signs and magnitudes vary by partition and cannot identify a causal effect of distance alone. D5/D6 distance distributions are measured explicitly rather than inferred from the number of holes. "
        f"[Per-realization coverage distances]({source}/tables/coverage_distance_summary.csv), [input-only quartile groups]({source}/tables/coverage_distance_quartiles.csv).", "",
        "D5 has a larger average nearest distance than D6 (0.359 versus 0.279 standardized units); its nearest-distance/local-error association is also larger (mean within-realization Spearman ρ=0.441 versus 0.189). "
        "D4 has the weakest nearby support (nearest distance 0.975), with larger distance associated with larger local error (ρ=0.529) and a smaller paired local advantage (ρ=−0.295). "
        "D3 similarly combines a strong error/distance association (ρ=0.791) with declining local advantage at larger distances (ρ=−0.185), despite improving the overall mean. These associations support a coverage-related interpretation without proving causation.", "",
        "**Does matched-neighbor analysis support the same conclusions?** Yes: the sign agrees in all seven conditions, with 10/10 wins in each condition except D4, which has 0/10 wins under either comparison. "
        "The matched analysis fixes k=16, input scaling, neighbors and weights, changing only local slope fitting. "
        "Practical results retain the independently selected k=6 kNN. Neither comparison was retuned for a partition.", "",
        "## Historical exposure, dependence and limitations", "",
        markdown(pd.DataFrame(exposure_summary)), "",
        "Exposure percentages summarize overlaps identified from retained project records. The audit separates stage-one pilot fitting/validation, v1 tuning and other development roles, authorized final fitting, held-out evaluation and numerical integrity checks. "
        "The broad prior-fitting union can cover every core case because different earlier official fits legitimately used other partitions' test rows after the original freeze; that differs from adaptive selection on the original D5 test. "
        "All released simulations were previously read for numerical integrity, which is not itself model-selection exposure. No official test cases were removed from the main results and no authorized training rows were removed because of another split's test role.", "",
        markdown(overlap_summary), "",
        "Realizations overlap each other and prior modeling. D2h/D2q always evaluate the same test identities; D3/D4 redraw from only 2,400 pool cases. "
        "D5/D6 overlaps depend on moving gap placements. Ten realization SDs are descriptive, not confidence intervals, and no independent-sample significance test was used. "
        "The v1 D6 pilot exposure (174 fitting/12 validation cases in D6 realization 0) remains disclosed; the new audit expands this accounting to every split. "
        f"[Exposure counts/fractions]({source}/tables/historical_exposure_audit.csv), [all within-partition overlap pairs]({source}/tables/test_overlap_across_realizations.csv).", "",
        "This remains one simulator/device setup, one time-averaged one-dimensional output and finite operating domains, without enforced physics constraints. "
        "The numerical results do not prove validity for arbitrary thrusters or input ranges. Correlations, gap differences and extrapolation-envelope excursions have multiple possible mechanisms; unsupported explanations are not asserted.", "",
        "## Text for the existing IEEE report", "", paragraph, "",
        "## Suggested unified-figure caption", "", caption, "",
        "## One-slide interpretation", "",
        f"- Keep the original frozen models: kNN k=6 versus local linear k=16/λ=1e-4, plus the k=16 averaging control.",
        f"- Across the released conditions, local linear wins {int(practical.local_lower_mean_realizations.sum())}/70 realization-level means; D5/D6 counts are {int(d5.local_lower_mean_realizations)}/10 and {int(d6.local_lower_mean_realizations)}/10.",
        f"- D3/D4 mean reductions: {d3.mean_per_realization_relative_reduction_percent:.1f}%/{d4.mean_per_realization_relative_reduction_percent:.1f}%; inspect the saved unfavorable and extreme examples.",
        "- Error bars show realization SD, not independent-sample confidence. Exposed/overlapping cases and different gap locations limit interpretation.", "",
        "## Reproduction and verification", "",
        "From the project root: `.venv/bin/python -B run_coverage_realizations.py --all --resume`. Stages are `audit`, `freeze`, `evaluate`, `analyze`, `report`, `verify`. "
        "Matching completed evaluations are reused after hash checks; the original study is not rerun. New prediction/diagnostic bundles remain local and outside Git. "
        f"[Artifact verification]({source}/artifact_verification.json) checks all required identities, 202 positions, training-only scalers, direct metric spot checks, aggregate summaries, plot inputs and unchanged original artifacts. "
        "Detailed command/stdout/stderr and completion records are retained. The original benchmark/data revision is unchanged and no new packages are required.", ""]
    (study.report / "coverage_realizations_summary.md").write_text("\n".join(lines))
    (study.report / "ieee_results_paragraph.txt").write_text(paragraph + "\n")
    (study.report / "F8_suggested_caption.txt").write_text(caption + "\n")
    save_json(study.root / "presentation_completion.json", {"at": now(), "figure_sets": 5, "formats_each": ["png", "pdf", "svg"], "png_dpi": 300,
        "figure_numbers_match_tables": True, "source_sha256": file_hash(Path(__file__)), "report": str((study.report / "coverage_realizations_summary.md").relative_to(ROOT))})
    print("Saved F8/F9/F10 figure sets (300-dpi PNG + vector PDF/SVG), report, IEEE paragraph and caption", flush=True)
