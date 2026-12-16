#!/usr/bin/env python3
"""Recompute existing StudentBench predictions and add conditional resampling.

No model is trained and no original artifact is modified. Public outputs are
aggregate statistics only; anonymous session identifiers stay in memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 20261104
DRAWS = 5000
LEVELS = ["M0_baseline", "M1_behavior", "M2_student_text", "M3_sequence"]
MAIN_PAIRS = [(LEVELS[1], LEVELS[0]), (LEVELS[2], LEVELS[1]),
              (LEVELS[3], LEVELS[2]), (LEVELS[3], LEVELS[0])]
METRIC_KEYS = ["n", "mae", "rmse", "r2", "coverage_90", "mean_interval_width"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False) + "\n", encoding="utf-8")


def stream(label):
    hashed = hashlib.sha256(label.encode("utf-8")).digest()
    words = np.frombuffer(hashed[:16], dtype="<u4").tolist()
    return np.random.default_rng(np.random.SeedSequence([SEED, *words])), hashed.hex()[:16]


def bootstrap_means(values, label):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Real resampling values must be finite and nonempty")
    rng, identity = stream(label)
    draws = np.empty((DRAWS, values.shape[1]), dtype=np.float64)
    for start in range(0, DRAWS, 128):
        count = min(128, DRAWS - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        draws[start:start + count] = values[indices].mean(axis=1)
    return np.quantile(draws, [0.025, 0.975], axis=0), identity


def wilson(successes, total):
    z = float(norm.ppf(0.975))
    proportion = successes / total
    denominator = 1 + z * z / total
    midpoint = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return midpoint - half, midpoint + half


def session_values(group):
    y = group.actual_posttest.to_numpy(dtype=np.float64)
    p = group.predicted_posttest.to_numpy(dtype=np.float64)
    lower = group.conformal_lower.to_numpy(dtype=np.float64)
    upper = group.conformal_upper.to_numpy(dtype=np.float64)
    if not (np.isfinite(y).all() and np.isfinite(p).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("Nonfinite prediction or interval")
    if not ((0 <= y).all() and (y <= 27).all() and (0 <= p).all() and (p <= 27).all()
            and (0 <= lower).all() and (upper <= 27).all() and (lower <= p).all() and (p <= upper).all()):
        raise ValueError("Prediction, label, or interval violates known support")
    return y, p, np.abs(y - p), ((y >= lower) & (y <= upper)).astype(np.float64), upper - lower


def metrics(group, label=None):
    group = group.sort_values("student_id")
    if group.student_id.duplicated().any():
        raise ValueError("Duplicate session within one fitted prediction set")
    y, pred, absolute, covered, width = session_values(group)
    low, high = wilson(int(covered.sum()), len(y))
    result = {"n": len(y), "mae": float(absolute.mean()),
              "rmse": float(np.sqrt(mean_squared_error(y, pred))),
              "r2": float(r2_score(y, pred)) if len(y) > 1 else math.nan,
              "n_covered": int(covered.sum()), "coverage_90": float(covered.mean()),
              "coverage_ci_low": low, "coverage_ci_high": high,
              "mean_interval_width": float(width.mean()), "width_fraction_27": float(width.mean() / 27)}
    if label is not None:
        ci, identity = bootstrap_means(np.column_stack([absolute, width]), label)
        result.update(mae_ci_low=float(ci[0, 0]), mae_ci_high=float(ci[1, 0]),
                      new_resampling_mae_ci_low=float(ci[0, 0]), new_resampling_mae_ci_high=float(ci[1, 0]),
                      width_ci_low=float(ci[0, 1]), width_ci_high=float(ci[1, 1]),
                      width_fraction_27_ci_low=float(ci[0, 1] / 27), width_fraction_27_ci_high=float(ci[1, 1] / 27),
                      new_resampling_draws=DRAWS, new_resampling_seed=SEED,
                      new_resampling_stream=identity, coverage_ci_method="Wilson 95%", mae_ci_method="New 5000-draw paired-session percentile stream; conditional on fitted predictions")
    return result


def paired(group, later, earlier, later_rep=None, earlier_rep=None):
    left = group[group.model.eq(earlier)]
    right = group[group.model.eq(later)]
    if later_rep is not None:
        right = right[right.representation.eq(later_rep)]
    if earlier_rep is not None:
        left = left[left.representation.eq(earlier_rep)]
    left = left.set_index("student_id").sort_index()
    right = right.set_index("student_id").sort_index()
    if left.index.duplicated().any() or right.index.duplicated().any() or not left.index.equals(right.index):
        raise ValueError("Incremental prediction comparison is not completely paired")
    if not np.array_equal(left.actual_posttest.to_numpy(float), right.actual_posttest.to_numpy(float)):
        raise ValueError("Paired real outcomes differ")
    a = np.abs(left.actual_posttest.to_numpy(float) - left.predicted_posttest.to_numpy(float))
    b = np.abs(right.actual_posttest.to_numpy(float) - right.predicted_posttest.to_numpy(float))
    return b - a, float(a.mean())


def contrast_row(group, later, earlier, label, identity, later_rep=None, earlier_rep=None, original=None):
    differences, reference_mae = paired(group, later, earlier, later_rep, earlier_rep)
    ci, rng_identity = bootstrap_means(differences, label)
    estimate = float(differences.mean())
    result = {**identity, "model": later, "reference_model": earlier,
              "later_model": later, "earlier_model": earlier, "n": len(differences),
              "mae_difference": estimate, "reference_mae": reference_mae,
              "difference_fraction_27": estimate / 27,
              "relative_change_in_reference_mae_percent": 100 * estimate / reference_mae,
              "new_resampling_ci_low": float(ci[0, 0]), "new_resampling_ci_high": float(ci[1, 0]),
              "new_ci_fraction_27_low": float(ci[0, 0] / 27), "new_ci_fraction_27_high": float(ci[1, 0] / 27),
              "new_resampling_draws": DRAWS, "new_resampling_seed": SEED, "new_resampling_stream": rng_identity,
              "original_mae_difference": math.nan, "original_ci_low": math.nan, "original_ci_high": math.nan,
              "original_bootstrap_draws": math.nan,
              "interpretation": "Negative absolute-error difference means improved MAE; all intervals pointwise and conditional on the fitted models"}
    if original is not None:
        result.update(original_mae_difference=float(original["mae_difference"]),
                      original_ci_low=float(original["paired_boot_ci_low"]),
                      original_ci_high=float(original["paired_boot_ci_high"]),
                      original_bootstrap_draws=int(original.get("bootstrap_replicates", original.get("bootstrap_draws", 2000))))
        if not np.isclose(estimate, result["original_mae_difference"], rtol=0, atol=1e-11):
            raise ValueError("Original paired point estimate does not reproduce")
    return result


def recompute_all(predictions, old_metrics, old_presentation, keys, protocol, output, name):
    rows, consistency = [], []
    original = old_metrics.set_index(keys)
    for identity_tuple, group in predictions.groupby(keys, sort=True):
        identity_tuple = identity_tuple if isinstance(identity_tuple, tuple) else (identity_tuple,)
        identity = dict(zip(keys, identity_tuple))
        label = "metrics|" + protocol + "|" + json.dumps(identity, sort_keys=True)
        recomputed = metrics(group, label)
        previous = original.loc[identity_tuple]
        if isinstance(previous, pd.DataFrame):
            raise ValueError("Ambiguous original metrics")
        row = {**previous.to_dict(), **identity, **recomputed, "analysis_protocol": protocol}
        if "family" not in row:
            row["family"] = "Ridge"
            row["representation"] = "none" if row["model"] in LEVELS[:2] else "tfidf"
        row["original_mae_ci_low"] = math.nan
        row["original_mae_ci_high"] = math.nan
        row["original_mae_ci_source"] = "not originally available"
        presentation = old_presentation[
            old_presentation.analysis_protocol.eq(protocol)
            & old_presentation.window_minutes.eq(identity["window_minutes"])
            & old_presentation.model.eq(identity["model"])
            & old_presentation.family.eq(row["family"])
            & old_presentation.representation.eq(row["representation"])
            & old_presentation.validation.eq(identity["validation"])]
        if len(presentation) == 1:
            row.update(original_mae_ci_low=float(presentation.iloc[0].mae_ci_low),
                       original_mae_ci_high=float(presentation.iloc[0].mae_ci_high),
                       original_mae_ci_source="original results/Table_2_Model_Performance.csv, 2000 draws")
        if "mae_ci_low" in previous:
            row["original_raw_metric_mae_ci_low"] = float(previous["mae_ci_low"])
            row["original_raw_metric_mae_ci_high"] = float(previous["mae_ci_high"])
        audit = {**identity, "analysis_protocol": protocol}
        for metric in METRIC_KEYS:
            previous_value, new_value = float(previous[metric]), float(recomputed[metric])
            difference = abs(previous_value - new_value)
            audit[f"original_{metric}"] = previous_value
            audit[f"recomputed_{metric}"] = new_value
            audit[f"absolute_difference_{metric}"] = difference
            if not np.isclose(previous_value, new_value, rtol=0, atol=1e-10, equal_nan=True):
                raise ValueError(f"Metric mismatch for {identity}: {metric}")
        audit["all_point_metrics_reproduced"] = True
        consistency.append(audit)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / name, index=False)
    return frame, consistency


def pool_leaveout(leaveout, output):
    pooled_metrics, pooled_contrasts = [], []
    for window, group in leaveout.groupby("window_minutes", sort=True):
        presets = sorted(group.ai_model_preset_id.unique())
        if len(presets) != 14:
            raise ValueError("Expected all 14 released preset identities")
        cluster_values = []
        for preset in presets:
            block = group[group.ai_model_preset_id.eq(preset)]
            base = block[block.model.eq(LEVELS[0])].set_index("student_id").sort_index()
            columns = []
            for model in LEVELS:
                sub = block[block.model.eq(model)].set_index("student_id").sort_index()
                if not sub.index.equals(base.index) or not np.array_equal(sub.actual_posttest, base.actual_posttest):
                    raise ValueError("Unpaired leave-preset-out model quantities")
                y, p, absolute, coverage, width = session_values(sub)
                columns.extend([absolute, coverage, width])
            cluster_values.append(np.column_stack(columns).astype(np.float64))
        sizes = np.array([len(values) for values in cluster_values], dtype=np.int64)
        if sizes.sum() != 2139:
            raise ValueError("The pooled leave-preset-out cohort is not the 2139 released sessions")
        means = np.array([values.mean(axis=0) for values in cluster_values])
        point = {"preset_macro": means.mean(axis=0),
                 "session_weighted": (means * sizes[:, None]).sum(axis=0) / sizes.sum()}
        for scheme in ("preset_cluster", "two_stage"):
            rng, rng_identity = stream(f"pooled|{window}|{scheme}")
            selected = rng.integers(0, len(presets), size=(DRAWS, len(presets)))
            sampled_sizes = sizes[selected]
            if scheme == "preset_cluster":
                sampled_means = means[selected]
            else:
                sampled_means = np.empty((DRAWS, len(presets), means.shape[1]), dtype=np.float64)
                for cluster, values in enumerate(cluster_values):
                    rows, slots = np.nonzero(selected == cluster)
                    for start in range(0, len(rows), 128):
                        stop = min(start + 128, len(rows))
                        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
                        sampled_means[rows[start:stop], slots[start:stop]] = values[indices].mean(axis=1)
            simulations = {
                "preset_macro": sampled_means.mean(axis=1),
                "session_weighted": (sampled_means * sampled_sizes[:, :, None]).sum(axis=1) / sampled_sizes.sum(axis=1)[:, None],
            }
            for estimand, simulated in simulations.items():
                ci = np.quantile(simulated, [0.025, 0.975], axis=0)
                context = {"window_minutes": int(window), "validation": "leave_preset_out_pooled",
                           "estimand": estimand, "bootstrap_scheme": scheme, "n_sessions": int(sizes.sum()),
                           "n_presets": len(presets), "bootstrap_draws": DRAWS, "seed": SEED, "random_stream": rng_identity,
                           "uncertainty_scope": "Conditional descriptive sensitivity: source-training overlap and unidentified person overlap are not resampled; no unconditional transfer guarantee"}
                for index, model in enumerate(LEVELS):
                    at = index * 3
                    pooled_metrics.append({**context, "model": model,
                        "mae": float(point[estimand][at]), "mae_ci_low": float(ci[0, at]), "mae_ci_high": float(ci[1, at]),
                        "coverage_90": float(point[estimand][at + 1]), "coverage_ci_low": float(ci[0, at + 1]), "coverage_ci_high": float(ci[1, at + 1]),
                        "mean_interval_width": float(point[estimand][at + 2]), "width_ci_low": float(ci[0, at + 2]), "width_ci_high": float(ci[1, at + 2]),
                        "width_fraction_27": float(point[estimand][at + 2] / 27),
                        "width_fraction_27_ci_low": float(ci[0, at + 2] / 27), "width_fraction_27_ci_high": float(ci[1, at + 2] / 27)})
                differences = simulated[:, 9] - simulated[:, 0]
                difference_ci = np.quantile(differences, [0.025, 0.975])
                delta = float(point[estimand][9] - point[estimand][0])
                pooled_contrasts.append({**context, "model": LEVELS[3], "reference_model": LEVELS[0],
                                        "mae_difference": delta, "new_resampling_ci_low": float(difference_ci[0]),
                                        "new_resampling_ci_high": float(difference_ci[1]), "difference_fraction_27": delta / 27,
                                        "new_ci_fraction_27_low": float(difference_ci[0] / 27), "new_ci_fraction_27_high": float(difference_ci[1] / 27)})
    pd.DataFrame(pooled_metrics).to_csv(output / "A07_Leave_Preset_Out_Pooled_Estimands.csv", index=False)
    pd.DataFrame(pooled_contrasts).to_csv(output / "A08_Leave_Preset_Out_Pooled_Contrasts.csv", index=False)
    return pd.DataFrame(pooled_metrics), pd.DataFrame(pooled_contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    delivery = Path(__file__).resolve().parents[1]
    parser.add_argument("--source", default=str(delivery.parent / "CJAI_StudentBench_Codex_Package"))
    parser.add_argument("--output", default=str(delivery / "07_Statistical_Appendix"))
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "NEW_ANALYSIS_SPECIFICATION.md").is_file():
        raise RuntimeError("The new analysis specification must be written before running this extension")
    paths = ["outputs/predictions.csv", "outputs/model_metrics.csv", "outputs/paired_mae_comparisons.csv",
             "outputs/advanced/predictions.csv", "outputs/advanced/model_metrics.csv", "outputs/advanced/paired_incremental_validity.csv",
             "results/Table_2_Model_Performance.csv", "outputs/session_split.csv", "processed/qa_summary.json",
             "outputs/advanced/embedding_manifest.json", "outputs/robustness/repeated_cv_fold_metrics.csv",
             "outputs/robustness/repeated_cv_paired_differences.csv", "outputs/robustness/repeated_cv_predictions.csv"]
    hashes = {relative: sha256(source / relative) for relative in paths}
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED, "draws": DRAWS,
                "statistical_specification_sha256": sha256(output / "NEW_ANALYSIS_SPECIFICATION.md"),
                "input_sha256": hashes, "source_code_sha256": sha256(__file__), "model_retraining": False,
                "synthetic_study_data": False, "output_session_level_data": False,
                "python": sys.version, "platform": platform.platform(),
                "random_stream_derivation": "numpy SeedSequence([20261104]+4 little-endian uint32 words from SHA256 of labelled aggregate estimand); PCG64; sessions sorted lexicographically before pairing",
                "new_analysis_status": "post hoc specified resampling of unchanged fitted prediction records, not preregistered",
                "confidence_interval_policy": "Original 2000 intervals remain in original_* columns; new 5000 stream is reported separately, never selected by significance"}
    baseline = pd.read_csv(source / paths[0], dtype={"student_id": "string"})
    advanced = pd.read_csv(source / paths[3], dtype={"student_id": "string"})
    original_metrics = pd.read_csv(source / paths[1])
    advanced_metrics = pd.read_csv(source / paths[4])
    old_primary = pd.read_csv(source / paths[2])
    old_advanced = pd.read_csv(source / paths[5])
    old_presentation = pd.read_csv(source / paths[6])
    print("Recompute all 240 baseline and 96 advanced prediction sets", flush=True)
    baseline_results, audit_a = recompute_all(baseline, original_metrics, old_presentation,
        ["validation", "window_minutes", "model"], "supplied_Ridge_4fold", output, "A01_All_Baseline_Recomputed_Metrics.csv")
    advanced_results, audit_b = recompute_all(advanced, advanced_metrics, old_presentation,
        ["validation", "window_minutes", "model", "representation", "family"], "common_3fold_4candidates", output, "A02_All_Advanced_Recomputed_Metrics.csv")
    pd.DataFrame(audit_a + audit_b).to_csv(output / "A00_Metric_Consistency_Audit.csv", index=False)
    fixed = baseline[baseline.validation.eq("fixed_holdout")]
    primary_rows = []
    for row in old_primary.to_dict("records"):
        window = int(row["window_minutes"])
        group = fixed[fixed.window_minutes.eq(window)]
        identity = {"window_minutes": window, "validation": "fixed_holdout", "family": "Ridge", "analysis_protocol": "supplied_Ridge_4fold"}
        primary_rows.append(contrast_row(group, row["model"], row["reference_model"],
            f"primary_contrast|{window}|{row['model']}|{row['reference_model']}", identity, original=row))
    primary_all = pd.DataFrame(primary_rows)
    primary_all.to_csv(output / "A03b_Original_Primary_All_20_Contrasts.csv", index=False)
    primary = primary_all[[pair in MAIN_PAIRS for pair in zip(primary_all.model, primary_all.reference_model)]].copy()
    primary.to_csv(output / "A03_Primary_Fixed_Holdout_Contrasts.csv", index=False)
    advanced_rows = []
    for (window, family), group in advanced.groupby(["window_minutes", "family"], sort=True):
        definitions = [(LEVELS[1], LEVELS[0], "none")] + [(later, earlier, representation)
            for later, earlier in MAIN_PAIRS[1:] for representation in ("tfidf", "embedding")]
        for later, earlier, representation in definitions:
            later_rep = "none" if later in LEVELS[:2] else representation
            earlier_rep = "none" if earlier in LEVELS[:2] else representation
            match = old_advanced[old_advanced.window_minutes.eq(window) & old_advanced.family.eq(family)
                & old_advanced.later_model.eq(later) & old_advanced.earlier_model.eq(earlier)
                & old_advanced.representation.eq("tfidf" if representation == "none" else representation)]
            original = match.iloc[0].to_dict() if len(match) == 1 else None
            identity = {"window_minutes": int(window), "validation": "fixed_holdout", "family": family,
                        "representation": representation, "analysis_protocol": "common_3fold_4candidates"}
            advanced_rows.append(contrast_row(group, later, earlier,
                f"advanced_contrast|{window}|{family}|{representation}|{later}|{earlier}", identity,
                later_rep, earlier_rep, original))
    advanced_contrasts = pd.DataFrame(advanced_rows)
    advanced_contrasts.to_csv(output / "A04_Advanced_All_Contrasts.csv", index=False)
    representation_rows = []
    for (window, family), group in advanced.groupby(["window_minutes", "family"], sort=True):
        for level in LEVELS[2:]:
            identity = {"window_minutes": int(window), "validation": "fixed_holdout", "family": family,
                        "representation": "embedding", "reference_representation": "tfidf",
                        "comparison": "embedding minus TF-IDF", "analysis_protocol": "common_3fold_4candidates"}
            representation_rows.append(contrast_row(group, level, level,
                f"representation_contrast|{window}|{family}|{level}|embedding_minus_tfidf", identity,
                "embedding", "tfidf"))
    pd.DataFrame(representation_rows).to_csv(output / "A14_Representation_Comparisons.csv", index=False)
    cv_selected = advanced_results.loc[advanced_results.groupby(["window_minutes", "model"]).inner_train_cv_mae.idxmin()].copy()
    cv_selected["selection_basis"] = "Minimum original training-only CV MAE; test error never used for selection"
    cv_selected["cv_folds"] = 3
    cv_selected["candidate_count_per_family"] = 4
    baseline_selection = baseline_results[baseline_results.validation.eq("fixed_holdout")].copy()
    baseline_selection["selection_basis"] = "Original supplied Ridge reference, alpha selected by training-only CV"
    baseline_selection["cv_folds"] = 4
    baseline_selection["candidate_count_per_family"] = 4
    pd.concat([baseline_selection, cv_selected], ignore_index=True).to_csv(output / "A15_Training_CV_Selection_Overview.csv", index=False)
    leaveout = baseline[baseline.validation.str.startswith("leave_out__")].copy()
    if not (leaveout.validation.str.removeprefix("leave_out__") == leaveout.ai_model_preset_id).all():
        raise ValueError("A leave-preset-out prediction has the wrong held-out identity")
    leave_metrics = baseline_results[baseline_results.validation.str.startswith("leave_out__")].copy()
    leave_metrics["preset"] = leave_metrics.validation.str.removeprefix("leave_out__")
    leave_metrics["ai_model_preset_id"] = leave_metrics.preset
    leave_metrics.to_csv(output / "A05_Leave_Preset_Out_Metrics.csv", index=False)
    leave_rows = []
    for (validation, window), group in leaveout.groupby(["validation", "window_minutes"], sort=True):
        preset = validation.removeprefix("leave_out__")
        leave_rows.append(contrast_row(group, LEVELS[3], LEVELS[0], f"logo_contrast|{preset}|{window}",
            {"validation": validation, "window_minutes": int(window), "preset": preset,
             "ai_model_preset_id": preset, "family": "Ridge", "representation": "tfidf"}))
    leave_contrasts = pd.DataFrame(leave_rows)
    leave_contrasts.to_csv(output / "A06_Leave_Preset_Out_Paired_Contrasts.csv", index=False)
    print("Bootstrap all 14 held-out presets with both declared estimands and both resampling schemes", flush=True)
    pool_metrics, pool_contrasts = pool_leaveout(leaveout, output)
    subgroup_rows = []
    for validation, frame in (("fixed_holdout", fixed), ("leave_preset_out_pooled", leaveout)):
        for (window, model), group in frame.groupby(["window_minutes", "model"], sort=True):
            base = {"validation": validation, "window_minutes": int(window), "model": model, "family": "Ridge"}
            subgroup_rows.append({**base, "grouping": "overall", "group": "all", "instrument_id": "all", "ai_model_preset_id": "all", **metrics(group)})
            for grouping in ("instrument_id", "ai_model_preset_id"):
                for name, sub in group.groupby(grouping, sort=True):
                    subgroup_rows.append({**base, "grouping": grouping, "group": name,
                        "instrument_id": name if grouping == "instrument_id" else "all",
                        "ai_model_preset_id": name if grouping == "ai_model_preset_id" else "all", **metrics(sub)})
            for (instrument, preset), sub in group.groupby(["instrument_id", "ai_model_preset_id"], sort=True):
                subgroup_rows.append({**base, "grouping": "instrument_x_preset", "group": f"{instrument}__{preset}",
                                      "instrument_id": instrument, "ai_model_preset_id": preset, **metrics(sub)})
    subgroup = pd.DataFrame(subgroup_rows)
    subgroup.to_csv(output / "A09_Calibration_Subgroups.csv", index=False)
    overview = []
    for interval_stream in ("original_2000", "new_5000"):
        low = "original_ci_low" if interval_stream == "original_2000" else "new_resampling_ci_low"
        high = "original_ci_high" if interval_stream == "original_2000" else "new_resampling_ci_high"
        eligible = advanced_contrasts.dropna(subset=[low, high])
        for by, grouped in (("all", [("all", eligible)]), ("window_minutes", eligible.groupby("window_minutes")),
                            ("family", eligible.groupby("family")), ("model_vs_reference", eligible.assign(
                                model_vs_reference=eligible.model + " minus " + eligible.reference_model).groupby("model_vs_reference"))):
            for name, sub in grouped:
                overview.append({"interval_stream": interval_stream, "grouping": by, "group": name,
                    "n_contrasts": len(sub), "pointwise_beneficial": int(sub[high].lt(0).sum()),
                    "pointwise_worse": int(sub[low].gt(0).sum()),
                    "interval_includes_zero": int((sub[low].le(0) & sub[high].ge(0)).sum()),
                    "multiplicity_adjusted": False, "selection_of_winners": False})
    pd.DataFrame(overview).to_csv(output / "A10_Advanced_Contrast_Stability_Overview.csv", index=False)
    practical = pd.concat([primary.assign(source_analysis="primary"), advanced_contrasts.assign(source_analysis="advanced")], ignore_index=True)
    practical[practical.window_minutes.eq(30)].to_csv(output / "A11_Thirty_Minute_Contrasts_And_Scale.csv", index=False)
    folds = pd.read_csv(source / "outputs/robustness/repeated_cv_fold_metrics.csv")
    repeats = pd.read_csv(source / "outputs/robustness/repeated_cv_paired_differences.csv")
    folds.to_csv(output / "A12_Repeated_CV_Fold_Metrics.csv", index=False)
    repeats.to_csv(output / "A12b_Repeated_CV_Seed_Differences.csv", index=False)
    encoder = json.loads((source / "outputs/advanced/embedding_manifest.json").read_text(encoding="utf-8"))
    truncation = [{"window_minutes": int(window), "n_real_sessions": 2139, "truncated_texts": int(count),
                   "truncated_fraction": int(count) / 2139, "max_seq_length": encoder["max_seq_length"],
                   "dimension": encoder["dimension"], "model": encoder["model"], "revision": encoder["revision"]}
                  for window, count in encoder["truncation_by_window"].items()]
    pd.DataFrame(truncation).to_csv(output / "A13_Encoder_Truncation_By_Window.csv", index=False)
    save_json(output / "ENCODER_METHOD_METADATA.json", {key: value for key, value in encoder.items() if key not in ("input_text_sha256",)})
    after_hashes = {relative: sha256(source / relative) for relative in paths}
    if hashes != after_hashes:
        raise RuntimeError("An original source artifact changed during the extension")
    manifest.update(finished_utc=datetime.now(timezone.utc).isoformat(), original_inputs_unchanged=True,
                    complete=True, counts={"baseline_metric_sets": len(baseline_results), "advanced_metric_sets": len(advanced_results),
                    "primary_main_contrasts": len(primary), "primary_all_original_contrasts": len(primary_all),
                    "advanced_all_contrasts": len(advanced_contrasts), "original_advanced_intervals_retained": int(advanced_contrasts.original_ci_low.notna().sum()),
                    "representation_comparisons": len(representation_rows),
                    "logo_preset_window_contrasts": len(leave_contrasts), "pooled_estimand_metric_sets": len(pool_metrics),
                    "pooled_estimand_contrasts": len(pool_contrasts), "calibration_subgroup_sets": len(subgroup)},
                    original_input_hashes_after=after_hashes,
                    limitations="All resampling is conditional on original fitted predictions. Shared source training, fixed model selection, curated presets, and unidentified person overlap are not removed by cluster/two-stage bootstrap. No unconditional domain-generalization or person-independent uncertainty guarantee.")
    manifest["aggregate_output_sha256"] = {p.name: sha256(p) for p in sorted(output.glob("*.csv"))}
    save_json(output / "NEW_ANALYSIS_MANIFEST.json", manifest)
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    print("Complete. Original source hashes unchanged; no session-level records exported.", flush=True)


if __name__ == "__main__":
    main()
