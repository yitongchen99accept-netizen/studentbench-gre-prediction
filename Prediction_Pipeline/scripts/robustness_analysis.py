#!/usr/bin/env python3
"""Prespecified real-data StudentBench sensitivity analyses (see docs/ROBUSTNESS_PLAN.md)."""
from __future__ import annotations

import os
for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import argparse
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from build_features import MAIN_GLOB, compute_features, numeric, parse_records
from train_models import FEATURE_SETS, SEED, conformal_q, construct_model, metrics


class TrainingWinsorizer(TransformerMixin, BaseEstimator):
    """Fold-local tail cutoffs; receives only training-imputed numeric values."""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        array = np.asarray(X, dtype=float)
        self.lower_ = np.quantile(array, self.lower, axis=0)
        self.upper_ = np.quantile(array, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes, n):
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    rate = successes / n
    denominator = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return center - radius, center + radius


def load_frame(processed):
    qa = json.loads((processed / "qa_summary.json").read_text(encoding="utf-8"))
    if (qa.get("raw_profiles") != 2139 or qa.get("included_sessions") != 2139
            or qa.get("assessment_score_mismatches") != 0
            or qa.get("assessment_score_unverified", 0) != 0
            or not qa.get("assessment_audit_passed", False)):
        raise RuntimeError("STOP: complete main-cohort scoring QA has not passed")
    frame = pd.read_csv(processed / "early_features.csv", dtype={"student_id": str})
    texts = pd.read_json(processed / "early_student_text_LOCAL_ONLY.jsonl", lines=True, dtype={"student_id": str})
    frame = frame.merge(texts, on=["student_id", "window_minutes"], how="left", validate="one_to_one")
    frame["student_text"] = frame["student_text"].fillna("")
    if set(frame.window_minutes) != {5, 10, 20, 30}:
        raise RuntimeError("STOP: required four windows are absent")
    if frame.duplicated(["student_id", "window_minutes"]).any():
        raise RuntimeError("STOP: duplicate session-window")
    if len(frame) != 2139 * 4:
        raise RuntimeError("STOP: incomplete session-window grid")
    return frame, qa


def fit_general(frame, indices, kind, seed, robust=False):
    model = construct_model(kind)
    if robust:
        preprocessing = model.named_steps["preprocess"]
        replacement = []
        for name, transformer, columns in preprocessing.transformers:
            if name == "numeric":
                transformer = Pipeline([
                    ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                    ("winsorize", TrainingWinsorizer()),
                    ("scale", RobustScaler()),
                ])
            replacement.append((name, transformer, columns))
        preprocessing.transformers = replacement
    k = min(4, max(2, len(indices) // 20))
    search = GridSearchCV(model, {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]},
                          cv=KFold(k, shuffle=True, random_state=seed),
                          scoring="neg_mean_absolute_error", n_jobs=1, refit=True,
                          error_score="raise", return_train_score=True)
    search.fit(frame.iloc[indices], frame.iloc[indices]["_outcome"].to_numpy(float))
    trace = pd.DataFrame(search.cv_results_)
    trace = trace[[c for c in trace if c.startswith("split") or c.startswith("mean_")
                   or c.startswith("std_") or c.startswith("rank_") or c == "param_ridge__alpha"]]
    return search.best_estimator_, float(search.best_params_["ridge__alpha"]), -float(search.best_score_), trace


def make_derived_frames(primary, raw, derived_dir):
    """Recompute alternate cutoffs from original trajectories; never final-state files."""
    derived_dir.mkdir(parents=True, exist_ok=True)
    templates = primary[primary.window_minutes == 30].set_index("student_id")
    variants = {"relaxed_timestamp_30min": []}
    for budget in (5, 10, 20):
        variants[f"first_{budget}_student_messages"] = []
    for ordinal, path in enumerate(sorted((raw / "1_main_leaderboard_data").glob(MAIN_GLOB)), 1):
        profile = json.loads(path.read_text(encoding="utf-8"))
        sid = str(profile["student_id"])
        if sid not in templates.index:
            raise RuntimeError(f"Unexpected unaudited profile: {sid}")
        start = numeric(profile.get("assigned_intervention_started_elapsed_seconds"))
        trajectory = parse_records(path.parent.parent / "ai_tutoring_data" / "student_ai_tutor_interaction_trajectory.csv")
        if start is None or trajectory is None:
            raise RuntimeError(f"Missing raw trajectory/start: {sid}")
        base = templates.loc[sid].to_dict()
        base["student_id"] = sid
        features, text = compute_features(trajectory, start, 30, timing_policy="relaxed")
        variants["relaxed_timestamp_30min"].append({**base, **features, "student_text": text})
        for budget in (5, 10, 20):
            features, text = compute_features(trajectory, start, 60, timing_policy="strict",
                                              message_limit=budget, message_limit_actor="student")
            variants[f"first_{budget}_student_messages"].append({
                **base, **features, "window_minutes": np.nan, "student_text": text,
                "message_budget": budget, "maximum_observation_minutes": 60,
                "below_message_budget": features["student_messages"] < budget,
            })
        if ordinal % 250 == 0:
            print(f"Alternate-cutoff features {ordinal}/2139", flush=True)
    frames = {}
    summaries = []
    for scenario, records in variants.items():
        derived = pd.DataFrame(records)
        if len(derived) != 2139 or set(derived.student_id) != set(templates.index):
            raise RuntimeError(f"Incomplete alternate feature frame: {scenario}")
        derived.to_json(derived_dir / f"{scenario}_LOCAL_ONLY.jsonl", orient="records", lines=True)
        summaries.append({"scenario": scenario, "n_sessions": len(derived),
                          "n_below_message_budget": int(derived.get("below_message_budget", pd.Series(False, index=derived.index)).sum()),
                          "student_messages_median": float(derived.student_messages.median()),
                          "observed_prefix_duration_median_s": float(derived.observed_prefix_duration_s.median())
                              if "observed_prefix_duration_s" in derived else np.nan,
                          "observed_prefix_duration_max_s": float(derived.observed_prefix_duration_s.max())
                              if "observed_prefix_duration_s" in derived else np.nan})
        frames[scenario] = derived
    pd.DataFrame(summaries).to_csv(derived_dir / "cutoff_summary.csv", index=False)
    return frames, summaries


def read_irt(raw):
    records = []
    for path in sorted((raw / "1_main_leaderboard_data").glob(MAIN_GLOB)):
        profile = json.loads(path.read_text(encoding="utf-8"))
        records.append({"student_id": str(profile["student_id"]),
                        "pretest_irt_theta": numeric(profile.get("pretest_irt_theta")),
                        "posttest_irt_theta": numeric(profile.get("posttest_irt_theta"))})
    return pd.DataFrame(records)


def save_irt_bundle(destination, scenario, kind, model, sub, train_ix, q):
    location = destination / "IRT_models"
    location.mkdir(exist_ok=True)
    baseline = sub.iloc[train_ix][["student_id", "pretest_score_points"]].sort_values("student_id")
    baseline_digest = hashlib.sha256(baseline.to_csv(index=False).encode()).hexdigest()
    joblib.dump({"model": model, "scenario": scenario, "feature_level": kind, "conformal_q": q,
                 "baseline_source_field": "pretest_score_points", "pretheta_input_used": False,
                 "target_source_field": "posttest_irt_theta", "target_role": "retrospective outcome measurement",
                 "training_baseline_sha256": baseline_digest,
                 "training_student_ids": sorted(sub.iloc[train_ix].student_id.tolist())},
                location / f"{scenario}__{kind}.joblib", compress=3)


def refresh_irt_only(primary, raw, output_root, destination, seed):
    """Late availability correction: refit exactly eight IRT models using raw pretest."""
    old_manifest_path = destination / "robustness_manifest.json"
    manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    previous_manifest_digest = sha256(old_manifest_path)
    metric_path = destination / "sensitivity_metrics.csv"
    prediction_path = destination / "sensitivity_predictions.csv"
    trace_path = destination / "sensitivity_tuning_trace.csv"
    old_metrics = pd.read_csv(metric_path, float_precision="round_trip")
    old_predictions = pd.read_csv(prediction_path, dtype={"student_id": str}, float_precision="round_trip")
    old_trace = pd.read_csv(trace_path, float_precision="round_trip")
    old_irt = old_metrics.scenario.str.startswith("IRT_")
    require_count = int(old_irt.sum())
    if require_count != 8:
        raise RuntimeError(f"Expected exactly eight prior IRT fits, found {require_count}")
    log_dir = Path("logs")
    archive = log_dir / "IRT_pretheta_DIAGNOSTIC_metrics.csv"
    if not archive.exists():
        old_metrics[old_irt].to_csv(archive, index=False)
        old_predictions[old_predictions.scenario.str.startswith("IRT_")].to_csv(log_dir / "IRT_pretheta_DIAGNOSTIC_predictions.csv", index=False)
    split = pd.read_csv(output_root / "session_split.csv", dtype={"student_id": str}).set_index("student_id").split
    irt = read_irt(raw)
    thirty = primary[primary.window_minutes.eq(30)]
    results, predictions, traces = [], [], []
    for instrument in ("gre_quant", "gre_verbal"):
        sub = thirty[thirty.instrument_id.eq(instrument)].merge(irt, on="student_id", validate="one_to_one")
        sub = sub[sub.posttest_irt_theta.notna()].reset_index(drop=True).copy()
        sub["_outcome"] = sub.posttest_irt_theta
        scenario = f"IRT_{instrument}_30min"
        indices = {part: np.flatnonzero(sub.student_id.map(split).eq(part)) for part in ("train", "calibration", "test")}
        tr, ca, te = (indices[part] for part in ("train", "calibration", "test"))
        for kind in FEATURE_SETS:
            print(f"IRT availability correction {scenario} {kind}; baseline=observed raw pretest", flush=True)
            model, penalty, inner_mae, trace = fit_general(sub, tr, kind, seed)
            trace.insert(0, "model", kind)
            trace.insert(0, "scenario", scenario)
            traces.append(trace)
            pred_cal = model.predict(sub.iloc[ca])
            pred = model.predict(sub.iloc[te])
            q = conformal_q(sub.iloc[ca]._outcome.to_numpy(), pred_cal)
            lower, upper = pred - q, pred + q
            actual = sub.iloc[te]._outcome.to_numpy(float)
            low, high = wilson(int(np.sum((actual >= lower) & (actual <= upper))), len(actual))
            results.append({"scenario": scenario, "model": kind, "target": "posttest_irt_theta",
                            "n_train": len(tr), "n_calibration": len(ca), "n_test": len(te),
                            "ridge_alpha": penalty, "inner_train_cv_mae": inner_mae, "conformal_q": q,
                            **metrics(actual, pred, lower, upper), "coverage_ci_low": low, "coverage_ci_high": high,
                            "robust_numeric_preprocessing": False})
            for ordinal, (_, row) in enumerate(sub.iloc[te].iterrows()):
                predictions.append({"scenario": scenario, "model": kind, "student_id": row.student_id,
                                    "instrument_id": row.instrument_id, "ai_model_preset_id": row.ai_model_preset_id,
                                    "target": "posttest_irt_theta", "actual": actual[ordinal], "predicted": float(pred[ordinal]),
                                    "lower": float(lower[ordinal]), "upper": float(upper[ordinal])})
            save_irt_bundle(destination, scenario, kind, model, sub, tr, q)
    retained_metrics = old_metrics[~old_irt].copy()
    retained_predictions = old_predictions[~old_predictions.scenario.str.startswith("IRT_")].copy()
    refreshed_metrics = pd.concat([retained_metrics, pd.DataFrame(results)], ignore_index=True)
    refreshed_predictions = pd.concat([retained_predictions, pd.DataFrame(predictions)], ignore_index=True)
    refreshed_metrics.to_csv(metric_path, index=False)
    refreshed_predictions.to_csv(prediction_path, index=False)
    pd.concat([old_trace[~old_trace.scenario.str.startswith("IRT_")], *traces], ignore_index=True).to_csv(trace_path, index=False)
    paired_comparisons(refreshed_predictions.to_dict("records"), destination, seed)
    manifest["plan_sha256"] = sha256(Path("docs/ROBUSTNESS_PLAN.md"))
    manifest["irt_predictor_availability_amendment"] = {
        "updated_utc": datetime.now(timezone.utc).isoformat(), "previous_manifest_sha256": previous_manifest_digest,
        "reason": "Independent early availability of official pretest IRT item calibration is not established",
        "baseline_source_field": "pretest_score_points", "pretheta_input_used": False,
        "target_source_field": "posttest_irt_theta", "target_role": "retrospective outcome measurement",
        "IRT_model_fits_refreshed": len(results), "other_model_fits_unchanged": len(retained_metrics),
        "other_prediction_rows_unchanged": len(retained_predictions), "not_selected_on_result_or_significance": True,
        "diagnostic_archive": str(archive), "source_evidence": "Official field_dictionary.csv and README: original item calibration cannot be repeated"}
    manifest["irt_outcome_specification"] = {"baseline_source_field": "pretest_score_points", "pretheta_input_used": False,
                                             "target_source_field": "posttest_irt_theta", "target_role": "retrospective outcome measurement"}
    manifest["validation_summary"] = verify_outputs(primary, raw, output_root, destination)
    manifest["validation_updated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["output_sha256"] = {str(path.relative_to(destination)): sha256(path) for path in destination.rglob("*")
                                  if path.is_file() and path.name != "robustness_manifest.json"}
    old_manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps(manifest["irt_predictor_availability_amendment"]), flush=True)


def gain_analysis(primary, output_root, destination):
    path = output_root / "predictions.csv"
    if not path.exists():
        return {"analysis": "gain_transformation", "status": "pending",
                "reason": "Primary predictions.csv not yet present; rerun with --gain-only after primary completion"}
    predictions = pd.read_csv(path, dtype={"student_id": str})
    predictions = predictions[predictions.validation == "fixed_holdout"].copy()
    baselines = primary[["student_id", "window_minutes", "pretest_score_points"]]
    predictions = predictions.merge(baselines, on=["student_id", "window_minutes"], validate="many_to_one")
    records = []
    for (window, model), group in predictions.groupby(["window_minutes", "model"], sort=True):
        actual = group.actual_posttest.to_numpy(float)
        pred = group.predicted_posttest.to_numpy(float)
        pre = group.pretest_score_points.to_numpy(float)
        gain = actual - pre
        gain_pred = pred - pre
        lower = group.conformal_lower.to_numpy(float) - pre
        upper = group.conformal_upper.to_numpy(float) - pre
        identity_error = float(np.max(np.abs((actual - pred) - (gain - gain_pred))))
        if identity_error > 1e-10:
            raise RuntimeError("Gain/posttest residual identity failed")
        records.append({"analysis": "gain_transformation", "window_minutes": window, "model": model,
                        **metrics(gain, gain_pred, lower, upper), "residual_identity_max_abs_error": identity_error,
                        "interpretation": "Posttest predictions minus observed pretest; no independent gain-model evidence"})
    pd.DataFrame(records).to_csv(destination / "gain_metrics.csv", index=False)
    predictions["actual_gain"] = predictions.actual_posttest - predictions.pretest_score_points
    predictions["predicted_gain"] = predictions.predicted_posttest - predictions.pretest_score_points
    predictions["gain_lower"] = predictions.conformal_lower - predictions.pretest_score_points
    predictions["gain_upper"] = predictions.conformal_upper - predictions.pretest_score_points
    predictions.to_csv(destination / "gain_predictions.csv", index=False)
    return {"analysis": "gain_transformation", "status": "completed", "model_window_rows": len(records)}


def repeated_cv(frame, destination, seed):
    frame = frame[frame.window_minutes == 30].reset_index(drop=True).copy()
    frame["_outcome"] = frame.posttest_score_points
    strata = frame.instrument_id.astype(str) + "__" + frame.ai_model_preset_id.astype(str)
    description = "instrument_and_AI_preset"
    if strata.value_counts().min() < 3:
        strata = frame.instrument_id.astype(str)
        description = "instrument"
    results, predictions = [], []
    for current_seed in (seed, seed + 1, seed + 2):
        outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=current_seed)
        for fold, (train_ix, test_ix) in enumerate(outer.split(frame, strata), 1):
            for model in ("M0_baseline", "M1_behavior"):
                print(f"Repeated CV seed={current_seed} fold={fold} {model}", flush=True)
                fitted, penalty, inner_mae, _ = fit_general(frame, train_ix, model, current_seed)
                actual = frame.iloc[test_ix]._outcome.to_numpy(float)
                pred = np.clip(fitted.predict(frame.iloc[test_ix]), 0, 27)
                results.append({"seed": current_seed, "outer_fold": fold, "model": model,
                                "n_train": len(train_ix), "n_test": len(test_ix), "strata": description,
                                "ridge_alpha": penalty, "inner_train_cv_mae": inner_mae,
                                "mae": float(mean_absolute_error(actual, pred)),
                                "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
                                "r2": float(r2_score(actual, pred))})
                for ordinal, (_, row) in enumerate(frame.iloc[test_ix].iterrows()):
                    predictions.append({"seed": current_seed, "outer_fold": fold, "model": model,
                                        "student_id": row.student_id, "actual": actual[ordinal],
                                        "predicted": pred[ordinal]})
            pd.DataFrame(results).to_csv(destination / "repeated_cv_fold_metrics.csv", index=False)
            pd.DataFrame(predictions).to_csv(destination / "repeated_cv_predictions.csv", index=False)
    prediction_frame = pd.DataFrame(predictions)
    paired = []
    for current_seed, group in prediction_frame.groupby("seed"):
        wide = group.pivot(index="student_id", columns="model", values="predicted")
        actual = group.drop_duplicates("student_id").set_index("student_id").actual.reindex(wide.index).to_numpy()
        delta = np.abs(actual - wide.M1_behavior.to_numpy()) - np.abs(actual - wide.M0_baseline.to_numpy())
        paired.append({"seed": current_seed, "n_sessions": len(delta), "mae_difference_M1_minus_M0": float(delta.mean()),
                       "interpretation": "Secondary repeated resampling; seeds are not independent samples"})
    pd.DataFrame(paired).to_csv(destination / "repeated_cv_paired_differences.csv", index=False)
    return {"analysis": "repeated_stratified_cv", "status": "completed", "fold_model_rows": len(results)}


def paired_comparisons(predictions, destination, seed):
    rows = []
    source = pd.DataFrame(predictions)
    if source.empty:
        return
    for scenario, group in source.groupby("scenario", sort=True):
        wide = group.pivot(index="student_id", columns="model", values="predicted")
        actual = group.drop_duplicates("student_id").set_index("student_id").actual.reindex(wide.index).to_numpy()
        scenario_seed = int(hashlib.sha256(scenario.encode()).hexdigest()[:8], 16) ^ seed
        rng = np.random.default_rng(scenario_seed)
        pairs = [("M1_behavior", "M0_baseline"), ("M2_student_text", "M1_behavior"),
                 ("M3_sequence", "M2_student_text"), ("M2_student_text", "M0_baseline"),
                 ("M3_sequence", "M0_baseline")]
        for newer, reference in pairs:
            if newer not in wide or reference not in wide:
                continue
            valid = np.isfinite(wide[newer]) & np.isfinite(wide[reference])
            delta = np.abs(actual[valid] - wide.loc[valid, newer].to_numpy()) - np.abs(actual[valid] - wide.loc[valid, reference].to_numpy())
            boot = np.empty(2000)
            for start in range(0, 2000, 100):
                indices = rng.integers(0, len(delta), size=(100, len(delta)))
                boot[start:start + 100] = delta[indices].mean(axis=1)
            rows.append({"scenario": scenario, "model": newer, "reference": reference, "n_test": len(delta),
                         "mae_difference": float(delta.mean()), "paired_boot_ci_low": float(np.quantile(boot, .025)),
                         "paired_boot_ci_high": float(np.quantile(boot, .975)), "bootstrap_resamples": 2000,
                         "interpretation": "Negative means lower MAE; pointwise exploratory 95% interval"})
    pd.DataFrame(rows).to_csv(destination / "sensitivity_paired_comparisons.csv", index=False)


def verify_outputs(primary, raw, output_root, destination, write_summary=True):
    """Reconcile every reported held-out metric and target against saved real inputs."""
    split = pd.read_csv(output_root / "session_split.csv", dtype={"student_id": str})
    original_test = set(split.loc[split.split.eq("test"), "student_id"])
    predicted = pd.read_csv(destination / "sensitivity_predictions.csv", dtype={"student_id": str})
    reported = pd.read_csv(destination / "sensitivity_metrics.csv")
    if predicted.duplicated(["scenario", "model", "student_id"]).any():
        raise RuntimeError("Sensitivity prediction keys are duplicated")
    if not set(predicted.student_id).issubset(original_test):
        raise RuntimeError("Sensitivity predictions contain training/calibration sessions")
    original = primary[primary.window_minutes.eq(30)].set_index("student_id")
    target_maps = {"posttest_score_points": original.posttest_score_points,
                   "gain_score_points": original.posttest_score_points - original.pretest_score_points,
                   "posttest_irt_theta": read_irt(raw).set_index("student_id").posttest_irt_theta}
    max_target_error = 0.0
    for target, group in predicted.groupby("target"):
        if target not in target_maps:
            raise RuntimeError(f"Unexpected sensitivity target {target}")
        expected = group.student_id.map(target_maps[target]).to_numpy(float)
        error = float(np.max(np.abs(group.actual.to_numpy(float) - expected)))
        if not np.allclose(group.actual.to_numpy(float), expected, rtol=0, atol=1e-9):
            raise RuntimeError(f"Saved sensitivity target differs from original input: {target}")
        max_target_error = max(max_target_error, error)
    max_metric_error = 0.0
    for _, row in reported.iterrows():
        group = predicted[predicted.scenario.eq(row.scenario) & predicted.model.eq(row.model)]
        actual = group.actual.to_numpy(float)
        prediction = group.predicted.to_numpy(float)
        if len(group) != row["n"] or len(group) != row.n_test:
            raise RuntimeError(f"Metric/prediction n mismatch: {row.scenario} {row.model}")
        recomputed = metrics(actual, prediction, group.lower.to_numpy(float), group.upper.to_numpy(float))
        for key in ("mae", "rmse", "r2", "coverage_90", "mean_interval_width"):
            error = abs(float(row[key]) - recomputed[key])
            if not np.isclose(float(row[key]), recomputed[key], rtol=0, atol=1e-9, equal_nan=True):
                raise RuntimeError(f"Metric/prediction mismatch: {row.scenario} {row.model} {key}")
            if np.isfinite(error):
                max_metric_error = max(max_metric_error, error)
    cutoff_summary = pd.read_csv(destination / "derived_features/cutoff_summary.csv")
    if (cutoff_summary.observed_prefix_duration_max_s > 3600 + 1e-8).any():
        raise RuntimeError("Alternative cutoff exceeds its 60-minute maximum")
    for budget in (5, 10, 20):
        derived = pd.read_json(destination / f"derived_features/first_{budget}_student_messages_LOCAL_ONLY.jsonl", lines=True)
        if derived.student_messages.gt(budget).any():
            raise RuntimeError(f"Student-message budget exceeded: {budget}")
    cv = pd.read_csv(destination / "repeated_cv_predictions.csv", dtype={"student_id": str})
    if cv.duplicated(["seed", "model", "student_id"]).any():
        raise RuntimeError("Repeated-CV session evaluated twice within one seed/model")
    for (seed, model), group in cv.groupby(["seed", "model"]):
        if set(group.student_id) != set(original.index):
            raise RuntimeError(f"Incomplete repeated-CV held-out session coverage: {seed} {model}")
    result = {"passed": True, "sensitivity_model_rows_checked": len(reported),
              "sensitivity_prediction_rows_checked": len(predicted),
              "fixed_holdout_membership_preserved": True,
              "max_source_target_error": max_target_error, "max_recomputed_metric_error": max_metric_error,
              "message_budget_caps_checked": [5, 10, 20], "maximum_cutoff_seconds": 3600,
              "repeated_cv_prediction_rows_checked": len(cv), "n_repeated_cv_seeds": int(cv.seed.nunique()),
              "gain_identity_checked_in_gain_analysis": (destination / "gain_metrics.csv").exists()}
    if write_summary:
        (destination / "validation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/studentbench_official"))
    parser.add_argument("--processed", type=Path, default=Path("processed"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/robustness"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--gain-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Reconcile saved targets, splits, cutoffs and metrics without refitting")
    parser.add_argument("--refresh-irt-only", action="store_true", help="Apply disclosed late IRT predictor-availability correction to exactly eight fits")
    parser.add_argument("--skip-repeated-cv", action="store_true", help="Explicitly disclose deferred CV; never silent")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame, qa = load_frame(args.processed)
    if args.refresh_irt_only:
        refresh_irt_only(frame, args.data, args.outputs, args.out, args.seed)
        return
    if args.verify_only:
        verified = verify_outputs(frame, args.data, args.outputs, args.out)
        manifest_path = args.out / "robustness_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["validation_summary"] = verified
            manifest["validation_updated_utc"] = datetime.now(timezone.utc).isoformat()
            manifest["validation_script_sha256"] = sha256(Path(__file__))
            manifest["output_sha256"] = {str(path.relative_to(args.out)): sha256(path)
                                         for path in args.out.rglob("*")
                                         if path.is_file() and path.name != "robustness_manifest.json"}
            manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        print(json.dumps(verified), flush=True)
        return
    if args.gain_only:
        result = gain_analysis(frame, args.outputs, args.out)
        (args.out / "gain_status.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        manifest_path = args.out / "robustness_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["statuses"] = [item for item in manifest.get("statuses", [])
                                    if item.get("analysis") != "gain_transformation"] + [result]
            manifest["gain_updated_utc"] = datetime.now(timezone.utc).isoformat()
            manifest["output_sha256"] = {str(path.relative_to(args.out)): sha256(path)
                                         for path in args.out.rglob("*")
                                         if path.is_file() and path.name != "robustness_manifest.json"}
            manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        print(json.dumps(result), flush=True)
        return
    split_path = args.outputs / "session_split.csv"
    split = pd.read_csv(split_path, dtype={"student_id": str})
    if split.student_id.duplicated().any() or set(split.student_id) != set(frame.student_id):
        raise RuntimeError("STOP: saved split does not uniquely cover audited sessions")
    if set(split.split) != {"train", "calibration", "test"}:
        raise RuntimeError("STOP: unexpected split labels")
    membership = split.set_index("student_id").split.to_dict()
    results, predictions, statuses, traces, counts = [], [], [], [], []
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
                "source_revision": qa.get("release_sha"), "python": platform.python_version(),
                "plan_sha256": sha256(Path("docs/ROBUSTNESS_PLAN.md")),
                "input_sha256": {str(path): sha256(path) for path in [split_path, args.processed / "early_features.csv", args.processed / "qa_summary.json"]},
                "feature_sets": {kind: {"numeric": columns, "student_text": text} for kind, (columns, text) in FEATURE_SETS.items()},
                "irt_outcome_specification": {"baseline_source_field": "pretest_score_points", "pretheta_input_used": False,
                                              "target_source_field": "posttest_irt_theta", "target_role": "retrospective outcome measurement"},
                "statuses": statuses, "analysis_kind": "sensitivity; no primary model selection", "threads": 1}

    def save():
        pd.DataFrame(results).to_csv(args.out / "sensitivity_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.out / "sensitivity_predictions.csv", index=False)
        pd.DataFrame(counts).drop_duplicates().to_csv(args.out / "sensitivity_sample_counts.csv", index=False)
        if traces:
            pd.concat(traces, ignore_index=True).to_csv(args.out / "sensitivity_tuning_trace.csv", index=False)
        (args.out / "robustness_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    def evaluate(sub, scenario, target="posttest_score_points", target_bounds=(0, 27), robust=False, kinds=None):
        sub = sub.copy().reset_index(drop=True)
        sub["_outcome"] = pd.to_numeric(sub[target], errors="coerce")
        n_missing = int(sub._outcome.isna().sum())
        sub = sub[sub._outcome.notna()].reset_index(drop=True)
        indices = {part: np.flatnonzero(sub.student_id.map(membership).eq(part).to_numpy())
                   for part in ("train", "calibration", "test")}
        sizes = {"n_" + part: len(index) for part, index in indices.items()}
        counts.append({"scenario": scenario, "n_eligible": len(sub), "n_missing_target_removed": n_missing,
                       "target": target, **sizes})
        if sizes["n_train"] < 40 or sizes["n_calibration"] < 20 or sizes["n_test"] < 10:
            statuses.append({"analysis": scenario, "status": "skipped", "reason": "Insufficient train/calibration/test observations", **sizes})
            save()
            return
        tr, ca, te = (indices[key] for key in ("train", "calibration", "test"))
        selected_kinds = list(FEATURE_SETS if kinds is None else kinds)
        completed_before = len(results)
        for kind in selected_kinds:
            print(f"Sensitivity {scenario} {kind} train/cal/test={len(tr)}/{len(ca)}/{len(te)}", flush=True)
            try:
                fitted, penalty, inner_mae, trace = fit_general(sub, tr, kind, args.seed, robust)
                trace.insert(0, "model", kind)
                trace.insert(0, "scenario", scenario)
                traces.append(trace)
                pred_ca = fitted.predict(sub.iloc[ca])
                pred = fitted.predict(sub.iloc[te])
                if target_bounds is not None:
                    pred_ca = np.clip(pred_ca, *target_bounds)
                    pred = np.clip(pred, *target_bounds)
                q = conformal_q(sub.iloc[ca]._outcome.to_numpy(), pred_ca)
                if target == "posttest_irt_theta":
                    save_irt_bundle(args.out, scenario, kind, fitted, sub, tr, q)
                lower, upper = pred - q, pred + q
                if target_bounds is not None:
                    lower = np.maximum(target_bounds[0], lower)
                    upper = np.minimum(target_bounds[1], upper)
                actual = sub.iloc[te]._outcome.to_numpy(float)
                coverage_low, coverage_high = (wilson(int(np.sum((actual >= lower) & (actual <= upper))), len(actual))
                                                if np.isfinite(q) else (float("nan"), float("nan")))
                results.append({"scenario": scenario, "model": kind, "target": target, **sizes,
                                "ridge_alpha": penalty, "inner_train_cv_mae": inner_mae, "conformal_q": q,
                                **metrics(actual, pred, lower, upper), "coverage_ci_low": coverage_low,
                                "coverage_ci_high": coverage_high, "robust_numeric_preprocessing": robust})
                for ordinal, (_, row) in enumerate(sub.iloc[te].iterrows()):
                    predictions.append({"scenario": scenario, "model": kind, "student_id": row.student_id,
                                        "instrument_id": row.instrument_id, "ai_model_preset_id": row.ai_model_preset_id,
                                        "target": target, "actual": actual[ordinal], "predicted": float(pred[ordinal]),
                                        "lower": float(lower[ordinal]), "upper": float(upper[ordinal])})
            except Exception as exc:
                statuses.append({"analysis": scenario, "model": kind, "status": "failed", "reason": repr(exc)})
                print(f"FAILED {scenario} {kind}: {exc!r}", flush=True)
            save()
        completed = len(results) - completed_before
        statuses.append({"analysis": scenario, "status": "completed" if completed == len(selected_kinds) else "partial_or_failed",
                         "n_model_fits_completed": completed, "n_model_fits_expected": len(selected_kinds), **sizes})

    for instrument in ("gre_quant", "gre_verbal"):
        for window in (5, 10, 20, 30):
            evaluate(frame[(frame.instrument_id == instrument) & (frame.window_minutes == window)],
                     f"within_{instrument}_{window}min")
    thirty = frame[frame.window_minutes == 30].copy()
    thirty["gain_score_points"] = thirty.posttest_score_points - thirty.pretest_score_points
    evaluate(thirty, "independently_fitted_gain_30min", target="gain_score_points", target_bounds=(-27, 27),
             kinds=("M0_baseline", "M1_behavior"))
    irt = read_irt(args.data)
    irt_summary = []
    for instrument in ("gre_quant", "gre_verbal"):
        sub = thirty[thirty.instrument_id == instrument].merge(irt, on="student_id", validate="one_to_one")
        valid = sub.posttest_irt_theta.notna()
        irt_summary.append({"instrument_id": instrument, "n_sessions": len(sub), "n_with_both_theta": int(valid.sum()),
                            "n_pretest_theta_missing": int(sub.pretest_irt_theta.isna().sum()),
                            "n_posttest_theta_missing": int(sub.posttest_irt_theta.isna().sum())})
        sub = sub[valid].copy()
        evaluate(sub, f"IRT_{instrument}_30min", target="posttest_irt_theta", target_bounds=None)
    pd.DataFrame(irt_summary).to_csv(args.out / "irt_availability.csv", index=False)
    derived, summaries = make_derived_frames(frame, args.data, args.out / "derived_features")
    manifest["alternate_cutoff_summaries"] = summaries
    for scenario, sub in derived.items():
        evaluate(sub, scenario)
    repeat_path = args.data / "6_population_demographics/repeat_participant_sessions.csv"
    if repeat_path.exists():
        repeats = pd.read_csv(repeat_path, dtype=str)
        if "student_id" not in repeats:
            statuses.append({"analysis": "known_repeats_removed_30min", "status": "skipped", "reason": "Official repeat list lacks student_id; no inferred identity mapping"})
        else:
            repeat_ids = set(repeats.student_id.dropna())
            manifest["repeat_list_sha256"] = sha256(repeat_path)
            manifest["n_main_AI_repeat_sessions_removed"] = int(thirty.student_id.isin(repeat_ids).sum())
            evaluate(thirty[~thirty.student_id.isin(repeat_ids)], "known_repeats_removed_30min")
    else:
        statuses.append({"analysis": "known_repeats_removed_30min", "status": "skipped", "reason": "Official repeat-participant list not downloaded"})
    evaluate(thirty[thirty.answer_submissions >= 1], "at_least_1_answer_30min")
    evaluate(thirty[thirty.student_messages >= 3], "at_least_3_student_messages_30min")
    evaluate(thirty[(thirty.answer_submissions >= 1) & (thirty.student_messages >= 3)], "both_activity_thresholds_30min")
    evaluate(thirty, "winsor_robust_scaling_30min", robust=True)
    paired_comparisons(predictions, args.out, args.seed)
    statuses.append(gain_analysis(frame, args.outputs, args.out))
    if args.skip_repeated_cv:
        statuses.append({"analysis": "repeated_stratified_cv", "status": "deferred", "reason": "Explicit --skip-repeated-cv requested"})
    else:
        statuses.append(repeated_cv(frame, args.out, args.seed))
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["n_sensitivity_model_fits_completed"] = len(results)
    save()
    if not args.skip_repeated_cv:
        manifest["validation_summary"] = verify_outputs(frame, args.data, args.outputs, args.out)
    manifest["output_sha256"] = {str(path.relative_to(args.out)): sha256(path) for path in args.out.rglob("*")
                                  if path.is_file() and path.name != "robustness_manifest.json"}
    save()
    print(json.dumps({"completed_model_fits": len(results), "statuses": statuses}), flush=True)


if __name__ == "__main__":
    main()
