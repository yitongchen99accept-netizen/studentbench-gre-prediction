#!/usr/bin/env python3
"""Fail-closed, real-data validation of the completed StudentBench delivery.

Does not train on evaluation records. LOGO replay refits only the reconstructed
source-training partitions and independently recovers source-calibration q.
No passed validation artifact is written from incomplete experiment checkpoints.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf
from threadpoolctl import threadpool_limits

import build_features as features_code
import train_models as baseline_code

BASE = Path(__file__).resolve().parents[1]
REVISION = "304c8d63c726e72b60510bba3a44454fc0726721"
SNAPSHOT = "2f2f812761789063f50caf3dbde2ae24fbf5651f6619e6531a9b747a5f1b39e6"
LEVELS = ["M0_baseline", "M1_behavior", "M2_student_text", "M3_sequence"]
WINDOWS = [5, 10, 20, 30]
FAMILIES = ["Ridge", "ElasticNet", "LightGBM", "CatBoost"]
SEED = 20261103
TOLERANCE = 1e-8


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def close(actual, expected, message, atol=TOLERANCE):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    require(a.shape == b.shape and np.allclose(a, b, rtol=0, atol=atol, equal_nan=True), message)
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0


def wilson(successes, n):
    z = 1.959963984540054
    rate = successes / n
    denominator = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return center - radius, center + radius


def summary(group, bootstrap=False):
    y = group.actual_posttest.to_numpy(float)
    pred = group.predicted_posttest.to_numpy(float)
    lower = group.conformal_lower.to_numpy(float)
    upper = group.conformal_upper.to_numpy(float)
    require(len(y) > 0 and all(np.isfinite(x).all() for x in (y, pred, lower, upper)), "Nonfinite/empty primary prediction group")
    absolute, squared = np.abs(y - pred), (y - pred) ** 2
    covered = (y >= lower) & (y <= upper)
    ci = wilson(int(covered.sum()), len(y))
    variance = np.sum((y - y.mean()) ** 2)
    result = {"n": len(y), "mae": absolute.mean(), "rmse": np.sqrt(squared.mean()),
              "r2": 1 - squared.sum() / variance if variance > 0 else np.nan,
              "coverage_90": covered.mean(), "mean_interval_width": (upper - lower).mean(),
              "coverage_ci_low": ci[0], "coverage_ci_high": ci[1], "n_covered": int(covered.sum())}
    if bootstrap:
        indices = np.random.default_rng(SEED).integers(0, len(y), size=(2000, len(y)), dtype=np.int32)
        mae = absolute[indices].mean(axis=1)
        rmse = np.sqrt(squared[indices].mean(axis=1))
        sampled_y = y[indices]
        denominators = ((sampled_y - sampled_y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        ratios = np.full(2000, np.nan)
        np.divide(squared[indices].sum(axis=1), denominators, out=ratios, where=denominators > 0)
        for metric, values in (("mae", mae), ("rmse", rmse), ("r2", 1 - ratios)):
            result[metric + "_ci_low"] = np.nanquantile(values, .025)
            result[metric + "_ci_high"] = np.nanquantile(values, .975)
    return result


def assert_metrics(row, group, bootstrap=False):
    values = summary(group, bootstrap)
    largest = 0.0
    for key, expected in values.items():
        if key in row and not pd.isna(row[key]):
            largest = max(largest, close(row[key], expected, f"Recomputed metric mismatch: {key}"))
    if "covered" in row:
        largest = max(largest, close(row["covered"], values["n_covered"], "Coverage source-data numerator differs from predictions"))
    return largest


def prerequisites(base):
    required = ["processed/qa_summary.json", "outputs/model_run_manifest.json",
                "outputs/advanced/run_manifest.json", "outputs/official/verification/data_snapshot.json",
                "outputs/robustness/robustness_manifest.json", "results/07_Code_Environment_Manifest.json",
                "results/Figure_QA.json", "requirements.lock.txt", "RUN_REPRODUCTION_WINDOWS.md"]
    required += [f"results/{name}" for name in (
        "Table_1_Sample_Characteristics.csv", "Table_2_Model_Performance.csv", "Table_3_Incremental_Validity.csv",
        "Table_4_Leave_Model_Out.csv", "Table_5_Calibration_and_Sensitivity.csv",
        "01_Data_Provenance_and_QA.md", "02_Statistical_Analysis_Plan.md", "03_Results_Technical_Report_EN.md",
        "06_Leakage_and_Generalization_Audit.md", "08_Reviewer_Readiness_Checklist.md", "FINAL_DELIVERY_REPORT_CN.md")]
    missing = [name for name in required if not (base / name).is_file()]
    if missing:
        return {"ready": False, "missing": missing}
    advanced = read_json(base / "outputs/advanced/run_manifest.json")
    snapshot = read_json(base / "outputs/official/verification/data_snapshot.json")
    robust = read_json(base / "outputs/robustness/robustness_manifest.json")
    reasons = []
    if not (advanced.get("completed") is True and advanced.get("complete_task_count") == 96
            and advanced.get("requested_task_count") == 96 and advanced.get("finished_utc")):
        reasons.append("Advanced 96-task experiment has not completed")
    if not snapshot.get("passed"):
        reasons.append("Canonical official snapshot has not passed")
    if not robust.get("finished_utc"):
        reasons.append("Robustness analyses have not completed")
    return {"ready": not reasons, "reasons": reasons}


def validate_hash_manifest(base):
    manifest = read_json(base / "results/07_Code_Environment_Manifest.json")
    require(manifest.get("hf_revision") == REVISION and manifest.get("data_git_commit") == REVISION, "Environment manifest data revision changed")
    require(manifest.get("seed") == SEED, "Environment seed mismatch")
    require(manifest.get("dataset_snapshot", {}).get("passed") is True, "Environment manifest does not record a passed raw snapshot")
    outputs, code = manifest["output_sha256"], manifest["code_sha256"]
    for relative, expected in {**outputs, **code}.items():
        path = base / relative
        require(path.is_file(), f"Manifest file is missing: {relative}")
        require(hash_file(path) == expected, f"Manifest SHA-256 mismatch: {relative}")
    exclude = {"07_Code_Environment_Manifest.json", "DELIVERY_VALIDATION.json", "delivery_validation.log",
               "assemble_results.log", "reproduction_steps.json"}
    unlisted = []
    for root in (base / "results", base / "outputs", base / "logs"):
        for path in root.rglob("*"):
            if path.is_file() and path.name not in exclude and not path.name.endswith("_LOCAL_ONLY.jsonl"):
                if path.relative_to(base).as_posix() not in outputs:
                    unlisted.append(path.relative_to(base).as_posix())
    require(not unlisted, f"Output files omitted from manifest: {unlisted[:12]}")
    for relative in ("scripts/validate_delivery.py", "scripts/train_models.py", "scripts/build_features.py", "scripts/advanced_analysis.py"):
        require(relative in code, f"Reproducible source missing from code manifest: {relative}")
    return {"output_files_checked": len(outputs), "code_files_checked": len(code),
            "manifest_sha256": hash_file(base / "results/07_Code_Environment_Manifest.json"),
            "self_reference_exclusions": sorted(exclude)}


def validate_raw_snapshot(base, raw):
    expected = read_json(base / "vendor/studentbench/verification/data_snapshot.json")
    require(expected["huggingface_revision"] == REVISION and expected["sha256"] == SNAPSHOT, "Official source snapshot registry changed")
    head = subprocess.check_output(["git", "-C", str(raw), "rev-parse", "HEAD"], text=True).strip()
    require(head == REVISION, "Downloaded Git HEAD differs from locked data version")
    official_code_head = subprocess.check_output(["git", "-C", str(base / "vendor/studentbench"), "rev-parse", "HEAD"], text=True).strip()
    require(official_code_head == "a3c0e638a6a9d76c42cdcb633781f2a392aefa3e", "Vendored official source is not the disclosed accessible commit")
    paths = []
    for root in expected["data_roots"]:
        path = raw / root
        require(path.exists(), f"Missing scientific root: {root}")
        paths.extend(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else paths.append(path)
    paths.sort(key=lambda path: path.relative_to(raw).as_posix())
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"{path.relative_to(raw).as_posix()}\t{hash_file(path)}\n".encode())
    require(len(paths) == expected["file_count"] == 35498, "Scientific file count mismatch")
    require(digest.hexdigest() == SNAPSHOT, "Canonical downloaded scientific bytes do not match official snapshot")
    observed = read_json(base / "outputs/official/verification/data_snapshot.json")
    require(observed.get("passed") is True and observed["sha256"] == digest.hexdigest(), "Saved official snapshot differs from independent rehash")
    equivalence_path = base / "logs/canonical_feature_equivalence.json"
    equivalence_details = None
    if equivalence_path.exists():
        equivalence = read_json(equivalence_path)
        require(equivalence.get("raw_revision") == REVISION and equivalence.get("all_outputs_byte_identical") is True
                and equivalence.get("model_inputs_unchanged") is True and equivalence.get("student_text_byte_identical") is True,
                "Canonical checkout repair changed an analysis input")
        for item in equivalence["files"]:
            original = base / equivalence["original_directory"] / item["file"]
            canonical = base / equivalence["canonical_directory"] / item["file"]
            require(hash_file(original) == hash_file(canonical) == item["original_sha256"] == item["canonical_sha256"],
                    "Canonical feature-equivalence evidence is not reproduced by current bytes")
        equivalence_details = {"files_byte_identical": len(equivalence["files"]), "student_text_byte_identical": True,
                               "report_sha256": hash_file(equivalence_path)}
    return {"revision": head, "file_count": len(paths), "independent_sha256": digest.hexdigest(),
            "canonical_bytes_verified": True, "official_code_commit": official_code_head,
            "canonical_repair_input_equivalence": equivalence_details}


def validate_scoring_features(base, raw, frame):
    qa = read_json(base / "processed/qa_summary.json")
    require(qa.get("assessment_audit_passed") is True and qa.get("assessment_answer_key_disagreements") == 0
            and qa.get("assessment_score_mismatches") == 0 and qa.get("assessment_score_unverified") == 0,
            "Recorded assessment audit did not pass")
    require(qa.get("raw_profiles") == qa.get("included_sessions") == 2139 and qa.get("excluded_or_failed") == 0, "Unexplained primary-cohort exclusions")
    paths = sorted((raw / "1_main_leaderboard_data").glob(features_code.MAIN_GLOB))
    require(len(paths) == 2139, "Main-AI profile inventory is incomplete")
    banks = {instrument: {row["question_id"]: row for row in features_code.parse_records(raw / f"question_bank_{suffix}.csv")}
             for instrument, suffix in (("gre_quant", "quant"), ("gre_verbal", "verbal"))}
    lookup = frame.set_index(["student_id", "window_minutes"])
    texts = pd.read_json(base / "processed/early_student_text_LOCAL_ONLY.jsonl", lines=True, dtype={"student_id": str}).set_index(["student_id", "window_minutes"])
    checks = [], []
    raw_ids = set()
    max_feature_error = 0.0
    for ordinal, path in enumerate(paths, 1):
        profile = read_json(path)
        sid = str(profile["student_id"])
        require(sid not in raw_ids and profile["tutoring_arm"] == "ai" and profile["student_consented_to_research"] is True, "Duplicate or invalid AI/research-consent profile")
        raw_ids.add(sid)
        for phase in ("pretest", "posttest"):
            value = features_code.score_check(path.parent.parent, phase, 27, banks[profile["instrument_id"]], checks[0], sid)
            require(isinstance(value, int) and value == profile[phase + "_score_points"], f"Canonical raw answer/score mismatch: {sid} {phase}")
        trajectory = features_code.parse_records(path.parent.parent / "ai_tutoring_data/student_ai_tutor_interaction_trajectory.csv")
        start = float(profile["assigned_intervention_started_elapsed_seconds"])
        for window in WINDOWS:
            row = lookup.loc[(sid, window)]
            for field in ("pretest_score_points", "posttest_score_points", "instrument_id", "ai_model_preset_id", "assessment_form_order"):
                require(row[field] == profile[field], f"Processed profile field mismatch: {sid} {field}")
            values, text = features_code.compute_features(trajectory, start, window, timing_policy="strict")
            for feature, expected in values.items():
                actual = row[feature]
                if expected is None:
                    require(pd.isna(actual), f"Missing feature became observed: {sid} {window} {feature}")
                else:
                    max_feature_error = max(max_feature_error, close(actual, expected, f"Canonical causal feature mismatch: {sid} {window} {feature}"))
            require(texts.loc[(sid, window), "student_text"] == text, f"Student text differs from canonical cutoff prefix: {sid} {window}")
        if ordinal % 500 == 0:
            print(f"Canonical answer and causal-feature replay {ordinal}/2139", flush=True)
    require(len(checks[0]) == 115506 and not any(row["answer_key_disagreement"] for row in checks[0]), "Independent canonical answer count/disagreement mismatch")
    require(raw_ids == set(frame.student_id), "Processed sessions differ from raw main-AI scope")
    saved_answers = pd.read_csv(base / "processed/assessment_answer_key_audit.csv")
    require(len(saved_answers) == 115506 and saved_answers.answer_key_disagreement.eq(False).all(), "Saved per-answer evidence is incomplete")
    return {"main_AI_sessions": len(raw_ids), "assessment_answer_rows_rejudged": len(checks[0]),
            "all_four_window_features_and_text_rebuilt": True, "maximum_feature_numeric_error": max_feature_error,
            "whole_session_fields_not_predictors": True}


def validate_splits(base, frame):
    split = pd.read_csv(base / "outputs/session_split.csv", dtype={"student_id": str})
    require(not split.student_id.duplicated().any() and set(split.split) == {"train", "calibration", "test"}, "Session split is not a unique partition")
    ids = {part: set(split.loc[split.split.eq(part), "student_id"]) for part in ("train", "calibration", "test")}
    require(not ids["train"] & ids["test"] and not ids["train"] & ids["calibration"] and not ids["test"] & ids["calibration"], "Training/calibration/test overlap")
    require([len(ids[part]) for part in ("train", "calibration", "test")] == [1283, 428, 428], "Unexpected fixed partition sizes")
    require(len(frame) == 8556 and not frame.duplicated(["student_id", "window_minutes"]).any(), "Duplicate/incomplete session-window grid")
    for window in WINDOWS:
        require(set(frame.loc[frame.window_minutes.eq(window), "student_id"]) == set(split.student_id), f"Window {window} has inconsistent session membership")
    forbidden = ("posttest", "posttutoring", "final_state", "irt_theta_lift", "score_lift", "gain_score")
    for kind, (numeric, text) in baseline_code.FEATURE_SETS.items():
        require(not any(any(word in column for word in forbidden) for column in numeric + baseline_code.BASE_CAT), f"Forbidden outcome/final-state predictor in {kind}")
    return split, ids, {"train": len(ids["train"]), "calibration": len(ids["calibration"]), "test": len(ids["test"]),
                        "windows": WINDOWS, "same_session_partition_across_windows": True}


def validate_prediction_frame(predictions, metric_frame, primary, keys, fixed_ids=None):
    require(not predictions.duplicated(keys + ["student_id"]).any(), "Duplicate prediction identity")
    target = primary[primary.window_minutes.eq(5)].set_index("student_id").posttest_score_points
    close(predictions.actual_posttest, predictions.student_id.map(target), "Prediction target is not the released posttest score")
    largest = 0.0
    for values, group in predictions.groupby(keys, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        identity = dict(zip(keys, values))
        match = np.ones(len(metric_frame), dtype=bool)
        for key, value in identity.items():
            match &= metric_frame[key].eq(value).to_numpy()
        require(match.sum() == 1, f"Metrics do not uniquely match prediction group: {identity}")
        row = metric_frame.loc[match].iloc[0]
        largest = max(largest, assert_metrics(row, group))
        q = float(row.conformal_q)
        close(group.conformal_lower, np.maximum(0, group.predicted_posttest.to_numpy() - q), "Lower conformal interval differs from model q")
        close(group.conformal_upper, np.minimum(27, group.predicted_posttest.to_numpy() + q), "Upper conformal interval differs from model q")
        if identity["validation"] == "fixed_holdout" and fixed_ids is not None:
            require(set(group.student_id) == fixed_ids, "Fixed-holdout predictions do not cover exactly the saved test sessions")
    return {"prediction_rows": len(predictions), "model_metric_rows": len(metric_frame), "maximum_recomputed_metric_error": largest}


def validate_fixed_models(base, frame, ids, predictions, metrics_frame):
    maximum_q_error = maximum_prediction_error = 0.0
    for window in WINDOWS:
        sub = frame[frame.window_minutes.eq(window)]
        calibration = sub[sub.student_id.isin(ids["calibration"])]
        test = sub[sub.student_id.isin(ids["test"])].set_index("student_id")
        for kind in LEVELS:
            model = joblib.load(base / f"outputs/models/window_{window}_{kind}.joblib")
            cal_pred = np.clip(model.predict(calibration), 0, 27)
            q = baseline_code.conformal_q(calibration.posttest_score_points, cal_pred)
            row = metrics_frame[metrics_frame.validation.eq("fixed_holdout") & metrics_frame.window_minutes.eq(window) & metrics_frame.model.eq(kind)].iloc[0]
            maximum_q_error = max(maximum_q_error, close(q, row.conformal_q, "Saved fixed model independent-calibration q mismatch"))
            group = predictions[predictions.validation.eq("fixed_holdout") & predictions.window_minutes.eq(window) & predictions.model.eq(kind)].set_index("student_id")
            replay = np.clip(model.predict(test.reindex(group.index)), 0, 27)
            maximum_prediction_error = max(maximum_prediction_error, close(replay, group.predicted_posttest, "Saved fixed model does not reproduce test predictions"))
    return {"saved_fixed_models_replayed": 16, "maximum_q_error": maximum_q_error, "maximum_prediction_error": maximum_prediction_error,
            "calibration_source": "Exactly saved calibration session IDs; never fitted or tuned"}


def validate_advanced(base, frame, ids):
    import advanced_analysis as advanced_code
    output = base / "outputs/advanced"
    manifest = read_json(output / "run_manifest.json")
    signature = read_json(output / "EXPERIMENT_SIGNATURE.json")
    require(manifest.get("completed") is True and manifest.get("complete_task_count") == 96, "Advanced experiments are incomplete")
    require(manifest.get("source_sha256") == hash_file(base / "scripts/advanced_analysis.py"), "Advanced source changed after fitting")
    payload_hash = hashlib.sha256(json.dumps(signature["payload"], sort_keys=True).encode()).hexdigest()
    require(payload_hash == signature["sha256"] == manifest["experiment_signature"], "Advanced experiment signature is inconsistent")
    for field, path in (("features_sha256", base / "processed/early_features.csv"),
                        ("text_sha256", base / "processed/early_student_text_LOCAL_ONLY.jsonl"),
                        ("split_sha256", base / "outputs/session_split.csv"),
                        ("embedding_manifest_sha256", output / "embedding_manifest.json")):
        require(signature["payload"][field] == hash_file(path), f"Advanced experiment input changed: {field}")
    embedding = read_json(output / "embedding_manifest.json")
    require(embedding["supervised_finetuning"] is False and embedding["trust_remote_code"] is False
            and len(embedding["revision"]) == 40 and embedding["n_rows"] == 8556 and embedding["dimension"] == 384,
            "Frozen embedding identity/shape/fine-tuning contract failed")
    for relative, expected in embedding["weight_files_sha256"].items():
        require(hash_file(base / ".runtime/frozen_minilm" / relative) == expected, "Frozen sentence-encoder weights changed")
    prepared = advanced_code.load_inputs(base / "processed", base / "outputs/session_split.csv")
    require(advanced_code.embedding_text_hash(prepared) == embedding["input_text_sha256"], "Frozen embedding input texts differ")
    matrix = np.load(output / "frozen_sentence_embeddings.npz")["embeddings"]
    require(matrix.shape == (8556, 384) and np.isfinite(matrix).all(), "Embedding array is incomplete/nonfinite")
    names = [f"frozen_embedding_{index:03d}" for index in range(384)]
    prepared = pd.concat([prepared, pd.DataFrame(matrix, columns=names, index=prepared.index)], axis=1)
    predictions = pd.read_csv(output / "predictions.csv", dtype={"student_id": str})
    metric_frame = pd.read_csv(output / "model_metrics.csv")
    keys = ["validation", "window_minutes", "model", "representation", "family"]
    require(len(metric_frame) == 96 and set(metric_frame.family) == set(FAMILIES), "Advanced family/task inventory is incomplete")
    expected_tasks = {(window, family, level, representation) for window in WINDOWS for family in FAMILIES
                      for level in LEVELS for representation in (["none"] if level in LEVELS[:2] else ["tfidf", "embedding"])}
    require(set(zip(metric_frame.window_minutes, metric_frame.family, metric_frame.model, metric_frame.representation)) == expected_tasks,
            "Advanced window/family/level/representation grid differs from the declared 96 tasks")
    details = validate_prediction_frame(predictions, metric_frame, frame, keys, ids["test"])
    for values, group in predictions.groupby(keys, sort=True):
        mask = np.ones(len(metric_frame), dtype=bool)
        for key, value in zip(keys, values):
            mask &= metric_frame[key].eq(value).to_numpy()
        absolute_error = np.abs(group.actual_posttest.to_numpy() - group.predicted_posttest.to_numpy())
        rng = np.random.default_rng(SEED)
        bootstrap = np.concatenate([absolute_error[rng.integers(0, len(group), size=(100, len(group)))].mean(axis=1)
                                    for _ in range(20)])
        close(metric_frame.loc[mask].iloc[0][["mae_ci_low", "mae_ci_high"]],
              [np.quantile(bootstrap, .025), np.quantile(bootstrap, .975)],
              "Advanced original-batch MAE bootstrap CI is not reproduced by actual test errors")
    details["original_batch_MAE_bootstrap_CIs_recomputed"] = 96
    directories = sorted(path.parent for path in (output / "tasks").glob("*/COMPLETE.json"))
    require(len(directories) == 96, "Advanced task COMPLETE-marker inventory mismatch")
    maximum_q_error = maximum_prediction_error = 0.0
    for directory in directories:
        task = read_json(directory / "metrics.json")
        complete = read_json(directory / "COMPLETE.json")
        require(complete.get("experiment_signature") == signature["sha256"], "Stale advanced task checkpoint signature")
        expected_split_hash = hashlib.sha256(json.dumps({
            "train": sorted(ids["train"]), "calibration": sorted(ids["calibration"]), "test": sorted(ids["test"])
        }, sort_keys=True).encode()).hexdigest()
        require(complete["split_sha256"] == expected_split_hash, "Advanced task split signature differs from authoritative partition")
        candidates = pd.read_csv(directory / "cv_candidates.csv")
        require(len(candidates) == 4 and candidates[["fold_0_mae", "fold_1_mae", "fold_2_mae"]].notna().all().all(), "Unequal/incomplete advanced tuning budget")
        close(task["inner_train_cv_mae"], candidates.mean_cv_mae.min(), "Advanced hyperparameters were not selected by training-fold MAE")
        cal = pd.read_csv(directory / "calibration_predictions.csv", dtype={"student_id": str}).set_index("student_id")
        predicted = pd.read_csv(directory / "predictions.csv", dtype={"student_id": str}).set_index("student_id")
        require(set(cal.index) == ids["calibration"] and set(predicted.index) == ids["test"], "Advanced task calibration/test membership mismatch")
        q = baseline_code.conformal_q(cal.actual_posttest, cal.predicted_posttest)
        maximum_q_error = max(maximum_q_error, close(q, task["conformal_q"], "Advanced source-calibration q differs"))
        bundle = joblib.load(directory / "model.joblib")
        forbidden = ("posttest", "posttutoring", "final_state", "gain_score", "score_lift", "irt_theta_lift")
        require(not any(any(fragment in column for fragment in forbidden) for column in bundle["feature_columns"]), "Forbidden advanced predictor")
        sub = prepared[prepared.window_minutes.eq(task["window_minutes"])].set_index("student_id")
        for records in (cal, predicted):
            original = sub.reindex(records.index)
            close(records.actual_posttest, original.posttest_score_points, "Advanced calibration/test targets differ from real data")
            replay = np.clip(bundle["estimator"].predict(bundle["preprocessor"].transform(original)), 0, 27)
            maximum_prediction_error = max(maximum_prediction_error, close(replay, records.predicted_posttest, "Advanced saved model failed calibration/test replay", atol=2e-7))
    chosen = pd.read_csv(output / "selected_models_train_cv.csv")
    require(len(chosen) == 16, "Training-CV selection inventory mismatch")
    for row in chosen.itertuples():
        pool = metric_frame[metric_frame.window_minutes.eq(row.window_minutes) & metric_frame.model.eq(row.model)]
        close(row.inner_train_cv_mae, pool.inner_train_cv_mae.min(), "Family selection used a criterion other than training CV")
    details.update({"saved_advanced_models_replayed": len(directories), "maximum_q_error": maximum_q_error,
                    "maximum_saved_model_prediction_error": maximum_prediction_error,
                    "encoder_model": embedding["model"], "encoder_revision": embedding["revision"],
                    "training_CV_selection_rows": len(chosen)})
    return predictions, metric_frame, details


def validate_incremental(base, baseline_predictions, advanced_predictions):
    baseline = pd.read_csv(base / "outputs/paired_mae_comparisons.csv")
    advanced = pd.read_csv(base / "outputs/advanced/paired_incremental_validity.csv")
    require(len(baseline) == 20 and len(advanced) == 80, "Incremental comparison inventory must be 20 baseline and 80 advanced")
    rng = np.random.default_rng(SEED)
    fixed = baseline_predictions[baseline_predictions.validation.eq("fixed_holdout")]
    maximum_error = 0.0
    for window in WINDOWS:
        group = fixed[fixed.window_minutes.eq(window)]
        wide = group.pivot(index="student_id", columns="model", values="predicted_posttest")
        actual = group[group.model.eq(LEVELS[0])].set_index("student_id").actual_posttest.reindex(wide.index).to_numpy()
        pairs = list(zip(LEVELS[1:], LEVELS[:-1])) + [(kind, LEVELS[0]) for kind in LEVELS[2:]]
        for later, earlier in pairs:
            delta = np.abs(actual - wide[later].to_numpy()) - np.abs(actual - wide[earlier].to_numpy())
            boot = delta[rng.integers(0, len(delta), size=(2000, len(delta)))].mean(axis=1)
            row = baseline[baseline.window_minutes.eq(window) & baseline.model.eq(later) & baseline.reference_model.eq(earlier)]
            require(len(row) == 1 and row.iloc[0].bootstrap_replicates == 2000, "Baseline bootstrap comparison missing/duplicated")
            values = [delta.mean(), np.quantile(boot, .025), np.quantile(boot, .975)]
            maximum_error = max(maximum_error, close(row.iloc[0][["mae_difference", "paired_boot_ci_low", "paired_boot_ci_high"]], values, "Baseline paired-bootstrap result differs from saved errors"))
    for row in advanced.itertuples():
        group = advanced_predictions[advanced_predictions.window_minutes.eq(row.window_minutes) & advanced_predictions.family.eq(row.family)]
        earlier_rep = "none" if row.earlier_model in LEVELS[:2] else row.representation
        later_rep = "none" if row.later_model in LEVELS[:2] else row.representation
        earlier = group[group.model.eq(row.earlier_model) & group.representation.eq(earlier_rep)].set_index("student_id")
        later = group[group.model.eq(row.later_model) & group.representation.eq(later_rep)].set_index("student_id").reindex(earlier.index)
        require(len(earlier) == len(later) == row.n == 428 and row.bootstrap_draws == 2000, "Advanced bootstrap pairing or draw count mismatch")
        delta = np.abs(later.actual_posttest - later.predicted_posttest).to_numpy() - np.abs(earlier.actual_posttest - earlier.predicted_posttest).to_numpy()
        generator = np.random.default_rng(SEED)
        boot = np.concatenate([delta[generator.integers(0, len(delta), size=(100, len(delta)))].mean(axis=1) for _ in range(20)])
        maximum_error = max(maximum_error, close([row.mae_difference, row.paired_boot_ci_low, row.paired_boot_ci_high],
                                                  [delta.mean(), np.quantile(boot, .025), np.quantile(boot, .975)], "Advanced paired-bootstrap result differs from saved errors"))
    return baseline, advanced, {"baseline_comparisons": 20, "advanced_comparisons": 80, "resamples_each": 2000, "maximum_error": maximum_error}


def validate_tables(base, primary, split, bp, bm, ap, am, baseline_incremental, advanced_incremental):
    results = base / "results"
    table1 = pd.read_csv(results / "Table_1_Sample_Characteristics.csv")
    one = primary[primary.window_minutes.eq(5)].merge(split, on="student_id", validate="one_to_one")
    expected_groupings = {"overall": {"all"}, "instrument_id": set(one.instrument_id),
                          "ai_model_preset_id": set(one.ai_model_preset_id),
                          "assessment_form_order": set(one.assessment_form_order), "split": set(one.split),
                          "instrument_x_preset": {f"{subject}__{preset}" for subject, preset in
                                                   one[["instrument_id", "ai_model_preset_id"]].drop_duplicates().itertuples(index=False, name=None)}}
    expected_inventory = {(grouping, label) for grouping, labels in expected_groupings.items() for label in labels}
    require(len(table1) == len(expected_inventory) == 48 and not table1.duplicated(["grouping", "group"]).any()
            and set(zip(table1.grouping, table1["group"])) == expected_inventory,
            "Table 1 sample-characteristic group inventory differs from actual cohort/form-order/split cells")
    for _, row in table1.iterrows():
        grouping, label = row.grouping, row["group"]
        if grouping == "overall":
            group = one
        elif grouping == "instrument_x_preset":
            subject, preset = label.split("__", 1)
            group = one[one.instrument_id.eq(subject) & one.ai_model_preset_id.eq(preset)]
        else:
            group = one[one[grouping].eq(label)]
        require(len(group) == row.n_sessions, "Sample-characteristics n mismatch")
        for field in ("pretest_score_points", "posttest_score_points", "gain_score_points"):
            expected = [group[field].mean(), group[field].std(), group[field].median(), group[field].min(), group[field].max(), group[field].isna().sum()]
            close(row[[field + suffix for suffix in ("_mean", "_sd", "_median", "_min", "_max", "_missing")]], expected, "Sample-characteristics statistic differs from real cohort")
    table2 = pd.read_csv(results / "Table_2_Model_Performance.csv")
    require(len(table2) == 112 and table2.analysis_protocol.value_counts().to_dict() == {"common_3fold_4candidates": 96, "supplied_Ridge_4fold": 16}, "Table 2 model/protocol inventory mismatch")
    for _, row in table2.iterrows():
        source = bp if row.analysis_protocol == "supplied_Ridge_4fold" else ap
        group = source[source.validation.eq("fixed_holdout") & source.window_minutes.eq(row.window_minutes) & source.model.eq(row.model)]
        if row.analysis_protocol != "supplied_Ridge_4fold":
            group = group[group.family.eq(row.family) & group.representation.eq(row.representation)]
            # Advanced MAE intervals preserve the original int64, 100-draw batch
            # resampling protocol. Remaining table intervals use the declared
            # common int32 stream; equal estimands need not have equal Monte
            # Carlo endpoints under different random-integer implementations.
            assert_metrics(row.drop(labels=["mae_ci_low", "mae_ci_high"]), group, bootstrap=True)
            source_metric = am[am.validation.eq("fixed_holdout") & am.window_minutes.eq(row.window_minutes)
                               & am.model.eq(row.model) & am.family.eq(row.family) & am.representation.eq(row.representation)]
            require(len(source_metric) == 1, "Advanced table MAE interval source is ambiguous")
            close(row[["mae_ci_low", "mae_ci_high"]], source_metric.iloc[0][["mae_ci_low", "mae_ci_high"]],
                  "Advanced Table 2 MAE CI differs from its declared original bootstrap source")
        else:
            assert_metrics(row, group, bootstrap=True)
    table3 = pd.read_csv(results / "Table_3_Incremental_Validity.csv")
    require(len(table3) == 100, "Table 3 must preserve all 100 declared incremental comparisons")
    for _, row in table3.iterrows():
        if row.analysis_protocol == "supplied_Ridge_4fold":
            group = baseline_incremental[baseline_incremental.window_minutes.eq(row.window_minutes) & baseline_incremental.model.eq(row.model) & baseline_incremental.reference_model.eq(row.reference_model)]
        else:
            group = advanced_incremental[advanced_incremental.window_minutes.eq(row.window_minutes) & advanced_incremental.family.eq(row.family) & advanced_incremental.representation.eq(row.representation) & advanced_incremental.later_model.eq(row.model) & advanced_incremental.earlier_model.eq(row.reference_model)]
        require(len(group) == 1 and row.bootstrap_replicates == 2000, "Table 3 comparison is missing, duplicated, or uses wrong bootstrap count")
        close(row[["mae_difference", "paired_boot_ci_low", "paired_boot_ci_high"]], group.iloc[0][["mae_difference", "paired_boot_ci_low", "paired_boot_ci_high"]], "Table 3 differs from verified bootstrap output")
    table4 = pd.read_csv(results / "Table_4_Leave_Model_Out.csv")
    overall = table4[table4.aggregation.eq("target_preset_overall")]
    require(len(overall) == 224 and overall.held_out_ai_model_preset_id.nunique() == 14, "Table 4 omitted a target preset, window, or feature level")
    expected_keys = {(preset, window, model) for preset in primary.ai_model_preset_id.unique() for window in WINDOWS for model in LEVELS}
    require(set(zip(overall.held_out_ai_model_preset_id, overall.window_minutes, overall.model)) == expected_keys, "Table 4 target/model/window grid incomplete")
    for _, row in table4.iterrows():
        group = bp[bp.validation.eq(row.validation) & bp.window_minutes.eq(row.window_minutes) & bp.model.eq(row.model)]
        if row.aggregation == "subject_in_target_preset":
            group = group[group.instrument_id.eq(row.instrument_id)]
        assert_metrics(row, group, bootstrap=True)
    subject_rows = table4[table4.aggregation.eq("subject_in_target_preset")]
    expected_subject_keys = {(preset, subject, window, model)
                             for subject, preset in primary[["instrument_id", "ai_model_preset_id"]].drop_duplicates().itertuples(index=False, name=None)
                             for window in WINDOWS for model in LEVELS}
    require(len(subject_rows) == 416 and set(zip(subject_rows.held_out_ai_model_preset_id, subject_rows.instrument_id,
                                               subject_rows.window_minutes, subject_rows.model)) == expected_subject_keys,
            "Table 4 subject-specific target-preset grid is incomplete")
    table5 = pd.read_csv(results / "Table_5_Calibration_and_Sensitivity.csv")
    sensitivity = pd.read_csv(base / "outputs/robustness/sensitivity_metrics.csv")
    published = table5[table5.row_type.eq("sensitivity_model")]
    require(len(published) == len(sensitivity) == 78, "Table 5 omitted sensitivity models")
    for _, row in published.iterrows():
        group = sensitivity[sensitivity.scenario.eq(row.scenario) & sensitivity.model.eq(row.model)]
        require(len(group) == 1, "Table 5 sensitivity scenario is ambiguous")
        fields = ["n", "mae", "rmse", "r2", "coverage_90", "mean_interval_width"]
        close(row[fields], group.iloc[0][fields], "Table 5 sensitivity metrics differ from verified source")
    def expected_subgroup_rows(predictions, keys):
        return sum(group.instrument_id.nunique() + group.ai_model_preset_id.nunique()
                   + len(group[["instrument_id", "ai_model_preset_id"]].drop_duplicates())
                   for _, group in predictions.groupby(keys))
    expected_subgroups = expected_subgroup_rows(bp, ["validation", "window_minutes", "model"])
    expected_subgroups += expected_subgroup_rows(ap, ["validation", "window_minutes", "model", "family", "representation"])
    require(len(table5) == expected_subgroups + 78, "Table 5 subgroup/sensitivity row inventory is incomplete")
    for _, row in table5[table5.row_type.eq("subgroup_calibration")].iterrows():
        source = bp if row.analysis_protocol == "supplied_Ridge_4fold" else ap
        group = source[source.validation.eq(row.validation) & source.window_minutes.eq(row.window_minutes) & source.model.eq(row.model)]
        if row.analysis_protocol != "supplied_Ridge_4fold":
            group = group[group.family.eq(row.family) & group.representation.eq(row.representation)]
        if row.grouping == "instrument_x_preset":
            instrument, preset = row["group"].split("__", 1)
            group = group[group.instrument_id.eq(instrument) & group.ai_model_preset_id.eq(preset)]
        else:
            group = group[group[row.grouping].eq(row["group"])]
        assert_metrics(row, group)
    return {"Table_1_rows": len(table1), "Table_2_rows": len(table2), "Table_3_rows": len(table3), "Table_4_rows": len(table4), "Table_5_rows": len(table5), "all_core_tables_reconciled": True}


def validate_figures(base, bp, baseline_incremental):
    results = base / "results"
    qa = read_json(results / "Figure_QA.json")
    require(qa.get("all_automated_checks_passed") is True, "Figure QA has not passed")
    inspected = str(qa.get("visual_inspection_status", "")).lower()
    require("pending" not in inspected and any(word in inspected for word in ("complete", "pass", "inspect", "verified")), "Independent figure visual inspection remains unrecorded")
    for relative, expected in qa["input_sha256"].items():
        require(hash_file(base / relative) == expected, "Figures were generated from stale model outputs")
    for relative, expected in qa["source_data_sha256"].items():
        require(hash_file(results / relative) == expected, "Figure source-data hash differs")
    required = {"Figure_1_Early_MAE", "Figure_2_Incremental_Value", "Figure_3_Cross_Model_Generalization", "Figure_4_Interval_Coverage"}
    require(required.issubset({row["stem"] for row in qa["figures"]}), "Four primary figures are incomplete")
    details = []
    for figure in qa["figures"]:
        stem = figure["stem"]
        require(figure.get("automated_pass") is True and not figure.get("out_of_canvas_text"), f"Automated figure geometry failed: {stem}")
        pdf = results / f"{stem}.pdf"
        svg = results / f"{stem}.svg"
        png = results / f"{stem}.png"
        require((results / f"SourceData_{stem}.csv").is_file(), f"Missing editable source-data table: {stem}")
        for extension, path in (("pdf", pdf), ("svg", svg), ("png", png)):
            require(path.is_file() and hash_file(path) == figure["exports"][extension]["sha256"], f"Figure export checksum mismatch: {path.name}")
        with pymupdf.open(pdf) as document:
            require(len(document) == 1 and len(document[0].get_drawings()) > 0, f"PDF is not a single-page vector plot: {stem}")
            embedded = []
            for font in document[0].get_fonts(full=True):
                extracted = document.extract_font(font[0])
                require(bool(extracted[3]), f"PDF font is not embedded: {stem} {font}")
                embedded.append(font[3])
            require(embedded and document[0].get_text().strip(), f"PDF contains no searchable text/font: {stem}")
        root = ET.parse(svg).getroot()
        require(any(element.tag.endswith("}text") and (element.text or "").strip() for element in root.iter()), f"SVG has no editable text: {stem}")
        with Image.open(png) as raster:
            require(min(raster.info.get("dpi", (0, 0))) >= 300, f"PNG export resolution is below 300 DPI: {stem}")
            sample = np.asarray(raster.convert("RGB").resize((400, 400))).astype(int)
            require(np.max(np.abs(sample[:, :, 0] - sample[:, :, 1])) <= 2
                    and np.max(np.abs(sample[:, :, 1] - sample[:, :, 2])) <= 2, f"Publication figure is not grayscale: {stem}")
        details.append({"stem": stem, "pdf_embedded_fonts": embedded, "editable_SVG": True, "high_resolution_PNG": True})
    fixed = bp[bp.validation.eq("fixed_holdout")]
    source1 = pd.read_csv(results / "SourceData_Figure_1_Early_MAE.csv")
    require(len(source1) == 16 and set(zip(source1.window_minutes, source1.model)) == {(window, model) for window in WINDOWS for model in LEVELS},
            "Figure 1 omitted a window or feature level")
    for _, row in source1.iterrows():
        assert_metrics(row, fixed[fixed.window_minutes.eq(row.window_minutes) & fixed.model.eq(row.model)], bootstrap=True)
    source2 = pd.read_csv(results / "SourceData_Figure_2_Incremental_Value.csv")
    require(len(source2) == 12 and set(zip(source2.window_minutes, source2.model, source2.reference_model)) ==
            {(window, later, earlier) for window in WINDOWS for later, earlier in zip(LEVELS[1:], LEVELS[:-1])},
            "Figure 2 omitted a consecutive incremental contrast/window")
    for _, row in source2.iterrows():
        group = baseline_incremental[baseline_incremental.window_minutes.eq(row.window_minutes) & baseline_incremental.model.eq(row.model) & baseline_incremental.reference_model.eq(row.reference_model)]
        require(len(group) == 1, "Figure 2 has an undeclared incremental contrast")
        close(row[["mae_difference", "paired_boot_ci_low", "paired_boot_ci_high"]], group.iloc[0][["mae_difference", "paired_boot_ci_low", "paired_boot_ci_high"]], "Figure 2 disagrees with bootstrap table")
    source3 = pd.read_csv(results / "SourceData_Figure_3_Cross_Model_Generalization.csv")
    require(len(source3) == 112 and source3.structurally_absent.sum() == 8, "Figure 3 target-preset/subject grid is incomplete")
    for _, row in source3.iterrows():
        group = bp[bp.validation.eq("leave_out__" + row.ai_model_preset_id) & bp.window_minutes.eq(row.window_minutes) & bp.model.eq(row.model) & bp.instrument_id.eq(row.instrument_id)]
        if bool(row.structurally_absent):
            require(len(group) == 0 and row["n"] == 0, "Figure 3 structural missingness is mislabeled")
        else:
            assert_metrics(row, group, bootstrap=True)
    source4 = pd.read_csv(results / "SourceData_Figure_4_Interval_Coverage.csv")
    require(len(source4) == 32, "Figure 4 omitted a holdout/pooled-LOGO window/model result")
    for _, row in source4.iterrows():
        source = fixed if row.validation_group == "Fixed holdout" else bp[bp.validation.ne("fixed_holdout")]
        assert_metrics(row, source[source.window_minutes.eq(row.window_minutes) & source.model.eq(row.model)])
    return {"font_selection": qa["font"], "visual_inspection_status": qa["visual_inspection_status"],
            "figures_verified": details, "four_primary_source_data_tables_reconciled": True}


def replay_logo(base, frame, bp, bm):
    traces, checks = [], []
    first_window_partitions = {}
    maximum_q_error = maximum_prediction_error = 0.0
    for window in WINDOWS:
        sub = frame[frame.window_minutes.eq(window)].reset_index(drop=True)
        for preset in sorted(sub.ai_model_preset_id.unique()):
            source = sub[sub.ai_model_preset_id.ne(preset)].reset_index(drop=True)
            target = sub[sub.ai_model_preset_id.eq(preset)].reset_index(drop=True)
            train_ix, calibration_ix, strata = baseline_code.stratified_split(source, .25, SEED)
            training, calibration = source.iloc[train_ix], source.iloc[calibration_ix]
            require(not set(training.student_id) & set(calibration.student_id) and not set(source.student_id) & set(target.student_id), "LOGO source/calibration/target overlap")
            require(training.ai_model_preset_id.ne(preset).all() and calibration.ai_model_preset_id.ne(preset).all(), "Target AI preset entered source fitting/calibration")
            partition = (set(training.student_id), set(calibration.student_id), set(target.student_id))
            if window == WINDOWS[0]:
                first_window_partitions[preset] = partition
                traces.append({"held_out_preset": preset, "all_windows_share_these_partitions": True, "source_stratification": strata,
                               "train_student_ids": sorted(training.student_id.tolist()),
                               "calibration_student_ids": sorted(calibration.student_id.tolist()),
                               "target_student_ids": sorted(target.student_id.tolist())})
            else:
                require(partition == first_window_partitions[preset], "LOGO source train/calibration/target membership changed across windows")
            for kind in LEVELS:
                print(f"Independent LOGO source-fit replay w={window} target={preset} {kind}", flush=True)
                fitted, penalty, inner_mae = baseline_code.fit_tuned(source, train_ix, kind, SEED)
                pred_cal = np.clip(fitted.predict(calibration), 0, 27)
                residuals = np.abs(calibration.posttest_score_points.to_numpy(float) - pred_cal)
                rank = math.ceil((len(calibration) + 1) * .9)
                q = float(np.sort(residuals)[rank - 1])
                group = bp[bp.validation.eq("leave_out__" + preset) & bp.window_minutes.eq(window) & bp.model.eq(kind)].set_index("student_id")
                require(set(group.index) == set(target.student_id), "LOGO did not evaluate all and only target-preset sessions")
                row = bm[bm.validation.eq("leave_out__" + preset) & bm.window_minutes.eq(window) & bm.model.eq(kind)]
                require(len(row) == 1, "LOGO metric identity is missing/duplicated")
                row = row.iloc[0]
                require(row.n_train == len(training) and row.n_calibration == len(calibration), "LOGO source partition counts mismatch")
                close([penalty, inner_mae], [row.ridge_alpha, row.inner_train_cv_mae], "LOGO tuning trajectory does not reproduce")
                maximum_q_error = max(maximum_q_error, close(q, row.conformal_q, "LOGO q is not reproduced by independent source calibration"))
                replay = np.clip(fitted.predict(target.set_index("student_id").reindex(group.index)), 0, 27)
                maximum_prediction_error = max(maximum_prediction_error, close(replay, group.predicted_posttest, "LOGO target predictions do not reproduce from source-only fitting"))
                checks.append({"window_minutes": window, "held_out_preset": preset, "model": kind,
                               "n_train": len(training), "n_source_calibration": len(calibration), "n_target": len(target),
                               "finite_sample_rank": rank, "source_calibration_q": q, "target_excluded_from_source": True})
    require(len(checks) == 224 and len(traces) == 14, "LOGO calibration/partition replay inventory incomplete")
    return {"source_model_fits_replayed": len(checks), "distinct_presets": len(traces),
            "maximum_q_error": maximum_q_error, "maximum_target_prediction_error": maximum_prediction_error,
            "fit_source_sha256": hash_file(base / "scripts/train_models.py"), "partition_trace": traces, "calibration_replay": checks,
            "execution_order_disclosure": "Original baseline interleaved fixed and LOGO by window; source fits remain prespecified and target-exclusive"}


def validate_irt_raw_baseline(base, raw, frame, ids):
    """Reject retrospectively calibrated pretheta predictors by replaying raw-pretest inputs."""
    import robustness_analysis as robust_code
    destination = base / "outputs/robustness"
    manifest = read_json(destination / "robustness_manifest.json")
    specification = manifest.get("irt_outcome_specification", manifest.get("irt_predictor_availability_amendment", {}))
    require(specification.get("baseline_source_field") == "pretest_score_points" and specification.get("pretheta_input_used") is False
            and specification.get("target_source_field") == "posttest_irt_theta", "IRT specification permits an unverified pretheta predictor")
    source_theta = robust_code.read_irt(raw)
    thirty = frame[frame.window_minutes.eq(30)].merge(source_theta, on="student_id", validate="one_to_one")
    predictions = pd.read_csv(destination / "sensitivity_predictions.csv", dtype={"student_id": str})
    metrics = pd.read_csv(destination / "sensitivity_metrics.csv")
    largest_prediction = largest_q = 0.0
    checked = 0
    for instrument in ("gre_quant", "gre_verbal"):
        sub = thirty[thirty.instrument_id.eq(instrument) & thirty.posttest_irt_theta.notna()]
        training = sub[sub.student_id.isin(ids["train"])]
        calibration = sub[sub.student_id.isin(ids["calibration"])]
        test = sub[sub.student_id.isin(ids["test"])].set_index("student_id")
        scenario = f"IRT_{instrument}_30min"
        baseline = training[["student_id", "pretest_score_points"]].sort_values("student_id")
        baseline_digest = hashlib.sha256(baseline.to_csv(index=False).encode()).hexdigest()
        for kind in LEVELS:
            bundle = joblib.load(destination / f"IRT_models/{scenario}__{kind}.joblib")
            require(bundle.get("baseline_source_field") == "pretest_score_points" and bundle.get("pretheta_input_used") is False,
                    "Saved IRT model does not explicitly reject pretheta inputs")
            require(bundle["training_baseline_sha256"] == baseline_digest and set(bundle["training_student_ids"]) == set(training.student_id),
                    "IRT training baseline does not match raw-pretest training sessions")
            model = bundle["model"]
            columns = [column for _, _, names in model.named_steps["preprocess"].transformers
                       for column in ([names] if isinstance(names, str) else names)]
            require("pretest_score_points" in columns and "pretest_irt_theta" not in columns and "posttest_irt_theta" not in columns,
                    "IRT model uses a theta target or calibrated pretheta as a predictor")
            pred_cal = model.predict(calibration)
            q = baseline_code.conformal_q(calibration.posttest_irt_theta, pred_cal)
            row = metrics[metrics.scenario.eq(scenario) & metrics.model.eq(kind)].iloc[0]
            largest_q = max(largest_q, close(q, row.conformal_q, "IRT raw-pretest calibration q does not reproduce"))
            saved = predictions[predictions.scenario.eq(scenario) & predictions.model.eq(kind)].set_index("student_id")
            require(set(saved.index) == set(test.index), "IRT fixed-test session membership differs")
            replay = model.predict(test.reindex(saved.index))
            largest_prediction = max(largest_prediction, close(replay, saved.predicted, "IRT predictions fail replay with observed raw pretest inputs"))
            close(saved.actual, test.posttest_irt_theta.reindex(saved.index), "IRT target is not official retrospective posttest theta")
            checked += 1
    return {"saved_IRT_models_replayed": checked, "baseline_source_field": "pretest_score_points", "pretheta_input_used": False,
            "target_source_field": "posttest_irt_theta", "target_is_retrospective_measurement": True,
            "maximum_prediction_error": largest_prediction, "maximum_calibration_q_error": largest_q}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data", type=Path, default=Path("data/studentbench_official"))
    parser.add_argument("--check-prerequisites", action="store_true", help="Print readiness only; never writes a passing artifact")
    args = parser.parse_args()
    base = args.base.resolve()
    raw = args.data if args.data.is_absolute() else base / args.data
    ready = prerequisites(base)
    if args.check_prerequisites:
        print(json.dumps(ready), flush=True)
        return
    require(ready["ready"], "Delivery incomplete; no validation artifact written: " + json.dumps(ready))
    output = {"passed": False, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "validator_sha256": hash_file(Path(__file__)), "seed": SEED, "checks": {}, "limitations": []}
    destination = base / "results/DELIVERY_VALIDATION.json"
    current = "initialization"
    try:
        def stage(name, callable_):
            nonlocal current
            current = name
            print("VALIDATING " + name, flush=True)
            result = callable_()
            output["checks"][name] = result
            print("VERIFIED " + name, flush=True)
            return result
        stage("environment_output_and_code_hashes", lambda: validate_hash_manifest(base))
        stage("raw_fixed_revision_and_full_snapshot", lambda: validate_raw_snapshot(base, raw))
        primary = pd.read_csv(base / "processed/early_features.csv", dtype={"student_id": str})
        texts = pd.read_json(base / "processed/early_student_text_LOCAL_ONLY.jsonl", lines=True, dtype={"student_id": str})
        frame = primary.merge(texts, on=["student_id", "window_minutes"], validate="one_to_one")
        frame["student_text"] = frame.student_text.fillna("")
        stage("canonical_assessment_and_all_causal_features", lambda: validate_scoring_features(base, raw, primary))
        current = "session_partition_and_predictor_whitelist"
        split, ids, split_details = validate_splits(base, frame)
        output["checks"]["session_partition_and_predictor_whitelist"] = split_details
        bp = pd.read_csv(base / "outputs/predictions.csv", dtype={"student_id": str})
        bm = pd.read_csv(base / "outputs/model_metrics.csv")
        require(len(bm) == 240 and bm.validation.nunique() == 15, "Baseline 16 fixed + 224 LOGO fit inventory mismatch")
        stage("baseline_targets_metrics_and_intervals", lambda: validate_prediction_frame(bp, bm, primary, ["validation", "window_minutes", "model"], ids["test"]))
        stage("fixed_holdout_saved_models_and_calibration", lambda: validate_fixed_models(base, frame, ids, bp, bm))
        current = "advanced_completion_models_calibration_and_embeddings"
        print("VALIDATING " + current, flush=True)
        ap, am, advanced_details = validate_advanced(base, primary, ids)
        output["checks"]["advanced_completion_models_calibration_and_embeddings"] = advanced_details
        current = "independently_recomputed_paired_bootstraps"
        print("VALIDATING " + current, flush=True)
        bi, ai, comparisons = validate_incremental(base, bp, ap)
        output["checks"]["independently_recomputed_paired_bootstraps"] = comparisons
        stage("five_primary_statistical_tables", lambda: validate_tables(base, primary, split, bp, bm, ap, am, bi, ai))
        stage("publication_figures_fonts_vectors_and_source_data", lambda: validate_figures(base, bp, bi))
        import robustness_analysis as robust_code
        robust_manifest = read_json(base / "outputs/robustness/robustness_manifest.json")
        require(all(item.get("status") == "completed" for item in robust_manifest["statuses"]), "A planned robustness analysis did not complete")
        require(robust_manifest.get("n_sensitivity_model_fits_completed") == 78, "Robustness experiment inventory mismatch")
        for relative, expected in robust_manifest["input_sha256"].items():
            require(hash_file(base / relative) == expected, "Robustness inputs differ from fitted experiment")
        stage("robustness_saved_targets_metrics_cutoffs_and_resampling", lambda: robust_code.verify_outputs(primary, raw, base / "outputs", base / "outputs/robustness", write_summary=False))
        stage("IRT_raw_pretest_predictor_and_retrospective_outcome", lambda: validate_irt_raw_baseline(base, raw, frame, ids))
        with threadpool_limits(limits=1):
            stage("all_224_LOGO_source_fit_calibration_and_target_replays", lambda: replay_logo(base, frame, bp, bm))
        stage("final_hash_stability_after_all_replays", lambda: validate_hash_manifest(base))
        output["limitations"] = ["Study-completer selection, unlinked persons and external-encoder contamination remain disclosed limits.",
                                  "Exchangeability and group-conditional coverage are not established under target-preset shift."]
        official_path = base / "outputs/official/run.json"
        official = read_json(official_path) if official_path.exists() else {}
        output["official_paper_reproduction_complete"] = bool(official.get("complete"))
        output["official_paper_reproduction_record_present"] = official_path.exists()
        if not official.get("complete"):
            output["limitations"].append("Official whole-paper reproduction is incomplete; this validator does not promote a snapshot check to whole-paper verification.")
        output["passed"] = True
        output["status"] = "passed"
    except Exception as error:
        output["status"] = "failed"
        output["failed_check"] = current
        output["error"] = repr(error)
        output["traceback"] = traceback.format_exc()
    output["finished_utc"] = datetime.now(timezone.utc).isoformat()
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"passed": output["passed"], "status": output["status"], "failed_check": output.get("failed_check"), "error": output.get("error")}), flush=True)
    if not output["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
