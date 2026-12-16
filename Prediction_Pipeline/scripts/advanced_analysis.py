#!/usr/bin/env python3
"""Real-data, train-only advanced StudentBench prediction experiments.

Run only after build_features QA and the fixed session split are available.
Every family receives four candidate settings and identical three-fold splits.
Frozen sentence representations are external encodings, never supervised fits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import warnings
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import getproxies

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from build_features import FEATURES_BEHAVIOR, FEATURES_SEQUENCE

SEED = 20261103
HF_REVISION = "304c8d63c726e72b60510bba3a44454fc0726721"
EMBEDDING_REPO = "sentence-transformers/all-MiniLM-L6-v2"
LEVELS = ("M0_baseline", "M1_behavior", "M2_student_text", "M3_sequence")
FAMILIES = ("Ridge", "ElasticNet", "LightGBM", "CatBoost")
NUMS = {
    "M0_baseline": ["pretest_score_points"],
    "M1_behavior": ["pretest_score_points"] + FEATURES_BEHAVIOR,
    "M2_student_text": ["pretest_score_points"] + FEATURES_BEHAVIOR,
    "M3_sequence": ["pretest_score_points"] + FEATURES_BEHAVIOR + FEATURES_SEQUENCE,
}
BASE_CATS = ["instrument_id", "assessment_form_order"]
GRIDS = {
    "Ridge": [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0)],
    "ElasticNet": [{"alpha": a, "l1_ratio": r} for a in (0.01, 0.1) for r in (0.1, 0.5)],
    "LightGBM": [{"num_leaves": l, "min_child_samples": m} for l in (7, 15) for m in (20, 50)],
    "CatBoost": [{"depth": d, "l2_leaf_reg": l} for d in (4, 6) for l in (1.0, 5.0)],
}


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def clipped(values):
    return np.clip(np.asarray(values, dtype=float), 0.0, 27.0)


def make_estimator(family, params, seed):
    if family == "Ridge":
        return Ridge(solver="lsqr", **params)
    if family == "ElasticNet":
        return ElasticNet(max_iter=50000, tol=1e-3, selection="random", random_state=seed, **params)
    if family == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=120, learning_rate=0.05, objective="regression",
                             verbosity=-1, n_jobs=2, random_state=seed, deterministic=True,
                             force_col_wise=True, **params)
    if family == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=120, learning_rate=0.05, loss_function="RMSE",
                                 verbose=False, thread_count=2, random_seed=seed,
                                 allow_writing_files=False, **params)
    raise ValueError(family)


def make_preprocessor(level, representation, embedding_cols):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    transformers = [
        ("numeric", numeric, NUMS[level]),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), BASE_CATS),
    ]
    if representation == "tfidf":
        transformers.append(("text", TfidfVectorizer(max_features=2500, min_df=2, ngram_range=(1, 2),
                                                     sublinear_tf=True, stop_words="english"), "student_text"))
    elif representation == "embedding":
        transformers.append(("embedding", StandardScaler(), embedding_cols))
    elif representation != "none":
        raise ValueError(representation)
    # Dense sentence vectors are dense matrices; making them sparse needlessly
    # slows the coordinate solver. TF-IDF retains its sparse representation.
    return ColumnTransformer(transformers, sparse_threshold=1.0 if representation == "tfidf" else 0.0)


def fit_checked(estimator, X, y):
    """Optimization convergence is required; extra iterations do not tune a model."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            estimator.fit(X, y)
        except ConvergenceWarning:
            if not isinstance(estimator, ElasticNet):
                raise
            estimator.set_params(max_iter=200000)
            estimator.fit(X, y)
    return estimator


def conformal_quantile(y, pred, alpha=0.1):
    residuals = np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float))
    if not len(residuals) or not np.isfinite(residuals).all():
        raise ValueError("Calibration scores must be nonempty and finite")
    rank = math.ceil((len(residuals) + 1) * (1 - alpha))
    return float(np.partition(residuals, rank - 1)[rank - 1]) if rank <= len(residuals) else math.inf


def wilson(successes, total, confidence=0.95):
    if total <= 0:
        return math.nan, math.nan
    z = norm.ppf(0.5 + confidence / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    distance = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return float(center - distance), float(center + distance)


def bootstrap_mean(values, seed, draws=2000):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap values must be finite and nonempty")
    rng = np.random.default_rng(seed)
    sampled = np.empty(draws)
    for start in range(0, draws, 100):
        count = min(100, draws - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        sampled[start:start + count] = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))


def summarize_predictions(frame, seed):
    y = frame.actual_posttest.to_numpy(float)
    pred = frame.predicted_posttest.to_numpy(float)
    lower = frame.conformal_lower.to_numpy(float)
    upper = frame.conformal_upper.to_numpy(float)
    covered = (y >= lower) & (y <= upper)
    ci = wilson(int(covered.sum()), len(y))
    mae, ml, mh = bootstrap_mean(np.abs(y - pred), seed)
    return {"n": len(y), "mae": mae, "mae_ci_low": ml, "mae_ci_high": mh,
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)) if len(y) > 1 else math.nan,
            "coverage_90": float(covered.mean()), "coverage_ci_low": ci[0], "coverage_ci_high": ci[1],
            "mean_interval_width": float((upper - lower).mean())}


def embedding_text_hash(frame):
    digest = hashlib.sha256()
    for row in frame[["student_id", "window_minutes", "student_text"]].itertuples(index=False):
        digest.update(json.dumps(list(row), ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def add_frozen_embeddings(frame, output, model_dir, seed):
    """Cache target-independent external encodings; fail if the cached text differs."""
    embedding_path = output / "frozen_sentence_embeddings.npz"
    manifest_path = output / "embedding_manifest.json"
    text_hash = embedding_text_hash(frame)
    if embedding_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("input_text_sha256") != text_hash:
            raise RuntimeError("Embedding cache belongs to different real texts; use a clean output directory")
        embeddings = np.load(embedding_path)["embeddings"]
    else:
        from huggingface_hub import HfApi, snapshot_download
        from sentence_transformers import SentenceTransformer
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(2)
        # urllib also respects the Windows system proxy; httpx needs proxy env vars.
        for protocol in ("http", "https"):
            proxy = getproxies().get(protocol)
            if proxy:
                os.environ.setdefault(protocol.upper() + "_PROXY", proxy)
        prior_pin = model_dir / "PINNED_MODEL_REVISION.json"
        if prior_pin.exists():
            revision = json.loads(prior_pin.read_text(encoding="utf-8"))["revision"]
        else:
            revision = HfApi().model_info(EMBEDDING_REPO).sha
            model_dir.mkdir(parents=True, exist_ok=True)
            save_json(prior_pin, {"model": EMBEDDING_REPO, "revision": revision,
                                 "resolved_utc": datetime.now(timezone.utc).isoformat()})
        snapshot_download(repo_id=EMBEDDING_REPO, revision=revision, local_dir=model_dir,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "1_Pooling/*"],
                          max_workers=4)
        encoder = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True,
                                      trust_remote_code=False)
        encoder.max_seq_length = 256
        text = frame.student_text.fillna("").astype(str).tolist()
        token_lengths = [len(encoder.tokenizer.encode(value, truncation=False, verbose=False)) for value in text]
        embeddings = encoder.encode(text, batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=True, convert_to_numpy=True)
        if embeddings.shape[0] != len(frame) or not np.isfinite(embeddings).all():
            raise RuntimeError("Invalid frozen embedding output")
        np.savez_compressed(embedding_path, embeddings=embeddings.astype(np.float32))
        manifest = {
            "model": EMBEDDING_REPO, "revision": revision, "supervised_finetuning": False,
            "trust_remote_code": False, "max_seq_length": 256, "normalization": "L2",
            "aggregation": "Concatenated student messages available by each causal cutoff, first 256 model tokens",
            "input_text_sha256": text_hash, "n_rows": len(frame), "dimension": int(embeddings.shape[1]),
            "truncated_rows": int(sum(length > 256 for length in token_lengths)),
            "truncation_by_window": {str(int(window)): int(sum(token_lengths[i] > 256 for i in np.flatnonzero(frame.window_minutes.eq(window))))
                                      for window in sorted(frame.window_minutes.unique())},
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "weight_files_sha256": {str(path.relative_to(model_dir)): sha256(path)
                                    for path in sorted(model_dir.rglob("*.safetensors"))},
            "known_limit": "External pretrained corpus contamination cannot be excluded; benchmark was not used for supervised embedding training in this project.",
        }
        save_json(manifest_path, manifest)
    columns = [f"frozen_embedding_{i:03d}" for i in range(embeddings.shape[1])]
    embedded = pd.DataFrame(embeddings, columns=columns, index=frame.index)
    return pd.concat([frame, embedded], axis=1), columns


def cv_feature_matrices(frame, train_ix, level, representation, embedding_cols, seed):
    train_frame = frame.iloc[train_ix].reset_index(drop=True)
    split = KFold(n_splits=3, shuffle=True, random_state=seed)
    matrices = []
    for fold, (fit_ix, valid_ix) in enumerate(split.split(train_frame)):
        transformer = make_preprocessor(level, representation, embedding_cols)
        fit_frame = train_frame.iloc[fit_ix]
        valid_frame = train_frame.iloc[valid_ix]
        X_train = transformer.fit_transform(fit_frame)
        X_valid = transformer.transform(valid_frame)
        matrices.append((X_train, fit_frame.posttest_score_points.to_numpy(float),
                         X_valid, valid_frame.posttest_score_points.to_numpy(float)))
    return matrices


def fit_tuned_family(frame, train_ix, level, representation, embedding_cols, family, seed, matrices=None):
    if matrices is None:
        matrices = cv_feature_matrices(frame, train_ix, level, representation, embedding_cols, seed)
    candidates = []
    for candidate_id, params in enumerate(GRIDS[family]):
        errors = []
        for fold, (X_fit, y_fit, X_valid, y_valid) in enumerate(matrices):
            estimator = make_estimator(family, params, seed)
            fit_checked(estimator, X_fit, y_fit)
            errors.append(float(mean_absolute_error(y_valid, clipped(estimator.predict(X_valid)))))
        candidates.append({"candidate_id": candidate_id, "params": json.dumps(params, sort_keys=True),
                           "mean_cv_mae": float(np.mean(errors)), "sd_cv_mae": float(np.std(errors)),
                           **{f"fold_{i}_mae": error for i, error in enumerate(errors)}})
    best = min(candidates, key=lambda row: (row["mean_cv_mae"], row["candidate_id"]))
    preprocessor = make_preprocessor(level, representation, embedding_cols)
    X = preprocessor.fit_transform(frame.iloc[train_ix])
    model = make_estimator(family, json.loads(best["params"]), seed)
    fit_checked(model, X, frame.iloc[train_ix].posttest_score_points.to_numpy(float))
    return preprocessor, model, best, candidates


def run_task(frame, train_ix, calibration_ix, test_ix, level, representation, embedding_cols,
             family, seed, label, output, matrices=None, cache_signature=None):
    if not cache_signature:
        raise ValueError("A complete input/code experiment signature is required")
    window = int(frame.window_minutes.iloc[0])
    key = f"{label}__w{window}__{level}__{representation}__{family}"
    task_dir = output / "tasks" / key
    task_dir.mkdir(parents=True, exist_ok=True)
    marker = task_dir / "COMPLETE.json"
    split_hash = hashlib.sha256(json.dumps({
        "train": sorted(frame.iloc[train_ix].student_id.astype(str)),
        "calibration": sorted(frame.iloc[calibration_ix].student_id.astype(str)),
        "test": sorted(frame.iloc[test_ix].student_id.astype(str)),
    }, sort_keys=True).encode()).hexdigest()
    if marker.exists():
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta["split_sha256"] != split_hash or meta.get("experiment_signature") != cache_signature:
            raise RuntimeError("Cannot resume experiment after input, code, weights, software, or split changes; use a new output directory")
        return
    print(f"[{label}] window={window} level={level} representation={representation} family={family}", flush=True)
    started = time.monotonic()
    transformer, model, best, candidates = fit_tuned_family(
        frame, train_ix, level, representation, embedding_cols, family, seed, matrices)
    cal = frame.iloc[calibration_ix]
    test = frame.iloc[test_ix]
    pred_cal = clipped(model.predict(transformer.transform(cal)))
    pred = clipped(model.predict(transformer.transform(test)))
    q = conformal_quantile(cal.posttest_score_points.to_numpy(float), pred_cal)
    records = test[["student_id", "instrument_id", "ai_model_preset_id"]].copy()
    records["actual_posttest"] = test.posttest_score_points.to_numpy(float)
    records["predicted_posttest"] = pred
    records["conformal_lower"] = np.maximum(0.0, pred - q)
    records["conformal_upper"] = np.minimum(27.0, pred + q)
    identity = {"validation": label, "window_minutes": window, "model": level,
                "representation": representation, "family": family}
    for key, value in identity.items():
        records[key] = value
    metric = {**identity, "n_train": len(train_ix), "n_calibration": len(calibration_ix),
              "conformal_q": q, "best_params": best["params"], "inner_train_cv_mae": best["mean_cv_mae"],
              **summarize_predictions(records, seed), "runtime_seconds": time.monotonic() - started}
    records.to_csv(task_dir / "predictions.csv", index=False)
    pd.DataFrame([{**identity, **row} for row in candidates]).to_csv(task_dir / "cv_candidates.csv", index=False)
    cal_records = cal[["student_id", "instrument_id", "ai_model_preset_id"]].copy()
    cal_records["actual_posttest"] = cal.posttest_score_points.to_numpy(float)
    cal_records["predicted_posttest"] = pred_cal
    for key, value in identity.items():
        cal_records[key] = value
    cal_records.to_csv(task_dir / "calibration_predictions.csv", index=False)
    save_json(task_dir / "metrics.json", metric)
    joblib.dump({"preprocessor": transformer, "estimator": model, "identity": identity,
                 "conformal_q": q, "feature_columns": NUMS[level] + BASE_CATS + (["student_text"] if representation == "tfidf" else []),
                 "embedding_columns": embedding_cols if representation == "embedding" else []},
                task_dir / "model.joblib", compress=3)
    save_json(marker, {"split_sha256": split_hash, "experiment_signature": cache_signature,
                       "finished_utc": datetime.now(timezone.utc).isoformat()})


def collect_results(output, seed):
    task_dirs = sorted(p.parent for p in (output / "tasks").glob("*/COMPLETE.json"))
    if not task_dirs:
        return
    metrics = pd.DataFrame([json.loads((p / "metrics.json").read_text(encoding="utf-8")) for p in task_dirs])
    predictions = pd.concat([pd.read_csv(p / "predictions.csv", dtype={"student_id": "string"}) for p in task_dirs], ignore_index=True)
    cv = pd.concat([pd.read_csv(p / "cv_candidates.csv") for p in task_dirs], ignore_index=True)
    cal = pd.concat([pd.read_csv(p / "calibration_predictions.csv", dtype={"student_id": "string"}) for p in task_dirs], ignore_index=True)
    metrics.to_csv(output / "model_metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    cv.to_csv(output / "cv_candidates.csv", index=False)
    cal.to_csv(output / "calibration_predictions.csv", index=False)
    comparisons = []
    for (label, window, family), group in predictions.groupby(["validation", "window_minutes", "family"]):
        for representation in ("tfidf", "embedding"):
            for earlier, later in zip(LEVELS[:-1], LEVELS[1:]):
                ra = "none" if earlier in LEVELS[:2] else representation
                rb = "none" if later in LEVELS[:2] else representation
                if earlier == "M0_baseline" and representation == "embedding":
                    continue
                a = group[(group.model == earlier) & (group.representation == ra)].set_index("student_id")
                b = group[(group.model == later) & (group.representation == rb)].set_index("student_id")
                if a.empty or b.empty:
                    continue
                b = b.reindex(a.index)
                if b.predicted_posttest.isna().any():
                    raise RuntimeError("Unpaired incremental comparison")
                difference = np.abs(b.actual_posttest - b.predicted_posttest) - np.abs(a.actual_posttest - a.predicted_posttest)
                estimate, low, high = bootstrap_mean(difference.to_numpy(), seed)
                comparisons.append({"validation": label, "window_minutes": int(window), "family": family,
                                    "representation": representation, "earlier_model": earlier, "later_model": later,
                                    "n": len(a), "mae_difference": estimate, "paired_boot_ci_low": low,
                                    "paired_boot_ci_high": high, "bootstrap_draws": 2000,
                                    "interpretation": "negative means improved later-model MAE; pointwise unadjusted CI"})
    pd.DataFrame(comparisons).to_csv(output / "paired_incremental_validity.csv", index=False)
    groups = []
    for keys, group in predictions.groupby(["validation", "window_minutes", "model", "representation", "family"]):
        identity = dict(zip(["validation", "window_minutes", "model", "representation", "family"], keys))
        for grouping in ("instrument_id", "ai_model_preset_id"):
            for name, sub in group.groupby(grouping):
                groups.append({**identity, "grouping": grouping, "group": name, **summarize_predictions(sub, seed)})
        for (instrument, preset), sub in group.groupby(["instrument_id", "ai_model_preset_id"]):
            groups.append({**identity, "grouping": "instrument_x_preset", "group": f"{instrument}__{preset}",
                           **summarize_predictions(sub, seed)})
    pd.DataFrame(groups).to_csv(output / "subgroup_metrics.csv", index=False)
    # This selection uses only each model's training-fold CV score. It does not
    # select the best holdout window or discard any negative result.
    fixed = metrics[metrics.validation.eq("fixed_holdout")]
    if not fixed.empty:
        chosen = fixed.loc[fixed.groupby(["window_minutes", "model"]).inner_train_cv_mae.idxmin()].copy()
        chosen["selection_basis"] = "minimum training-only three-fold CV MAE among all declared family/representation candidates"
        chosen.to_csv(output / "selected_models_train_cv.csv", index=False)


def load_inputs(processed, split_path):
    qa = json.loads((processed / "qa_summary.json").read_text(encoding="utf-8"))
    if qa.get("assessment_audit_passed") is not True or qa.get("assessment_score_mismatches") != 0:
        raise RuntimeError("STOP: real-data scoring QA is not complete and passed")
    if qa.get("raw_profiles") != 2139 or qa.get("included_sessions") != 2139:
        raise RuntimeError("STOP: advanced primary analysis requires the audited official main AI cohort")
    features = pd.read_csv(processed / "early_features.csv", dtype={"student_id": "string"})
    texts = pd.read_json(processed / "early_student_text_LOCAL_ONLY.jsonl", lines=True, dtype={"student_id": "string"})
    frame = features.merge(texts, on=["student_id", "window_minutes"], validate="one_to_one")
    frame["student_text"] = frame.student_text.fillna("").astype(str)
    split = pd.read_csv(split_path, dtype={"student_id": "string"})
    if split.student_id.duplicated().any() or set(split.split) != {"train", "calibration", "test"}:
        raise RuntimeError("Invalid authoritative session split")
    frame = frame.merge(split, on="student_id", validate="many_to_one")
    if sorted(frame.window_minutes.unique()) != [5, 10, 20, 30] or len(frame) != 2139 * 4:
        raise RuntimeError("Incomplete or inconsistent four-window primary frame")
    ids = set(split.student_id)
    for window, group in frame.groupby("window_minutes"):
        if set(group.student_id) != ids or group.student_id.duplicated().any():
            raise RuntimeError(f"Session membership mismatch at window {window}")
    return frame.sort_values(["window_minutes", "student_id"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="processed")
    parser.add_argument("--split", default="outputs/session_split.csv")
    parser.add_argument("--output", default="outputs/advanced")
    parser.add_argument("--embedding-dir", default=".runtime/frozen_minilm")
    parser.add_argument("--no-embedding", action="store_true", help="Explicitly run only TF-IDF; embedding comparison remains incomplete")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--windows", nargs="+", type=int, default=[5, 10, 20, 30])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    frame = load_inputs(Path(args.processed), Path(args.split))
    embedding_cols = []
    if not args.no_embedding:
        frame, embedding_cols = add_frozen_embeddings(frame, output, Path(args.embedding_dir), args.seed)
    signature_payload = {
        "source_sha256": sha256(__file__), "seed": args.seed, "grids": GRIDS,
        "features_sha256": sha256(Path(args.processed) / "early_features.csv"),
        "text_sha256": sha256(Path(args.processed) / "early_student_text_LOCAL_ONLY.jsonl"),
        "split_sha256": sha256(args.split),
        "embedding_manifest_sha256": None if args.no_embedding else sha256(output / "embedding_manifest.json"),
        "software": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "catboost", "sentence-transformers", "torch")},
    }
    cache_signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    save_json(output / "EXPERIMENT_SIGNATURE.json", {"sha256": cache_signature, "payload": signature_payload})
    manifest = {
        "seed": args.seed, "data_revision": HF_REVISION, "n_sessions": 2139,
        "windows": args.windows, "families": args.families, "grids": GRIDS,
        "cv": "identical 3-fold shuffled KFold within authoritative training set; 4 settings per family",
        "primary_loss": "MAE of predictions clipped to known 0..27 support",
        "model_training_loss": {"Ridge": "squared error plus L2", "ElasticNet": "squared error plus elastic penalty",
                                "LightGBM": "squared error", "CatBoost": "root mean squared error"},
        "selection_loss_all_families": "held-in-fold MAE; all training objectives minimize squared error, with family-specific regularization",
        "calibration": "independent heldout absolute residual finite-sample rank ceil((n+1)*0.9)",
        "interval_support": [0, 27], "bootstrap": "2000 paired session resamples, pointwise percentile 95% CI",
        "split_sha256": sha256(args.split), "feature_sha256": sha256(Path(args.processed) / "early_features.csv"),
        "started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "source_sha256": signature_payload["source_sha256"], "experiment_signature": cache_signature,
        "optimizer_convergence": "ElasticNet randomized coordinate descent, 50000 iterations, tol=1e-3; fixed 200000-iteration retry if needed; convergence warnings are errors",
        "platform": platform.platform(), "no_embedding": args.no_embedding,
        "generalization": "Use the prespecified Ridge M0-M3 leave-one-preset-out pipeline; advanced fixed-holdout selection is not used for target-preset selection.",
    }
    save_json(output / "run_manifest.json", manifest)
    with threadpool_limits(limits=2):
        for window in args.windows:
            sub = frame[frame.window_minutes.eq(window)].reset_index(drop=True)
            train_ix = np.flatnonzero(sub.split.eq("train"))
            calibration_ix = np.flatnonzero(sub.split.eq("calibration"))
            test_ix = np.flatnonzero(sub.split.eq("test"))
            for level in LEVELS:
                representations = ["none"] if level in LEVELS[:2] else (["tfidf"] if args.no_embedding else ["tfidf", "embedding"])
                for representation in representations:
                    matrices = cv_feature_matrices(sub, train_ix, level, representation, embedding_cols, args.seed)
                    for family in args.families:
                        try:
                            run_task(sub, train_ix, calibration_ix, test_ix, level, representation, embedding_cols,
                                     family, args.seed, "fixed_holdout", output, matrices, cache_signature)
                        except Exception as exc:
                            save_json(output / "FAILED_TASK.json", {"window_minutes": window, "model": level,
                                      "representation": representation, "family": family, "error": repr(exc),
                                      "utc": datetime.now(timezone.utc).isoformat()})
                            collect_results(output, args.seed)
                            raise
            collect_results(output, args.seed)
    collect_results(output, args.seed)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["complete_task_count"] = len(list((output / "tasks").glob("*/COMPLETE.json")))
    manifest["requested_task_count"] = len(args.windows) * len(args.families) * (4 if args.no_embedding else 6)
    manifest["completed"] = manifest["complete_task_count"] == manifest["requested_task_count"]
    save_json(output / "run_manifest.json", manifest)
    print(f"Advanced experiments complete: {manifest['complete_task_count']} tasks", flush=True)


if __name__ == "__main__":
    main()
