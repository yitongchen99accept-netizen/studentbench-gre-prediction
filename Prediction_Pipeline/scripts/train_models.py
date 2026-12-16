#!/usr/bin/env python3
"""Prediction, nested tuning, split conformal intervals, LOGO stress tests.

A dependency-light, fully reproducible starting pipeline using train-only TF-IDF.
Advanced LightGBM/CatBoost, pretrained embeddings, nested CV and SHAP expansions
are specified in CODEX_MASTER_PROMPT_CN.md and must be independently validated.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from build_features import FEATURES_BEHAVIOR, FEATURES_SEQUENCE

SEED = 20261103
BASE_NUM = ["pretest_score_points"]
BASE_CAT = ["instrument_id", "assessment_form_order"]
FEATURE_SETS = {
    "M0_baseline": (BASE_NUM, False),
    "M1_behavior": (BASE_NUM + FEATURES_BEHAVIOR, False),
    "M2_student_text": (BASE_NUM + FEATURES_BEHAVIOR, True),
    "M3_sequence": (BASE_NUM + FEATURES_BEHAVIOR + FEATURES_SEQUENCE, True),
}

def stratified_split(df: pd.DataFrame, test_size: float, seed: int):
    # Use instrument+model as strata if every cell can be divided; otherwise instrument.
    strata = df["instrument_id"].astype(str) + "__" + df["ai_model_preset_id"].astype(str)
    counts = strata.value_counts()
    usable = (len(counts) > 1 and counts.min() >= 3 and (counts * test_size).min() >= 1)
    s = strata if usable else df["instrument_id"].astype(str)
    try:
        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed, stratify=s)
    except ValueError:
        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed)
    return train_idx, test_idx, "instrument_and_model" if usable else "instrument_or_unstratified"

def construct_model(model_name):
    nums, use_text = FEATURE_SETS[model_name]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    transforms = [
        ("numeric", numeric_pipeline, nums),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), BASE_CAT),
    ]
    if use_text:
        transforms.append(("text", TfidfVectorizer(max_features=2500, min_df=2, ngram_range=(1, 2),
                                                   sublinear_tf=True, stop_words="english"), "student_text"))
    ct = ColumnTransformer(transforms, sparse_threshold=1.0)
    return Pipeline([("preprocess", ct), ("ridge", Ridge(solver="lsqr"))])

def fit_tuned(frame, indices, kind, seed):
    model = construct_model(kind)
    k = min(4, max(2, len(indices) // 20))
    cv = KFold(n_splits=k, shuffle=True, random_state=seed)
    fitted = GridSearchCV(model, {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]}, cv=cv,
                          scoring="neg_mean_absolute_error", n_jobs=1, refit=True,
                          error_score="raise")
    fitted.fit(frame.iloc[indices], frame.iloc[indices]["posttest_score_points"].astype(float).values)
    best = fitted.best_estimator_
    best.tuning_history_ = [
        {"params": params, "mean_cv_mae": -float(score), "sd_cv_mae": float(sd),
         "rank": int(rank), "fold_mae": [-float(fitted.cv_results_[f"split{fold}_test_score"][i]) for fold in range(k)]}
        for i, (params, score, sd, rank) in enumerate(zip(
            fitted.cv_results_["params"], fitted.cv_results_["mean_test_score"],
            fitted.cv_results_["std_test_score"], fitted.cv_results_["rank_test_score"]))]
    return best, float(fitted.best_params_["ridge__alpha"]), -float(fitted.best_score_)

def conformal_q(y, preds, alpha=0.10):
    resid = np.abs(np.asarray(y) - np.asarray(preds))
    n = len(resid)
    if n == 0 or not np.isfinite(resid).all():
        raise ValueError("Independent calibration residuals must be nonempty and finite")
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return float("inf")
    return float(np.partition(resid, rank - 1)[rank - 1])

def metrics(y, pred, lower, upper):
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    if len(y) == 0:
        return {}
    mask = np.isfinite(lower) & np.isfinite(upper)
    return {
        "n": len(y), "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)) if len(y) >= 2 else float("nan"),
        "coverage_90": float(np.mean((y >= lower) & (y <= upper))) if np.all(mask) else float("nan"),
        "mean_interval_width": float(np.mean(upper - lower)) if np.all(mask) else float("nan"),
    }

def run_one_split(sub, train_ix, calib_ix, test_ix, kind, window, label, seed, persist_dir=None):
    model, alpha, inner_mae = fit_tuned(sub, train_ix, kind, seed)
    preds_cal = np.clip(model.predict(sub.iloc[calib_ix]), 0, 27)
    y_cal = sub.iloc[calib_ix]["posttest_score_points"].astype(float).values
    q = conformal_q(y_cal, preds_cal)
    pred = model.predict(sub.iloc[test_ix])
    pred = np.clip(pred, 0, 27)
    y = sub.iloc[test_ix]["posttest_score_points"].astype(float).values
    if not math.isnan(q):
        lower = np.maximum(0, pred-q)
        upper = np.minimum(27, pred+q)
    else:
        lower = np.full(len(pred), float("nan"))
        upper = np.full(len(pred), float("nan"))
    result = {"validation": label, "window_minutes": window, "model": kind,
              "ridge_alpha": alpha, "inner_train_cv_mae": inner_mae,
              "conformal_q": q, "n_train": len(train_ix), "n_calibration": len(calib_ix),
              "tuning_history": json.dumps(model.tuning_history_),
              **metrics(y, pred, lower, upper)}
    if persist_dir is not None:
        import joblib
        dest = Path(persist_dir)
        dest.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, dest / f"window_{window}_{kind}.joblib", compress=3)
    test_frame = sub.iloc[test_ix]
    records = []
    for i, (_, row) in enumerate(test_frame.iterrows()):
        records.append({"validation": label, "window_minutes": window, "model": kind,
                        "student_id": row.student_id, "instrument_id": row.instrument_id,
                        "ai_model_preset_id": row.ai_model_preset_id,
                        "actual_posttest": y[i], "predicted_posttest": pred[i],
                        "conformal_lower": lower[i], "conformal_upper": upper[i]})
    return result, records

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", default="processed")
    p.add_argument("--out", default="outputs")
    p.add_argument("--logo", action="store_true", help="Also run leave-one-AI-model-preset-out validation")
    p.add_argument("--allow-partial", action="store_true", help="TEST ONLY; permits incomplete datasets")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    processed = Path(args.processed)
    qa = json.loads((processed / "qa_summary.json").read_text(encoding="utf-8"))
    if qa.get("assessment_audit_passed") is not True:
        raise SystemExit("STOP: a complete, successful assessment audit is required; regenerate features with current code.")
    if qa["assessment_score_mismatches"] != 0:
        raise SystemExit("STOP: assessment score mismatches in QA manifest.")
    if not args.allow_partial and (qa["raw_profiles"] != 2139 or qa["included_sessions"] != 2139):
        raise SystemExit("STOP: incomplete/failed main cohort. Audit download and exclusions. Use --allow-partial only for technical debugging, never for final reported paper results.")
    features = pd.read_csv(processed / "early_features.csv", dtype={"student_id": "string"})
    texts = pd.read_json(processed / "early_student_text_LOCAL_ONLY.jsonl", lines=True)
    df = features.merge(texts, on=["student_id", "window_minutes"], how="left", validate="one_to_one")
    df["student_text"] = df["student_text"].fillna("")
    for k in ("posttest_score_points", "pretest_score_points", "max_score_points"):
        df[k] = pd.to_numeric(df[k], errors="coerce")
    if df[["pretest_score_points", "posttest_score_points"]].isna().any().any():
        raise SystemExit("STOP: target or baseline score missing.")
    windows = sorted(df.window_minutes.unique().tolist())
    window0 = df[df.window_minutes == windows[0]].reset_index(drop=True)
    if window0.student_id.duplicated().any():
        raise SystemExit("STOP: multiple rows for one session/window")
    traincal_idx, test_idx, strat_description = stratified_split(window0, 0.20, args.seed)
    trcal = window0.iloc[traincal_idx].reset_index(drop=True)
    train_local, calibration_local, _ = stratified_split(trcal, 0.25, args.seed + 1)
    train_ids = set(trcal.iloc[train_local].student_id)
    cal_ids = set(trcal.iloc[calibration_local].student_id)
    test_ids = set(window0.iloc[test_idx].student_id)
    assert not train_ids & cal_ids and not train_ids & test_ids and not cal_ids & test_ids
    outputs = Path(args.out); outputs.mkdir(parents=True, exist_ok=True)
    membership = {x: "train" for x in train_ids} | {x: "calibration" for x in cal_ids} | {x: "test" for x in test_ids}
    pd.DataFrame([{"student_id": s, "split": split} for s, split in sorted(membership.items())]).to_csv(outputs / "session_split.csv", index=False)
    all_metrics, predictions = [], []
    for w in windows:
        sub = df[df.window_minutes == w].reset_index(drop=True)
        if len(sub) != len(window0) or set(sub.student_id) != set(window0.student_id):
            raise SystemExit("STOP: inconsistent student membership across windows")
        tr = np.flatnonzero(sub.student_id.isin(train_ids))
        ca = np.flatnonzero(sub.student_id.isin(cal_ids))
        te = np.flatnonzero(sub.student_id.isin(test_ids))
        for kind in FEATURE_SETS:
            print(f"[fixed holdout] window={w} model={kind} train/cal/test={len(tr)}/{len(ca)}/{len(te)}", flush=True)
            result, recs = run_one_split(sub, tr, ca, te, kind, w, "fixed_holdout", args.seed,
                                        outputs / "models")
            all_metrics.append(result)
            predictions.extend(recs)
            pd.DataFrame(all_metrics).to_csv(outputs / "model_metrics.csv", index=False)
            pd.DataFrame(predictions).to_csv(outputs / "predictions.csv", index=False)
        if args.logo:
            arms = sorted(sub["ai_model_preset_id"].dropna().unique())
            for leftout in arms:
                mask = sub["ai_model_preset_id"] != leftout
                trainpool = sub[mask].reset_index(drop=True)
                heldout = sub[~mask].reset_index(drop=True)
                if len(heldout) < 10:
                    print(f"Skip tiny leave-model-out group {leftout} n={len(heldout)}")
                    continue
                tr_sub, ca_sub, _ = stratified_split(trainpool, 0.25, args.seed)
                joined = pd.concat([trainpool, heldout], ignore_index=True)
                t_ix = np.arange(len(trainpool), len(joined))
                for kind in FEATURE_SETS:
                    print(f"[LOGO {leftout}] window={w} model={kind}", flush=True)
                    res, rec = run_one_split(joined, tr_sub, ca_sub, t_ix, kind, w,
                                             "leave_out__" + str(leftout), args.seed)
                    all_metrics.append(res)
                    predictions.extend(rec)
                pd.DataFrame(all_metrics).to_csv(outputs / "model_metrics.csv", index=False)
                pd.DataFrame(predictions).to_csv(outputs / "predictions.csv", index=False)
    pred_frame = pd.DataFrame(predictions)
    metric_frame = pd.DataFrame(all_metrics)
    pred_frame.to_csv(outputs / "predictions.csv", index=False)
    metric_frame.to_csv(outputs / "model_metrics.csv", index=False)
    # Paired changes across consecutive feature blocks, plus each block versus M0.
    bootstrap_rows = []
    rng = np.random.default_rng(args.seed)
    fixed = pred_frame[pred_frame.validation == "fixed_holdout"]
    for w in windows:
        wide = fixed[fixed.window_minutes == w].pivot(index="student_id", columns="model", values="predicted_posttest")
        actual = fixed[(fixed.window_minutes == w)&(fixed.model == "M0_baseline")].set_index("student_id")["actual_posttest"].reindex(wide.index).values
        kinds = list(FEATURE_SETS)
        pairs = list(zip(kinds[1:], kinds[:-1])) + [(k, kinds[0]) for k in kinds[2:]]
        for kind, reference in pairs:
            delta = np.abs(actual-wide[kind].values) - np.abs(actual-wide[reference].values)
            idx = rng.integers(0, len(delta), size=(2000, len(delta)))
            sims = delta[idx].mean(axis=1)
            bootstrap_rows.append({"window_minutes": w, "model": kind, "reference_model": reference,
                                  "mae_difference": float(np.mean(delta)), "bootstrap_replicates": 2000,
                                  "paired_boot_ci_low": float(np.quantile(sims, 0.025)),
                                  "paired_boot_ci_high": float(np.quantile(sims, 0.975)),
                                  "interpretation": "negative means improved MAE"})
    pd.DataFrame(bootstrap_rows).to_csv(outputs / "paired_mae_comparisons.csv", index=False)
    report = {"seed": args.seed, "split": "60pct train / 20pct independent calibration / 20pct test (approx)",
              "strata": strat_description, "n_sessions": len(window0), "n_train": len(train_ids),
              "n_calibration": len(cal_ids), "n_test": len(test_ids),
              "windows": windows, "feature_sets": list(FEATURE_SETS),
              "train_only_vectorizer": True,
              "primary_outcome": "raw posttest correct answers (0..27)",
              "analysis_mode": "partial_debug_ONLY" if args.allow_partial else "official_complete_main_ai_cohort",
              "logo_performed": bool(args.logo),
              "conformal_note": "90% marginal coverage assumes exchangeability; NOT guaranteed under leave-one-model-out distribution shift"}
    (outputs / "model_run_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Completed. Metrics:", (outputs / "model_metrics.csv").resolve())

if __name__ == "__main__":
    main()
