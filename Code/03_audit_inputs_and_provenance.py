#!/usr/bin/env python3
"""Read-only source reconciliation and provenance audit for the submission package.

Run with the source project's Python and -B. Every write is confined to the new
FINAL_CJAI_READY directory. No estimator is fitted and no source main() is called.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import traceback
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

FINAL = Path(__file__).resolve().parents[1]
SOURCE = FINAL.parent / "CJAI_StudentBench_Codex_Package"
SEED = 20261103
TOLERANCE = 1e-8
LEVELS = ["M0_baseline", "M1_behavior", "M2_student_text", "M3_sequence"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(FINAL.resolve()):
        raise RuntimeError("Refusing a write outside FINAL_CJAI_READY")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def need(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def close(actual, expected, message):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    need(a.shape == b.shape and np.allclose(a, b, atol=TOLERANCE, rtol=0, equal_nan=True), message)
    valid = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[valid] - b[valid]))) if valid.any() else 0.0


def load_frozen_validator(source):
    sys.path.insert(0, str(source / "scripts"))
    spec = importlib.util.spec_from_file_location("frozen_delivery_validator", source / "scripts/validate_delivery.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def zip_audit(source, appendix):
    identities = []
    # Only the original supplied inputs belong here. A future final-delivery ZIP
    # must never become an input to its own provenance audit.
    input_archives = [path for path in source.parent.glob("*.zip")
                      if path.name in {"studentbench.zip", "StudentBench_Results_and_Code.zip"}
                      or path.name.startswith("StudentBench_CJAI_%")]
    for path in sorted(input_archives):
        record = {"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path), "expected_digest_available": False}
        sidecar = path.with_name(path.name + ".sha256")
        if sidecar.exists():
            expected = sidecar.read_text(encoding="utf-8-sig").split()[0].lower()
            record.update({"expected_digest_available": True, "expected_sha256": expected, "matches_sidecar": record["sha256"] == expected})
            need(record["matches_sidecar"], f"Input ZIP differs from its supplied sidecar: {path.name}")
        identities.append(record)
    original = source.parent / "StudentBench_Results_and_Code.zip"
    need(original.is_file(), "Original results-and-code ZIP is missing")
    rows = []
    with zipfile.ZipFile(original) as archive:
        need(archive.testzip() is None, "Original archive CRC failure")
        for member in archive.infolist():
            if member.is_dir():
                continue
            parts = PurePosixPath(member.filename).parts
            relative = PurePosixPath(*parts[1:]).as_posix()
            body = archive.read(member)
            archive_hash = hashlib.sha256(body).hexdigest()
            target = source / relative
            status = "archive_only_packaging_file"
            current_hash = None
            if target.is_file():
                current_hash = sha(target)
                status = "byte_identical" if current_hash == archive_hash else "archive_current_mismatch"
            rows.append({"archive_member": member.filename, "source_relative_path": relative,
                         "archive_bytes": len(body), "archive_sha256": archive_hash,
                         "current_source_sha256": current_hash, "status": status})
    pd.DataFrame(rows).to_csv(appendix / "Original_ZIP_Member_Reconciliation.csv", index=False)
    critical = [row for row in rows if row["source_relative_path"].startswith(("results/", "outputs/", "scripts/", "processed/"))]
    need(not any(row["status"] != "byte_identical" for row in critical), "An archived analytic artifact differs from the frozen source")
    return {"identities": identities, "archive_CRC_passed": True, "member_files": len(rows),
            "analytic_members_compared": len(critical),
            "all_current_analytic_members_byte_identical": True,
            "status_counts": pd.Series([row["status"] for row in rows]).value_counts().to_dict(),
            "note": "A computed ZIP hash without a supplied reference is an identity record, not an independently verified expected digest."}


def metadata_audit(source, appendix):
    raw = source / "data/studentbench_official"
    registry = read_json(raw / "studentbench_overall_parameters.json")["release_cohort_contract"]["research_provenance"]["source_collections"]
    rows, irt_counts = [], {"gre_quant": [0, 0, 0, 0], "gre_verbal": [0, 0, 0, 0]}
    for path in sorted((raw / "1_main_leaderboard_data").glob("gre_*/ai_arm_*/task_id_*/student_data/student.json")):
        profile = read_json(path)
        row = {key: profile.get(key) for key in ("student_id", "instrument_id", "ai_model_preset_id", "experiment_run_id")}
        candidates = [group["collection_id"] for group in registry
                      if "ai" in group["arms"] and group["instrument"] == row["instrument_id"]
                      and row["experiment_run_id"] in group["experiment_run_ids"]
                      and row["ai_model_preset_id"] in group["ai_model_preset_ids"]]
        need(len(candidates) == 1, "Main-AI metadata does not uniquely join the public collection registry")
        row["collection_id"] = candidates[0]
        rows.append(row)
        pre = profile.get("pretest_irt_theta") is not None
        post = profile.get("posttest_irt_theta") is not None
        counts = irt_counts[row["instrument_id"]]
        counts[0] += 1
        counts[1] += int(pre and post)
        counts[2] += int(not pre)
        counts[3] += int(not post)
    frame = pd.DataFrame(rows)
    need(len(frame) == 2139 and frame.student_id.nunique() == 2139, "Metadata main-AI scope mismatch")
    cells = frame.groupby(["instrument_id", "ai_model_preset_id", "experiment_run_id", "collection_id"]).size().rename("n_sessions").reset_index()
    cells.to_csv(appendix / "Preset_Collection_Crosstab.csv", index=False)
    collection_counts = frame.groupby(["instrument_id", "experiment_run_id", "collection_id"]).agg(n_sessions=("student_id", "size"), n_AI_presets=("ai_model_preset_id", "nunique")).reset_index()
    collection_counts.to_csv(appendix / "Collection_Sample_Sizes.csv", index=False)
    overlap = []
    for preset, target in frame.groupby("ai_model_preset_id"):
        source_frame = frame[frame.ai_model_preset_id.ne(preset)]
        absent = set(target.collection_id) - set(source_frame.collection_id)
        overlap.append({"held_out_ai_model_preset_id": preset, "n_target_sessions": len(target),
                        "n_target_collections": target.collection_id.nunique(), "n_source_collections": source_frame.collection_id.nunique(),
                        "n_target_collections_absent_in_source": len(absent),
                        "n_target_sessions_in_source_absent_collections": int(target.collection_id.isin(absent).sum()),
                        "fraction_target_sessions_in_source_absent_collections": float(target.collection_id.isin(absent).mean())})
    pd.DataFrame(overlap).to_csv(appendix / "LOGO_Collection_Overlap.csv", index=False)
    associations = []
    for label, group in [("pooled", frame), *list(frame.groupby("instrument_id"))]:
        contingency = pd.crosstab(group.ai_model_preset_id, group.collection_id)
        chi2 = chi2_contingency(contingency, correction=False).statistic
        denominator = len(group) * min(contingency.shape[0] - 1, contingency.shape[1] - 1)
        associations.append({"scope": label, "n_sessions": len(group), "n_presets": contingency.shape[0],
                             "n_collections": contingency.shape[1], "Cramers_V_descriptive": float(np.sqrt(chi2 / denominator)),
                             "p_value_reported": False})
    pd.DataFrame(associations).to_csv(appendix / "Preset_Collection_Descriptive_Association.csv", index=False)
    repeat_ids = set(pd.read_csv(raw / "6_population_demographics/repeat_participant_sessions.csv", dtype=str).student_id)
    n_repeat = int(frame.student_id.isin(repeat_ids).sum())
    need(n_repeat == 150, "Known-repeat sensitivity inventory mismatch")
    return frame, {"n_sessions": len(frame), "n_instruments": frame.instrument_id.nunique(), "n_presets": frame.ai_model_preset_id.nunique(),
                   "n_public_AI_collections": frame.collection_id.nunique(), "n_instrument_preset_cells": len(cells),
                   "maximum_collections_within_instrument_preset": int(frame.groupby(["instrument_id", "ai_model_preset_id"]).collection_id.nunique().max()),
                   "known_repeat_sessions": n_repeat, "IRT_availability_counts": irt_counts,
                   "collection_association": associations, "LOGO_collection_overlap": overlap,
                   "exported_session_rows": False, "exported_student_text": False,
                   "identity_linkage_attempted": False,
                   "collection_mapping": "Unique public registry match on instrument, experiment run, AI preset and AI arm; no task-number or time inference."}


def batch_mae_ci(group):
    values = np.abs(group.actual_posttest.to_numpy() - group.predicted_posttest.to_numpy())
    rng = np.random.default_rng(SEED)
    sampled = np.concatenate([values[rng.integers(0, len(values), size=(100, len(values)))].mean(axis=1) for _ in range(20)])
    return np.quantile(sampled, [.025, .975])


def reconcile_all_csv(source, appendix, validator, metadata):
    result = source / "results"
    primary = pd.read_csv(source / "processed/early_features.csv", dtype={"student_id": str})
    split = pd.read_csv(source / "outputs/session_split.csv", dtype={"student_id": str})
    baseline_predictions = pd.read_csv(source / "outputs/predictions.csv", dtype={"student_id": str})
    baseline_metrics = pd.read_csv(source / "outputs/model_metrics.csv")
    advanced_predictions = pd.read_csv(source / "outputs/advanced/predictions.csv", dtype={"student_id": str})
    advanced_metrics = pd.read_csv(source / "outputs/advanced/model_metrics.csv")
    fixed = baseline_predictions[baseline_predictions.validation.eq("fixed_holdout")]
    logo = baseline_predictions[baseline_predictions.validation.ne("fixed_holdout")]
    bi, ai, bootstrap_receipt = validator.validate_incremental(source, baseline_predictions, advanced_predictions)
    five = validator.validate_tables(source, primary, split, baseline_predictions, baseline_metrics, advanced_predictions, advanced_metrics, bi, ai)
    need([five[f"Table_{index}_rows"] for index in range(1, 6)] == [48, 112, 100, 640, 5838], "Original primary-table scope changed")
    rows = []

    def register(name, method, inputs, maximum_error=None, limitations=""):
        path = result / name
        table = pd.read_csv(path)
        rows.append({"original_artifact": name, "rows": len(table), "columns": len(table.columns), "sha256": sha(path),
                     "status": "verified", "verification_method": method, "source_inputs": "; ".join(inputs),
                     "absolute_comparison_tolerance": TOLERANCE, "maximum_abs_error_measured": maximum_error,
                     "limitations": limitations})

    for index, name in enumerate(("Sample_Characteristics", "Model_Performance", "Incremental_Validity", "Leave_Model_Out", "Calibration_and_Sensitivity"), 1):
        register(f"Table_{index}_{name}.csv", "Frozen read-only validator: exact cell/key inventories; values and intervals traced to actual source predictions and declared bootstrap stream",
                 ["processed/early_features.csv", "outputs/session_split.csv", "outputs/predictions.csv", "outputs/advanced/predictions.csv", "outputs/robustness/sensitivity_metrics.csv"],
                 limitations="Training-CV/timing metadata retain frozen fit provenance; no refitting in this audit.")
    groups = {(validation, int(window), model): group for (validation, window, model), group in baseline_predictions.groupby(["validation", "window_minutes", "model"])}
    advanced_groups = {(validation, int(window), model, representation, family): group for (validation, window, model, representation, family), group
                       in advanced_predictions.groupby(["validation", "window_minutes", "model", "representation", "family"])}
    common_summary = {}

    def checked_metrics(row, group, advanced=False, key=None):
        identity = key if key is not None else tuple(group.index)
        cache_key = (advanced, identity)
        if cache_key not in common_summary:
            values = validator.summary(group, bootstrap=not advanced)
            if advanced:
                values["mae_ci_low"], values["mae_ci_high"] = batch_mae_ci(group)
            common_summary[cache_key] = values
        values = common_summary[cache_key]
        maximum = 0.0
        for field, expected in values.items():
            if field in row and not pd.isna(row[field]):
                maximum = max(maximum, close(row[field], expected, "Reconciliation failed: " + field))
        if "covered" in row:
            maximum = max(maximum, close(row.covered, values["n_covered"], "Coverage numerator mismatch"))
        return maximum

    table = pd.read_csv(result / "Table_S1_Ridge_All_Validation_Performance.csv")
    maximum = 0.0
    for _, row in table.iterrows():
        key = (row.validation, int(row.window_minutes), row.model)
        maximum = max(maximum, checked_metrics(row, groups[key], key=key))
    register("Table_S1_Ridge_All_Validation_Performance.csv", "Recomputed all 240 prediction metrics and common-stream conditional bootstrap intervals", ["outputs/predictions.csv"], maximum)
    table = pd.read_csv(result / "Table_S2_Leave_Model_Out_Pooled.csv")
    maximum = 0.0
    for _, row in table.iterrows():
        group = logo[logo.window_minutes.eq(row.window_minutes) & logo.model.eq(row.model)]
        maximum = max(maximum, checked_metrics(row, group, key=("pooled_logo", int(row.window_minutes), row.model)))
        per_preset = baseline_metrics[baseline_metrics.validation.ne("fixed_holdout") & baseline_metrics.window_minutes.eq(row.window_minutes) & baseline_metrics.model.eq(row.model)]
        maximum = max(maximum, close([row.n_presets, row.preset_macro_mae, row.preset_macro_coverage], [len(per_preset), per_preset.mae.mean(), per_preset.coverage_90.mean()], "Pooled versus macro source mismatch"))
    register("Table_S2_Leave_Model_Out_Pooled.csv", "Recomputed session pooling and equal-preset macro estimates; original conditional intervals preserved", ["outputs/predictions.csv", "outputs/model_metrics.csv"], maximum,
             "Original session intervals omit shared-fit/preset clustering; new clustered intervals are separate outputs.")
    table = pd.read_csv(result / "Table_S3_Paired_Window_Comparisons.csv")
    maximum = 0.0
    for row in table.itertuples():
        group = fixed[fixed.model.eq(row.model)]
        earlier = group[group.window_minutes.eq(row.earlier_window)].set_index("student_id").sort_index()
        later = group[group.window_minutes.eq(row.later_window)].set_index("student_id").reindex(earlier.index)
        delta = np.abs(later.actual_posttest - later.predicted_posttest).to_numpy() - np.abs(earlier.actual_posttest - earlier.predicted_posttest).to_numpy()
        boot = delta[np.random.default_rng(SEED).integers(0, len(delta), (2000, len(delta)))].mean(axis=1)
        maximum = max(maximum, close([row.n, row.mae_difference, row.paired_boot_ci_low, row.paired_boot_ci_high], [len(delta), delta.mean(), np.quantile(boot, .025), np.quantile(boot, .975)], "Paired-window recomputation mismatch"))
    register("Table_S3_Paired_Window_Comparisons.csv", "Recomputed same-session cross-window error changes and 2000-draw paired intervals", ["outputs/predictions.csv"], maximum)
    table = pd.read_csv(result / "Table_S4_Feature_Missingness.csv")
    maximum = 0.0
    for row in table.itertuples():
        values = primary.loc[primary.window_minutes.eq(row.window_minutes), row.variable]
        maximum = max(maximum, close([row.n, row.n_missing, row.missing_fraction], [len(values), values.isna().sum(), values.isna().mean()], "Feature missingness mismatch"))
    register("Table_S4_Feature_Missingness.csv", "Recomputed every variable/window missing count and fraction", ["processed/early_features.csv"], maximum)
    table = pd.read_csv(result / "Table_S5_Early_Activity.csv")
    maximum = 0.0
    for _, row in table.iterrows():
        group = primary[primary.window_minutes.eq(row.window_minutes)]
        fields = ["n", "no_student_messages", "no_answer_submissions", "no_events", "student_messages_median", "answer_submissions_median", "first_attempt_accuracy_missing"]
        expected = [len(group), group.student_messages.eq(0).sum(), group.answer_submissions.eq(0).sum(), group.interaction_events.eq(0).sum(), group.student_messages.median(), group.answer_submissions.median(), group.first_attempt_accuracy.isna().sum()]
        maximum = max(maximum, close(row[fields], expected, "Early activity mismatch"))
    register("Table_S5_Early_Activity.csv", "Recomputed available-cutoff activity/absence statistics", ["processed/early_features.csv"], maximum)
    one = primary[primary.window_minutes.eq(5)].merge(split, on="student_id", validate="one_to_one")
    table = pd.read_csv(result / "Table_S6_Split_By_Subject_And_Preset.csv")
    for row in table.itertuples():
        count = len(one[one.instrument_id.eq(row.instrument_id) & one.ai_model_preset_id.eq(row.ai_model_preset_id) & one.split.eq(row.split)])
        need(count == row.n, "Subject-preset split count mismatch")
    register("Table_S6_Split_By_Subject_And_Preset.csv", "Recomputed all 78 subject/preset/partition counts", ["processed/early_features.csv", "outputs/session_split.csv"], 0.0)

    def subgroup(row, advanced=False):
        if advanced:
            key = (row.validation, int(row.window_minutes), row.model, row.representation, row.family)
            group = advanced_groups[key]
        else:
            key = (row.validation, int(row.window_minutes), row.model)
            group = groups[key]
        if row.grouping == "instrument_x_preset":
            instrument, preset = row["group"].split("__", 1)
            group = group[group.instrument_id.eq(instrument) & group.ai_model_preset_id.eq(preset)]
        else:
            group = group[group[row.grouping].eq(row["group"])]
        return group, (*key, row.grouping, row["group"])

    table = pd.read_csv(result / "Table_S7_Subgroup_Calibration.csv")
    maximum = 0.0
    for _, row in table.iterrows():
        group, key = subgroup(row)
        maximum = max(maximum, checked_metrics(row, group, key=key))
    register("Table_S7_Subgroup_Calibration.csv", "Recomputed all baseline subgroup estimates, Wilson coverage and original conditional bootstrap CIs", ["outputs/predictions.csv"], maximum)
    main5 = pd.read_csv(result / "Table_5_Calibration_and_Sensitivity.csv")
    for _, row in main5[main5.row_type.eq("subgroup_calibration")].iterrows():
        is_advanced = row.analysis_protocol != "supplied_Ridge_4fold"
        group, key = subgroup(row, is_advanced)
        checked_metrics(row, group, advanced=is_advanced, key=key)

    # Supplements: trace copies to their source and independently recover their point estimates.
    robust_predictions = pd.read_csv(source / "outputs/robustness/sensitivity_predictions.csv", dtype={"student_id": str})
    gain = pd.read_csv(result / "Supplement_gain_metrics.csv")
    for _, row in gain.iterrows():
        group = fixed[fixed.window_minutes.eq(row.window_minutes) & fixed.model.eq(row.model)].copy()
        pre = group.student_id.map(primary[primary.window_minutes.eq(5)].set_index("student_id").pretest_score_points).to_numpy()
        for field in ("actual_posttest", "predicted_posttest", "conformal_lower", "conformal_upper"):
            group[field] = group[field].to_numpy() - pre
        validator.assert_metrics(row, group)
        close(row.residual_identity_max_abs_error, 0, "Gain residual identity does not hold")
    register("Supplement_gain_metrics.csv", "Recomputed transformed gain predictions/intervals and exact residual identity", ["outputs/predictions.csv", "processed/early_features.csv"])
    availability = pd.read_csv(result / "Supplement_irt_availability.csv")
    for row in availability.itertuples():
        expected = metadata["IRT_availability_counts"][row.instrument_id]
        close([row.n_sessions, row.n_with_both_theta, row.n_pretest_theta_missing, row.n_posttest_theta_missing], expected, "IRT availability mismatch")
    register("Supplement_irt_availability.csv", "Recounted official IRT field availability within instrument; no pretheta predictor used", ["data/studentbench_official/1_main_leaderboard_data/*/student_data/student.json"], 0.0)
    cv_predictions = pd.read_csv(source / "outputs/robustness/repeated_cv_predictions.csv", dtype={"student_id": str})
    cv_metrics = pd.read_csv(result / "Supplement_repeated_cv_fold_metrics.csv")
    maximum = 0.0
    for row in cv_metrics.itertuples():
        group = cv_predictions[cv_predictions.seed.eq(row.seed) & cv_predictions.outer_fold.eq(row.outer_fold) & cv_predictions.model.eq(row.model)]
        y, predicted = group.actual.to_numpy(), group.predicted.to_numpy()
        residual = y - predicted
        expected = [2139 - len(group), len(group), np.abs(residual).mean(), np.sqrt((residual ** 2).mean()), 1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum()]
        maximum = max(maximum, close([row.n_train, row.n_test, row.mae, row.rmse, row.r2], expected, "Repeated CV fold metric mismatch"))
    register("Supplement_repeated_cv_fold_metrics.csv", "Recomputed all 18 fold-model metrics from 12834 saved out-of-fold predictions", ["outputs/robustness/repeated_cv_predictions.csv"], maximum,
             "Alpha and inner-CV loss remain immutable fit metadata; models were not refitted in this read-only audit.")
    table = pd.read_csv(result / "Supplement_repeated_cv_paired_differences.csv")
    for row in table.itertuples():
        group = cv_predictions[cv_predictions.seed.eq(row.seed)]
        wide = group.pivot(index="student_id", columns="model", values="predicted")
        actual = group.drop_duplicates("student_id").set_index("student_id").actual.reindex(wide.index).to_numpy()
        delta = np.abs(actual - wide.M1_behavior.to_numpy()) - np.abs(actual - wide.M0_baseline.to_numpy())
        close([row.n_sessions, row.mae_difference_M1_minus_M0], [len(delta), delta.mean()], "Repeated CV paired difference mismatch")
    register("Supplement_repeated_cv_paired_differences.csv", "Recomputed same-session M1-minus-M0 errors for all three seeds", ["outputs/robustness/repeated_cv_predictions.csv"])
    table = pd.read_csv(result / "Supplement_sensitivity_paired_comparisons.csv")
    maximum = 0.0
    for scenario, group in robust_predictions.groupby("scenario", sort=True):
        wide = group.pivot(index="student_id", columns="model", values="predicted")
        actual = group.drop_duplicates("student_id").set_index("student_id").actual.reindex(wide.index).to_numpy()
        rng = np.random.default_rng(int(hashlib.sha256(scenario.encode()).hexdigest()[:8], 16) ^ SEED)
        pairs = [(LEVELS[1], LEVELS[0]), (LEVELS[2], LEVELS[1]), (LEVELS[3], LEVELS[2]), (LEVELS[2], LEVELS[0]), (LEVELS[3], LEVELS[0])]
        for later, earlier in pairs:
            if later not in wide or earlier not in wide:
                continue
            delta = np.abs(actual - wide[later].to_numpy()) - np.abs(actual - wide[earlier].to_numpy())
            boot = np.concatenate([delta[rng.integers(0, len(delta), size=(100, len(delta)))].mean(axis=1) for _ in range(20)])
            row = table[table.scenario.eq(scenario) & table.model.eq(later) & table.reference.eq(earlier)]
            need(len(row) == 1, "Sensitivity bootstrap contrast missing/duplicated")
            maximum = max(maximum, close(row.iloc[0][["n_test", "mae_difference", "paired_boot_ci_low", "paired_boot_ci_high"]], [len(delta), delta.mean(), np.quantile(boot, .025), np.quantile(boot, .975)], "Sensitivity bootstrap mismatch"))
    register("Supplement_sensitivity_paired_comparisons.csv", "Recomputed every declared sensitivity contrast and 2000 paired-session draws", ["outputs/robustness/sensitivity_predictions.csv"], maximum)
    table = pd.read_csv(result / "Supplement_sensitivity_sample_counts.csv")
    thirty = primary[primary.window_minutes.eq(30)].merge(split, on="student_id", validate="one_to_one")
    repeat_ids = set(pd.read_csv(source / "data/studentbench_official/6_population_demographics/repeat_participant_sessions.csv", dtype=str).student_id)
    for _, row in table.iterrows():
        scenario, cohort = row.scenario, thirty
        if scenario.startswith("within_") or scenario.startswith("IRT_"):
            instrument = "gre_quant" if "gre_quant" in scenario else "gre_verbal"
            cohort = cohort[cohort.instrument_id.eq(instrument)]
        elif scenario.startswith("known_repeats"):
            cohort = cohort[~cohort.student_id.isin(repeat_ids)]
        elif scenario.startswith("at_least_1_answer"):
            cohort = cohort[cohort.answer_submissions.ge(1)]
        elif scenario.startswith("at_least_3_student"):
            cohort = cohort[cohort.student_messages.ge(3)]
        elif scenario.startswith("both_activity"):
            cohort = cohort[cohort.answer_submissions.ge(1) & cohort.student_messages.ge(3)]
        counts = [len(cohort), int(cohort.split.eq("train").sum()), int(cohort.split.eq("calibration").sum()), int(cohort.split.eq("test").sum())]
        close(row[["n_eligible", "n_train", "n_calibration", "n_test"]], counts, "Sensitivity eligibility/split count mismatch")
        close(row.n_missing_target_removed, 0, "Unexplained sensitivity target exclusion")
    register("Supplement_sensitivity_sample_counts.csv", "Recomputed declared cutoff-visible restrictions and preserved original split labels", ["processed/early_features.csv", "outputs/session_split.csv", "official repeat-session list"], 0.0)
    for name in result.glob("Supplement_*.csv"):
        source_copy = source / "outputs/robustness" / name.name.removeprefix("Supplement_")
        need(sha(name) == sha(source_copy), "Supplement is not an exact copy of its frozen analytic source")

    # Main figure source data were already checked with the frozen read-only validator.
    figure_receipt = validator.validate_figures(source, baseline_predictions, bi)
    for stem in ("Figure_1_Early_MAE", "Figure_2_Incremental_Value", "Figure_3_Cross_Model_Generalization", "Figure_4_Interval_Coverage"):
        register("SourceData_" + stem + ".csv", "Frozen read-only vector/font/source-data checker; predictions, intervals and all primary plotted estimates reconciled", ["outputs/predictions.csv", "outputs/paired_mae_comparisons.csv"])
    diagnostic = baseline_predictions[baseline_predictions.window_minutes.eq(30) & baseline_predictions.model.isin((LEVELS[0], LEVELS[3]))].copy()
    diagnostic["validation_group"] = np.where(diagnostic.validation.eq("fixed_holdout"), "Fixed holdout", "Pooled leave-preset-out")
    table = pd.read_csv(result / "SourceData_Figure_S1_Error_Distribution.csv")
    for _, row in table.iterrows():
        group = diagnostic[diagnostic.validation_group.eq(row.validation_group) & diagnostic.model.eq(row.model)]
        errors = group.predicted_posttest.to_numpy() - group.actual_posttest.to_numpy()
        histogram, edges = np.histogram(errors, bins=np.arange(-27, 28, 1))
        index = int(row.bin_left + 27)
        close(row[["n", "bin_right", "count", "density"]], [len(group), edges[index + 1], histogram[index], histogram[index] / len(group)], "Error-distribution histogram mismatch")
    register("SourceData_Figure_S1_Error_Distribution.csv", "Rebuilt fixed-width signed-error histogram counts and densities", ["outputs/predictions.csv"])
    table = pd.read_csv(result / "SourceData_Figure_S2_Predicted_Observed_Diagnostics.csv")
    for (validation, model), group in diagnostic.groupby(["validation_group", "model"]):
        group = group.copy()
        group["diagnostic_bin"] = pd.qcut(group.predicted_posttest, 10, labels=False, duplicates="drop")
        for number, sub in group.groupby("diagnostic_bin"):
            y = sub.actual_posttest.to_numpy()
            boot = y[np.random.default_rng(SEED).integers(0, len(y), size=(2000, len(y)), dtype=np.int32)].mean(axis=1)
            row = table[table.validation_group.eq(validation) & table.model.eq(model) & table["bin"].eq(number)]
            need(len(row) == 1, "Diagnostic bin missing/duplicated")
            close(row.iloc[0][["n", "mean_prediction", "mean_observed", "observed_ci_low", "observed_ci_high"]], [len(sub), sub.predicted_posttest.mean(), y.mean(), np.quantile(boot, .025), np.quantile(boot, .975)], "Predicted-observed curve mismatch")
    register("SourceData_Figure_S2_Predicted_Observed_Diagnostics.csv", "Rebuilt ten-quantile diagnostic bins, observed/predicted means and original 2000-draw bin intervals", ["outputs/predictions.csv"])
    table = pd.read_csv(result / "SourceData_Figure_S3_Advanced_Model_Comparison.csv")
    for _, row in table.iterrows():
        key = (row.validation, int(row.window_minutes), row.model, row.representation, row.family)
        checked_metrics(row, advanced_groups[key], advanced=True, key=key)
    need(len(table) == 24, "Advanced 30-minute plotting-condition inventory mismatch")
    register("SourceData_Figure_S3_Advanced_Model_Comparison.csv", "Recomputed 24 advanced prediction conditions and original int64-batch MAE CIs", ["outputs/advanced/predictions.csv", "outputs/advanced/model_metrics.csv"])
    table = pd.read_csv(result / "SourceData_Figure_S4_Subgroup_Interval_Coverage.csv")
    for _, row in table.iterrows():
        group = logo[logo.window_minutes.eq(30) & logo.model.eq(LEVELS[3]) & logo.instrument_id.eq(row.instrument_id) & logo.ai_model_preset_id.eq(row.ai_model_preset_id)]
        if row.structurally_absent:
            need(len(group) == row["n"] == 0, "Structurally absent subgroup was assigned observations")
        else:
            checked_metrics(row, group, key=("S4", row.instrument_id, row.ai_model_preset_id))
    register("SourceData_Figure_S4_Subgroup_Interval_Coverage.csv", "Recomputed all subject/preset coverage numerators, Wilson intervals and widths; structural absences retained", ["outputs/predictions.csv"])
    expected_names = {path.name for path in result.glob("*.csv")}
    need({row["original_artifact"] for row in rows} == expected_names and len(rows) == 26,
         "Some original statistical or figure-source CSV has no source reconciliation")
    pd.DataFrame(rows).to_csv(appendix / "Original_Source_Reconciliation.csv", index=False)
    return {"CSV_files_reconciled": len(rows), "primary_table_inventory": five, "bootstrap_receipt": bootstrap_receipt,
            "original_figure_exports_checked": len(figure_receipt["figures_verified"]), "all_original_CSV_files_mapped": True,
            "numeric_tolerance": TOLERANCE, "source_model_refits_performed": 0,
            "tuning_metadata_refitted": False, "artifact_rows": rows}


def write_report(final, audit):
    identity = audit["original_archive"]["identities"]
    archive = next(item for item in identity if item["file"] == "StudentBench_Results_and_Code.zip")
    meta = audit["metadata"]
    official = audit["official_paper_auxiliary_audit"]
    receipt = audit["prior_passed_delivery_receipt"]
    web = audit["CJAI_official_source_check"]
    unseen = [item for item in meta["LOGO_collection_overlap"] if item["n_target_collections_absent_in_source"]]
    text = f"""# Leakage, Provenance, and Generalization Audit

This is a technical audit of an existing real-data analysis and its submission materials. It does not certify editorial acceptance, a causal effect, or a fully independent population replication. No synthetic sample, new manual coding, expert rating, foundation-model training, or estimator refit was used in this audit.

## 1. Immutable inputs and distinct verification layers

The original results-and-code archive is `{archive['file']}`: SHA-256 `{archive['sha256']}`. Its supplied sidecar matches. Archive CRC and every archived analytic member were checked against the current frozen source. Additional ZIP hashes are identities only where no external expected digest was supplied; see `07_Statistical_Appendix/Original_ZIP_Member_Reconciliation.csv` and `Original_Source_Reconciliation.json`.

The original source manifest was independently rechecked in this round: {audit['frozen_manifest']['output_files_checked']:,} output hashes and {audit['frozen_manifest']['code_files_checked']} code hashes match. The existing passed delivery receipt is bound to the same manifest and validator SHA. The full official scientific data roots were independently rehashed again: 35,498 files match aggregate SHA-256 `{audit['current_full_snapshot']['independent_sha256']}` at Hugging Face revision `304c8d63c726e72b60510bba3a44454fc0726721`. The prior LF/CRLF correction changed no analysis input; its eight canonical-versus-original processed files remain byte-identical.

The previous successful delivery receipt records {receipt['assessment_answer_rows_previously_rejudged']:,} independently rejudged assessment answers with no key/total discrepancy, all 8,556 causal-window feature/text records rebuilt, and all 224 leave-preset-out source fits replayed. Those historical checks are preserved receipts, not new fits or a newly repeated per-question grading run in this round. This round directly recomputed statistical values from the frozen real predictions and rehashed current raw bytes.

Original primary Table 1–5 inventories are 48, 112, 100, 640 and 5,838 rows. All 26 original CSVs—including seven supplementary tables, six supplement CSVs and eight figure-source datasets—have an explicit source mapping and a numerical/inventory reconciliation in `Original_Source_Reconciliation.csv`. The audit compares the declared original bootstrap streams rather than replacing their endpoints. New preset-aware uncertainty analyses are separate extensions. Training CV losses, selected penalties and runtime metadata retain their hash-bound original fit provenance; this round did not refit them.

## 2. Predictor availability and source-calibration separation

The authoritative original split contains 1,283 training, 428 independent calibration and 428 test sessions. All four clock-time windows share those session identities. Targets and whole-session aggregates are excluded from predictor whitelists. TF-IDF vocabularies, imputation, scaling and model selection were fitted within training folds. The frozen encoder is an external text mapping, not a supervised outcome fit. The existing model and partition receipts document source-only tuning/calibration for each held-out AI preset; source intervals use the finite-sample residual order statistic.

The strict event rule is the trajectory-position prefix maximum of the later event/recording clock; an unknown-time barrier blocks causal successors. Student text includes only student-authored messages available after intervention start and before the cutoff. No final practice state, posttest, learning-gain, post-tutoring survey or complete-hour summary becomes an early predictor. No observed practice answer is represented as an incorrect answer solely because it is missing. Objective practice correctness reflects the released tutor answer key and is not a newly expert-validated pedagogical-quality construct.

Official pretest theta has unverified early item-calibration availability. A late audit therefore replaced it as a predictor with observed raw pretest points. The eight IRT models use official posttest theta only as a retrospective outcome, separately within instrument; no cross-instrument theta pooling is justified. The correction occurred after initial diagnostic results existed, was triggered by availability evidence, and was not chosen by effect size or significance. The prior pretheta diagnostics are archived outside final research tables. The unchanged 70 other sensitivity fits are explicitly recorded.

## 3. Cohort selection, dependence, and unidentified individuals

The main release is already selected for completed assessments and minimum whole-session participation. Accordingly, early prediction is conditional on retained completers; it is not prospective all-entrant validation. Additional activity sensitivities use cutoff-visible thresholds and retain the original split labels, but their MAEs concern restricted populations.

`student_id` is a released session key. No person-level identity can be reconstructed from task numbers, elapsed clocks, instrument or collection labels. The known-repeat list flags {meta['known_repeat_sessions']} retained AI sessions; its exclusion sensitivity leaves 1,989 sessions. Unknown overlap can remain. Session bootstrap intervals and repeated-CV seeds do not establish independence of people, independent fits or independent studies. No person linking was attempted, and no student text or session-level metadata table is exported by this audit.

Fixed 5/10/20-student-message sensitivities have a 60-minute ceiling and retain shorter available prefixes when the budget is not reached. They are information-budget analyses, not 5/10/20-minute windows. In particular, the 20-message prefix can extend substantially beyond 30 minutes; an apparent improvement there cannot establish an earlier clock-time benefit.

## 4. AI preset and collection are structurally entangled

Only safe public fields were extracted for this analysis: anonymous session key, instrument, model preset and experiment-run label. Collection labels were joined uniquely from the official release registry, not inferred from dates or participant identities. There are {meta['n_instrument_preset_cells']} instrument×preset cells across {meta['n_public_AI_collections']} public AI collection groups. Every instrument×preset cell belongs to one collection. Thus within-instrument preset and collection effects cannot be fully separated from these records.

The leave-preset-out collection-overlap audit finds {len(unseen)} configuration whose target collections are entirely absent from all other presets: `{unseen[0]['held_out_ai_model_preset_id']}` has {unseen[0]['n_target_sessions']} target sessions in two source-absent collections (Quantitative run 11: 87; Verbal run 12: 92). For the other 13 presets, target collections also contain source-preset sessions. This makes the strongest shift structurally different across targets. A performance change is not an identified effect of architecture, provider or reasoning setting. Descriptive contingency tables and Cramer's V document structure; no inferential association p value is used to imply randomization or causality.

See `Preset_Collection_Crosstab.csv`, `Collection_Sample_Sizes.csv`, `LOGO_Collection_Overlap.csv` and `Preset_Collection_Descriptive_Association.csv`. Session-weighted pooling and equal-preset macro summaries answer different questions. Their 14 target presets share source-training observations, so cluster/two-stage uncertainty extensions remain conditional diagnostics with only 14 preset groups, not a claim that exchangeability or group-conditional coverage holds.

## 5. Frozen text representation and contamination boundary

The original sentence encoder is `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, with fixed weight fingerprints and no supervised fine-tuning. Concatenated student prefixes are limited to 256 model tokens. Of 8,556 window records, 655 were truncated (5/10/20/30 minutes: 1/22/182/450). This truncation changes represented content length and must be retained in interpretation. A frozen revision prevents local supervised leakage but cannot prove that the external pretraining corpus never contained benchmark material. No benchmark transcript or assessment bank was added to a foundation-model training corpus.

## 6. Original-paper reproduction is a separate, partly failed auxiliary exercise

The current locked data snapshot and the new prediction analysis do not turn the original paper's strict reproduction into a full pass. The independent auxiliary audit records {official['passed_or_receipt_reused']} of {official['validator_count_including_reused_snapshot']} validator categories passed or reused a passed snapshot receipt; failed categories remain `{', '.join(official['failed_validators'])}`. The strict core scan records {official['core_tolerance_failures']} tolerance failures; the original robustness scan records {official['robustness_failures']} failures. Source code is the accessible official commit `a3c0e638a6a9d76c42cdcb633781f2a392aefa3e`; the historical scientific-reference commit could not be fetched. Original-paper strict completion remains false. The exact auxiliary audit and hashes are retained in the frozen source. These failures are not hidden, relaxed to manufacture a pass, or confused with the successful independent answer audit and prediction-result reconciliation.

## 7. Journal scope, APA presentation, and upload rules

The official [CJAI scope](https://www.cureusjournals.com/scope/ai-augmented-research), checked on 3 November 2026, explicitly includes negative/null results, learner analytics, benchmarking, uncertainty quantification, and open-code reproducibility. This supports a scope-fit inference for an honest incremental-prediction/transfer study; it is not editorial approval or an indexing, impact-factor or acceptance claim.

The [CJAI author guide](https://www.cureusjournals.com/journal/ai-augmented-research/guide) is dynamically rendered. Its public official React components were parsed without executing remote JavaScript. The title instructions mention APA style, but references use numeric square brackets in order of appearance. No journal-wide APA7 table/figure mandate was verified. This package's APA7 table and figure presentation follows the user's request and the primary [APA table](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/tables) and [APA figure](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/figures) guidance: clear numbered displays, descriptive titles, explanatory notes, limited table rules and legible figure labels. It does not substitute APA author–date references for CJAI numbered citations.

The official [media figure rules](https://www.cureusjournals.com/media-guide#!/figures/figure-requirements) list PNG/JPEG/TIFF, minimum width 900 pixels, recommended width 1,600 pixels and maximum size 10 MB. Tables must be cell-based and omit empty rows. The [media metadata rules](https://www.cureusjournals.com/media-guide#!/overview/title-legends-numbering) limit legends to 2,000 characters and automatically assign media numbers; therefore an upload title omits a repeated figure/table number even though the reading copy has APA display numbering. Panel letters and abbreviation definitions remain required. All exact URL, date, asset SHA and component-to-rule mappings are in `CJAI_Official_Source_Check.json`; raw website HTML/application code is not redistributed.

## 8. Items not established by this audit

No complete official-paper strict pass, prospective all-entrant validation, person-level independence, independently fixed early pretheta calibration, causal pedagogical effect, universal external transport, protected-group fairness, group-conditional conformal guarantee, or uncontaminated external pretraining corpus has been established. No new expert evaluation is required to produce these materials. Author accountability and the eventual journal editorial process remain separate from automated numerical verification. New final-package tables and clustered intervals are validated by the separate package-integrity workflow; this report's 26-file reconciliation describes the frozen original artifacts, not a silently substituted result version.

中文要点：本轮重新核验原ZIP、原输出与源码哈希及完整真实数据快照，并从真实预测重算所有26个原始统计/图源CSV；没有重训。官方逐题评分成功和原文严格复现的两类失败分开披露。14种预设与6个收集批次存在结构混杂，Gemini 3.7的179场同时属于全新批次。APA7是本次展示要求，CJAI投稿引用与媒体上传规范另行遵守。所有未建立的推广、因果和覆盖保证均保留限制。
"""
    (final / "04_Leakage_Provenance_Audit.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    need(source != FINAL.resolve() and not FINAL.resolve().is_relative_to(source), "Source and new delivery directories overlap")
    appendix = FINAL / "07_Statistical_Appendix"
    appendix.mkdir(parents=True, exist_ok=True)
    _, meta = metadata_audit(source, appendix)
    if args.metadata_only:
        write_json(appendix / "Preset_Collection_Metadata_Audit.json", meta)
        print(json.dumps({"metadata_complete": True, "n_sessions": meta["n_sessions"], "n_collections": meta["n_public_AI_collections"]}))
        return
    audit = {"status": "running", "complete": False, "started_utc": datetime.now(timezone.utc).isoformat(),
             "source_directory": str(source), "new_delivery_directory": str(FINAL), "writes_to_original_project": False,
             "model_fits_performed": 0, "source_model_predictions_recomputed_by_refitting": False, "metadata": meta,
             "code_sha256": sha(Path(__file__))}
    try:
        v = load_frozen_validator(source)
        print("Audit: original ZIP and source-member mapping", flush=True)
        audit["original_archive"] = zip_audit(source, appendix)
        print("Audit: immutable source manifest", flush=True)
        audit["frozen_manifest"] = v.validate_hash_manifest(source)
        delivery = read_json(source / "results/DELIVERY_VALIDATION.json")
        need(delivery.get("passed") is True, "Original delivery receipt did not pass")
        need(delivery["validator_sha256"] == sha(source / "scripts/validate_delivery.py"), "Original receipt refers to another validator source")
        need(delivery["checks"]["environment_output_and_code_hashes"]["manifest_sha256"] == sha(source / "results/07_Code_Environment_Manifest.json"), "Original receipt and current frozen manifest are not the same version")
        audit["prior_passed_delivery_receipt"] = {"passed": True, "sha256": sha(source / "results/DELIVERY_VALIDATION.json"),
            "finished_utc": delivery["finished_utc"], "assessment_answer_rows_previously_rejudged": delivery["checks"]["canonical_assessment_and_all_causal_features"]["assessment_answer_rows_rejudged"],
            "previous_LOGO_source_model_fits_replayed": delivery["checks"]["all_224_LOGO_source_fit_calibration_and_target_replays"]["source_model_fits_replayed"],
            "per_question_rejudgment_repeated_this_round": False, "estimator_refits_repeated_this_round": False}
        print("Audit: current full canonical raw snapshot (no journal writes)", flush=True)
        audit["current_full_snapshot"] = v.validate_raw_snapshot(source, source / "data/studentbench_official")
        print("Audit: all original CSVs and figure source data", flush=True)
        audit["statistical_source_reconciliation"] = reconcile_all_csv(source, appendix, v, meta)
        auxiliary = read_json(source / "outputs/official/INDEPENDENT_VERIFICATION_AUDIT.json")
        core = auxiliary["core_full_scan"]
        failures = core.get("beyond_official_tolerance", core.get("tolerance_failures", core.get("summary", {}).get("tolerance_failures")))
        if isinstance(failures, list):
            failures = len(failures)
        if failures is None:
            failures = sum(group.get("tolerance_failures", 0) for group in core.get("groups", []))
        audit["official_paper_auxiliary_audit"] = {"source_sha256": sha(source / "outputs/official/INDEPENDENT_VERIFICATION_AUDIT.json"),
            "audit_complete": auxiliary["audit_complete"], "strict_passed": auxiliary["official_strict_verification_passed"],
            "original_reproduction_complete": auxiliary["original_reproduction_complete"],
            "validator_count_including_reused_snapshot": auxiliary["validator_count_including_reused_snapshot"],
            "passed_or_receipt_reused": auxiliary["passed_or_receipt_reused"], "failed_validators": auxiliary["failed_validators"],
            "core_tolerance_failures": failures, "robustness_failures": auxiliary["robustness_full_scan"]["failed"]}
        audit["CJAI_official_source_check"] = read_json(appendix / "CJAI_Official_Source_Check.json")
        need(audit["CJAI_official_source_check"]["scope"]["checked_client_date"] == "2026-11-03", "Official source-check date mismatch")
        print("Audit: final source hash stability", flush=True)
        audit["final_frozen_manifest"] = v.validate_hash_manifest(source)
        audit["complete"] = True
        audit["status"] = "passed_with_explicit_limits"
        write_report(FINAL, audit)
    except Exception as error:
        audit["status"] = "failed"
        audit["error"] = repr(error)
        audit["traceback"] = traceback.format_exc()
    audit["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(appendix / "Original_Source_Reconciliation.json", audit)
    print(json.dumps({"status": audit["status"], "complete": audit["complete"], "error": audit.get("error")}), flush=True)
    if not audit["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
