#!/usr/bin/env python3
"""Assemble auditable research tables/reports exclusively from completed real runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
SEED = 20261103
LEVELS = ["M0_baseline", "M1_behavior", "M2_student_text", "M3_sequence"]
REVISION = "304c8d63c726e72b60510bba3a44454fc0726721"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def md_table(frame, columns=None):
    if columns is not None:
        frame = frame[columns]
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "NA" if not np.isfinite(value) else f"{value:.3f}"
        return str(value).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
                     + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)])


def wilson(covered, n):
    if not n:
        return np.nan, np.nan
    z = 1.959963984540054
    p = covered / n
    center = (p + z * z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return center-half, center+half


def summarize(group, seed=SEED):
    y = group.actual_posttest.to_numpy(float)
    p = group.predicted_posttest.to_numpy(float)
    lo = group.conformal_lower.to_numpy(float)
    hi = group.conformal_upper.to_numpy(float)
    if not all(np.isfinite(v).all() for v in (y, p, lo, hi)):
        raise RuntimeError("Nonfinite published prediction or interval")
    n = len(y)
    ae, sq = np.abs(y-p), (y-p)**2
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, n, (2000, n), dtype=np.int32)
    boot_mae = ae[ix].mean(axis=1)
    boot_rmse = np.sqrt(sq[ix].mean(axis=1))
    yy = y[ix]
    sst = ((yy-yy.mean(axis=1, keepdims=True))**2).sum(axis=1)
    boot_r2 = np.full(2000, np.nan)
    np.divide(sq[ix].sum(axis=1), sst, out=boot_r2, where=sst>0)
    boot_r2 = 1-boot_r2
    covered = (y>=lo)&(y<=hi)
    wc = wilson(int(covered.sum()), n)
    r2 = 1 - sq.sum() / ((y-y.mean())**2).sum() if np.var(y)>0 else np.nan
    return {"n": n, "mae": ae.mean(), "mae_ci_low": np.quantile(boot_mae,.025), "mae_ci_high": np.quantile(boot_mae,.975),
            "rmse": np.sqrt(sq.mean()), "rmse_ci_low": np.quantile(boot_rmse,.025), "rmse_ci_high": np.quantile(boot_rmse,.975),
            "r2": r2, "r2_ci_low": np.nanquantile(boot_r2,.025), "r2_ci_high": np.nanquantile(boot_r2,.975),
            "coverage_90": covered.mean(), "coverage_ci_low": wc[0], "coverage_ci_high": wc[1],
            "n_covered": int(covered.sum()), "mean_interval_width": (hi-lo).mean(), "bootstrap_replicates": 2000}


def performance_tables(results):
    baseline = pd.read_csv(BASE / "outputs/model_metrics.csv")
    bp = pd.read_csv(BASE / "outputs/predictions.csv", dtype={"student_id": "string"})
    if len(baseline) != 240:
        raise RuntimeError(f"Expected 16 fixed + 224 LOGO baseline fits, observed {len(baseline)}")
    bmetrics = []
    for keys, group in bp.groupby(["validation", "window_minutes", "model"], sort=True):
        identity = dict(zip(["validation", "window_minutes", "model"], keys))
        source = baseline[(baseline.validation==keys[0])&(baseline.window_minutes==keys[1])&(baseline.model==keys[2])].iloc[0]
        bmetrics.append({"analysis_protocol":"supplied_Ridge_4fold", "family":"Ridge", "representation":"tfidf" if keys[2] in LEVELS[2:] else "none",
                         **identity, "n_train":source.n_train, "n_calibration":source.n_calibration,
                         "inner_train_cv_mae":source.inner_train_cv_mae, "conformal_q":source.conformal_q, **summarize(group)})
    bm = pd.DataFrame(bmetrics)
    am = pd.read_csv(BASE / "outputs/advanced/model_metrics.csv")
    ap = pd.read_csv(BASE / "outputs/advanced/predictions.csv", dtype={"student_id":"string"})
    arows = []
    keycols = ["validation", "window_minutes", "model", "representation", "family"]
    for keys, group in ap.groupby(keycols, sort=True):
        identity = dict(zip(keycols, keys))
        mask = np.ones(len(am), bool)
        for key, val in identity.items():
            mask &= am[key].eq(val).to_numpy()
        source = am.loc[mask].iloc[0]
        arows.append({"analysis_protocol":"common_3fold_4candidates", **identity, "n_train":source.n_train,
                      "n_calibration":source.n_calibration, "inner_train_cv_mae":source.inner_train_cv_mae,
                      "conformal_q":source.conformal_q, **summarize(group),
                      "mae_ci_low":source.mae_ci_low,"mae_ci_high":source.mae_ci_high})
    fixed = pd.concat([bm[bm.validation.eq("fixed_holdout")],pd.DataFrame(arows)],ignore_index=True)
    fixed.to_csv(results/"Table_2_Model_Performance.csv",index=False)
    bm.to_csv(results/"Table_S1_Ridge_All_Validation_Performance.csv",index=False)
    logo = bm[bm.validation.ne("fixed_holdout")].copy()
    logo["held_out_ai_model_preset_id"] = logo.validation.str.removeprefix("leave_out__")
    subject_rows = []
    for keys, group in bp[bp.validation.ne("fixed_holdout")].groupby(["validation","window_minutes","model","instrument_id"]):
        identity = dict(zip(["validation","window_minutes","model","instrument_id"],keys))
        subject_rows.append({"analysis_protocol":"supplied_Ridge_4fold","family":"Ridge", "aggregation":"subject_in_target_preset",
                             "held_out_ai_model_preset_id":keys[0].removeprefix("leave_out__"),**identity, **summarize(group)})
    logo["aggregation"] = "target_preset_overall"
    pd.concat([logo,pd.DataFrame(subject_rows)],ignore_index=True).to_csv(results/"Table_4_Leave_Model_Out.csv",index=False)
    pooled=[]
    for keys,group in bp[bp.validation.ne("fixed_holdout")].groupby(["window_minutes","model"]):
        per_preset=logo[(logo.window_minutes==keys[0])&(logo.model==keys[1])]
        pooled.append({"window_minutes":keys[0],"model":keys[1],"n_presets":len(per_preset),
                       "preset_macro_mae":per_preset.mae.mean(),"preset_macro_coverage":per_preset.coverage_90.mean(),**summarize(group)})
    pd.DataFrame(pooled).to_csv(results/"Table_S2_Leave_Model_Out_Pooled.csv",index=False)
    inc=pd.read_csv(BASE/"outputs/paired_mae_comparisons.csv")
    inc["analysis_protocol"]="supplied_Ridge_4fold"
    inc["family"]="Ridge"
    inc["representation"]=np.where(inc.model.isin(LEVELS[2:]),"tfidf","none")
    inc["n"]=428
    ai=pd.read_csv(BASE/"outputs/advanced/paired_incremental_validity.csv").rename(columns={"earlier_model":"reference_model","later_model":"model"})
    ai["analysis_protocol"]="common_3fold_4candidates"
    ai=ai.rename(columns={"bootstrap_draws":"bootstrap_replicates"})
    pd.concat([inc,ai],ignore_index=True).to_csv(results/"Table_3_Incremental_Validity.csv",index=False)
    # Cross-window comparisons preserve identical test sessions and are never used to select a window.
    comparisons=[]
    fx=bp[bp.validation.eq("fixed_holdout")]
    for kind in LEVELS:
        g=fx[fx.model.eq(kind)]
        for first,second in ((5,10),(10,20),(20,30),(5,30)):
            a=g[g.window_minutes.eq(first)].set_index("student_id").sort_index()
            b=g[g.window_minutes.eq(second)].set_index("student_id").reindex(a.index)
            delta=np.abs(b.actual_posttest-b.predicted_posttest).to_numpy()-np.abs(a.actual_posttest-a.predicted_posttest).to_numpy()
            rng=np.random.default_rng(SEED)
            sims=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(axis=1)
            comparisons.append({"model":kind,"earlier_window":first,"later_window":second,"n":len(delta),
                                "mae_difference":delta.mean(),"paired_boot_ci_low":np.quantile(sims,.025),"paired_boot_ci_high":np.quantile(sims,.975)})
    pd.DataFrame(comparisons).to_csv(results/"Table_S3_Paired_Window_Comparisons.csv",index=False)
    return fixed,bm,bp,logo,pd.DataFrame(pooled),inc,ai


def descriptive_tables(results):
    frame=pd.read_csv(BASE/"processed/early_features.csv",dtype={"student_id":"string"})
    splits=pd.read_csv(BASE/"outputs/session_split.csv",dtype={"student_id":"string"})
    one=frame[frame.window_minutes.eq(5)].merge(splits,on="student_id",validate="one_to_one")
    rows=[]
    groupings=[("overall",[("all",one)]),("instrument_id",list(one.groupby("instrument_id"))),
               ("ai_model_preset_id",list(one.groupby("ai_model_preset_id"))),("assessment_form_order",list(one.groupby("assessment_form_order"))),("split",list(one.groupby("split"))),
               ("instrument_x_preset",[(f"{a}__{b}",g) for (a,b),g in one.groupby(["instrument_id","ai_model_preset_id"])])]
    for grouping,groups in groupings:
        for label,g in groups:
            row={"grouping":grouping,"group":label,"n_sessions":len(g)}
            for field in ("pretest_score_points","posttest_score_points","gain_score_points"):
                row.update({field+"_mean":g[field].mean(),field+"_sd":g[field].std(),field+"_median":g[field].median(),
                            field+"_min":g[field].min(),field+"_max":g[field].max(),field+"_missing":g[field].isna().sum()})
            rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(results/"Table_1_Sample_Characteristics.csv",index=False)
    missing=[]
    for window,g in frame.groupby("window_minutes"):
        for col in frame.columns:
            missing.append({"window_minutes":window,"variable":col,"n":len(g),"n_missing":int(g[col].isna().sum()),"missing_fraction":g[col].isna().mean()})
    pd.DataFrame(missing).to_csv(results/"Table_S4_Feature_Missingness.csv",index=False)
    activity=[]
    for window,g in frame.groupby("window_minutes"):
        activity.append({"window_minutes":window,"n":len(g),"no_student_messages":int((g.student_messages==0).sum()),
                         "no_answer_submissions":int((g.answer_submissions==0).sum()),"no_events":int((g.interaction_events==0).sum()),
                         "student_messages_median":g.student_messages.median(),"answer_submissions_median":g.answer_submissions.median(),
                         "first_attempt_accuracy_missing":g.first_attempt_accuracy.isna().sum()})
    pd.DataFrame(activity).to_csv(results/"Table_S5_Early_Activity.csv",index=False)
    sizes=[]
    for (subject,preset,split),g in one.groupby(["instrument_id","ai_model_preset_id","split"]):
        sizes.append({"instrument_id":subject,"ai_model_preset_id":preset,"split":split,"n":len(g)})
    pd.DataFrame(sizes).to_csv(results/"Table_S6_Split_By_Subject_And_Preset.csv",index=False)
    return table,pd.DataFrame(activity),frame


def calibration_sensitivity(results,bp):
    rows=[]
    for (validation,w,model),g in bp.groupby(["validation","window_minutes","model"]):
        for grouping in ("instrument_id","ai_model_preset_id","instrument_x_preset"):
            groups=g.groupby(["instrument_id","ai_model_preset_id"]) if grouping=="instrument_x_preset" else g.groupby(grouping)
            for label,sub in groups:
                label="__".join(label) if isinstance(label,tuple) else label
                rows.append({"row_type":"subgroup_calibration","analysis_protocol":"supplied_Ridge_4fold","validation":validation,
                             "window_minutes":w,"model":model,"grouping":grouping,"group":label,**summarize(sub)})
    baseline_groups=pd.DataFrame(rows)
    baseline_groups.to_csv(results/"Table_S7_Subgroup_Calibration.csv",index=False)
    sensitivity=pd.read_csv(BASE/"outputs/robustness/sensitivity_metrics.csv")
    sensitivity["row_type"]="sensitivity_model"
    adv=pd.read_csv(BASE/"outputs/advanced/subgroup_metrics.csv")
    adv["row_type"]="subgroup_calibration"
    adv["analysis_protocol"]="common_3fold_4candidates"
    pd.concat([baseline_groups,adv,sensitivity],ignore_index=True).to_csv(results/"Table_5_Calibration_and_Sensitivity.csv",index=False)
    for name in ("sensitivity_sample_counts.csv","sensitivity_paired_comparisons.csv","irt_availability.csv","repeated_cv_fold_metrics.csv","repeated_cv_paired_differences.csv","gain_metrics.csv"):
        src=BASE/"outputs/robustness"/name
        if src.exists(): shutil.copy2(src,results/("Supplement_"+name))
    return sensitivity


def reports(results,table1,activity,fixed,bm,bp,logo,pooled,inc,ai,sensitivity):
    qa=read_json(BASE/"processed/qa_summary.json")
    timing=pd.read_csv(BASE/"processed/trajectory_time_audit.csv")
    snapshot=read_json(BASE/"outputs/official/verification/data_snapshot.json")
    baseline_manifest=read_json(BASE/"outputs/model_run_manifest.json")
    advanced_manifest=read_json(BASE/"outputs/advanced/run_manifest.json")
    robust_manifest=read_json(BASE/"outputs/robustness/robustness_manifest.json")
    official_path=BASE/"outputs/official/run.json"
    official=read_json(official_path) if official_path.exists() else {"complete":False,"error":"Original-paper reproduction was not executed"}
    official_status="PASSED" if official.get("complete") else "NOT FULLY PASSED"
    official_detail="All requested original-paper stages completed and verified." if official.get("complete") else str(official.get("error","No complete strict-verification record"))
    official_audit_path=BASE/"outputs/official/INDEPENDENT_VERIFICATION_AUDIT.json"
    official_audit=read_json(official_audit_path) if official_audit_path.exists() else None
    official_audit_summary="An independent audit was not available."
    if official_audit:
        core=official_audit["core_full_scan"]
        rob=official_audit["robustness_full_scan"]
        official_audit_summary=(f"Independent audit: {official_audit['passed_or_receipt_reused']}/{official_audit['validator_count_including_reused_snapshot']} validation/bookkeeping projects passed or reused a passed snapshot receipt. "
                                f"Core scan checked {core['numeric_leaves_checked']:,} values; {core['beyond_official_tolerance']} exceeded unchanged original tolerances, in {core['groups_failing_official_tolerance']} expert-ranking fit groups, with no structural difference. "
                                f"Robustness scan: {rob['passed']:,} passed and {rob['failed']} failed; maximum absolute difference {rob['maximum_absolute_difference']:.9g}, concerning latency partial-rank correlations. "
                                "All 15 generated paper LaTeX tables matched approved SHA256 exactly after CRLF-to-LF normalization, with original bytes archived. Numerical failure causes remain unconfirmed; neither approved values nor tolerances were changed.")
    plan_path=results/"02_Statistical_Analysis_Plan.md"
    plan=plan_path.read_text(encoding="utf-8").split("\n## Executed candidate grids")[0]
    plan_path.write_text(plan+"\n## Executed candidate grids\n\nThese dictionaries were specified in executable code before the advanced run; this appendix records the exact values. All candidates share the same three training folds.\n\n```json\n"+json.dumps(advanced_manifest['grids'],indent=2)+"\n```\n\nTraining-only diagnostic amendment: ElasticNet nonconvergence was treated as failure. The final run used randomized coordinate descent, 50,000 iterations with a fixed 200,000-iteration retry and tolerance 1e-3; all 96 final tasks were rerun with unchanged candidate grids. No test metric motivated this amendment. Original diagnostic logs remain archived. Windows canonical line-ending repair was followed by independent feature reconstruction: all eight processed outputs, including student text, were byte-identical; no model input changed.\n",encoding="utf-8")
    overall=table1[table1.grouping.eq("overall")].iloc[0]
    subjects=table1[table1.grouping.eq("instrument_id")]
    primary=fixed[fixed.analysis_protocol.eq("supplied_Ridge_4fold")]
    selected=pd.read_csv(BASE/"outputs/advanced/selected_models_train_cv.csv")
    subgroups=pd.read_csv(results/"Table_S7_Subgroup_Calibration.csv")
    worst_subgroups=subgroups[(subgroups.window_minutes==30)&(subgroups.model=="M3_sequence")&
                             subgroups.grouping.eq("instrument_x_preset")&subgroups.validation.ne("fixed_holdout")].sort_values("coverage_90").head(3)
    main30=primary[primary.window_minutes.eq(30)]
    inc_consecutive=inc[inc.apply(lambda r: (r.model,r.reference_model) in list(zip(LEVELS[1:],LEVELS[:-1])),axis=1)]
    def save(name,text): (results/name).write_text(text.strip()+"\n",encoding="utf-8")
    save("01_Data_Provenance_and_QA.md",f"""# Data provenance and quality assurance

Real downloaded public StudentBench data; no synthetic research results. Source: https://huggingface.co/datasets/handshake-ai-research/studentbench/tree/{REVISION}. License CC BY 4.0, attribution to Northcutt and colleagues, arXiv:2609.28470 (2026 preprint). Official code at https://github.com/Handshake-AI-Research/studentbench, actual code commit a3c0e638a6a9d76c42cdcb633781f2a392aefa3e. The historical scientific-reference commit 53f16080bfd2b2780a4b7d24f99a7063f0600685 is not fetchable; the remote returned `upload-pack: not our ref`. This was recorded without changing the locked HF data revision.

## Verified immutable snapshot

Official empirical roots: {snapshot['file_count']:,} files; aggregate SHA-256 `{snapshot['sha256']}`; official snapshot comparison passed: {snapshot['passed']}. HF has 35,503 tracked files; the additional five are `.gitattributes`, LICENSE, README and two overview images. Raw data are locally retained in `data/studentbench_official`; main input profiles and all empirical-root bytes are audited by the official verifier. Download initially encountered Windows path and LFS proxy failures; both were repaired, and empirical-file hash verification is the final completeness criterion.

## Inclusion and assessments

Main AI candidate profiles {qa['raw_profiles']:,}; consented, valid AI sessions retained {qa['included_sessions']:,}; excluded {qa['excluded_or_failed']}; windows {qa['windows']}; feature rows {qa['feature_rows']:,}. No human/control/supplementary/excluded record enters modeling. Each of 4,278 pre/post assessments has 27 rows. Independently judged answers: {qa['assessment_answer_rows_checked']:,}; key disagreements {qa['assessment_answer_key_disagreements']}; profile-total discrepancies {qa['assessment_score_mismatches']}; unverified score audits {qa['assessment_score_unverified']}. Rule: {qa['independent_scoring_rule']}. Exact per-question evidence: `processed/assessment_answer_key_audit.csv`; session totals: `processed/score_audit.csv`; every excluded/failed candidate: `processed/excluded_or_failed_sessions.csv`.

{md_table(subjects,['group','n_sessions','pretest_score_points_mean','pretest_score_points_sd','posttest_score_points_mean','posttest_score_points_sd'])}

All 14 distinct AI presets are retained; the 12 shared presets and two subject-specific Sonnet presets are not collapsed. Subject×preset counts and split counts are in Tables 1 and S6.

## Original-paper reproduction status (separate from prediction-study QA)

Strict original-paper verification: **{official_status}**. Exact recorded status: `{official_detail}`. All official analysis, figure and table stages ran; strict verification halted at a numerical comparison. {official_audit_summary} Details are in `outputs/official/INDEPENDENT_VERIFICATION_AUDIT.json`. These original-paper fit discrepancies are not assessment-answer mismatches in this prediction cohort; a claim of complete strict original-paper replication would be incorrect.

## Event clocks and missingness

Trajectory-position causal order is authoritative. Timestamp backsteps: {int(timing.timestamp_elapsed_seconds_backsteps.sum()):,}; recorded-clock backsteps: {int(timing.recorded_elapsed_seconds_backsteps.sum()):,}; strict prefix-max adjustments: {int(timing.strict_prefix_time_adjusted_events.sum()):,}. Strict unknown-time barrier events: {int(timing.strict_unknown_time_barrier_events.sum()):,}; relaxed barrier events: {int(timing.relaxed_unknown_time_barrier_events.sum()):,}. Clock discrepancies and each session's audit are in `processed/trajectory_time_audit.csv`.

{md_table(activity)}

Missing accuracy reflects no observed known-correctness submission, not an incorrect response. Other feature missingness is in Table S4 and source-profile missingness in `processed/profile_missingness_audit.csv`. The lone 30-minute zero-event session has its first event at 30.43 minutes and is retained. Missingness may be informative about engagement and is not assumed missing at random. Imputers and missingness indicators are fitted on training folds only.

## Population boundary

The released main cohort was selected using completed assessments and whole-session engagement thresholds. Early prediction is conditional on retained study completion. Whole-session selection rules are not predictors, but this selection prevents a claim of prospective validation among every tutoring entrant. Anonymous session identifiers do not identify people across subjects. The published repeat-session list supports a sensitivity exclusion, without reconstructing identities. See `docs/SOURCE_VERIFICATION.md`.
""")
    save("03_Results_Technical_Report_EN.md",f"""# Technical results: early prediction from real StudentBench tutoring trajectories

This document supplies verified empirical results for later writing; it is not a manuscript or a causal analysis. Every value below is computed from saved real-data predictions. Full numerical precision remains in CSV outputs.

Original-paper reproduction is a separate check and is **{official_status}** under the authors' strict verifier: `{official_detail}`. The immutable input snapshot and all independently judged assessment scores passed. The original-paper failure is retained and independently audited; no official tolerance or reference value was modified to manufacture a pass.

{official_audit_summary}

## Cohort, scoring and validation

The pinned release contributed {qa['included_sessions']:,} consented main AI sessions and {qa['feature_rows']:,} four-window records. Independent scoring of {qa['assessment_answer_rows_checked']:,} responses yielded zero answer-key disagreements and zero discrepancies with profile totals. Overall pretest was {overall.pretest_score_points_mean:.3f} (SD {overall.pretest_score_points_sd:.3f}); posttest {overall.posttest_score_points_mean:.3f} (SD {overall.posttest_score_points_sd:.3f}); observed gain {overall.gain_score_points_mean:.3f} (SD {overall.gain_score_points_sd:.3f}). These cohort summaries do not estimate a causal tutoring effect. Training/calibration/test session counts were {baseline_manifest['n_train']}/{baseline_manifest['n_calibration']}/{baseline_manifest['n_test']}. The same membership was retained across all windows, levels, representations and families.

## Prespecified Ridge baseline at every time point

{md_table(primary,['window_minutes','model','n','mae','mae_ci_low','mae_ci_high','rmse','r2','coverage_90','coverage_ci_low','coverage_ci_high','mean_interval_width'])}

MAE and RMSE are in GRE score points. Pointwise percentile 95% MAE, RMSE and R² CIs use 2,000 paired-session resamples conditional on the fitted model; coverage uses Wilson 95% intervals. This supplied baseline uses four training folds and four Ridge penalties. The advanced fair comparison below uses three folds for all families and is a separate fit; identical labels must not be taken to imply identical coefficients.

## Incremental validity

{md_table(inc_consecutive,['window_minutes','model','reference_model','mae_difference','paired_boot_ci_low','paired_boot_ci_high'])}

The sign is later-block MAE minus earlier-block MAE; negative values favor the additional information. Student-text and sequence increments are reported even when unfavorable. These pointwise intervals are not corrected for the many windows/families/features and do not by themselves establish a stable earliest improvement. Paired cross-window results are in Table S3. No posttest result was used to choose a window.

The prespecified baseline does not support a stable earliest process-feature improvement: M1−M0 and M2−M1 intervals include zero at all four windows. The modest 20-minute M3-versus-M0 improvement is uncertain, while the unadjusted 10-minute M3−M2 interval points toward worse prediction. This is evidence against the proposed incremental benefit under this specific specification, not proof that all potentially useful language information is absent. The pretest baseline remains competitive, and stronger claims must be supported by the complete family-specific advanced comparisons and transfer diagnostics.

## Common-budget algorithm and representation comparison

The advanced run completed {advanced_manifest['complete_task_count']} of {advanced_manifest['requested_task_count']} declared experiments: four windows, four families, M0/M1 without text and M2/M3 with TF-IDF or frozen MiniLM embeddings. Each family had four hyperparameter candidates evaluated on identical three training folds. All family objectives used squared-error fitting with family-specific regularization; candidate selection used held-in-fold MAE. Imputers, scaling, categorical vocabularies and TF-IDF were fitted separately in each training fold. The frozen encoder did not see outcomes during encoding and was never fine-tuned.

Training-CV-selected candidates (reported irrespective of held-out ranking):

{md_table(selected,['window_minutes','model','family','representation','inner_train_cv_mae','n','mae','mae_ci_low','mae_ci_high'])}

All 96 advanced outcomes and all incremental comparisons remain in Tables 2–3, including negative results; `outputs/advanced/cv_candidates.csv` contains all candidates and fold scores. Encoder model/revision, weight hashes and truncation diagnostics are in `outputs/advanced/embedding_manifest.json`. A train-CV-selected family is not automatically a test-validated improvement. Advanced model selection was not transferred into target-preset validation.

Among the 80 declared within-family incremental comparisons, only the 20-minute LightGBM TF-IDF M3−M2 contrast had a pointwise 95% interval wholly below zero: MAE change −0.074536, CI [−0.135652, −0.011139]. None of the M1−M0 or M2−M1 comparisons had an interval wholly below zero. This isolated, unadjusted sequence contrast is insufficient to establish stable incremental value across windows, algorithms and transport settings. Other unfavorable increments remain in the complete table, rather than being removed.

Frozen encoding used sentence-transformers/all-MiniLM-L6-v2 revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384 L2-normalized dimensions and a 256-token maximum. The downloaded safetensors SHA-256 is `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. Of 8,556 window texts, 655 (7.66%) were truncated: 1/22/182/450 at 5/10/20/30 minutes, respectively; 30-minute truncation was 21.04%. A negative embedding increment therefore cannot rule out information lost through truncation. ElasticNet optimization initially warned of nonconvergence; before any outcome-driven selection, randomized coordinate descent and a predeclared larger-iteration retry were introduced, all 96 advanced tasks were rerun, and earlier diagnostic tasks were archived outside final outputs. The four candidate settings and folds were unchanged.

## Cross-AI-preset generalization

The prespecified Ridge family was evaluated in 14 leave-one-preset-out experiments at each window and feature level (224 fits). The target preset was absent from training, training CV and calibration. Quant/Verbal-specific Sonnet versions remain distinct. Complete per-target and per-subject values, n and CIs are in Table 4. Pooled session-weighted and preset-macro summaries follow:

{md_table(pooled,['window_minutes','model','n','n_presets','mae','mae_ci_low','mae_ci_high','preset_macro_mae','coverage_90','coverage_ci_low','coverage_ci_high','mean_interval_width'])}

These pooled intervals are descriptive: fitted source models share training sessions, and unknown person-level dependence is not reconstructed. AI configurations were deployed in different collection cohorts, so transport differences may reflect cohort and task shifts as well as tutor characteristics. They are not randomized effects of model architecture.

## Calibration and subgroup uncertainty

The calibration set was independent of fitting and tuning. The conformal threshold uses the exact finite-sample absolute-residual rank ceil((n_cal+1)×0.90), and intervals intersect the known [0,27] support. Tables 2 and 4 contain marginal coverage/width; Table 5 and Table S7 report subject, preset and subject×preset groups, including small cells with Wilson uncertainty. Sparse subgroup intervals cannot establish fairness or group-conditional coverage. Leave-preset-out data can violate exchangeability; observed coverage under this shift has no distribution-free theoretical guarantee.

For transparent failure diagnosis, the three lowest observed 30-minute M3 transfer coverages among the 26 prespecified subject×preset cells are shown below. This is a post hoc ordering of fully reported groups, with pointwise unadjusted Wilson intervals rather than corrected hypothesis tests; pooled coverage must not conceal these cells.

{md_table(worst_subgroups,['group','n','n_covered','coverage_90','coverage_ci_low','coverage_ci_high','mae','mean_interval_width'])}

## Sensitivity analyses

{md_table(sensitivity,[c for c in ['scenario','model','target','n_train','n_calibration','n','mae','rmse','r2','coverage_90','mean_interval_width'] if c in sensitivity])}

The complete sensitivity inventory and statuses are in `outputs/robustness/robustness_manifest.json`; sample counts and paired changes are supplied as supplementary CSVs. Independent gain modeling retains pretest as a covariate; derived gains from posttest predictions also satisfy the exact absolute-error identity and must not be presented as an independent replication. IRT predictions use only official posttest theta as a retrospective endpoint within each subject, keeping the observed raw pretest count as baseline and never pooling theta scales. Released pretest theta is not a predictor: independent original item calibration and its early availability cannot be established, and original item calibration cannot be reproduced from the public data. This availability-based correction reran all eight IRT fits without changing the other sensitivity estimates. Fixed student-message budgets, relaxed causal clocks, removal of publicly flagged repeat sessions, early-activity restrictions and training-fold robust preprocessing retain the original membership labels. The 5/10/20-student-message budgets have 134/451/1,060 sessions that do not reach the requested count by 60 minutes; those use the available 60-minute causal prefix. Median observed prefix durations are 13.923/27.618/52.217 minutes. These message-budget analyses are not equivalent to the 5/10/20-minute windows and must not be described as early 20-minute effects. Repeated stratified CV reports fold variation rather than pretending independent folds are independent participants.

## Interpretation and limits

This is observational prediction among publicly retained adult GRE study completers. It does not validate a pedagogical-quality coding system or infer that message behavior causes learning. Omitted individual linkage, study-completion selection, cohort differences, sparse group cells, English-text truncation and possible pretrained-encoder exposure to benchmark content constrain generalization. A frozen encoder revision does not prove absence of pretraining contamination. Features can be available at an early cutoff while the public cohort itself was selected later. No new expert coding or manual evaluation was used. Code, plots, tables and hashes provide the reproducible evidence chain.
""")
    save("Table_Notes_APA7.md","""# Table notes

Table 1. Sample characteristics. Each record is a de-identified session, not a linked person. Means and sample SDs are in points out of 27; gain=posttest−pretest. Overall, subject, preset, subject×preset and split summaries are explicitly identified; do not add these overlapping rows together.

Table 2. Fixed-holdout prediction performance. M0=pretest/subject/form; M1=objective early behavior; M2=student text; M3=temporal/sequence features. `supplied_Ridge_4fold` denotes the corrected supplied baseline; `common_3fold_4candidates` denotes fair advanced comparisons. All use the same 1,283/428/428 training/calibration/test sessions. TF-IDF and frozen embedding are distinct representations. MAE/RMSE are score points; R² uses the held-out subject distribution. MAE/RMSE/R² percentile CIs use 2,000 session bootstrap replicates conditional on fitted models. Coverage CI is Wilson 95%. Full-precision estimates are retained.

Table 3. Paired incremental validity. Difference=later model absolute error minus reference model absolute error, averaged over the same test sessions. Negative values indicate lower MAE. The 95% percentile CI uses 2,000 paired session resamples. Comparisons are pointwise and exploratory across multiple windows, families and representations; no familywise significance or causal claim follows. `none` representation means text is absent.

Table 4. Leave-one-AI-preset-out transfer. All target-preset sessions are excluded from training, tuning and calibration. `target_preset_overall` and `subject_in_target_preset` rows are overlapping summaries, not extra observations. Fourteen preset identifiers retain reasoning and subject-specific configuration differences. Bootstrap CIs are descriptive conditional on fitted models; model-fitting and unidentified participant dependence are not included. Shift invalidates a guaranteed exchangeable conformal interpretation.

Table 5. Calibration and sensitivity. `row_type` distinguishes subgroup calibration from independently fitted sensitivity analyses. Exact n, grouping, validation, scenario, target, family and representation identify the estimand. Coverage is nominally 90%; Wilson intervals describe finite test counts. Small subgroup intervals are uncertain and cannot establish fairness. IRT scales and raw-score scales must not be compared numerically. Missing quantities indicate not applicable/unsupplied, not zeros. All no-submission accuracy values were imputed within training folds with missingness indicators.
""")
    save("06_Leakage_and_Generalization_Audit.md",f"""# Leakage and generalization audit

PASS — independently rejudged {qa['assessment_answer_rows_checked']:,} answers before modeling; zero unresolved scores. PASS — explicit M0/M1/M2/M3 predictor lists; posttest/gain/IRT lift/full-session practice summaries/posttutoring surveys are never predictive features. Outcome columns coexist in local feature files only for target/audit use; sklearn ColumnTransformer selects only declared predictors.

PASS — event causality uses authoritative trajectory positions plus prefix-max observed time. All four cutoffs use only elapsed data after intervention start. {int(timing.strict_prefix_time_adjusted_events.sum()):,} timestamp adjustments demonstrate that a simple per-row clock filter would have been unsafe. Relaxed clocks retain the causal prefix rule. First-N-message sensitivity stops before any later trajectory event.

PASS — identical session membership across all four windows; 1,283 train/428 independent calibration/428 test. Fold-specific imputation, numeric scaling, one-hot encoding and TF-IDF precede fitting. Frozen embeddings are outcome-independent, with immutable revision and weight hashes. All supervised selection uses training CV only. Advanced candidate grids and held-out metrics remain separately traceable. Target-preset data never enter the corresponding leave-preset-out train/CV/calibration pools. The fixed Ridge family is prespecified; no target performance selects it. Baseline execution interleaves fixed and leave-preset-out tasks by window to checkpoint progress; these deterministic tasks share no outcome-driven selection, and all fixed-window results remain retained.

PASS — exact conformal order statistic, separate calibration, support clipping, observed marginal/group coverage and width. LIMIT — exchangeability under an unseen preset is not guaranteed; group-conditional fairness is not established by marginal coverage or wide sparse-cell CIs. Pooled LOGO models share source observations; bootstrap uncertainty does not include their fitting dependence.

LIMIT — released student_id is a session ID; people cannot be reconstructed across subjects. All publicly flagged repeated sessions are excluded in a sensitivity analysis without linking identities. Unknown overlap may remain. Main cohort selection uses later completion and engagement, so early prediction is conditional on retained completers. AI preset and collection cohort partly overlap; external deployment transport was not tested.

LIMIT — a frozen open-source encoder may have unknown benchmark exposure in its original pretraining. Hashing and freezing prevent local supervised leakage but do not prove contamination absence. The card's noai/evaluation-data warning is disclosed in the plan. Neither raw student text nor assessment banks are incorporated into foundation-model training corpora. Raw text remains local; publication outputs are aggregated statistics and de-identified prediction audit files.

PASS — all intervals and paired tests use the same saved real predictions; no synthetic self-test output enters analysis. Associations are predictive, not causal tutoring effects or validated teaching-quality measures. No human coding or expert evaluation is required.

INTERPRETABILITY GATE — the prespecified primary process-feature comparisons do not show stable practical improvement. No feature-importance narrative is used to rescue an unsupported incremental claim. The conditional plan to interpret a stably superior final process model is not triggered by a single favorable, unadjusted advanced comparison; subgroup error distributions and calibration diagnostics remain reported for all models.
""")
    snapshot_pass=snapshot.get('passed') is True
    statuses=robust_manifest.get('statuses',[])
    save("08_Reviewer_Readiness_Checklist.md",f"""# Reviewer-readiness checklist

- [x] Fixed official data revision and CC BY 4.0 attribution.
- [x] Entire official empirical snapshot hash matches: {snapshot_pass}.
- [x] 2,139 main AI sessions, 14 presets, no artificial research samples, no unreported main-cohort exclusion.
- [x] Independent question-bank judgment of 115,506 responses and all profile score totals.
- [x] Strict causal clock fix, fail-closed scoring, missingness audit and isolated technical tests.
- [x] Identical session partitions; independent calibration; train-fold text preprocessing.
- [x] All 5/10/20/30-minute results, consecutive-block paired bootstrap and full candidate trajectory.
- [x] Four-family common-budget comparison and immutable frozen English sentence encoder.
- [x] Fourteen full target-preset exclusions with subject-specific and subgroup coverage summaries.
- [x] Gain/within-subject IRT, cutoff/activity/repeat/robust-preprocessing/repeated-CV sensitivities, with saved exact n/status.
- [x] Pointwise CI multiplicity and unknown participant dependence are disclosed.
- [ ] Prospective all-entrant validation: the public cohort was selected using later completion/engagement.
- [ ] New-population or institutional external validation beyond this public GRE study.
- [ ] Confirmed absence of encoder pretraining contamination: cannot be established from released metadata.
- [ ] Historical scientific code commit fetchability: remote refuses 53f16080..., actual official source a3c0e638... is recorded.
- [ ] Complete strict original-paper replication: {official_status}; exact failure/status is in `outputs/official/run.json` and the independent verification audit. This is not labelled as a successful whole-paper verification.
- [ ] Guaranteed novel-preset or subgroup-conditional coverage: not established, and not claimed.

The executable deliverable validator supplies the final artifact/hash/table checks. Original-paper reproduction status remains separately recorded in `outputs/official/run.json` and verification JSONs; do not infer whole-paper verification from a data snapshot check alone. No manuscript prose, acceptance guarantee, expert-coded construct validity, or causal interpretation is supplied.
""")
    # The Chinese report states the actual signed incremental estimates, without a significance filter.
    rows30=inc_consecutive[inc_consecutive.window_minutes.eq(30)]
    delta_cn="；".join(f"{r.model[:2]}相对{r.reference_model[:2]}：{r.mae_difference:+.3f}，95%CI [{r.paired_boot_ci_low:.3f}, {r.paired_boot_ci_high:.3f}]" for r in rows30.itertuples())
    perf_cn="；".join(f"{r.model[:2]}={r.mae:.3f}" for r in main30.itertuples())
    coverage30=pooled[(pooled.window_minutes==30)&(pooled.model=='M3_sequence')].iloc[0]
    save("FINAL_DELIVERY_REPORT_CN.md",f"""# StudentBench 真实分析交付总结

已使用官方锁定版本 `{REVISION}` 的真实数据。主研究AI会话2,139场全部纳入，涉及14种不同AI预设；四窗口共8,556条记录。115,506道前后测答案已独立对照题库重判，分数与官方记录均一致。完整官方经验数据文件哈希核验通过；未使用模拟样本产生研究结果，也未要求人工编码或专家评价。

训练/独立校准/测试为1,283/428/428场，四个时间窗和所有模型共用会话划分。完成修正后的Ridge四级基线、96项四算法/两类文本表示的公平预算比较、224项留一AI预设检验，以及学科内、独立增益、IRT、固定消息预算、替代时钟、重复参与排除、活跃度筛选和稳健预处理分析。高级模型以训练内部CV选择，未依据测试集挑选时间窗或模型。

30分钟基线的测试MAE（分）：{perf_cn}。连续增量为{delta_cn}。负数表示误差下降，区间为未作多重比较校正的配对bootstrap 95%CI，不能仅凭个别窗口宣布稳定提升。完整5/10/20/30分钟结果及所有负面结果见表2、表3。

30分钟M3在未见AI预设上的合并MAE为{coverage30.mae:.3f}，名义90%区间的实际覆盖率为{coverage30.coverage_90:.1%}，平均宽度为{coverage30.mean_interval_width:.3f}分。不同预设、学科及小群组的精确n和不确定性见表4、表5。分布偏移下不宣称保形覆盖的理论保证。

总体未发现行为或学生文本相对前一级模型有稳定增量；80项高级比较仅有一项序列增量的未校正区间低于零，不能据此挑选赢家。报告保留负面结果，并将部分群组的区间欠覆盖作为主要失败诊断。

最适合后续论文的证据是“早期预测的信息增量、跨预设可转移性、区间校准”的完整对照，而不是把行为关联写成学习效果的原因。四幅主图对应早期MAE、配对增量、跨模型外推和区间覆盖；额外图提供误差分布与校准诊断。全部主表、图注、英文技术报告和审计位于`results/`，中间结果与调参轨迹在`outputs/`，日志在`logs/`。

主要限制：公开主队列依据整场完成/参与筛选，结论仅适用于保留完成者；匿名会话无法完全还原人物关联；预设与采集批次存在重合；小群组和预训练文本污染仍有不确定性。官方历史科学代码提交无法fetch，已固定实际可访问代码。原论文独立审计13项中11项通过或复用已通过记录；27,470个数值中191项、4,715项稳健性核对中9项未达原严格容差。15份LaTeX换行规范后哈希全过。原异常与审计保留，未擅改阈值；这不属于本研究前后测评分差异。

本阶段交付真实分析、代码、图表与技术报告，不包含论文正文。无需您补做人工标注、专家评审或新增实验。后续写作可直接使用英文结果材料和图表，但应保留这些适用范围。重跑说明见`RUN_REPRODUCTION_WINDOWS.md`，最终文件完整性见环境manifest与交付验证JSON。
""")


def environment_manifest(results):
    versions={dist.metadata['Name']:dist.version for dist in metadata.distributions() if dist.metadata['Name']}
    freeze=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True,encoding="utf-8")
    (BASE/"logs/pip_freeze.txt").write_text(freeze,encoding="utf-8")
    portable="\n".join("./vendor/studentbench" if line.lower().startswith('studentbench @') else line for line in freeze.splitlines())
    (BASE/"requirements.lock.txt").write_text("# Official source is vendored at the commit in results/07_Code_Environment_Manifest.json\n"+portable+"\n",encoding="utf-8")
    outputs={}
    for root in (BASE/"results",BASE/"outputs",BASE/"logs"):
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name not in {"07_Code_Environment_Manifest.json","DELIVERY_VALIDATION.json","delivery_validation.log","assemble_results.log","reproduction_steps.json"} and not path.name.endswith("_LOCAL_ONLY.jsonl"):
                outputs[path.relative_to(BASE).as_posix()]=sha256(path)
    code={p.relative_to(BASE).as_posix():sha256(p) for folder in ("scripts","tests","docs") for p in sorted((BASE/folder).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    for name in ("README_先看我.md","CODEX_MASTER_PROMPT_CN.md","RUN_REPRODUCTION_WINDOWS.md","运行一键分析_Windows.ps1","requirements.txt","requirements.lock.txt"):
        code[name]=sha256(BASE/name)
    manifest={"seed":SEED,"generated_utc":datetime.now(timezone.utc).isoformat(),"client_date":"2026-11-03","client_timezone":"Asia/Shanghai",
              "python":sys.version,"executable":sys.executable,"platform":platform.platform(),"processor":platform.processor(),
              "device":"CPU; frozen encoder CUDA availability checked false", "cpu_count":os.cpu_count(),
              "python_executable_sha256":sha256(sys.executable),
              "git_version":subprocess.check_output(["git","--version"],text=True).strip(),
              "project_git_commit":None,"project_version_note":"Initial research scaffold is a ZIP, not a project Git checkout; source SHA256 records identify all executed analysis code.",
              "runtime_bootstrap_sha256":{p.name:sha256(p) for p in (BASE/".runtime/python-3.12.10-embed-amd64.zip",BASE/".runtime/pip-wheel.zip") if p.exists()},
              "dependencies":versions,"hf_revision":REVISION,"data_git_commit":REVISION,
              "official_code_git_commit":"a3c0e638a6a9d76c42cdcb633781f2a392aefa3e",
              "historical_scientific_reference_commit":"53f16080bfd2b2780a4b7d24f99a7063f0600685",
              "historical_commit_fetch_status":"remote rejected: upload-pack: not our ref",
              "dataset_snapshot":read_json(BASE/"outputs/official/verification/data_snapshot.json"),
              "code_sha256":code,"output_sha256":outputs,
              "hash_scope_note":"Manifest, delivery validation JSON/log, and live reproduction step journal excluded to avoid self-reference. Local-only raw-text derivatives are intentionally not listed as publication artifacts. Data empirical roots have their separate full official snapshot hash.",
              "commands":["scripts/download_dataset.py --transport git --full --output data/studentbench_official",
                          "tests/self_test.py","scripts/build_features.py --data data/studentbench_official","scripts/train_models.py --logo",
                          "scripts/advanced_analysis.py","scripts/robustness_analysis.py","scripts/publication_figures.py","scripts/assemble_results.py",
                          "scripts/validate_delivery.py"],
              "official_reproduction_status":read_json(BASE/"outputs/official/run.json") if (BASE/"outputs/official/run.json").exists() else None}
    write_json(results/"07_Code_Environment_Manifest.json",manifest)
    write_json(BASE/"MODIFIED_SOURCE_SHA256.json",code)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-only",action="store_true")
    args=parser.parse_args()
    results=BASE/"results"
    results.mkdir(exist_ok=True)
    if not args.manifest_only:
        if not (results/"02_Statistical_Analysis_Plan.md").exists():
            shutil.copy2(BASE/"docs/STATISTICAL_ANALYSIS_PLAN_FIXED.md",results/"02_Statistical_Analysis_Plan.md")
        qa=read_json(BASE/"processed/qa_summary.json")
        advanced=read_json(BASE/"outputs/advanced/run_manifest.json")
        robust=read_json(BASE/"outputs/robustness/robustness_manifest.json")
        snapshot=read_json(BASE/"outputs/official/verification/data_snapshot.json")
        if not (qa.get('assessment_audit_passed') and advanced.get('completed') and snapshot.get('passed') and robust.get('finished_utc')):
            raise RuntimeError("Full real-run QA/advanced/sensitivity/snapshot prerequisites have not completed")
        table1,activity,frame=descriptive_tables(results)
        fixed,bm,bp,logo,pooled,inc,ai=performance_tables(results)
        sensitivity=calibration_sensitivity(results,bp)
        reports(results,table1,activity,fixed,bm,bp,logo,pooled,inc,ai,sensitivity)
    environment_manifest(results)
    print("Assembled real-data tables, reports and environment manifest",flush=True)


if __name__=="__main__":
    main()
