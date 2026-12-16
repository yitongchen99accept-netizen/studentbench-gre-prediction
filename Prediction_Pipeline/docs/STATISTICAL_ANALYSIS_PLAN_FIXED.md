# Statistical analysis plan

The initial plan was fixed before inspecting held-out model performance on 3 November 2026 (Asia/Shanghai); late amendments are explicitly identified below. This is an executable, unregistered secondary-analysis plan, not a prospectively registered study.

## Population and endpoints

Use only consented AI sessions physically in `1_main_leaderboard_data/gre_*/ai_arm_*/task_id_*/student_data/student.json`, from Hugging Face revision `304c8d63c726e72b60510bba3a44454fc0726721`. Reference count 2,139 must be verified, not assumed. Human/control/supplementary/excluded records cannot enter the analysis. The public main cohort was selected using assessment completion and whole-session engagement; results therefore concern retained study completers, rather than every student starting tutoring. Anonymous identifiers denote sessions; no reconstructed personal identifiers are permitted.

Primary endpoint: official posttest correct-answer count (0–27), with pretest count, subject and test-form order always included as baseline predictors. Outcomes and all full-session/end-of-session fields are excluded from predictor lists. Independently audit all pre/post response scores before fitting; unresolved discrepancies or unverified scores stop the analysis. Secondary targets: score gain conditional on pretest and official posttest IRT theta within each subject, if present and validated. The IRT sensitivity retains raw observed pretest count as its baseline; released pretest theta is excluded from predictors because an independent original item-calibration cohort and early availability cannot be established. This conservative availability correction was made without selecting on model performance. IRT scales are not pooled across subjects, and original item calibration is not independently reproducible from the release.

## Features and information availability

Four windows: 5, 10, 20 and 30 minutes after `assigned_intervention_started_elapsed_seconds`. Sort events by authoritative `trajectory_position`; define strict availability as the running maximum of the maximum available event and recorded clocks. This prevents a causally later event with a backdated timestamp from entering an earlier information set. Unknown event times create a barrier in the primary analysis. Event clocks are relative seconds, not calendar dates. No answer correctness or text is aggregated before filtering.

M0: pretest, subject, form order. M1: M0 plus early objective message, word, practice-submission, accuracy, question and latency features. M2: M1 plus student-authored text. M3: M2 plus transition, concept-switch and first/second-half dynamics. No answer submissions implies missing accuracy, not zero accuracy. Numeric imputers include missingness indicators and fit only in training folds. Standardization, one-hot vocabularies and TF-IDF vocabularies likewise fit only in training folds. Tutor text is used only for explicitly declared objective counts; it is not encoded as student explanation.

Compare train-fold TF-IDF with a frozen English open-source sentence encoder, pinned to a downloaded model revision with hashes. No supervised tuning of the encoder and no foundation-model training. Report token-length truncation and representational limitations. The source card requests avoidance of training on evaluation data and labels the benchmark `noai`; this secondary-analysis use is a transparent interpretation permitting low-capacity predictors on a study-internal training subset, not an express exemption from the authors.

## Validation and tuning

Seed 20261103. A shared session partition approximates 60% training, 20% independent calibration and 20% final testing, stratified by subject×AI-preset where cells support splitting, otherwise by subject. All windows, feature sets, text representations and model families use identical session membership. Save membership explicitly. No calibration outcomes enter fitting or tuning. No test outcome selects a feature, hyperparameter, model family or time window.

First reproduce the supplied Ridge/TF-IDF baseline with four training folds and alphas 0.1, 1, 10 and 100. Extend with a common four-candidate, three-fold training-CV budget for Ridge, Elastic Net, LightGBM and CatBoost. The executable candidate dictionaries and all candidate fold scores are authoritative, saved in source code and tuning outputs. Compare nested feature blocks within the same family/representation. Training-CV MAE may identify a deployable model; all tested candidates' final metrics remain reported. Fixed-family Ridge is specified in advance for the full leave-one-preset-out analysis, avoiding target-preset involvement in model-family selection.

Primary metric MAE (GRE points); secondary RMSE and R². Point predictions for the primary endpoint are clipped to [0,27] consistently for calibration and evaluation. Use at least 2,000 paired session bootstrap samples for absolute-error changes M1−M0, M2−M1 and M3−M2, plus relevant comparisons against M0 and paired window changes. Negative MAE change indicates improvement. Report percentile 95% CIs. Bootstrap CIs describe finite-test sampling conditional on the fitted models; they do not include fitting uncertainty or recover unknown person-level dependence. Cross-window, feature, family and subgroup comparisons are numerous and exploratory; unadjusted intervals are not familywise significance guarantees, and no significance stars or selective positive reporting are allowed.

## Conformal intervals and transport

Split conformal intervals use independent calibration absolute residuals and exact rank k=ceil((n_cal+1)×0.90), the k-th order statistic, with an infinite threshold if k>n_cal. Intersect intervals with the known score support [0,27]. Report empirical marginal coverage, mean interval width, calibration n, threshold and Wilson 95% binomial CIs. Report subject, preset, and subject×preset groups with their exact n; small cells retain uncertainty rather than being silently dropped.

After the fixed holdout evaluation, leave out every `ai_model_preset_id`, including reasoning-preset differences, from source training, training CV, and calibration; test only on that held-out preset. Keep source-only train/calibration membership fixed across windows. Run all four Ridge feature blocks. Report pooled session-weighted and preset-macro summaries, subject-specific errors and coverage. Novel presets introduce distribution shift; conformal exchangeability and theoretical coverage are not guaranteed in these tests.

## Sensitivity and diagnosis

The separate `docs/ROBUSTNESS_PLAN.md` specifies subject-specific fits, gain/IRT targets, fixed first-N student-message budgets, relaxed timestamp availability with the same causal-order protection, removal of every publicly flagged repeat-participant session, early-activity restrictions, training-only winsorization/robust scaling, and repeated stratified CV. All changes are labelled sensitivity analyses. A message budget cannot see events after the Nth student message. Inspect latency and length extremes before deciding whether the preplanned robust transformation materially changes estimates. Interpret correlations and feature importance as predictive associations only.

Permutation importance is conditional: use it only for a training-selected model with stable practical improvement supported by held-out paired estimates; otherwise state that the condition was unmet. Always report subgroup error, error distributions and calibration diagnostics. No human coding, expert evaluation, new experiments or fabricated study records are required.

## Amendments and traceability

The initial supplied code is a scaffold. Pre-result corrections to causal timestamp handling, fail-closed score auditing, the conformal order statistic, and consecutive-block bootstrap comparisons are methodological fixes, not outcome-driven choices. Record any later modifications and their reasons in the QA report. Preserve source revision, raw-file hashes, independent scoring audit, inclusion flow, command logs, versions, code hashes and output hashes. Technical synthetic self-tests run only in disposable directories; their outputs are never research results.

## Late IRT availability amendment

After the initial IRT sensitivity results had been available, the audit could not establish independent original item calibration or actual early availability of released pretest theta. The IRT predictors were therefore corrected to retain the observed raw pretest count, with only official posttest theta as a retrospective endpoint. All eight affected fits were rerun; the other 70 sensitivity fits were unchanged. This was an availability-based correction rather than selection for favorable performance; initial diagnostic estimates were archived, not merged into final tables. Original IRT item calibration cannot be reproduced from the release.

## Executed candidate grids

These dictionaries were specified in executable code before the advanced run; this appendix records the exact values. All candidates share the same three training folds.

```json
{
  "Ridge": [
    {
      "alpha": 0.1
    },
    {
      "alpha": 1.0
    },
    {
      "alpha": 10.0
    },
    {
      "alpha": 100.0
    }
  ],
  "ElasticNet": [
    {
      "alpha": 0.01,
      "l1_ratio": 0.1
    },
    {
      "alpha": 0.01,
      "l1_ratio": 0.5
    },
    {
      "alpha": 0.1,
      "l1_ratio": 0.1
    },
    {
      "alpha": 0.1,
      "l1_ratio": 0.5
    }
  ],
  "LightGBM": [
    {
      "num_leaves": 7,
      "min_child_samples": 20
    },
    {
      "num_leaves": 7,
      "min_child_samples": 50
    },
    {
      "num_leaves": 15,
      "min_child_samples": 20
    },
    {
      "num_leaves": 15,
      "min_child_samples": 50
    }
  ],
  "CatBoost": [
    {
      "depth": 4,
      "l2_leaf_reg": 1.0
    },
    {
      "depth": 4,
      "l2_leaf_reg": 5.0
    },
    {
      "depth": 6,
      "l2_leaf_reg": 1.0
    },
    {
      "depth": 6,
      "l2_leaf_reg": 5.0
    }
  ]
}
```

Training-only diagnostic amendment: ElasticNet nonconvergence was treated as failure. The final run used randomized coordinate descent, 50,000 iterations with a fixed 200,000-iteration retry and tolerance 1e-3; all 96 final tasks were rerun with unchanged candidate grids. No test metric motivated this amendment. Original diagnostic logs remain archived. Windows canonical line-ending repair was followed by independent feature reconstruction: all eight processed outputs, including student text, were byte-identical; no model input changed.
