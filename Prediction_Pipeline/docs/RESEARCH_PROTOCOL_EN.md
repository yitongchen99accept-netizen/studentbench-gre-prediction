# Preregisterable analysis specification (not a registered protocol)

**Working title.** How Early Can AI Tutors Predict Learning Outcomes? Uncertainty-Aware Learning Analytics Using Real-World Tutoring Trajectories.

**Study design.** Secondary analysis of the publicly released de-identified StudentBench main AI-tutoring cohort, using real assessment answers and time-stamped tutoring trajectories. No newly recruited human validators or hand-coded pedagogical categories. The objective is predictive validity and transportability, not a causal effect of behaviors.

**Data source.** Northcutt, Hasmani, Feng, Khangi, Plesner, and Mueller (2026), *StudentBench: AI and human tutoring yield equivalent GRE learning gains*, arXiv:2609.28470. Dataset CC BY 4.0, revision `304c8d63c726e72b60510bba3a44454fc0726721`. Analytic population must be verified against the main study's reference 2,139 AI sessions. Individuals cannot be linked reliably across separate section sessions by the released anonymous session IDs.

**Estimand / prediction target.** Predicted posttest correct-answer count out of 27 for a session, using only variables available no later than 5, 10, 20, or 30 minutes after assigned intervention begins. Pretest score is a fixed baseline covariate. The gain score and instrument-specific IRT estimates are sensitivity targets only, where validated.

**Baseline variables.** GRE section (`instrument_id`), assessment form order, and pretest total score. **Forbidden predictive variables:** posttest total and responses, posttutoring feedback, lift/gain, full-session practice summary and final correctness, any derived full-session counts, any events occurring after each cutoff.

**Process features.** Early cumulative nonblank tutor/student messages, message lengths and question punctuation, reply latency, actual practice submissions and correctness up to cutoff, concept transitions, student/tutor turn transitions, and within-window changes; a text-only variant adds train-fitted TF-IDF and frozen pretrained student-text embeddings. Distinct message count and event count are not substituted without explanation. Never infer real-world individual traits from chat content.

**Primary predictive comparisons.** M0 baseline, M1 M0 plus observable early activity, M2 M1 plus student text, M3 M2 plus sequence/dynamic features. Compare like-for-like model families with identical validation splits. Main metric: held-out MAE in posttest points, with RMSE and R² secondary. Report paired bootstrap 95% intervals for error differences and full per-window performance.

**Validation.** Identical session-level train/calibration/test partitions across the four time windows, nested tuning within training data only, independent calibration set, one final held-out test set. Leave-one-`ai_model_preset_id`-out stress tests must exclude the held-out preset from train, calibration and supervised feature selection. Report Quant/Verbal-specific and model-specific uncertainty.

**Uncertainty.** Split conformal prediction at nominal 90% (two-sided absolute residual) in independent calibration data. State finite-sample exchangeability conditions and test observed coverage and widths; novel AI presets can violate this assumption.

**Statistical interpretation.** Predictive associations are not effects of exposing students to different tutor behaviors. Data are from adult GRE tutoring, so generalization to K–12 or other contexts is not established. Confirm the dates and actual sample rather than extrapolating.

**Transparency.** Record HF revision, package versions, preprocessing parameters, exclusion reasons, complete metrics and source-level safeguards. Disclose uncertainty and missing data. Fail loudly on unresolved scoring disagreements.
