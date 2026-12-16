#!/usr/bin/env python3
"""Build pre-outcome early-window features from StudentBench causal trajectories.

Only uses PRETEST and timestamped during-intervention events. Profile fields
collected later (posttutoring survey, overall practice summaries, outcomes) are
NOT used as predictors. All posttest fields are targets / audit only.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path

WINDOWS = (5, 10, 20, 30)
MAIN_GLOB = "gre_*/ai_arm_*/task_id_*/student_data/student.json"
ALLOWED_BASELINE = (
    "student_id", "instrument_id", "ai_model_preset_id", "assessment_form_order",
    "pretest_score_points", "assessment_max_score_points",
    "assigned_intervention_started_elapsed_seconds", "assigned_intervention_ended_elapsed_seconds",
    "student_consented_to_research", "tutoring_arm",
)
FEATURES_BEHAVIOR = [
    "student_messages", "tutor_messages", "student_words", "tutor_words",
    "mean_student_words", "mean_tutor_words", "student_question_fraction",
    "tutor_question_fraction", "practice_shown", "answer_submissions",
    "distinct_practice_answered", "first_attempt_accuracy", "submission_accuracy",
    "tutor_latency_median_ms", "student_reply_delay_median_s", "interaction_events",
]
FEATURES_SEQUENCE = [
    "transition_student_to_tutor", "transition_tutor_to_student", "transition_student_to_student",
    "transition_tutor_to_tutor", "concept_switches", "correct_early", "correct_late",
    "practice_first_vs_second_half_change", "message_first_vs_second_half_change",
]

def numeric(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def is_true(value):
    if isinstance(value, bool):
        return value
    if value is None or str(value).strip().lower() in ("", "na", "nan", "none", "null"):
        return None
    value = str(value).strip().lower()
    if value in ("true", "1", "yes", "t"):
        return True
    if value in ("false", "0", "no", "f"):
        return False
    # An unrecognized label is missing, rather than evidence of an incorrect answer.
    return None

def safe_div(a, b):
    return a / b if b else None

def med(seq):
    return statistics.median(seq) if seq else None

def parse_records(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))

def event_available_time(row, timing_policy="strict"):
    """Strict: later of both observed clocks. Relaxed sensitivity: event clock only."""
    if timing_policy not in ("strict", "relaxed"):
        raise ValueError("timing_policy must be strict or relaxed")
    if timing_policy == "relaxed":
        return numeric(row.get("timestamp_elapsed_seconds"))
    observed = [numeric(row.get(k)) for k in ("timestamp_elapsed_seconds", "recorded_elapsed_seconds")]
    observed = [x for x in observed if x is not None]
    return max(observed) if observed else None

def causal_events(events, timing_policy="strict"):
    """Attach prefix-maximum availability in authoritative causal order.

    A later trajectory entry cannot enter a window before an earlier entry is
    available. An entry with no usable clock forms an unknown-time barrier; that
    entry and its causal successors are omitted in this conservative analysis.
    These rules apply to the relaxed sensitivity too; only its clock differs.
    """
    def position(e):
        x = numeric(e.get("trajectory_position"))
        if x is None or x < 0 or not x.is_integer():
            raise ValueError("Missing, negative or noninteger trajectory_position")
        return int(x)

    ordered = sorted(events, key=position)
    positions = [position(e) for e in ordered]
    if len(set(positions)) != len(positions):
        raise ValueError("Duplicate trajectory_position")
    latest = -math.inf
    unknown_time = False
    prepared = []
    for e in ordered:
        observed = event_available_time(e, timing_policy)
        if observed is None or observed < 0:
            unknown_time = True
        if unknown_time:
            prepared.append({**e, "_available_at": None})
        else:
            latest = max(latest, observed)
            prepared.append({**e, "_available_at": latest})
    return prepared

def timing_audit(events):
    """Full-session diagnostics are audit data, never early-window predictors."""
    ordered = sorted(events, key=lambda e: float(e["trajectory_position"]))
    summary = {"n_trajectory_events": len(ordered)}
    for clock in ("timestamp_elapsed_seconds", "recorded_elapsed_seconds"):
        values = [numeric(e.get(clock)) for e in ordered]
        known = [v for v in values if v is not None]
        summary[f"{clock}_missing"] = len(values) - len(known)
        summary[f"{clock}_negative"] = sum(v < 0 for v in known)
        summary[f"{clock}_backsteps"] = sum(b < a for a, b in zip(known[:-1], known[1:]))
        summary[f"{clock}_adjacent_ties"] = sum(b == a for a, b in zip(known[:-1], known[1:]))
    pairs = [(numeric(e.get("timestamp_elapsed_seconds")), numeric(e.get("recorded_elapsed_seconds"))) for e in ordered]
    deltas = [abs(a - b) for a, b in pairs if a is not None and b is not None]
    summary["two_clock_disagreements"] = sum(v > 0 for v in deltas)
    summary["max_clock_disagreement_s"] = max(deltas) if deltas else None
    for policy in ("strict", "relaxed"):
        prepared = causal_events(ordered, policy)
        summary[f"{policy}_unknown_time_barrier_events"] = sum(e["_available_at"] is None for e in prepared)
        summary[f"{policy}_prefix_time_adjusted_events"] = sum(
            e["_available_at"] is not None and e["_available_at"] != event_available_time(e, policy) for e in prepared)
    summary["event_type_counts_json"] = json.dumps(dict(collections.Counter(str(e.get("event_type", "")) for e in ordered)), sort_keys=True)
    answers = [e for e in ordered if e.get("event_type") == "practice_answer_submitted"]
    summary["practice_answers_unknown_correctness"] = sum(is_true(e.get("is_correct")) is None for e in answers)
    return summary

def compute_features(events, intervention_start: float, window_mins: int,
                     timing_policy="strict", message_limit=None, message_limit_actor="both"):
    """Compute an early window; optionally stop at the Nth nonempty message.

    message_limit counts nonempty messages from message_limit_actor (student or
    both). It is a budget within the specified maximum window. For message-budget
    analyses the half-window split uses the observed prefix duration.
    """
    if not math.isfinite(intervention_start) or intervention_start < 0 or window_mins <= 0:
        raise ValueError("Invalid intervention start or window")
    if message_limit is not None and (message_limit < 1 or int(message_limit) != message_limit):
        raise ValueError("message_limit must be a positive integer")
    if message_limit_actor not in ("student", "both"):
        raise ValueError("message_limit_actor must be student or both")
    cutoff = intervention_start + window_mins * 60.0
    selected = []
    n_messages = 0
    for e in causal_events(events, timing_policy):
        observed = e["_available_at"]
        if observed is not None and intervention_start <= observed <= cutoff:
            selected.append(e)
            counted_types = ("student_message",) if message_limit_actor == "student" else ("student_message", "ai_tutor_message")
            if e.get("event_type") in counted_types and str(e.get("content") or "").strip():
                n_messages += 1
                if message_limit is not None and n_messages >= message_limit:
                    break
    # Causal filtering above MUST precede content and correctness aggregation.
    stu, tut = [], []
    shown, answers, message_seq, all_concepts = set(), [], [], []
    tutor_latencies = []
    reply_delays = []
    last_tutor_time = None
    observed_duration = selected[-1]["_available_at"] - intervention_start if selected else 0.0
    half = intervention_start + (observed_duration / 2.0 if message_limit is not None else window_mins * 30.0)
    n_first = n_second = 0
    for e in selected:
        typ = str(e.get("event_type", ""))
        content = str(e.get("content") or "").strip()
        time = e["_available_at"]
        concept = str(e.get("concept_id") or "").strip()
        if concept:
            all_concepts.append(concept)
        if typ == "student_message" and content:
            stu.append(content)
            message_seq.append("student")
            if last_tutor_time is not None and time >= last_tutor_time:
                reply_delays.append(time - last_tutor_time)
            if time <= half:
                n_first += 1
            else:
                n_second += 1
        elif typ == "ai_tutor_message" and content:
            tut.append(content)
            message_seq.append("tutor")
            last_tutor_time = time
            latency = numeric(e.get("latency_ms"))
            if latency is not None and latency >= 0:
                tutor_latencies.append(latency)
        elif typ == "practice_problem_shown":
            pid = str(e.get("practice_problem_id") or "").strip()
            if pid:
                shown.add(pid)
        elif typ == "practice_answer_submitted":
            pid = str(e.get("practice_problem_id") or "").strip()
            if pid:
                answers.append((pid, is_true(e.get("is_correct")), time,
                                numeric(e.get("answer_attempt_number"))))
    stu_words = [len(t.split()) for t in stu]
    tut_words = [len(t.split()) for t in tut]
    attempt_first = {}
    for pid, correct, time, attempt_no in answers:
        if pid not in attempt_first:
            attempt_first[pid] = (correct, attempt_no)
    first_known = [x[0] for x in attempt_first.values() if x[0] is not None]
    known_submissions = [c for _, c, _, _ in answers if c is not None]
    early = [int(c) for _,c,t,_ in answers if c is not None and t <= half]
    late = [int(c) for _,c,t,_ in answers if c is not None and t > half]
    transitions = collections.Counter(zip(message_seq[:-1], message_seq[1:]))
    switches = sum(all_concepts[i] != all_concepts[i-1] for i in range(1, len(all_concepts)))
    student_text = "\n".join(stu)  # local model text only; not published in aggregated results
    result = {
        "observed_prefix_duration_s": observed_duration,
        "student_messages": len(stu), "tutor_messages": len(tut),
        "student_words": sum(stu_words), "tutor_words": sum(tut_words),
        "mean_student_words": safe_div(sum(stu_words), len(stu_words)),
        "mean_tutor_words": safe_div(sum(tut_words), len(tut_words)),
        "student_question_fraction": safe_div(sum("?" in s for s in stu), len(stu)),
        "tutor_question_fraction": safe_div(sum("?" in s for s in tut), len(tut)),
        "practice_shown": len(shown), "answer_submissions": len(answers),
        "distinct_practice_answered": len(attempt_first),
        "first_attempt_accuracy": safe_div(sum(first_known), len(first_known)),
        "submission_accuracy": safe_div(sum(known_submissions), len(known_submissions)),
        "tutor_latency_median_ms": med(tutor_latencies),
        "student_reply_delay_median_s": med(reply_delays),
        "interaction_events": len(selected),
        "transition_student_to_tutor": transitions[("student", "tutor")],
        "transition_tutor_to_student": transitions[("tutor", "student")],
        "transition_student_to_student": transitions[("student", "student")],
        "transition_tutor_to_tutor": transitions[("tutor", "tutor")],
        "concept_switches": switches,
        "correct_early": safe_div(sum(early), len(early)),
        "correct_late": safe_div(sum(late), len(late)),
        "practice_first_vs_second_half_change": (safe_div(sum(late), len(late)) - safe_div(sum(early), len(early))) if early and late else None,
        "message_first_vs_second_half_change": n_second - n_first,
    }
    return result, student_text

def grade_assessment_answer(answer, question):
    """Independent released-key check; no learned model or human judgments.

    NE compares exact rational numbers after removing grouping commas and
    normalizing the Unicode minus. MS/SE compare unordered complete selections;
    TC preserves blank order. No undocumented numeric tolerance is assumed.
    """
    submitted = str(answer or "").strip().upper()
    expected = str(question.get("correct_answer") or "").strip().upper()
    code = question.get("format_code")
    if not expected or code not in ("NE", "MS", "SE", "TC", "QC", "MCQ"):
        raise ValueError("Missing key or unsupported assessment format")
    if not submitted:
        return False
    if code == "NE":
        def rational(value):
            return Fraction(value.replace(",", "").replace("\u2212", "-").replace(" ", ""))
        target = rational(expected)
        try:
            return rational(submitted) == target
        except (ValueError, ZeroDivisionError):
            return False
    if code in ("MS", "SE"):
        return sorted(x.strip() for x in submitted.split(",")) == sorted(x.strip() for x in expected.split(","))
    if code == "TC":
        return [x.strip() for x in submitted.split("|")] == [x.strip() for x in expected.split("|")]
    return submitted == expected

def score_check(data, phase, maximum, question_bank=None, audit_records=None, student_id=None):
    """Independently verify all answers and sum the 27 released credits."""
    rows = parse_records(data / "student_data" / f"{phase}_responses.csv")
    if rows is None:
        return "missing_csv"
    known = [is_true(r.get("is_correct")) for r in rows]
    if len(rows) != maximum or any(x is None for x in known):
        return f"incomplete_or_nonstandard_rows:{len(rows)}"
    identifiers = [str(r.get("question_id") or "").strip() for r in rows]
    if not all(identifiers) or len(set(identifiers)) != len(identifiers):
        return "missing_or_duplicate_question_id"
    if question_bank is None:
        return "missing_question_bank"
    disagreements = 0
    for row, credited in zip(rows, known):
        qid = row["question_id"]
        if qid not in question_bank:
            return f"unknown_question_id:{qid}"
        skipped = is_true(row.get("skipped"))
        answer = str(row.get("student_answer") or "").strip()
        if skipped is None or skipped == bool(answer) or (skipped and credited):
            return "inconsistent_answer_skip_fields"
        try:
            recomputed = grade_assessment_answer(answer, question_bank[qid])
        except (ValueError, ZeroDivisionError):
            return f"unverified_answer_key:{qid}"
        disagrees = recomputed != credited
        disagreements += disagrees
        if audit_records is not None:
            audit_records.append({"student_id": student_id, "phase": phase, "question_id": qid,
                                  "format_code": question_bank[qid]["format_code"],
                                  "released_correct": int(credited), "independent_correct": int(recomputed),
                                  "answer_key_disagreement": disagrees})
    if disagreements:
        return f"independent_answer_key_disagreements:{disagreements}"
    return int(sum(known))

def run(root, output, windows=WINDOWS, timing_policy="strict", message_limit=None, message_limit_actor="both"):
    import pandas as pd
    base = Path(root) / "1_main_leaderboard_data"
    paths = sorted(base.glob(MAIN_GLOB))
    if not paths:
        raise RuntimeError(f"NO REAL STUDY PROFILES FOUND under {base}. Run scripts/download_dataset.py first. Do not substitute simulated data.")
    banks, bank_hashes = {}, {}
    for instrument, suffix in (("gre_quant", "quant"), ("gre_verbal", "verbal")):
        bank_path = Path(root) / f"question_bank_{suffix}.csv"
        bank_rows = parse_records(bank_path)
        if not bank_rows:
            raise RuntimeError(f"STOP: missing or empty assessment key {bank_path}")
        banks[instrument] = {r["question_id"]: r for r in bank_rows}
        if len(banks[instrument]) != len(bank_rows):
            raise RuntimeError(f"STOP: duplicate question IDs in {bank_path}")
        bank_hashes[bank_path.name] = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    nums, texts, qa, time_qa, missing_qa, answer_qa = [], [], [], [], [], []
    seen = set()
    failures = []
    for p in paths:
        folder = p.parent.parent
        try:
            profile = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failures.append({"file": str(p), "reason": f"unreadable_profile:{exc}"}); continue
        sid = profile.get("student_id")
        for field in ("student_id", "instrument_id", "ai_model_preset_id", "assessment_form_order",
                      "pretest_score_points", "posttest_score_points", "assessment_max_score_points",
                      "assigned_intervention_started_elapsed_seconds", "assigned_intervention_ended_elapsed_seconds"):
            value = profile.get(field)
            missing_qa.append({"file": str(p), "student_id": sid, "field": field,
                               "missing": value is None or str(value).strip().lower() in ("", "na", "nan", "none", "null")})
        if not sid or sid in seen:
            failures.append({"file": str(p), "reason": "missing_or_duplicate_session_id"}); continue
        seen.add(sid)
        if profile.get("tutoring_arm") != "ai" or not is_true(profile.get("student_consented_to_research")):
            failures.append({"file": str(p), "reason": "arm_or_consent_mismatch"}); continue
        start = numeric(profile.get("assigned_intervention_started_elapsed_seconds"))
        pre = numeric(profile.get("pretest_score_points"))
        post = numeric(profile.get("posttest_score_points"))
        maximum = numeric(profile.get("assessment_max_score_points"))
        if any(x is None for x in (start, pre, post, maximum)):
            failures.append({"file": str(p), "reason": "missing_start_or_score"}); continue
        if not 0 <= pre <= maximum or not 0 <= post <= maximum or start < 0:
            failures.append({"file": str(p), "reason": "out_of_range_score"}); continue
        if maximum != 27 or not pre.is_integer() or not post.is_integer():
            failures.append({"file": str(p), "reason": "nonstandard_assessment_scale_requires_investigation"}); continue
        instrument = profile.get("instrument_id")
        arm = profile.get("ai_model_preset_id")
        if instrument not in ("gre_quant", "gre_verbal") or not arm:
            failures.append({"file": str(p), "reason": "invalid_instrument_or_model"}); continue
        path = folder / "ai_tutoring_data" / "student_ai_tutor_interaction_trajectory.csv"
        events = parse_records(path)
        if events is None:
            failures.append({"file": str(path), "reason": "missing_trajectory"}); continue
        positions = [numeric(e.get("trajectory_position")) for e in events]
        if any(v is None or v < 0 or not v.is_integer() for v in positions) or len(set(positions)) != len(positions):
            failures.append({"file": str(path), "reason": "trajectory_missing_or_duplicate_causal_position"}); continue
        maxscore = int(maximum)
        precheck = score_check(folder, "pretest", maxscore, banks[instrument], answer_qa, sid)
        postcheck = score_check(folder, "posttest", maxscore, banks[instrument], answer_qa, sid)
        qa.append({"student_id": sid, "instrument_id": instrument, "ai_model_preset_id": arm,
                   "pretest_profile": pre, "posttest_profile": post,
                   "pretest_recomputed": precheck, "posttest_recomputed": postcheck,
                   "n_trajectory_events": len(events), "pre_post_equal": pre == post})
        time_qa.append({"student_id": sid, "instrument_id": instrument, "ai_model_preset_id": arm,
                        **timing_audit(events)})
        # Every assessment must be fully verified before any features are usable.
        if not isinstance(precheck, int) or not isinstance(postcheck, int) or precheck != pre or postcheck != post:
            continue
        for w in windows:
            feat, student_text = compute_features(events, start, w, timing_policy, message_limit, message_limit_actor)
            nums.append({"student_id": sid, "instrument_id": instrument,
                         "ai_model_preset_id": arm, "assessment_form_order": profile.get("assessment_form_order"),
                         "window_minutes": int(w), "pretest_score_points": pre,
                         "posttest_score_points": post, "max_score_points": maxscore,
                         "gain_score_points": post - pre, **feat})
            texts.append({"student_id": sid, "window_minutes": int(w), "student_text": student_text})
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(qa).to_csv(out / "score_audit.csv", index=False, encoding="utf-8")
    pd.DataFrame(time_qa).to_csv(out / "trajectory_time_audit.csv", index=False, encoding="utf-8")
    pd.DataFrame(answer_qa).to_csv(out / "assessment_answer_key_audit.csv", index=False, encoding="utf-8")
    pd.DataFrame(missing_qa).to_csv(out / "profile_missingness_audit.csv", index=False, encoding="utf-8")
    pd.DataFrame(failures, columns=["file", "reason"]).to_csv(out / "excluded_or_failed_sessions.csv", index=False, encoding="utf-8")
    mismatch = [r for r in qa if (isinstance(r["pretest_recomputed"], int) and r["pretest_recomputed"] != r["pretest_profile"])
                or (isinstance(r["posttest_recomputed"], int) and r["posttest_recomputed"] != r["posttest_profile"])]
    unverified = [r for r in qa if not isinstance(r["pretest_recomputed"], int) or not isinstance(r["posttest_recomputed"], int)]
    report = {"raw_profiles": len(paths), "included_sessions": len(qa), "excluded_or_failed": len(failures),
              "feature_rows": len(nums), "windows": list(windows), "assessment_score_mismatches": len(mismatch),
              "assessment_score_unverified": len(unverified),
              "assessment_answer_rows_checked": len(answer_qa),
              "assessment_answer_key_disagreements": sum(r["answer_key_disagreement"] for r in answer_qa),
              "assessment_audit_passed": bool(qa) and not mismatch and not unverified,
              "question_bank_sha256": bank_hashes,
              "independent_scoring_rule": "released key; exact rational NE; unordered MS/SE; ordered TC; exact single-choice labels; no assumed numeric tolerance",
              "main_expected_ai_sessions": 2139,
              "release_sha": "304c8d63c726e72b60510bba3a44454fc0726721",
              "timing_policy": timing_policy, "message_limit": message_limit, "message_limit_actor": message_limit_actor,
              "authoritative_time": "trajectory-position prefix maximum of max(event, recorded) clocks" if timing_policy == "strict" else "SENSITIVITY ONLY: trajectory-position prefix maximum of event clock",
              "leakage_protection": "explicit predictor whitelist; prefix-max causal availability; unknown-time barrier; no final practice aggregates",
              "raw_profile_directory": str(Path(root).resolve())}
    (out / "qa_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if mismatch or unverified:
        raise RuntimeError(f"STOP: {len(mismatch)} score discrepancies and {len(unverified)} unverified assessment sessions. Inspect score_audit.csv and official scoring rules. No usable feature files written.")
    if not qa:
        raise RuntimeError("STOP: zero valid sessions; inspect exclusions. Never generate fake results.")
    if len(qa) != len(paths):
        print("WARNING: some AI records failed QC. Reasons in excluded_or_failed_sessions.csv; disclose and investigate.")
    pd.DataFrame(nums).to_csv(out / "early_features.csv", index=False, encoding="utf-8")
    with (out / "early_student_text_LOCAL_ONLY.jsonl").open("w", encoding="utf-8") as fh:
        for row in texts:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/studentbench_raw")
    parser.add_argument("--output", default="processed")
    parser.add_argument("--windows", nargs="+", type=int, default=list(WINDOWS))
    parser.add_argument("--timing-policy", choices=["strict", "relaxed"], default="strict")
    parser.add_argument("--message-limit", type=int, default=None)
    parser.add_argument("--message-limit-actor", choices=["student", "both"], default="both")
    opt = parser.parse_args()
    run(opt.data, opt.output, opt.windows, opt.timing_policy, opt.message_limit, opt.message_limit_actor)
