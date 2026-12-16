#!/usr/bin/env python3
"""Synthetic unit/integration TEST ONLY. Creates no publication data."""
from pathlib import Path
import csv
import json
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_features import compute_features, grade_assessment_answer, is_true, run


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Rows must not be empty")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def safety_unit_tests():
    tiny_events = [
        {"trajectory_position":"1", "timestamp_elapsed_seconds":"101", "recorded_elapsed_seconds":"", "event_type":"student_message", "content":"please explain fractions"},
        {"trajectory_position":"2", "timestamp_elapsed_seconds":"102", "recorded_elapsed_seconds":"", "event_type":"ai_tutor_message", "content":"Sure, let us calculate a ratio", "latency_ms":"25"},
        {"trajectory_position":"3", "timestamp_elapsed_seconds":"401", "recorded_elapsed_seconds":"", "event_type":"practice_answer_submitted", "practice_problem_id":"p1", "is_correct":"True", "content":""},
        {"trajectory_position":"4", "timestamp_elapsed_seconds":"120", "recorded_elapsed_seconds":"1200", "event_type":"practice_answer_submitted", "practice_problem_id":"p2", "is_correct":"True", "content":""},
    ]
    early, text = compute_features(tiny_events, 100.0, 5)
    assert early["answer_submissions"] == 0, "Future answer leakage"
    assert early["student_messages"] == 1 and "explain" in text
    assert early["interaction_events"] == 2, "Availability-time cutoff broken"
    assert "posttest" not in early
    # A later causal position cannot enter merely because its timestamps go back.
    reordered = [
        {"trajectory_position": 3, "timestamp_elapsed_seconds": 120, "recorded_elapsed_seconds": 120,
         "event_type": "student_message", "content": "FUTURE_CAUSAL_CONTENT"},
        {"trajectory_position": 1, "timestamp_elapsed_seconds": 101, "recorded_elapsed_seconds": 101,
         "event_type": "student_message", "content": "already observed"},
        {"trajectory_position": 2, "timestamp_elapsed_seconds": 501, "recorded_elapsed_seconds": 501,
         "event_type": "ai_tutor_message", "content": "later tutor turn"},
    ]
    for policy in ("strict", "relaxed"):
        feat, text = compute_features(reordered, 100.0, 5, timing_policy=policy)
        assert feat["student_messages"] == 1 and feat["interaction_events"] == 1
        assert "FUTURE_CAUSAL_CONTENT" not in text, "Causal-order timestamp reversal leaked"
    # The sensitivity changes the clock, while retaining causal-order protection.
    delayed = [
        {"trajectory_position": 1, "timestamp_elapsed_seconds": 101, "recorded_elapsed_seconds": 101,
         "event_type": "student_message", "content": "observed"},
        {"trajectory_position": 2, "timestamp_elapsed_seconds": 120, "recorded_elapsed_seconds": 600,
         "event_type": "student_message", "content": "recorded later"},
    ]
    assert compute_features(delayed, 100.0, 5)[0]["student_messages"] == 1
    assert compute_features(delayed, 100.0, 5, timing_policy="relaxed")[0]["student_messages"] == 2
    unknown_clock = [dict(e) for e in reordered]
    unknown_clock[2]["timestamp_elapsed_seconds"] = ""
    unknown_clock[2]["recorded_elapsed_seconds"] = ""
    assert compute_features(unknown_clock, 100.0, 5)[0]["interaction_events"] == 1
    # Limit features at the causal Nth message, even if later events share its time.
    tied = [
        {"trajectory_position": 1, "timestamp_elapsed_seconds": 400, "recorded_elapsed_seconds": 400,
         "event_type": "student_message", "content": "boundary student"},
        {"trajectory_position": 2, "timestamp_elapsed_seconds": 400, "recorded_elapsed_seconds": 400,
         "event_type": "ai_tutor_message", "content": "boundary tutor"},
        {"trajectory_position": 3, "timestamp_elapsed_seconds": 400, "recorded_elapsed_seconds": 400,
         "event_type": "practice_answer_submitted", "practice_problem_id": "p1", "is_correct": "False"},
    ]
    all_tied, _ = compute_features(tied, 100.0, 5)
    first_two, _ = compute_features(tied, 100.0, 5, message_limit=2)
    assert all_tied["answer_submissions"] == 1 and all_tied["submission_accuracy"] == 0.0
    assert first_two["interaction_events"] == 2 and first_two["answer_submissions"] == 0
    assert first_two["submission_accuracy"] is None, "No answer is not an incorrect answer"
    assert is_true("unexpected_label") is None
    assert is_true("false") is False and is_true("True") is True
    assert grade_assessment_answer("10/6", {"format_code": "NE", "correct_answer": "5/3"})
    assert grade_assessment_answer("1,150", {"format_code": "NE", "correct_answer": "1150"})
    assert grade_assessment_answer("\u22124", {"format_code": "NE", "correct_answer": "-4"})
    assert grade_assessment_answer("C,A", {"format_code": "SE", "correct_answer": "A,C"})
    assert not grade_assessment_answer("A|B", {"format_code": "TC", "correct_answer": "B|A"})
    assert not grade_assessment_answer("1.6667", {"format_code": "NE", "correct_answer": "5/3"})
    print("PASS: cutoff, causal prefix, clock sensitivity, ties, missingness and message-budget tests")


def self_test():
    safety_unit_tests()
    # Keep disposable technical fixtures inside the writable workspace.
    with TemporaryDirectory(prefix=".studentbench_test_", dir=ROOT / "tests") as folder:
        temp = Path(folder)
        data = temp / "raw"
        for section in ("quant", "verbal"):
            save_csv(data / f"question_bank_{section}.csv",
                     [{"question_id": f"P{k+1}", "correct_answer": "A", "format_code": "MCQ"} for k in range(27)])
        rand = random.Random(18)
        for n in range(80):
            section = "gre_quant" if n % 2 == 0 else "gre_verbal"
            arm = ["model-a", "model-b", "model-c", "model-d"][n % 4]
            # Mix arms within sections as well.
            arm = ["model-a", "model-b", "model-c", "model-d"][((n//2)%4)]
            task = f"task_id_{n:04d}"
            student = data / "1_main_leaderboard_data" / section / f"ai_arm_{arm}" / task / "student_data"
            tutor = student.parent / "ai_tutoring_data"
            student.mkdir(parents=True, exist_ok=True)
            tutor.mkdir(parents=True, exist_ok=True)
            pre = rand.randrange(5, 20)
            post = min(27, max(0, pre + rand.randrange(-2, 7)))
            profile = {"student_id": f"{section}:main:{task}", "tutoring_arm":"ai", "student_consented_to_research": True,
                       "ai_model_preset_id": arm, "instrument_id":section, "assessment_form_order":"PQ" if n%3 else "QP",
                       "pretest_score_points":pre, "posttest_score_points":post, "assessment_max_score_points":27,
                       "assigned_intervention_started_elapsed_seconds":1000.0}
            (student / "student.json").write_text(json.dumps(profile), encoding="utf-8")
            for kind, score in [("pretest",pre),("posttest",post)]:
                save_csv(student / f"{kind}_responses.csv",
                         [{"question_id":f"P{k+1}", "is_correct": "True" if k<score else "False",
                           "student_answer": "A" if k<score else "B", "skipped": "False",
                           "presented_position": k+1} for k in range(27)])
            events = []
            for j in range(14):
                actor = "student_message" if j%2 else "ai_tutor_message"
                events.append({"trajectory_position":j+1,"timestamp_elapsed_seconds":1001+j*90,
                               "recorded_elapsed_seconds":"", "event_type":actor,
                               "actor":"student" if actor=="student_message" else "ai_tutor",
                               "content":("can you show steps for ratios numbers please i need help" if j%2 else "Try these steps to solve the calculation carefully"),
                               "concept_id":"c1" if j<7 else "c2", "practice_problem_id":"p1",
                               "is_correct":"", "latency_ms": "24" if j%2==0 else ""})
            events.append({"trajectory_position":15, "timestamp_elapsed_seconds":1010,
                           "recorded_elapsed_seconds":"", "event_type":"practice_answer_submitted", "actor":"student",
                           "content":"", "practice_problem_id":"p1", "is_correct":"True" if n%2 else "False", "answer_attempt_number":"1"})
            events.append({"trajectory_position":16, "timestamp_elapsed_seconds":1030,
                           "recorded_elapsed_seconds":"", "event_type":"practice_problem_shown", "actor":"system", "content":"",
                           "practice_problem_id":"p1", "is_correct":""})
            save_csv(tutor / "student_ai_tutor_interaction_trajectory.csv", events)
        run(data, temp / "processed")
        # Assessment audits must fail closed, not silently label unverified as zero mismatches.
        original = sorted(data.glob("1_main_leaderboard_data/gre_*/ai_arm_*/task_id_*/student_data/pretest_responses.csv"))[0]
        safety_raw = temp / "safety_raw"
        assessment = safety_raw / original.relative_to(data)
        shutil.copytree(original.parent.parent, assessment.parent.parent)
        for section in ("quant", "verbal"):
            shutil.copy2(data / f"question_bank_{section}.csv", safety_raw / f"question_bank_{section}.csv")
        original_bytes = assessment.read_bytes()
        scenarios = ("missing", "incomplete", "unknown_correctness", "mismatch", "duplicate_question")
        for scenario in scenarios:
            assessment.write_bytes(original_bytes)
            if scenario == "missing":
                assessment.unlink()
            else:
                with assessment.open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                if scenario == "incomplete":
                    rows = rows[:-1]
                elif scenario == "unknown_correctness":
                    rows[0]["is_correct"] = "unknown"
                elif scenario == "mismatch":
                    rows[0]["is_correct"] = "False" if is_true(rows[0]["is_correct"]) else "True"
                else:
                    rows[1]["question_id"] = rows[0]["question_id"]
                save_csv(assessment, rows)
            audit_out = temp / f"blocked_{scenario}"
            try:
                run(safety_raw, audit_out)
            except RuntimeError as error:
                assert "score discrepancies" in str(error)
            else:
                raise AssertionError(f"Assessment {scenario} was not blocked")
            audit = json.loads((audit_out / "qa_summary.json").read_text(encoding="utf-8"))
            assert audit["assessment_audit_passed"] is False
            assert not (audit_out / "early_features.csv").exists()
            assert not (audit_out / "early_student_text_LOCAL_ONLY.jsonl").exists()
        print("PASS: missing, incomplete, unknown, discrepant and duplicate assessment audits fail closed")
        # Integration: execute actual prediction machinery on mock data, never write it into deliverable.
        command = [sys.executable, str(ROOT / "scripts" / "train_models.py"),
                   "--processed", str(temp / "processed"), "--out", str(temp / "outputs"), "--allow-partial", "--logo"]
        subprocess.run(command, check=True, cwd=ROOT)
        assert (temp / "outputs" / "model_metrics.csv").exists()
        assert (temp / "outputs" / "paired_mae_comparisons.csv").exists()
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"),
                        "--output", str(temp / "outputs")], check=True, cwd=ROOT)
        assert (temp / "outputs" / "Figure_1_Early_Prediction_MAE.png").exists()
        print("PASS: synthetic end-to-end integration; all temporary outputs deleted")

if __name__ == "__main__":
    self_test()
