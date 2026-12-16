#!/usr/bin/env python3
"""Audit all official validators independently without rerunning analysis stages.

This script never changes approved targets, official source, or tolerances. Its
exit status describes whether the audit ran; official acceptance is recorded
separately and the original failed reproduce run.json is preserved byte for byte.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
from importlib.metadata import version
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def numeric_count(value):
    if isinstance(value, (int, float, bool)):
        return 1
    if isinstance(value, dict):
        return sum(numeric_count(v) for v in value.values())
    if isinstance(value, list):
        return sum(numeric_count(v) for v in value)
    return 0


def source_byte_audit(code):
    """Distinguish checkout CRLF conversion from any changed source content."""
    tree = subprocess.check_output(["git", "-C", str(code), "ls-tree", "-r", "-z", "HEAD"])
    rows = []
    def blob_hash(data):
        return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        info, raw_name = entry.split(b"\t", 1)
        mode, kind, approved = info.decode("ascii").split()
        if kind != "blob":
            continue
        name = raw_name.decode("utf-8")
        payload = (code / name).read_bytes()
        raw = blob_hash(payload)
        lf = blob_hash(payload.replace(b"\r\n", b"\n"))
        rows.append({"file": name, "HEAD_blob": approved, "raw_blob": raw,
                     "raw_equals_HEAD": raw == approved, "LF_normalized_equals_HEAD": lf == approved,
                     "CRLF_count": payload.count(b"\r\n")})
    return {"tracked_blobs": len(rows), "raw_identical": sum(r["raw_equals_HEAD"] for r in rows),
            "CRLF_only_differences": sum(not r["raw_equals_HEAD"] and r["LF_normalized_equals_HEAD"] for r in rows),
            "other_content_differences": sum(not r["raw_equals_HEAD"] and not r["LF_normalized_equals_HEAD"] for r in rows),
            "files": rows, "source_files_modified_by_audit": False}


def latex_byte_audit(code, output, backup_dir, canonicalize):
    expected = json.loads((code / "verification/expected_table_latex.json").read_text(encoding="utf-8"))
    rows = []
    for name, wanted in expected["tables"].items():
        path = output / "tables" / name
        before = path.read_bytes()
        before_sha = hashlib.sha256(before).hexdigest()
        normalized = before.replace(b"\r\n", b"\n")
        normalized_sha = hashlib.sha256(normalized).hexdigest()
        changed = False
        archive = backup_dir / name
        if canonicalize and before_sha != wanted and normalized_sha == wanted:
            backup_dir.mkdir(parents=True, exist_ok=True)
            if archive.exists() and archive.read_bytes() != before:
                raise ValueError(f"Canonicalization backup conflict: {name}")
            archive.write_bytes(before)
            path.write_bytes(normalized)
            changed = True
        rows.append({"file": name, "before_sha256": before_sha, "LF_normalized_sha256": normalized_sha,
                     "approved_sha256": wanted, "CRLF_count_before": before.count(b"\r\n"),
                     "only_CRLF_conversion_needed": before_sha != wanted and normalized_sha == wanted,
                     "canonicalized": changed, "after_sha256": digest(path),
                     "after_matches_approved": digest(path) == wanted,
                     "original_CRLF_backup_sha256": digest(archive) if archive.exists() else None,
                     "backup_relative_path": f"logs/official_generated_latex_crlf_originals/{name}" if archive.exists() else None})
    return {"tables": len(rows), "canonicalization_requested": canonicalize,
            "changed_files_this_run": sum(r["canonicalized"] for r in rows),
            "all_LF_normalized_hashes_match_approved": all(r["LF_normalized_sha256"] == r["approved_sha256"] for r in rows),
            "all_final_raw_hashes_match_approved": all(r["after_matches_approved"] for r in rows),
            "rule": "Write LF bytes only when the candidate normalized SHA256 already equals the unchanged approved SHA256; all original CRLF bytes are archived", "files": rows}


def scan_robustness(analysis, reference, output):
    """Continue through every official robustness target, preserving its rules."""
    expected = json.loads((reference / "robustness_expected.json").read_text(encoding="utf-8"))
    files = {"engagement": "engagement/results.json", "repeat": "sensitivity/exclude_repeat/results.json",
             "robustness": "engagement_robustness/results.json", "reviewer": "reviewer/results.json",
             "tutor": "tutor_dependence/results.json"}
    actual = {key: json.loads((analysis / path).read_text(encoding="utf-8")) for key, path in files.items()}
    checks, failures = [], []
    def compare(key, got, wanted):
        x, y = np.asarray(got, float), np.asarray(wanted, float)
        probability = key.endswith((":p_raw", ":p_holm276", ":p"))
        absolute = 1e-300 if probability else 2e-9
        shape_ok = x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        passed = bool(shape_ok and np.allclose(x, y, rtol=3e-7, atol=absolute))
        row = {"check": key, "passed": passed, "actual": got, "expected": wanted,
               "rtol": 3e-7, "atol": absolute,
               "maximum_absolute_difference": float(np.max(np.abs(x - y))) if shape_ok else None}
        checks.append(row)
        if not passed:
            failures.append(row)
    def rows_check(label, rows, targets):
        lookup = {row["record_id"]: row for row in rows}
        if len(lookup) != len(rows) or set(lookup) != {r["record_id"] for r in targets}:
            raise ValueError(f"Official robustness structure differs: {label}")
        for target in targets:
            for field, wanted in target.items():
                if field != "record_id":
                    compare(label + ":" + target["record_id"] + ":" + field, lookup[target["record_id"]][field], wanted)
    rows_check("engagement", actual["engagement"]["tests"], expected["engagement"])
    rows_check("repeat", actual["repeat"]["tests"], expected["repeat_excluded"])
    rows_check("diagnostics", actual["robustness"]["diagnostic_fits"], expected["diagnostics"])
    lookup = {r["record_id"]: r for r in actual["robustness"]["repeat_participation"]}
    for target in expected["repeat_diagnostics"]:
        for label in ("original", "exclude_repeat"):
            for field, wanted in target[label].items():
                compare("repeat_diagnostics:" + target["record_id"] + ":" + label + ":" + field,
                        lookup[target["record_id"]][label][field], wanted)
    for name, target in expected["reviewer"].items():
        got = actual["reviewer"]["results"][name]
        compare(name + ":n_decisive", got["n_decisive"], target["n_decisive"])
        for cluster, wanted in target["cluster_counts"].items():
            compare(name + ":" + cluster, got["cluster_counts"][cluster], wanted)
        for label in ("original", "sensitivity", "sensitivity_normal"):
            compare(name + ":" + label + ":leader_count", got[label]["leader_ahead_count_holm"], target[label]["leader_ahead_count_holm"])
            models = {r["model"]: r for r in got[label]["models"]}
            for model in target[label]["models"]:
                for field, wanted in model.items():
                    if field != "model":
                        compare(name + ":" + label + ":" + model["model"] + ":" + field, models[model["model"]][field], wanted)
    lookup = {r["section"]: r for r in actual["tutor"]["results"]}
    for target in expected["tutor_dependence"]:
        for field, wanted in target.items():
            if field != "section":
                compare("tutor:" + target["section"] + ":" + field, lookup[target["section"]][field], wanted)
    save_json(output / "ROBUSTNESS_COMPLETE_TARGET_SCAN.json", {"complete": True, "checks": checks})
    return {"complete": True, "checks": len(checks), "passed": len(checks) - len(failures),
            "failures": failures, "failed": len(failures),
            "maximum_absolute_difference": max((r["maximum_absolute_difference"] or 0.0) for r in checks),
            "rules": "Identical target traversal and np.allclose rtol=3e-7 / abs_tol=2e-9 (1e-300 for specified probability keys) as unmodified official verify_robustness.py"}


def scan_core(analysis, expected_path, output):
    """Continue after every mismatch while using the exact official leaf check."""
    from studentbench.core_verification import _has_number, _numeric_compare
    specs = [json.loads(line) for line in expected_path.read_text(encoding="utf-8").splitlines()]
    all_differences, all_failures, structures, summaries = [], [], [], []
    total_checked = total_expected = exact_matches = paired_missing = 0
    max_absolute = max_relative = None
    zero_reference_nonzero = 0

    for index, spec in enumerate(specs):
        relative = spec["output"]
        path = analysis / relative
        group = {"index": index, "output": relative, "type": spec["type"],
                 "atol": spec["atol"], "rtol": spec["rtol"],
                 "probability_rtol": spec.get("probability_rtol", 5e-7),
                 "expected_numeric": 0, "checked_numeric": 0, "nonzero_differences": 0,
                 "tolerance_failures": 0, "structural_failures": 0}

        def structure(location, reason, **extra):
            group["structural_failures"] += 1
            structures.append({"output": relative, "location": location, "reason": reason, **extra})

        def leaf(actual, expected, location):
            nonlocal total_checked, exact_matches, max_absolute, max_relative, zero_reference_nonzero
            group["checked_numeric"] += 1
            total_checked += 1
            exception = None
            try:
                _numeric_compare(actual, expected, location, spec["atol"], spec["rtol"],
                                 spec.get("probability_rtol", 5e-7))
            except Exception as error:
                exception = f"{type(error).__name__}: {error}"
            finite = isinstance(actual, (int, float, bool)) and math.isfinite(float(actual))
            expected_finite = math.isfinite(float(expected))
            absolute = abs(float(actual) - float(expected)) if finite and expected_finite else None
            relative_error = absolute / abs(float(expected)) if absolute is not None and expected != 0 else None
            probability = any(re.search(r"(?:^|_)(?:p|pvalue|pvalues)(?:_|$)", part)
                              for part in location.split("/"))
            record = {"output": relative, "location": location,
                      "actual": actual if finite else None,
                      "expected": expected if expected_finite else None,
                      "absolute_difference": absolute, "relative_difference": relative_error,
                      "official_tolerance_passed": exception is None,
                      "effective_atol": 0.0 if probability else spec["atol"],
                      "effective_rtol": max(spec["rtol"], spec.get("probability_rtol", 5e-7)) if probability else spec["rtol"]}
            if absolute == 0:
                exact_matches += 1
            elif absolute is not None:
                group["nonzero_differences"] += 1
                all_differences.append(record)
            if absolute is not None and (max_absolute is None or absolute > max_absolute["absolute_difference"]):
                max_absolute = record
            if relative_error is not None and (max_relative is None or relative_error > max_relative["relative_difference"]):
                max_relative = record
            if absolute and expected == 0:
                zero_reference_nonzero += 1
            if exception:
                record = {**record, "exception": exception}
                group["tolerance_failures"] += 1
                all_failures.append(record)

        def descend(actual, expected, location):
            if isinstance(expected, dict):
                if not isinstance(actual, dict):
                    structure(location, "Expected an object")
                    return
                for key, value in expected.items():
                    if not _has_number(value):
                        continue
                    if key not in actual:
                        structure(f"{location}/{key}", "Missing numeric output field")
                    else:
                        descend(actual[key], value, f"{location}/{key}")
            elif isinstance(expected, list):
                if not _has_number(expected):
                    return
                if not isinstance(actual, list):
                    structure(location, "Expected a list")
                    return
                if len(actual) != len(expected):
                    structure(location, "List length differs", actual_length=len(actual), expected_length=len(expected))
                for row, (got, wanted) in enumerate(zip(actual, expected)):
                    descend(got, wanted, f"{location}/{row}")
            elif isinstance(expected, (int, float, bool)):
                leaf(actual, expected, location)

        try:
            group["actual_sha256"] = digest(path)
            if spec["type"] == "table":
                wanted = pd.DataFrame(spec["expected"]).set_index(spec["keys"]).sort_index()
                got = pd.read_csv(path).set_index(spec["keys"]).sort_index()
                if not got.index.equals(wanted.index):
                    structure(relative, "Table index/coverage differs", actual_rows=len(got), expected_rows=len(wanted))
                for column in spec["columns"]:
                    expected_values = wanted[column].to_numpy(float)
                    group["expected_numeric"] += int(np.isfinite(expected_values).sum())
                    if column not in got:
                        structure(f"{relative}/{column}", "Missing table column")
                        continue
                    actual_values = got.reindex(wanted.index)[column].to_numpy(float)
                    if not np.array_equal(np.isnan(actual_values), np.isnan(expected_values)):
                        structure(f"{relative}/{column}", "Table numeric missingness differs")
                    paired_missing += int((np.isnan(actual_values) & np.isnan(expected_values)).sum())
                    for row in np.flatnonzero(np.isfinite(expected_values)):
                        leaf(float(actual_values[row]), float(expected_values[row]), f"{relative}/{row}/{column}")
            else:
                expected = spec["expected"]
                group["expected_numeric"] = numeric_count(expected)
                actual = ([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                          if spec["type"] == "jsonl" else json.loads(path.read_text(encoding="utf-8")))
                descend(actual, expected, relative)
        except Exception as error:
            structure(relative, "Scan could not read/align group", exception=f"{type(error).__name__}: {error}")
        total_expected += group["expected_numeric"]
        group["official_tolerance_passed"] = not (group["tolerance_failures"] or group["structural_failures"])
        summaries.append(group)
        print(f"[core scan] {relative}: {group['checked_numeric']} numeric; "
              f"{group['tolerance_failures']} beyond official tolerance; {group['structural_failures']} structural failures", flush=True)

    # Every nonzero discrepancy is retained, including those within tolerance.
    save_json(output / "CORE_NUMERICAL_DIFFERENCES.json", all_differences)
    save_json(output / "CORE_TOLERANCE_FAILURES.json", all_failures)
    save_json(output / "CORE_STRUCTURAL_FAILURES.json", structures)
    return {"complete_scan": True, "groups": len(specs), "expected_numeric_leaves": total_expected,
            "numeric_leaves_checked": total_checked, "bitwise_equal_numeric_values": exact_matches,
            "paired_missing_table_cells": paired_missing, "nonzero_numeric_differences": len(all_differences),
            "beyond_official_tolerance": len(all_failures), "structural_failures": len(structures),
            "groups_passing_official_tolerance": sum(g["official_tolerance_passed"] for g in summaries),
            "groups_failing_official_tolerance": sum(not g["official_tolerance_passed"] for g in summaries),
            "all_expected_numeric_leaves_checked": total_expected == total_checked,
            "maximum_absolute_difference": max_absolute, "maximum_finite_relative_difference": max_relative,
            "zero_reference_with_nonzero_actual": zero_reference_nonzero,
            "groups": summaries, "tolerance_failures": all_failures,
            "all_nonzero_differences_file": "outputs/official/verification/independent_audit/CORE_NUMERICAL_DIFFERENCES.json",
            "expectations_sha256": digest(expected_path),
            "comparison_method": "Unmodified official _numeric_compare invoked for every expected numeric leaf; no tolerance adjustment"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-code", default="vendor/studentbench")
    parser.add_argument("--official-output", default="outputs/official")
    parser.add_argument("--data", default="data/studentbench_official")
    parser.add_argument("--log", default="logs/official_verification_audit.log")
    parser.add_argument("--include-rendered-bytes", action="store_true")
    parser.add_argument("--canonicalize-generated-latex", action="store_true", help="Authorized CRLF-only repair of generated paper.tex files, guarded by exact approved SHA256 equality")
    args = parser.parse_args()
    code, output, data = Path(args.official_code).resolve(), Path(args.official_output).resolve(), Path(args.data).resolve()
    sys.path.insert(0, str(code))
    analysis = output / "analysis"
    independent = output / "verification" / "independent_audit"
    independent.mkdir(parents=True, exist_ok=True)
    mpl_cache = Path(__file__).resolve().parents[1] / ".runtime" / "matplotlib_official_audit"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    original_run = output / "run.json"
    original_run_hash = digest(original_run)
    original_run_value = json.loads(original_run.read_text(encoding="utf-8"))
    started = datetime.now(timezone.utc).isoformat()
    statuses = []
    with Path(args.log).open("w", encoding="utf-8") as handle:
        tee = Tee(sys.stdout, handle)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            print("Independent official-verifier audit. Approved targets and official tolerances are unchanged.", flush=True)
            source_bytes = source_byte_audit(code)
            latex_bytes = latex_byte_audit(code, output, Path("logs/official_generated_latex_crlf_originals"), args.canonicalize_generated_latex)
            save_json(independent / "SOURCE_CHECKOUT_BYTE_AUDIT.json", source_bytes)
            save_json(independent / "GENERATED_LATEX_BYTE_AUDIT.json", latex_bytes)
            print(f"[source bytes] {source_bytes['CRLF_only_differences']} checkout CRLF-only differences; {source_bytes['other_content_differences']} other changes", flush=True)
            print(f"[generated latex] canonicalized {latex_bytes['changed_files_this_run']}; all exact approved hashes={latex_bytes['all_final_raw_hashes_match_approved']}", flush=True)
            snapshot = json.loads((output / "verification/data_snapshot.json").read_text(encoding="utf-8"))
            expected_snapshot = json.loads((code / "verification/data_snapshot.json").read_text(encoding="utf-8"))
            snapshot_pass = (snapshot.get("passed") is True and snapshot["sha256"] == expected_snapshot["sha256"]
                             and snapshot["file_count"] == expected_snapshot["file_count"])
            statuses.append({"validator": "data_snapshot", "status": "PASS_REUSED_OFFICIAL_RECEIPT" if snapshot_pass else "FAIL",
                             "receipt": snapshot, "note": "Existing completed official full-snapshot receipt reused to avoid redundant 35498-file hashing; original files remain untouched"})
            print(f"[data_snapshot] existing official receipt passed={snapshot_pass}", flush=True)

            calls = [
                ("prompts_and_subgroups", "studentbench.verification", "verify_prompts_and_subgroups", (analysis, independent / "prompts_and_subgroups")),
                ("core_strict", "studentbench.core_verification", "verify_core", (analysis, independent / "core")),
                ("primary_equivalence", "studentbench.core_verification", "verify_primary_equivalence", (analysis, independent / "primary_equivalence")),
                ("individual_equivalence", "studentbench.core_verification", "verify_individual_equivalence", (analysis, independent / "individual_equivalence")),
                ("robustness", "studentbench.verify_robustness", "run", (analysis, independent / "robustness")),
                ("complete_table_cells_and_latex", "studentbench.verify_tables", "run", (output / "tables", independent / "tables")),
                ("condition_interaction", "studentbench.condition_interaction", "verify", (analysis, independent / "condition_interaction")),
                ("scientific_figure_inputs", "studentbench.figure_verification", "verify_figures", (analysis, independent / "figures")),
                ("figure_artifact_manifest", "studentbench.figure_verification", "write_figure_manifest", (analysis, output / "figures")),
                ("repeat_main", "studentbench.verify_repeat_main", "run", (analysis, independent / "repeat_main")),
                ("study_summary", "studentbench.verify_study_summary", "run", (analysis, independent / "study_summary")),
                ("paper_prose_metrics", "studentbench.paper_results", "run", (analysis, independent / "paper_results", data)),
            ]
            if args.include_rendered_bytes:
                calls.append(("rendered_figure_bytes", "studentbench.figure_verification", "verify_rendered_figures", (output / "figures", independent / "figure_bytes")))
            for name, module_name, function_name, arguments in calls:
                print(f"[{name}] start", flush=True)
                before = time.monotonic()
                try:
                    result = getattr(importlib.import_module(module_name), function_name)(*arguments)
                    if isinstance(result, dict) and (result.get("passed") is False or result.get("status") == "FAIL"):
                        raise ValueError(f"Validator returned a failing result: {result}")
                    statuses.append({"validator": name, "status": "PASS", "seconds": time.monotonic() - before,
                                     "result": {"artifacts": len(result)} if isinstance(result, list) else result})
                    print(f"[{name}] PASS", flush=True)
                except Exception as error:
                    trace = traceback.format_exc()
                    statuses.append({"validator": name, "status": "FAIL", "seconds": time.monotonic() - before,
                                     "exception_type": type(error).__name__, "exception": str(error), "traceback": trace})
                    print(f"[{name}] FAIL: {type(error).__name__}: {error}", flush=True)
                    print(trace, flush=True)
            scan = scan_core(analysis, code / "verification/core_expected.jsonl", independent)
            robustness_scan = scan_robustness(analysis, code / "verification", independent)
            try:
                official_commit = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
            except Exception:
                official_commit = None
            failed = [s["validator"] for s in statuses if s["status"] == "FAIL"]
            run_unchanged = digest(original_run) == original_run_hash
            if not run_unchanged:
                raise RuntimeError("The original official run.json changed during the read-only audit")
            audit = {
                "audit_complete": True, "official_strict_verification_passed": not failed,
                "original_reproduction_complete": original_run_value.get("complete"),
                "original_failed_stage": original_run_value.get("failed_stage"),
                "original_error": original_run_value.get("error"), "original_run_json_unchanged": run_unchanged,
                "original_run_json_sha256": original_run_hash, "official_code_commit": official_commit,
                "data_snapshot_passed": snapshot_pass, "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "validator_count_including_reused_snapshot": len(statuses),
                "passed_or_receipt_reused": sum(s["status"].startswith("PASS") for s in statuses),
                "failed_validators": failed, "validators": statuses, "core_full_scan": scan,
                "robustness_full_scan": robustness_scan, "source_checkout_byte_audit": source_bytes,
                "generated_latex_byte_audit": latex_bytes,
                "rendered_byte_verification_requested": args.include_rendered_bytes,
                "code_sha256": digest(__file__),
                "environment": {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
                                "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib", "statsmodels", "Pillow", "fonttools")}},
                "interpretation": "Any strict validator failure remains a failure. Small optimized-parameter discrepancies can be consistent with floating-point or optimizer/platform differences, but their cause is not established by this comparison. No approved result or tolerance was edited.",
                "scope": "Execute official comparison routines independently; no full analysis or table-render stage rerun. Optional authorized generated-LaTeX CRLF-to-LF repair is guarded by exact unchanged approved hashes and archived originals. Official source/targets and numerical artifacts are not edited. Figure-input verification may recompute its own Figure 6 checks.",
            }
            save_json(output / "INDEPENDENT_VERIFICATION_AUDIT.json", audit)
            print(f"AUDIT COMPLETE: {len(statuses) - len(failed)}/{len(statuses)} validators passed/reused; failures={failed}", flush=True)
            print(f"FULL CORE SCAN: {scan['numeric_leaves_checked']} numbers; {scan['beyond_official_tolerance']} outside unchanged official tolerance", flush=True)
            print("Original reproduce run.json was preserved; audit completion is not a claim of strict reproduction acceptance.", flush=True)


if __name__ == "__main__":
    main()
