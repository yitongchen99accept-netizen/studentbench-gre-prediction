#!/usr/bin/env python3
"""Compare actual feature outputs before/after canonical Git newline restoration."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",default="processed")
    parser.add_argument("--canonical",default="processed_canonical_verification")
    parser.add_argument("--raw",default="data/studentbench_official")
    parser.add_argument("--report",default="logs/canonical_feature_equivalence.json")
    args=parser.parse_args()
    original,canonical,raw=Path(args.original),Path(args.canonical),Path(args.raw)
    revision=subprocess.check_output(["git","-C",str(raw),"rev-parse","HEAD"],text=True).strip()
    actual_hash=digest(raw/"collection_metadata.json")
    head_hash=hashlib.sha256(subprocess.check_output(["git","-C",str(raw),"show","HEAD:collection_metadata.json"])).hexdigest()
    expected_revision="304c8d63c726e72b60510bba3a44454fc0726721"
    records=[]
    for path in sorted(original.iterdir()):
        if not path.is_file() or path.suffix not in (".csv",".json",".jsonl"):
            continue
        other=canonical/path.name
        if not other.exists():
            records.append({"file":path.name,"semantic_equal":False,"reason":"canonical output missing"})
            continue
        first,second=digest(path),digest(other)
        equal=first==second
        semantic_equal=equal
        metadata_only_differences=[]
        reason="identical output bytes" if equal else ""
        if path.suffix==".csv" and not equal:
            left=pd.read_csv(path,dtype={"student_id":"string"})
            right=pd.read_csv(other,dtype={"student_id":"string"})
            try:
                pd.testing.assert_frame_equal(left,right,check_exact=True)
                semantic_equal=True
                reason="parsed CSV values, order and columns exactly equal"
            except AssertionError as error:
                semantic_equal=False
                reason=str(error)[:2000]
        elif path.suffix==".jsonl" and not equal:
            left=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            right=[json.loads(line) for line in other.read_text(encoding="utf-8").splitlines()]
            semantic_equal=left==right
            reason="parsed JSONL records and student text exactly equal" if semantic_equal else "JSONL record difference"
        elif path.suffix==".json" and not equal:
            left=json.loads(path.read_text(encoding="utf-8"))
            right=json.loads(other.read_text(encoding="utf-8"))
            metadata_only_differences=[key for key in ("question_bank_sha256",) if left.get(key)!=right.get(key)]
            for key in metadata_only_differences:
                left.pop(key,None)
                right.pop(key,None)
            semantic_equal=left==right
            reason="only recorded raw-byte provenance hashes differ" if semantic_equal and metadata_only_differences else "parsed JSON comparison"
        records.append({"file":path.name,"original_sha256":first,"canonical_sha256":second,
                        "byte_identical":equal,"semantic_equal":semantic_equal,
                        "metadata_only_differences":metadata_only_differences,"reason":reason})
    all_equal=bool(records) and all(row["semantic_equal"] for row in records)
    canonical_verified=actual_hash==head_hash and revision==expected_revision
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"raw_revision":revision,
            "locked_revision_equal":revision==expected_revision,"canonical_collection_metadata_sha256":actual_hash,
            "git_head_collection_metadata_sha256":head_hash,"canonical_metadata_byte_equal":actual_hash==head_hash,
            "original_directory":str(original),"canonical_directory":str(canonical),
            "all_outputs_semantically_equal":all_equal,
            "all_outputs_byte_identical":bool(records) and all(row.get("byte_identical",False) for row in records),
            "model_inputs_unchanged":all_equal and canonical_verified,
            "student_text_byte_identical":next((row.get("byte_identical",False) for row in records if row["file"]=="early_student_text_LOCAL_ONLY.jsonl"),False),
            "files":records,"analysis_inputs_overwritten":False,
            "interpretation":"Canonical Git LF/CRLF restoration is a raw-byte provenance correction; use this empirical equivalence result, not an assumption of unchanged texts."}
    dest=Path(args.report)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    note=f"""# Canonical raw-byte feature equivalence check

Git's Windows checkout had converted text line endings. The dataset was restored
from the same locked commit `{revision}` with newline conversion disabled.
Canonical `collection_metadata.json` matches Git HEAD bytes: {actual_hash==head_hash}.

The current feature builder was rerun independently into
`processed_canonical_verification`, without changing the original `processed`
directory used by the prediction analyses. All compared feature/text/assessment
and audit outputs are semantically identical: {all_equal}. All compared output
files are byte-identical: {report['all_outputs_byte_identical']}. In particular,
the student-text JSONL is byte-identical: {report['student_text_byte_identical']}.
Any raw-byte provenance hash differences are explicitly listed in the JSON report.

The canonical correction changes no fitted-model input when `model_inputs_unchanged`
is true. This conclusion follows from the completed rerun and exact comparisons.
Reproduce with `scripts/build_features.py --data data/studentbench_official --output
processed_canonical_verification`, then `scripts/verify_canonical_features.py`.
"""
    (dest.parent/"CANONICAL_FEATURE_EQUIVALENCE_README.md").write_text(note,encoding="utf-8")
    print(json.dumps({key:report[key] for key in ("all_outputs_semantically_equal","all_outputs_byte_identical","student_text_byte_identical","model_inputs_unchanged")},indent=2))
    if not report["model_inputs_unchanged"]:
        raise SystemExit("STOP: canonical feature equivalence not established; affected models require investigation")


if __name__=="__main__":
    main()
