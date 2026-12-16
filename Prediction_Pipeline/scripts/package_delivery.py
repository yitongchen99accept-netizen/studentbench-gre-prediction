#!/usr/bin/env python3
"""Package verified aggregates, audits and code; keep local raw transcripts outside."""
from pathlib import Path
import json
import zipfile

BASE=Path(__file__).resolve().parents[1]


def main():
    validation=json.loads((BASE/"results/DELIVERY_VALIDATION.json").read_text(encoding="utf-8"))
    if validation.get("passed") is not True:
        raise RuntimeError("Cannot package an unverified delivery")
    dest=BASE.parent/"StudentBench_Real_Analysis_Delivery.zip"
    roots=[BASE/"results",BASE/"scripts",BASE/"tests",BASE/"docs",BASE/"outputs",BASE/"logs"]
    paths=[]
    for root in roots:
        for p in root.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix==".joblib" or p.name.endswith("_LOCAL_ONLY.jsonl"):
                continue
            if "advanced_pre_convergence_fix_tasks" in p.parts or "derived_features" in p.parts:
                continue
            paths.append(p)
    paths.extend(BASE/name for name in ("README_先看我.md","CODEX_MASTER_PROMPT_CN.md","RUN_REPRODUCTION_WINDOWS.md","运行一键分析_Windows.ps1","requirements.txt","requirements.lock.txt","MODIFIED_SOURCE_SHA256.json"))
    paths.extend(p for p in (BASE/"processed").iterdir() if p.is_file() and not p.name.endswith("_LOCAL_ONLY.jsonl"))
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(paths)):
            z.write(p,"StudentBench_Real_Analysis_Delivery/"+p.relative_to(BASE).as_posix())
    with zipfile.ZipFile(dest) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f"Invalid ZIP entry {bad}")
        print(json.dumps({"zip":str(dest),"entries":len(z.infolist()),"bytes":dest.stat().st_size,"crc_passed":True}))


if __name__=="__main__":
    main()
