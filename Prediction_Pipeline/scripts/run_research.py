#!/usr/bin/env python3
"""Complete prediction-study reproduction; original-paper verification remains separate."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-download",action="store_true",help="Existing pinned official raw files are still hash verified")
    p.add_argument("--skip-official-reproduction",action="store_true",help="Skip original-paper reproduction only; the official snapshot is always verified")
    a=p.parse_args()
    logs=BASE/"logs"
    logs.mkdir(exist_ok=True)
    results=BASE/"results"
    results.mkdir(exist_ok=True)
    validation_path=results/"DELIVERY_VALIDATION.json"
    validation_path.write_text(json.dumps({"passed":False,"status":"running","started_utc":datetime.now(timezone.utc).isoformat()}),encoding="utf-8")
    steps=[]
    env=os.environ.copy()
    env.update({"PYTHONUTF8":"1","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
                "MPLCONFIGDIR":str(BASE/".runtime/matplotlib")})
    def run(name,*arguments,required=True):
        command=[sys.executable,"-X","utf8","-u",*arguments]
        record={"name":name,"command":command,"started_utc":datetime.now(timezone.utc).isoformat()}
        print("RUN",name,flush=True)
        with (logs/(name+".log")).open("w",encoding="utf-8") as out:
            complete=subprocess.run(command,cwd=BASE,env=env,stdout=out,stderr=subprocess.STDOUT)
        record.update(returncode=complete.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
        steps.append(record)
        (logs/"reproduction_steps.json").write_text(json.dumps(steps,indent=2),encoding="utf-8")
        if complete.returncode and required:
            validation_path.write_text(json.dumps({"passed":False,"status":"failed","failed_step":name,"returncode":complete.returncode}),encoding="utf-8")
            raise SystemExit(f"STOP {name}: exit {complete.returncode}; inspect logs/{name}.log")
        return complete.returncode
    if not a.skip_download:
        run("download_pinned","scripts/download_dataset.py","--transport","git","--full","--output","data/studentbench_official")
    run("snapshot_verification","scripts/verify_official_snapshot.py")
    run("self_test_feature_qa","tests/self_test.py")
    run("feature_qa","scripts/build_features.py","--data","data/studentbench_official")
    run("baseline_models","scripts/train_models.py","--logo")
    run("prepare_frozen_encoder","scripts/prepare_frozen_encoder.py")
    run("advanced_analysis","scripts/advanced_analysis.py")
    run("robustness","scripts/robustness_analysis.py")
    if not a.skip_official_reproduction:
        code=run("official_reproduction","vendor/studentbench/reproduce.py","--data","data/studentbench_official","--output","outputs/official","--verify",required=False)
        if code:
            print("Original-paper strict verification did not fully pass; retain the exact error and continue the separate prediction-study audit.",flush=True)
            run("official_verification_audit","scripts/audit_official_verification.py","--canonicalize-generated-latex")
    run("publication_figures","scripts/publication_figures.py","--include-advanced")
    run("assemble_results","scripts/assemble_results.py")
    run("delivery_validation","scripts/validate_delivery.py")
    print("Complete. Prediction-study audit: results/DELIVERY_VALIDATION.json; original-paper status remains separate.",flush=True)


if __name__=="__main__":
    main()
