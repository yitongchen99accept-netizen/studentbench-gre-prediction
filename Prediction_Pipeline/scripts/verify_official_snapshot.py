#!/usr/bin/env python3
"""Run the unmodified official hash verifier against the pinned empirical roots."""
from pathlib import Path
import argparse
import json
import sys

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"vendor/studentbench"))
from studentbench.snapshot import verify_data

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=str(BASE/"data/studentbench_official"))
    p.add_argument("--output",default=str(BASE/"outputs/official/verification"))
    a=p.parse_args()
    print(json.dumps(verify_data(a.data,a.output),indent=2))
