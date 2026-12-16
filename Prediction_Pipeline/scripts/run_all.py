#!/usr/bin/env python3
"""A cross-platform launcher. All artifacts are real only after official data download."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1]

def call(*args):
    print("RUN:", " ".join(map(str,args)), flush=True)
    subprocess.run([sys.executable, *map(str,args)], cwd=BASE, check=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--full-source", action="store_true")
    p.add_argument("--logo", action="store_true", help="Run more expensive leave-one-AI-model-out tests")
    p.add_argument("--skip-figures", action="store_true")
    a = p.parse_args()
    if not a.skip_download:
        opt = ["--full"] if a.full_source else []
        call("scripts/download_dataset.py", *opt)
    call("scripts/build_features.py")
    opts = ["--logo"] if a.logo else []
    call("scripts/train_models.py", *opts)
    if not a.skip_figures:
        call("scripts/make_figures.py")

if __name__ == "__main__":
    main()
