#!/usr/bin/env python3
"""Download pinned public StudentBench records required for this paper.

The minimal analysis download consists of original, unmodified official files; this
script does not synthesize or relabel study participants. Full mode downloads the
complete ~747-MB / ~35k-file release (official repository figure in Nov 2026).
"""
from __future__ import annotations
import argparse
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = "handshake-ai-research/studentbench"
REVISION = "304c8d63c726e72b60510bba3a44454fc0726721"
MAIN = "1_main_leaderboard_data/gre_*/ai_arm_*/task_id_*"
CORE = [
    f"{MAIN}/student_data/student.json",
    f"{MAIN}/student_data/pretest_responses.csv",
    f"{MAIN}/student_data/posttest_responses.csv",
    f"{MAIN}/ai_tutoring_data/student_ai_tutor_interaction_trajectory.csv",
    f"{MAIN}/ai_tutoring_data/student_practice_problem_attempts.csv",
    "field_dictionary.csv", "README.md", "LICENSE", "collection_metadata.json",
    "include_exclude_data_criteria.md", "studentbench_overall_parameters.json",
    "question_bank_*.csv",
]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="data/studentbench_raw")
    p.add_argument("--full", action="store_true", help="Download full original release for official reproduction")
    p.add_argument("--revision", default=REVISION, help="Default pins official v1 dataset")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--transport", choices=("snapshot", "git"), default="snapshot",
                   help="git downloads the complete immutable release in a batch; requires --full")
    args = p.parse_args()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {REPO} @ {args.revision}\nDownload directory: {out}\nMode: {'full' if args.full else 'analysis-only'}")
    if args.transport == "git":
        if not args.full:
            raise SystemExit("--transport git requires --full; no silent partial checkout")
        proxy = urllib.request.getproxies().get("https")
        git = ["git"] + (["-c", f"http.proxy={proxy}"] if proxy else [])
        url = f"https://huggingface.co/datasets/{REPO}"
        if not (out / ".git").is_dir():
            if out.exists() and any(out.iterdir()):
                raise SystemExit("Git destination must be empty or the previously downloaded official repository")
            subprocess.run([*git, "clone", "--no-checkout", "--depth", "1", url, str(out)], check=True)
            subprocess.run([*git, "-C", str(out), "config", "core.longpaths", "true"], check=True)
            subprocess.run([*git, "-C", str(out), "config", "core.autocrlf", "false"], check=True)
            actual = subprocess.check_output([*git, "-C", str(out), "rev-parse", "HEAD"], text=True).strip()
            if actual != args.revision:
                subprocess.run([*git, "-C", str(out), "fetch", "--depth", "1", "origin", args.revision], check=True)
            subprocess.run([*git, "-C", str(out), "checkout", "--detach", args.revision], check=True)
        actual = subprocess.check_output([*git, "-C", str(out), "rev-parse", "HEAD"], text=True).strip()
        if actual != args.revision:
            raise SystemExit(f"STOP: existing Git snapshot is {actual}; expected {args.revision}; no files overwritten")
        path = str(out)
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise SystemExit("Install dependencies first: python -m pip install -r requirements.txt") from e
        out.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(
            repo_id=REPO, repo_type="dataset", revision=args.revision,
            local_dir=str(out), allow_patterns=None if args.full else CORE,
            max_workers=args.max_workers,
        )
    profiles = list((out / "1_main_leaderboard_data").glob("gre_*/ai_arm_*/task_id_*/student_data/student.json"))
    manifest = {
        "download_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": REPO, "revision": args.revision,
        "mode": "full" if args.full else "analysis-only",
        "transport": args.transport,
        "directory": str(out), "ai_profile_count": len(profiles),
        "core_patterns": CORE if not args.full else None,
    }
    (out / "LOCAL_DOWNLOAD_PROVENANCE.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Finished. AI profiles currently accessible: {len(profiles)}. Data: {path}")
    if len(profiles) != 2139:
        print("WARNING: public main-cohort reference count is 2,139 AI sessions. Investigate download completeness and any changes; do not assume an analysis sample of 2,139.")

if __name__ == "__main__":
    main()
