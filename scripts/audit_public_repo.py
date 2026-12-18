#!/usr/bin/env python3
"""Pre-publish privacy, weight-exclusion, and donor-pinning audit for FoldBank."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_TOKENS = [
    "playbook_fit",
    "PLAYBOOK_FIT",
    "follow_log",
    "outreach/",
    "debrief/",
    "job-hunt",
    "SCOUT",
    "INTENT.md",
    "REPLIES.md",
    "180000",
    "160,000",
    "Kaiser",
    "BuildOps",
    "UiPath",
]

BINARY_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".html", ".toml", ".ipynb"}


def main() -> int:
    failures: list[str] = []

    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if ".git" in path.parts or ".venv" in path.parts or "dist" in path.parts:
            continue
        if path == Path(__file__).resolve():
            continue

        if path.suffix in BINARY_WEIGHT_SUFFIXES:
            failures.append(f"Binary weight artifact present in repo tree: {path.relative_to(REPO_ROOT)}")

        if path.suffix in TEXT_SUFFIXES:
            content = path.read_text(encoding="utf-8", errors="ignore")
            for tok in FORBIDDEN_TOKENS:
                if tok in content:
                    failures.append(f"Forbidden token {tok!r} found in {path.relative_to(REPO_ROOT)}")

    # Verify DONORS.md lists every donor referenced in results JSONs
    donors_md = (REPO_ROOT / "DONORS.md").read_text(encoding="utf-8")
    for res_file in sorted((REPO_ROOT / "results").glob("*.json")) if (REPO_ROOT / "results").exists() else []:
        raw = res_file.read_text(encoding="utf-8")
        data = json.loads(raw)
        if "summaries" in data:
            for s in data["summaries"]:
                for run in s.get("runs", []):
                    for d_name in run.get("donor_shares", {}):
                        if "/" in d_name and d_name not in donors_md:
                            failures.append(f"Donor {d_name} missing from DONORS.md")
        if "arms" in data:
            for arm in data["arms"]:
                for d_name in arm.get("donor_shares", {}):
                    if "/" in d_name and d_name not in donors_md:
                        failures.append(f"Donor {d_name} missing from DONORS.md")

    # Verify no forbidden files tracked by git
    tracked = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"], capture_output=True, text=True, check=False
    )
    if tracked.returncode == 0:
        for line in tracked.stdout.splitlines():
            if Path(line).suffix in BINARY_WEIGHT_SUFFIXES:
                failures.append(f"Binary weight tracked in git: {line}")

    if failures:
        for f in failures:
            print(f"[AUDIT FAIL] {f}", file=sys.stderr)
        return 1

    print("[audit_public_repo] PASS: 0 forbidden tokens, 0 binary weights, DONORS.md verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
