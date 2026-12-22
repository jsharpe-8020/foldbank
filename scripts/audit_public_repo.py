#!/usr/bin/env python3
"""Pre-publish privacy, weight-exclusion, and donor-pinning audit for FoldBank."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_TOKENS = (
    "playbook_fit",
    "follow_log",
    "outreach/",
    "debrief/",
    "job-hunt",
    "scout",
    "intent.md",
    "replies.md",
    "180000",
    "160,000",
    "kaiser",
    "buildops",
    "uipath",
)
# Match standalone 180000 without triggering on tqdm progress counters like "180000/1801350".
_STANDALONE_180K = re.compile(r"(?<!\d)180000(?!\d|/)")
REQUIRED_LOGS = (
    "logs/track_a_v3_2_run_log.txt",
    "logs/track_a_v3_1_run_log.txt",
    "logs/track_a_v3_run_log.txt",
    "logs/track_a_v2_run_log.txt",
    "logs/track_b_v4_1_run_log.txt",
    "logs/track_b_v4_run_log.txt",
    "logs/track_b_v3_1_run_log.txt",
    "logs/track_b_v3_run_log.txt",
    "logs/track_b_v2_run_log.txt",
)

FORBIDDEN_LOCAL_PREFIXES = ("debrief/", "dist/", "donor_bank/", "checkpoints/", "colab_v2_status")
FORBIDDEN_LOCAL_EXACT = {"claude.md", "colab_launch_status.md", "colab_v2_status.md"}
BINARY_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
SKIP_DIR_PARTS = {".git", ".venv", "__pycache__"}


def _git_lines(args: list[str]) -> list[str] | None:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _collect_public_files() -> tuple[list[Path], list[str]]:
    failures: list[str] = []
    tracked = _git_lines(["ls-files"])
    if tracked is None:
        files = [
            p
            for p in sorted(REPO_ROOT.rglob("*"))
            if p.is_file()
            and not (SKIP_DIR_PARTS & set(p.parts))
            and not any(p.relative_to(REPO_ROOT).as_posix().lower().startswith(pref) for pref in FORBIDDEN_LOCAL_PREFIXES)
            and p.relative_to(REPO_ROOT).as_posix().lower() not in FORBIDDEN_LOCAL_EXACT
        ]
        return files, failures

    ignored_tracked = _git_lines(["ls-files", "-c", "-i", "--exclude-standard"]) or []
    for rel in ignored_tracked:
        failures.append(f"Gitignored path is tracked in git: {rel}")

    untracked_unignored = _git_lines(["ls-files", "--others", "--exclude-standard"]) or []
    seen: set[Path] = set()
    files: list[Path] = []
    for rel in [*tracked, *untracked_unignored]:
        norm = rel.replace("\\", "/")
        low = norm.lower()
        if any(low.startswith(pref) for pref in FORBIDDEN_LOCAL_PREFIXES) or low in FORBIDDEN_LOCAL_EXACT:
            failures.append(f"Local-only path must stay gitignored: {norm}")
        path = REPO_ROOT / norm
        if path.is_file() and path not in seen:
            seen.add(path)
            files.append(path)
    return sorted(files), failures


def main() -> int:
    self_path = Path(__file__).resolve()
    files, failures = _collect_public_files()

    for path in files:
        if path.resolve() == self_path:
            continue
        rel_posix = path.relative_to(REPO_ROOT).as_posix()
        rel_low = rel_posix.lower()

        if path.suffix.lower() in BINARY_WEIGHT_SUFFIXES:
            failures.append(f"Binary weight artifact present in repo tree: {rel_posix}")

        for tok in FORBIDDEN_TOKENS:
            if tok in rel_low:
                failures.append(f"Forbidden token {tok!r} found in path {rel_posix}")

        raw = path.read_bytes()
        if b"\x00" in raw or rel_posix == ".gitignore":
            continue
        content_low = raw.decode("utf-8", errors="ignore").lower()
        for tok in FORBIDDEN_TOKENS:
            if tok == "180000":
                if _STANDALONE_180K.search(content_low):
                    failures.append(f"Forbidden token {tok!r} found in {rel_posix}")
            elif tok in content_low:
                failures.append(f"Forbidden token {tok!r} found in {rel_posix}")

    for log_rel in REQUIRED_LOGS:
        if (REPO_ROOT / "logs").is_dir() and not (REPO_ROOT / log_rel).is_file():
            failures.append(f"Missing required tracked log: {log_rel}")

    if (REPO_ROOT / "scripts" / "build_claims.py").is_file():
        chk_c = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_claims.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk_c.returncode != 0:
            failures.append(f"Claims drift check failed: {chk_c.stderr.strip() or chk_c.stdout.strip()}")

    if (REPO_ROOT / "scripts" / "build_report.py").is_file() and (REPO_ROOT / "docs" / "index.html").is_file():
        chk_r = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_report.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk_r.returncode != 0:
            failures.append(f"Report drift check failed: {chk_r.stderr.strip() or chk_r.stdout.strip()}")

    donors_md = (REPO_ROOT / "DONORS.md").read_text(encoding="utf-8")
    results_dir = REPO_ROOT / "results"
    if results_dir.exists():
        for res_file in sorted(results_dir.glob("*.json")):
            data = json.loads(res_file.read_text(encoding="utf-8"))
            for item in data.get("summaries", []):
                for run in item.get("runs", []):
                    for d_name in run.get("donor_shares", {}):
                        if "/" in d_name and d_name not in donors_md:
                            failures.append(f"Donor {d_name} missing from DONORS.md")
            for arm in data.get("arms", []):
                for d_name in arm.get("donor_shares", {}):
                    if "/" in d_name and d_name not in donors_md:
                        failures.append(f"Donor {d_name} missing from DONORS.md")

    if failures:
        for f in sorted(set(failures)):
            print(f"[AUDIT FAIL] {f}", file=sys.stderr)
        return 1

    print("[audit_public_repo] PASS: 0 forbidden tokens, 0 binary weights, DONORS.md verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
