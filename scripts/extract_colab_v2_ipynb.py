#!/usr/bin/env python3
"""Extract FoldBank v2 receipts and stdout logs from a downloaded Colab .ipynb file."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_RESULTS_DIR = Path("/Users/johnsharpe/work/foldbank/results")
DEFAULT_DIST_DIR = Path("/Users/johnsharpe/work/foldbank/dist")
TQDM_LINE_RE = re.compile(r"^\s*\d+%\|")


def _find_latest_ipynb(track: str) -> Path:
    downloads = Path.home() / "Downloads"
    suffix = f"track_{track}" if ("_v3" in track or "_v4" in track) else f"track_{track}_v2"
    pattern = f"*{suffix}*.ipynb"
    matches = sorted(downloads.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No matching {pattern!r} file found in {downloads}")
    return matches[0]


def _collect_notebook_text(nb: dict) -> str:
    chunks: list[str] = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            if otype == "stream":
                text = out.get("text", "")
                chunks.append("".join(text) if isinstance(text, list) else str(text))
            elif otype == "error":
                tb = out.get("traceback", [])
                chunks.append("\n".join(tb) + "\n")
    return "".join(chunks)


def _strip_progress_lines(text: str) -> str:
    kept: list[str] = []
    for raw_line in text.splitlines():
        segment = raw_line.split("\r")[-1]
        if not segment.strip():
            continue
        if TQDM_LINE_RE.match(segment):
            continue
        kept.append(segment)
    return "\n".join(kept) + ("\n" if kept else "")


def _extract_between(text: str, start_marker: str, end_marker: str) -> str | None:
    s_idx = text.rfind(start_marker)
    if s_idx == -1:
        return None
    s_end = s_idx + len(start_marker)
    e_idx = text.find(end_marker, s_end)
    if e_idx == -1:
        return None
    return text[s_end:e_idx].strip()


def extract_ipynb(
    track: str,
    ipynb_path: Path,
    results_dir: Path,
    log_out: Path,
) -> dict:
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    full_text = _collect_notebook_text(nb)

    log_out.parent.mkdir(parents=True, exist_ok=True)
    log_out.write_text(_strip_progress_lines(full_text), encoding="utf-8")

    results_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[str] = []

    if track == "a":
        raw_json = _extract_between(
            full_text,
            "=== TRACK_A_V2_RECEIPT_JSON_START ===",
            "=== TRACK_A_V2_RECEIPT_JSON_END ===",
        )
        if raw_json is None:
            raise ValueError(f"Missing Track A v2 receipt markers in {ipynb_path}; log written to {log_out}")
        payload = json.loads(raw_json)
        if payload.get("version") != "v2" or not payload.get("summaries"):
            raise ValueError("Invalid Track A v2 receipt payload (missing version=='v2' or summaries)")
        out_path = results_dir / "track_a_v2_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))
    elif track == "b":
        raw_json = _extract_between(
            full_text,
            "=== TRACK_B_V2_RECEIPT_JSON_START ===",
            "=== TRACK_B_V2_RECEIPT_JSON_END ===",
        )
        if raw_json is None:
            raise ValueError(f"Missing Track B v2 receipt markers in {ipynb_path}; log written to {log_out}")
        payload = json.loads(raw_json)
        if payload.get("version") != "v2" or not payload.get("arms"):
            raise ValueError("Invalid Track B v2 receipt payload (missing version=='v2' or arms)")
        out_path = results_dir / "track_b_v2_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))

        file_re = re.compile(
            r"=== TRACK_B_V2_FILE_START:([^\s=]+) ===\s*\n(.*?)\n=== TRACK_B_V2_FILE_END:\1 ===",
            re.DOTALL,
        )
        for m in file_re.finditer(full_text):
            fname = m.group(1)
            body = m.group(2)
            if "/" in fname or ".." in fname or "\\" in fname or "_v2" not in Path(fname).name:
                raise ValueError(f"Refusing unsafe or non-v2 filename in receipt stream: {fname!r}")
            fpath = results_dir / fname
            fpath.write_text(body + ("\n" if body and not body.endswith("\n") else ""), encoding="utf-8")
            written_files.append(str(fpath))
    elif track == "a_v3":
        raw_json = _extract_between(
            full_text,
            "=== TRACK_A_V3_RECEIPT_JSON_START ===",
            "=== TRACK_A_V3_RECEIPT_JSON_END ===",
        )
        if raw_json is None:
            raise ValueError(f"Missing Track A v3 receipt markers in {ipynb_path}; log written to {log_out}")
        payload = json.loads(raw_json)
        if payload.get("version") != "v3" or not payload.get("summaries"):
            raise ValueError("Invalid Track A v3 receipt payload")
        out_path = results_dir / "track_a_v3_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))
    elif track == "b_v3":
        raw_json = _extract_between(
            full_text,
            "=== TRACK_B_V3_RECEIPT_JSON_START ===",
            "=== TRACK_B_V3_RECEIPT_JSON_END ===",
        )
        if raw_json is None:
            raise ValueError(f"Missing Track B v3 receipt markers in {ipynb_path}; log written to {log_out}")
        payload = json.loads(raw_json)
        if payload.get("version") != "v3" or not payload.get("arms"):
            raise ValueError("Invalid Track B v3 receipt payload")
        out_path = results_dir / "track_b_v3_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))
    elif track == "a_v3_1":
        raw_json = _extract_between(
            full_text,
            "=== TRACK_A_V3_1_RECEIPT_JSON_START ===",
            "=== TRACK_A_V3_1_RECEIPT_JSON_END ===",
        )
        if raw_json is None:
            raise ValueError(f"Missing Track A v3.1 receipt markers in {ipynb_path}; log written to {log_out}")
        payload = json.loads(raw_json)
        if payload.get("version") != "v3.1" or not payload.get("summaries"):
            raise ValueError("Invalid Track A v3.1 receipt payload")
        out_path = results_dir / "track_a_v3_1_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))
    elif track == "b_v3_1":
        raw_json = _extract_between(
            full_text,
            "=== TRACK_B_V3_1_RECEIPT_JSON_START ===",
            "=== TRACK_B_V3_1_RECEIPT_JSON_END ===",
        )
        if raw_json is None:
            raise ValueError(f"Missing Track B v3.1 receipt markers in {ipynb_path}; log written to {log_out}")
        payload = json.loads(raw_json)
        if payload.get("version") != "v3.1" or not payload.get("arms"):
            raise ValueError("Invalid Track B v3.1 receipt payload")
        out_path = results_dir / "track_b_v3_1_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))
    elif track == "b_v4":
        raw_json = _extract_between(
            full_text,
            "=== TRACK_B_V4_RECEIPT_JSON_START ===",
            "=== TRACK_B_V4_RECEIPT_JSON_END ===",
        )
        if raw_json is None:
            raise ValueError(f"Missing Track B v4 receipt markers in {ipynb_path}; log written to {log_out}")
        payload = json.loads(raw_json)
        if payload.get("version") != "v4" or not payload.get("arms"):
            raise ValueError("Invalid Track B v4 receipt payload")
        out_path = results_dir / "track_b_v4_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))
    else:
        raise ValueError(f"Unsupported track {track!r}")

    return {
        "track": track,
        "ipynb": str(ipynb_path),
        "log": str(log_out),
        "written": written_files,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", choices=("a", "b", "a_v3", "b_v3", "a_v3_1", "b_v3_1", "b_v4"), required=True)
    ap.add_argument("--ipynb", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--log-out", type=Path, default=None)
    args = ap.parse_args()

    ipynb_path = args.ipynb or _find_latest_ipynb(args.track)
    log_name = f"track_{args.track}_run_log.txt" if ("_v3" in args.track or "_v4" in args.track) else f"track_{args.track}_v2_run_log.txt"
    log_out = args.log_out or (DEFAULT_DIST_DIR / log_name)
    summary = extract_ipynb(args.track, ipynb_path, args.results_dir, log_out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
