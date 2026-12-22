#!/usr/bin/env python3
"""Package foldbank bundle and generate zero-OAuth self-contained Colab notebooks in dist/."""

from __future__ import annotations

import ast
import base64
import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = REPO_ROOT / "dist"
BUNDLE_PATH = DIST_DIR / "foldbank_colab_bundle.zip"


def build_bundle() -> bytes:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(REPO_ROOT.rglob("*")):
            if not p.is_file():
                continue
            if any(part in {".git", ".venv", "dist", "__pycache__", "results", "logs", "docs"} for part in p.parts):
                continue
            if p.name in {"colab_v2_status.md", "colab_launch_status.md"}:
                continue
            if p.suffix in {".safetensors", ".bin", ".pt", ".pth", ".pyc"}:
                continue
            zf.write(p, p.relative_to(REPO_ROOT))
    return BUNDLE_PATH.read_bytes()


def _make_notebook(title: str, description: str, bundle_b64: str, runner_cmd: list[str], out_zip: str) -> dict:
    chunks = [bundle_b64[i : i + 100] for i in range(0, len(bundle_b64), 100)]
    b64_expr = "(\n" + "\n".join(f"    {c!r}" for c in chunks) + "\n)"

    code = f"""import base64
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

from google.colab import files, runtime

BUNDLE_B64 = {b64_expr}
WORK = Path('/content/foldbank')
RESULTS_DIR = Path('/content/foldbank_work/results')
OUT_ZIP = Path('{out_zip}')
LOG_PATH = Path('/content/run.log')


def _stream_cmd(cmd_args, log_fh):
    env = {{**os.environ, 'PYTHONUNBUFFERED': '1'}}
    proc = subprocess.Popen(
        cmd_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end='', flush=True)
        log_fh.write(line)
        log_fh.flush()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd_args)


try:
    WORK.mkdir(parents=True, exist_ok=True)
    zip_path = Path('/content/foldbank_bundle.zip')
    zip_path.write_bytes(base64.b64decode(BUNDLE_B64))
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(WORK)

    with LOG_PATH.open('w', encoding='utf-8') as log_fh:
        _stream_cmd([sys.executable, '-m', 'pip', 'install', '-q', 'datasets', 'safetensors', 'transformers'], log_fh)
        _stream_cmd([sys.executable, *{runner_cmd!r}], log_fh)

    if RESULTS_DIR.exists():
        with zipfile.ZipFile(OUT_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            if LOG_PATH.exists():
                zf.write(LOG_PATH, 'run.log')
            for item in sorted(RESULTS_DIR.rglob('*')):
                if item.is_file():
                    zf.write(item, item.relative_to(RESULTS_DIR))
        print('Saved results archive:', OUT_ZIP, OUT_ZIP.stat().st_size, 'bytes', flush=True)
        try:
            files.download(str(OUT_ZIP))
            time.sleep(15)
        except Exception as dl_exc:
            print('Note: browser download skipped:', dl_exc, flush=True)
except Exception:
    print('=== NOTEBOOK_ERROR_START ===', flush=True)
    traceback.print_exc()
    print('=== NOTEBOOK_ERROR_END ===', flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        files.download(str(LOG_PATH))
        time.sleep(10)
    except Exception:
        pass
    time.sleep(5)
    raise
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    time.sleep(3)
    runtime.unassign()
"""
    ast.parse(code, filename=title)
    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n", "\n", f"{description}\n"]},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code.splitlines()],
            },
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> int:
    raw_zip = build_bundle()
    b64 = base64.b64encode(raw_zip).decode("ascii")

    nb_a = _make_notebook(
        title="FoldBank Track A (Zero-OAuth Self-Contained)",
        description="Streams live output into cell, runs Gate 2 20-step verification + full 15.7M WikiText-103 3-seed matrix with Random-Orthogonal null control, prints JSON receipt, downloads results zip, and unassigns GPU runtime.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_a.py",
            "--work-dir",
            "/content/foldbank_work",
            "--gate2-first",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_a_results.zip",
    )
    nb_b = _make_notebook(
        title="FoldBank Track B (Zero-OAuth Self-Contained)",
        description="Streams live output into cell, runs Qwen2.5-3B (bf16) + FoldBank on SHA-256-locked CMS Medicare rules, folds all arms to 0 extra parameters, scores via untouched verifier, prints JSON receipt, downloads results zip, and unassigns GPU runtime.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_b.py",
            "--work-dir",
            "/content/foldbank_work",
            "--sft-steps",
            "120",
            "--grpo-steps",
            "40",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_b_results.zip",
    )

    out_a = DIST_DIR / "track_a_selfcontained.ipynb"
    out_b = DIST_DIR / "track_b_selfcontained.ipynb"
    out_a.write_text(json.dumps(nb_a, indent=2), encoding="utf-8")
    out_b.write_text(json.dumps(nb_b, indent=2), encoding="utf-8")

    nb_a_v2 = _make_notebook(
        title="FoldBank Track A v2 (Closed-Gap Self-Contained)",
        description="Runs Track A v2 (8192 BPE, 80.1% params hooked across all 7 projections, newline sink + whitened Procrustes, warm-start & random-orthogonal placebo controls), saves track_a_v2_receipts.json, downloads results zip, and unassigns GPU runtime.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_a_v2.py",
            "--work-dir",
            "/content/foldbank_work",
            "--gate2-first",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_a_v2_results.zip",
    )
    nb_b_v2 = _make_notebook(
        title="FoldBank Track B v2 (Closed-Gap Self-Contained)",
        description="Runs Track B v2 on Qwen2.5-3B-Instruct bf16 (newline sink + whitened Procrustes + all 7 projections across layers 24..35 = 84 hooked modules), folds to 0 extra params, scores via untouched verifier, downloads results zip, and unassigns GPU runtime.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_b_v2.py",
            "--work-dir",
            "/content/foldbank_work",
            "--sft-steps",
            "120",
            "--grpo-steps",
            "40",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_b_v2_results.zip",
    )
    out_a_v2 = DIST_DIR / "track_a_v2_selfcontained.ipynb"
    out_b_v2 = DIST_DIR / "track_b_v2_selfcontained.ipynb"
    out_a_v2.write_text(json.dumps(nb_a_v2, indent=2), encoding="utf-8")
    out_b_v2.write_text(json.dumps(nb_b_v2, indent=2), encoding="utf-8")

    nb_a_v3 = _make_notebook(
        title="FoldBank Track A v3 (Gauge-Free Functional Circuit Compiler)",
        description="Runs Track A v3: MAXVAR-GCCA Lexical Rosetta ABI + Gauge-Free Attention-Pattern Compilation + RMSNorm-folded Oblique Ridge Cholesky across 4 distinct families (no single anchor), 1.0x native speed, 0 wrappers, M7 spectral floor & doc-mismatched placebo.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_a_v3.py",
            "--work-dir",
            "/content/foldbank_work",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_a_v3_results.zip",
    )
    out_a_v3 = DIST_DIR / "track_a_v3_selfcontained.ipynb"
    out_a_v3.write_text(json.dumps(nb_a_v3, indent=2), encoding="utf-8")

    nb_b_v3 = _make_notebook(
        title="FoldBank Track B v3 (AlphaEdit / Plato's Imprint Null-Space Clinical Compiler)",
        description="Runs Track B v3: Pre-flight zero-shot MedMCQA donor headroom gate, multi-layer whitened-Procrustes trajectory alignment, sequential Woodbury null-space W_down imprinting with Medicare strict-JSON null-space lock (0 gradients, 0 extra params), and untouched cms_verifier scoring.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_b_v3.py",
            "--work-dir",
            "/content/foldbank_work",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_b_v3_results.zip",
    )
    out_b_v3 = DIST_DIR / "track_b_v3_selfcontained.ipynb"
    out_b_v3.write_text(json.dumps(nb_b_v3, indent=2), encoding="utf-8")

    nb_a_v3_1 = _make_notebook(
        title="FoldBank Track A v3.1 (Unfrozen Norm-Bounded Functional Circuit Compiler)",
        description="Runs Track A v3.1: fixes requires_grad restoration bug after Q/K compile, adds Q/K weight-std bounds and SiLU/W_v conditioning, uses identical optimizer across all 6 arms (1.0x speed, 0 wrappers), 4 distinct donor families x 3 seeds.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_a_v3.py",
            "--work-dir",
            "/content/foldbank_work",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_a_v3_1_results.zip",
    )
    out_a_v3_1 = DIST_DIR / "track_a_v3_1_selfcontained.ipynb"
    out_a_v3_1.write_text(json.dumps(nb_a_v3_1, indent=2), encoding="utf-8")

    nb_b_v3_1 = _make_notebook(
        title="FoldBank Track B v3.1 (Cross-Family Null-Space Clinical Compiler + Held-Out Eval)",
        description="Runs Track B v3.1: ungated positive-headroom cross-family donors (Phi-4, Mistral-Nemo-12B, OpenBioLLM-8B, Hermes-3-8B, Qwen2.5-7B ref), batched left-padded inference, 50/50 held-out edit split, targeted layers 12..23 with strict JSON null-space lock, and 2-family sequential fusion (0 gradients, 0 extra params).",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_b_v3.py",
            "--work-dir",
            "/content/foldbank_work",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_b_v3_1_results.zip",
    )
    out_b_v3_1 = DIST_DIR / "track_b_v3_1_selfcontained.ipynb"
    out_b_v3_1.write_text(json.dumps(nb_b_v3_1, indent=2), encoding="utf-8")

    nb_b_v4 = _make_notebook(
        title="FoldBank Track B v4 (Whitened-Spectrum Plato's Imprint + Overdetermined Domain Compile)",
        description="Runs Track B v4 on A100: two-sided whitened-spectrum Procrustes (Phi-4 -> Qwen2.5-3B), scale-invariant Woodbury null-space imprinting (lam=2,5; beta=0.8), and overdetermined multi-token primal domain compile (o_proj + down_proj, rank=64) across 0%-overlap MedMCQA train/unseen/paraphrase/permuted splits plus cms_verifier scoring.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_b_v4.py",
            "--work-dir",
            "/content/foldbank_work",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_b_v4_results.zip",
    )
    out_b_v4 = DIST_DIR / "track_b_v4_selfcontained.ipynb"
    out_b_v4.write_text(json.dumps(nb_b_v4, indent=2), encoding="utf-8")

    nb_a_v3_2 = _make_notebook(
        title="FoldBank Track A v3.2 (Stage/Donor Ablations + Full Val Checkpoints + Stop-at-800)",
        description="Runs Track A v3.2 on A100: WikiText-103 validation split for milestone/crossing checks, Stage-1-only, Stage-2-only, 4-fam Stage 1+2, 3-fam Stage 1+2 (no SmolLM2), single-donor Stage 1+2 (Qwen2.5-0.5B), 2nd compile seed (43), standalone stop-at-800 wall-clock run, and explicit compile-time receipts.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_a_v3.py",
            "--work-dir",
            "/content/foldbank_work",
            "--ablate-stages",
            "--full-test-checkpoints",
            "--stop-at-step",
            "800",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_a_v3_2_results.zip",
    )
    out_a_v3_2 = DIST_DIR / "track_a_v3_2_selfcontained.ipynb"
    out_a_v3_2.write_text(json.dumps(nb_a_v3_2, indent=2), encoding="utf-8")

    nb_b_v4_1 = _make_notebook(
        title="FoldBank Track B v4.1 (Fixed-Format Baseline + Norm-Matched Placebo + McNemar/CI)",
        description="Runs Track B v4.1 on A100: untouched Qwen2.5-3B fixed-format chat baseline + greedy audit, norm-matched shuffled placebo matching arm2 Frobenius dW per layer, 50/50 half-edit holdout split, per-item MedMCQA predictions, and exact McNemar p-values + bootstrap 95% CIs.",
        bundle_b64=b64,
        runner_cmd=[
            "/content/foldbank/colab/run_track_b_v4.py",
            "--work-dir",
            "/content/foldbank_work",
            "--v4-1",
            "--no-mount",
            "--no-unassign",
        ],
        out_zip="/content/track_b_v4_1_results.zip",
    )
    out_b_v4_1 = DIST_DIR / "track_b_v4_1_selfcontained.ipynb"
    out_b_v4_1.write_text(json.dumps(nb_b_v4_1, indent=2), encoding="utf-8")

    print(f"Built {BUNDLE_PATH} ({len(raw_zip)} bytes)")
    print(f"Built {out_a} ({out_a.stat().st_size} bytes)")
    print(f"Built {out_b} ({out_b.stat().st_size} bytes)")
    print(f"Built {out_a_v2} ({out_a_v2.stat().st_size} bytes)")
    print(f"Built {out_b_v2} ({out_b_v2.stat().st_size} bytes)")
    print(f"Built {out_a_v3} ({out_a_v3.stat().st_size} bytes)")
    print(f"Built {out_b_v3} ({out_b_v3.stat().st_size} bytes)")
    print(f"Built {out_a_v3_1} ({out_a_v3_1.stat().st_size} bytes)")
    print(f"Built {out_b_v3_1} ({out_b_v3_1.stat().st_size} bytes)")
    print(f"Built {out_b_v4} ({out_b_v4.stat().st_size} bytes)")
    print(f"Built {out_a_v3_2} ({out_a_v3_2.stat().st_size} bytes)")
    print(f"Built {out_b_v4_1} ({out_b_v4_1.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
