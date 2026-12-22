#!/usr/bin/env python3
"""Build or verify results/claims.json from verified FoldBank JSON receipts."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_CLAIMS = RESULTS_DIR / "claims.json"
VERIFIED_DATE = "2026-12-21"


def build_claims() -> dict[str, Any]:
    ta = json.loads((RESULTS_DIR / "track_a_v3_1_receipts.json").read_text(encoding="utf-8"))
    tb = json.loads((RESULTS_DIR / "track_b_v4_receipts.json").read_text(encoding="utf-8"))
    ta_by = {s["arm"]: s for s in ta["summaries"]}
    tb_by = {a["arm"]: a for a in tb["arms"]}

    s12 = ta_by["compiled_stage12_rosetta_attn"]
    scr = ta_by["scratch"]
    full = ta_by["compiled_real_full"]
    nosm = ta_by["compiled_real_no_smollm"]
    spec = ta_by["spectral_floor_m7"]
    plac = ta_by["compiled_placebo_doc_shuffle"]

    total_train_s = sum(r["train_seconds"] for s in ta["summaries"] for r in s["runs"])
    compile_s = round(ta["wall_clock_seconds"] - total_train_s, 2)
    s12_s800_mean = round(statistics.mean(r["step800_test_ppl"] for r in s12["runs"]), 2)
    scr_s800_mean = round(statistics.mean(r["step800_test_ppl"] for r in scr["runs"]), 2)
    s12_ind_mean = round(statistics.mean(r["final_induction"]["induction_gain"] for r in s12["runs"]), 3)
    scr_ind_mean = round(statistics.mean(r["final_induction"]["induction_gain"] for r in scr["runs"]), 3)
    gate = ta["early_induction_gate"]

    a0 = tb_by["arm0_base"]
    a1 = tb_by["arm1_imprint_lam2_placebo"]
    a2 = tb_by["arm2_imprint_lam2_real"]
    a3 = tb_by["arm3_imprint_lam5_real"]
    a4 = tb_by["arm4_domain_oproj_placebo"]
    a5 = tb_by["arm5_domain_oproj_real"]
    a6 = tb_by["arm6_domain_hybrid_real"]
    dw_ratio = round(a1["layer_metrics_summary"]["mean_delta_w_frob"] / a2["layer_metrics_summary"]["mean_delta_w_frob"], 1)

    claims = [
        {
            "id": "track_a_v31_stage12_ppl",
            "label": "Stage 1+2 compiled final Test PPL (3 seeds)",
            "value": f"{s12['mean_test_ppl']:.2f} ± {s12['std_test_ppl']:.2f} vs scratch {scr['mean_test_ppl']:.2f} ± {scr['std_test_ppl']:.2f} (3-family {nosm['mean_test_ppl']:.2f}, full {full['mean_test_ppl']:.2f}, spectral {spec['mean_test_ppl']:.2f}, doc-shuffle {plac['mean_test_ppl']:.2f})",
            "receipt_file": "results/track_a_v3_1_receipts.json",
            "receipt_path": "summaries[*].mean_test_ppl",
            "scope": "Small-scale 15.8M plain PyTorch model on WikiText-103 (8,192 BPE, 25M tokens)",
            "limitation": "Only ~33% of params (embeddings + Q/K) are compiled; ~67% trains normally. Stage 3 compile hurt. Compile template fixed at seed 42, so ±0.13 is training variance only. No single-donor or Stage-1-only/Stage-2-only ablation. vLLM/Ollama export untested.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_a_v31_steps_to_parity",
            "label": "Training steps to reach scratch's final quality",
            "value": f"800/1,526 steps (1.91x fewer training steps; step-800 64-block subset mean PPL {s12_s800_mean:.2f} vs scratch {scr_s800_mean:.2f}; compile/prep overhead ~{compile_s:.1f}s)",
            "receipt_file": "results/track_a_v3_1_receipts.json",
            "receipt_path": "summaries[compiled_stage12_rosetta_attn].runs[*].steps_to_beat_scratch_final_ppl",
            "scope": "64/128-block test checkpoint subset vs full-test final scratch PPL",
            "limitation": "Total wall-clock per training run is 1.0x (66.5s vs 66.4s). Compile adds ~753s (~12.5 min) before training. Stop-at-step-800 run and full-test checkpoint eval are not yet run.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_a_v31_induction_gate",
            "label": "Induction head gain (early gate vs post-training)",
            "value": f"Early gate seed 42 (pre-train): real_full {gate['real_full']['induction_gain']:+.4f} vs doc_shuffle {gate['placebo_doc_shuffle']['induction_gain']:+.4f}; post-train 3-seed mean: stage12 {s12_ind_mean:+.3f} vs scratch {scr_ind_mean:+.3f}",
            "receipt_file": "results/track_a_v3_1_receipts.json",
            "receipt_path": "early_induction_gate / summaries[*].runs[*].final_induction",
            "scope": "Seed-42 early gate; 3-seed mean post-training induction gain",
            "limitation": "Early induction kill gate was slightly negative on seed 42 and was not enforced.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_b_v4_lam2",
            "label": "Track B v4 lam=2 factual edit (arm2_imprint_lam2_real)",
            "value": f"overall {a2['medmcqa']['overall_800']*100:.2f}% (base {a0['medmcqa']['overall_800']*100:.2f}%), in-sample edit_train {a2['medmcqa']['edit_train_acc']*100:.2f}% (n=79), reworded {a2['medmcqa']['edit_paraphrase_reworded_acc']*100:.2f}%, permuted {a2['medmcqa']['edit_paraphrase_perm_opts_acc']*100:.2f}%, unseen_400 {a2['medmcqa']['unseen_400_acc']*100:.2f}% (base {a0['medmcqa']['unseen_400_acc']*100:.2f}%), CMS JSON {a2['cms_cleaned_32']['json_validity_rate']*100:.2f}% (base {a0['cms_cleaned_32']['json_validity_rate']*100:.2f}%), CMS F1 {a2['cms_cleaned_32']['clause_only_composite_f1']*100:.2f}% (base {a0['cms_cleaned_32']['clause_only_composite_f1']*100:.2f}%)",
            "receipt_file": "results/track_b_v4_receipts.json",
            "receipt_path": "arms[arm2_imprint_lam2_real]",
            "scope": "Phi-4 -> Qwen2.5-3B zero-gradient Woodbury edit, 22 layers, 0 extra params",
            "limitation": "edit_train (79 items) is in-sample by construction (base 0/79 by selection). Unseen_400 did not improve vs base. CMS JSON and F1 are slightly below base. Per-item MedMCQA predictions were not saved in v4 (no McNemar test).",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_b_v4_lam5",
            "label": "Track B v4 lam=5 factual edit (arm3_imprint_lam5_real)",
            "value": f"overall {a3['medmcqa']['overall_800']*100:.2f}%, in-sample edit_train {a3['medmcqa']['edit_train_acc']*100:.2f}% (n=79), reworded {a3['medmcqa']['edit_paraphrase_reworded_acc']*100:.2f}%, permuted {a3['medmcqa']['edit_paraphrase_perm_opts_acc']*100:.2f}%, unseen_400 {a3['medmcqa']['unseen_400_acc']*100:.2f}%, retain {a3['medmcqa']['retain_acc']*100:.2f}%, anchor {a3['medmcqa']['anchor_acc']*100:.2f}%, CMS JSON {a3['cms_cleaned_32']['json_validity_rate']*100:.2f}%, CMS F1 {a3['cms_cleaned_32']['clause_only_composite_f1']*100:.2f}%",
            "receipt_file": "results/track_b_v4_receipts.json",
            "receipt_path": "arms[arm3_imprint_lam5_real]",
            "scope": "Phi-4 -> Qwen2.5-3B zero-gradient Woodbury edit, 22 layers, 0 extra params",
            "limitation": "edit_train is in-sample. Do not blend lam=5 numbers with lam=2 overall/JSON. Unseen_400 and CMS JSON/F1 are below base.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_b_v4_placebos",
            "label": "Track B v4 shuffled placebos & domain compile",
            "value": f"arm1_imprint_lam2_placebo {a1['medmcqa']['overall_800']*100:.2f}% (dW {a1['layer_metrics_summary']['mean_delta_w_frob']:,.2f} vs arm2 {a2['layer_metrics_summary']['mean_delta_w_frob']:.2f}, ~{dw_ratio}x larger); arm4_domain_oproj_placebo {a4['medmcqa']['overall_800']*100:.2f}%; arm5 {a5['medmcqa']['overall_800']*100:.2f}%; arm6 {a6['medmcqa']['overall_800']*100:.2f}% (all 0% JSON)",
            "receipt_file": "results/track_b_v4_receipts.json",
            "receipt_path": "arms[arm1/arm4/arm5/arm6]",
            "scope": "Shuffled-gap controls and N=8,000 word-end domain compile arms",
            "limitation": "Placebo update norm is ~315x larger than real edit (destructive-edit control, not a norm-matched null).",
            "verified_date": VERIFIED_DATE,
        },
    ]
    return {
        "repo": "foldbank",
        "generated_from": [
            "results/track_a_v3_1_receipts.json",
            "results/track_b_v4_receipts.json",
        ],
        "run_logs": [
            "logs/track_a_v3_1_run_log.txt",
            "logs/track_a_v3_run_log.txt",
            "logs/track_a_v2_run_log.txt",
            "logs/track_b_v4_run_log.txt",
            "logs/track_b_v3_1_run_log.txt",
            "logs/track_b_v3_run_log.txt",
            "logs/track_b_v2_run_log.txt",
        ],
        "claims": claims,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Exit non-zero if results/claims.json drifted.")
    args = ap.parse_args(argv)
    rendered = json.dumps(build_claims(), indent=2) + "\n"
    if args.check:
        if not OUT_CLAIMS.exists():
            print(f"[build_claims] FAIL: missing {OUT_CLAIMS}", file=sys.stderr)
            return 1
        if OUT_CLAIMS.read_text(encoding="utf-8") != rendered:
            print(f"[build_claims] FAIL: {OUT_CLAIMS} drifted; rerun scripts/build_claims.py", file=sys.stderr)
            return 1
        print(f"[build_claims] PASS: {OUT_CLAIMS.relative_to(REPO_ROOT)} matches receipts.")
        return 0
    OUT_CLAIMS.write_text(rendered, encoding="utf-8")
    print(f"[build_claims] Wrote {OUT_CLAIMS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
