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
    ta32 = json.loads((RESULTS_DIR / "track_a_v3_2_receipts.json").read_text(encoding="utf-8"))
    ta31 = json.loads((RESULTS_DIR / "track_a_v3_1_receipts.json").read_text(encoding="utf-8"))
    tb41 = json.loads((RESULTS_DIR / "track_b_v4_1_receipts.json").read_text(encoding="utf-8"))
    tb4 = json.loads((RESULTS_DIR / "track_b_v4_receipts.json").read_text(encoding="utf-8"))

    ta32_by = {s["arm"]: s for s in ta32["summaries"]}
    ta31_by = {s["arm"]: s for s in ta31["summaries"]}
    tb41_by = {a["arm"]: a for a in tb41["arms"]}
    tb4_by = {a["arm"]: a for a in tb4["arms"]}

    s12 = ta32_by["compiled_stage12_rosetta_attn"]
    s1 = ta32_by["compiled_stage1_only"]
    s2 = ta32_by["compiled_stage2_only"]
    nosm = ta32_by["compiled_stage12_no_smollm"]
    single = ta32_by["compiled_stage12_single_donor_qwen25"]
    cseed43 = ta32_by["compiled_stage12_compile_seed43"]
    stop800 = ta32_by["compiled_stage12_stop800"]
    scr = ta32_by["scratch"]
    plac = ta32_by["compiled_placebo_doc_shuffle"]

    s12_cross = [r["steps_to_beat_scratch_val_ppl"] for r in s12["runs"]]
    s12_s800_test = statistics.mean(r["step800_full_test_ppl"] for r in s12["runs"])
    scr_s800_test = statistics.mean(r["step800_full_test_ppl"] for r in scr["runs"])
    s12_s800_val = statistics.mean(r["step800_val_ppl"] for r in s12["runs"])
    s12_s1000_val = statistics.mean(r["step1000_val_ppl"] for r in s12["runs"])
    s12_ind = statistics.mean(r["final_induction"]["induction_gain"] for r in s12["runs"])
    scr_ind = statistics.mean(r["final_induction"]["induction_gain"] for r in scr["runs"])
    comp_by = ta32["compile_seconds_by_template"]
    gate32 = ta32["early_induction_gate"]

    a0 = tb41_by["arm0_base"]
    a0b = tb41_by["arm0b_base_fixed_format"]
    a1 = tb41_by["arm1_imprint_lam2_placebo"]
    a1b = tb41_by["arm1b_imprint_lam2_norm_matched_placebo"]
    a2 = tb41_by["arm2_imprint_lam2_real"]
    a3 = tb41_by["arm3_imprint_lam5_real"]
    a2h = tb41_by["arm2_half_edit_real"]
    ff = tb41["fixed_format_baseline_audit"]
    p_a2_ov = a2["paired_vs_base"]["overall_800"]
    p_a1b_ov = a1b["paired_vs_base"]["overall_800"]
    p_a3_ov = a3["paired_vs_base"]["overall_800"]
    p_a2h_ov = a2h["paired_vs_base"]["overall_800"]
    p_a0b_ov = a0b["paired_vs_base"]["overall_800"]
    dw_ratio_unscaled = round(
        a1["layer_metrics_summary"]["mean_delta_w_frob"] / a2["layer_metrics_summary"]["mean_delta_w_frob"], 1
    )

    claims = [
        {
            "id": "track_a_v32_stage12_ablations",
            "label": "Track A v3.2 Stage 1+2 compiled Test PPL & ablations (3 seeds, L4)",
            "value": (
                f"stage12 {s12['mean_test_ppl']:.2f} ± {s12['std_test_ppl']:.2f} vs "
                f"scratch {scr['mean_test_ppl']:.2f} ± {scr['std_test_ppl']:.2f} "
                f"(stage1_only {s1['mean_test_ppl']:.2f}, stage2_only {s2['mean_test_ppl']:.2f}, "
                f"single_donor_qwen25 {single['mean_test_ppl']:.2f}, 3-fam {nosm['mean_test_ppl']:.2f}, "
                f"compile_seed43 {cseed43['mean_test_ppl']:.2f}, doc_shuffle {plac['mean_test_ppl']:.2f})"
            ),
            "receipt_file": "results/track_a_v3_2_receipts.json",
            "receipt_path": "summaries[*].mean_test_ppl",
            "scope": "Small-scale 15.8M plain PyTorch model on WikiText-103 (8,192 BPE, 25M tokens, 1,111 val / 1,270 test blocks)",
            "limitation": (
                "Only ~33% of params (embeddings + Q/K) are compiled; ~67% trains normally. "
                "Compile seed 43 landed 0.61 PPL above seed 42 (39.59 vs 38.98), larger than the ±0.10 training-only std. "
                "No Stage-3 arm in v3.2 (hurt in v3.1: 47.46 vs 38.97). vLLM/Ollama export untested."
            ),
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_a_v32_full_val_crossing",
            "label": "Full-val step crossing & standalone stop-800 run (retracts v3.1 64-blk step-800 claim)",
            "value": (
                f"stage12 crosses scratch final val PPL ({scr['mean_val_ppl']:.2f}) at step {s12_cross} / 1,526 "
                f"(1.53x fewer steps; step-1000 val {s12_s1000_val:.2f}, step-800 val {s12_s800_val:.2f}); "
                f"full-test step-800 mean {s12_s800_test:.2f} vs scratch {scr_s800_test:.2f}; "
                f"standalone stop-800 cosine run {stop800['mean_test_ppl']:.2f} ± {stop800['std_test_ppl']:.2f} "
                f"(train {stop800['mean_train_seconds']:.1f}s, e2e {stop800['mean_end_to_end_seconds']:.1f}s); "
                f"donor cache {ta32['donor_cache_seconds']:.1f}s + stage12 compile {comp_by['stage12_rosetta_attn']:.1f}s "
                f"(stage1 {comp_by['stage1_only']:.1f}s, stage2 {comp_by['stage2_only']:.1f}s)"
            ),
            "receipt_file": "results/track_a_v3_2_receipts.json",
            "receipt_path": "summaries[*].runs[*].steps_to_beat_scratch_val_ppl / compile_seconds_by_template",
            "scope": "Full 1,111-block validation checkpoints every 200 steps and full 1,270-block test eval",
            "limitation": (
                "Retracts the earlier v3.1 64/128-block subset step-800 crossing claim. "
                "Per-step training speed is 1.0x (236.8s vs 235.8s on L4). "
                "Shared donor-cache prep takes 157.1s plus 70.0s compile for stage12, so a single cold-start run is slower end-to-end than scratch."
            ),
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_a_v32_induction_gate",
            "label": "Induction head gain (diagnostic pre-train gate vs post-training)",
            "value": (
                f"Early gate (diagnostic_only_not_enforced): real {gate32['real']['induction_gain']:+.4f} "
                f"vs doc_shuffle {gate32['placebo_doc_shuffle']['induction_gain']:+.4f}; "
                f"post-train 3-seed mean: stage12 {s12_ind:+.3f} vs scratch {scr_ind:+.3f}"
            ),
            "receipt_file": "results/track_a_v3_2_receipts.json",
            "receipt_path": "early_induction_gate / summaries[*].runs[*].final_induction",
            "scope": "Pre-training diagnostic induction check and 3-seed post-training mean",
            "limitation": "Step-0 induction gain is diagnostic only (not enforced) and sits near zero before training.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_b_v41_norm_matched_placebo",
            "label": "Track B v4.1 lam=2 real imprint vs exact norm-matched placebo (A100)",
            "value": (
                f"arm2 real overall {a2['medmcqa']['overall_800']*100:.2f}% "
                f"({p_a2_ov['delta_pp']:+.2f} pp vs base {a0['medmcqa']['overall_800']*100:.2f}%, "
                f"95% CI [{p_a2_ov['ci95_low_pp']:+.2f}, {p_a2_ov['ci95_high_pp']:+.2f}], "
                f"McNemar p={p_a2_ov['mcnemar_exact_p']:.4f}, b={p_a2_ov['b_arm_only']}, c={p_a2_ov['c_base_only']}) "
                f"vs norm-matched placebo arm1b {a1b['medmcqa']['overall_800']*100:.2f}% "
                f"(both dW={a2['layer_metrics_summary']['mean_delta_w_frob']:.3f}, max diff {a1b['max_frob_diff_vs_arm2']:.1e}; "
                f"p={p_a1b_ov['mcnemar_exact_p']:.2e}) "
                f"and unscaled placebo arm1 {a1['medmcqa']['overall_800']*100:.2f}% "
                f"(dW={a1['layer_metrics_summary']['mean_delta_w_frob']:,.2f}, ~{dw_ratio_unscaled}x larger). "
                f"edit_train {a2['medmcqa']['edit_train_acc']*100:.2f}% vs arm1b {a1b['medmcqa']['edit_train_acc']*100:.2f}%; "
                f"retain {a2['medmcqa']['retain_acc']*100:.2f}% vs {a1b['medmcqa']['retain_acc']*100:.2f}%; "
                f"anchor {a2['medmcqa']['anchor_acc']*100:.2f}% vs {a1b['medmcqa']['anchor_acc']*100:.2f}%; "
                f"CMS JSON {a2['cms_cleaned_32']['json_validity_rate']*100:.2f}% vs {a1b['cms_cleaned_32']['json_validity_rate']*100:.2f}% "
                f"(base {a0['cms_cleaned_32']['json_validity_rate']*100:.2f}%), "
                f"CMS F1 {a2['cms_cleaned_32']['clause_only_composite_f1']*100:.2f}% (base {a0['cms_cleaned_32']['clause_only_composite_f1']*100:.2f}%)"
            ),
            "receipt_file": "results/track_b_v4_1_receipts.json",
            "receipt_path": "arms[arm2_imprint_lam2_real / arm1b_imprint_lam2_norm_matched_placebo]",
            "scope": "Phi-4 -> Qwen2.5-3B zero-gradient Woodbury edit, 22 layers, 0 extra params, per-item predictions saved",
            "limitation": (
                "Targeted in-sample fact injection only — edit_train (79 items) is in-sample by selection (base 0/79). "
                "CMS JSON (87.50%) and F1 (25.10%) are slightly below base (90.62%, 26.06%). "
                "Do not blend lam=2 with lam=5."
            ),
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_b_v41_generalization_disproved",
            "label": "Track B v4.1 unseen generalization disproved (half-edit holdout + edit_unseen + fixed-format audit)",
            "value": (
                f"arm2 edit_unseen {a2['medmcqa']['edit_unseen_acc']*100:.2f}% (17/71) vs "
                f"arm1b placebo {a1b['medmcqa']['edit_unseen_acc']*100:.2f}% (16/71) and "
                f"arm2_un400 {a2['medmcqa']['unseen_400_acc']*100:.2f}% vs base {a0['medmcqa']['unseen_400_acc']*100:.2f}%; "
                f"half-edit arm2_half_edit_real (dW={a2h['layer_metrics_summary']['mean_delta_w_frob']:.3f}, "
                f"overall {a2h['medmcqa']['overall_800']*100:.2f}%, {p_a2h_ov['delta_pp']:+.2f} pp, p={p_a2h_ov['mcnemar_exact_p']:.4f}) "
                f"hit {a2h['medmcqa']['edit_train_half_fit_acc']*100:.2f}% (30/39) on fitted half vs "
                f"{a2h['medmcqa']['edit_train_half_holdout_acc']*100:.2f}% (6/40) on held-out half and "
                f"{a2h['medmcqa']['edit_unseen_acc']*100:.2f}% (11/71) on edit_unseen; "
                f"fixed-format base arm0b {a0b['medmcqa']['overall_800']*100:.2f}% "
                f"({p_a0b_ov['delta_pp']:+.2f} pp, p={p_a0b_ov['mcnemar_exact_p']:.4f}; "
                f"greedy strict single-letter {ff['greedy_strict_single_letter_rate']*100:.1f}%, "
                f"parseable {ff['greedy_parseable_letter_rate']*100:.1f}%, acc {ff['greedy_accuracy_on_sample']*100:.1f}% on n={ff['greedy_sample_n']})"
            ),
            "receipt_file": "results/track_b_v4_1_receipts.json",
            "receipt_path": "arms[arm2_half_edit_real / arm0b_base_fixed_format] / fixed_format_baseline_audit",
            "scope": "Phi-4 -> Qwen2.5-3B split-half generalization test and prompt-format baseline control",
            "limitation": (
                "Does NOT generalize to unedited/unseen questions. Position Track B strictly as targeted in-sample "
                "fact editing with null-space JSON preservation, not unseen knowledge transfer."
            ),
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_b_v41_lam5",
            "label": "Track B v4.1 lam=5 factual edit (arm3_imprint_lam5_real)",
            "value": (
                f"overall {a3['medmcqa']['overall_800']*100:.2f}% "
                f"({p_a3_ov['delta_pp']:+.2f} pp, 95% CI [{p_a3_ov['ci95_low_pp']:+.2f}, {p_a3_ov['ci95_high_pp']:+.2f}], "
                f"McNemar p={p_a3_ov['mcnemar_exact_p']:.4f}), "
                f"in-sample edit_train {a3['medmcqa']['edit_train_acc']*100:.2f}% (62/79), "
                f"reworded {a3['medmcqa']['edit_paraphrase_reworded_acc']*100:.2f}%, "
                f"permuted {a3['medmcqa']['edit_paraphrase_perm_opts_acc']*100:.2f}%, "
                f"unseen_400 {a3['medmcqa']['unseen_400_acc']*100:.2f}%, "
                f"retain {a3['medmcqa']['retain_acc']*100:.2f}%, anchor {a3['medmcqa']['anchor_acc']*100:.2f}%, "
                f"CMS JSON {a3['cms_cleaned_32']['json_validity_rate']*100:.2f}%, "
                f"CMS F1 {a3['cms_cleaned_32']['clause_only_composite_f1']*100:.2f}%"
            ),
            "receipt_file": "results/track_b_v4_1_receipts.json",
            "receipt_path": "arms[arm3_imprint_lam5_real]",
            "scope": "Phi-4 -> Qwen2.5-3B zero-gradient Woodbury edit, 22 layers, 0 extra params",
            "limitation": "edit_train is in-sample. Do not blend lam=5 numbers with lam=2. Overall delta vs base crosses zero (p=0.0709).",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_a_v31_historical",
            "label": "Historical Track A v3.1 A100 reference (includes Stage 3 hurt finding)",
            "value": (
                f"stage12 {ta31_by['compiled_stage12_rosetta_attn']['mean_test_ppl']:.2f} ± "
                f"{ta31_by['compiled_stage12_rosetta_attn']['std_test_ppl']:.2f}, "
                f"compiled_real_full (with Stage 3) {ta31_by['compiled_real_full']['mean_test_ppl']:.2f}, "
                f"spectral_floor_m7 {ta31_by['spectral_floor_m7']['mean_test_ppl']:.2f}, "
                f"scratch {ta31_by['scratch']['mean_test_ppl']:.2f}"
            ),
            "receipt_file": "results/track_a_v3_1_receipts.json",
            "receipt_path": "summaries[*].mean_test_ppl",
            "scope": "Prior A100 run retained for Stage-3-hurt and spectral-floor controls",
            "limitation": "v3.1 step-800 crossing claim used a 64/128-block subset and is superseded by v3.2 full-val step 1,000.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "track_b_v4_domain_collapse_historical",
            "label": "Historical Track B v4 domain compile arms (collapsed, omitted from v4.1)",
            "value": (
                f"arm4_domain_oproj_placebo {tb4_by['arm4_domain_oproj_placebo']['medmcqa']['overall_800']*100:.2f}%, "
                f"arm5_domain_oproj_real {tb4_by['arm5_domain_oproj_real']['medmcqa']['overall_800']*100:.2f}%, "
                f"arm6_domain_hybrid_real {tb4_by['arm6_domain_hybrid_real']['medmcqa']['overall_800']*100:.2f}% "
                f"(all 0.0% CMS JSON)"
            ),
            "receipt_file": "results/track_b_v4_receipts.json",
            "receipt_path": "arms[arm4/arm5/arm6]",
            "scope": "Word-end N=8,000 domain compile arms from v4",
            "limitation": "All collapsed to near-chance with 0% JSON; retained as negative results.",
            "verified_date": VERIFIED_DATE,
        },
    ]
    return {
        "repo": "foldbank",
        "generated_from": [
            "results/track_a_v3_2_receipts.json",
            "results/track_b_v4_1_receipts.json",
            "results/track_a_v3_1_receipts.json",
            "results/track_b_v4_receipts.json",
        ],
        "run_logs": [
            "logs/track_a_v3_2_run_log.txt",
            "logs/track_a_v3_1_run_log.txt",
            "logs/track_a_v3_run_log.txt",
            "logs/track_a_v2_run_log.txt",
            "logs/track_b_v4_1_run_log.txt",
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
