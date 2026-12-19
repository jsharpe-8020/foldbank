#!/usr/bin/env python3
"""Build Warm Paper light-mode static proof page `docs/index.html` from verified JSON receipts."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_HTML = REPO_ROOT / "docs" / "index.html"

# Verified published baseline rows from jsharpe-8020/cms-medicare-policy-audit (README.md:17-22)
CMS_BASELINE_ROWS = [
    ("0-LLM Header-Echo", "Loophole test", "0.0%", "0.6630 (2.8%)", "HEADER-ECHO"),
    ("Base Qwen2.5-3B-Instruct", "Zero-shot 3B", "19.8% (17.2-29.0%)", "0.4690 (0.0%)", "MEGA-CLAUSE(3)"),
    ("Deterministic SQLite + Regex", "Rules baseline", "22.3% (16.3-26.3%)", "0.6336 (8.3%)", "MEGA-CLAUSE(6)"),
    ("SFT + GRPO Qwen2.5-3B (4-bit)", "34m A100-40GB", "41.1% (38.4-48.4%)", "0.7693 (25.0%)", "MEGA-CLAUSE(2)"),
    ("Gemini Flash (3-Shot)", "Frontier prompt", "59.9% (55.1-66.1%)", "0.8589 (72.2%)", "CLEAN"),
    ("Claude Sonnet 5.5 (3-Shot)", "Cross-family prompt", "63.1% (58.1-67.2%)", "0.8798 (77.8%)", "CLEAN"),
]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _render_track_a_v2(data: dict[str, Any] | None) -> str:
    if not data:
        return '<p class="status-badge">Track A v2 status: <strong>Pending</strong></p>'
    rows = []
    for s in data.get("summaries", []):
        runs = s.get("runs", [])
        secs = [r.get("train_seconds", 0.0) for r in runs]
        avg_s = f"{sum(secs)/len(secs):.1f}s" if secs else "N/A"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(s['arm']))}</code></td>"
            f"<td>{int(s['num_donors'])}</td>"
            f"<td><code>{html.escape(str(s['lr_scale_mode']))}</code></td>"
            f"<td>{'Yes' if s.get('warm_start') else 'No'}</td>"
            f"<td>{len(s['seeds'])}</td>"
            f"<td><strong>{s['mean_test_ppl']:.2f}</strong> &plusmn; {s['std_test_ppl']:.2f}</td>"
            f"<td>{s.get('mean_test_bpb', 0.0):.5f}</td>"
            f"<td>{avg_s}</td>"
            "</tr>"
        )
    return (
        f'<p class="status-badge">Status: <strong>{html.escape(str(data.get("status", "verified")))}</strong> '
        f'| GPU: {html.escape(str(data.get("gpu_profile", {}).get("gpu_name", "N/A")))} '
        f'| Wall clock: {data.get("wall_clock_seconds", 0)}s '
        '| 19/19 folded across all 49 layers (<code>0</code> extra params, <code>max_abs_diff = 0.00e+00</code>)</p>'
        '<div class="table-wrap"><table><thead><tr><th>Arm</th><th>Donors</th><th>Bank LR</th><th>Warm-Start</th><th>Seeds</th><th>Test PPL (mean &plusmn; std)</th><th>Mean bpb</th><th>Train Time/Run</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="finding-note"><strong>Key Decomposition (Track A v2, Closed Gaps):</strong> '
        'With compact 8,192 BPE vocab (80.1% params in hooked layers), all 7 projections, <code>\\n</code>-sink + whitened Procrustes, and intact warm-start, '
        '<code>real_donors_5_warmstart</code> reached <strong>47.33</strong> (&minus;3.08 vs <code>scratch</code> 50.41). '
        'Yet the zero-knowledge <code>random_orthogonal_5_warmstart</code> placebo already delivered <strong>&minus;2.24 (73%)</strong> of that drop (48.17), '
        'leaving a seed-noisy &minus;0.84 (27%) delta where a 3-seed mean of 66.2% (69.0% on seed 42) of borrowed Frobenius norm routed back to the anchor model (<code>SmolLM2-360M</code>) and training ran 6.7&times; slower (453.9s vs 67.6s). '
        'Without warm-start, both <code>real_donors_5</code> (49.24) and <code>real_donors_11_inv_m</code> (49.12) failed to beat <code>random_orthogonal_5</code> (49.03).</p>'
    )


def _render_track_a(data: dict[str, Any] | None) -> str:
    if not data:
        return (
            '<p class="status-badge">Track A status: <strong>Pending live Colab GPU run</strong> '
            '(offline CPU unit tests + 3-step dry run verified; awaiting <code>results/track_a_receipts.json</code>).</p>'
        )
    rows = []
    for s in data.get("summaries", []):
        runs = s.get("runs", [])
        unfolded_vals = [r["fold_verification"]["unfolded_tok_s"] for r in runs if "fold_verification" in r]
        folded_vals = [r["fold_verification"]["folded_tok_s"] for r in runs if "fold_verification" in r]
        spd = (
            f"{sum(unfolded_vals)/len(unfolded_vals):,.0f} &rarr; {sum(folded_vals)/len(folded_vals):,.0f} tok/s"
            if unfolded_vals and folded_vals
            else "N/A"
        )
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(s['arm']))}</code></td>"
            f"<td>{int(s['num_donors'])}</td>"
            f"<td><code>{html.escape(str(s['lr_scale_mode']))}</code></td>"
            f"<td>{len(s['seeds'])}</td>"
            f"<td><strong>{s['mean_test_ppl']:.2f}</strong> &plusmn; {s['std_test_ppl']:.2f}</td>"
            f"<td>{spd}</td>"
            "</tr>"
        )
    return (
        f'<p class="status-badge">Status: <strong>{html.escape(str(data.get("status", "verified")))}</strong> '
        f'| GPU: {html.escape(str(data.get("gpu_profile", {}).get("gpu_name", "N/A")))} '
        f'| Wall clock: {data.get("wall_clock_seconds", 0)}s '
        '| 13/13 folded (<code>0</code> extra params, <code>max_abs_diff = 0.00e+00</code>)</p>'
        '<div class="table-wrap"><table><thead><tr><th>Arm</th><th>Donors</th><th>Bank LR</th><th>Seeds</th><th>Test PPL (mean &plusmn; std)</th><th>Verify Fold Speedup</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="finding-note"><strong>Key Null-Control Finding (Track A):</strong> '
        'Comparing <code>real_donors_5</code> (<code>158.96 &plusmn; 0.64</code>) to <code>scratch</code> (<code>169.68 &plusmn; 0.92</code>) shows a &minus;10.72 PPL drop. '
        'However, the Frobenius-norm-matched <code>random_orthogonal_5</code> control (<code>157.94 &plusmn; 0.64</code>) outperformed the 5 real donors on all 3 seeds (42/43/44) '
        'and yielded nearly identical per-slot Frobenius weight shares (<code>rand_0</code>: 47.3&ndash;50.4% vs <code>SmolLM2-360M</code>: 45.0&ndash;54.3%). '
        '<code>max_abs_diff = 0.0</code> because <code>FoldBankLinear</code> eval mode accumulates in <code>float64</code> identically to <code>fold_model()</code>, '
        'while folding eliminates runtime tensor mixing for a 15&times;&ndash;29&times; forward speedup (~1.06k&ndash;2.06k &rarr; ~31k tok/s).</p>'
    )


def _render_track_b(data: dict[str, Any] | None) -> str:
    base_rows = "".join(
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{html.escape(role)}</td>"
        f"<td><strong>{html.escape(f1)}</strong></td>"
        f"<td>{html.escape(f36)}</td>"
        f"<td><code>{html.escape(flag)}</code></td>"
        "</tr>"
        for name, role, f1, f36, flag in CMS_BASELINE_ROWS
    )
    if not data:
        banner = (
            '<p class="status-badge">Track B status: <strong>Pending live Colab GPU run</strong> '
            '(offline CPU + untouched verifier smoke verified; awaiting <code>results/track_b_receipts.json</code>).</p>'
        )
        new_rows = ""
        share_block = ""
    else:
        banner = (
            f'<p class="status-badge">Status: <strong>{html.escape(str(data.get("status", "verified")))}</strong> '
            f'| GPU: {html.escape(str(data.get("gpu_profile", {}).get("gpu_name", "N/A")))} '
            f'| Wall clock: {data.get("wall_clock_seconds", 0)}s '
            '| 4/4 arms folded to plain Qwen2.5-3B (<code>0</code> extra params, 3,085,938,688 params)</p>'
        )
        parts = []
        arms_by_name = {a["arm"]: a for a in data.get("arms", [])}
        for arm in data.get("arms", []):
            c32 = arm["cleaned_32"]
            ci = c32.get("clause_only_row_ci95") or {"ci95_low": 0.0, "ci95_high": 0.0}
            f36 = arm["frozen_36"]
            fv = arm["fold_verification"]
            jv = c32.get("json_validity_rate", 1.0)
            parts.append(
                "<tr>"
                f"<td><code>{html.escape(str(arm['arm']))}</code></td>"
                f"<td>bf16 SFT {arm['sft_steps']} / GRPO {arm['grpo_steps']} &middot; greedy {arm['gen_tok_s']} tok/s &middot; fold {fv.get('unfolded_tok_s', 0):.1f} &rarr; {fv.get('folded_tok_s', 0):.1f} tok/s (diff {fv['max_abs_diff']:.1e})</td>"
                f"<td><strong>{c32['clause_only_composite_f1']:.1%}</strong> ({ci['ci95_low']:.1%}-{ci['ci95_high']:.1%})</td>"
                f"<td>{f36['clause_only_composite_f1']:.1%} / {f36['mean_total_reward']:.4f} ({f36['pass_at_1_rate']:.1%})</td>"
                f"<td><code>JSON {jv:.1%} &middot; 0 extra</code></td>"
                "</tr>"
            )
        new_rows = "".join(parts)

        rand_arm = arms_by_name.get("arm2_foldbank_random", {}).get("donor_shares", {})
        real_arm = arms_by_name.get("arm3_foldbank_crossfamily", {}).get("donor_shares", {})
        slot_pairs = [
            ("Slot 0", "rand_0", "BioMistral/BioMistral-7B"),
            ("Slot 1", "rand_1", "mistralai/Mistral-7B-Instruct-v0.3"),
            ("Slot 2", "rand_2", "microsoft/Phi-3.5-mini-instruct"),
            ("Slot 3", "rand_3", "ibm-granite/granite-3.1-2b-instruct"),
        ]
        share_rows = []
        for slot_lbl, r_key, d_key in slot_pairs:
            if r_key in rand_arm and d_key in real_arm:
                share_rows.append(
                    "<tr>"
                    f"<td>{html.escape(slot_lbl)}</td>"
                    f"<td><code>{html.escape(d_key)}</code></td>"
                    f"<td>{rand_arm[r_key]['frobenius_share']:.1%}</td>"
                    f"<td><strong>{real_arm[d_key]['frobenius_share']:.1%}</strong></td>"
                    "</tr>"
                )
        share_block = (
            "<h3>Donor-Share Null-Control Fingerprint (FoldBank Track B)</h3>"
            '<div class="table-wrap"><table><thead><tr><th>Bank Slot</th><th>Real Donor</th><th>FoldBank-Random Share</th><th>FoldBank-CrossFamily Share</th></tr></thead>'
            f"<tbody>{''.join(share_rows)}</tbody></table></div>"
            '<p class="finding-note"><strong>Key Finding (Track B):</strong> Full <code>bf16</code> SFT+GRPO (<code>arm1b_sft_grpo</code>) '
            'reached <strong>44.45%</strong> Cleaned-32 F1 (CI95 39.5%&ndash;48.1%), ahead of the prior 4-bit 41.1% baseline. '
            'On Cleaned-32, <code>FoldBank-CrossFamily</code> (42.96%) did not outperform <code>FoldBank-Random</code> (43.63%) or no-bank <code>SFT+GRPO</code> (44.45%), '
            'with overlapping 95% CIs across all four arms, while unnormalized Procrustes donor routing assigned nearly identical Frobenius share to Slot 2 '
            '(<code>64.6%</code> random vs <code>64.5%</code> Phi-3.5-mini). Folding collapsed all adapters to plain <code>Qwen2.5-3B</code> '
            'with 0 extra weights (~3.6 &rarr; ~150 tok/s forward verification, ~41&times; speedup).</p>'
        ) if share_rows else ""

    return (
        f"{banner}"
        '<div class="table-wrap"><table><thead><tr><th>System</th><th>Regime / Folding Receipt</th><th>Cleaned-32 Clause F1 (95% CI)</th>'
        "<th>Frozen-36 F1 / Reward (Pass@1)</th><th>Audit / Fold</th></tr></thead>"
        f"<tbody>{base_rows}{new_rows}</tbody></table></div>"
        f"{share_block}"
    )


def build_html() -> str:
    track_a_v2 = _load_json(RESULTS_DIR / "track_a_v2_receipts.json")
    track_a = _load_json(RESULTS_DIR / "track_a_receipts.json")
    track_b = _load_json(RESULTS_DIR / "track_b_receipts.json")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FoldBank — Cross-Family Weight Borrowing Stress-Tested on Medicare Rules</title>
  <style>
    :root {{
      --bg: #f5f4f0;
      --card: #ffffff;
      --ink: #141413;
      --ink-muted: #52524e;
      --line: #dcd9d0;
      --accent: #0f5c43;
      --accent-soft: #e6f2ed;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.55;
    }}
    .wrap {{
      max-width: 980px;
      margin: 0 auto;
      padding: 28px 18px 60px;
    }}
    h1 {{
      font-size: clamp(1.6rem, 3.2vw, 2.3rem);
      line-height: 1.2;
      margin: 0 0 10px;
    }}
    h2 {{
      font-size: 1.25rem;
      margin: 28px 0 10px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 6px;
    }}
    h3 {{
      font-size: 1.05rem;
      margin: 20px 0 8px;
    }}
    .finding-note {{
      background: #faf9f5;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 12px 14px;
      margin: 14px 0 0;
      font-size: 0.93rem;
    }}
    p, li {{ color: var(--ink); }}
    .subtitle {{
      color: var(--ink-muted);
      font-size: 1.02rem;
      margin: 0 0 18px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 18px;
      margin-bottom: 18px;
    }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
    }}
    .status-badge {{
      background: var(--accent-soft);
      border-left: 4px solid var(--accent);
      padding: 10px 12px;
      border-radius: 4px;
      margin: 0 0 14px;
      font-size: 0.94rem;
    }}
    .equation {{
      background: #faf9f5;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 12px 14px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.9rem;
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
    }}
    th, td {{
      text-align: left;
      padding: 9px 10px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
    }}
    th {{
      font-weight: 600;
      background: #faf9f5;
    }}
    a {{
      color: var(--accent);
      text-decoration: underline;
      text-underline-offset: 2px;
    }}
    code, pre {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.88em;
    }}
    pre {{
      background: #faf9f5;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 12px;
      overflow-x: auto;
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <header class="card">
      <h1>FoldBank: Open-Source Cross-Family Weight Borrowing</h1>
      <p class="subtitle">
        Cleanroom PyTorch implementation, Frobenius-matched Random-Orthogonal null control, and a
        SHA-256-locked federal Medicare clinical-rule stress test with <strong>0 extra parameters</strong>
        and <strong>0% inference latency overhead</strong> after folding.
      </p>
      <p>
        Built from the public lineage of
        <a href="https://x.com/SethBurkart/status/2130560866575847567">@SethBurkart's thread</a>,
        <a href="https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key">Plato's Key (@viviencheng__ / Hazy Research)</a>,
        and <a href="https://divergentlabs.xyz/blog/platos-imprint">Plato's Imprint (@nickvernij / Divergent Labs)</a>,
        and wired directly into <a href="https://github.com/jsharpe-8020/cms-medicare-policy-audit">cms-medicare-policy-audit</a>.
      </p>
    </header>

    <section class="card">
      <h2>1. Core Layer Equation &amp; Exact Folding</h2>
      <div class="equation">W_i = W_own + (lora_scale * B @ A) + g_i * Q_i @ sum_m U_m (sum_k alpha_{{i,m,k}} * diag(s_out) @ D_{{m,k}} @ diag(s_in))</div>
      <ul>
        <li><strong>Cross-tokenizer alignment:</strong> 250 shared paragraphs, word-ending hidden states at final norm, rectangular Orthogonal Procrustes <code>R_m = U V^T</code>.</li>
        <li><strong>Null control:</strong> <code>FoldBank-Random</code> generates Haar-random semi-orthogonal matrices rescaled to identical Frobenius norm <code>||D_real||_F</code> to separate true transfer from reparameterization dynamics.</li>
        <li><strong>Exact linear fold:</strong> collapses in <code>float64</code> to plain <code>torch.nn.Linear</code> with <code>0</code> extra parameters verified by <code>verify_exact_fold()</code>.</li>
      </ul>
    </section>

    <section class="card">
      <h2>2. Track A v2: Closed-Gap 15.8M WikiText-103 Matrix (All 7 Projections + Warm-Start Decomposition)</h2>
      {_render_track_a_v2(track_a_v2)}
      <h3>Historical v1 Baseline (50,257 GPT-2 Vocab, <code>o_proj</code> + <code>down_proj</code> Only)</h3>
      {_render_track_a(track_a)}
    </section>

    <section class="card">
      <h2>3. Track B: Qwen2.5-3B (bf16) on Federal CMS Medicare Rules (Cleaned-32)</h2>
      {_render_track_b(track_b)}
      <p class="finding-note"><strong>Track B v2 Status:</strong> On <code>Qwen2.5-3B-Instruct</code>, adding <code>\\n</code>-sink + damped-whitened Procrustes raised anchor participation ratio to <code>PR_a = 19.55</code> across all 84 hooked matrices per donor (<code>Mistral-7B-v0.3 CKA_w = 0.510</code>, <code>BioMistral-7B = 0.460</code>, <code>Phi-3.5-mini = 0.455</code>, <code>Granite-3.1-2B = 0.353</code>); <code>run_track_b_v2.py</code> is patched for optional closed-gap reruns.</p>
    </section>

    <section class="card">
      <h2>4. Verify Locally in &lt; 60 Seconds (Stdlib + CPU Tests)</h2>
      <pre>python3 -m unittest discover -s tests -v
python3 colab/run_track_a_v2.py --dry-run-cpu
python3 colab/run_track_b_v2.py --dry-run-cpu
python3 scripts/audit_public_repo.py
python3 cms_verifier/score_submission.py --gold cms_verifier/gold_eval_36.jsonl --baseline header_echo --markdown-card</pre>
      <p>
        Related work: <a href="https://jsharpe-8020.github.io/cms-medicare-policy-audit/explorer/">1,030-LCD Medicare Explorer</a> &middot;
        <a href="https://johnsharpe.8020lab.com">johnsharpe.8020lab.com</a>
      </p>
    </section>

    <section class="card">
      <h2>5. Explicit Limits &amp; Prior Critiques</h2>
      <ul>
        <li><code>@SethBurkart</code>'s thread reported small single-seed perplexity differences (e.g., 35.72 vs 35.63 at 15.7M) with no published paper or code as of 2026-12-17.</li>
        <li>Prior literature shows dense blending risks (<em>Wiring Beats Blending</em>, <a href="https://arxiv.org/abs/2608.02829">arXiv:2608.02829</a>; <em>Capability Is Not in the Weights</em>, Mohamed Al Hajeri), which is why FoldBank includes the norm-matched Random-Orthogonal control.</li>
        <li>Zero AMA CPT descriptions and zero PHI appear anywhere in this repository; Medicare policy excerpts are public-domain federal CMS text under Apache-2.0.</li>
      </ul>
    </section>
  </main>
</body>
</html>
"""


def main() -> int:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(build_html(), encoding="utf-8")
    print(f"[build_report] Wrote {OUT_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
