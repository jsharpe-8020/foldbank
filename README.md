# FoldBank

Open-source cleanroom PyTorch implementation and falsifiable stress test of zero-overhead cross-family weight borrowing, gauge-free cross-family circuit compilation, and targeted zero-gradient null-space fact editing.

**Provenance:** [`results/claims.json`](results/claims.json) · [`RESULTS_AND_LIMITS.md`](RESULTS_AND_LIMITS.md) · [`logs/`](logs/) (tracked run logs) · [`docs/index.html`](docs/index.html) (receipt-generated proof page).

## Attribution & What FoldBank Tests

- **Cross-family aligned weight-bank borrowing (`@SethBurkart`):** Procrustes-aligned parallel weight banks that fold back into base linear layers (`v1` / `v2` historical tracks below).
- **Representation alignment (`@viviencheng__` / Hazy Research, [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)):** Word-ending hidden-state alignment across heterogeneous tokenizers.
- **Zero-gradient null-space weight editing (`@nickvernij` / Divergent Labs, [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint)):** Closed-form Woodbury `W_down` imprinting under a background-key null-space lock (`Track B v3 / v3.1 / v4 / v4.1` below). **Verdict:** effective for targeted in-sample fact injection with null-space JSON preservation; does **not** generalize to unseen questions.
- **Gauge-free functional circuit compilation (`FoldBank v3.2`):** Symmetric `MAXVAR-GCCA` Lexical Rosetta embeddings + norm-bounded causal-KL `Q/K` attention-pattern compilation across 4 Apache-2.0 donor families (**0 wrapper modules**, **0 extra parameters**, plain PyTorch model at **1.0× native step time**; vLLM/Ollama serving export untested).

## Verified GPU Results

### Track A v3.2 — Small-Scale 15.8M WikiText-103 Ablations & Full-Val Checkpoints (`NVIDIA L4`, `6,882.18s`, `~3.06` CUs)

Receipt: [`results/track_a_v3_2_receipts.json`](results/track_a_v3_2_receipts.json) · Log: [`logs/track_a_v3_2_run_log.txt`](logs/track_a_v3_2_run_log.txt).
`15,795,840 / 15,795,840` trainable parameters, **`0` wrapper modules**, **`0` extra parameters**, 4 Apache-2.0 donors (`SmolLM2-360M`, `Qwen2.5-0.5B-Instruct`, `OLMo-2-0425-1B`, `granite-3.1-2b-instruct`), 3 training seeds (`42, 43, 44`), full `1,111`-block validation checkpoints every 200 steps, full `1,270`-block test eval, WikiText-103 (`8,192` BPE, `25M` tokens).

**Retraction & scope notes inline:** The earlier v3.1 `64/128`-block subset "step-800 crossing" claim is **retracted**. On full `1,111`-block validation, `stage12` crosses `scratch`'s final val PPL (`50.69`) at **step `1,000` (`47.33`, `1.53×` fewer steps)** — *not* step `800` (`53.82`). A standalone 800-step cosine run lands at **`58.49`** test PPL (`195.4s` e2e). Only `~33%` of params (`tok_emb` + `Q/K`) are compiled; `~67%` (`V/O/MLP`) trains normally. Per-step training speed is `1.0×` (`236.8s` vs `235.8s` on L4). Shared donor-cache prep takes **`157.1s`** plus **`70.0s`** compile for `stage12` (so one cold-start run is slower end-to-end than scratch).

| Arm | Val PPL (± std) | Test PPL (± std) | Test bpb | Step-800 Full-Test PPL | Final Ind. Gain | Crosses Scratch Final Val | Train / E2E s |
|---|---:|---:|---:|---:|---:|---|---:|
| **`compiled_stage12_rosetta_attn`** (4-fam, cseed 42) | **40.08 ± 0.08** | **38.98 ± 0.10** | **1.3381** | **52.10** | **+3.669** | **Step 1,000 / 1,526 (1.53× fewer)** | 236.8 / 306.8 s |
| `compiled_stage12_no_smollm` (3-fam) | 40.61 ± 0.16 | 39.41 ± 0.13 | 1.3422 | 53.02 | +3.369 | Step 1,000 / 1,526 (1.53× fewer) | 236.2 / 303.4 s |
| `compiled_stage12_compile_seed43` (4-fam, cseed 43) | 40.74 ± 0.16 | 39.59 ± 0.18 | 1.3438 | 53.14 | +3.670 | Step 1,000 / 1,526 (1.53× fewer) | 236.5 / 307.8 s |
| `compiled_stage12_single_donor_qwen25` (1-donor) | 40.90 ± 0.16 | 39.83 ± 0.03 | 1.3460 | 53.66 | +3.589 | Step 1,000 / 1,526 (1.53× fewer) | 236.3 / 288.9 s |
| `compiled_stage1_only` (embeddings only, `8.7s`) | 43.66 ± 0.36 | 42.52 ± 0.40 | 1.3699 | 59.98 | +2.761 | Step 1,200 / 1,526 (1.27× fewer) | 236.3 / 245.0 s |
| `compiled_stage2_only` (Q/K only, `70.4s`) | 44.62 ± 0.35 | 43.44 ± 0.47 | 1.3777 | 60.70 | +2.996 | Step 1,200 / 1,526 (1.27× fewer) | 236.8 / 307.2 s |
| `scratch` | 50.69 ± 0.80 | 49.50 ± 0.81 | 1.4254 | 75.32 | +1.830 | — | 235.8 / 235.8 s |
| `compiled_stage12_stop800` (standalone cosine) | 59.99 ± 0.78 | 58.49 ± 0.92 | 1.4864 | 58.49 | +1.165 | — | 125.3 / 195.4 s |
| `compiled_placebo_doc_shuffle` | 59.99 ± 2.78 | 59.54 ± 3.20 | 1.4925 | 86.52 | +0.605 | — | 236.8 / 385.0 s |

- **What v3.2 settles:**
  - **Both stages are independently large and additive:** `stage1_only` (`-6.98` test PPL in `8.7s` compile) + `stage2_only` (`-6.05` test PPL in `70.4s`) combine to **`-10.52` test PPL** (`38.98` vs `49.50`).
  - **Monotonic multi-donor scaling:** `1-donor Qwen2.5 (39.83)` → `3-fam (39.41)` → `4-fam (38.98)`.
  - **Compile-seed replication:** `compile_seed43` replicated strongly at `39.59 ± 0.18` (`+0.61` PPL above seed `42`, confirming compile-seed variance exceeds training-only std `±0.10`).
  - **Pre-train induction check (`diagnostic_only_not_enforced`):** step-0 gain was `+0.0024` (real) vs `+0.0050` (doc-shuffle placebo); post-training 3-seed mean induction gain reached `+3.669` vs `+1.830` scratch.
- **Historical v3.1 A100 controls** ([`results/track_a_v3_1_receipts.json`](results/track_a_v3_1_receipts.json)): Stage 3 (`V/O/MLP`) hurt (`compiled_real_full = 47.46` vs `stage12 = 38.97`), and `spectral_floor_m7` (`57.79`) lagged `scratch` (`49.64`). Diagnostic v3 ([`logs/track_a_v3_run_log.txt`](logs/track_a_v3_run_log.txt)) left non-Q/K frozen (`113.82`); restoring `requires_grad` in `try/finally` unlocked v3.1/v3.2.

### Track B v4.1 — Targeted In-Sample Fact Editing vs Norm-Matched Placebo (`NVIDIA A100-SXM4-40GB`, `1,268.02s`, `~1.90` CUs)

Receipt: [`results/track_b_v4_1_receipts.json`](results/track_b_v4_1_receipts.json) · Log: [`logs/track_b_v4_1_run_log.txt`](logs/track_b_v4_1_run_log.txt). `microsoft/phi-4` (`61.38%` overall) → `Qwen/Qwen2.5-3B-Instruct` (`53.37%` overall), `22` layers (`7..28`), **`0` gradients · `0` extra params**, mean factual `CKA_w = 0.7191`. Splits: `edit_train = 79` (`hf = 39` / `hh = 40`), `edit_unseen = 71`, `retain = 150`, `anchor = 150`.

**Honest positioning:** Track B v4.1 proves **targeted in-sample fact injection with null-space JSON preservation**, **NOT unseen knowledge generalization**.

| Arm | Overall (800) | McNemar `p` vs Base | `un400` | In-sample `edit_train` (79) | `hf` (39) / `hh` (40) | `edit_unseen` (71) | Retain (150) | Anchor (150) | CMS JSON | CMS F1 | Mean `dW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base` | 53.37% | — | 53.75% | 0.00% | 0.00% / 0.00% | 0.00% | 100.00% | 100.00% | 90.62% | 26.06% | 0.000 |
| `arm0b_base_fixed_format` | 52.50% | `0.5621` | 53.50% | 11.39% | — | 16.90% | 89.33% | 90.00% | — | — | — |
| **`arm2_imprint_lam2_real`** | **57.50%** | **`0.0224`** | 50.75% | **77.22%** | 74.36% / 80.00% | 23.94% | 88.67% | 83.33% | **87.50%** | 25.10% | **15.226** |
| `arm1_imprint_lam2_placebo` (unscaled) | 25.87% | `1.20e-27` | 25.75% | 18.99% | 20.51% / 17.50% | 30.99% | 25.33% | 22.67% | 0.00% | 0.00% | 4,798.280 |
| **`arm1b_imprint_lam2_norm_matched_placebo`** | **36.00%** | **`4.96e-14`** | 26.75% | 29.11% | 28.21% / 30.00% | 22.54% | 74.67% | 27.33% | **0.00%** | 0.00% | **15.226** |
| `arm3_imprint_lam5_real` | 56.63% | `0.0709` | 49.25% | 78.48% | 71.79% / 85.00% | 23.94% | 92.00% | 81.33% | 84.38% | 22.52% | 15.105 |
| **`arm2_half_edit_real`** (fit `hf`, hold out `hh`) | 56.50% | `0.0261` | 53.75% | 45.57% | **76.92% / 15.00%** | **15.49%** | 96.67% | 86.67% | 87.50% | 22.57% | 10.704 |

- **Norm-matched placebo defeated:** With exact per-layer Frobenius norm matching (`dW = 15.226`, max diff `5e-06`), real Imprint (`arm2`) beat `arm1b` on overall (`57.50%` vs `36.00%`; `+4.13 pp`, 95% CI `[+0.75, +7.50]`, `p=0.0224` vs base), in-sample `edit_train` (`77.22%` vs `29.11%`), anchor (`83.33%` vs `27.33%`), and CMS JSON (`87.50%` vs `0.00%`).
- **Unseen generalization cleanly disproved:** `arm2` `edit_unseen` (`23.94%`, `17/71`) matched norm-matched placebo (`22.54%`, `16/71`) and chance (`25%`). In `arm2_half_edit_real` (edited only on `hf = 39`), fitted items jumped to **`76.92%` (`30/39`)** while held-out `hh` sat at **`15.00%` (`6/40`)** and `edit_unseen` at **`15.49%` (`11/71`)**.
- **Prompt formatting ruled out:** `arm0b_base_fixed_format` scored `52.50%` (`-0.87 pp`, `p=0.5621`) with **`99.0%`** strict single-letter adherence (`100.0%` parseable, `55.0%` accuracy on `n=100` greedy sample).
- **Separate `lam=5` (`arm3`):** Do not blend with `lam=2`. Overall `56.63%` (`+3.25 pp`, 95% CI `[-0.13, +6.62]`, `p=0.0709`), `78.48%` in-sample edit, `84.38%` JSON, `22.52%` F1. Both `lam=2` and `lam=5` sit slightly below base on CMS JSON (`90.62%`) and F1 (`26.06%`).
- **Historical Track B v4 domain compile** ([`results/track_b_v4_receipts.json`](results/track_b_v4_receipts.json)): `arm4`/`arm5`/`arm6` all collapsed (`24.50%–28.50%`, `0.0%` JSON) and were omitted from v4.1. Prior v3 (`64.04%` in-sample same-family) and v3.1 (`lam=50` under-dosed) remain in `results/` and `logs/`.

## Historical v1 / v2 Baselines (What Failed Before v3)

See [`RESULTS_AND_LIMITS.md`](RESULTS_AND_LIMITS.md#what-failed-before-v3-why-naive-weight-banks-stalled) and [`docs/index.html`](docs/index.html) for the full tables (`Track A v2`, `Track A v1`, `Track B v1`). In short:
- Pure weight-bank borrowing tied random orthogonal noise (`49.03` 5-donor random vs `49.12` 11-donor `1/M`), and random warm-start captured `73%` of the v2 gain over scratch at `6.7×` slower training.
- On 32 CMS Medicare rules (`Track B v1`), solo `SFT+GRPO` (`44.45%` F1, `32/32` JSON) beat cross-family banks (`42.96%` F1, `30/32` strict). Measured greedy decode was `21.71–21.97 tok/s`.

## Verify Locally (< 60 Seconds)

```bash
python3 -m unittest discover -s tests -v
python3 colab/run_track_a_v3.py --dry-run-cpu
python3 colab/run_track_b_v4.py --dry-run-cpu
python3 scripts/build_report.py --check
python3 scripts/build_claims.py --check
python3 scripts/audit_public_repo.py
python3 cms_verifier/score_submission.py --gold cms_verifier/gold_eval_36.jsonl --baseline header_echo --markdown-card
```

## Repository Hygiene & Citations

- **Prior thread limits:** `@SethBurkart` had not published a paper or code repo as of 2026-12-18; the reported 15.7M 5-vs-11 donor gap was `0.09` PPL on a single seed (`35.72` vs `35.63`).
- **Counter-literature:** *Wiring Beats Blending* ([arXiv:2608.02829](https://arxiv.org/abs/2608.02829)) and *Capability Is Not in the Weights* (Mohamed Al Hajeri).
- **Data & IP policy:** Zero AMA CPT descriptions and zero PHI. Pinned donor SHAs and licenses live in [`DONORS.md`](DONORS.md).

Licensed under [Apache-2.0](LICENSE).
