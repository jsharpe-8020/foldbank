# FoldBank

Open-source cleanroom PyTorch implementation and falsifiable stress test of zero-overhead cross-family weight borrowing, gauge-free cross-family circuit compilation, and zero-gradient null-space weight editing.

**Provenance:** [`results/claims.json`](results/claims.json) · [`RESULTS_AND_LIMITS.md`](RESULTS_AND_LIMITS.md) · [`logs/`](logs/) (tracked run logs) · [`docs/index.html`](docs/index.html) (receipt-generated proof page).

## Attribution & What FoldBank Tests

- **Cross-family aligned weight-bank borrowing (`@SethBurkart`):** Procrustes-aligned parallel weight banks that fold back into base linear layers (`v1` / `v2` historical tracks below).
- **Representation alignment (`@viviencheng__` / Hazy Research, [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)):** Word-ending hidden-state alignment across heterogeneous tokenizers.
- **Zero-gradient null-space weight editing (`@nickvernij` / Divergent Labs, [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint)):** Closed-form Woodbury `W_down` imprinting under a background-key null-space lock (`Track B v3 / v3.1 / v4` below).
- **Gauge-free functional circuit compilation (`FoldBank v3.1`):** Symmetric `MAXVAR-GCCA` Lexical Rosetta embeddings + norm-bounded causal-KL `Q/K` attention-pattern compilation across 4 Apache-2.0 donor families (**0 wrapper modules**, **0 extra parameters**, plain PyTorch model at **1.0× native step time**; vLLM/Ollama serving export untested).

## Verified GPU Results

### Track A v3.1 — Small-Scale 15.8M WikiText-103 Result (`NVIDIA A100-SXM4-40GB`, `1,950.22s`, `~2.93` CUs)

Receipt: [`results/track_a_v3_1_receipts.json`](results/track_a_v3_1_receipts.json) · Log: [`logs/track_a_v3_1_run_log.txt`](logs/track_a_v3_1_run_log.txt).
`15,795,840 / 15,795,840` trainable parameters, **`0` wrapper modules**, **`0` extra parameters**, identical optimizer across 6 arms, 4 Apache-2.0 donors (`SmolLM2-360M`, `Qwen2.5-0.5B-Instruct`, `OLMo-2-0425-1B`, `granite-3.1-2b-instruct`), 3 training seeds (`42, 43, 44`; compile template fixed at seed `42`, so `±0.13` reflects training variance only), WikiText-103 (`8,192` BPE, `25M` tokens).

**Scope notes inline:** Stage 1+2 compile only **`~33%` of params** (`tok_emb` `3.15M` + `Q/K` `2.06M`); the remaining `~67%` (`V/O/MLP`) trains normally. "`1.91×` fewer training steps" is measured on a `64/128`-block checkpoint subset against `scratch`'s full-test final PPL (`49.64`); per-step wall-clock time is `1.0×` (`66.5s` vs `66.4s`), and compile/data-prep adds **`~752.7s` (`~12.5 min`)** overhead (`1,950.22s` wall − `1,197.52s` total train). Plain PyTorch `TinyTransformerLM`; vLLM/Ollama export untested.

| Arm | Families | Test PPL (mean ± std) | Mean bpb | Step-800 PPL (64-blk subset, 3-seed mean) | Final Ind. Gain (3-seed mean) | Reaches Scratch Final (128-blk subset) | Train s / Seed |
|---|---|---|---|---:|---:|---|---:|
| **`compiled_stage12_rosetta_attn`** | 4 | **38.97 ± 0.13** | **1.3380** | **43.96** | **+3.951** | **Step 800 / 1,526 (1.91× fewer steps)** | 66.5 s |
| **`compiled_real_no_smollm`** | 3 | **44.59 ± 0.15** | **1.3872** | 50.92 | +2.094 | Step 1,000 / 1,526 (1.53× fewer steps) | 66.5 s |
| **`compiled_real_full`** | 4 | **47.46 ± 0.44** | **1.4101** | 54.38 | +1.549 | Step 1,000 / 1,526 (1.53× fewer steps) | 66.5 s |
| `scratch` | 0 | 49.64 ± 0.95 | 1.4264 | 61.53 | +1.643 | — | 66.4 s |
| `spectral_floor_m7` (same singular vals) | 0 | 57.79 ± 2.25 | 1.4818 | 66.14 | +0.295 | 2/3 seeds subset-only (final worse) | 66.7 s |
| `compiled_placebo_doc_shuffle` | 4 | 61.63 ± 0.73 | 1.5055 | 69.71 | +0.248 | — | 66.6 s |

- **Early induction kill-gate footnote:** On seed `42` before training, `early_induction_gate` recorded `real_full = -0.0009` vs `placebo_doc_shuffle = +0.0106` (slightly negative and **not enforced**). Post-training 3-seed mean induction gain was `+3.951` (`stage12`) vs `+1.643` (`scratch`).
- **Stage & donor caveats:** Adding Stage 3 (`V/O/MLP`) hurt vs Stage 1+2 (`47.46` vs `38.97`). No single-donor or `Stage-1-only`/`Stage-2-only` ablation has been run yet (and 3-family full `44.59` beat 4-family full `47.46`).
- **Bug caught between v3 and v3.1:** Diagnostic Track A v3 ([`logs/track_a_v3_run_log.txt`](logs/track_a_v3_run_log.txt)) left non-`Q/K` weights frozen after `compile_attention_qk_bottom_up` (`stage12 = 113.82` vs `scratch = 49.64`); restoring `requires_grad` in `try/finally` + asserting `trainable_param_count == param_count` unlocked v3.1.

### Track B v3, v3.1 & v4 — Zero-Gradient Null-Space Clinical Compiler (`@nickvernij`'s *Plato's Imprint*)

#### Track B v4 — Cross-Family `Phi-4` → `Qwen2.5-3B-Instruct` (`NVIDIA A100-SXM4-40GB`, `2,131.05s`, `~3.20` CUs)

Receipt: [`results/track_b_v4_receipts.json`](results/track_b_v4_receipts.json) · Log: [`logs/track_b_v4_run_log.txt`](logs/track_b_v4_run_log.txt). `22` layers (`7..28`), `fit = 170` both-correct train items (`retain` reports first `150`), `edit_train = 79` (**in-sample**, base `0/79` by selection), `edit_unseen = 71`, `anchor = 150`, `8,000` aligned word-ending token positions. Mean `CKA_w`: `factual = 0.7191` vs `domain_word_end = 0.3129`.

| Arm | Overall (800) | `un400` | In-sample `edit_train` (79) | Reworded `rw` | Permuted `pm` | `edit_unseen` (71) | Retain (150) | Anchor (150) | CMS JSON | CMS F1 | Neg. Flips | Mean `dW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base` | 53.37% | 53.75% | 0.0% | 13.92% | 22.78% | 0.0% | 100.0% | 100.0% | 90.62% | 26.06% | 15.62% | 0.00 |
| `arm1_imprint_lam2_placebo` | 25.87% | 25.75% | 18.99% | 22.78% | 24.05% | 30.99% | 25.33% | 22.67% | 0.0% | 0.0% | 0.0% | 4,798.28 |
| `arm2_imprint_lam2_real` | **57.50%** | 50.75% | 77.22% | 29.11% | 17.72% | 23.94% | 88.67% | 83.33% | 87.50% | 25.10% | 12.50% | 15.23 |
| `arm3_imprint_lam5_real` | 56.63% | 49.25% | **78.48%** | **32.91%** | 13.92% | 23.94% | 92.00% | 81.33% | 84.38% | 22.52% | 12.50% | 15.11 |
| `arm4_domain_oproj_placebo` | 24.50% | 25.25% | 21.52% | 21.52% | 21.52% | 14.08% | 26.67% | 28.67% | 0.0% | 0.0% | 0.0% | 3,580.19 |
| `arm5_domain_oproj_real` | 27.75% | 26.25% | 17.72% | 30.38% | 27.85% | 29.58% | 36.00% | 32.00% | 0.0% | 0.0% | 0.0% | 404.00 |
| `arm6_domain_hybrid_real` | 28.50% | 28.25% | 26.58% | 29.11% | 31.65% | 29.58% | 32.67% | 28.67% | 0.0% | 0.0% | 0.0% | 162.46 |

- **Separated arms (do not blend):**
  - **`lam=2` (`arm2`):** `57.50%` overall (`+33/800` vs `53.37%` base), `77.22%` **in-sample edit recovery (79 training items)**, `29.11%` reworded, `87.50%` CMS JSON, `25.10%` CMS F1.
  - **`lam=5` (`arm3`):** `56.63%` overall, `78.48%` **in-sample edit recovery (79 training items)**, `32.91%` reworded, `84.38%` CMS JSON, `22.52%` CMS F1.
- **Key limits inline:** Both arms are slightly **below base** on CMS JSON (`90.62%`), CMS F1 (`26.06%`), option permutation (`22.78%`), and unseen accuracy (`un400`: `50.75%`/`49.25%` vs `53.75%` base — did not improve). Shuffled placebo `arm1` had mean update norm `dW = 4,798.28` vs `15.23` for `arm2` (**`~315×` larger**), making it a destructive-edit control rather than a norm-matched null. Per-item MedMCQA predictions were not saved in v4 (added in `colab/run_track_b_v4.py` for future runs).

#### Track B v3 (In-Sample, `NVIDIA L4`) & v3.1 (Under-Dosed Held-Out, `NVIDIA A100`)

- **v3** ([`logs/track_b_v3_run_log.txt`](logs/track_b_v3_run_log.txt)): same-family `Qwen2.5-7B → Qwen2.5-3B` hit `64.04%` in-sample edit recovery (`57/89`), `59.50%` overall vs `53.33%` base, `78.12%` CMS JSON (below `90.62%` base).
- **v3.1** ([`logs/track_b_v3_1_run_log.txt`](logs/track_b_v3_1_run_log.txt)): `lam=50, beta=0.25` was under-dosed (`edit_train = 1.3%–4.8%`); `edit_heldout` (`4.0%–4.8%`) did not beat shuffled placebo (`10.7%`).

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
