# FoldBank

Open-source cleanroom PyTorch implementation and falsifiable stress test of zero-overhead cross-family weight borrowing, gauge-free cross-family circuit compilation, and zero-gradient null-space weight editing.

## Attribution & What FoldBank Tests

FoldBank cleanly separates and tests three distinct lines of work against matched null controls:

- **Cross-family aligned weight-bank borrowing (`@SethBurkart`):** Procrustes-aligned parallel weight banks that fold back into base linear layers (`v1` / `v2` historical tracks below).
- **Representation alignment (`@viviencheng__` / Hazy Research, [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)):** Word-ending hidden-state alignment across heterogeneous tokenizers.
- **Zero-gradient null-space weight editing (`@nickvernij` / Divergent Labs, [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint)):** Closed-form Woodbury `W_down` imprinting under a background-key null-space lock (`Track B v3 / v3.1 / v4` below).
- **Gauge-free functional circuit compilation (`FoldBank v3.1`, new):** Symmetric `MAXVAR-GCCA` Lexical Rosetta embeddings + norm-bounded causal-KL `Q/K` attention-pattern compilation across 4 distinct Apache-2.0 model families with **no single anchor**, **0 wrapper modules**, **0 extra parameters**, and **1.0× native training speed** (`Track A v3.1` below).

## Verified GPU Results

### Track A v3.1 — Breakthrough (`NVIDIA A100-SXM4-40GB`, `1,950.22s`, `~2.93` CUs)

Receipt: [`results/track_a_v3_1_receipts.json`](results/track_a_v3_1_receipts.json). `15,795,840 / 15,795,840` trainable parameters, **`0` wrapper modules**, **`0` extra parameters**, identical optimizer across all 6 arms (`embed_warmup_scale = 1.0`), 4 distinct Apache-2.0 donor families (`SmolLM2-360M`, `Qwen2.5-0.5B-Instruct`, `OLMo-2-0425-1B`, `granite-3.1-2b-instruct`, no single anchor, `8,221` aligned words each), 3 seeds (`42, 43, 44`), WikiText-103 (`8,192` BPE, `25M` tokens):

| Arm | Families | Test PPL (mean ± std) | Mean bpb | Step-800 PPL | Final Ind. Gain | Beats Scratch Final @ | Wall Clock / Seed |
|---|---|---|---|---:|---:|---|---:|
| **`compiled_stage12_rosetta_attn`** | 4 | **38.97 ± 0.13** | **1.3380** | **43.6** | **+3.683** | **Step 800 / 1,526 (1.91×)** | 66.5 s |
| **`compiled_real_no_smollm`** | 3 | **44.59 ± 0.15** | **1.3872** | 50.7 | +2.039 | Step 1,000 / 1,526 (1.53×) | 66.5 s |
| **`compiled_real_full`** | 4 | **47.47 ± 0.44** | **1.4101** | 54.6 | +1.301 | Step 1,000 / 1,526 (1.53×) | 66.5 s |
| `scratch` | 0 | 49.64 ± 0.95 | 1.4264 | 59.7 | +2.081 | — | 66.4 s |
| `spectral_floor_m7` (same singular vals) | 0 | 57.79 ± 2.25 | 1.4818 | 67.4 | +0.194 | — | 66.7 s |
| `compiled_placebo_doc_shuffle` | 4 | 61.63 ± 0.73 | 1.5055 | 68.7 | +0.258 | — | 66.6 s |

- **Every real compiled arm beat `scratch`, `spectral_floor_m7`, and `compiled_placebo_doc_shuffle` on 3/3 seeds.**
- **`compiled_stage12_rosetta_attn`** (`MAXVAR-GCCA` Lexical Rosetta embeddings + norm-bounded gauge-free `Q/K` attention routing) beat `scratch` by **`−10.68` PPL (`−21.5%`)**, `spectral_floor_m7` by **`−18.83` PPL**, and `compiled_placebo_doc_shuffle` by **`−22.67` PPL** — reaching `scratch`'s final quality in **52% of the steps (`1.91×` fewer tokens)** and forming stronger induction heads (`+3.683` vs `+2.081`).
- **Stage ablation:** Adding Stage 3 MLP/V/O compilation hurt vs Stage 1+2 (`47.47` vs `38.97`), isolating **representation-frame + attention-routing compilation** as the load-bearing mechanism.
- **Bug caught & fixed between v3 and v3.1:** In diagnostic Track A v3 ([`results/track_a_v3_receipts.json`](results/track_a_v3_receipts.json)), `compile_attention_qk_bottom_up` froze every layer parameter except `q_proj`/`k_proj` without restoring `requires_grad` (`stage12 = 113.82`, `real_full = 117.19`, `placebo = 133.07`, `spectral = 191.00`, `scratch = 49.64`). Restoring `requires_grad` in `try/finally` + bounding `Q/K` weight std (`max_std_mult = 2.5`, cosine `AdamW lr = 1e-2`) + asserting `trainable_param_count == param_count` produced the v3.1 jump.

### Track B v3 & v3.1 — Zero-Gradient Null-Space Clinical Compiler (`@nickvernij`'s *Plato's Imprint* / AlphaEdit)

Tests closed-form `float64` Woodbury `W_down` imprinting on `Qwen/Qwen2.5-3B-Instruct` (`0` gradients, `0` extra serving parameters) against closed-book `openlifescienceai/medmcqa` validation items and the untouched Apache-2.0 [cms-medicare-policy-audit](https://github.com/jsharpe-8020/cms-medicare-policy-audit) verifier (`Cleaned-32 Strict`).

#### Track B v3 — In-Sample Imprinting (`NVIDIA L4`, `2,000.04s`, `~0.89` CUs)

Receipt: [`results/track_b_v3_receipts.json`](results/track_b_v3_receipts.json). `beta = 0.5, lam = 10.0, mu = 1.0, json_weight = 2.0`, layers `7..28`, selected donor `Qwen/Qwen2.5-7B-Instruct` (`same_family_ref`, `55.17%` vs 3B `53.33%`; cross-family `Mistral-7B-v0.3` `47.67%` and `BioMistral-7B` `43.67%` scored below 3B overall):

| Arm | Overall MedMCQA | Edit Rec. (in-sample, 89) | Retain (150) | Anchor (150) | CMS JSON | CMS F1 | Neg. Flips |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_qwen25_3b` | 53.33% | 0.0% (0/89) | 100.0% | 100.0% | 90.62% | 26.83% | 15.62% |
| `nullspace_shuffled_placebo` | 24.17% | 24.72% (22/89) | 18.0% | 26.67% | 0.0% | 0.0% | 0.0% |
| **`nullspace_imprint_real`** | **59.50%** | **64.04% (57/89)** | **84.0%** | **95.33%** | **78.12%** | 18.87% | **9.38%** |

- **Caveats:** `64.04%` edit recovery is **in-sample memory imprinting** (not held-out generalization), used a same-family donor, and ran on `NVIDIA L4`.

#### Track B v3.1 — Positive-Headroom Cross-Family Donors + Held-Out Split (`NVIDIA A100-SXM4-40GB`, `1,412.17s`, `~2.12` CUs)

Receipt: [`results/track_b_v3_1_receipts.json`](results/track_b_v3_1_receipts.json). All 5 ungated donors ran (`n = 800` MedMCQA): `microsoft/phi-4` (**`61.38%`, `+8.00 pp`, `150` donor-only**), `Qwen2.5-7B-Instruct` (`58.00%`, `+4.63 pp`), `aaditya/Llama3-OpenBioLLM-8B` (`57.63%`, `+4.25 pp`, `136` donor-only), `NousResearch/Hermes-3-Llama-3.1-8B` (`55.50%`, `+2.13 pp`), `mistralai/Mistral-Nemo-Instruct-2407` (`52.62%`, `−0.75 pp`). Conservative dose (`beta = 0.25, lam = 50.0, mu = 2.0, json_weight = 4.0`, layers `12..23`, left-padded batched `~55s/arm`, 50/50 alternating `edit_train` / `edit_heldout`):

| Arm | Donors | Overall | `edit_train` | `edit_heldout` | Retain | Anchor | CMS JSON | CMS F1 | Neg. Flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base_qwen25_3b` | — | 53.37% | 0.0% | 0.0% | 100.0% | 100.0% | 90.6% | 26.1% | 15.6% |
| `arm1_cross_family_shuffled_placebo` | `phi-4` | 53.63% | 6.7% | 10.7% | 96.0% | 98.0% | 90.6% | 24.6% | 15.6% |
| `arm2_cross_family_imprint_real` | `phi-4` | 54.25% | 1.3% | 4.0% | 100.0% | 98.0% | 75.0% | 22.2% | 6.2% |
| `arm3_same_family_imprint_ref` | `Qwen2.5-7B` | 53.50% | 4.8% | 0.0% | 100.0% | 99.3% | 84.4% | 21.8% | 21.9% |
| `arm4_multi_family_fusion_real` | `phi-4` + `OpenBioLLM-8B` | 54.13% | 2.4% | 4.8% | 99.3% | 97.3% | 81.2% | 19.6% | 18.8% |

- **Honest limit:** `lam = 50.0, beta = 0.25` was under-dosed (`delta_w_frob = 4.22–6.60`, `edit_train = 1.3%–4.8%`), and **`edit_heldout` (`4.0%–4.8%`) did not beat shuffled placebo (`10.7%`)**. Zero-gradient Woodbury imprinting is verified **in-sample** (`64.04%` at `beta = 0.5, lam = 10.0`), while **held-out cross-question generalization remains unproven**.

#### Track B v4 — Two-Sided Whitened-Spectrum Procrustes + Scale-Invariant Ridge & Domain Compile (`NVIDIA A100-SXM4-40GB`, `2,131.05s`, `~3.20` CUs)

Receipt: [`results/track_b_v4_receipts.json`](results/track_b_v4_receipts.json). Cross-family `microsoft/phi-4` (`2db69c1c3e91`, `61.38%`, `+8.00 pp`) → `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993`, `53.37%`), `22` layers (`7..28`), `edit_train = 79`, `edit_unseen = 71`, `retain = 150`, `anchor = 150`, `8,000` aligned word-ending tokens. Mean `CKA_w`: **`factual = 0.7191`** vs **`domain_word_end = 0.3129`**. Exact two-sided whitened-spectrum Procrustes + scale-invariant ridge floor (`eye_frac = 0.05`) tested both factual Woodbury edits (`arm1–arm3`) and overdetermined `N = 8,000` word-ending domain compiles (`arm4–arm6`, `rank = 64`):

| Arm | Overall (800) | `un400` | `edit_train` (79) | Reworded `rw` | Permuted `pm` | `edit_unseen` (71) | Retain (150) | Anchor (150) | CMS JSON | CMS F1 | Neg. Flips | Mean `dW` | Edit Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base` | 53.37% | 53.75% | 0.0% | 13.92% | 22.78% | 0.0% | 100.0% | 100.0% | 90.62% | 26.06% | 15.62% | 0.0 | 0.0s |
| `arm1_imprint_lam2_placebo` | 25.87% | 25.75% | 18.99% | 22.78% | 24.05% | 30.99% | 25.33% | 22.67% | 0.0% | 0.0% | 0.0% | 4,798.28 | 103.84s |
| **`arm2_imprint_lam2_real`** | **57.50%** | 50.75% | **77.22%** | **29.11%** | 17.72% | 23.94% | 88.67% | 83.33% | **87.50%** | **25.10%** | **12.50%** | 15.23 | 103.87s |
| **`arm3_imprint_lam5_real`** | **56.63%** | 49.25% | **78.48%** | **32.91%** | 13.92% | 23.94% | **92.00%** | 81.33% | 84.38% | 22.52% | **12.50%** | 15.11 | 103.86s |
| `arm4_domain_oproj_placebo` | 24.50% | 25.25% | 21.52% | 21.52% | 21.52% | 14.08% | 26.67% | 28.67% | 0.0% | 0.0% | 0.0% | 3,580.19 | 166.00s |
| `arm5_domain_oproj_real` | 27.75% | 26.25% | 17.72% | 30.38% | 27.85% | 29.58% | 36.00% | 32.00% | 0.0% | 0.0% | 0.0% | 404.00 | 165.85s |
| `arm6_domain_hybrid_real` | 28.50% | 28.25% | 26.58% | 29.11% | 31.65% | 29.58% | 32.67% | 28.67% | 0.0% | 0.0% | 0.0% | 162.46 | 373.35s |

- **What worked (cross-family, zero gradients):** Fixing the rotation and ridge floor lifted `mean_delta_w_frob` from `4.22–6.60` (v3.1) to `15.11–15.23`. Across completely different model families and tokenizers (`Phi-4` → `Qwen2.5-3B`), **`arm2` lifted overall MedMCQA to `57.50%` (`+4.13 pp`), `edit_train` to `77.22%`, and reworded-stem paraphrase survival to `29.11%` (`+15.19 pp` vs `13.92%` base)** while keeping CMS JSON at `87.50%`, F1 at `25.10%`, and lowering negation flips (`15.62% → 12.50%`). **`arm3` reached `78.48%` `edit_train`, `32.91%` reworded paraphrase (`+18.99 pp`), and `92.00%` retain.** Both shuffled placebos (`arm1`, `arm4`) collapsed to `24.5%–25.9%` with `0.0%` JSON.
- **Exact boundaries:**
  1. **Option-permutation boundary:** `pm` dropped below base (`13.92%–17.72%` vs `22.78%` base), showing the edit tracks stem-to-letter routing rather than option-invariant clinical reasoning.
  2. **Net unseen boundary:** Even though `edit_unseen` rose to `23.94%`, anchor slippage (`81.33%–83.33%`) pulled overall `un400` to `49.25%–50.75%` vs `53.75%` base — so **no net unseen-question gain yet**.
  3. **Overdetermined word-ending domain compile (`arm5`, `arm6`) = clean negative:** Word-ending token states across disparate tokenizers aligned far worse (`CKA_w = 0.3129` vs `0.7191` factual), and omitting general-knowledge background keys over-dosed the update (`dW = 162.46–404.00`), collapsing accuracy to `27.75%–28.50%` with `0.0%` JSON.

---

## Historical v1 / v2 Baselines (Why Weight-Bank Borrowing Stalled)

### Track A v2 (Closed-Gap 15.8M WikiText-103, 25M Tokens, 49 Hooked Layers, All 7 Projections)

19/19 A100 runs folded cleanly (`max_abs_diff = 0.0`, `0` extra inference parameters). All 11 donors aligned (`PR_a = 10.57`, `PR_d = 9.85–155.80`, `CKA_w = 0.486–0.664`):

| Arm | Donors | Bank LR | Warm-Start | Seeds | Test PPL (mean ± std) | Mean bpb | Train Time/Run |
|---|---|---|---|---:|---|---|---:|
| `scratch` | 0 | — | No | 3 | 50.41 ± 0.90 | 1.4320 | 67.6 s |
| `random_orthogonal_5` (Placebo) | 5 | `inv_m` | No | 3 | 49.03 ± 0.85 | 1.4219 | 466.0 s |
| `real_donors_5` | 5 | `inv_m` | No | 3 | 49.24 ± 0.52 | 1.4235 | 457.6 s |
| `real_donors_11_inv_m` | 11 | `inv_m` | No | 3 | 49.12 ± 0.78 | 1.4225 | 484.5 s |
| `real_donors_11_fixed_lr` | 11 | `fixed` | No | 1 (`42`) | 47.56 | 1.4108 | 483.3 s |
| `random_orthogonal_5_warmstart` (Placebo) | 5 | `inv_m` | Yes | 3 | 48.17 ± 0.73 | 1.4154 | 454.9 s |
| `real_donors_5_warmstart` | 5 | `inv_m` | Yes | 3 | 47.33 ± 0.87 | 1.4090 | 453.9 s |

- Pure weight-bank borrowing tied random-orthogonal noise (`49.03` on 5-donor random vs `49.12` on 11-donor `1/M`; no 11-donor random control was run; 1-seed `fixed` LR `47.56` beat `inv_m` `49.58`).
- Warm-start noise split: random warm-start captured **`−2.24` of `−3.08` (`73%`)** of the gain over `scratch` at `6.7×` slower training (`453.9s` vs `67.6s`).

### Track A v1 (Baseline 15.7M WikiText-103, 50,257 GPT-2 Vocab, `o_proj` + `down_proj`)

| Arm | Donors | Bank LR | Seeds | Test PPL (mean ± std) | Folded Prefill Speed |
|---|---|---|---|---|---|
| `scratch` | 0 | `inv_m` | 42, 43, 44 | 169.68 ± 0.92 | baseline (~30.3k tok/s) |
| `random_orthogonal_5` (Null) | 5 | `inv_m` | 42, 43, 44 | 157.94 ± 0.64 | ~2.06k → 31.3k tok/s |
| `real_donors_5` | 5 | `inv_m` | 42, 43, 44 | 158.96 ± 0.64 | ~2.06k → 30.7k tok/s |
| `real_donors_11_inv_m` | 11 | `inv_m` | 42, 43, 44 | 162.77 ± 0.69 | ~1.06k → 30.8k tok/s |
| `real_donors_11_fixed_lr` | 11 | `fixed` | 42 | 161.09 | ~1.07k → 30.9k tok/s |

### Track B v1 (`Qwen2.5-3B-Instruct`, `bf16`, Federal CMS Medicare Rules)

| Arm | SFT / GRPO | Cleaned-32 Clause F1 (95% CI) | Frozen-36 F1 | Raw `json.loads` | Strict Schema | Greedy Decode (`gen_tok_s`) |
|---|---|---|---|---:|---:|---:|
| `arm1a_sft_only` | 120 / 0 | 42.51% (37.3%–47.4%) | 42.15% | 32/32 | 100.0% | 21.71 tok/s |
| `arm1b_sft_grpo` | 120 / 40 | **44.45%** (39.5%–48.1%) | **44.77%** | 32/32 | 100.0% | 21.97 tok/s |
| `arm2_foldbank_random` (Null) | 120 / 40 | 43.63% (37.9%–47.5%) | 43.03% | 32/32 | 100.0% | 21.96 tok/s |
| `arm3_foldbank_crossfamily` | 120 / 40 | 42.96% (36.2%–47.1%) | 43.77% | 31/32 (96.9%) | 93.8% (30/32) | 21.80 tok/s |

- All folded arms collapsed in `float64` back to plain `Qwen2.5-3B-Instruct` (`0` extra params, `max_abs_diff = 0.0`). On the 30 matched valid-JSON rows, `arm2_foldbank_random` (`0.4965` F1, `0.7807` reward) still beat `arm3_foldbank_crossfamily` (`0.4583` F1, `0.7690` reward). *(Earlier draft docs mistakenly quoted uncached 7-token prefill latency ratios as live vLLM/Ollama decoding speedups; actual measured greedy decode was `21.71–21.97 tok/s`.)*

## Verify Locally (< 60 Seconds)

```bash
python3 -m unittest discover -s tests -v
python3 colab/run_track_a_v3.py --dry-run-cpu
python3 colab/run_track_b_v4.py --dry-run-cpu
python3 scripts/audit_public_repo.py
python3 cms_verifier/score_submission.py --gold cms_verifier/gold_eval_36.jsonl --baseline header_echo --markdown-card
```

## Explicit Limits & Citations

- **Prior thread limits:** `@SethBurkart` had not published a paper or code repository as of 2026-12-18; the 15.7M 5-vs-11 donor gap reported there was `0.09` perplexity on a single seed (`35.72` vs `35.63`).
- **Counter-literature:** *Wiring Beats Blending* ([arXiv:2608.02829](https://arxiv.org/abs/2608.02829)) and *Capability Is Not in the Weights* (Mohamed Al Hajeri).
- **Data & IP policy:** Zero AMA CPT code descriptions and zero PHI are stored or redistributed. All Medicare LCD excerpts are public-domain federal CMS text; pinned donor SHAs and licenses live in [`DONORS.md`](DONORS.md).

Licensed under [Apache-2.0](LICENSE).
