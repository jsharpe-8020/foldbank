# FoldBank

Open-source cleanroom PyTorch implementation and falsifiable stress test of zero-inference-cost cross-family weight borrowing.

## What FoldBank Tests

FoldBank implements the aligned weight-bank mechanism described in [@SethBurkart's thread](https://x.com/SethBurkart/status/2130560866575847567), building on [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (`@viviencheng__` / Hazy Research) and [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint) (`@nickvernij` / Divergent Labs), and tests it against matched random-orthogonal placebo controls:

1. **Track A v2 (Closed-Gap WikiText-103 + Warm-Start Decomposition):** `15.8M` 7-layer SwiGLU/RoPE Transformer (`8,192` BPE, `25M` tokens, `80.1%` of parameters inside `49` hooked Transformer linear matrices across all 7 projections: `q/k/v/o/gate/up/down_proj`), `\n`-sink + damped-whitened Procrustes (`whiten_alpha = 1.0, whiten_gamma = 0.01`), testing **both** pure bank borrowing (`warm_start = False`) and intact head/neuron warm-start (`warm_start = True`) against Frobenius-norm-matched `random_orthogonal` placebos across 3 seeds.
2. **Track B (Federal Medicare Clinical Rules):** `Qwen/Qwen2.5-3B-Instruct` in `bf16` on the Apache-2.0, SHA-256-locked [cms-medicare-policy-audit](https://github.com/jsharpe-8020/cms-medicare-policy-audit) verifier (`Cleaned-32 Clause-Only F1` + `blind_holdout_30_inputs.jsonl`), testing `SFT-only`, `SFT+GRPO`, `FoldBank-Random` (folded), and `FoldBank-CrossFamily` (folded to plain `Qwen2.5-3B-Instruct` with `0` extra parameters and `0%` latency overhead).

## Verified A100 Results

All runs executed on `NVIDIA A100-SXM4-40GB` (`status: verified_gpu_run`, `0` extra parameters after `float64` fold, `max_abs_diff = 0.0`).

### Track A v2 (Closed-Gap 15.8M WikiText-103, 25M Tokens, 49 Hooked Layers, All 7 Projections)

19/19 A100 runs folded cleanly (`max_abs_diff = 0.00e+00`, `0` extra inference parameters). All 11 donors aligned cleanly (`PR_a = 10.57`, `PR_d = 9.85–155.80`, `CKA_w = 0.486–0.664`).

| Arm | Donors | Bank LR | Warm-Start | Seeds | Test PPL (mean ± std) | Mean bpb | Train Time/Run |
|---|---|---|---|---:|---|---|---:|
| `scratch` | 0 | — | No | 3 | **50.41** ± 0.90 | 1.4320 | 67.6 s |
| `random_orthogonal_5` (Placebo) | 5 | `inv_m` | No | 3 | **49.03** ± 0.85 | 1.4219 | 466.0 s |
| `real_donors_5` | 5 | `inv_m` | No | 3 | **49.24** ± 0.52 | 1.4235 | 457.6 s |
| `real_donors_11_inv_m` | 11 | `inv_m` | No | 3 | **49.12** ± 0.78 | 1.4225 | 484.5 s |
| `real_donors_11_fixed_lr` | 11 | `fixed` | No | 1 (`42`) | **47.56** | 1.4108 | 483.3 s |
| `random_orthogonal_5_warmstart` (Placebo) | 5 | `inv_m` | Yes | 3 | **48.17** ± 0.73 | 1.4154 | 454.9 s |
| `real_donors_5_warmstart` | 5 | `inv_m` | Yes | 3 | **47.33** ± 0.87 | 1.4090 | 453.9 s |

- **Pure bank borrowing still fails the placebo test:** Even with all 4 recipe gaps closed, `real_donors_5` (`49.24`) and `real_donors_11_inv_m` (`49.12`) did not beat `random_orthogonal_5` (`49.03`), and `real_donors_11_fixed_lr` (`47.56` on seed 42) beat `1/M` (`49.58` on seed 42) by `-2.02` PPL (the opposite of the thread's `1/M` claim).
- **Warm-start decomposition (73% optimization geometry / 27% donor delta):** `real_donors_5_warmstart` improved mean perplexity by `-3.08` (`−6.1%`) over `scratch`, yet the zero-knowledge `random_orthogonal_5_warmstart` placebo already captured **`−2.24` (`73%`)** of that gain. Real donors added a seed-noisy **`−0.84` (`27%`)** over random warm-start (`−1.99, −0.82, +0.29` across seeds 42/43/44, overlapping ±1 SD), while routing a 3-seed mean of **`66.2%`** (`69.0%` on seed 42) of borrowed Frobenius norm back to the anchor model (`HuggingFaceTB/SmolLM2-360M`, `CKA_w = 1.000`) and running `6.7×` slower during training (`453.9s` vs `67.6s`).

### Track A v1 (Baseline 15.7M WikiText-103, 50,257 GPT-2 Vocab, `o_proj` + `down_proj`, Historical)

| Arm | Donors | Bank LR | Seeds | Test PPL (mean ± std) | Fold Forward Speedup |
|---|---|---|---|---|---|
| `scratch` | 0 | `inv_m` | 42, 43, 44 | **169.68** ± 0.92 | baseline (~30.3k tok/s) |
| `random_orthogonal_5` (Null) | 5 | `inv_m` | 42, 43, 44 | **157.94** ± 0.64 | ~2.06k → **31.3k tok/s** (~15×) |
| `real_donors_5` | 5 | `inv_m` | 42, 43, 44 | **158.96** ± 0.64 | ~2.06k → **30.7k tok/s** (~15×) |
| `real_donors_11_inv_m` | 11 | `inv_m` | 42, 43, 44 | **162.77** ± 0.69 | ~1.06k → **30.8k tok/s** (~29×) |
| `real_donors_11_fixed_lr` | 11 | `fixed` | 42 | **161.09** | ~1.07k → **30.9k tok/s** (~29×) |

### Track B: Qwen2.5-3B-Instruct (`bf16`) on Federal CMS Medicare Rules

| Arm | SFT / GRPO | Cleaned-32 Clause F1 (95% CI) | Frozen-36 F1 | Greedy Decode | Fold Forward Speedup |
|---|---|---|---|---|---|
| `arm1a_sft_only` | 120 / 0 | **42.51%** (37.3%–47.4%) | 42.15% | 21.71 tok/s | 43.1 → ~150 tok/s (`0` extra params) |
| `arm1b_sft_grpo` | 120 / 40 | **44.45%** (39.5%–48.1%) | **44.77%** | 21.97 tok/s | 43.1 → ~150 tok/s (`0` extra params) |
| `arm2_foldbank_random` (Null) | 120 / 40 | **43.63%** (37.9%–47.5%) | 43.03% | 21.96 tok/s | 3.6 → ~150 tok/s (~41×, `0` extra) |
| `arm3_foldbank_crossfamily` | 120 / 40 | **42.96%** (36.2%–47.1%) | 43.77% | 21.80 tok/s | 3.6 → ~150 tok/s (~41×, `0` extra) |

- **Healthcare & null-control result:** Full `bf16` SFT+GRPO reached **44.45% Cleaned-32 F1** with **100% valid JSON** (ahead of the prior 4-bit `41.1%` baseline), while `FoldBank-CrossFamily` (`42.96%`, **93.8% JSON valid** / `6.2%` broken schema) did not beat `FoldBank-Random` (`43.63%`, `100%` JSON) or `SFT+GRPO` (`44.45%`), with overlapping 95% CIs and near-identical Frobenius routing (`Phi-3.5-mini` slot `64.5%` vs `rand_2` `64.6%`).
- **Track B v2 status:** `\n`-sink + damped-whitened Procrustes alignment across all 7 projections (`84` tensors/donor) completed cleanly on A100 (`Qwen2.5-3B` anchor `PR_a = 19.55`; `Mistral-7B-v0.3 CKA_w = 0.510`, `BioMistral-7B = 0.460`, `Phi-3.5-mini = 0.455`, `Granite-3.1-2B = 0.353`), and [run_track_b_v2.py](colab/run_track_b_v2.py) is patched and CPU-verified for optional closed-gap Medicare reruns.

## Layer Equation & Exact Folding

```text
W_i = W_own + (lora_scale * B @ A) + g_i * Q_i @ sum_m U_m (sum_k alpha_{i,m,k} * diag(s_out) @ D_{m,k} @ diag(s_in))
```

1. **Word-ending hidden-state alignment (`foldbank/align.py`):** Prepends a `"\n"` attention-sink prefix on `\n`-sensitive architectures, captures final-norm hidden states at the last subword of each whitespace word, and solves damped-whitened Orthogonal Procrustes `R_m = U V^T`.
2. **All-7 projection & intact warm-start (`foldbank/project_bank.py`):** Extracts both standard and fused QKV/GateUp matrices across all 7 linear projections (`q/k/v/o/gate/up/down_proj`), keeps attention heads and SwiGLU neuron triplets intact, and optionally packs donor slices side-by-side into `W_own`.
3. **Exact linear collapse (`foldbank/fold.py`):** Uses batched low-rank Woodbury Cayley rotations during training and collapses all bank terms in `float64` into plain `torch.nn.Linear` layers with `0` extra parameters (`max_abs_diff = 0.0`).

## Verify Locally (< 60 Seconds)

```bash
python3 -m unittest discover -s tests -v
python3 colab/run_track_a_v2.py --dry-run-cpu
python3 colab/run_track_b_v2.py --dry-run-cpu
python3 scripts/audit_public_repo.py
python3 cms_verifier/score_submission.py --gold cms_verifier/gold_eval_36.jsonl --baseline header_echo --markdown-card
```

## Explicit Limits & Citations

- **Prior thread limits:** `@SethBurkart` had not published a paper or code repository as of 2026-12-18; the 15.7M 5-vs-11 donor gap reported there was `0.09` perplexity on a single seed (`35.72` vs `35.63`).
- **Counter-literature:** *Wiring Beats Blending* ([arXiv:2608.02829](https://arxiv.org/abs/2608.02829)) shows dense parameter blending destroys head/rotary structure relative to initialization + least-squares compensation, and *Capability Is Not in the Weights* (Mohamed Al Hajeri) demonstrates LM-head basis locking when transplanting foreign MLPs.
- **Data & IP policy:** Zero AMA CPT code descriptions and zero PHI are stored or redistributed. All Medicare LCD excerpts are public-domain federal CMS text; pinned donor SHAs and licenses live in [`DONORS.md`](DONORS.md).

Licensed under [Apache-2.0](LICENSE).
