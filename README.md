# FoldBank

Open-source cleanroom PyTorch implementation and falsifiable stress test of zero-inference-cost cross-family weight borrowing.

## What FoldBank Tests

FoldBank implements the aligned weight-bank mechanism described in [@SethBurkart's thread](https://x.com/SethBurkart/status/2130560866575847567), building on [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (`@viviencheng__` / Hazy Research) and [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint) (`@nickvernij` / Divergent Labs), and tests it across two coupled tracks:

1. **Track A (Multi-Seed WikiText-103 + Null Control):** 15.7M SwiGLU/RoPE Transformer (`25M` tokens, 3 seeds) comparing `Scratch`, **`FoldBank-Random`** (Frobenius-norm-matched Haar-random orthogonal matrices), `5 Real Donors` (`1/M` LR), `11 Real Donors` (`1/M` LR), and `11 Real Donors` (fixed LR overshoot check).
2. **Track B (Federal Medicare Clinical Rules):** `Qwen/Qwen2.5-3B-Instruct` in `bf16` on the Apache-2.0, SHA-256-locked [cms-medicare-policy-audit](https://github.com/jsharpe-8020/cms-medicare-policy-audit) verifier (`Cleaned-32 Clause-Only F1` + `blind_holdout_30_inputs.jsonl`), testing `SFT-only`, `SFT+GRPO`, `FoldBank-Random` (folded), and `FoldBank-CrossFamily` (folded to plain `Qwen2.5-3B-Instruct` with `0` extra parameters and `0%` latency overhead).

## Layer Equation & Exact Folding

```text
W_i = W_own + (lora_scale * B @ A) + g_i * Q_i @ sum_m U_m (sum_k alpha_{i,m,k} * diag(s_out) @ D_{m,k} @ diag(s_in))
```

1. **Word-ending hidden-state alignment (`foldbank/align.py`):** Runs 250 shared paragraphs through target and donor models one at a time, captures final-norm hidden states at the last subword of each whitespace word, and solves rectangular Orthogonal Procrustes `R_m = U V^T` via thin SVD.
2. **One-donor-at-a-time bank projection (`foldbank/project_bank.py`):** Rotates square residual weights (`R_m W R_m^T`) and packs intact highest-norm neurons for rectangular layers into `safetensors`, plus Frobenius-matched `random_orthogonal` and `shuffled_projection` controls.
3. **Exact linear collapse (`foldbank/fold.py`):** Sums all bank terms in `float64` back into plain `torch.nn.Linear` layers, removes all donor buffers, and runs `verify_exact_fold()` asserting `0` extra parameters and exact logit equivalence.

## Verify Locally (< 60 Seconds)

```bash
python3 -m unittest discover -s tests -v
python3 colab/run_track_a.py --dry-run-cpu
python3 colab/run_track_b.py --dry-run-cpu
python3 cms_verifier/score_submission.py --gold cms_verifier/gold_eval_36.jsonl --baseline header_echo --markdown-card
```

## Explicit Limits & Citations

- **Prior thread limits:** `@SethBurkart` had not published a paper or code repository as of 2026-12-17; the 15.7M 5-vs-11 donor gap reported there was `0.09` perplexity on a single seed (`35.72` vs `35.63`).
- **Counter-literature:** *Wiring Beats Blending* ([arXiv:2608.02829](https://arxiv.org/abs/2608.02829)) shows dense parameter blending destroys head/rotary structure relative to initialization + least-squares compensation, and *Capability Is Not in the Weights* (Mohamed Al Hajeri) demonstrates LM-head basis locking when transplanting foreign MLPs. FoldBank's `FoldBank-Random` control explicitly isolates optimization reparameterization from genuine donor transfer.
- **Data & IP policy:** Zero AMA CPT code descriptions and zero PHI are stored or redistributed. All Medicare LCD excerpts are public-domain federal CMS text; pinned donor SHAs and licenses live in [`DONORS.md`](DONORS.md).

Licensed under [Apache-2.0](LICENSE).
