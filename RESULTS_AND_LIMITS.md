# Results and Limits — FoldBank

Public companion to `README.md`, `docs/index.html`, `results/claims.json`, and `logs/`. Every caveat that affects how a reader should interpret a number is listed here and repeated next to that number in `README.md` and `docs/index.html`.

## Provenance

- Tracked run logs live in `logs/` (`track_a_v2_run_log.txt`, `track_a_v3_run_log.txt`, `track_a_v3_1_run_log.txt`, `track_b_v2_run_log.txt`, `track_b_v3_run_log.txt`, `track_b_v3_1_run_log.txt`, `track_b_v4_run_log.txt`).
- Receipt-driven claims ledger: `results/claims.json` (verified by `python3 scripts/build_claims.py --check`).
- Receipt-driven HTML proof page: `docs/index.html` (verified by `python3 scripts/build_report.py --check`).

## Track A v3.1 Limits (15.8M WikiText-103 Circuit Compilation)

1. **Partial compilation (`~33%` of parameters):** Stage 1 (`MAXVAR-GCCA` embeddings, `3.15M` params) + Stage 2 (`Q/K`, `2.06M` params) compile `5.21M / 15.80M` (`~33%`) of the student. The remaining `~67%` (`V/O/MLP`) starts randomly initialized and trains normally. Stage 3 compile (`V/O/MLP`) hurt (`47.46` vs `38.97` PPL).
2. **Steps vs wall-clock & compile overhead:** "`1.91×` fewer training steps" compares step `800` (checked on a `64/128`-block test subset) against `scratch`'s full-test final PPL (`49.64`) at step `1,526`. Per-step training speed is `1.0×` (`66.53s` vs `66.39s`). Total wall-clock (`1,950.22s`) minus total training time (`1,197.52s`) leaves **`~752.7s` (`~12.5 min`) of compile and data-prep overhead**. A single compiled run is slower end-to-end than training one scratch model; compile cost amortizes only across multiple training runs.
3. **Compile variance untested:** All 3 training seeds (`42, 43, 44`) cloned the same seed-42 compiled template. `±0.13` measures training data-order variance only.
4. **Missing component ablations:** No single-donor arm, no `Stage-1-only` arm, and no `Stage-2-only` arm were run yet. Note that the 3-family full arm (`44.59`) beat the 4-family full arm (`47.46`).
5. **Early induction kill gate:** On seed 42 before training, `early_induction_gate` recorded `real_full = -0.0009` vs `placebo_doc_shuffle = +0.0106` (slightly negative and **not enforced**). Post-training 3-seed mean induction gain was `+3.951` (`stage12`) vs `+1.643` (`scratch`).
6. **Serving export untested:** Evaluated as a plain PyTorch `TinyTransformerLM` at `1.0×` native step time. vLLM and Ollama export/serving have not been run.
7. **Batch-weighting fix (2026-12-21):** `evaluate_ppl_and_bpb` in `colab/run_track_a_v3.py` previously averaged batch losses unweighted (slightly over-weighting the final partial batch); it now weights by token count.

## Track B v4 Limits (Phi-4 → Qwen2.5-3B Zero-Gradient Null-Space Edits)

1. **`edit_train` (`77.22%` / `78.48%`) is in-sample by construction:** The Woodbury edit is solved directly on those exact `79` `edit_train` items, chosen because base got them wrong and Phi-4 got them right. Base `0/79` is a selection effect, not a natural baseline.
2. **Do not blend `lam=2` and `lam=5`:**
   - `arm2_imprint_lam2_real` (`lam=2`): `57.50%` overall (`+33/800` vs `53.37%` base), `77.22%` in-sample `edit_train`, `29.11%` reworded, `17.72%` permuted, `50.75%` `unseen_400`, `87.50%` CMS JSON, `25.10%` CMS F1.
   - `arm3_imprint_lam5_real` (`lam=5`): `56.63%` overall, `78.48%` in-sample `edit_train`, `32.91%` reworded, `13.92%` permuted, `49.25%` `unseen_400`, `84.38%` CMS JSON, `22.52%` CMS F1, `92.00%` retain, `81.33%` anchor.
3. **No net unseen gain & CMS regression:** Both real arms scored **below base** on `unseen_400` (`50.75%` / `49.25%` vs `53.75%`), CMS JSON (`87.50%` / `84.38%` vs `90.62%`), and CMS F1 (`25.10%` / `22.52%` vs `26.06%`).
4. **Norm-confounded placebos:** Shuffling `r_gap` columns in `arm1_imprint_lam2_placebo` produced a mean update norm of `dW = 4,798.28` vs `15.23` for `arm2` (**`~315×` larger**). Thus `arm1` (`25.87%`, `0%` JSON) and `arm4` (`24.50%`, `0%` JSON) are destructive-edit controls, **not** norm-matched null controls.
5. **Reworded base gap & split count:** Base scores `13.92%` (`11/79`) on reworded items vs `0/79` on the originals by selection, indicating some misses are prompt-format sensitivity rather than missing facts. Procrustes fitting used `170` both-correct train items, while `retain` reported the first `150`.
6. **Per-item MedMCQA predictions:** v4 did not save per-item MedMCQA outputs (so paired McNemar tests cannot be recomputed from the receipt). `colab/run_track_b_v4.py` now writes `preds_medmcqa_<arm>_v4.jsonl` for future runs.

## What Failed Before v3 (Why Naive Weight Banks Stalled)

Early v1/v2 FoldBank prototypes ran into a cluster of mathematical and implementation defects before the v3 redesign:
- Missing RMSNorm folding and unnormalized Procrustes donor routing allowed a single donor slot to dominate Frobenius share (`~64.6%` random vs `~64.5%` real in Track B v1).
- Position-0 attention sinks (in no-BOS models like Qwen2.5) distorted raw Procrustes alignments until `\n`-sink prepending and damped whitening were added.
- Warm-started random-orthogonal wrapper banks captured `73%` of the v2 gain over scratch (`50.41 → 48.17` vs `47.33` real) at `6.7×` slower training speed.
- In Track A v3 (diagnostic run before v3.1), `compile_attention_qk_bottom_up` froze non-Q/K parameters without restoring `requires_grad`, stalling `stage12` at `113.82` PPL vs `49.64` scratch; restoring `requires_grad` in `try/finally` plus asserting `trainable_param_count == param_count` fixed it in v3.1.
- An older `scripts/build_report.py` hardcoded `"4/4 arms folded"` and `"44.45%"` and only loaded v1/v2 receipts; it has been rewritten to generate every section and number strictly from `results/*.json` with a `--check` drift gate.
