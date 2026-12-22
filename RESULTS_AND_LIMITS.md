# Results and Limits — FoldBank

Public companion to `README.md`, `docs/index.html`, `results/claims.json`, and `logs/`. Every caveat that affects how a reader should interpret a number is listed here and repeated next to that number in `README.md` and `docs/index.html`.

## Provenance

- Tracked run logs live in `logs/` (`track_a_v2_run_log.txt`, `track_a_v3_run_log.txt`, `track_a_v3_1_run_log.txt`, `track_a_v3_2_run_log.txt`, `track_b_v2_run_log.txt`, `track_b_v3_run_log.txt`, `track_b_v3_1_run_log.txt`, `track_b_v4_run_log.txt`, `track_b_v4_1_run_log.txt`).
- Receipt-driven claims ledger: `results/claims.json` (verified by `python3 scripts/build_claims.py --check`).
- Receipt-driven HTML proof page: `docs/index.html` (verified by `python3 scripts/build_report.py --check`).

## Track A v3.2 Limits & Retractions (15.8M WikiText-103 Circuit Compilation)

1. **Retraction of v3.1 step-800 crossing claim:** v3.1 evaluated checkpoints on a `64/128`-block subset and reported `stage12` crossing `scratch` at step `800` (`1.91×` fewer steps). In v3.2, full `1,111`-block validation checkpoints show `stage12` crosses `scratch`'s final val PPL (`50.69`) at **step `1,000` (`47.33`, `1.53×` fewer steps)** — *not* step `800` (`53.82`). A standalone 800-step cosine run (`compiled_stage12_stop800`) landed at **`58.49 ± 0.92`** test PPL (`195.4s` e2e).
2. **Partial compilation (`~33%` of parameters):** Stage 1 (`MAXVAR-GCCA` embeddings, `3.15M` params) + Stage 2 (`Q/K`, `2.06M` params) compile `5.21M / 15.80M` (`~33%`) of the student. The remaining `~67%` (`V/O/MLP`) trains normally. Stage 3 compile (`V/O/MLP`) hurt in v3.1 (`47.46` vs `38.97` PPL) and was omitted from v3.2.
3. **Compile-seed variance > training-seed variance:** Re-running compilation at seed `43` gave `39.59 ± 0.18` test PPL vs `38.98 ± 0.10` at seed `42` (`+0.61` PPL spread across compile seeds vs `±0.10` across training data-order seeds). Both still beat `scratch` (`49.50 ± 0.81`) by ~`10` PPL.
4. **Wall-clock & compile overhead:** Per-step training speed is `1.0×` (`236.8s` vs `235.8s` on L4). Shared donor-cache prep takes **`157.13s`** plus **`70.04s`** compile for `stage12` (`8.73s` Stage 1 only, `70.40s` Stage 2 only). One cold-start compiled run is slower end-to-end than training one scratch model; compile cost amortizes only across repeated runs.
5. **Pre-train induction check (`diagnostic_only_not_enforced`):** Step-0 induction gain was `+0.0024` (real) vs `+0.0050` (doc-shuffle placebo). Post-training 3-seed mean induction gain reached `+3.669` (`stage12`) vs `+1.830` (`scratch`).
6. **Serving export untested:** Evaluated as a plain PyTorch `TinyTransformerLM` at `1.0×` native step time. vLLM and Ollama export/serving have not been run.
7. **Batch-weighting fix (2026-12-21):** `evaluate_ppl_and_bpb` in `colab/run_track_a_v3.py` now weights batch losses by token count (avoiding final partial-batch overweighting).

## Track B v4.1 Limits (Phi-4 → Qwen2.5-3B Targeted In-Sample Fact Editing)

1. **Unseen generalization is disproved — do not claim it:**
   - `arm2_imprint_lam2_real` scored `23.94%` (`17/71`) on `edit_unseen` vs `22.54%` (`16/71`) for the norm-matched placebo `arm1b` and `25%` random chance.
   - `arm2_half_edit_real` (edited on `hf = 39`, held out `hh = 40`) recovered **`76.92%` (`30/39`)** on fitted items while held-out `hh` stayed at **`15.00%` (`6/40`)** and `edit_unseen` at **`15.49%` (`11/71`)**.
   - Position Track B strictly as **targeted in-sample fact injection with null-space JSON preservation**.
2. **`edit_train` (`77.22%` / `78.48%`) is in-sample by construction:** The Woodbury edit is solved directly on those exact `79` `edit_train` items, chosen because base got them wrong and Phi-4 got them right (`base 0/79` by selection).
3. **Do not blend `lam=2` and `lam=5`:**
   - `arm2_imprint_lam2_real` (`lam=2`): `57.50%` overall (`+4.13 pp`, 95% CI `[+0.75, +7.50]`, McNemar `p=0.0224`), `77.22%` in-sample `edit_train`, `88.67%` retain, `83.33%` anchor, `87.50%` CMS JSON, `25.10%` CMS F1.
   - `arm3_imprint_lam5_real` (`lam=5`): `56.63%` overall (`+3.25 pp`, 95% CI `[-0.13, +6.62]`, McNemar `p=0.0709`), `78.48%` in-sample `edit_train`, `92.00%` retain, `81.33%` anchor, `84.38%` CMS JSON, `22.52%` CMS F1.
4. **Norm-matched placebo resolved the v4 confound:** In v4, unscaled placebo `arm1` had `dW = 4,798.28` vs `15.226` for `arm2` (`~315×` larger). v4.1 added `arm1b_imprint_lam2_norm_matched_placebo` with exact per-layer Frobenius norm matching (`dW = 15.226`, max diff `5e-06`), which still collapsed to `36.00%` overall (`p=4.96e-14`), `29.11%` `edit_train`, `27.33%` anchor, and `0.00%` CMS JSON.
5. **Prompt formatting ruled out:** `arm0b_base_fixed_format` scored `52.50%` (`-0.87 pp`, `p=0.5621`) with `99.0%` strict single-letter adherence (`100.0%` parseable, `55.0%` accuracy on `n=100` greedy sample).
6. **Slight CMS regression vs base:** Both real arms (`87.50%` / `84.38%` JSON, `25.10%` / `22.52%` F1) sit slightly below base (`90.62%` JSON, `26.06%` F1).
7. **Domain compile arms collapsed (historical v4):** `arm4`/`arm5`/`arm6` scored `24.50%–28.50%` with `0.0%` JSON in v4 and were omitted from v4.1.

## What Failed Before v3 (Why Naive Weight Banks Stalled)

Early v1/v2 FoldBank prototypes ran into a cluster of mathematical and implementation defects before the v3 redesign:
- Missing RMSNorm folding and unnormalized Procrustes donor routing allowed a single donor slot to dominate Frobenius share (`~64.6%` random vs `~64.5%` real in Track B v1).
- Position-0 attention sinks (in no-BOS models like Qwen2.5) distorted raw Procrustes alignments until `\n`-sink prepending and damped whitening were added.
- Warm-started random-orthogonal wrapper banks captured `73%` of the v2 gain over scratch (`50.41 → 48.17` vs `47.33` real) at `6.7×` slower training speed.
- In Track A v3 (diagnostic run before v3.1), `compile_attention_qk_bottom_up` froze non-Q/K parameters without restoring `requires_grad`, stalling `stage12` at `113.82` PPL vs `49.64` scratch; restoring `requires_grad` in `try/finally` plus asserting `trainable_param_count == param_count` fixed it in v3.1/v3.2.
- An older `scripts/build_report.py` hardcoded `"4/4 arms folded"` and `"44.45%"` and only loaded v1/v2 receipts; it now generates every section and number strictly from `results/*.json` with a `--check` drift gate.
