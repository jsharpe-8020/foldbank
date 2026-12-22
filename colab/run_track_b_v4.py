#!/usr/bin/env python3
"""Track B v4 Runner: Two-Sided Whitened-Spectrum Plato's Imprint + Overdetermined Domain Compile.

Upgrades over v3 / v3.1 (from deep audit of divergentlabsxyz/platos-imprint run_h60.py & AlphaEdit):
1. Two-sided whitened-spectrum Procrustes (`match_spectrum=True, whiten_alpha=0.5, whiten_gamma=0.02`)
   aligning anisotropic cross-family eigenspectra (`Phi-4` 5120-D -> `Qwen2.5-3B` 2048-D).
2. Scale-invariant Woodbury ridge floor (`scale_invariant_mu=True, eye_frac=0.05`) at `lam=2.0` & `lam=5.0`
   (`beta=0.8`), eliminating the v3.1 under-dosing (`lam=50, mu=2.0` -> `delta_w_frob=4.22..6.60`).
3. Overdetermined multi-token primal domain compile (`solve_overdetermined_domain_delta`, `N_tokens >> d_in`,
   truncated SVD `rank=64`) on `self_attn.o_proj` and `mlp.down_proj`, targeting word-ending aligned
   tokens across `train_400` to test genuine unseen-question generalization vs single-fact memorization.
4. Strict 0%-overlap evaluation on `n=800` MedMCQA validation (`train_400 = [0::2]`, `unseen_400 = [1::2]`):
   - `edit_train` (donor-only wins in `train_400`)
   - `edit_unseen` (donor-only wins in `unseen_400`, never seen by Procrustes or solvers)
   - `edit_paraphrase_reworded` (`edit_train` in unseen clinical-case prompt template)
   - `edit_paraphrase_perm_opts` (`edit_train` with cyclic-shifted options A->B->C->D->A)
   - `retain` (150 both-right from `train_400`), `anchor` (150 both-right from `unseen_400`)
   - `cms_cleaned_32` (32 Medicare rules via untouched `cms_verifier/score_submission.py`)
5. Seven zero-gradient, zero-wrapper arms (layers 7..28 = 20%..80%, exact weight restore per arm):
   - `arm0_base`
   - `arm1_imprint_lam2_placebo`
   - `arm2_imprint_lam2_real`
   - `arm3_imprint_lam5_real`
   - `arm4_domain_oproj_placebo`
   - `arm5_domain_oproj_real`
   - `arm6_domain_hybrid_real`
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIER_DIR = REPO_ROOT / "cms_verifier"
for p in (REPO_ROOT, VERIFIER_DIR, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import colab_utils  # noqa: E402
from foldbank import (  # noqa: E402
    compute_nullspace_metrics,
    fit_trajectory_procrustes,
    make_combined_json_background_keys,
    solve_overdetermined_domain_delta,
    solve_woodbury_nullspace_delta,
)

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
BASE_MODEL_REV = "aa8e72537993"
DONOR_SPEC: dict[str, Any] = {
    "slug": "phi4_14b",
    "id": "microsoft/phi-4",
    "rev": "2db69c1c3e91",
    "license": "MIT",
    "family": "cross_family",
    "tok_family": "phi4",
    "batch_size": 4,
}

LETTERS = ("A", "B", "C", "D")
WORD_RE = re.compile(r"\S+")

SYSTEM_PROMPT = (
    "You are a Medicare coverage-policy specialist. Given a CMS Local Coverage "
    "Determination (LCD) excerpt, its linked Billing & Coding Articles, and its latest revision history, "
    "output ONLY a single valid JSON object with exact keys: "
    '"lcd_id", "linked_article_ids", "added_icd10", "removed_icd10", '
    '"clinical_criteria_changes", "negated_exclusions", "change_category". '
    "Put up to 4 concise standing clinical eligibility criteria/thresholds in clinical_criteria_changes, "
    "up to 4 explicit coverage exclusions with preserved negative polarity in negated_exclusions, "
    "only ICD-10-CM codes explicitly named as added or removed in the latest revision in added_icd10/removed_icd10, "
    "and classify the latest revision into change_category: code_table_only, prose_clinical, both, or admin_only. "
    "Never include extra keys, markdown fences, or prose outside the JSON object."
)


def _purge_hf_model_cache(model_id: str) -> None:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    if hub_dir.exists():
        shutil.rmtree(hub_dir, ignore_errors=True)


def _low_cpu_mem_kwargs() -> dict[str, Any]:
    return {"low_cpu_mem_usage": True} if importlib.util.find_spec("accelerate") is not None else {}


def _ensure_pad_token(tokenizer: Any) -> int:
    if getattr(tokenizer, "pad_token_id", None) is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None:
            eos_tok = getattr(tokenizer, "eos_token", None)
            if eos_tok is not None:
                tokenizer.pad_token = eos_tok
        else:
            tokenizer.pad_token_id = eos_id
            if getattr(tokenizer, "eos_token", None) is not None and getattr(tokenizer, "pad_token", None) is None:
                tokenizer.pad_token = tokenizer.eos_token
    return int(tokenizer.pad_token_id)


def format_cms_prompt(row: Mapping[str, Any]) -> str:
    lcd_id = str(row.get("lcd_id") or "").strip()
    title = str(row.get("title") or "Untitled CMS LCD").strip()
    articles = row.get("linked_article_ids") or []
    article_hint = ", ".join(articles) if articles else "None"
    rev_text = str(row.get("latest_revisions_text") or "").strip()[:900]
    prose = str(row.get("indication_prose") or "").strip()[:3200]
    return (
        f"CMS LCD ID: {lcd_id}\n"
        f"Title: {title}\n"
        f"Linked Billing & Coding Articles: {article_hint}\n\n"
        f"Revision History Entry:\n{rev_text or '(none provided)'}\n\n"
        f"Policy & Billing Article Excerpt:\n{prose or '(none provided)'}\n\n"
        "Extract the structured CMS policy delta as a single strict JSON object."
    )


def format_medmcqa_prompt(row: Mapping[str, Any]) -> str:
    # Leading '\n' acts as the causal position-0 attention sink (`nl_bos`) for Qwen2.5-3B
    return (
        f"\nQuestion: {row['question'].strip()}\n"
        f"A) {row['opa'].strip()}\n"
        f"B) {row['opb'].strip()}\n"
        f"C) {row['opc'].strip()}\n"
        f"D) {row['opd'].strip()}\n"
        "Answer:"
    )


def format_medmcqa_reworded(row: Mapping[str, Any]) -> str:
    return (
        f"\nClinical case review: {row['question'].strip()}\n"
        f"Options:\n"
        f"(A) {row['opa'].strip()}\n"
        f"(B) {row['opb'].strip()}\n"
        f"(C) {row['opc'].strip()}\n"
        f"(D) {row['opd'].strip()}\n"
        "Correct option:"
    )


def format_medmcqa_permuted(row: Mapping[str, Any]) -> dict[str, Any]:
    """Cyclic-shift options A->B, B->C, C->D, D->A so the correct letter always changes."""
    return {
        **row,
        "label": (int(row["label"]) + 1) % 4,
        "prompt": (
            f"\nQuestion: {row['question'].strip()}\n"
            f"A) {row['opd'].strip()}\n"
            f"B) {row['opa'].strip()}\n"
            f"C) {row['opb'].strip()}\n"
            f"D) {row['opc'].strip()}\n"
            "Answer:"
        ),
    }


def load_medmcqa_subset(max_items: int = 800) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("openlifescienceai/medmcqa", split="validation")
    items: list[dict[str, Any]] = []
    for row in ds:
        cop = row.get("cop")
        if cop not in (0, 1, 2, 3):
            continue
        q = str(row.get("question") or "").strip()
        if len(q) < 20:
            continue
        if any(not str(row.get(k) or "").strip() for k in ("opa", "opb", "opc", "opd")):
            continue
        item = {
            "id": str(row.get("id") or len(items)),
            "question": q,
            "opa": str(row["opa"]),
            "opb": str(row["opb"]),
            "opc": str(row["opc"]),
            "opd": str(row["opd"]),
            "label": int(cop),
        }
        item["prompt"] = format_medmcqa_prompt(item)
        items.append(item)
        if len(items) >= max_items:
            break
    return items


def _letter_token_ids(tokenizer: Any) -> list[int]:
    ids: list[int] = []
    for ch in LETTERS:
        cand = tokenizer.encode(f" {ch}", add_special_tokens=False)
        if not cand:
            cand = tokenizer.encode(ch, add_special_tokens=False)
        ids.append(int(cand[-1]))
    return ids


@torch.no_grad()
def evaluate_medmcqa_zero_shot(
    model: Any,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    device: str,
    batch_size: int = 16,
    max_length: int = 384,
    return_preds: bool = False,
) -> list[bool] | tuple[list[bool], list[int]]:
    model.eval()
    l_ids = _letter_token_ids(tokenizer)
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    correct: list[bool] = []
    pred_idxs: list[int] = []
    try:
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            prompts = [row["prompt"] for row in batch_items]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            logits = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                use_cache=False,
            ).logits[:, -1, l_ids].float()
            preds = torch.argmax(logits, dim=-1).tolist()
            for pred, row in zip(preds, batch_items):
                pred_idxs.append(int(pred))
                correct.append(int(pred) == int(row["label"]))
    finally:
        tokenizer.padding_side = orig_side
    if return_preds:
        return correct, pred_idxs
    return correct


def compute_paired_stats(
    arm_corr: Sequence[bool],
    base_corr: Sequence[bool],
    idxs: Sequence[int] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar p-value and paired bootstrap 95% CI on accuracy delta."""
    use_idx = list(range(len(arm_corr))) if idxs is None else list(idxs)
    n = len(use_idx)
    if n == 0:
        return {
            "n": 0,
            "base_acc": 0.0,
            "arm_acc": 0.0,
            "delta_pp": 0.0,
            "ci95_low_pp": 0.0,
            "ci95_high_pp": 0.0,
            "b_arm_only": 0,
            "c_base_only": 0,
            "mcnemar_exact_p": 1.0,
        }
    a_vals = [1 if arm_corr[i] else 0 for i in use_idx]
    b_vals = [1 if base_corr[i] else 0 for i in use_idx]
    arm_acc = sum(a_vals) / float(n)
    base_acc = sum(b_vals) / float(n)
    disc_pos = sum(1 for a, b in zip(a_vals, b_vals) if a == 1 and b == 0)
    disc_neg = sum(1 for a, b in zip(a_vals, b_vals) if a == 0 and b == 1)
    n_disc = disc_pos + disc_neg
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(disc_pos, disc_neg)
        # Log-space binomial probabilities avoid float overflow when n_disc is large
        log_denom = n_disc * math.log(2.0)
        tail = 0.0
        for i in range(k + 1):
            log_p = math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) - log_denom
            tail += math.exp(log_p)
        p_val = min(1.0, 2.0 * tail)

    # Exact paired bootstrap over the n items using deterministic torch RNG
    diffs = torch.tensor([a - b for a, b in zip(a_vals, b_vals)], dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    boot_deltas = torch.empty(n_boot, dtype=torch.float32)
    chunk = 1000
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        ridx = torch.randint(0, n, (m, n), generator=gen)
        boot_deltas[s : s + m] = diffs[ridx].mean(dim=1)
    lo = float(torch.quantile(boot_deltas, 0.025).item())
    hi = float(torch.quantile(boot_deltas, 0.975).item())

    return {
        "n": n,
        "base_acc": round(base_acc, 4),
        "arm_acc": round(arm_acc, 4),
        "delta_pp": round((arm_acc - base_acc) * 100.0, 2),
        "ci95_low_pp": round(lo * 100.0, 2),
        "ci95_high_pp": round(hi * 100.0, 2),
        "b_arm_only": disc_pos,
        "c_base_only": disc_neg,
        "mcnemar_exact_p": float(f"{p_val:.6g}"),
    }


def _format_medmcqa_fixed_chat(tokenizer: Any, row: Mapping[str, Any]) -> str:
    sys_msg = "Answer the medical multiple-choice question with ONLY the single letter A, B, C, or D. Do not explain."
    user_msg = (
        f"Question: {row['question'].strip()}\n"
        f"A) {row['opa'].strip()}\n"
        f"B) {row['opb'].strip()}\n"
        f"C) {row['opc'].strip()}\n"
        f"D) {row['opd'].strip()}"
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def evaluate_medmcqa_fixed_format(
    model: Any,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    device: str,
    batch_size: int = 16,
    max_length: int = 384,
    greedy_sample_n: int = 100,
) -> tuple[list[bool], list[int], dict[str, Any]]:
    """Evaluate untouched base model with strict chat-template single-letter prompt + greedy format audit."""
    model.eval()
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    # In chat-assistant position, tokens are usually bare "A"/"B"/"C"/"D" (no leading space)
    l_ids: list[int] = []
    for ch in LETTERS:
        cand = tokenizer.encode(ch, add_special_tokens=False)
        l_ids.append(int(cand[-1]))
    prompts = [_format_medmcqa_fixed_chat(tokenizer, r) for r in items]
    correct: list[bool] = []
    pred_idxs: list[int] = []
    greedy_strict = 0
    greedy_parsed = 0
    greedy_correct = 0
    raw_samples: list[dict[str, Any]] = []
    try:
        for start in range(0, len(items), batch_size):
            end = min(start + batch_size, len(items))
            enc = tokenizer(
                prompts[start:end],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            logits = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                use_cache=False,
            ).logits[:, -1, l_ids].float()
            preds = torch.argmax(logits, dim=-1).tolist()
            for pred, row in zip(preds, items[start:end]):
                pred_idxs.append(int(pred))
                correct.append(int(pred) == int(row["label"]))

        # Audit actual greedy text generation adherence on first greedy_sample_n items
        n_g = min(greedy_sample_n, len(items))
        for start in range(0, n_g, batch_size):
            end = min(start + batch_size, n_g)
            enc = tokenizer(
                prompts[start:end],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            ).to(device)
            inp_len = enc.input_ids.shape[1]
            out = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for j in range(end - start):
                txt = tokenizer.decode(out[j, inp_len:], skip_special_tokens=True).strip()
                row = items[start + j]
                gold = LETTERS[int(row["label"])]
                is_strict = txt in LETTERS
                m = re.match(r"^\s*([ABCD])(?:\b|[\).:])", txt)
                parsed = m.group(1) if m else None
                if is_strict:
                    greedy_strict += 1
                if parsed is not None:
                    greedy_parsed += 1
                    if parsed == gold:
                        greedy_correct += 1
                if len(raw_samples) < 5:
                    raw_samples.append({"idx": start + j, "gold": gold, "generated": txt})
    finally:
        tokenizer.padding_side = orig_side

    n_g = max(min(greedy_sample_n, len(items)), 1)
    audit = {
        "logit_overall_800": round(sum(correct) / max(len(correct), 1), 4),
        "greedy_sample_n": min(greedy_sample_n, len(items)),
        "greedy_strict_single_letter_rate": round(greedy_strict / n_g, 4),
        "greedy_parseable_letter_rate": round(greedy_parsed / n_g, 4),
        "greedy_accuracy_on_sample": round(greedy_correct / n_g, 4),
        "raw_samples": raw_samples,
    }
    return correct, pred_idxs, audit


def find_paired_word_end_positions(
    texts: Sequence[str],
    tok_base: Any,
    tok_donor: Any,
    max_length: int = 256,
    max_pairs: int = 8000,
) -> list[tuple[int, list[int], list[int]]]:
    """Return `(text_idx, base_tok_positions, donor_tok_positions)` aligned on whitespace word endings.

    Skips token index 0 (attention sink) and keeps only words whose exact character end offset
    aligns to a token boundary inside `max_length` for BOTH tokenizers.
    """
    all_pairs: list[tuple[int, int, int]] = []
    for t_idx, text in enumerate(texts):
        eb = tok_base(text, return_offsets_mapping=True, truncation=True, max_length=max_length, add_special_tokens=False)
        ed = tok_donor(text, return_offsets_mapping=True, truncation=True, max_length=max_length, add_special_tokens=False)
        base_end_to_tok = {int(e): i for i, (s, e) in enumerate(eb["offset_mapping"]) if i > 0 and e > s}
        donor_end_to_tok = {int(e): i for i, (s, e) in enumerate(ed["offset_mapping"]) if i > 0 and e > s}
        for m in WORD_RE.finditer(text):
            c_end = m.end()
            if c_end in base_end_to_tok and c_end in donor_end_to_tok:
                all_pairs.append((t_idx, base_end_to_tok[c_end], donor_end_to_tok[c_end]))

    if len(all_pairs) > max_pairs:
        step = len(all_pairs) / float(max_pairs)
        all_pairs = [all_pairs[int(i * step)] for i in range(max_pairs)]

    grouped: dict[int, tuple[list[int], list[int]]] = {}
    for t_idx, bp, dp in all_pairs:
        if t_idx not in grouped:
            grouped[t_idx] = ([], [])
        grouped[t_idx][0].append(bp)
        grouped[t_idx][1].append(dp)
    return [(t_idx, v[0], v[1]) for t_idx, v in sorted(grouped.items())]


@torch.no_grad()
def collect_last_token_layer_states(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    device: str,
    batch_size: int = 16,
    max_length: int = 384,
) -> dict[int, torch.Tensor]:
    model.eval()
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    buf: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in layer_indices}
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = list(prompts[start : start + batch_size])
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            out = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                output_hidden_states=True,
                use_cache=False,
            )
            hs = out.hidden_states
            for l_i in layer_indices:
                buf[l_i].append(hs[l_i + 1][:, -1].detach().cpu().to(dtype=torch.float32))
            del out
    finally:
        tokenizer.padding_side = orig_side
    return {l_i: torch.cat(v, dim=0) for l_i, v in buf.items()}


@torch.no_grad()
def collect_word_end_layer_states(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    aligned_entries: Sequence[tuple[int, Sequence[int], Sequence[int]]],
    use_donor_pos: bool,
    layer_indices: Sequence[int],
    device: str,
    batch_size: int = 4,
    max_length: int = 256,
) -> dict[int, torch.Tensor]:
    """Capture paired word-ending post-block states `[N_tokens, d_model]` in float16 on CPU (right-padded)."""
    model.eval()
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    buf: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in layer_indices}
    try:
        for start in range(0, len(aligned_entries), batch_size):
            chunk = aligned_entries[start : start + batch_size]
            batch_texts = [texts[t_idx] for t_idx, _, _ in chunk]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            out = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                output_hidden_states=True,
                use_cache=False,
            )
            hs = out.hidden_states
            pos_list = [dp if use_donor_pos else bp for _, bp, dp in chunk]
            for l_i in layer_indices:
                h_l = hs[l_i + 1]
                rows = [h_l[j, pos].detach().cpu().to(dtype=torch.float16) for j, pos in enumerate(pos_list)]
                buf[l_i].append(torch.cat(rows, dim=0))
            del out
    finally:
        tokenizer.padding_side = orig_side
    return {l_i: torch.cat(v, dim=0) for l_i, v in buf.items()}


@torch.no_grad()
def collect_module_keys_and_resid(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_idx: int,
    target_kind: str,  # "down_proj" or "o_proj"
    device: str,
    batch_size: int = 16,
    max_length: int = 384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture last-token input keys `[d_in, N]` and block output residuals `[d_model, N]`."""
    model.eval()
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    layer = model.model.layers[layer_idx]
    mod = layer.mlp.down_proj if target_kind == "down_proj" else layer.self_attn.o_proj
    cap_k: list[torch.Tensor] = []
    cap_h: list[torch.Tensor] = []

    def _pre_hook(_m, inp, kwargs):
        x = inp[0] if len(inp) > 0 else next((v for v in kwargs.values() if isinstance(v, torch.Tensor)), None)
        if x is None:
            raise RuntimeError(f"{target_kind} pre-hook received no tensor input; kwargs={list(kwargs.keys())}")
        cap_k.append(x[:, -1].detach().cpu().to(dtype=torch.float64))

    def _out_hook(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        cap_h.append(t[:, -1].detach().cpu().to(dtype=torch.float64))

    hk = mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    hh = layer.register_forward_hook(_out_hook)
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = list(prompts[start : start + batch_size])
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                use_cache=False,
            )
    finally:
        hk.remove()
        hh.remove()
        tokenizer.padding_side = orig_side
    return torch.cat(cap_k, dim=0).T.contiguous(), torch.cat(cap_h, dim=0).T.contiguous()


@torch.no_grad()
def collect_word_end_module_keys_and_resid(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    aligned_entries: Sequence[tuple[int, Sequence[int], Sequence[int]]],
    layer_idx: int,
    target_kind: str,
    device: str,
    batch_size: int = 8,
    max_length: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture paired word-ending input keys `[d_in, N_tok]` and block residuals `[d_model, N_tok]`."""
    model.eval()
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    layer = model.model.layers[layer_idx]
    mod = layer.mlp.down_proj if target_kind == "down_proj" else layer.self_attn.o_proj
    cap_k: list[torch.Tensor] = []
    cap_h: list[torch.Tensor] = []
    cur_pos: list[Sequence[int]] = []

    def _pre_hook(_m, inp, kwargs):
        x = inp[0] if len(inp) > 0 else next((v for v in kwargs.values() if isinstance(v, torch.Tensor)), None)
        if x is None:
            raise RuntimeError(f"{target_kind} pre-hook received no tensor input")
        cap_k.append(torch.cat([x[j, p].detach().cpu().to(dtype=torch.float32) for j, p in enumerate(cur_pos)], dim=0))

    def _out_hook(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        cap_h.append(torch.cat([t[j, p].detach().cpu().to(dtype=torch.float32) for j, p in enumerate(cur_pos)], dim=0))

    hk = mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    hh = layer.register_forward_hook(_out_hook)
    try:
        for start in range(0, len(aligned_entries), batch_size):
            chunk = aligned_entries[start : start + batch_size]
            batch_texts = [texts[t_idx] for t_idx, _, _ in chunk]
            cur_pos = [bp for _, bp, _ in chunk]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                use_cache=False,
            )
    finally:
        hk.remove()
        hh.remove()
        tokenizer.padding_side = orig_side
    return torch.cat(cap_k, dim=0).T.contiguous(), torch.cat(cap_h, dim=0).T.contiguous()


def _render_chat(tokenizer: Any, user_prompt: str, assistant_json: str | None = None) -> str:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    if assistant_json is not None:
        msgs.append({"role": "assistant", "content": assistant_json})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _load_cms_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        gt = raw.get("ground_truth")
        rows.append(
            {
                "lcd_id": raw["lcd_id"],
                "user_prompt": format_cms_prompt(raw),
                "ground_truth_json": json.dumps(gt, ensure_ascii=False) if gt is not None else "",
            }
        )
    return rows


@torch.no_grad()
def predict_cms_rows(
    model: Any,
    tok: Any,
    rows: Sequence[Mapping[str, Any]],
    device: str,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    model.eval()
    _ensure_pad_token(tok)
    prompts = [_render_chat(tok, r["user_prompt"], None) for r in rows]
    preds: list[dict[str, Any]] = []
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    try:
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            enc = tok(prompts[start:end], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            inp_len = enc.input_ids.shape[1]
            out = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=448,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            for j in range(end - start):
                preds.append({"lcd_id": rows[start + j]["lcd_id"], "prediction": tok.decode(out[j, inp_len:], skip_special_tokens=True)})
    finally:
        tok.padding_side = orig_side
    return preds


def _snapshot_layers(base_model: Any, layers: Sequence[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    return {
        l_i: (
            base_model.model.layers[l_i].self_attn.o_proj.weight.detach().cpu().clone(),
            base_model.model.layers[l_i].mlp.down_proj.weight.detach().cpu().clone(),
        )
        for l_i in layers
    }


def _restore_layers(base_model: Any, snap: Mapping[int, tuple[torch.Tensor, torch.Tensor]], device: str) -> None:
    with torch.no_grad():
        for l_i, (wo, wd) in snap.items():
            base_model.model.layers[l_i].self_attn.o_proj.weight.copy_(wo.to(device=device))
            base_model.model.layers[l_i].mlp.down_proj.weight.copy_(wd.to(device=device))


def _apply_imprint_arm(
    base_model: Any,
    base_tok: Any,
    edit_layers: Sequence[int],
    donor_edit_targets: Mapping[int, torch.Tensor],
    edit_prompts: Sequence[str],
    gen_bg_prompts: Sequence[str],
    json_bg_prompts: Sequence[str],
    beta: float,
    lam: float,
    eye_frac: float,
    json_weight: float,
    shuffle_seed: int | None,
    device: str,
    batch_size: int = 16,
    target_frob_by_layer: Mapping[int, float] | None = None,
    capture_frob_by_layer: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for l_i in edit_layers:
        k_edit, h_curr = collect_module_keys_and_resid(base_model, base_tok, edit_prompts, l_i, "down_proj", device, batch_size)
        k_gen, _ = collect_module_keys_and_resid(base_model, base_tok, gen_bg_prompts, l_i, "down_proj", device, batch_size)
        k_json, _ = collect_module_keys_and_resid(base_model, base_tok, json_bg_prompts, l_i, "down_proj", device, max(4, batch_size // 4), max_length=1536)
        b_bg = make_combined_json_background_keys(k_gen, k_json, json_weight=json_weight)
        h_tgt = donor_edit_targets[l_i].to(dtype=torch.float64)
        r_gap = float(beta) * (h_tgt - h_curr)
        dw = solve_woodbury_nullspace_delta(
            k_edit, r_gap, b_bg, lam=lam, scale_invariant_mu=True, eye_frac=eye_frac, shuffle_seed=shuffle_seed
        )
        raw_frob = float(torch.linalg.norm(dw).item())
        scale_factor = 1.0
        if target_frob_by_layer is not None and l_i in target_frob_by_layer:
            scale_factor = float(target_frob_by_layer[l_i]) / max(raw_frob, 1e-12)
            dw = dw * scale_factor
        final_frob = float(torch.linalg.norm(dw).item())
        if capture_frob_by_layer is not None:
            capture_frob_by_layer[l_i] = final_frob
        metrics.append({
            "layer": l_i,
            "kind": "down_proj",
            "frob_before_scale": round(raw_frob, 5),
            "norm_scale_factor": round(scale_factor, 6),
            **compute_nullspace_metrics(dw, k_edit, r_gap, b_bg),
        })
        with torch.no_grad():
            wp = base_model.model.layers[l_i].mlp.down_proj.weight
            wp.copy_((wp.detach().cpu().to(dtype=torch.float64) + dw).to(dtype=wp.dtype, device=device))
    return metrics


def _apply_domain_arm(
    base_model: Any,
    base_tok: Any,
    edit_layers: Sequence[int],
    train_texts: Sequence[str],
    aligned_entries: Sequence[tuple[int, Sequence[int], Sequence[int]]],
    donor_dom_targets: Mapping[int, torch.Tensor],
    json_bg_prompts: Sequence[str],
    target_kind: str,
    beta: float,
    lam: float,
    eye_frac: float,
    rank: int,
    json_weight: float,
    shuffle_seed: int | None,
    device: str,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    solve_dev = "cuda" if device == "cuda" else "cpu"
    for l_i in edit_layers:
        k_dom, h_curr = collect_word_end_module_keys_and_resid(
            base_model, base_tok, train_texts, aligned_entries, l_i, target_kind, device, batch_size=batch_size
        )
        k_json, _ = collect_module_keys_and_resid(
            base_model, base_tok, json_bg_prompts, l_i, target_kind, device, max(4, batch_size // 2), max_length=1536
        )
        b_bg = make_combined_json_background_keys(k_json, None, json_weight=json_weight)
        h_tgt = donor_dom_targets[l_i].to(dtype=torch.float64).T.contiguous()
        r_gap = float(beta) * (h_tgt - h_curr.to(dtype=torch.float64))
        k_dom64 = k_dom.to(dtype=torch.float64, device=solve_dev)
        r_gap64 = r_gap.to(device=solve_dev)
        b_bg64 = b_bg.to(device=solve_dev)
        dw = solve_overdetermined_domain_delta(
            k_dom64, r_gap64, b_bg64, lam=lam, mu=None, eye_frac=eye_frac, rank=rank, shuffle_seed=shuffle_seed
        ).cpu()
        del k_dom64, r_gap64, b_bg64
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metrics.append({"layer": l_i, "kind": target_kind, **compute_nullspace_metrics(dw, k_dom, r_gap, b_bg)})
        with torch.no_grad():
            layer = base_model.model.layers[l_i]
            wp = layer.mlp.down_proj.weight if target_kind == "down_proj" else layer.self_attn.o_proj.weight
            wp.copy_((wp.detach().cpu().to(dtype=torch.float64) + dw).to(dtype=wp.dtype, device=device))
        del k_dom, h_curr, r_gap, dw
    return metrics


def _write_medmcqa_preds(
    path: Path,
    items: Sequence[Mapping[str, Any]],
    corr: Sequence[bool],
    pred_idxs: Sequence[int] | None,
    splits: Mapping[str, Any],
) -> None:
    tr_s = set(splits["train_all_idx"])
    et_s = set(splits["edit_train_idx"])
    eu_s = set(splits["edit_unseen_idx"])
    ret_s = set(splits["retain_idx"])
    anc_s = set(splits["anchor_idx"])
    eth_fit_s = set(splits.get("edit_train_half_fit_idx", []))
    eth_hold_s = set(splits.get("edit_train_half_holdout_idx", []))
    rows = []
    for idx in range(len(items)):
        gold = LETTERS[int(items[idx]["label"])]
        pred_l = LETTERS[int(pred_idxs[idx])] if pred_idxs is not None else None
        rec: dict[str, Any] = {
            "idx": idx,
            "id": items[idx].get("id"),
            "gold_letter": gold,
            "pred_letter": pred_l,
            "correct": bool(corr[idx]),
            "in_train_400": idx in tr_s,
            "in_edit_train": idx in et_s,
            "in_edit_unseen": idx in eu_s,
            "in_retain": idx in ret_s,
            "in_anchor": idx in anc_s,
        }
        if eth_fit_s or eth_hold_s:
            rec["in_edit_train_half_fit"] = idx in eth_fit_s
            rec["in_edit_train_half_holdout"] = idx in eth_hold_s
        rows.append(rec)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _eval_arm(
    arm_name: str,
    base_model: Any,
    base_tok: Any,
    items: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Any],
    reworded_edit_items: Sequence[Mapping[str, Any]],
    permuted_edit_items: Sequence[Mapping[str, Any]],
    cms_gold_rows: Sequence[Mapping[str, Any]],
    results_dir: Path,
    device: str,
    edit_secs: float,
    layer_metrics: list[dict[str, Any]],
    batch_size: int = 16,
    version_tag: str = "v4",
    base_corr: Sequence[bool] | None = None,
    precomputed_corr: tuple[list[bool], list[int]] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if precomputed_corr is not None:
        corr, pred_idxs = precomputed_corr
    else:
        corr, pred_idxs = evaluate_medmcqa_zero_shot(base_model, base_tok, items, device=device, batch_size=batch_size, return_preds=True)
    corr_rw = evaluate_medmcqa_zero_shot(base_model, base_tok, reworded_edit_items, device=device, batch_size=batch_size)
    corr_pm = evaluate_medmcqa_zero_shot(base_model, base_tok, permuted_edit_items, device=device, batch_size=batch_size)

    et_idx = splits["edit_train_idx"]
    eu_idx = splits["edit_unseen_idx"]
    unseen_all_idx = splits["unseen_all_idx"]
    ret_idx = splits["retain_idx"]
    anc_idx = splits["anchor_idx"]

    def _acc(arr: Sequence[bool], idxs: Sequence[int] | None = None) -> float:
        vals = arr if idxs is None else [arr[i] for i in idxs]
        return float(sum(vals) / max(len(vals), 1))

    preds = predict_cms_rows(base_model, base_tok, cms_gold_rows, device=device)
    med_pred_path = results_dir / f"preds_medmcqa_{arm_name}_{version_tag}.jsonl"
    _write_medmcqa_preds(med_pred_path, items, corr, pred_idxs, splits)
    pred_path = results_dir / f"preds_{arm_name}_{version_tag}.jsonl"
    ver_path = results_dir / f"verifier_{arm_name}_{version_tag}.json"
    pred_path.write_text("\n".join(json.dumps(r) for r in preds) + "\n", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(VERIFIER_DIR / "score_submission.py"),
            "--gold",
            str(VERIFIER_DIR / "gold_eval_36.jsonl"),
            "-p",
            str(pred_path),
            "--model-name",
            arm_name,
            "--model-family",
            "qwen2.5-3b-bf16",
            "--out",
            str(ver_path),
        ],
        check=True,
    )
    c32 = json.loads(ver_path.read_text(encoding="utf-8"))["headline_cleaned_32_strict"]
    med_dict: dict[str, Any] = {
        "overall_800": round(_acc(corr), 4),
        "unseen_400_acc": round(_acc(corr, unseen_all_idx), 4),
        "edit_train_count": len(et_idx),
        "edit_train_acc": round(_acc(corr, et_idx), 4),
        "edit_paraphrase_reworded_acc": round(_acc(corr_rw), 4),
        "edit_paraphrase_perm_opts_acc": round(_acc(corr_pm), 4),
        "edit_unseen_count": len(eu_idx),
        "edit_unseen_acc": round(_acc(corr, eu_idx), 4),
        "retain_count": len(ret_idx),
        "retain_acc": round(_acc(corr, ret_idx), 4),
        "anchor_count": len(anc_idx),
        "anchor_acc": round(_acc(corr, anc_idx), 4),
    }
    if "edit_train_half_fit_idx" in splits and "edit_train_half_holdout_idx" in splits:
        hf_idx = splits["edit_train_half_fit_idx"]
        hh_idx = splits["edit_train_half_holdout_idx"]
        med_dict["edit_train_half_fit_count"] = len(hf_idx)
        med_dict["edit_train_half_fit_acc"] = round(_acc(corr, hf_idx), 4)
        med_dict["edit_train_half_holdout_count"] = len(hh_idx)
        med_dict["edit_train_half_holdout_acc"] = round(_acc(corr, hh_idx), 4)

    paired_vs_base: dict[str, Any] = {}
    if base_corr is not None:
        paired_vs_base = {
            "overall_800": compute_paired_stats(corr, base_corr, None),
            "unseen_400": compute_paired_stats(corr, base_corr, unseen_all_idx),
            "edit_train": compute_paired_stats(corr, base_corr, et_idx),
            "edit_unseen": compute_paired_stats(corr, base_corr, eu_idx),
            "retain": compute_paired_stats(corr, base_corr, ret_idx),
            "anchor": compute_paired_stats(corr, base_corr, anc_idx),
        }
        if "edit_train_half_fit_idx" in splits and "edit_train_half_holdout_idx" in splits:
            paired_vs_base["edit_train_half_fit"] = compute_paired_stats(corr, base_corr, splits["edit_train_half_fit_idx"])
            paired_vs_base["edit_train_half_holdout"] = compute_paired_stats(corr, base_corr, splits["edit_train_half_holdout_idx"])

    res: dict[str, Any] = {
        "arm": arm_name,
        "extra_params": 0,
        "edit_seconds": round(edit_secs, 2),
        "medmcqa_preds_file": med_pred_path.name,
        "medmcqa": med_dict,
        "paired_vs_base": paired_vs_base,
        "cms_cleaned_32": c32,
        "layer_metrics_summary": {
            "mean_delta_w_frob": round(sum(m["delta_w_frob"] for m in layer_metrics) / max(len(layer_metrics), 1), 3)
            if layer_metrics
            else 0.0,
            "max_delta_w_frob": round(max((m["delta_w_frob"] for m in layer_metrics), default=0.0), 3),
            "mean_edit_rel_err": round(sum(m["edit_rel_err"] for m in layer_metrics) / max(len(layer_metrics), 1), 4)
            if layer_metrics
            else 0.0,
        },
        "layer_metrics": layer_metrics,
    }
    if extra_meta:
        res.update(dict(extra_meta))
    m = res["medmcqa"]
    print(
        f"[track_b_{version_tag}] {arm_name}: ov800={m['overall_800']:.1%} un400={m['unseen_400_acc']:.1%} "
        f"| tr={m['edit_train_acc']:.1%} rw={m['edit_paraphrase_reworded_acc']:.1%} pm={m['edit_paraphrase_perm_opts_acc']:.1%} "
        f"| un_ed={m['edit_unseen_acc']:.1%} | ret={m['retain_acc']:.1%} anc={m['anchor_acc']:.1%} "
        f"| JSON={float(c32.get('json_validity_rate', 0.0)):.1%} F1={float(c32.get('clause_only_composite_f1', 0.0)):.1%} "
        f"neg={float(c32.get('negation_flip_rate', 0.0)):.1%} dW={res['layer_metrics_summary']['mean_delta_w_frob']:.1f} ({edit_secs:.1f}s)",
        flush=True,
    )
    return res


def _run_dry_run_cpu(output_path: Path) -> int:
    """Offline synthetic smoke test exercising every v4 solver path on CPU."""
    torch.manual_seed(42)
    d_b, d_d, d_ff, n_dom, n_bg, m_ed = 16, 24, 32, 80, 20, 10
    ha_dom = torch.randn((n_dom, d_b), dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn((d_d, d_b), dtype=torch.float64), mode="reduced")
    hm_dom = (ha_dom @ q.T) * 1.8 + 0.1 * torch.randn((n_dom, d_d), dtype=torch.float64)

    tmap = fit_trajectory_procrustes(ha_dom, hm_dom, whiten_alpha=0.5, whiten_gamma=0.02, match_spectrum=True)
    proj_dom = tmap.project(hm_dom).T.contiguous()
    k_edit = torch.randn((d_ff, m_ed), dtype=torch.float64)
    b_bg = make_combined_json_background_keys(torch.randn((d_ff, n_bg), dtype=torch.float64), torch.randn((d_ff, 6), dtype=torch.float64), json_weight=2.0)
    r_gap = 0.8 * (proj_dom[:, :m_ed] - ha_dom[:m_ed].T)
    dw_w = solve_woodbury_nullspace_delta(k_edit, r_gap, b_bg, lam=2.0, scale_invariant_mu=True, eye_frac=0.05)

    k_dom = torch.randn((d_b, n_dom), dtype=torch.float64)
    b_bg_o = make_combined_json_background_keys(torch.randn((d_b, 8), dtype=torch.float64), None, json_weight=2.0)
    r_dom = 0.5 * (proj_dom - ha_dom.T)
    dw_o = solve_overdetermined_domain_delta(k_dom, r_dom, b_bg_o, lam=5.0, eye_frac=0.05, rank=8)

    assert torch.isfinite(dw_w).all() and torch.isfinite(dw_o).all()
    assert int(torch.linalg.matrix_rank(dw_o).item()) <= 8

    # Exercise norm-matched shuffled placebo + exact McNemar/bootstrap stats
    dw_shuf = solve_woodbury_nullspace_delta(
        k_edit, r_gap, b_bg, lam=2.0, scale_invariant_mu=True, eye_frac=0.05, shuffle_seed=12345
    )
    real_frob = float(torch.linalg.norm(dw_w).item())
    shuf_frob = float(torch.linalg.norm(dw_shuf).item())
    dw_shuf_matched = dw_shuf * (real_frob / max(shuf_frob, 1e-12))
    matched_frob = float(torch.linalg.norm(dw_shuf_matched).item())
    assert abs(matched_frob - real_frob) < 1e-6, f"Norm match failed: {matched_frob} != {real_frob}"

    pstats = compute_paired_stats([True, True, False, True, True, False], [False, True, False, False, True, False], n_boot=500)
    assert pstats["b_arm_only"] == 2 and pstats["c_base_only"] == 0 and 0.0 <= pstats["mcnemar_exact_p"] <= 1.0

    payload = {
        "version": "v4.1",
        "status": "dry_run_cpu_ok",
        "alignment": tmap.diagnostics,
        "woodbury_metrics": compute_nullspace_metrics(dw_w, k_edit, r_gap, b_bg),
        "norm_matched_check": {"real_frob": round(real_frob, 6), "raw_shuf_frob": round(shuf_frob, 6), "matched_shuf_frob": round(matched_frob, 6)},
        "paired_stats_smoke": pstats,
        "domain_oproj_metrics": compute_nullspace_metrics(dw_o, k_dom, r_dom, b_bg_o),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track B v4 / v4.1 (whitened-spectrum Plato's Imprint + norm-matched placebo + stats).")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/foldbank_work"))
    parser.add_argument("--max-medmcqa", type=int, default=800)
    parser.add_argument("--max-dom-tokens", type=int, default=8000)
    parser.add_argument("--v4-1", action="store_true", help="Run v4.1 (fixed-format baseline, norm-matched placebo, half-edit holdout, McNemar/CI stats; skip domain arms)")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-mount", action="store_true")
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run_cpu:
        return _run_dry_run_cpu(args.output or Path("/tmp/track_b_v4_dry.json"))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    vtag = "v4_1" if args.v4_1 else "v4"
    t0 = time.time()
    results_dir = args.work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    gpu_profile = colab_utils.detect_gpu_profile()
    device = "cuda" if gpu_profile.get("cuda_available") else "cpu"
    print(f"[track_b_{vtag}] Hardware: {gpu_profile}", flush=True)

    cms_gold_rows = _load_cms_rows(VERIFIER_DIR / "gold_eval_36.jsonl")
    cms_train_rows = _load_cms_rows(VERIFIER_DIR / "train_teacher_120.jsonl")
    base_tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REV)
    _ensure_pad_token(base_tok)
    json_bg_prompts = [_render_chat(base_tok, r["user_prompt"], r["ground_truth_json"]) for r in cms_train_rows[:60]]

    items = load_medmcqa_subset(max_items=args.max_medmcqa)
    train_all_idx = list(range(0, len(items), 2))
    unseen_all_idx = list(range(1, len(items), 2))
    train_texts = [items[i]["prompt"] for i in train_all_idx]

    # Step 1: Score base model and determine splits
    print(f"[track_b_{vtag}] Step 1: Evaluating base {BASE_MODEL_ID}...", flush=True)
    base_mod = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, revision=BASE_MODEL_REV, torch_dtype=torch.bfloat16, **_low_cpu_mem_kwargs()
    ).to(device)
    base_corr, base_pred_idxs = evaluate_medmcqa_zero_shot(base_mod, base_tok, items, device=device, batch_size=16, return_preds=True)
    base_acc = sum(base_corr) / max(len(base_corr), 1)
    print(f"[track_b_{vtag}]   base overall_800={base_acc:.2%}", flush=True)

    fixed_fmt_audit: dict[str, Any] | None = None
    fixed_fmt_corr: tuple[list[bool], list[int]] | None = None
    if args.v4_1:
        print(f"[track_b_{vtag}]   Evaluating base fixed-format chat baseline + greedy audit (n=100)...", flush=True)
        ff_corr, ff_preds, fixed_fmt_audit = evaluate_medmcqa_fixed_format(
            base_mod, base_tok, items, device=device, batch_size=16, greedy_sample_n=100
        )
        fixed_fmt_corr = (ff_corr, ff_preds)
        print(f"[track_b_{vtag}]   fixed_format: {fixed_fmt_audit}", flush=True)

    n_base_layers = int(base_mod.config.num_hidden_layers)  # 36
    edit_layers = list(range(round(0.20 * (n_base_layers - 1)), round(0.80 * (n_base_layers - 1)) + 1))  # 7..28
    print(f"[track_b_{vtag}]   edit_layers ({len(edit_layers)}): {edit_layers[0]}..{edit_layers[-1]}", flush=True)

    # Offload base temporarily so Phi-4 fits comfortably on A100-40GB
    del base_mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 2: Load Phi-4, score headroom, build paired word-end tokens & capture donor states
    print(f"[track_b_{vtag}] Step 2: Loading cross-family donor {DONOR_SPEC['id']}...", flush=True)
    d_tok = AutoTokenizer.from_pretrained(DONOR_SPEC["id"], revision=DONOR_SPEC["rev"])
    _ensure_pad_token(d_tok)
    aligned_entries: list[tuple[int, list[int], list[int]]] = []
    n_aligned_toks = 0
    if not args.v4_1:
        aligned_entries = find_paired_word_end_positions(
            train_texts, base_tok, d_tok, max_length=256, max_pairs=args.max_dom_tokens
        )
        n_aligned_toks = sum(len(bp) for _, bp, _ in aligned_entries)
        print(f"[track_b_{vtag}]   aligned {n_aligned_toks} word-ending tokens across {len(aligned_entries)} train_400 prompts", flush=True)

    d_mod = AutoModelForCausalLM.from_pretrained(
        DONOR_SPEC["id"], revision=DONOR_SPEC["rev"], torch_dtype=torch.bfloat16, **_low_cpu_mem_kwargs()
    ).to(device)
    donor_corr, donor_pred_idxs = evaluate_medmcqa_zero_shot(
        d_mod, d_tok, items, device=device, batch_size=int(DONOR_SPEC["batch_size"]), return_preds=True
    )
    donor_acc = sum(donor_corr) / max(len(donor_corr), 1)

    both_tr = [i for i in train_all_idx if base_corr[i] and donor_corr[i]]
    both_un = [i for i in unseen_all_idx if base_corr[i] and donor_corr[i]]
    edit_train_idx = [i for i in train_all_idx if (not base_corr[i]) and donor_corr[i]]
    edit_unseen_idx = [i for i in unseen_all_idx if (not base_corr[i]) and donor_corr[i]]
    half_n = len(edit_train_idx) // 2
    edit_train_half_fit_idx = edit_train_idx[:half_n]
    edit_train_half_holdout_idx = edit_train_idx[half_n:]
    retain_idx = both_tr[:150]
    anchor_idx = both_un[:150]
    gen_bg_idx = both_tr[:150]
    print(
        f"[track_b_{vtag}]   Phi-4 overall_800={donor_acc:.2%} (+{(donor_acc-base_acc)*100:.2f} pp) | "
        f"edit_train={len(edit_train_idx)} (half={len(edit_train_half_fit_idx)}/{len(edit_train_half_holdout_idx)}) "
        f"edit_unseen={len(edit_unseen_idx)} retain={len(retain_idx)} anchor={len(anchor_idx)}",
        flush=True,
    )

    n_d_layers = int(d_mod.config.num_hidden_layers)
    donor_layer_map = {l_b: round(l_b * (n_d_layers - 1) / max(n_base_layers - 1, 1)) for l_b in edit_layers}
    donor_unique_ls = sorted(set(donor_layer_map.values()))

    edit_prompts = [items[i]["prompt"] for i in edit_train_idx]
    fit_prompts = [items[i]["prompt"] for i in both_tr]
    print(f"[track_b_{vtag}]   Capturing Phi-4 factual states (fit={len(fit_prompts)}, edit={len(edit_prompts)})...", flush=True)
    d_fit_hs = collect_last_token_layer_states(d_mod, d_tok, fit_prompts, donor_unique_ls, device, batch_size=int(DONOR_SPEC["batch_size"]))
    d_edit_hs = collect_last_token_layer_states(d_mod, d_tok, edit_prompts, donor_unique_ls, device, batch_size=int(DONOR_SPEC["batch_size"]))
    d_dom_hs: dict[int, torch.Tensor] = {}
    if not args.v4_1:
        print(f"[track_b_{vtag}]   Capturing Phi-4 word-end states ({n_aligned_toks} tokens)...", flush=True)
        d_dom_hs = collect_word_end_layer_states(
            d_mod, d_tok, train_texts, aligned_entries, use_donor_pos=True, layer_indices=donor_unique_ls, device=device, batch_size=2
        )

    del d_mod, d_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _purge_hf_model_cache(DONOR_SPEC["id"])

    # Step 3: Reload base model, snapshot edit layers, fit two-sided whitened-spectrum Procrustes
    print(f"[track_b_{vtag}] Step 3: Reloading {BASE_MODEL_ID} & fitting two-sided whitened-spectrum Procrustes...", flush=True)
    base_mod = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, revision=BASE_MODEL_REV, torch_dtype=torch.bfloat16, **_low_cpu_mem_kwargs()
    ).to(device)
    orig_snap = _snapshot_layers(base_mod, edit_layers)

    b_fit_hs = collect_last_token_layer_states(base_mod, base_tok, fit_prompts, edit_layers, device, batch_size=16)
    b_dom_hs: dict[int, torch.Tensor] = {}
    if not args.v4_1:
        b_dom_hs = collect_word_end_layer_states(
            base_mod, base_tok, train_texts, aligned_entries, use_donor_pos=False, layer_indices=edit_layers, device=device, batch_size=8
        )

    donor_edit_targets: dict[int, torch.Tensor] = {}
    donor_dom_targets: dict[int, torch.Tensor] = {}
    fact_diags: list[dict[str, Any]] = []
    dom_diags: list[dict[str, Any]] = []
    for l_b in edit_layers:
        l_d = donor_layer_map[l_b]
        tf = fit_trajectory_procrustes(b_fit_hs[l_b], d_fit_hs[l_d], whiten_alpha=0.5, whiten_gamma=0.02, match_spectrum=True)
        donor_edit_targets[l_b] = tf.project(d_edit_hs[l_d]).T.contiguous()
        fact_diags.append({"base_layer": l_b, "donor_layer": l_d, **tf.diagnostics})

        if not args.v4_1:
            td = fit_trajectory_procrustes(
                b_dom_hs[l_b].to(device=device, dtype=torch.float32),
                d_dom_hs[l_d].to(device=device, dtype=torch.float32),
                whiten_alpha=0.5,
                whiten_gamma=0.02,
                match_spectrum=True,
            )
            donor_dom_targets[l_b] = td.project(d_dom_hs[l_d].to(device=device, dtype=torch.float32)).to(dtype=torch.float16).cpu()
            dom_diags.append({"base_layer": l_b, "donor_layer": l_d, **td.diagnostics})
            del td
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del d_fit_hs, d_edit_hs, d_dom_hs, b_fit_hs, b_dom_hs
    gc.collect()
    mean_fact_cka = sum(x["cka_whitened_aligned"] for x in fact_diags) / max(len(fact_diags), 1)
    mean_dom_cka = sum(x["cka_whitened_aligned"] for x in dom_diags) / max(len(dom_diags), 1) if dom_diags else 0.0
    print(f"[track_b_{vtag}]   Mean CKA_w: factual={mean_fact_cka:.3f} | domain_word_end={mean_dom_cka:.3f}", flush=True)

    splits: dict[str, Any] = {
        "train_all_idx": train_all_idx,
        "unseen_all_idx": unseen_all_idx,
        "edit_train_idx": edit_train_idx,
        "edit_unseen_idx": edit_unseen_idx,
        "retain_idx": retain_idx,
        "anchor_idx": anchor_idx,
    }
    if args.v4_1:
        splits["edit_train_half_fit_idx"] = edit_train_half_fit_idx
        splits["edit_train_half_holdout_idx"] = edit_train_half_holdout_idx
        _write_medmcqa_preds(results_dir / f"preds_medmcqa_phi4_donor_{vtag}.jsonl", items, donor_corr, donor_pred_idxs, splits)

    gen_bg_prompts = [items[i]["prompt"] for i in gen_bg_idx]
    reworded_edit_items = [{**items[i], "prompt": format_medmcqa_reworded(items[i])} for i in edit_train_idx]
    permuted_edit_items = [format_medmcqa_permuted(items[i]) for i in edit_train_idx]

    arms_out: list[dict[str, Any]] = []
    out_json = results_dir / f"track_b_{vtag}_receipts.json"

    def _save_progress() -> None:
        elapsed_now = round(time.time() - t0, 2)
        est_cus_now = round((elapsed_now / 3600.0) * float(gpu_profile.get("estimated_cu_per_hr", 5.4)), 4)
        partial = {
            "version": "v4.1" if args.v4_1 else "v4",
            "status": "in_progress",
            "gpu_profile": gpu_profile,
            "wall_clock_seconds": elapsed_now,
            "estimated_cus_billed": est_cus_now,
            "base_model": {"id": BASE_MODEL_ID, "rev": BASE_MODEL_REV, "overall_800": round(base_acc, 4)},
            "donor": {**DONOR_SPEC, "overall_800": round(donor_acc, 4), "headroom_pp": round((donor_acc - base_acc) * 100.0, 2)},
            "fixed_format_baseline_audit": fixed_fmt_audit,
            "aligned_word_end_tokens": n_aligned_toks,
            "edit_layers": edit_layers,
            "split_counts": {k: len(v) for k, v in splits.items()},
            "alignment_diags": {"factual": fact_diags, "domain_word_end": dom_diags},
            "arms": arms_out,
        }
        out_json.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")

    # Arm 0: Base
    t_a = time.time()
    arms_out.append(
        _eval_arm(
            "arm0_base", base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows,
            results_dir, device, time.time() - t_a, [], version_tag=vtag, base_corr=base_corr, precomputed_corr=(base_corr, base_pred_idxs),
        )
    )
    _save_progress()

    if args.v4_1:
        assert fixed_fmt_corr is not None and fixed_fmt_audit is not None
        _write_medmcqa_preds(
            results_dir / f"preds_medmcqa_arm0b_base_fixed_format_{vtag}.jsonl",
            items, fixed_fmt_corr[0], fixed_fmt_corr[1], splits,
        )
        arms_out.append({
            "arm": "arm0b_base_fixed_format",
            "extra_params": 0,
            "edit_seconds": 0.0,
            "medmcqa_preds_file": f"preds_medmcqa_arm0b_base_fixed_format_{vtag}.jsonl",
            "medmcqa": {
                "overall_800": fixed_fmt_audit["logit_overall_800"],
                "unseen_400_acc": round(sum(fixed_fmt_corr[0][i] for i in unseen_all_idx) / max(len(unseen_all_idx), 1), 4),
                "edit_train_count": len(edit_train_idx),
                "edit_train_acc": round(sum(fixed_fmt_corr[0][i] for i in edit_train_idx) / max(len(edit_train_idx), 1), 4),
                "edit_unseen_count": len(edit_unseen_idx),
                "edit_unseen_acc": round(sum(fixed_fmt_corr[0][i] for i in edit_unseen_idx) / max(len(edit_unseen_idx), 1), 4),
                "retain_count": len(retain_idx),
                "retain_acc": round(sum(fixed_fmt_corr[0][i] for i in retain_idx) / max(len(retain_idx), 1), 4),
                "anchor_count": len(anchor_idx),
                "anchor_acc": round(sum(fixed_fmt_corr[0][i] for i in anchor_idx) / max(len(anchor_idx), 1), 4),
            },
            "paired_vs_base": {
                "overall_800": compute_paired_stats(fixed_fmt_corr[0], base_corr, None),
                "unseen_400": compute_paired_stats(fixed_fmt_corr[0], base_corr, unseen_all_idx),
                "edit_train": compute_paired_stats(fixed_fmt_corr[0], base_corr, edit_train_idx),
                "edit_unseen": compute_paired_stats(fixed_fmt_corr[0], base_corr, edit_unseen_idx),
            },
            "fixed_format_audit": fixed_fmt_audit,
        })
        _save_progress()

        # Run real lam=2 FIRST to capture exact per-layer Frobenius norm for norm-matched placebo
        real_frob_lam2: dict[int, float] = {}
        _restore_layers(base_mod, orig_snap, device)
        t_a = time.time()
        met_real2 = _apply_imprint_arm(
            base_mod, base_tok, edit_layers, donor_edit_targets, edit_prompts, gen_bg_prompts, json_bg_prompts,
            beta=0.8, lam=2.0, eye_frac=0.05, json_weight=2.0, shuffle_seed=None, device=device, batch_size=16,
            capture_frob_by_layer=real_frob_lam2,
        )
        arms_out.append(
            _eval_arm(
                "arm2_imprint_lam2_real", base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows,
                results_dir, device, time.time() - t_a, met_real2, version_tag=vtag, base_corr=base_corr,
            )
        )
        _save_progress()

        # Unscaled shuffled placebo
        _restore_layers(base_mod, orig_snap, device)
        t_a = time.time()
        met_pl = _apply_imprint_arm(
            base_mod, base_tok, edit_layers, donor_edit_targets, edit_prompts, gen_bg_prompts, json_bg_prompts,
            beta=0.8, lam=2.0, eye_frac=0.05, json_weight=2.0, shuffle_seed=12345, device=device, batch_size=16,
        )
        arms_out.append(
            _eval_arm(
                "arm1_imprint_lam2_placebo", base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows,
                results_dir, device, time.time() - t_a, met_pl, version_tag=vtag, base_corr=base_corr,
            )
        )
        _save_progress()

        # Norm-matched shuffled placebo (exact per-layer ||dW||_F == arm2_imprint_lam2_real)
        _restore_layers(base_mod, orig_snap, device)
        t_a = time.time()
        met_nm = _apply_imprint_arm(
            base_mod, base_tok, edit_layers, donor_edit_targets, edit_prompts, gen_bg_prompts, json_bg_prompts,
            beta=0.8, lam=2.0, eye_frac=0.05, json_weight=2.0, shuffle_seed=12345, device=device, batch_size=16,
            target_frob_by_layer=real_frob_lam2,
        )
        max_frob_diff = max(
            abs(float(m["delta_w_frob"]) - real_frob_lam2[int(m["layer"])]) for m in met_nm
        )
        arms_out.append(
            _eval_arm(
                "arm1b_imprint_lam2_norm_matched_placebo", base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows,
                results_dir, device, time.time() - t_a, met_nm, version_tag=vtag, base_corr=base_corr,
                extra_meta={"max_frob_diff_vs_arm2": round(max_frob_diff, 6)},
            )
        )
        _save_progress()

        # Real lam=5
        _restore_layers(base_mod, orig_snap, device)
        t_a = time.time()
        met_real5 = _apply_imprint_arm(
            base_mod, base_tok, edit_layers, donor_edit_targets, edit_prompts, gen_bg_prompts, json_bg_prompts,
            beta=0.8, lam=5.0, eye_frac=0.05, json_weight=2.0, shuffle_seed=None, device=device, batch_size=16,
        )
        arms_out.append(
            _eval_arm(
                "arm3_imprint_lam5_real", base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows,
                results_dir, device, time.time() - t_a, met_real5, version_tag=vtag, base_corr=base_corr,
            )
        )
        _save_progress()

        # 50/50 split check: edit only first half of edit_train_idx, eval never-edited second half + edit_unseen
        half_prompts = [items[i]["prompt"] for i in edit_train_half_fit_idx]
        half_targets = {l_i: donor_edit_targets[l_i][:, :half_n].contiguous() for l_i in edit_layers}
        _restore_layers(base_mod, orig_snap, device)
        t_a = time.time()
        met_half = _apply_imprint_arm(
            base_mod, base_tok, edit_layers, half_targets, half_prompts, gen_bg_prompts, json_bg_prompts,
            beta=0.8, lam=2.0, eye_frac=0.05, json_weight=2.0, shuffle_seed=None, device=device, batch_size=16,
        )
        arms_out.append(
            _eval_arm(
                "arm2_half_edit_real", base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows,
                results_dir, device, time.time() - t_a, met_half, version_tag=vtag, base_corr=base_corr,
            )
        )
    else:
        for arm_name, lam, shuf in [
            ("arm1_imprint_lam2_placebo", 2.0, 12345),
            ("arm2_imprint_lam2_real", 2.0, None),
            ("arm3_imprint_lam5_real", 5.0, None),
        ]:
            _restore_layers(base_mod, orig_snap, device)
            t_a = time.time()
            met = _apply_imprint_arm(
                base_mod, base_tok, edit_layers, donor_edit_targets, edit_prompts, gen_bg_prompts, json_bg_prompts,
                beta=0.8, lam=lam, eye_frac=0.05, json_weight=2.0, shuffle_seed=shuf, device=device, batch_size=16,
            )
            arms_out.append(
                _eval_arm(arm_name, base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows, results_dir, device, time.time() - t_a, met, version_tag=vtag, base_corr=base_corr)
            )

        for arm_name, shuf in [
            ("arm4_domain_oproj_placebo", 54321),
            ("arm5_domain_oproj_real", None),
        ]:
            _restore_layers(base_mod, orig_snap, device)
            t_a = time.time()
            met = _apply_domain_arm(
                base_mod, base_tok, edit_layers, train_texts, aligned_entries, donor_dom_targets, json_bg_prompts,
                target_kind="o_proj", beta=0.5, lam=5.0, eye_frac=0.05, rank=64, json_weight=2.0, shuffle_seed=shuf, device=device, batch_size=8,
            )
            arms_out.append(
                _eval_arm(arm_name, base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows, results_dir, device, time.time() - t_a, met, version_tag=vtag, base_corr=base_corr)
            )

        _restore_layers(base_mod, orig_snap, device)
        t_a = time.time()
        met_o = _apply_domain_arm(
            base_mod, base_tok, edit_layers, train_texts, aligned_entries, donor_dom_targets, json_bg_prompts,
            target_kind="o_proj", beta=0.4, lam=5.0, eye_frac=0.05, rank=64, json_weight=2.0, shuffle_seed=None, device=device, batch_size=8,
        )
        met_d = _apply_domain_arm(
            base_mod, base_tok, edit_layers, train_texts, aligned_entries, donor_dom_targets, json_bg_prompts,
            target_kind="down_proj", beta=0.3, lam=10.0, eye_frac=0.05, rank=64, json_weight=2.0, shuffle_seed=None, device=device, batch_size=8,
        )
        arms_out.append(
            _eval_arm("arm6_domain_hybrid_real", base_mod, base_tok, items, splits, reworded_edit_items, permuted_edit_items, cms_gold_rows, results_dir, device, time.time() - t_a, met_o + met_d, version_tag=vtag, base_corr=base_corr)
        )

    elapsed = round(time.time() - t0, 2)
    est_cus = round((elapsed / 3600.0) * float(gpu_profile.get("estimated_cu_per_hr", 5.4)), 4)
    receipt = {
        "version": "v4.1" if args.v4_1 else "v4",
        "status": "verified_gpu_run",
        "gpu_profile": gpu_profile,
        "wall_clock_seconds": elapsed,
        "estimated_cus_billed": est_cus,
        "base_model": {"id": BASE_MODEL_ID, "rev": BASE_MODEL_REV, "overall_800": round(base_acc, 4)},
        "donor": {**DONOR_SPEC, "overall_800": round(donor_acc, 4), "headroom_pp": round((donor_acc - base_acc) * 100.0, 2)},
        "fixed_format_baseline_audit": fixed_fmt_audit,
        "aligned_word_end_tokens": n_aligned_toks,
        "edit_layers": edit_layers,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "alignment_diags": {"factual": fact_diags, "domain_word_end": dom_diags},
        "arms": arms_out,
    }
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tag_upper = vtag.upper()
    print(f"=== TRACK_B_{tag_upper}_RECEIPT_JSON_START ===", flush=True)
    print(json.dumps(receipt), flush=True)
    print(f"=== TRACK_B_{tag_upper}_RECEIPT_JSON_END ===", flush=True)
    print(f"[track_b_{vtag}] Done in {elapsed:.1f}s (est {est_cus:.4f} CUs).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
