#!/usr/bin/env python3
"""Track B v3.1 Runner: Cross-Family AlphaEdit / Plato's Imprint Null-Space Compiler (Zero Gradients).

Upgrades over v3:
1. Stronger ungated cross-family donor pool with VRAM guards (`phi-4`, `Mistral-Nemo-12B`,
   `Llama3-OpenBioLLM-8B`, `Hermes-3-Llama-3.1-8B`, plus same-family ref `Qwen2.5-7B-Instruct`).
2. Left-padded batched inference (`attention_mask` + `padding_side="left"`) across MedMCQA eval,
   donor hidden-state capture, and Woodbury key collection (~10x faster than batch_size=1).
3. Held-out generalization split (`n_medmcqa=800`): alternating 50/50 split of donor-only wins into
   `edit_train` (imprinted via Woodbury) and `edit_heldout` (never seen during Procrustes or Woodbury).
4. Targeted mid-late factual layers (`12..23` of Qwen2.5-3B's 36 layers) with tighter null-space lock
   (`beta=0.25, lam=50.0, mu=2.0, json_weight=4.0`) to keep CMS decoding/JSON layers untouched.
5. Five zero-gradient, zero-extra-param arms:
     - arm0_base_qwen25_3b
     - arm1_cross_family_shuffled_placebo (best_cross, R -> R_pi)
     - arm2_cross_family_imprint_real (best_cross)
     - arm3_same_family_imprint_ref (Qwen2.5-7B-Instruct)
     - arm4_multi_family_fusion_real (best_cross followed sequentially by distinct second_cross,
       protecting anchor + JSON + best_cross edit_train keys)
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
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
    solve_woodbury_nullspace_delta,
)

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
BASE_MODEL_REV = "aa8e72537993"

CANDIDATE_DONORS: list[dict[str, Any]] = [
    {
        "slug": "phi4_14b",
        "id": "microsoft/phi-4",
        "rev": "2db69c1c3e91",
        "license": "MIT",
        "family": "cross_family",
        "tok_family": "phi4",
        "min_vram_gb": 33.0,
        "batch_size": 4,
    },
    {
        "slug": "mistral_nemo_12b",
        "id": "mistralai/Mistral-Nemo-Instruct-2407",
        "rev": "04d8a90549d2",
        "license": "Apache-2.0",
        "family": "cross_family",
        "tok_family": "mistral_tekken",
        "min_vram_gb": 27.0,
        "batch_size": 4,
    },
    {
        "slug": "openbiollm_8b",
        "id": "aaditya/Llama3-OpenBioLLM-8B",
        "rev": "70d6bb521cab",
        "license": "Llama-3",
        "family": "cross_family",
        "tok_family": "llama3",
        "min_vram_gb": 18.5,
        "batch_size": 12,
    },
    {
        "slug": "hermes3_llama31_8b",
        "id": "NousResearch/Hermes-3-Llama-3.1-8B",
        "rev": "896ea440e5a9",
        "license": "Llama-3",
        "family": "cross_family",
        "tok_family": "llama3",
        "min_vram_gb": 18.5,
        "batch_size": 12,
    },
    {
        "slug": "qwen25_7b",
        "id": "Qwen/Qwen2.5-7B-Instruct",
        "rev": "main",
        "license": "Apache-2.0",
        "family": "same_family_ref",
        "tok_family": "qwen25",
        "min_vram_gb": 17.5,
        "batch_size": 12,
    },
]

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

LETTERS = ("A", "B", "C", "D")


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
    return (
        f"\nQuestion: {row['question'].strip()}\n"
        f"A) {row['opa'].strip()}\n"
        f"B) {row['opb'].strip()}\n"
        f"C) {row['opc'].strip()}\n"
        f"D) {row['opd'].strip()}\n"
        "Answer:"
    )


def load_medmcqa_subset(max_items: int = 800, seed: int = 42) -> list[dict[str, Any]]:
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
        items.append(
            {
                "id": str(row.get("id") or len(items)),
                "question": q,
                "opa": str(row["opa"]),
                "opb": str(row["opb"]),
                "opc": str(row["opc"]),
                "opd": str(row["opd"]),
                "label": int(cop),
                "prompt": format_medmcqa_prompt(row),
            }
        )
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
) -> list[bool]:
    model.eval()
    l_ids = _letter_token_ids(tokenizer)
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    correct: list[bool] = []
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
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, -1, l_ids].float()
            preds = torch.argmax(logits, dim=-1).tolist()
            for pred, row in zip(preds, batch_items):
                correct.append(int(pred) == int(row["label"]))
    finally:
        tokenizer.padding_side = orig_side
    return correct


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
    """Capture last-token post-block residual states `[N, d_model]` at specified layers using left padding."""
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
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            hs = out.hidden_states
            for l_i in layer_indices:
                # hidden_states[l_i + 1] is the output after transformer block l_i
                buf[l_i].append(hs[l_i + 1][:, -1].detach().cpu().to(dtype=torch.float32))
            del out
    finally:
        tokenizer.padding_side = orig_side
    return {l_i: torch.cat(v, dim=0) for l_i, v in buf.items()}


@torch.no_grad()
def collect_down_proj_keys_and_resid(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_idx: int,
    device: str,
    batch_size: int = 16,
    max_length: int = 384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture last-token `down_proj` input keys `[d_ff, N]` and block output residuals `[d_model, N]`."""
    model.eval()
    _ensure_pad_token(tokenizer)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    layer = model.model.layers[layer_idx]
    down_mod = layer.mlp.down_proj
    cap_k: list[torch.Tensor] = []
    cap_h: list[torch.Tensor] = []

    def _pre_hook(_m, inp, kwargs):
        x = inp[0] if len(inp) > 0 else next((v for v in kwargs.values() if isinstance(v, torch.Tensor)), None)
        if x is None:
            raise RuntimeError(f"down_proj pre-hook received no tensor input; kwargs={list(kwargs.keys())}")
        cap_k.append(x[:, -1].detach().cpu().to(dtype=torch.float64))

    def _out_hook(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        cap_h.append(t[:, -1].detach().cpu().to(dtype=torch.float64))

    hk = down_mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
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
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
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


def _split_donor_indices(
    base_corr: Sequence[bool],
    donor_corr: Sequence[bool],
    max_edit_each: int = 120,
    max_anchor: int = 150,
    max_retain: int = 150,
) -> dict[str, list[int]]:
    both_idx = [i for i, (b, d) in enumerate(zip(base_corr, donor_corr)) if b and d]
    donor_only_idx = [i for i, (b, d) in enumerate(zip(base_corr, donor_corr)) if (not b) and d]
    base_only_idx = [i for i, (b, d) in enumerate(zip(base_corr, donor_corr)) if b and (not d)]
    edit_train_idx = donor_only_idx[0::2][:max_edit_each]
    edit_heldout_idx = donor_only_idx[1::2][:max_edit_each]
    anchor_idx = both_idx[:max_anchor]
    retain_idx = (both_idx[max_anchor:] + base_only_idx)[:max_retain]
    if len(retain_idx) < 20:
        retain_idx = both_idx[max(0, len(both_idx) - 80) :]
    return {
        "anchor_idx": anchor_idx,
        "edit_train_idx": edit_train_idx,
        "edit_heldout_idx": edit_heldout_idx,
        "retain_idx": retain_idx,
        "donor_only_total": len(donor_only_idx),
    }


def _apply_imprint_stage(
    base_model: Any,
    base_tok: Any,
    edit_layers: Sequence[int],
    donor_edit_targets: Mapping[int, torch.Tensor],
    edit_prompts: Sequence[str],
    gen_bg_prompts: Sequence[str],
    json_bg_prompts: Sequence[str],
    extra_protect_prompts: Sequence[str],
    beta: float,
    lam: float,
    mu: float,
    json_weight: float,
    shuffle_seed: int | None,
    device: str,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    stage_metrics: list[dict[str, Any]] = []
    if not edit_prompts:
        return stage_metrics
    bg_all = list(gen_bg_prompts) + list(extra_protect_prompts)
    for l_i in edit_layers:
        k_edit, h_curr = collect_down_proj_keys_and_resid(
            base_model, base_tok, edit_prompts, l_i, device=device, batch_size=batch_size
        )
        k_gen, _ = collect_down_proj_keys_and_resid(
            base_model, base_tok, bg_all, l_i, device=device, batch_size=batch_size
        )
        k_json, _ = collect_down_proj_keys_and_resid(
            base_model, base_tok, json_bg_prompts, l_i, device=device, batch_size=max(4, batch_size // 4), max_length=1536
        )
        b_bg = make_combined_json_background_keys(k_gen, k_json, json_weight=json_weight)
        h_tgt = donor_edit_targets[l_i].to(dtype=torch.float64)
        r_gap = float(beta) * (h_tgt - h_curr)
        delta_w = solve_woodbury_nullspace_delta(k_edit, r_gap, b_bg, lam=lam, mu=mu, shuffle_seed=shuffle_seed)
        met = compute_nullspace_metrics(delta_w, k_edit, r_gap, b_bg)
        stage_metrics.append({"layer": l_i, **met})
        with torch.no_grad():
            w_param = base_model.model.layers[l_i].mlp.down_proj.weight
            updated = (w_param.detach().cpu().to(dtype=torch.float64) + delta_w).to(dtype=w_param.dtype)
            w_param.copy_(updated.to(device=device))
    return stage_metrics


def _eval_and_score_arm(
    arm_name: str,
    donors_used: Sequence[str],
    base_model: Any,
    base_tok: Any,
    eval_items: Sequence[Mapping[str, Any]],
    anchor_idx: Sequence[int],
    edit_train_idx: Sequence[int],
    edit_heldout_idx: Sequence[int],
    retain_idx: Sequence[int],
    cms_gold_rows: Sequence[Mapping[str, Any]],
    results_dir: Path,
    device: str,
    edit_secs: float,
    layer_metrics: list[dict[str, Any]],
    batch_size: int = 16,
) -> dict[str, Any]:
    corr = evaluate_medmcqa_zero_shot(base_model, base_tok, eval_items, device=device, batch_size=batch_size)
    et_rec = sum(corr[i] for i in edit_train_idx) / max(len(edit_train_idx), 1)
    eh_rec = sum(corr[i] for i in edit_heldout_idx) / max(len(edit_heldout_idx), 1)
    retain_acc = sum(corr[i] for i in retain_idx) / max(len(retain_idx), 1)
    anchor_acc = sum(corr[i] for i in anchor_idx) / max(len(anchor_idx), 1)
    overall_acc = sum(corr) / max(len(corr), 1)

    preds = predict_cms_rows(base_model, base_tok, cms_gold_rows, device=device)
    pred_path = results_dir / f"preds_{arm_name}_v3_1.jsonl"
    ver_path = results_dir / f"verifier_{arm_name}_v3_1.json"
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
    v_data = json.loads(ver_path.read_text(encoding="utf-8"))
    c32 = v_data["headline_cleaned_32_strict"]
    json_rate = float(c32.get("json_validity_rate", 0.0))
    f1 = float(c32.get("clause_only_composite_f1", 0.0))
    neg_flip_rate = float(c32.get("negation_flip_rate", 0.0))
    print(
        f"[track_b_v3_1] {arm_name}: edit_train={et_rec:.1%} ({sum(corr[i] for i in edit_train_idx)}/{len(edit_train_idx)}) "
        f"| edit_heldout={eh_rec:.1%} ({sum(corr[i] for i in edit_heldout_idx)}/{len(edit_heldout_idx)}) "
        f"| retain={retain_acc:.1%} | anchor={anchor_acc:.1%} | overall={overall_acc:.1%} "
        f"| CMS_F1={f1:.1%} | JSON={json_rate:.1%} | neg_flip={neg_flip_rate:.1%} ({edit_secs:.1f}s)",
        flush=True,
    )
    return {
        "arm": arm_name,
        "donors_used": list(donors_used),
        "extra_params": 0,
        "edit_seconds": round(edit_secs, 2),
        "medmcqa": {
            "overall_acc": round(overall_acc, 4),
            "edit_train_count": len(edit_train_idx),
            "edit_train_recovery": round(et_rec, 4),
            "edit_heldout_count": len(edit_heldout_idx),
            "edit_heldout_recovery": round(eh_rec, 4),
            "retain_count": len(retain_idx),
            "retain_acc": round(retain_acc, 4),
            "anchor_count": len(anchor_idx),
            "anchor_acc": round(anchor_acc, 4),
        },
        "cms_cleaned_32": c32,
        "layer_metrics": layer_metrics,
    }


def _restore_base(base_model: Any, orig_down_weights: Mapping[int, torch.Tensor], device: str) -> None:
    with torch.no_grad():
        for l_i, w_orig in orig_down_weights.items():
            base_model.model.layers[l_i].mlp.down_proj.weight.copy_(w_orig.to(device=device))


def _fit_donor_targets(
    donor_spec: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    anchor_idx: Sequence[int],
    edit_train_idx: Sequence[int],
    edit_layers: Sequence[int],
    base_anchor_hs: Mapping[int, torch.Tensor],
    device: str,
) -> tuple[dict[int, torch.Tensor], list[dict[str, Any]]]:
    """Load ONE donor, capture anchor + edit_train hidden states, fit Procrustes targets, purge HF cache."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[track_b_v3_1] Extracting trajectory states from {donor_spec['id']}...", flush=True)
    d_tok = AutoTokenizer.from_pretrained(donor_spec["id"], revision=donor_spec["rev"])
    _ensure_pad_token(d_tok)
    d_mod = AutoModelForCausalLM.from_pretrained(
        donor_spec["id"],
        revision=donor_spec["rev"],
        torch_dtype=torch.bfloat16,
        **_low_cpu_mem_kwargs(),
    ).to(device)
    n_base_layers = 36
    n_d_layers = int(d_mod.config.num_hidden_layers)
    donor_layer_map = {l_b: round(l_b * (n_d_layers - 1) / max(n_base_layers - 1, 1)) for l_b in edit_layers}
    donor_unique_ls = sorted(set(donor_layer_map.values()))
    anchor_prompts = [items[i]["prompt"] for i in anchor_idx]
    edit_prompts = [items[i]["prompt"] for i in edit_train_idx]
    bs = int(donor_spec.get("batch_size", 8))

    d_anchor_hs = collect_last_token_layer_states(d_mod, d_tok, anchor_prompts, donor_unique_ls, device=device, batch_size=bs)
    d_edit_hs = collect_last_token_layer_states(d_mod, d_tok, edit_prompts, donor_unique_ls, device=device, batch_size=bs)

    del d_mod, d_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _purge_hf_model_cache(donor_spec["id"])

    targets: dict[int, torch.Tensor] = {}
    diags: list[dict[str, Any]] = []
    for l_b in edit_layers:
        l_d = donor_layer_map[l_b]
        tmap = fit_trajectory_procrustes(base_anchor_hs[l_b], d_anchor_hs[l_d], whiten_alpha=0.5, whiten_gamma=1e-2)
        targets[l_b] = tmap.project(d_edit_hs[l_d]).T.contiguous()
        diags.append({"base_layer": l_b, "donor_layer": l_d, **tmap.diagnostics})
    mean_cka = sum(d["cka_whitened_aligned"] for d in diags) / max(len(diags), 1)
    print(f"[track_b_v3_1]   {donor_spec['slug']}: {len(edit_layers)} layers fit (mean CKA_w={mean_cka:.3f})", flush=True)
    return targets, diags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track B v3.1 cross-family AlphaEdit / Plato's Imprint compiler.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/foldbank_work"))
    parser.add_argument("--max-medmcqa", type=int, default=800)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--lam", type=float, default=50.0)
    parser.add_argument("--mu", type=float, default=2.0)
    parser.add_argument("--json-weight", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--no-mount", action="store_true")
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args(argv)

    gpu_prof = colab_utils.detect_gpu_profile()
    device = "cpu" if args.dry_run_cpu else gpu_prof["device"]

    try:
        if not args.dry_run_cpu and not args.no_mount:
            colab_utils.mount_google_drive()

        if args.dry_run_cpu:
            train_cms = _load_cms_rows(VERIFIER_DIR / "train_teacher_120.jsonl")
            gold_cms = _load_cms_rows(VERIFIER_DIR / "gold_eval_36.jsonl")
            torch.manual_seed(0)
            ha = torch.randn((40, 16), dtype=torch.float64)
            hm = torch.randn((40, 24), dtype=torch.float64)
            tm = fit_trajectory_procrustes(ha, hm, whiten_alpha=0.5)
            ke = torch.randn((64, 8), dtype=torch.float64)
            rg = torch.randn((16, 8), dtype=torch.float64)
            bg = make_combined_json_background_keys(
                torch.randn((64, 12), dtype=torch.float64),
                torch.randn((64, 6), dtype=torch.float64),
                json_weight=args.json_weight,
            )
            dw = solve_woodbury_nullspace_delta(ke, rg, bg, lam=args.lam, mu=args.mu)
            met = compute_nullspace_metrics(dw, ke, rg, bg)
            print(json.dumps({
                "dry_run_cpu": True,
                "version": "v3.1",
                "train_cms": len(train_cms),
                "gold_cms": len(gold_cms),
                "edit_layers": list(range(12, 24)),
                "hyperparams": {"beta": args.beta, "lam": args.lam, "mu": args.mu, "json_weight": args.json_weight},
                "procrustes_diag": tm.diagnostics,
                "woodbury_metrics": met,
                "extra_params": 0,
            }, indent=2))
            return 0

        from transformers import AutoModelForCausalLM, AutoTokenizer

        t_all = time.perf_counter()
        results_dir = args.work_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        train_cms = _load_cms_rows(VERIFIER_DIR / "train_teacher_120.jsonl")
        gold_cms = _load_cms_rows(VERIFIER_DIR / "gold_eval_36.jsonl")
        items = load_medmcqa_subset(max_items=args.max_medmcqa)
        print(f"[track_b_v3_1] Loaded {len(items)} closed-book MedMCQA validation items on {gpu_prof['gpu_name']} ({gpu_prof['vram_gb']:.1f} GB).", flush=True)

        # 1. Pre-flight zero-shot evaluation of BASE Qwen2.5-3B-Instruct
        base_tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REV)
        _ensure_pad_token(base_tok)
        base_mod = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, revision=BASE_MODEL_REV, torch_dtype=torch.bfloat16, **_low_cpu_mem_kwargs()
        ).to(device)
        base_params = sum(p.numel() for p in base_mod.parameters())
        base_corr = evaluate_medmcqa_zero_shot(base_mod, base_tok, items, device=device, batch_size=args.batch_size)
        base_acc = sum(base_corr) / max(len(base_corr), 1)
        print(f"[track_b_v3_1] BASE {BASE_MODEL_ID} MedMCQA zero-shot: {base_acc:.1%} ({sum(base_corr)}/{len(base_corr)})", flush=True)

        base_mod.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Pre-flight donor headroom gate across VRAM-eligible candidates
        headroom_table: list[dict[str, Any]] = []
        skipped_donors: list[dict[str, Any]] = []
        donor_correct_map: dict[str, list[bool]] = {}
        eval_specs: dict[str, dict[str, Any]] = {}
        for spec in CANDIDATE_DONORS:
            if float(gpu_prof["vram_gb"]) < float(spec["min_vram_gb"]):
                msg = f"vram {gpu_prof['vram_gb']:.1f} GB < min {spec['min_vram_gb']:.1f} GB"
                print(f"[track_b_v3_1] Skipping {spec['id']}: {msg}", flush=True)
                skipped_donors.append({"id": spec["id"], "slug": spec["slug"], "reason": msg})
                continue
            print(f"[track_b_v3_1] Headroom gate checking {spec['id']} (bs={spec['batch_size']})...", flush=True)
            try:
                d_tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
                _ensure_pad_token(d_tok)
                d_mod = AutoModelForCausalLM.from_pretrained(
                    spec["id"],
                    revision=spec["rev"],
                    torch_dtype=torch.bfloat16,
                    **_low_cpu_mem_kwargs(),
                ).to(device)
                d_corr = evaluate_medmcqa_zero_shot(d_mod, d_tok, items, device=device, batch_size=int(spec["batch_size"]))
                del d_mod, d_tok
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _purge_hf_model_cache(spec["id"])
            except Exception as exc:
                print(f"[track_b_v3_1]   ERROR checking {spec['id']}: {exc}", flush=True)
                skipped_donors.append({"id": spec["id"], "slug": spec["slug"], "reason": str(exc)})
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _purge_hf_model_cache(spec["id"])
                continue

            d_acc = sum(d_corr) / max(len(d_corr), 1)
            donor_only = sum(1 for b, d in zip(base_corr, d_corr) if (not b) and d)
            gap = d_acc - base_acc
            rec = {
                "slug": spec["slug"],
                "id": spec["id"],
                "rev": spec["rev"],
                "license": spec["license"],
                "family": spec["family"],
                "tok_family": spec["tok_family"],
                "acc": round(d_acc, 4),
                "headroom_pp": round(gap * 100.0, 2),
                "donor_only_count": donor_only,
            }
            headroom_table.append(rec)
            donor_correct_map[spec["slug"]] = d_corr
            eval_specs[spec["slug"]] = spec
            print(f"[track_b_v3_1]   {spec['slug']}: acc={d_acc:.1%} headroom={gap*100:+.2f}pp donor_only={donor_only}", flush=True)

        cross_recs = sorted(
            [r for r in headroom_table if r["family"] == "cross_family"],
            key=lambda r: r["acc"],
            reverse=True,
        )
        same_rec = next((r for r in headroom_table if r["slug"] == "qwen25_7b"), None)
        if not cross_recs:
            raise RuntimeError("No cross-family donor completed headroom evaluation.")
        best_cross_rec = cross_recs[0]
        distinct_cross = [r for r in cross_recs[1:] if r["tok_family"] != best_cross_rec["tok_family"]]
        second_rec = distinct_cross[0] if distinct_cross else (same_rec or (cross_recs[1] if len(cross_recs) > 1 else best_cross_rec))
        print(
            f"[track_b_v3_1] Selected best_cross={best_cross_rec['id']} ({best_cross_rec['headroom_pp']:+.2f}pp), "
            f"second_donor={second_rec['id']} ({second_rec['headroom_pp']:+.2f}pp), "
            f"same_family_ref={same_rec['id'] if same_rec else 'none'}",
            flush=True,
        )

        # Build splits per selected donor
        split_best = _split_donor_indices(base_corr, donor_correct_map[best_cross_rec["slug"]])
        split_same = _split_donor_indices(base_corr, donor_correct_map[same_rec["slug"]]) if same_rec else split_best
        split_second = _split_donor_indices(base_corr, donor_correct_map[second_rec["slug"]])

        # Mid-late factual layers of Qwen2.5-3B (stay out of decoding/JSON layers 24..35)
        edit_layers = list(range(12, 24))

        # Collect base anchor states once on GPU for each donor's anchor slice (shared anchor_idx from best_cross for clean comparisons)
        base_mod.to(device)
        anchor_idx = split_best["anchor_idx"]
        anchor_prompts = [items[i]["prompt"] for i in anchor_idx]
        base_anchor_hs = collect_last_token_layer_states(
            base_mod, base_tok, anchor_prompts, edit_layers, device=device, batch_size=args.batch_size
        )
        orig_down = {l_i: base_mod.model.layers[l_i].mlp.down_proj.weight.detach().cpu().clone() for l_i in edit_layers}
        base_mod.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Extract CPU-cached Procrustes targets for best_cross, same_family_ref, and second_donor (one donor on GPU at a time)
        needed_slugs = [best_cross_rec["slug"]]
        if same_rec and same_rec["slug"] not in needed_slugs:
            needed_slugs.append(same_rec["slug"])
        if second_rec["slug"] not in needed_slugs:
            needed_slugs.append(second_rec["slug"])

        donor_targets: dict[str, dict[int, torch.Tensor]] = {}
        donor_align_diags: dict[str, list[dict[str, Any]]] = {}
        donor_edit_train_map: dict[str, list[int]] = {
            best_cross_rec["slug"]: split_best["edit_train_idx"],
        }
        if same_rec:
            donor_edit_train_map[same_rec["slug"]] = split_same["edit_train_idx"]
        donor_edit_train_map[second_rec["slug"]] = split_second["edit_train_idx"]

        for slug in needed_slugs:
            tgts, dgs = _fit_donor_targets(
                eval_specs[slug],
                items,
                anchor_idx,
                donor_edit_train_map[slug],
                edit_layers,
                base_anchor_hs,
                device=device,
            )
            donor_targets[slug] = tgts
            donor_align_diags[slug] = dgs

        # Bring base Qwen2.5-3B back to GPU and run all 5 zero-gradient arms
        base_mod.to(device)
        gen_bg_prompts = anchor_prompts[:120]
        json_bg_prompts = [_render_chat(base_tok, r["user_prompt"], r["ground_truth_json"]) for r in train_cms[:60]]
        arm_results: list[dict[str, Any]] = []

        # Arm 0: Base
        arm_results.append(
            _eval_and_score_arm(
                "arm0_base_qwen25_3b",
                [],
                base_mod,
                base_tok,
                items,
                anchor_idx,
                split_best["edit_train_idx"],
                split_best["edit_heldout_idx"],
                split_best["retain_idx"],
                gold_cms,
                results_dir,
                device,
                edit_secs=0.0,
                layer_metrics=[],
                batch_size=args.batch_size,
            )
        )

        # Arm 1: Cross-family shuffled placebo
        _restore_base(base_mod, orig_down, device)
        t0 = time.perf_counter()
        lm1 = _apply_imprint_stage(
            base_mod,
            base_tok,
            edit_layers,
            donor_targets[best_cross_rec["slug"]],
            [items[i]["prompt"] for i in split_best["edit_train_idx"]],
            gen_bg_prompts,
            json_bg_prompts,
            extra_protect_prompts=[],
            beta=args.beta,
            lam=args.lam,
            mu=args.mu,
            json_weight=args.json_weight,
            shuffle_seed=42,
            device=device,
            batch_size=args.batch_size,
        )
        arm_results.append(
            _eval_and_score_arm(
                "arm1_cross_family_shuffled_placebo",
                [best_cross_rec["id"]],
                base_mod,
                base_tok,
                items,
                anchor_idx,
                split_best["edit_train_idx"],
                split_best["edit_heldout_idx"],
                split_best["retain_idx"],
                gold_cms,
                results_dir,
                device,
                edit_secs=time.perf_counter() - t0,
                layer_metrics=lm1,
                batch_size=args.batch_size,
            )
        )

        # Arm 2: Cross-family real imprint
        _restore_base(base_mod, orig_down, device)
        t0 = time.perf_counter()
        lm2 = _apply_imprint_stage(
            base_mod,
            base_tok,
            edit_layers,
            donor_targets[best_cross_rec["slug"]],
            [items[i]["prompt"] for i in split_best["edit_train_idx"]],
            gen_bg_prompts,
            json_bg_prompts,
            extra_protect_prompts=[],
            beta=args.beta,
            lam=args.lam,
            mu=args.mu,
            json_weight=args.json_weight,
            shuffle_seed=None,
            device=device,
            batch_size=args.batch_size,
        )
        arm_results.append(
            _eval_and_score_arm(
                "arm2_cross_family_imprint_real",
                [best_cross_rec["id"]],
                base_mod,
                base_tok,
                items,
                anchor_idx,
                split_best["edit_train_idx"],
                split_best["edit_heldout_idx"],
                split_best["retain_idx"],
                gold_cms,
                results_dir,
                device,
                edit_secs=time.perf_counter() - t0,
                layer_metrics=lm2,
                batch_size=args.batch_size,
            )
        )

        # Arm 3: Same-family reference (Qwen2.5-7B-Instruct)
        if same_rec:
            _restore_base(base_mod, orig_down, device)
            t0 = time.perf_counter()
            lm3 = _apply_imprint_stage(
                base_mod,
                base_tok,
                edit_layers,
                donor_targets[same_rec["slug"]],
                [items[i]["prompt"] for i in split_same["edit_train_idx"]],
                gen_bg_prompts,
                json_bg_prompts,
                extra_protect_prompts=[],
                beta=args.beta,
                lam=args.lam,
                mu=args.mu,
                json_weight=args.json_weight,
                shuffle_seed=None,
                device=device,
                batch_size=args.batch_size,
            )
            arm_results.append(
                _eval_and_score_arm(
                    "arm3_same_family_imprint_ref",
                    [same_rec["id"]],
                    base_mod,
                    base_tok,
                    items,
                    anchor_idx,
                    split_same["edit_train_idx"],
                    split_same["edit_heldout_idx"],
                    split_same["retain_idx"],
                    gold_cms,
                    results_dir,
                    device,
                    edit_secs=time.perf_counter() - t0,
                    layer_metrics=lm3,
                    batch_size=args.batch_size,
                )
            )

        # Arm 4: Multi-family sequential fusion (best_cross -> distinct second_donor protecting best_cross edit_train)
        _restore_base(base_mod, orig_down, device)
        t0 = time.perf_counter()
        best_et = split_best["edit_train_idx"]
        best_et_set = set(best_et)
        second_et_all = split_second["edit_train_idx"]
        keep_pos = [pos for pos, idx in enumerate(second_et_all) if idx not in best_et_set]
        second_et_new = [second_et_all[pos] for pos in keep_pos]
        second_tgts_new = {
            l_i: donor_targets[second_rec["slug"]][l_i][:, keep_pos] for l_i in edit_layers
        } if keep_pos else {}
        lm4_a = _apply_imprint_stage(
            base_mod,
            base_tok,
            edit_layers,
            donor_targets[best_cross_rec["slug"]],
            [items[i]["prompt"] for i in best_et],
            gen_bg_prompts,
            json_bg_prompts,
            extra_protect_prompts=[],
            beta=args.beta,
            lam=args.lam,
            mu=args.mu,
            json_weight=args.json_weight,
            shuffle_seed=None,
            device=device,
            batch_size=args.batch_size,
        )
        lm4_b = _apply_imprint_stage(
            base_mod,
            base_tok,
            edit_layers,
            second_tgts_new,
            [items[i]["prompt"] for i in second_et_new],
            gen_bg_prompts,
            json_bg_prompts,
            extra_protect_prompts=[items[i]["prompt"] for i in best_et],
            beta=args.beta,
            lam=args.lam,
            mu=args.mu,
            json_weight=args.json_weight,
            shuffle_seed=None,
            device=device,
            batch_size=args.batch_size,
        ) if second_et_new else []
        union_et = sorted(set(best_et) | set(second_et_new))
        union_eh = sorted(set(split_best["edit_heldout_idx"]) | set(split_second["edit_heldout_idx"]))
        arm_results.append(
            _eval_and_score_arm(
                "arm4_multi_family_fusion_real",
                [best_cross_rec["id"], second_rec["id"]],
                base_mod,
                base_tok,
                items,
                anchor_idx,
                union_et,
                union_eh,
                split_best["retain_idx"],
                gold_cms,
                results_dir,
                device,
                edit_secs=time.perf_counter() - t0,
                layer_metrics=[{"stage": "primary", **m} for m in lm4_a] + [{"stage": "secondary", **m} for m in lm4_b],
                batch_size=args.batch_size,
            )
        )

        wall_s = time.perf_counter() - t_all
        payload = {
            "version": "v3.1",
            "status": "verified_gpu_run",
            "gpu_profile": gpu_prof,
            "wall_clock_seconds": round(wall_s, 2),
            "estimated_cus_billed": round((wall_s / 3600.0) * gpu_prof["estimated_cu_per_hr"], 4),
            "base_model": {"id": BASE_MODEL_ID, "rev": BASE_MODEL_REV, "params": int(base_params), "medmcqa_acc": round(base_acc, 4)},
            "headroom_gate": headroom_table,
            "skipped_donors": skipped_donors,
            "selected_donors": {
                "best_cross": best_cross_rec,
                "second_donor": second_rec,
                "same_family_ref": same_rec,
            },
            "split_counts": {
                "total": len(items),
                "anchor": len(anchor_idx),
                "best_cross_edit_train": len(split_best["edit_train_idx"]),
                "best_cross_edit_heldout": len(split_best["edit_heldout_idx"]),
                "best_cross_retain": len(split_best["retain_idx"]),
                "union_edit_train": len(union_et),
                "union_edit_heldout": len(union_eh),
            },
            "hyperparams": {
                "beta": args.beta,
                "lam": args.lam,
                "mu": args.mu,
                "json_weight": args.json_weight,
                "edit_layers": edit_layers,
                "batch_size": args.batch_size,
            },
            "alignment_diags": donor_align_diags,
            "arms": arm_results,
        }
        out_path = results_dir / "track_b_v3_1_receipts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print("=== TRACK_B_V3_1_RECEIPT_JSON_START ===", flush=True)
        print(json.dumps(payload), flush=True)
        print("=== TRACK_B_V3_1_RECEIPT_JSON_END ===", flush=True)
        return 0
    finally:
        if not args.dry_run_cpu and not args.no_unassign:
            colab_utils.unassign_colab_runtime("track_b_v3_1 finished")


if __name__ == "__main__":
    raise SystemExit(main())
