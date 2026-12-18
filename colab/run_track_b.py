#!/usr/bin/env python3
"""Track B Runner: Qwen2.5-3B-Instruct (bf16) + FoldBank on SHA-256-locked CMS Medicare Rules.

Compares 4 apples-to-apples arms, each collapsed to plain Qwen2.5-3B-Instruct (`0` extra params,
`0%` inference overhead) and scored by untouched `cms_verifier/score_submission.py`:
  1. arm1a_sft_only (Standard LoRA SFT-only, closing Caveat #3)
  2. arm1b_sft_grpo (Standard LoRA SFT+GRPO in bf16)
  3. arm2_foldbank_random (FoldBank-Random null control -> folded)
  4. arm3_foldbank_crossfamily (4 heterogeneous open donors -> folded)
"""

from __future__ import annotations

import argparse
import base64
import copy
import gc
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIER_DIR = REPO_ROOT / "cms_verifier"
for p in (REPO_ROOT, VERIFIER_DIR, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import colab_utils  # noqa: E402
import rewards  # noqa: E402
from foldbank import (  # noqa: E402
    FoldBankConfig,
    align_hidden_states_procrustes,
    build_foldbank_param_groups,
    donor_weight_shares,
    fold_model,
    load_donor_bank_safetensors,
    make_random_orthogonal_control,
    project_donor_linear_weights,
    save_donor_bank_safetensors,
    set_eval_weight_cache,
    verify_exact_fold,
)
from foldbank.align import collect_word_ending_states  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
BASE_MODEL_REV = "aa8e72537993"
UPPER_LAYERS = tuple(range(18, 36))

TRACK_B_DONORS: list[dict[str, str]] = [
    {"slug": "biomistral_7b", "id": "BioMistral/BioMistral-7B", "rev": "9a11e1ffa817", "license": "Apache-2.0"},
    {"slug": "mistral_7b_v03", "id": "mistralai/Mistral-7B-Instruct-v0.3", "rev": "c170c708c41d", "license": "Apache-2.0"},
    {"slug": "phi35_mini", "id": "microsoft/Phi-3.5-mini-instruct", "rev": "2fe192450127", "license": "MIT"},
    {"slug": "granite_31_2b", "id": "ibm-granite/granite-3.1-2b-instruct", "rev": "bbc2aed595bd", "license": "Apache-2.0"},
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


def load_cms_split(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        gt = raw.get("ground_truth")
        rows.append(
            {
                "lcd_id": raw["lcd_id"],
                "user_prompt": format_cms_prompt(raw),
                "ground_truth": gt,
                "ground_truth_json": json.dumps(gt, ensure_ascii=False) if gt is not None else "",
                "align_text": f"{raw.get('title', '')}. {raw.get('indication_prose', '')}"[:900],
            }
        )
    return rows


class LoRALinear(nn.Module):
    """Minimal standalone bf16 LoRA wrapper that folds algebraically into plain `nn.Linear`."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, lora_alpha: int = 32) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.scale = float(lora_alpha) / float(r)
        dev, dt = base_linear.weight.device, base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        self._cached_eval_weight: torch.Tensor | None = None

    def effective_weight(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return self.base_linear.weight.to(dtype=dtype) + self.scale * (
            self.lora_B.to(dtype=dtype) @ self.lora_A.to(dtype=dtype)
        )

    @torch.no_grad()
    def set_eval_cache(self, enabled: bool) -> None:
        if enabled:
            self._cached_eval_weight = self.effective_weight(dtype=torch.float64).to(
                dtype=self.base_linear.weight.dtype
            )
        else:
            self._cached_eval_weight = None

    def train(self, mode: bool = True) -> "LoRALinear":
        if mode:
            self._cached_eval_weight = None
        return super().train(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self._cached_eval_weight is not None:
            b_cast = self.base_linear.bias.to(dtype=x.dtype) if self.base_linear.bias is not None else None
            return F.linear(x, self._cached_eval_weight.to(dtype=x.dtype), b_cast)
        compute_dtype = torch.float64 if not self.training else x.dtype
        w = self.effective_weight(dtype=compute_dtype).to(dtype=x.dtype)
        return F.linear(x, w, self.base_linear.bias)


def attach_lora_everywhere(
    model: nn.Module,
    skip_prefixes: set[str],
    r: int = 16,
    lora_alpha: int = 32,
) -> None:
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    for full_name, mod in list(model.named_modules()):
        if full_name in skip_prefixes or not isinstance(mod, nn.Linear):
            continue
        if full_name.split(".")[-1] not in targets:
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, LoRALinear(mod, r=r, lora_alpha=lora_alpha))


@torch.no_grad()
def merge_all_adapters(model: nn.Module) -> nn.Module:
    """Fold both `FoldBankLinear` and `LoRALinear` into plain `nn.Linear` modules."""
    fold_model(model, in_place=True)
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, LoRALinear):
            continue
        dt = mod.base_linear.weight.dtype
        plain = nn.Linear(
            mod.in_features,
            mod.out_features,
            bias=(mod.base_linear.bias is not None),
            device=mod.base_linear.weight.device,
            dtype=dt,
        )
        plain.weight.copy_(mod.effective_weight(dtype=torch.float64).to(dtype=dt))
        if mod.base_linear.bias is not None and plain.bias is not None:
            plain.bias.copy_(mod.base_linear.bias)
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, plain)
    return model


def prepare_track_b_banks(
    align_paragraphs: Sequence[str],
    bank_dir: Path,
    device: str,
) -> list[dict[str, torch.Tensor]]:
    """Align & project the 4 cross-family donors one-at-a-time onto `Qwen2.5-3B-Instruct` layers 18..35."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bank_dir.mkdir(parents=True, exist_ok=True)
    all_exist = all((bank_dir / f"{d['slug']}.safetensors").exists() for d in TRACK_B_DONORS)
    if all_exist:
        return [load_donor_bank_safetensors(bank_dir / f"{d['slug']}.safetensors") for d in TRACK_B_DONORS]

    print(f"[track_b] Collecting anchor word-ending states from {BASE_MODEL_ID}...")
    a_tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REV)
    a_mod = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REV, torch_dtype=torch.bfloat16).to(device)
    d_target = int(a_mod.config.hidden_size)  # 2048
    d_ff_target = int(a_mod.config.intermediate_size)  # 11008
    anchor_states = collect_word_ending_states(a_mod, a_tok, align_paragraphs, device=device)
    del a_mod, a_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    banks: list[dict[str, torch.Tensor]] = []
    for spec in TRACK_B_DONORS:
        st_path = bank_dir / f"{spec['slug']}.safetensors"
        if st_path.exists():
            banks.append(load_donor_bank_safetensors(st_path))
            continue

        print(f"[track_b] Aligning & projecting donor {spec['id']} ({spec['rev']})...")
        d_tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
        d_mod = AutoModelForCausalLM.from_pretrained(spec["id"], revision=spec["rev"], torch_dtype=torch.bfloat16).to(device)
        d_states = collect_word_ending_states(d_mod, d_tok, align_paragraphs, device=device)
        shared = sorted(set(anchor_states.keys()) & set(d_states.keys()))
        h_a = torch.stack([anchor_states[k] for k in shared], dim=0)
        h_m = torch.stack([d_states[k] for k in shared], dim=0)
        r_m, diag = align_hidden_states_procrustes(h_a, h_m)

        donor_layers = list(d_mod.model.layers)
        layer_map: dict[str, tuple[str, tuple[int, int], str]] = {}
        sd_subset: dict[str, torch.Tensor] = {}
        for pos, tgt_l in enumerate(UPPER_LAYERS):
            src_l = round(pos * (len(donor_layers) - 1) / max(len(UPPER_LAYERS) - 1, 1))
            dl = donor_layers[src_l]
            k_o = f"src.{src_l}.o_proj"
            k_d = f"src.{src_l}.down_proj"
            sd_subset[k_o] = dl.self_attn.o_proj.weight.detach().cpu()
            sd_subset[k_d] = dl.mlp.down_proj.weight.detach().cpu()
            layer_map[f"model.layers.{tgt_l}.self_attn.o_proj"] = (k_o, (d_target, d_target), "square_residual")
            layer_map[f"model.layers.{tgt_l}.mlp.down_proj"] = (k_d, (d_target, d_ff_target), "down_proj")

        projected = project_donor_linear_weights(sd_subset, r_m, layer_map, save_dtype=torch.bfloat16)
        sha = save_donor_bank_safetensors(projected, st_path, metadata={"donor": spec["id"], "rev": spec["rev"]})
        (bank_dir / f"{spec['slug']}_align.json").write_text(json.dumps({**spec, "sha256": sha, **diag}, indent=2), encoding="utf-8")
        banks.append(projected)

        del d_mod, d_tok, sd_subset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return banks


def _render_chat(tokenizer: Any, user_prompt: str, assistant_json: str | None = None) -> str:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    if assistant_json is not None:
        msgs.append({"role": "assistant", "content": assistant_json})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_sft_and_grpo(
    arm_name: str,
    train_rows: Sequence[Mapping[str, Any]],
    donor_banks: list[dict[str, torch.Tensor]] | None,
    donor_names: list[str] | None,
    sft_steps: int,
    grpo_steps: int,
    device: str,
    seed: int = 42,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REV)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REV, torch_dtype=torch.bfloat16).to(device)
    base_params = sum(p.numel() for p in model.parameters())
    model.gradient_checkpointing_enable()

    attached: set[str] = set()
    if donor_banks:
        from foldbank import attach_foldbank

        fb_cfg = FoldBankConfig(
            target_modules=("o_proj", "down_proj"),
            layer_indices=UPPER_LAYERS,
            freeze_base=True,
            lora_r=16,
            lora_alpha=32,
        )
        attached = set(attach_foldbank(model, [ {k: v.to(device) for k, v in b.items()} for b in donor_banks ], fb_cfg))
    attach_lora_everywhere(model, skip_prefixes=attached, r=16, lora_alpha=32)

    groups = build_foldbank_param_groups(model, base_lr=2e-4, bank_lr=5e-3, weight_decay=0.01, lr_scale_mode="inv_m")
    opt = torch.optim.AdamW(groups)

    # Stage 1: SFT warm-start (mask prompt tokens with -100)
    model.train()
    for step in range(sft_steps):
        row = train_rows[step % len(train_rows)]
        prompt_str = _render_chat(tok, row["user_prompt"], None)
        full_str = _render_chat(tok, row["user_prompt"], row["ground_truth_json"])
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        f_ids = tok.encode(full_str, add_special_tokens=False)[:2304]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids) :]
        inp_t = torch.tensor([f_ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor([labels], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=inp_t, labels=lbl_t).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Stage 2: Self-contained GRPO with untouched rewards.score_prediction
    if grpo_steps > 0:
        for pg in opt.param_groups:
            pg["lr"] *= 0.05
        g_size = 4
        for step in range(grpo_steps):
            row = train_rows[step % len(train_rows)]
            prompt_str = _render_chat(tok, row["user_prompt"], None)
            p_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            p_len = p_ids.shape[1]
            model.eval()
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            set_eval_weight_cache(model, True)
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=p_ids.repeat(g_size, 1),
                    max_new_tokens=448,
                    do_sample=True,
                    temperature=0.8,
                    pad_token_id=tok.pad_token_id,
                )
            set_eval_weight_cache(model, False)
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
            comps = [tok.decode(gen_out[i, p_len:], skip_special_tokens=True) for i in range(g_size)]
            rew = torch.tensor([rewards.score_prediction(c, row["ground_truth"]).total_reward for c in comps], dtype=torch.float32, device=device)
            adv = (rew - rew.mean()) / (rew.std(unbiased=False) + 1e-6)

            model.train()
            opt.zero_grad(set_to_none=True)
            total_pg_loss = 0.0
            for i in range(g_size):
                seq = gen_out[i : i + 1]
                out = model(input_ids=seq)
                logits = out.logits[:, p_len - 1 : -1, :]
                target = seq[:, p_len:]
                logp = F.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
                loss_i = -(adv[i] * logp.mean()) / float(g_size)
                loss_i.backward()
                total_pg_loss += float(loss_i.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    shares = donor_weight_shares(model, donor_names=donor_names) if donor_banks else {}
    set_eval_weight_cache(model, False)
    del opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    unfolded = copy.deepcopy(model)
    folded = merge_all_adapters(model)
    sample_x = tok("CMS Medicare LCD policy coverage criteria.", return_tensors="pt").input_ids.to(device)
    fold_receipt = verify_exact_fold(
        unfolded, folded, {"input_ids": sample_x}, base_param_count=base_params, atol=1e-2, bench_iters=10
    )
    del unfolded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return folded, tok, fold_receipt, shares


@torch.no_grad()
def predict_rows(
    model: Any,
    tok: Any,
    rows: Sequence[Mapping[str, Any]],
    device: str,
    batch_size: int = 6,
) -> tuple[list[dict[str, Any]], float]:
    model.eval()
    preds: list[dict[str, Any]] = []
    prompts = [_render_chat(tok, row["user_prompt"], None) for row in rows]

    # Measure single-stream decode speed on the first min(4, len(rows)) rows
    single_n = min(4, len(rows))
    tot_tokens = 0
    t0 = time.perf_counter()
    for i in range(single_n):
        inp = tok(prompts[i], return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        out = model.generate(input_ids=inp, max_new_tokens=448, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = out[0, inp.shape[1] :]
        tot_tokens += int(gen.numel())
        preds.append({"lcd_id": rows[i]["lcd_id"], "prediction": tok.decode(gen, skip_special_tokens=True)})
    elapsed = max(time.perf_counter() - t0, 1e-6)
    gen_tok_s = round(tot_tokens / elapsed, 2) if single_n > 0 else 0.0

    # Batch the remaining rows using left-padding
    if len(rows) > single_n:
        orig_padding_side = getattr(tok, "padding_side", "right")
        tok.padding_side = "left"
        try:
            for start in range(single_n, len(rows), batch_size):
                end = min(start + batch_size, len(rows))
                enc = tok(
                    prompts[start:end],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(device)
                inp_len = enc.input_ids.shape[1]
                out = model.generate(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                    max_new_tokens=448,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                for j in range(end - start):
                    gen = out[j, inp_len:]
                    preds.append(
                        {
                            "lcd_id": rows[start + j]["lcd_id"],
                            "prediction": tok.decode(gen, skip_special_tokens=True),
                        }
                    )
        finally:
            tok.padding_side = orig_padding_side

    return preds, gen_tok_s


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track B CMS Medicare FoldBank stress test.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/drive/MyDrive/foldbank"))
    parser.add_argument("--sft-steps", type=int, default=120)
    parser.add_argument("--grpo-steps", type=int, default=40)
    parser.add_argument("--sft-only", action="store_true", help="Cut-line mode: skip GRPO and run 3-arm SFT-only.")
    parser.add_argument("--arms", nargs="+", default=None, help="Optional subset of arm names to execute.")
    parser.add_argument("--smoke-steps", type=int, default=None)
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--no-mount", action="store_true")
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args(argv)

    gpu_prof = colab_utils.detect_gpu_profile()
    device = "cpu" if args.dry_run_cpu else gpu_prof["device"]

    try:
        if not args.dry_run_cpu and not args.no_mount:
            colab_utils.mount_google_drive()

        train_rows = load_cms_split(VERIFIER_DIR / "train_teacher_120.jsonl")
        gold_rows = load_cms_split(VERIFIER_DIR / "gold_eval_36.jsonl")
        blind_rows = load_cms_split(VERIFIER_DIR / "blind_holdout_30_inputs.jsonl")

        if args.dry_run_cpu:
            score_check = subprocess.run(
                [
                    sys.executable,
                    str(VERIFIER_DIR / "score_submission.py"),
                    "--gold",
                    str(VERIFIER_DIR / "gold_eval_36.jsonl"),
                    "--baseline",
                    "header_echo",
                    "--markdown-card",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            print(
                json.dumps(
                    {
                        "dry_run_cpu": True,
                        "train_rows": len(train_rows),
                        "gold_rows": len(gold_rows),
                        "blind_rows": len(blind_rows),
                        "verifier_header_echo_ok": "Cleaned-32" in score_check.stdout,
                    },
                    indent=2,
                )
            )
            return 0

        align_paragraphs = [r["align_text"] for r in (train_rows + gold_rows)[:250]]
        real_banks = prepare_track_b_banks(align_paragraphs, args.work_dir / "banks" / "track_b", device=device)
        rand_banks = []
        for m_idx, bank in enumerate(real_banks):
            rand_banks.append(
                {k: make_random_orthogonal_control(v, seed=4242 + m_idx * 100 + k_i) for k_i, (k, v) in enumerate(sorted(bank.items()))}
            )

        sft_n = args.smoke_steps if args.smoke_steps is not None else args.sft_steps
        grpo_n = 0 if args.sft_only else (args.smoke_steps if args.smoke_steps is not None else args.grpo_steps)
        arms = [
            ("arm1a_sft_only", None, None, sft_n, 0),
            ("arm2_foldbank_random", rand_banks, [f"rand_{i}" for i in range(4)], sft_n, grpo_n),
            ("arm3_foldbank_crossfamily", real_banks, [d["id"] for d in TRACK_B_DONORS], sft_n, grpo_n),
        ]
        if grpo_n > 0:
            arms.insert(1, ("arm1b_sft_grpo", None, None, sft_n, grpo_n))
        if args.arms:
            allowed = set(args.arms)
            arms = [a for a in arms if a[0] in allowed]
            if not arms:
                raise ValueError(f"--arms {args.arms} matched no known arms")

        t_all = time.perf_counter()
        results_dir = args.work_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        arm_summaries: list[dict[str, Any]] = []

        for arm_name, banks, d_names, a_sft, a_grpo in arms:
            print(f"[track_b] Starting arm {arm_name} (sft={a_sft}, grpo={a_grpo})...", flush=True)
            folded, tok, fold_receipt, shares = run_sft_and_grpo(
                arm_name, train_rows, banks, d_names, a_sft, a_grpo, device=device
            )
            preds_gold, gen_tok_s = predict_rows(folded, tok, gold_rows, device=device)
            preds_blind, _ = predict_rows(folded, tok, blind_rows, device=device)

            pred_path = results_dir / f"preds_{arm_name}.jsonl"
            blind_path = results_dir / f"blind_preds_{arm_name}.jsonl"
            verifier_out = results_dir / f"verifier_{arm_name}.json"
            pred_path.write_text("\n".join(json.dumps(r) for r in preds_gold) + "\n", encoding="utf-8")
            blind_path.write_text("\n".join(json.dumps(r) for r in preds_blind) + "\n", encoding="utf-8")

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
                    str(verifier_out),
                ],
                check=True,
            )
            v_data = json.loads(verifier_out.read_text(encoding="utf-8"))
            c32 = v_data["headline_cleaned_32_strict"]
            print(
                f"[track_b] Done {arm_name}: Cleaned-32 F1={c32['clause_only_composite_f1']:.1%} "
                f"| gen_tok_s={gen_tok_s} | fold_diff={fold_receipt['max_abs_diff']:.2e}",
                flush=True,
            )
            arm_summaries.append(
                {
                    "arm": arm_name,
                    "sft_steps": a_sft,
                    "grpo_steps": a_grpo,
                    "gen_tok_s": gen_tok_s,
                    "fold_verification": fold_receipt,
                    "donor_shares": shares,
                    "cleaned_32": v_data["headline_cleaned_32_strict"],
                    "cleaned_32_fence_stripped": v_data["headline_cleaned_32_fence_stripped"],
                    "cleaned_32_by_stratum": v_data["cleaned_32_by_stratum_fence_stripped"],
                    "frozen_36": v_data["frozen_36_strict"],
                    "integrity_locks": v_data["integrity_locks"],
                }
            )
            del folded
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        wall_s = time.perf_counter() - t_all
        payload = {
            "status": "smoke_ok" if args.smoke_steps else ("sft_only_cutline" if args.sft_only else "verified_gpu_run"),
            "gpu_profile": gpu_prof,
            "wall_clock_seconds": round(wall_s, 2),
            "estimated_cus_billed": round((wall_s / 3600.0) * gpu_prof["estimated_cu_per_hr"], 4),
            "arms": arm_summaries,
        }
        (results_dir / "track_b_receipts.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print("=== TRACK_B_RECEIPT_JSON_START ===", flush=True)
        print(json.dumps(payload), flush=True)
        print("=== TRACK_B_RECEIPT_JSON_END ===", flush=True)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for pattern in ("preds_*.jsonl", "blind_preds_*.jsonl", "verifier_*.json"):
                for p in sorted(results_dir.glob(pattern)):
                    zf.write(p, p.name)
        b64_archive = base64.b64encode(buf.getvalue()).decode("ascii")
        print("=== TRACK_B_ARCHIVE_B64_START ===", flush=True)
        for i in range(0, len(b64_archive), 120):
            print(b64_archive[i : i + 120], flush=True)
        print("=== TRACK_B_ARCHIVE_B64_END ===", flush=True)
        return 0
    finally:
        if not args.dry_run_cpu and not args.no_unassign:
            colab_utils.unassign_colab_runtime("track_b finished")


if __name__ == "__main__":
    raise SystemExit(main())
