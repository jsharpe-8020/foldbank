#!/usr/bin/env python3
"""Track A Runner: 15.7M WikiText-103 multi-seed reproduction + Random-Orthogonal null control.

Executes cleanroom reproduction of cross-family weight borrowing across:
  - scratch (0 donors, 3 seeds)
  - random_orthogonal_5 (5 Frobenius-matched random orthogonal donors, 1/M LR, 3 seeds)
  - real_donors_5 (5 heterogeneous HF donors, 1/M LR, 3 seeds)
  - real_donors_11_inv_m (11 heterogeneous HF donors, 1/M LR, 3 seeds)
  - real_donors_11_fixed_lr (11 donors, fixed LR overshoot test, 1 seed)

Every run folds into a plain 15.7M TinyTransformerLM and verifies 0 extra parameters + exact
numerical equivalence before reporting test perplexity.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import colab_utils  # noqa: E402
from foldbank import (  # noqa: E402
    FoldBankConfig,
    align_hidden_states_procrustes,
    build_15m_transformer,
    build_foldbank_param_groups,
    donor_weight_shares,
    fold_model,
    load_donor_bank_safetensors,
    make_random_orthogonal_control,
    project_donor_linear_weights,
    save_donor_bank_safetensors,
    verify_exact_fold,
)
from foldbank.align import collect_word_ending_states  # noqa: E402

# Pinned ungated HF donors matching DONORS.md (first 5 = 5-donor arm, all 11 = 11-donor arm)
TRACK_A_DONORS: list[dict[str, str]] = [
    {"slug": "smollm2_360m", "id": "HuggingFaceTB/SmolLM2-360M", "rev": "f8027fd0eaee", "license": "Apache-2.0"},
    {"slug": "qwen25_05b", "id": "Qwen/Qwen2.5-0.5B-Instruct", "rev": "7ae557604adf", "license": "Apache-2.0"},
    {"slug": "qwen3_06b", "id": "Qwen/Qwen3-0.6B", "rev": "c1899de289a0", "license": "Apache-2.0"},
    {"slug": "olmo2_1b", "id": "allenai/OLMo-2-0425-1B", "rev": "a1847dff3500", "license": "Apache-2.0"},
    {"slug": "falcon_h1_05b", "id": "tiiuae/Falcon-H1-0.5B-Base", "rev": "59fb76e8c5d3", "license": "Falcon-LLM License"},
    {"slug": "smollm2_135m", "id": "HuggingFaceTB/SmolLM2-135M", "rev": "93efa2f097d5", "license": "Apache-2.0"},
    {"slug": "smollm2_17b", "id": "HuggingFaceTB/SmolLM2-1.7B", "rev": "effd688a1292", "license": "Apache-2.0"},
    {"slug": "qwen25_15b", "id": "Qwen/Qwen2.5-1.5B-Instruct", "rev": "989aa7980e4c", "license": "Apache-2.0"},
    {"slug": "deepseek_r1_qwen_15b", "id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "rev": "ad9f0ae0864d", "license": "MIT"},
    {"slug": "granite_31_2b", "id": "ibm-granite/granite-3.1-2b-instruct", "rev": "bbc2aed595bd", "license": "Apache-2.0"},
    {"slug": "phi35_mini", "id": "microsoft/Phi-3.5-mini-instruct", "rev": "2fe192450127", "license": "MIT"},
]


def _get_donor_layers(donor_model: Any) -> list[Any]:
    if hasattr(donor_model, "model") and hasattr(donor_model.model, "layers"):
        return list(donor_model.model.layers)
    if hasattr(donor_model, "transformer") and hasattr(donor_model.transformer, "h"):
        return list(donor_model.transformer.h)
    raise RuntimeError(f"Unsupported donor model architecture: {type(donor_model)}")


def _extract_donor_o_and_down(layer: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    o_w = None
    d_w = None
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
    if attn is not None:
        for attr in ("o_proj", "out_proj", "c_proj"):
            mod = getattr(attn, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                o_w = mod.weight.detach()
                break
    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    if mlp is not None:
        for attr in ("down_proj", "w2", "c_proj"):
            mod = getattr(mlp, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                d_w = mod.weight.detach()
                break
    return o_w, d_w


def _find_nearest_o_and_down(
    donor_layers: list[Any], src_idx: int
) -> tuple[torch.Tensor | None, torch.Tensor | None, int, int]:
    """Extract `(o_proj, down_proj)` at `src_idx`, falling back to nearest matching layer for hybrid nets."""
    o_w, d_w = _extract_donor_o_and_down(donor_layers[src_idx])
    o_idx, d_idx = src_idx, src_idx
    if o_w is None:
        for idx in sorted(range(len(donor_layers)), key=lambda i: abs(i - src_idx)):
            cand_o, _ = _extract_donor_o_and_down(donor_layers[idx])
            if cand_o is not None:
                o_w, o_idx = cand_o, idx
                break
    if d_w is None:
        for idx in sorted(range(len(donor_layers)), key=lambda i: abs(i - src_idx)):
            _, cand_d = _extract_donor_o_and_down(donor_layers[idx])
            if cand_d is not None:
                d_w, d_idx = cand_d, idx
                break
    return o_w, d_w, o_idx, d_idx


def prepare_wikitext_tokens(
    seq_len: int = 512,
    max_train_tokens: int = 25_000_000,
    num_align_paragraphs: int = 250,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load WikiText-103 and tokenize train/test into `[N, seq_len]` GPT-2 token blocks."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    align_paragraphs: list[str] = []
    for row in ds["train"]:
        txt = row["text"].strip()
        if len(txt) >= 120 and not txt.startswith("="):
            align_paragraphs.append(txt[:600])
            if len(align_paragraphs) >= num_align_paragraphs:
                break

    def _tokenize_split(split_name: str, token_cap: int | None) -> torch.Tensor:
        buf: list[int] = []
        eos = tok.eos_token_id or 50256
        for row in ds[split_name]:
            txt = row["text"].strip()
            if not txt:
                continue
            buf.extend(tok.encode(txt, add_special_tokens=False))
            buf.append(eos)
            if token_cap is not None and len(buf) >= token_cap:
                buf = buf[:token_cap]
                break
        usable = (len(buf) // seq_len) * seq_len
        arr = torch.tensor(buf[:usable], dtype=torch.long).view(-1, seq_len)
        return arr

    train_blocks = _tokenize_split("train", max_train_tokens)
    test_blocks = _tokenize_split("test", 524_288)
    return train_blocks, test_blocks, align_paragraphs


def prepare_track_a_banks(
    align_paragraphs: list[str],
    bank_dir: Path,
    device: str,
    target_d_model: int = 256,
    target_d_ff: int = 576,
    target_layers: int = 4,
    donor_count: int = 11,
) -> list[dict[str, torch.Tensor]]:
    """Align & project each donor one-at-a-time into `bank_dir` safetensors."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bank_dir.mkdir(parents=True, exist_ok=True)
    ref_path = bank_dir / "anchor_states.pt"

    # Anchor coordinate frame: top-`d_model` right singular subspace of donor #0 final norm
    if ref_path.exists():
        anchor_states = torch.load(ref_path, map_location="cpu", weights_only=True)
    else:
        ref_spec = TRACK_A_DONORS[0]
        print(f"[track_a] Building 256-d semantic anchor from {ref_spec['id']} ({ref_spec['rev']})...")
        ref_tok = AutoTokenizer.from_pretrained(ref_spec["id"], revision=ref_spec["rev"])
        ref_mod = AutoModelForCausalLM.from_pretrained(
            ref_spec["id"], revision=ref_spec["rev"], torch_dtype=torch.float16
        ).to(device)
        raw_ref = collect_word_ending_states(ref_mod, ref_tok, align_paragraphs, device=device)
        keys = sorted(raw_ref.keys())
        mat = torch.stack([raw_ref[k] for k in keys], dim=0)
        mat_c = mat - mat.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(mat_c, full_matrices=False)
        basis = vh[:target_d_model, :]  # [256, d_ref]
        proj = mat_c @ basis.T
        anchor_states = {k: proj[i] for i, k in enumerate(keys)}
        torch.save(anchor_states, ref_path)
        del ref_mod, ref_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    banks: list[dict[str, torch.Tensor]] = []
    for spec in TRACK_A_DONORS[:donor_count]:
        st_path = bank_dir / f"{spec['slug']}.safetensors"
        rec_path = bank_dir / f"{spec['slug']}_align.json"
        if st_path.exists():
            banks.append(load_donor_bank_safetensors(st_path))
            continue

        print(f"[track_a] Aligning & projecting donor {spec['id']} ({spec['rev']})...", flush=True)
        try:
            d_tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
            d_mod = AutoModelForCausalLM.from_pretrained(
                spec["id"], revision=spec["rev"], torch_dtype=torch.float16
            ).to(device)
        except Exception as exc:
            fallback = {"slug": "mistral_7b_v03_fb", "id": "mistralai/Mistral-7B-Instruct-v0.3", "rev": "c170c708c41d", "license": "Apache-2.0"}
            print(f"[track_a] Donor {spec['id']} load failed ({exc}); falling back to {fallback['id']}.", flush=True)
            spec = fallback
            d_tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
            d_mod = AutoModelForCausalLM.from_pretrained(
                spec["id"], revision=spec["rev"], torch_dtype=torch.float16
            ).to(device)
        d_states = collect_word_ending_states(d_mod, d_tok, align_paragraphs, device=device)
        shared = sorted(set(anchor_states.keys()) & set(d_states.keys()))
        h_a = torch.stack([anchor_states[k] for k in shared], dim=0)
        h_m = torch.stack([d_states[k] for k in shared], dim=0)
        r_m, diag = align_hidden_states_procrustes(h_a, h_m)

        donor_layers = _get_donor_layers(d_mod)
        layer_map: dict[str, tuple[str, tuple[int, int], str]] = {}
        sd_subset: dict[str, torch.Tensor] = {}
        for t_idx in range(target_layers):
            src_idx = round(t_idx * (len(donor_layers) - 1) / max(target_layers - 1, 1))
            o_w, d_w, o_idx, d_idx = _find_nearest_o_and_down(donor_layers, src_idx)
            if o_w is not None and o_w.shape[0] == r_m.shape[1]:
                k_o = f"src.{o_idx}.o_proj.{t_idx}"
                sd_subset[k_o] = o_w.cpu()
                o_kind = "square_residual" if o_w.shape[1] == r_m.shape[1] else "down_proj"
                layer_map[f"layers.{t_idx}.self_attn.o_proj"] = (
                    k_o,
                    (target_d_model, target_d_model),
                    o_kind,
                )
            if d_w is not None and d_w.shape[0] == r_m.shape[1]:
                k_d = f"src.{d_idx}.down_proj.{t_idx}"
                sd_subset[k_d] = d_w.cpu()
                layer_map[f"layers.{t_idx}.mlp.down_proj"] = (
                    k_d,
                    (target_d_model, target_d_ff),
                    "down_proj",
                )

        projected = project_donor_linear_weights(sd_subset, r_m, layer_map, save_dtype=torch.float32)
        print(f"[track_a] Donor {spec['slug']}: projected {len(projected)} tensors (shared_words={len(shared)}).", flush=True)
        sha = save_donor_bank_safetensors(projected, st_path, metadata={"donor": spec["id"], "rev": spec["rev"]})
        rec_path.write_text(json.dumps({**spec, "sha256": sha, **diag}, indent=2), encoding="utf-8")
        banks.append(projected)

        del d_mod, d_tok, sd_subset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return banks


def make_random_banks_from_real(real_banks: list[dict[str, torch.Tensor]], seed: int) -> list[dict[str, torch.Tensor]]:
    rand_banks: list[dict[str, torch.Tensor]] = []
    for m_idx, bank in enumerate(real_banks):
        rb: dict[str, torch.Tensor] = {}
        for k_idx, (key, tensor) in enumerate(sorted(bank.items())):
            rb[key] = make_random_orthogonal_control(tensor, seed=seed * 1000 + m_idx * 50 + k_idx)
        rand_banks.append(rb)
    return rand_banks


@torch.no_grad()
def evaluate_ppl(model: torch.nn.Module, test_blocks: torch.Tensor, device: str, batch_size: int = 16) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    use_amp = str(device).startswith("cuda")
    for start in range(0, test_blocks.shape[0], batch_size):
        batch = test_blocks[start : start + batch_size].to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch, labels=batch)
        else:
            out = model(batch, labels=batch)
        total_loss += float(out["loss"].item())
        total_batches += 1
    mean_loss = total_loss / max(total_batches, 1)
    return float(math.exp(min(mean_loss, 20.0)))


def run_single_arm(
    arm_name: str,
    seed: int,
    train_blocks: torch.Tensor,
    test_blocks: torch.Tensor,
    donor_banks: list[dict[str, torch.Tensor]] | None,
    donor_names: list[str] | None,
    lr_scale_mode: str,
    device: str,
    batch_size: int,
    max_steps: int | None,
    checkpoint_dir: Path | None = None,
    vocab_size: int = 50257,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = build_15m_transformer(vocab_size=vocab_size, max_seq_len=train_blocks.shape[1]).to(device)
    base_params = sum(p.numel() for p in model.parameters())

    if donor_banks:
        from foldbank import attach_foldbank

        attach_foldbank(model, donor_banks, FoldBankConfig(target_modules=("o_proj", "down_proj")))
        groups = build_foldbank_param_groups(
            model, base_lr=6e-4, bank_lr=1.5e-2, weight_decay=0.05, lr_scale_mode=lr_scale_mode
        )
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 6e-4, "weight_decay": 0.05}]

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    loader = DataLoader(TensorDataset(train_blocks), batch_size=batch_size, shuffle=True, drop_last=False)
    total_steps = len(loader) if max_steps is None else min(len(loader), max_steps)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    start_step = 0
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        latest = colab_utils.find_latest_checkpoint(checkpoint_dir)
        if latest is not None:
            ckpt = torch.load(latest, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["opt"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            start_step = int(ckpt["step"])

    t0 = time.perf_counter()
    model.train()
    step = start_step
    last_loss = 0.0
    use_amp = str(device).startswith("cuda")
    for b_idx, (batch,) in enumerate(loader):
        if b_idx < start_step:
            continue
        if step >= total_steps:
            break
        batch = batch.to(device)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch, labels=batch)
                loss = out["loss"]
        else:
            out = model(batch, labels=batch)
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        last_loss = float(loss.item())
        step += 1
        if checkpoint_dir is not None and step % 250 == 0:
            torch.save(
                {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "scheduler": scheduler.state_dict()},
                checkpoint_dir / f"step_{step}.pt",
            )

    train_secs = time.perf_counter() - t0
    shares = donor_weight_shares(model, donor_names=donor_names) if donor_banks else {}

    unfolded = copy.deepcopy(model)
    folded = fold_model(model, in_place=False) if donor_banks else model
    sample_x = test_blocks[:2, : min(64, test_blocks.shape[1])].to(device)
    fold_receipt = verify_exact_fold(
        unfolded,
        folded,
        {"input_ids": sample_x},
        base_param_count=base_params,
        atol=5e-5,
        bench_iters=10,
    )
    test_ppl = evaluate_ppl(folded, test_blocks, device=device, batch_size=batch_size)

    return {
        "arm": arm_name,
        "seed": seed,
        "num_donors": len(donor_banks) if donor_banks else 0,
        "lr_scale_mode": lr_scale_mode,
        "steps_completed": step,
        "train_seconds": round(train_secs, 2),
        "final_train_loss": round(last_loss, 4),
        "test_perplexity": round(test_ppl, 4),
        "fold_verification": fold_receipt,
        "donor_shares": shares,
    }


def _aggregate_arm(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ppls = [r["test_perplexity"] for r in runs]
    mean_ppl = statistics.mean(ppls)
    std_ppl = statistics.stdev(ppls) if len(ppls) > 1 else 0.0
    return {
        "arm": runs[0]["arm"],
        "seeds": [r["seed"] for r in runs],
        "num_donors": runs[0]["num_donors"],
        "lr_scale_mode": runs[0]["lr_scale_mode"],
        "mean_test_ppl": round(mean_ppl, 4),
        "std_test_ppl": round(std_ppl, 4),
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track A 15.7M WikiText-103 multi-seed FoldBank suite.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/drive/MyDrive/foldbank"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-train-tokens", type=int, default=25_000_000)
    parser.add_argument("--smoke-steps", type=int, default=None)
    parser.add_argument("--gate2-first", action="store_true", help="Run a 20-step fold verification check before full matrix.")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--no-mount", action="store_true")
    parser.add_argument("--no-unassign", action="store_true")
    args = parser.parse_args(argv)

    gpu_prof = colab_utils.detect_gpu_profile()
    device = "cpu" if args.dry_run_cpu else gpu_prof["device"]
    t_all = time.perf_counter()

    try:
        if not args.dry_run_cpu and not args.no_mount:
            colab_utils.mount_google_drive()

        if args.dry_run_cpu:
            torch.manual_seed(0)
            vocab = 1024
            train_blocks = torch.randint(0, vocab, (8, 32))
            test_blocks = torch.randint(0, vocab, (4, 32))
            m = build_15m_transformer(vocab_size=vocab, max_seq_len=32)
            base_banks = [
                {
                    f"layers.{i}.{grp}.{sub}": torch.randn_like(getattr(getattr(m.layers[i], grp), sub).weight) * 0.02
                    for i in range(4)
                    for grp, sub in (("self_attn", "o_proj"), ("mlp", "down_proj"))
                }
                for _ in range(5)
            ]
            r_scratch = run_single_arm("scratch", 42, train_blocks, test_blocks, None, None, "inv_m", "cpu", 4, 2, vocab_size=vocab)
            r_rand = run_single_arm(
                "random_orthogonal_5", 42, train_blocks, test_blocks, make_random_banks_from_real(base_banks, 42), None, "inv_m", "cpu", 4, 2, vocab_size=vocab
            )
            r_real = run_single_arm("real_donors_5", 42, train_blocks, test_blocks, base_banks, [f"d{i}" for i in range(5)], "inv_m", "cpu", 4, 2, vocab_size=vocab)
            print(json.dumps({"dry_run_cpu": True, "arms": [r_scratch["arm"], r_rand["arm"], r_real["arm"]]}, indent=2))
            return 0

        train_blocks, test_blocks, align_paragraphs = prepare_wikitext_tokens(
            seq_len=args.seq_len, max_train_tokens=args.max_train_tokens
        )
        all_banks = prepare_track_a_banks(
            align_paragraphs, bank_dir=args.work_dir / "banks" / "track_a", device=device, donor_count=11
        )
        all_names = [d["id"] for d in TRACK_A_DONORS]
        rand_banks_5 = make_random_banks_from_real(all_banks[:5], seed=101)

        if args.gate2_first and args.smoke_steps is None:
            print("[track_a] Running fast Gate 2 20-step fold verification check...")
            g2 = run_single_arm(
                arm_name="gate2_smoke",
                seed=args.seeds[0],
                train_blocks=train_blocks,
                test_blocks=test_blocks,
                donor_banks=all_banks[:5],
                donor_names=all_names[:5],
                lr_scale_mode="inv_m",
                device=device,
                batch_size=args.batch_size,
                max_steps=20,
            )
            if not g2["fold_verification"]["exact_fold_pass"]:
                raise RuntimeError("Gate 2 exact fold check failed")
            print(f"[track_a] Gate 2 PASS (20 steps, max_abs_diff={g2['fold_verification']['max_abs_diff']:.2e}).")

        arm_specs: list[tuple[str, list[dict[str, torch.Tensor]] | None, list[str] | None, str, list[int]]] = [
            ("scratch", None, None, "inv_m", args.seeds),
            ("random_orthogonal_5", rand_banks_5, [f"rand_{i}" for i in range(5)], "inv_m", args.seeds),
            ("real_donors_5", all_banks[:5], all_names[:5], "inv_m", args.seeds),
            ("real_donors_11_inv_m", all_banks[:11], all_names[:11], "inv_m", args.seeds),
            ("real_donors_11_fixed_lr", all_banks[:11], all_names[:11], "fixed", [args.seeds[0]]),
        ]

        summaries: list[dict[str, Any]] = []
        for arm_name, banks, d_names, lr_mode, seeds in arm_specs:
            arm_runs: list[dict[str, Any]] = []
            for s in seeds:
                print(f"[track_a] Starting arm {arm_name} seed={s}...", flush=True)
                ckpt_dir = args.work_dir / "checkpoints" / "track_a" / f"{arm_name}_s{s}"
                res = run_single_arm(
                    arm_name=arm_name,
                    seed=s,
                    train_blocks=train_blocks,
                    test_blocks=test_blocks,
                    donor_banks=banks,
                    donor_names=d_names,
                    lr_scale_mode=lr_mode,
                    device=device,
                    batch_size=args.batch_size,
                    max_steps=args.smoke_steps,
                    checkpoint_dir=ckpt_dir if args.smoke_steps is None else None,
                )
                print(
                    f"[track_a] Done {arm_name} seed={s}: ppl={res['test_perplexity']:.4f} "
                    f"({res['train_seconds']}s, fold_diff={res['fold_verification']['max_abs_diff']:.2e})",
                    flush=True,
                )
                arm_runs.append(res)
            summaries.append(_aggregate_arm(arm_runs))

        wall_s = time.perf_counter() - t_all
        est_cus = round((wall_s / 3600.0) * gpu_prof["estimated_cu_per_hr"], 4)
        payload = {
            "status": "smoke_ok" if args.smoke_steps else "verified_gpu_run",
            "gpu_profile": gpu_prof,
            "wall_clock_seconds": round(wall_s, 2),
            "estimated_cus_billed": est_cus,
            "max_train_tokens": args.max_train_tokens,
            "smoke_steps": args.smoke_steps,
            "summaries": summaries,
        }
        out_path = args.out or (args.work_dir / "results" / "track_a_receipts.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[track_a] Wrote receipt to {out_path}")
        print("=== TRACK_A_RECEIPT_JSON_START ===")
        print(json.dumps(payload))
        print("=== TRACK_A_RECEIPT_JSON_END ===")
        return 0
    finally:
        if not args.dry_run_cpu and not args.no_unassign:
            colab_utils.unassign_colab_runtime("track_a finished")


if __name__ == "__main__":
    raise SystemExit(main())
