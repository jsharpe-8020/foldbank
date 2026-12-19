#!/usr/bin/env python3
"""Track A v2 Runner: Closed-gap 15.79M WikiText-103 suite + Warm-Start & Random-Orthogonal Controls.

Closes every methodological gap identified against v1:
  1. Compact 8,192 BPE vocab -> 80.1% of 15.79M parameters sit inside 7 Transformer layers (49 linear modules).
  2. Word-ending alignment with `prepend_sink_newline=True` + spectrally whitened Procrustes (`whiten_alpha=1.0`).
  3. All 7 projections (`q/k/v/o/gate/up/down_proj`) projected with coordinated intact head & SwiGLU packing.
  4. Tests both pure bank borrowing AND intact warm-start (`warm_start=True`), each paired with a Frobenius-matched
     random-orthogonal placebo control, reporting both test PPL and tokenizer-invariant bits-per-byte (`bpb`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
import shutil
import statistics
import sys
import time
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
    attach_foldbank,
    build_15m_v2_transformer,
    build_foldbank_param_groups,
    donor_weight_shares,
    extract_donor_block_weights,
    fold_model,
    load_donor_bank_safetensors,
    make_random_orthogonal_control,
    project_donor_block_all7,
    save_donor_bank_safetensors,
    verify_exact_fold,
    warm_start_model_from_banks,
)
from foldbank.align import collect_word_ending_states  # noqa: E402

ALL_SEVEN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _purge_hf_model_cache(model_id: str) -> None:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    if hub_dir.exists():
        shutil.rmtree(hub_dir, ignore_errors=True)


def _low_cpu_mem_kwargs() -> dict[str, Any]:
    return {"low_cpu_mem_usage": True} if importlib.util.find_spec("accelerate") is not None else {}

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


def _extract_all7_with_hybrid_fallback(donor_model: Any, src_idx: int) -> dict[str, torch.Tensor]:
    layers = _get_donor_layers(donor_model)
    cfg = getattr(donor_model, "config", None)
    w = extract_donor_block_weights(layers[src_idx], cfg)
    need_attn = ("q_proj", "k_proj", "v_proj", "o_proj")
    need_mlp = ("gate_proj", "up_proj", "down_proj")
    if any(k not in w for k in need_attn):
        for idx in sorted(range(len(layers)), key=lambda i: abs(i - src_idx)):
            cand = extract_donor_block_weights(layers[idx], cfg)
            if all(k in cand for k in need_attn):
                for k in need_attn:
                    w[k] = cand[k]
                break
    if any(k not in w for k in need_mlp):
        for idx in sorted(range(len(layers)), key=lambda i: abs(i - src_idx)):
            cand = extract_donor_block_weights(layers[idx], cfg)
            if all(k in cand for k in need_mlp):
                for k in need_mlp:
                    w[k] = cand[k]
                break
    return w


def prepare_wikitext_v2_tokens(
    tok_cache_path: Path,
    vocab_size: int = 8192,
    seq_len: int = 256,
    max_train_tokens: int = 25_000_000,
    num_align_paragraphs: int = 250,
) -> tuple[torch.Tensor, torch.Tensor, int, list[str]]:
    """Train/load 8,192 BPE tokenizer on WikiText-103 and build `[N, seq_len]` train/test tensors."""
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    align_paragraphs: list[str] = []
    for row in ds["train"]:
        txt = row["text"].strip()
        if len(txt) >= 120 and not txt.startswith("="):
            align_paragraphs.append(txt[:600])
            if len(align_paragraphs) >= num_align_paragraphs:
                break

    if tok_cache_path.exists():
        tok = Tokenizer.from_file(str(tok_cache_path))
    else:
        print(f"[track_a_v2] Training deterministic {vocab_size}-vocab BPE tokenizer on WikiText-103 train...")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|eos|>"],
        )

        def _text_iter():
            n_chars = 0
            for row in ds["train"]:
                txt = row["text"].strip()
                if not txt:
                    continue
                yield txt
                n_chars += len(txt)
                if n_chars >= 20_000_000:
                    break

        tok.train_from_iterator(_text_iter(), trainer=trainer)
        tok_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(tok_cache_path))

    eos_id = tok.token_to_id("<|eos|>")
    if eos_id is None:
        eos_id = 0

    def _tokenize_split(split_name: str, token_cap: int | None) -> tuple[torch.Tensor, int]:
        buf: list[int] = []
        raw_texts: list[str] = []
        for row in ds[split_name]:
            txt = row["text"].strip()
            if not txt:
                continue
            buf.extend(tok.encode(txt).ids)
            buf.append(eos_id)
            raw_texts.append(txt)
            if token_cap is not None and len(buf) >= token_cap:
                buf = buf[:token_cap]
                break
        usable = (len(buf) // seq_len) * seq_len
        arr = torch.tensor(buf[:usable], dtype=torch.long).view(-1, seq_len)
        decoded_bytes = len(tok.decode(buf[:usable], skip_special_tokens=True).encode("utf-8"))
        return arr, max(decoded_bytes, 1)

    train_blocks, _ = _tokenize_split("train", max_train_tokens)
    test_blocks, test_utf8_bytes = _tokenize_split("test", None)
    return train_blocks, test_blocks, test_utf8_bytes, align_paragraphs


def prepare_track_a_v2_banks(
    align_paragraphs: list[str],
    bank_dir: Path,
    device: str,
    target_d_model: int = 384,
    target_d_ff: int = 1056,
    target_n_heads: int = 6,
    target_layers: int = 7,
    donor_count: int = 11,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, Any]]]:
    """Align & project all 7 projections using `\\n` sink prefix + spectrally whitened Procrustes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bank_dir.mkdir(parents=True, exist_ok=True)
    ref_path = bank_dir / "anchor_states_v2.pt"

    if ref_path.exists():
        anchor_states = torch.load(ref_path, map_location="cpu", weights_only=True)
    else:
        ref_spec = TRACK_A_DONORS[0]
        print(f"[track_a_v2] Building {target_d_model}-d semantic anchor (`\\n` sink) from {ref_spec['id']}...")
        ref_tok = AutoTokenizer.from_pretrained(ref_spec["id"], revision=ref_spec["rev"])
        ref_mod = AutoModelForCausalLM.from_pretrained(
            ref_spec["id"], revision=ref_spec["rev"], torch_dtype=torch.float16, **_low_cpu_mem_kwargs()
        ).to(device)
        raw_ref = collect_word_ending_states(
            ref_mod, ref_tok, align_paragraphs, device=device, prepend_sink_newline=True
        )
        keys = sorted(raw_ref.keys())
        mat = torch.stack([raw_ref[k] for k in keys], dim=0)
        mat_c = mat - mat.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(mat_c, full_matrices=False)
        basis = vh[:target_d_model, :]
        proj = mat_c @ basis.T
        anchor_states = {k: proj[i] for i, k in enumerate(keys)}
        torch.save(anchor_states, ref_path)
        del ref_mod, ref_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    target_dims = {
        "d_model": target_d_model,
        "q_out_dim": target_d_model,
        "kv_out_dim": target_d_model,
        "d_ff": target_d_ff,
        "n_heads": target_n_heads,
        "n_kv_heads": target_n_heads,
    }

    banks: list[dict[str, torch.Tensor]] = []
    align_receipts: list[dict[str, Any]] = []
    for spec in TRACK_A_DONORS[:donor_count]:
        st_path = bank_dir / f"{spec['slug']}_v2.safetensors"
        rec_path = bank_dir / f"{spec['slug']}_v2_align.json"
        if st_path.exists() and rec_path.exists():
            banks.append(load_donor_bank_safetensors(st_path))
            align_receipts.append(json.loads(rec_path.read_text(encoding="utf-8")))
            continue

        print(f"[track_a_v2] Aligning (\\n sink + whitened SVD) & projecting 7 projs: {spec['id']}...", flush=True)
        d_tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
        d_mod = AutoModelForCausalLM.from_pretrained(
            spec["id"], revision=spec["rev"], torch_dtype=torch.float16, **_low_cpu_mem_kwargs()
        ).to(device)
        d_states = collect_word_ending_states(
            d_mod, d_tok, align_paragraphs, device=device, prepend_sink_newline=True
        )
        shared = sorted(set(anchor_states.keys()) & set(d_states.keys()))
        h_a = torch.stack([anchor_states[k] for k in shared], dim=0)
        h_m = torch.stack([d_states[k] for k in shared], dim=0)
        r_m, diag = align_hidden_states_procrustes(h_a, h_m, whiten_alpha=1.0, whiten_gamma=1e-2)

        d_cfg = getattr(d_mod, "config", None)
        d_heads = getattr(d_cfg, "num_attention_heads", None)
        d_kv_heads = getattr(d_cfg, "num_key_value_heads", d_heads)
        donor_layers = _get_donor_layers(d_mod)

        projected: dict[str, torch.Tensor] = {}
        for t_idx in range(target_layers):
            src_idx = round(t_idx * (len(donor_layers) - 1) / max(target_layers - 1, 1))
            blk = _extract_all7_with_hybrid_fallback(d_mod, src_idx)
            proj_blk = project_donor_block_all7(
                blk,
                r_m=r_m,
                target_dims=target_dims,
                donor_n_heads=int(d_heads) if d_heads else None,
                donor_n_kv_heads=int(d_kv_heads) if d_kv_heads else None,
                save_dtype=torch.bfloat16,
            )
            for p_name, p_tensor in proj_blk.items():
                prefix = "self_attn" if p_name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                projected[f"layers.{t_idx}.{prefix}.{p_name}"] = p_tensor

        sha = save_donor_bank_safetensors(projected, st_path, metadata={"donor": spec["id"], "rev": spec["rev"]})
        rec = {
            **spec,
            "sha256": sha,
            "projected_tensors": len(projected),
            "prepend_sink_newline": True,
            **diag,
        }
        rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(
            f"[track_a_v2] Aligned {spec['slug']}: words={len(shared)} PR_a={diag['pr_anchor']:.2f} "
            f"PR_d={diag['pr_donor']:.2f} CKA_w={diag['cka_after_whitened']:.3f} "
            f"cos_w={diag['mean_cosine_after_whitened']:.3f} tensors={len(projected)}",
            flush=True,
        )
        banks.append(projected)
        align_receipts.append(rec)

        del d_mod, d_tok, d_states, h_a, h_m, r_m, donor_layers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _purge_hf_model_cache(spec["id"])

    return banks, align_receipts


def make_random_banks_from_real(real_banks: list[dict[str, torch.Tensor]], seed: int) -> list[dict[str, torch.Tensor]]:
    rand_banks: list[dict[str, torch.Tensor]] = []
    for m_idx, bank in enumerate(real_banks):
        rb: dict[str, torch.Tensor] = {}
        for k_idx, (key, tensor) in enumerate(sorted(bank.items())):
            rb[key] = make_random_orthogonal_control(tensor, seed=seed * 1000 + m_idx * 50 + k_idx)
        rand_banks.append(rb)
    return rand_banks


@torch.no_grad()
def evaluate_ppl_and_bpb(
    model: torch.nn.Module,
    test_blocks: torch.Tensor,
    test_utf8_bytes: int,
    device: str,
    batch_size: int = 32,
) -> tuple[float, float]:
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
    ppl = float(math.exp(min(mean_loss, 20.0)))
    target_tokens = int(test_blocks.shape[0]) * max(int(test_blocks.shape[1]) - 1, 1)
    total_nats = mean_loss * float(target_tokens)
    bpb = total_nats / (float(max(test_utf8_bytes, 1)) * math.log(2.0))
    return ppl, float(bpb)


def run_single_arm_v2(
    arm_name: str,
    seed: int,
    train_blocks: torch.Tensor,
    test_blocks: torch.Tensor,
    test_utf8_bytes: int,
    donor_banks: list[dict[str, torch.Tensor]] | None,
    donor_names: list[str] | None,
    lr_scale_mode: str,
    warm_start: bool,
    device: str,
    batch_size: int,
    max_steps: int | None,
    checkpoint_dir: Path | None = None,
    vocab_size: int = 8192,
    d_model: int = 384,
    n_layers: int = 7,
    n_heads: int = 6,
    d_ff: int = 1056,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = build_15m_v2_transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=train_blocks.shape[1],
    ).to(device)
    base_params = sum(p.numel() for p in model.parameters())

    warm_info: dict[str, Any] = {"warm_started_modules": 0}
    hooked_count = 0
    if donor_banks:
        if warm_start:
            warm_info = warm_start_model_from_banks(model, donor_banks, target_modules=ALL_SEVEN_PROJS, init_std=0.02)
        replaced = attach_foldbank(
            model,
            donor_banks,
            FoldBankConfig(target_modules=ALL_SEVEN_PROJS, ortho_mode="woodbury", woodbury_rank=8),
        )
        hooked_count = len(replaced)
        groups = build_foldbank_param_groups(
            model, base_lr=1.5e-3, bank_lr=1.5e-2, weight_decay=0.05, lr_scale_mode=lr_scale_mode
        )
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 1.5e-3, "weight_decay": 0.05}]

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
        if step % 500 == 0 or step == total_steps:
            print(
                f"  [{arm_name} s={seed}] step {step}/{total_steps} loss={last_loss:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        if checkpoint_dir is not None and step % 500 == 0:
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
        atol=1e-4,
        bench_iters=10,
    )
    test_ppl, test_bpb = evaluate_ppl_and_bpb(folded, test_blocks, test_utf8_bytes, device=device, batch_size=batch_size)

    del unfolded, folded, model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "seed": seed,
        "num_donors": len(donor_banks) if donor_banks else 0,
        "lr_scale_mode": lr_scale_mode,
        "warm_start": warm_start,
        "warm_start_modules": int(warm_info["warm_started_modules"]),
        "hooked_modules": hooked_count,
        "steps_completed": step,
        "train_seconds": round(train_secs, 2),
        "final_train_loss": round(last_loss, 4),
        "test_perplexity": round(test_ppl, 4),
        "test_bpb": round(test_bpb, 5),
        "fold_verification": fold_receipt,
        "donor_shares": shares,
    }


def _aggregate_arm(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ppls = [r["test_perplexity"] for r in runs]
    bpbs = [r["test_bpb"] for r in runs]
    return {
        "arm": runs[0]["arm"],
        "seeds": [r["seed"] for r in runs],
        "num_donors": runs[0]["num_donors"],
        "lr_scale_mode": runs[0]["lr_scale_mode"],
        "warm_start": runs[0]["warm_start"],
        "mean_test_ppl": round(statistics.mean(ppls), 4),
        "std_test_ppl": round(statistics.stdev(ppls) if len(ppls) > 1 else 0.0, 4),
        "mean_test_bpb": round(statistics.mean(bpbs), 5),
        "std_test_bpb": round(statistics.stdev(bpbs) if len(bpbs) > 1 else 0.0, 5),
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track A v2 closed-gap 15.79M WikiText-103 suite.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/drive/MyDrive/foldbank"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--max-train-tokens", type=int, default=25_000_000)
    parser.add_argument("--smoke-steps", type=int, default=None)
    parser.add_argument("--gate2-first", action="store_true")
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
            vocab, d_m, n_l, n_h, d_ff = 256, 48, 2, 4, 96
            train_blocks = torch.randint(0, vocab, (8, 32))
            test_blocks = torch.randint(0, vocab, (4, 32))
            m = build_15m_v2_transformer(vocab_size=vocab, d_model=d_m, n_layers=n_l, n_heads=n_h, d_ff=d_ff, max_seq_len=32)
            base_banks = [
                {
                    f"layers.{i}.{grp}.{sub}": torch.randn_like(getattr(getattr(m.layers[i], grp), sub).weight) * 0.02
                    for i in range(n_l)
                    for grp, sub in (
                        ("self_attn", "q_proj"),
                        ("self_attn", "k_proj"),
                        ("self_attn", "v_proj"),
                        ("self_attn", "o_proj"),
                        ("mlp", "gate_proj"),
                        ("mlp", "up_proj"),
                        ("mlp", "down_proj"),
                    )
                }
                for _ in range(5)
            ]
            r0 = run_single_arm_v2("scratch", 42, train_blocks, test_blocks, 512, None, None, "inv_m", False, "cpu", 4, 2, vocab_size=vocab, d_model=d_m, n_layers=n_l, n_heads=n_h, d_ff=d_ff)
            r1 = run_single_arm_v2("real_donors_5_warmstart", 42, train_blocks, test_blocks, 512, base_banks, [f"d{i}" for i in range(5)], "inv_m", True, "cpu", 4, 2, vocab_size=vocab, d_model=d_m, n_layers=n_l, n_heads=n_h, d_ff=d_ff)
            r2 = run_single_arm_v2("random_orthogonal_5_warmstart", 42, train_blocks, test_blocks, 512, make_random_banks_from_real(base_banks, 42), [f"r{i}" for i in range(5)], "inv_m", True, "cpu", 4, 2, vocab_size=vocab, d_model=d_m, n_layers=n_l, n_heads=n_h, d_ff=d_ff)
            print(json.dumps({"dry_run_cpu": True, "arms": [r0["arm"], r1["arm"], r2["arm"]], "hooked": r1["hooked_modules"], "warm_started": r1["warm_start_modules"]}, indent=2))
            return 0

        bank_dir = args.work_dir / "banks" / "track_a_v2"
        train_blocks, test_blocks, test_utf8_bytes, align_paragraphs = prepare_wikitext_v2_tokens(
            tok_cache_path=bank_dir / "wikitext_bpe_8192.json",
            vocab_size=args.vocab_size,
            seq_len=args.seq_len,
            max_train_tokens=args.max_train_tokens,
        )
        all_banks, align_receipts = prepare_track_a_v2_banks(
            align_paragraphs, bank_dir=bank_dir, device=device, donor_count=11
        )
        all_names = [d["id"] for d in TRACK_A_DONORS]
        rand_banks_5 = make_random_banks_from_real(all_banks[:5], seed=101)

        if args.gate2_first and args.smoke_steps is None:
            print("[track_a_v2] Running Gate 2 20-step 49-layer exact fold verification...")
            g2 = run_single_arm_v2(
                "gate2_smoke", args.seeds[0], train_blocks, test_blocks, test_utf8_bytes,
                all_banks[:5], all_names[:5], "inv_m", True, device, args.batch_size, 20, vocab_size=args.vocab_size,
            )
            if not g2["fold_verification"]["exact_fold_pass"]:
                raise RuntimeError("Gate 2 exact fold check failed")
            print(
                f"[track_a_v2] Gate 2 PASS (49 hooked layers, max_abs_diff={g2['fold_verification']['max_abs_diff']:.2e}, "
                f"{g2['train_seconds']:.2f}s for 20 steps = {g2['train_seconds'] / 20:.3f}s/step).",
                flush=True,
            )

        arm_specs: list[tuple[str, list[dict[str, torch.Tensor]] | None, list[str] | None, str, bool, list[int]]] = [
            ("scratch", None, None, "inv_m", False, args.seeds),
            ("random_orthogonal_5", rand_banks_5, [f"rand_{i}" for i in range(5)], "inv_m", False, args.seeds),
            ("real_donors_5", all_banks[:5], all_names[:5], "inv_m", False, args.seeds),
            ("random_orthogonal_5_warmstart", rand_banks_5, [f"rand_{i}" for i in range(5)], "inv_m", True, args.seeds),
            ("real_donors_5_warmstart", all_banks[:5], all_names[:5], "inv_m", True, args.seeds),
            ("real_donors_11_inv_m", all_banks[:11], all_names[:11], "inv_m", False, args.seeds),
            ("real_donors_11_fixed_lr", all_banks[:11], all_names[:11], "fixed", False, [args.seeds[0]]),
        ]

        summaries: list[dict[str, Any]] = []
        for arm_name, banks, d_names, lr_mode, w_start, seeds in arm_specs:
            arm_runs: list[dict[str, Any]] = []
            for s in seeds:
                print(f"[track_a_v2] Starting {arm_name} seed={s} (warm_start={w_start})...", flush=True)
                ckpt_dir = args.work_dir / "checkpoints" / "track_a_v2" / f"{arm_name}_s{s}"
                res = run_single_arm_v2(
                    arm_name=arm_name,
                    seed=s,
                    train_blocks=train_blocks,
                    test_blocks=test_blocks,
                    test_utf8_bytes=test_utf8_bytes,
                    donor_banks=banks,
                    donor_names=d_names,
                    lr_scale_mode=lr_mode,
                    warm_start=w_start,
                    device=device,
                    batch_size=args.batch_size,
                    max_steps=args.smoke_steps,
                    checkpoint_dir=ckpt_dir if args.smoke_steps is None else None,
                    vocab_size=args.vocab_size,
                )
                print(
                    f"[track_a_v2] Done {arm_name} seed={s}: ppl={res['test_perplexity']:.4f} bpb={res['test_bpb']:.4f} "
                    f"({res['train_seconds']}s, fold_diff={res['fold_verification']['max_abs_diff']:.2e})",
                    flush=True,
                )
                arm_runs.append(res)
            summaries.append(_aggregate_arm(arm_runs))

        wall_s = time.perf_counter() - t_all
        est_cus = round((wall_s / 3600.0) * gpu_prof["estimated_cu_per_hr"], 4)
        payload = {
            "version": "v2",
            "status": "smoke_ok" if args.smoke_steps else "verified_gpu_run",
            "gpu_profile": gpu_prof,
            "wall_clock_seconds": round(wall_s, 2),
            "estimated_cus_billed": est_cus,
            "vocab_size": args.vocab_size,
            "seq_len": args.seq_len,
            "max_train_tokens": args.max_train_tokens,
            "test_utf8_bytes": test_utf8_bytes,
            "alignment_receipts": align_receipts,
            "summaries": summaries,
        }
        out_path = args.out or (args.work_dir / "results" / "track_a_v2_receipts.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[track_a_v2] Wrote receipt to {out_path}")
        print("=== TRACK_A_V2_RECEIPT_JSON_START ===")
        print(json.dumps(payload))
        print("=== TRACK_A_V2_RECEIPT_JSON_END ===")
        return 0
    finally:
        if not args.dry_run_cpu and not args.no_unassign:
            colab_utils.unassign_colab_runtime("track_a_v2 finished")


if __name__ == "__main__":
    raise SystemExit(main())
