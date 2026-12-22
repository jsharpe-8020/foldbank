#!/usr/bin/env python3
"""Track A v3 Runner: Gauge-Free Cross-Family Functional Circuit Compiler (15.79M WikiText-103).

Replaces runtime FoldBankLinear wrappers (6.7x slower, O(M^3) cross-terms, wd=0 placebo confound)
with a 3-stage offline compiler outputting a 100% vanilla TinyTransformerLM (0 extra params,
0 wrapper modules, 1.0x native training & serving speed):
  - Stage 1: MAXVAR-GCCA Lexical Rosetta tied tok_emb/lm_head ABI lock (no single donor is anchor).
  - Stage 2: Gauge-free word-grid attention pattern extraction + greedy max-min JSD selection
             + bottom-up student W_Q/W_K KL compilation (RoPE- & tokenizer-invariant!).
  - Stage 3: RMSNorm-folded oblique ridge transport + balanced intact neuron/head selection
             + exact float64 Cholesky ridge synthesis for W_o* and W_down*.

Arms (3 seeds each, 18 vanilla-speed runs total ~26 min on A100):
  1. scratch
  2. spectral_floor_m7 (exact singular values of compiled_real_full, Haar-random U/V^T)
  3. compiled_placebo_doc_shuffle (identical compiler + freq-binned emb + doc-mismatched targets)
  4. compiled_stage12_rosetta_attn (Stage 1 + Stage 2 only)
  5. compiled_real_full (all 4 distinct families: SmolLM2, Qwen2.5, OLMo-2, Granite)
  6. compiled_real_no_smollm (3-family leave-SmolLM2-out check: Qwen2.5, OLMo-2, Granite)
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
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import colab_utils  # noqa: E402
from foldbank import (  # noqa: E402
    build_15m_v2_transformer,
    compile_attention_qk_bottom_up,
    compile_lexical_rosetta_embeddings,
    compile_sublayer_functional_cholesky,
    extract_donor_block_weights,
    extract_word_attention_maps,
    make_doc_mismatched_attention_targets,
    make_freq_binned_embedding_placebo,
    make_spectral_transplant_floor,
    measure_induction_head_score,
    select_canonical_attention_targets,
    solve_maxvar_gcca,
    word_ending_token_indices,
)
from foldbank.compile_v3 import _solve_ridge  # noqa: E402

# 4 strictly distinct model families (Apache-2.0, ungated, fast). No single donor is the anchor.
TRACK_A_V3_DONORS: list[dict[str, str]] = [
    {"slug": "smollm2_360m", "id": "HuggingFaceTB/SmolLM2-360M", "rev": "f8027fd0eaee", "license": "Apache-2.0"},
    {"slug": "qwen25_05b", "id": "Qwen/Qwen2.5-0.5B-Instruct", "rev": "7ae557604adf", "license": "Apache-2.0"},
    {"slug": "olmo2_1b", "id": "allenai/OLMo-2-0425-1B", "rev": "a1847dff3500", "license": "Apache-2.0"},
    {"slug": "granite_31_2b", "id": "ibm-granite/granite-3.1-2b-instruct", "rev": "bbc2aed595bd", "license": "Apache-2.0"},
]

N_LAYERS = 7
D_MODEL = 384
N_HEADS = 6
D_FF = 1056
VOCAB_SIZE = 8192
SEQ_LEN = 256


def _purge_hf_model_cache(model_id: str) -> None:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    if hub_dir.exists():
        shutil.rmtree(hub_dir, ignore_errors=True)


def _low_cpu_mem_kwargs() -> dict[str, Any]:
    return {"low_cpu_mem_usage": True} if importlib.util.find_spec("accelerate") is not None else {}


def _get_donor_layers(model: Any) -> list[Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    raise RuntimeError(f"Unsupported donor architecture: {type(model)}")


def _get_layernorm_weight(layer: Any, names: Sequence[str], dim: int, device: str | torch.device = "cpu") -> torch.Tensor:
    for n in names:
        mod = getattr(layer, n, None)
        if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
            return mod.weight.detach().to(device="cpu", dtype=torch.float64)
    return torch.ones(dim, dtype=torch.float64, device="cpu")


def _extract_vocab_embedding_states(
    donor_model: Any,
    donor_tok: Any,
    vocab_strings: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map every student BPE string to its averaged donor output-embedding (`lm_head`) vector `[V, d_m]`.

    Uses `get_output_embeddings()` so untied models like OLMo-2 stay in the exact same coordinate
    frame as `hidden_states[-1]` used to fit MAXVAR-GCCA `P_m`. Falls back to input embeddings if absent.
    """
    emb_mod = donor_model.get_output_embeddings()
    if emb_mod is None or not hasattr(emb_mod, "weight"):
        emb_mod = donor_model.get_input_embeddings()
    w_emb = emb_mod.weight.detach().to(device="cpu", dtype=torch.float32)
    d_m = w_emb.shape[1]
    out = torch.zeros((len(vocab_strings), d_m), dtype=torch.float32)
    valid = torch.zeros(len(vocab_strings), dtype=torch.bool)
    for i, s in enumerate(vocab_strings):
        if not s:
            continue
        ids = donor_tok.encode(s, add_special_tokens=False)
        if not ids:
            continue
        ids_t = torch.tensor([x for x in ids if 0 <= x < w_emb.shape[0]], dtype=torch.long)
        if ids_t.numel() == 0:
            continue
        out[i] = w_emb.index_select(0, ids_t).mean(dim=0)
        valid[i] = True
    return out, valid


def prepare_wikitext_v3(
    tok_cache_path: Path,
    vocab_size: int = VOCAB_SIZE,
    seq_len: int = SEQ_LEN,
    max_train_tokens: int = 25_000_000,
    num_align_passages: int = 96,
    num_attn_passages: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, int, torch.Tensor, list[str], list[str], list[str]]:
    """Train/load 8,192 BPE tokenizer matching v2, return train/val/test splits, token freqs, vocab strings, and passages."""
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    align_passages: list[str] = []
    for row in ds["train"]:
        txt = row["text"].strip()
        if len(txt) >= 160 and not txt.startswith("="):
            align_passages.append(txt[:520])
            if len(align_passages) >= num_align_passages:
                break
    attn_passages = align_passages[:num_attn_passages]

    if tok_cache_path.exists():
        tok = Tokenizer.from_file(str(tok_cache_path))
    else:
        print(f"[track_a_v3] Training deterministic {vocab_size}-vocab BPE tokenizer on WikiText-103...")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=["<|eos|>"])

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

    eos_id = tok.token_to_id("<|eos|>") or 0
    vocab_strings = [tok.decode([i]) for i in range(vocab_size)]

    def _tokenize_split(split_name: str, token_cap: int | None) -> tuple[torch.Tensor, int, Counter[int]]:
        buf: list[int] = []
        freqs: Counter[int] = Counter()
        for row in ds[split_name]:
            txt = row["text"].strip()
            if not txt:
                continue
            ids = tok.encode(txt).ids
            buf.extend(ids)
            buf.append(eos_id)
            if token_cap is not None and len(buf) >= token_cap:
                buf = buf[:token_cap]
                break
        usable = (len(buf) // seq_len) * seq_len
        buf_use = buf[:usable]
        freqs.update(buf_use)
        arr = torch.tensor(buf_use, dtype=torch.long).view(-1, seq_len)
        decoded_bytes = len(tok.decode(buf_use, skip_special_tokens=True).encode("utf-8"))
        return arr, max(decoded_bytes, 1), freqs

    train_blocks, _, train_freqs = _tokenize_split("train", max_train_tokens)
    val_blocks, val_utf8_bytes, _ = _tokenize_split("validation", None)
    test_blocks, test_utf8_bytes, _ = _tokenize_split("test", None)
    freq_vec = torch.tensor([train_freqs.get(i, 0) for i in range(vocab_size)], dtype=torch.float32)
    return train_blocks, val_blocks, val_utf8_bytes, test_blocks, test_utf8_bytes, freq_vec, vocab_strings, align_passages, attn_passages


@torch.no_grad()
def _extract_donor_cache_v3(
    spec: dict[str, str],
    align_passages: Sequence[str],
    attn_passages: Sequence[str],
    vocab_strings: Sequence[str],
    cache_dir: Path,
    device: str,
    n_target_layers: int = N_LAYERS,
) -> dict[str, Any]:
    """Load ONE donor in fp16+eager, extract states/attns/RMSNorm-folded weights, save to disk, purge HF cache."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta_path = cache_dir / f"{spec['slug']}_meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    d_dir = cache_dir / spec["slug"]
    d_dir.mkdir(parents=True, exist_ok=True)
    print(f"[track_a_v3] Extracting donor cache: {spec['id']}...", flush=True)

    d_tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
    load_kw: dict[str, Any] = {
        "revision": spec["rev"],
        "torch_dtype": torch.float16,
        **_low_cpu_mem_kwargs(),
    }
    try:
        d_mod = AutoModelForCausalLM.from_pretrained(spec["id"], attn_implementation="eager", **load_kw).to(device)
    except Exception:
        d_mod = AutoModelForCausalLM.from_pretrained(spec["id"], **load_kw).to(device)
    d_mod.eval()

    donor_layers = _get_donor_layers(d_mod)
    n_src = len(donor_layers)
    cfg = getattr(d_mod, "config", None)
    d_hidden = int(getattr(cfg, "hidden_size"))
    n_h = int(getattr(cfg, "num_attention_heads", 1))
    n_kv = int(getattr(cfg, "num_key_value_heads", n_h))
    src_depths = [round(t * (n_src - 1) / max(n_target_layers - 1, 1)) for t in range(n_target_layers)]

    # 1. Vocab embedding table for Lexical Rosetta
    v_emb, v_valid = _extract_vocab_embedding_states(d_mod, d_tok, vocab_strings)
    torch.save({"states": v_emb.half(), "valid": v_valid}, d_dir / "vocab_emb.pt")

    # 2. Extract word-ending residual states + sublayer pre/delta tensors across src_depths via hooks
    captured: dict[int, dict[str, torch.Tensor]] = {t: {} for t in range(n_target_layers)}
    handles: list[Any] = []

    def _make_pre_hook(t_i: int, key: str):
        def _hook(_mod, inp, kwargs):
            x = inp[0] if len(inp) > 0 else kwargs.get("hidden_states")
            if x is None:
                for val in kwargs.values():
                    if isinstance(val, torch.Tensor):
                        x = val
                        break
            if x is None:
                raise RuntimeError(f"Pre-hook for {key} received no tensor input; kwargs={list(kwargs.keys())}")
            captured[t_i][key] = x[0].detach()
        return _hook

    def _make_out_hook(t_i: int, key: str):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            captured[t_i][key] = tensor[0].detach()
        return _hook

    for t_i, s_i in enumerate(src_depths):
        lyr = donor_layers[s_i]
        attn_m = getattr(lyr, "self_attn", None) or getattr(lyr, "attn", None)
        mlp_m = getattr(lyr, "mlp", None) or getattr(lyr, "feed_forward", None)
        if attn_m is not None:
            handles.append(attn_m.register_forward_pre_hook(_make_pre_hook(t_i, "x_attn"), with_kwargs=True))
            handles.append(attn_m.register_forward_hook(_make_out_hook(t_i, "d_attn")))
        if mlp_m is not None:
            handles.append(mlp_m.register_forward_pre_hook(_make_pre_hook(t_i, "x_mlp"), with_kwargs=True))
            handles.append(mlp_m.register_forward_hook(_make_out_hook(t_i, "d_mlp")))

    final_by_key: dict[tuple[int, int, str], torch.Tensor] = {}
    layer_by_key: dict[int, dict[str, dict[tuple[int, int, str], torch.Tensor]]] = {
        t: {"x_attn": {}, "d_attn": {}, "x_mlp": {}, "d_mlp": {}} for t in range(n_target_layers)
    }

    for p_idx, text in enumerate(align_passages):
        for t in range(n_target_layers):
            captured[t].clear()
        ids, word_ends = word_ending_token_indices(text, d_tok, max_length=256, prepend_sink_newline=True)
        if not ids or not word_ends:
            continue
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        out = d_mod(input_ids=ids_t, output_hidden_states=True, use_cache=False)
        hs_final = out.hidden_states[-1][0].detach().to(device="cpu", dtype=torch.float16)
        for w_i, w_s, tok_i in word_ends:
            if 0 <= tok_i < hs_final.shape[0]:
                final_by_key[(p_idx, w_i, w_s)] = hs_final[tok_i]
        for t in range(n_target_layers):
            for k in ("x_attn", "d_attn", "x_mlp", "d_mlp"):
                tens = captured[t].get(k)
                if tens is None:
                    continue
                cpu_t = tens.to(device="cpu", dtype=torch.float16)
                for w_i, w_s, tok_i in word_ends:
                    if 0 <= tok_i < cpu_t.shape[0]:
                        layer_by_key[t][k][(p_idx, w_i, w_s)] = cpu_t[tok_i]
        del out

    for h in handles:
        h.remove()

    # 3. Extract causal word-grid attention maps on attn_passages (eager attention)
    attn_maps_raw, used_tok_idx = extract_word_attention_maps(
        d_mod,
        d_tok,
        attn_passages,
        device=device,
        max_length=160,
        target_depths=src_depths,
        prepend_sink_newline=True,
    )
    valid_p_order = [p_idx for p_idx, toks in enumerate(used_tok_idx) if len(toks) >= 4]
    # Remap keys from src_depths to target depth index 0..n_target_layers-1, keyed by real p_idx
    attn_by_depth: dict[int, dict[int, torch.Tensor]] = {
        t: {p_idx: m.half() for p_idx, m in zip(valid_p_order, attn_maps_raw.get(s_i, []))}
        for t, s_i in enumerate(src_depths)
    }
    # Word-end metadata for attn_passages (keyed by p_idx)
    attn_word_keys: list[list[tuple[int, int, str]]] = []
    for p_idx, text in enumerate(attn_passages):
        ids, word_ends = word_ending_token_indices(text, d_tok, max_length=160, prepend_sink_newline=True)
        if not ids or len(word_ends) < 4:
            attn_word_keys.append([])
        else:
            attn_word_keys.append([(p_idx, w_i, w_s) for w_i, w_s, t_i in word_ends if t_i < len(ids)])
    torch.save({"attn_by_depth": attn_by_depth, "attn_word_keys": attn_word_keys}, d_dir / "attn_maps.pt")

    # 4. Save raw donor linear weights (W_v, W_gate, W_up) per proportional layer.
    # x_attn and x_mlp are captured directly at sublayer inputs (post-RMSNorm on Pre-Norm models,
    # raw residual on Post-Norm models like OLMo-2), so T_in already absorbs any pre-norm gain.
    for t_i, s_i in enumerate(src_depths):
        lyr = donor_layers[s_i]
        blk = extract_donor_block_weights(lyr, cfg)
        payload_w: dict[str, Any] = {"n_heads": n_h, "n_kv_heads": n_kv, "d_model": d_hidden}
        if "v_proj" in blk:
            payload_w["v_proj"] = blk["v_proj"].detach().to(device="cpu", dtype=torch.float16)
        if "gate_proj" in blk and "up_proj" in blk:
            payload_w["gate_proj"] = blk["gate_proj"].detach().to(device="cpu", dtype=torch.float16)
            payload_w["up_proj"] = blk["up_proj"].detach().to(device="cpu", dtype=torch.float16)
        torch.save(payload_w, d_dir / f"weights_l{t_i}.pt")

    # Persist state dicts keyed by shared word keys
    torch.save({"final": final_by_key}, d_dir / "final_states.pt")
    for t_i in range(n_target_layers):
        torch.save(layer_by_key[t_i], d_dir / f"states_l{t_i}.pt")

    meta = {
        **spec,
        "d_model": d_hidden,
        "n_layers_src": n_src,
        "src_depths": src_depths,
        "n_heads": n_h,
        "n_kv_heads": n_kv,
        "final_words": len(final_by_key),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[track_a_v3] Cached {spec['slug']}: d={d_hidden}, src_depths={src_depths}, words={len(final_by_key)}",
        flush=True,
    )

    del d_mod, d_tok, donor_layers, final_by_key, layer_by_key, attn_maps_raw
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _purge_hf_model_cache(spec["id"])
    return meta


def _build_donor_student_word_tensors(
    align_passages: Sequence[str],
    student_tok: Any,
    student_seq_len: int,
    shared_keys: Sequence[tuple[int, int, str]],
) -> tuple[list[torch.Tensor], list[list[int]], dict[tuple[int, int, str], tuple[int, int]]]:
    """Tokenize calibration passages with student tokenizer and map shared word keys -> `(p_idx, tok_idx)`."""
    p_ids_list: list[torch.Tensor] = []
    p_word_idxs: list[list[int]] = []
    key_to_pos: dict[tuple[int, int, str], tuple[int, int]] = {}
    wanted = set(shared_keys)
    for p_idx, text in enumerate(align_passages):
        enc = student_tok.encode(text)
        ids = enc.ids[:student_seq_len]
        if not ids:
            p_ids_list.append(torch.zeros((1, 4), dtype=torch.long))
            p_word_idxs.append([])
            continue
        # Match whitespace words via offsets from tokenizers library
        offsets = enc.offsets[: len(ids)]
        import re as _re
        w_toks: list[int] = []
        for w_i, m in enumerate(_re.finditer(r"\S+", text)):
            w_s = m.group(0)
            w_start, w_end = m.start(), m.end()
            best_t = -1
            best_e = -1
            for t_i, (ts, te) in enumerate(offsets):
                if ts == te:
                    continue
                if te > w_start and ts < w_end:
                    best_t = t_i
                    best_e = max(best_e, te)
            if best_t >= 0 and best_e >= w_end:
                key = (p_idx, w_i, w_s)
                if key in wanted:
                    key_to_pos[key] = (p_idx, best_t)
                    w_toks.append(best_t)
        p_ids_list.append(torch.tensor([ids], dtype=torch.long))
        p_word_idxs.append(w_toks)
    return p_ids_list, p_word_idxs, key_to_pos


def _expand_and_project_v(
    w_v_folded: torch.Tensor,
    n_heads_src: int,
    n_kv_src: int,
    t_in_m: torch.Tensor,
    target_hd: int,
) -> torch.Tensor:
    """Expand GQA V heads cleanly to match query heads, rotate input by T_in, and keep top target_hd dims."""
    w64 = w_v_folded.to(dtype=torch.float64)
    src_kv_dim = w64.shape[0]
    src_hd = src_kv_dim // max(n_kv_src, 1)
    if n_kv_src < n_heads_src and n_heads_src % n_kv_src == 0:
        rep = n_heads_src // n_kv_src
        w64 = w64.view(n_kv_src, src_hd, -1).repeat_interleave(rep, dim=0).reshape(n_heads_src * src_hd, -1)
    # Apply input oblique ridge: [H*hd, d_m] @ [d_m, d_A] -> [H*hd, d_A]
    rot = w64 @ t_in_m
    if src_hd == target_hd:
        return rot
    heads = rot.view(-1, src_hd, rot.shape[1])
    if src_hd > target_hd:
        # SVD keep top target_hd variance directions inside each head (safe for V: no RoPE!)
        proj_heads = []
        for h_i in range(heads.shape[0]):
            _u, s, vh = torch.linalg.svd(heads[h_i], full_matrices=False)
            proj_heads.append(s[:target_hd].unsqueeze(1) * vh[:target_hd, :])
        return torch.stack(proj_heads, dim=0).reshape(-1, rot.shape[1])
    pad = torch.zeros((heads.shape[0], target_hd, rot.shape[1]), dtype=torch.float64)
    pad[:, :src_hd, :] = heads
    return pad.reshape(-1, rot.shape[1])


def compile_student_v3(
    donor_specs: Sequence[dict[str, str]],
    cache_dir: Path,
    student_tok: Any,
    vocab_strings: Sequence[str],
    token_freqs: torch.Tensor,
    align_passages: Sequence[str],
    attn_passages: Sequence[str],
    mode: str,
    seed: int,
    device: str,
    vocab_size: int = VOCAB_SIZE,
    d_model: int = D_MODEL,
    n_layers: int = N_LAYERS,
    n_heads: int = N_HEADS,
    d_ff: int = D_FF,
    seq_len: int = SEQ_LEN,
    qk_steps: int = 120,
) -> tuple[nn.Module, dict[str, Any]]:
    """Compile a 100% vanilla TinyTransformerLM from cached donor artifacts (0 extra params, 0 wrappers)."""
    assert mode in ("real_full", "stage1_only", "stage2_only", "stage12_only", "placebo_doc_shuffle")
    torch.manual_seed(seed)
    model = build_15m_v2_transformer(
        vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_seq_len=seq_len
    ).to(device)

    # Load final states across selected donors and intersect shared word keys
    final_dicts = [torch.load(cache_dir / s["slug"] / "final_states.pt", map_location="cpu", weights_only=True)["final"] for s in donor_specs]
    shared_keys = sorted(set.intersection(*(set(d.keys()) for d in final_dicts)))
    if len(shared_keys) <= d_model:
        raise RuntimeError(f"Too few shared words for MAXVAR-GCCA: {len(shared_keys)} <= {d_model}")
    if len(shared_keys) > 2400:
        shared_keys = shared_keys[:2400]

    donor_final_mats = [torch.stack([d[k] for k in shared_keys], dim=0).float() for d in final_dicts]
    g_frame, proj_list, gcca_diag = solve_maxvar_gcca(donor_final_mats, target_dim=d_model, whiten_gamma=0.05)

    # Stage 1: MAXVAR-GCCA Lexical Rosetta tied tok_emb/lm_head (skipped for stage2_only)
    if mode != "stage2_only":
        donor_v_states = []
        donor_v_valid = []
        for s in donor_specs:
            vp = torch.load(cache_dir / s["slug"] / "vocab_emb.pt", map_location="cpu", weights_only=True)
            donor_v_states.append(vp["states"].float())
            donor_v_valid.append(vp["valid"])
        rosetta_emb = compile_lexical_rosetta_embeddings(
            vocab_strings, donor_v_states, proj_list, target_std=0.02, valid_masks=donor_v_valid
        )
        if mode == "placebo_doc_shuffle":
            rosetta_emb = make_freq_binned_embedding_placebo(rosetta_emb, token_freqs, n_bins=32, seed=seed + 900)
        with torch.no_grad():
            model.tok_emb.weight.copy_(rosetta_emb.to(device))
            model.lm_head.weight = model.tok_emb.weight

    if mode == "stage1_only":
        return model, {
            "mode": mode,
            "donors": [s["slug"] for s in donor_specs],
            "shared_words_gcca": len(shared_keys),
            "common_attn_passages": 0,
            "gcca": gcca_diag,
            "layers": [],
        }

    # Build aligned attention passage grids (intersect words across ALL donors + student!)
    attn_caches = [torch.load(cache_dir / s["slug"] / "attn_maps.pt", map_location="cpu", weights_only=True) for s in donor_specs]
    p_ids_list, _pw, key_to_pos = _build_donor_student_word_tensors(align_passages, student_tok, seq_len, shared_keys)

    # Build shared word-key index per attn passage (<= len(attn_passages))
    common_attn_passages: list[int] = []
    common_attn_student_idxs: list[list[int]] = []
    common_donor_slices: list[list[list[int]]] = [[] for _ in donor_specs]
    for p_i in range(len(attn_passages)):
        sets_p = [set(ac["attn_word_keys"][p_i]) for ac in attn_caches if p_i < len(ac["attn_word_keys"])]
        if len(sets_p) != len(donor_specs):
            continue
        if not all(p_i in ac["attn_by_depth"].get(0, {}) for ac in attn_caches):
            continue
        inter = sorted(set.intersection(*sets_p) & set(key_to_pos.keys()))
        if len(inter) < 6:
            continue
        inter = inter[:48]
        common_attn_passages.append(p_i)
        common_attn_student_idxs.append([key_to_pos[k][1] for k in inter])
        for m_i, ac in enumerate(attn_caches):
            k_list = ac["attn_word_keys"][p_i]
            pos_map = {k: idx for idx, k in enumerate(k_list)}
            common_donor_slices[m_i].append([pos_map[k] for k in inter])

    # Run bottom-up layer compilation
    layer_diags: list[dict[str, Any]] = []
    with torch.no_grad():
        cur_h_list = [model.tok_emb(p_ids_list[p_i].to(device)) for p_i in range(len(align_passages))]

    # Pre-index valid shared_keys that also exist in student tokenization
    valid_sk = [k for k in shared_keys if k in key_to_pos]
    for l_i in range(n_layers):
        lyr_mod = model.layers[l_i]
        # Stage 2: Gauge-free attention pattern compilation
        qk_diag: dict[str, Any] = {}
        attn_targets: list[torch.Tensor] | None = None
        if len(common_attn_passages) >= 2:
            donor_attn_l: list[list[torch.Tensor]] = []
            for m_i, ac in enumerate(attn_caches):
                p_mats = []
                for loc_j, p_i in enumerate(common_attn_passages):
                    # Map p_i to its slot inside attn_by_depth[l_i]
                    raw_mats = ac["attn_by_depth"][l_i][p_i].float()
                    sl = torch.tensor(common_donor_slices[m_i][loc_j], dtype=torch.long)
                    sub = raw_mats.index_select(1, sl).index_select(2, sl)
                    p_mats.append(sub)
                donor_attn_l.append(p_mats)
            attn_targets, _sel_meta = select_canonical_attention_targets(donor_attn_l, n_target_heads=n_heads)
            if mode == "placebo_doc_shuffle":
                attn_targets = make_doc_mismatched_attention_targets(attn_targets, shift=1)

            x_attn_seqs = [cur_h_list[p_i] for p_i in common_attn_passages]
            qk_diag = compile_attention_qk_bottom_up(
                lyr_mod,
                x_attn_seqs,
                common_attn_student_idxs,
                attn_targets,
                model.rope_cos,
                model.rope_sin,
                steps=qk_steps,
                lr=1e-2,
                device=device,
            )

        sub_diag: dict[str, Any] = {}
        if mode in ("real_full", "placebo_doc_shuffle"):
            # Load per-layer donor states and RMSNorm-folded weights
            st_l_dicts = [
                torch.load(cache_dir / s["slug"] / f"states_l{l_i}.pt", map_location="cpu", weights_only=True)
                for s in donor_specs
            ]
            use_keys = sorted(
                set(valid_sk).intersection(*(set(d["x_mlp"].keys()) & set(d["d_mlp"].keys()) & set(d["x_attn"].keys()) & set(d["d_attn"].keys()) for d in st_l_dicts))
            )
            if len(use_keys) > 1200:
                use_keys = use_keys[:1200]
            if len(use_keys) >= 64:
                # Collect student pre-norm inputs at use_keys
                with torch.no_grad():
                    x_stu_attn_list = []
                    for k in use_keys:
                        p_i, t_i = key_to_pos[k]
                        x_stu_attn_list.append(lyr_mod.input_layernorm(cur_h_list[p_i][:, t_i : t_i + 1, :])[0, 0])
                    x_stu_attn = torch.stack(x_stu_attn_list, dim=0).cpu().to(dtype=torch.float64)

                # For placebo: cyclically permute donor target rows across documents!
                perm_idx = torch.arange(len(use_keys))
                if mode == "placebo_doc_shuffle":
                    shift = max(1, len(use_keys) // 3)
                    perm_idx = (perm_idx + shift) % len(use_keys)

                # Project donor consensus residual deltas into student G-frame via per-donor ridge P_m
                d_attn_consensus = torch.zeros((len(use_keys), d_model), dtype=torch.float64)
                d_mlp_consensus = torch.zeros((len(use_keys), d_model), dtype=torch.float64)
                proj_v_list: list[torch.Tensor] = []
                proj_g_list: list[torch.Tensor] = []
                proj_u_list: list[torch.Tensor] = []

                # Map use_keys -> rows of g_frame for layerwise out-projection P_{m,l}
                sk_to_row = {k: idx for idx, k in enumerate(shared_keys)}
                g_use = g_frame[[sk_to_row[k] for k in use_keys]].to(dtype=torch.float64)
                unique_p_idxs = sorted({key_to_pos[k][0] for k in use_keys})

                target_hd = d_model // n_heads
                # Pass 1: Layerwise out-map P_{m,l} (RMS-normalized per donor) + RMSNorm-folded V heads
                for m_i, s in enumerate(donor_specs):
                    d_m_dict = st_l_dicts[m_i]
                    y_a = torch.stack([d_m_dict["x_attn"][k] for k in use_keys], dim=0).to(dtype=torch.float64)
                    dy_a = torch.stack([d_m_dict["d_attn"][k] for k in use_keys], dim=0).to(dtype=torch.float64)
                    dy_m = torch.stack([d_m_dict["d_mlp"][k] for k in use_keys], dim=0).to(dtype=torch.float64)
                    p_ml = _solve_ridge(y_a, g_use, rel_lam=0.05)  # [d_m, d_A]
                    proj_dy_a = (dy_a @ p_ml)[perm_idx]
                    proj_dy_m = (dy_m @ p_ml)[perm_idx]
                    proj_dy_a = proj_dy_a / proj_dy_a.pow(2).mean().sqrt().clamp_min(1e-12)
                    proj_dy_m = proj_dy_m / proj_dy_m.pow(2).mean().sqrt().clamp_min(1e-12)
                    d_attn_consensus += proj_dy_a / float(len(donor_specs))
                    d_mlp_consensus += proj_dy_m / float(len(donor_specs))

                    w_l = torch.load(cache_dir / s["slug"] / f"weights_l{l_i}.pt", map_location="cpu", weights_only=True)
                    t_in_attn = _solve_ridge(x_stu_attn, y_a[perm_idx], rel_lam=0.05).T  # [d_m, d_A]
                    if "v_proj" in w_l:
                        pv = _expand_and_project_v(
                            w_l["v_proj"], int(w_l["n_heads"]), int(w_l["n_kv_heads"]), t_in_attn, target_hd
                        )
                        proj_v_list.append(pv)
                    del w_l

                # Pack balanced V heads + fit exact Cholesky W_o* (cached per unique passage!)
                if proj_v_list and len(proj_v_list) == len(donor_specs):
                    with torch.no_grad():
                        hd = d_model // n_heads
                        base_q = n_heads // len(proj_v_list)
                        rem_q = n_heads % len(proj_v_list)
                        vh_list = []
                        for mi, vp in enumerate(proj_v_list):
                            qt = base_q + (1 if mi < rem_q else 0)
                            vv = vp.view(-1, hd, d_model)
                            nrm = torch.linalg.norm(vv.reshape(vv.shape[0], -1), dim=1)
                            idx_v = torch.topk(nrm, k=min(qt, vv.shape[0]), largest=True).indices
                            vh_list.append(vv[idx_v])
                        w_v = torch.cat(vh_list, dim=0).reshape(d_model, d_model)
                        w_v_std = float(w_v.std().item())
                        if w_v_std > 0.05:
                            w_v = w_v * (0.05 / w_v_std)
                        lyr_mod.self_attn.v_proj.weight.copy_(
                            w_v.to(device=device, dtype=lyr_mod.self_attn.v_proj.weight.dtype)
                        )
                        from foldbank.model_15m import _apply_rope
                        ctx_by_p: dict[int, torch.Tensor] = {}
                        for p_i in unique_p_idxs:
                            xn = lyr_mod.input_layernorm(cur_h_list[p_i])
                            slen = xn.shape[1]
                            q = lyr_mod.self_attn.q_proj(xn).view(1, slen, n_heads, hd).transpose(1, 2)
                            kv_k = lyr_mod.self_attn.k_proj(xn).view(1, slen, n_heads, hd).transpose(1, 2)
                            kv_v = lyr_mod.self_attn.v_proj(xn).view(1, slen, n_heads, hd).transpose(1, 2)
                            cos = model.rope_cos[:, :, :slen, :].to(dtype=xn.dtype, device=device)
                            sin = model.rope_sin[:, :, :slen, :].to(dtype=xn.dtype, device=device)
                            q = _apply_rope(q, cos, sin)
                            kv_k = _apply_rope(kv_k, cos, sin)
                            a_out = F.scaled_dot_product_attention(q, kv_k, kv_v, is_causal=True)
                            ctx_by_p[p_i] = a_out.transpose(1, 2).contiguous().view(slen, d_model).cpu().to(dtype=torch.float64)
                        a_ctx = torch.stack([ctx_by_p[key_to_pos[k][0]][key_to_pos[k][1]] for k in use_keys], dim=0)
                        w_o_t = _solve_ridge(a_ctx, d_attn_consensus, rel_lam=0.05)
                        pred_a = a_ctx @ w_o_t
                        x_std_a = float(x_stu_attn.std().clamp_min(1e-6).item())
                        p_std_a = float(pred_a.std().clamp_min(1e-12).item())
                        b_sc = (0.25 * x_std_a) / p_std_a
                        lyr_mod.self_attn.o_proj.weight.copy_(
                            (w_o_t.T * b_sc).to(device=device, dtype=lyr_mod.self_attn.o_proj.weight.dtype)
                        )
                        sub_diag["attn_rel_err"] = round(
                            float((torch.linalg.norm(d_attn_consensus - pred_a) / torch.linalg.norm(d_attn_consensus).clamp_min(1e-12)).item()),
                            5,
                        )
                        sub_diag["attn_branch_scale"] = round(float(b_sc), 5)

                # Collect exact post-attention pre-MLP states (cached per unique passage!)
                with torch.no_grad():
                    mlp_in_by_p: dict[int, torch.Tensor] = {}
                    for p_i in unique_p_idxs:
                        xn = lyr_mod.input_layernorm(cur_h_list[p_i])
                        cos = model.rope_cos[:, :, : xn.shape[1], :].to(dtype=xn.dtype, device=device)
                        sin = model.rope_sin[:, :, : xn.shape[1], :].to(dtype=xn.dtype, device=device)
                        a_h = lyr_mod.self_attn(xn, cos, sin)
                        post_h = cur_h_list[p_i] + a_h
                        mlp_in_by_p[p_i] = lyr_mod.post_attention_layernorm(post_h)[0].cpu().to(dtype=torch.float64)
                    x_stu_mlp = torch.stack([mlp_in_by_p[key_to_pos[k][0]][key_to_pos[k][1]] for k in use_keys], dim=0)

                # Pass 2: Exact oblique ridge T_in_mlp using real x_stu_mlp + RMSNorm-folded gate/up
                for m_i, s in enumerate(donor_specs):
                    d_m_dict = st_l_dicts[m_i]
                    y_m = torch.stack([d_m_dict["x_mlp"][k] for k in use_keys], dim=0).to(dtype=torch.float64)
                    w_l = torch.load(cache_dir / s["slug"] / f"weights_l{l_i}.pt", map_location="cpu", weights_only=True)
                    if "gate_proj" in w_l and "up_proj" in w_l:
                        t_in_mlp = _solve_ridge(x_stu_mlp, y_m[perm_idx], rel_lam=0.05).T  # [d_m, d_A]
                        proj_g_list.append(w_l["gate_proj"].to(dtype=torch.float64) @ t_in_mlp)
                        proj_u_list.append(w_l["up_proj"].to(dtype=torch.float64) @ t_in_mlp)
                    del w_l

                if proj_g_list and len(proj_g_list) == len(donor_specs):
                    mlp_diag = compile_sublayer_functional_cholesky(
                        layer_mod=lyr_mod,
                        x_attn_pre_norm=x_stu_attn.float(),
                        student_attn_probs=None,
                        x_attn_seq_norm=None,
                        delta_attn_target=None,
                        donor_v_projected=None,
                        x_mlp_pre_norm=x_stu_mlp.float(),
                        delta_mlp_target=d_mlp_consensus.float(),
                        donor_gate_projected=proj_g_list,
                        donor_up_projected=proj_u_list,
                        ridge_rel_lam=0.05,
                        target_branch_std_ratio=0.25,
                    )
                    sub_diag.update(mlp_diag)

        # Propagate student hidden states through compiled layer l_i
        with torch.no_grad():
            new_h_list = []
            for h_p in cur_h_list:
                slen = h_p.shape[1]
                cos = model.rope_cos[:, :, :slen, :].to(dtype=h_p.dtype, device=device)
                sin = model.rope_sin[:, :, :slen, :].to(dtype=h_p.dtype, device=device)
                new_h_list.append(lyr_mod(h_p, cos, sin))
            cur_h_list = new_h_list

        layer_diags.append({"layer": l_i, **qk_diag, **sub_diag})

    compile_diag = {
        "mode": mode,
        "donors": [s["slug"] for s in donor_specs],
        "shared_words_gcca": len(shared_keys),
        "common_attn_passages": len(common_attn_passages),
        "gcca": gcca_diag,
        "layers": layer_diags,
    }
    return model, compile_diag


@torch.no_grad()
def evaluate_ppl_and_bpb(
    model: nn.Module,
    test_blocks: torch.Tensor,
    test_utf8_bytes: int,
    device: str,
    batch_size: int = 32,
) -> tuple[float, float]:
    model.eval()
    total_loss_sum = 0.0
    total_toks = 0
    use_amp = str(device).startswith("cuda")
    for start in range(0, test_blocks.shape[0], batch_size):
        batch = test_blocks[start : start + batch_size].to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch, labels=batch)
        else:
            out = model(batch, labels=batch)
        n_tok = int(batch.shape[0]) * max(int(batch.shape[1]) - 1, 1)
        total_loss_sum += float(out["loss"].item()) * n_tok
        total_toks += n_tok
    mean_loss = total_loss_sum / max(total_toks, 1)
    ppl = float(math.exp(min(mean_loss, 20.0)))
    target_tokens = int(test_blocks.shape[0]) * max(int(test_blocks.shape[1]) - 1, 1)
    bpb = (mean_loss * float(target_tokens)) / (float(max(test_utf8_bytes, 1)) * math.log(2.0))
    return ppl, float(bpb)


def train_vanilla_student(
    arm_name: str,
    seed: int,
    model: nn.Module,
    train_blocks: torch.Tensor,
    test_blocks: torch.Tensor,
    test_utf8_bytes: int,
    device: str,
    batch_size: int,
    max_steps: int | None,
    embed_warmup_scale: float = 1.0,
    embed_warmup_steps: int = 150,
    scratch_ref_ppl: float | None = None,
    val_blocks: torch.Tensor | None = None,
    val_utf8_bytes: int | None = None,
    full_val_checkpoints: bool = False,
    eval_test_at_step800: bool = False,
    compile_overhead_seconds: float = 0.0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(True)
    base_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_params == base_params, f"Frozen parameters detected: {trainable_params} != {base_params}"
    eval_blk = val_blocks if val_blocks is not None else test_blocks
    eval_bytes = val_utf8_bytes if val_utf8_bytes is not None else test_utf8_bytes
    ckpt_blk = eval_blk if full_val_checkpoints else eval_blk[: min(64, len(eval_blk))]
    cross_blk = eval_blk if full_val_checkpoints else eval_blk[: min(128, len(eval_blk))]

    step0_ind = measure_induction_head_score(model, vocab_size=model.config.vocab_size, device=device, n_seqs=32, half_len=32)
    step0_val_ppl, _ = evaluate_ppl_and_bpb(model, ckpt_blk, eval_bytes, device=device, batch_size=batch_size)

    # Separate tied embedding param when embed_warmup_scale < 1.0
    emb_id = id(model.tok_emb.weight)
    decay_p, nodecay_p, emb_p = [], [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if id(p) == emb_id:
            emb_p.append(p)
        elif p.ndim >= 2 and "norm" not in name.lower() and "bias" not in name.lower():
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    groups = [
        {"params": decay_p, "lr": 1.5e-3, "weight_decay": 0.05},
        {"params": nodecay_p, "lr": 1.5e-3, "weight_decay": 0.0},
        {"params": emb_p, "lr": 1.5e-3, "weight_decay": 0.05},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    loader = DataLoader(TensorDataset(train_blocks), batch_size=batch_size, shuffle=True, drop_last=False)
    total_steps = len(loader) if max_steps is None else min(len(loader), max_steps)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _base_lr_mult(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _emb_lr_mult(step_i: int) -> float:
        mult = _base_lr_mult(step_i)
        if embed_warmup_scale < 1.0 and step_i < embed_warmup_steps:
            return mult * float(embed_warmup_scale)
        return mult

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, [_base_lr_mult, _base_lr_mult, _emb_lr_mult])

    t0 = time.perf_counter()
    model.train()
    step = 0
    last_loss = 0.0
    ckpt_steps = (200, 400, 600, 800, 1000, 1200) if full_val_checkpoints else (100, 200, 400, 800)
    milestone_ppls: dict[str, float | None] = {f"step{st}_val_ppl": None for st in ckpt_steps}
    step800_full_test_ppl: float | None = None
    steps_to_beat_scratch = None
    use_amp = str(device).startswith("cuda")

    for (batch,) in loader:
        if step >= total_steps:
            break
        batch = batch.to(device)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(batch, labels=batch)["loss"]
        else:
            loss = model(batch, labels=batch)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        last_loss = float(loss.item())
        step += 1
        if step in ckpt_steps:
            mp, _ = evaluate_ppl_and_bpb(model, ckpt_blk, eval_bytes, device=device, batch_size=batch_size)
            milestone_ppls[f"step{step}_val_ppl"] = round(mp, 4)
            if scratch_ref_ppl is not None and steps_to_beat_scratch is None and full_val_checkpoints and mp < scratch_ref_ppl:
                steps_to_beat_scratch = step
            if step == 800 and eval_test_at_step800:
                tp800, _ = evaluate_ppl_and_bpb(model, test_blocks, test_utf8_bytes, device=device, batch_size=batch_size)
                step800_full_test_ppl = round(tp800, 4)
            model.train()
        if (not full_val_checkpoints) and scratch_ref_ppl is not None and steps_to_beat_scratch is None and step % 200 == 0:
            chk_ppl, _ = evaluate_ppl_and_bpb(model, cross_blk, eval_bytes, device=device, batch_size=batch_size)
            if chk_ppl < scratch_ref_ppl:
                steps_to_beat_scratch = step
            model.train()

    train_s = time.perf_counter() - t0
    final_val_ppl, final_val_bpb = evaluate_ppl_and_bpb(model, eval_blk, eval_bytes, device=device, batch_size=batch_size)
    final_ppl, final_bpb = evaluate_ppl_and_bpb(model, test_blocks, test_utf8_bytes, device=device, batch_size=batch_size)
    final_ind = measure_induction_head_score(model, vocab_size=model.config.vocab_size, device=device, n_seqs=32, half_len=32)

    del opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "seed": seed,
        "param_count": int(base_params),
        "trainable_param_count": int(trainable_params),
        "zero_wrapper_modules": True,
        "embed_warmup_scale": float(embed_warmup_scale),
        "steps_completed": step,
        "train_seconds": round(train_s, 2),
        "compile_overhead_seconds": round(float(compile_overhead_seconds), 2),
        "end_to_end_seconds": round(train_s + float(compile_overhead_seconds), 2),
        "final_train_loss": round(last_loss, 4),
        "step0_induction": step0_ind,
        "final_induction": final_ind,
        "step0_val_ppl": round(step0_val_ppl, 4),
        "full_val_checkpoints": bool(full_val_checkpoints),
        "step800_full_test_ppl": step800_full_test_ppl,
        **milestone_ppls,
        "val_perplexity": round(final_val_ppl, 4),
        "val_bpb": round(final_val_bpb, 5),
        "test_perplexity": round(final_ppl, 4),
        "test_bpb": round(final_bpb, 5),
        "steps_to_beat_scratch_val_ppl": steps_to_beat_scratch,
    }


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ppls = [r["test_perplexity"] for r in runs]
    bpbs = [r["test_bpb"] for r in runs]
    vppls = [r["val_perplexity"] for r in runs]
    s0_ind = [r["step0_induction"]["induction_gain"] for r in runs]
    return {
        "arm": runs[0]["arm"],
        "seeds": [r["seed"] for r in runs],
        "mean_val_ppl": round(statistics.mean(vppls), 4),
        "std_val_ppl": round(statistics.stdev(vppls) if len(vppls) > 1 else 0.0, 4),
        "mean_test_ppl": round(statistics.mean(ppls), 4),
        "std_test_ppl": round(statistics.stdev(ppls) if len(ppls) > 1 else 0.0, 4),
        "mean_test_bpb": round(statistics.mean(bpbs), 5),
        "std_test_bpb": round(statistics.stdev(bpbs) if len(bpbs) > 1 else 0.0, 5),
        "mean_step0_induction_gain": round(statistics.mean(s0_ind), 4),
        "mean_train_seconds": round(statistics.mean(r["train_seconds"] for r in runs), 2),
        "mean_end_to_end_seconds": round(statistics.mean(r["end_to_end_seconds"] for r in runs), 2),
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track A v3 gauge-free functional circuit compiler suite.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/foldbank_work"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-train-tokens", type=int, default=25_000_000)
    parser.add_argument("--qk-steps", type=int, default=120)
    parser.add_argument("--smoke-steps", type=int, default=None)
    parser.add_argument("--compile-seed", type=int, default=42, help="Seed for donor compilation template (default: 42)")
    parser.add_argument("--full-test-checkpoints", action="store_true", help="Evaluate step checkpoints on full test_blocks instead of 64/128-block subset")
    parser.add_argument("--ablate-stages", action="store_true", help="Reserved flag to run single-donor and Stage-1/Stage-2 ablations")
    parser.add_argument("--stop-at-step", type=int, default=None, help="Optional early stop step to measure wall-clock to parity")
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
            v, d_m, n_l, n_h, d_ff, sl = 128, 32, 2, 4, 64, 32
            tr = torch.randint(0, v, (8, sl))
            te = torch.randint(0, v, (4, sl))
            m0 = build_15m_v2_transformer(vocab_size=v, d_model=d_m, n_layers=n_l, n_heads=n_h, d_ff=d_ff, max_seq_len=sl)
            r0 = train_vanilla_student("scratch", 42, m0, tr, te, 256, "cpu", 4, 2)
            # Verify spectral floor + doc placebo helpers end-to-end
            mf = make_spectral_transplant_floor(m0, m0, seed=42)
            rf = train_vanilla_student("spectral_floor_m7", 42, mf, tr, te, 256, "cpu", 4, 2)
            freqs = torch.arange(1, v + 1, dtype=torch.float32)
            _pl = make_freq_binned_embedding_placebo(m0.tok_emb.weight.detach(), freqs, n_bins=8, seed=42)
            print(json.dumps({
                "dry_run_cpu": True,
                "version": "v3.1",
                "scratch_ppl": r0["test_perplexity"],
                "floor_ppl": rf["test_perplexity"],
                "param_count": r0["param_count"],
                "trainable_param_count": r0["trainable_param_count"],
                "step0_induction": r0["step0_induction"],
                "zero_wrapper_modules": True,
            }, indent=2))
            return 0

        from tokenizers import Tokenizer

        cache_dir = args.work_dir / "cache_v3"
        tok_path = cache_dir / "wikitext_bpe_8192.json"
        train_blocks, val_blocks, val_utf8_bytes, test_blocks, test_utf8_bytes, token_freqs, vocab_strings, align_passages, attn_passages = (
            prepare_wikitext_v3(tok_cache_path=tok_path, max_train_tokens=args.max_train_tokens)
        )
        student_tok = Tokenizer.from_file(str(tok_path))

        t_cache = time.perf_counter()
        donor_metas = [
            _extract_donor_cache_v3(spec, align_passages, attn_passages, vocab_strings, cache_dir, device)
            for spec in TRACK_A_V3_DONORS
        ]
        donor_cache_seconds = round(time.perf_counter() - t_cache, 2)

        def _timed_compile(tag: str, specs: Sequence[dict[str, str]], mode: str, cseed: int):
            tc0 = time.perf_counter()
            mod, dg = compile_student_v3(
                specs, cache_dir, student_tok, vocab_strings, token_freqs, align_passages, attn_passages,
                mode=mode, seed=cseed, device=device, qk_steps=args.qk_steps,
            )
            return mod, dg, round(time.perf_counter() - tc0, 2)

        t_compile_start = time.perf_counter()
        compile_secs_by_tpl: dict[str, float] = {}
        compile_diags: dict[str, Any] = {}
        no_smollm_specs = [d for d in TRACK_A_V3_DONORS if d["slug"] != "smollm2_360m"]
        single_donor_specs = [d for d in TRACK_A_V3_DONORS if d["slug"] == "qwen25_05b"]

        if args.ablate_stages:
            version_tag = "v3.2"
            out_path = args.out or (args.work_dir / "results" / "track_a_v3_2_receipts.json")
            print(f"[track_a_v3.2] Compiling ablation templates (compile_seed={args.compile_seed} + seed=43)...", flush=True)
            s12_mod, diag_s12, c_s12 = _timed_compile("stage12_rosetta_attn", TRACK_A_V3_DONORS, "stage12_only", args.compile_seed)
            s1_mod, diag_s1, c_s1 = _timed_compile("stage1_only", TRACK_A_V3_DONORS, "stage1_only", args.compile_seed)
            s2_mod, diag_s2, c_s2 = _timed_compile("stage2_only", TRACK_A_V3_DONORS, "stage2_only", args.compile_seed)
            placebo_mod, diag_pl, c_pl = _timed_compile("placebo_doc_shuffle", TRACK_A_V3_DONORS, "placebo_doc_shuffle", args.compile_seed)
            s12_nosm_mod, diag_s12_nosm, c_s12_nosm = _timed_compile("stage12_no_smollm", no_smollm_specs, "stage12_only", args.compile_seed)
            s12_single_mod, diag_s12_single, c_s12_single = _timed_compile("stage12_single_donor_qwen25", single_donor_specs, "stage12_only", args.compile_seed)
            s12_seed43_mod, diag_s12_43, c_s12_43 = _timed_compile("stage12_compile_seed43", TRACK_A_V3_DONORS, "stage12_only", 43)
            compile_secs_by_tpl = {
                "stage12_rosetta_attn": c_s12,
                "stage1_only": c_s1,
                "stage2_only": c_s2,
                "placebo_doc_shuffle": c_pl,
                "stage12_no_smollm": c_s12_nosm,
                "stage12_single_donor_qwen25": c_s12_single,
                "stage12_compile_seed43": c_s12_43,
            }
            compile_diags = {
                "stage12_rosetta_attn": diag_s12,
                "stage1_only": diag_s1,
                "stage2_only": diag_s2,
                "placebo_doc_shuffle": diag_pl,
                "stage12_no_smollm": diag_s12_nosm,
                "stage12_single_donor_qwen25": diag_s12_single,
                "stage12_compile_seed43": diag_s12_43,
            }
            real_gate_mod = s12_mod
        else:
            version_tag = "v3.1"
            out_path = args.out or (args.work_dir / "results" / "track_a_v3_1_receipts.json")
            print(f"[track_a_v3] Compiling Stage 1+2+3 templates (compile_seed={args.compile_seed})...", flush=True)
            real_full_mod, diag_full, c_full = _timed_compile("real_full", TRACK_A_V3_DONORS, "real_full", args.compile_seed)
            s12_mod, diag_s12, c_s12 = _timed_compile("stage12_only", TRACK_A_V3_DONORS, "stage12_only", args.compile_seed)
            placebo_mod, diag_pl, c_pl = _timed_compile("placebo_doc_shuffle", TRACK_A_V3_DONORS, "placebo_doc_shuffle", args.compile_seed)
            no_smollm_mod, diag_nosm, c_nosm = _timed_compile("real_no_smollm", no_smollm_specs, "real_full", args.compile_seed)
            compile_secs_by_tpl = {
                "real_full": c_full,
                "stage12_only": c_s12,
                "placebo_doc_shuffle": c_pl,
                "real_no_smollm": c_nosm,
            }
            compile_diags = {
                "real_full": diag_full,
                "stage12_only": diag_s12,
                "placebo_doc_shuffle": diag_pl,
                "real_no_smollm": diag_nosm,
            }
            real_gate_mod = real_full_mod

        compile_seconds = round(time.perf_counter() - t_compile_start, 2)

        # Print diagnostic induction score right after compile (explicitly not an enforced kill gate)
        g_real = measure_induction_head_score(real_gate_mod, VOCAB_SIZE, device=device, n_seqs=64, half_len=48)
        g_pl = measure_induction_head_score(placebo_mod, VOCAB_SIZE, device=device, n_seqs=64, half_len=48)
        print(
            f"[track_a_{version_tag}] INDUCTION DIAGNOSTIC (not enforced): real={g_real['induction_gain']:.4f} "
            f"vs doc_shuffle_placebo={g_pl['induction_gain']:.4f}",
            flush=True,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        summaries: list[dict[str, Any]] = []

        def _flush_receipt(status: str) -> dict[str, Any]:
            wall_s = time.perf_counter() - t_all
            pld = {
                "version": version_tag,
                "status": status,
                "gpu_profile": gpu_prof,
                "wall_clock_seconds": round(wall_s, 2),
                "donor_cache_seconds": donor_cache_seconds,
                "compile_seconds": compile_seconds,
                "compile_seconds_by_template": compile_secs_by_tpl,
                "compile_seed": int(args.compile_seed),
                "full_val_checkpoints": bool(args.full_test_checkpoints or args.ablate_stages),
                "stop_at_step_arm": int(args.stop_at_step or 800) if args.ablate_stages else args.stop_at_step,
                "estimated_cus_billed": round((wall_s / 3600.0) * gpu_prof["estimated_cu_per_hr"], 4),
                "vocab_size": VOCAB_SIZE,
                "seq_len": SEQ_LEN,
                "max_train_tokens": args.max_train_tokens,
                "val_blocks_count": int(val_blocks.shape[0]),
                "test_blocks_count": int(test_blocks.shape[0]),
                "early_induction_gate": {
                    "status": "diagnostic_only_not_enforced",
                    "note": "Step-0 induction gain is logged as a diagnostic only; training proceeds regardless of threshold.",
                    "real": g_real,
                    "placebo_doc_shuffle": g_pl,
                },
                "donor_metas": donor_metas,
                "compile_diags": compile_diags,
                "summaries": summaries,
            }
            out_path.write_text(json.dumps(pld, indent=2) + "\n", encoding="utf-8")
            return pld

        use_full_val = bool(args.full_test_checkpoints or args.ablate_stages)

        # Run scratch first so we can measure steps_to_beat_scratch_val_ppl on compiled arms
        scratch_runs: list[dict[str, Any]] = []
        for s in args.seeds:
            torch.manual_seed(s)
            m = build_15m_v2_transformer(
                vocab_size=VOCAB_SIZE, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, d_ff=D_FF, max_seq_len=SEQ_LEN
            ).to(device)
            r = train_vanilla_student(
                "scratch", s, m, train_blocks, test_blocks, test_utf8_bytes, device, args.batch_size,
                args.smoke_steps, embed_warmup_scale=1.0, val_blocks=val_blocks, val_utf8_bytes=val_utf8_bytes,
                full_val_checkpoints=use_full_val, eval_test_at_step800=args.ablate_stages, compile_overhead_seconds=0.0,
            )
            print(f"[track_a_{version_tag}] Done scratch s={s}: val={r['val_perplexity']:.4f} test={r['test_perplexity']:.4f} bpb={r['test_bpb']:.5f} ({r['train_seconds']}s)", flush=True)
            scratch_runs.append(r)
        summaries.append(_aggregate(scratch_runs))
        scratch_mean_val_ppl = summaries[0]["mean_val_ppl"]
        _flush_receipt("in_progress")

        if args.ablate_stages:
            stop_n = int(args.stop_at_step or 800)
            compiled_arms: list[tuple[str, Any, float, int | None]] = [
                ("compiled_placebo_doc_shuffle", placebo_mod, c_pl, args.smoke_steps),
                ("compiled_stage1_only", s1_mod, c_s1, args.smoke_steps),
                ("compiled_stage2_only", s2_mod, c_s2, args.smoke_steps),
                ("compiled_stage12_rosetta_attn", s12_mod, c_s12, args.smoke_steps),
                ("compiled_stage12_no_smollm", s12_nosm_mod, c_s12_nosm, args.smoke_steps),
                ("compiled_stage12_single_donor_qwen25", s12_single_mod, c_s12_single, args.smoke_steps),
                ("compiled_stage12_compile_seed43", s12_seed43_mod, c_s12_43, args.smoke_steps),
                (f"compiled_stage12_stop{stop_n}", s12_mod, c_s12, stop_n if args.smoke_steps is None else args.smoke_steps),
            ]
        else:
            compiled_arms = [
                ("spectral_floor_m7", "spectral", 0.0, args.smoke_steps),
                ("compiled_placebo_doc_shuffle", placebo_mod, c_pl, args.smoke_steps),
                ("compiled_stage12_rosetta_attn", s12_mod, c_s12, args.smoke_steps),
                ("compiled_real_full", real_full_mod, c_full, args.smoke_steps),
                ("compiled_real_no_smollm", no_smollm_mod, c_nosm, args.smoke_steps),
            ]

        for arm_name, template, c_sec, max_st in compiled_arms:
            runs = []
            for s in args.seeds:
                if template == "spectral":
                    m = make_spectral_transplant_floor(real_full_mod, real_full_mod, seed=s).to(device)
                else:
                    m = copy.deepcopy(template).to(device)
                r = train_vanilla_student(
                    arm_name, s, m, train_blocks, test_blocks, test_utf8_bytes, device, args.batch_size,
                    max_st, embed_warmup_scale=1.0, embed_warmup_steps=150, scratch_ref_ppl=scratch_mean_val_ppl,
                    val_blocks=val_blocks, val_utf8_bytes=val_utf8_bytes,
                    full_val_checkpoints=use_full_val, eval_test_at_step800=args.ablate_stages,
                    compile_overhead_seconds=c_sec,
                )
                print(
                    f"[track_a_{version_tag}] Done {arm_name} s={s}: val={r['val_perplexity']:.4f} test={r['test_perplexity']:.4f} "
                    f"bpb={r['test_bpb']:.5f} step800_test={r['step800_full_test_ppl']} "
                    f"ind0={r['step0_induction']['induction_gain']:.3f} ({r['train_seconds']}s + {c_sec:.1f}s compile)",
                    flush=True,
                )
                runs.append(r)
            summaries.append(_aggregate(runs))
            _flush_receipt("in_progress")

        payload = _flush_receipt("smoke_ok" if args.smoke_steps else "verified_gpu_run")
        tag_u = "V3_2" if args.ablate_stages else "V3_1"
        print(f"=== TRACK_A_{tag_u}_RECEIPT_JSON_START ===", flush=True)
        print(json.dumps(payload), flush=True)
        print(f"=== TRACK_A_{tag_u}_RECEIPT_JSON_END ===", flush=True)
        return 0
    finally:
        if not args.dry_run_cpu and not args.no_unassign:
            colab_utils.unassign_colab_runtime("track_a_v3 finished")


if __name__ == "__main__":
    raise SystemExit(main())
