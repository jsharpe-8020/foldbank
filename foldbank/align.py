"""Cross-tokenizer word-ending hidden-state alignment via Orthogonal Procrustes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

_WORD_RE = re.compile(r"\S+")


def word_ending_token_indices(
    text: str,
    tokenizer: Any,
    max_length: int = 512,
) -> tuple[list[int], list[tuple[int, str, int]]]:
    """Return token IDs and `(word_idx, word_str, tok_idx)` at each whitespace word's final token.

    Uses `return_offsets_mapping=True` when supported by fast Hugging Face tokenizers, and falls
    back cleanly to incremental prefix encoding for slow or custom tokenizers.
    """
    words = [(i, m.group(0), m.start(), m.end()) for i, m in enumerate(_WORD_RE.finditer(text))]
    if not words:
        return [], []

    enc = None
    try:
        enc = tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )
    except (TypeError, NotImplementedError, ValueError):
        enc = None

    if enc is not None and "offset_mapping" in enc and enc["offset_mapping"]:
        input_ids = list(enc["input_ids"])
        offsets = list(enc["offset_mapping"])
        word_ends: list[tuple[int, str, int]] = []
        for w_idx, w_str, w_start, w_end in words:
            best_tok = -1
            best_end = -1
            for t_idx, (t_start, t_end) in enumerate(offsets):
                if t_start == t_end:
                    continue
                if t_end > w_start and t_start < w_end:
                    best_tok = t_idx
                    best_end = max(best_end, int(t_end))
            if best_tok >= 0 and best_end >= w_end:
                word_ends.append((w_idx, w_str, best_tok))
        return input_ids, word_ends

    # Fallback for tokenizers without offset_mapping: encode prefixes up to each word end.
    full_ids = list(tokenizer.encode(text, add_special_tokens=False))[:max_length]
    word_ends = []
    for w_idx, w_str, _w_start, w_end in words:
        prefix_ids = list(tokenizer.encode(text[:w_end], add_special_tokens=False))
        if not prefix_ids or len(prefix_ids) > len(full_ids):
            break
        tok_idx = len(prefix_ids) - 1
        word_ends.append((w_idx, w_str, tok_idx))
    return full_ids, word_ends


def align_hidden_states_procrustes(
    h_anchor: torch.Tensor,
    h_donor: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve rectangular Orthogonal Procrustes `R_m = U V^T` from `C = H_A^T H_m = U S V^T`.

    Args:
        h_anchor: Tensor `[T, d_A]` of anchor final-norm hidden vectors.
        h_donor: Tensor `[T, d_m]` of donor final-norm hidden vectors at matching words.

    Returns:
        `(R_m, diagnostics)` where `R_m` has shape `[d_A, d_m]` in `float64` such that
        `h_donor @ R_m.T` aligns into the anchor residual space `[T, d_A]`.
    """
    if h_anchor.ndim != 2 or h_donor.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got {h_anchor.shape} and {h_donor.shape}")
    if h_anchor.shape[0] != h_donor.shape[0] or h_anchor.shape[0] < 2:
        raise ValueError(f"Row mismatch or too few samples: {h_anchor.shape[0]} vs {h_donor.shape[0]}")

    ha = h_anchor.to(dtype=torch.float64)
    hm = h_donor.to(dtype=torch.float64)

    ha_c = ha - ha.mean(dim=0, keepdim=True)
    hm_c = hm - hm.mean(dim=0, keepdim=True)

    ha_rms = ha_c.pow(2).mean().sqrt().clamp_min(1e-12)
    hm_rms = hm_c.pow(2).mean().sqrt().clamp_min(1e-12)
    ha_n = ha_c / ha_rms
    hm_n = hm_c / hm_rms

    cov = ha_n.T @ hm_n  # [d_A, d_m]
    u, _s, vh = torch.linalg.svd(cov, full_matrices=False)
    r_m = u @ vh  # [d_A, d_m]

    projected = hm_n @ r_m.T
    r_dim = min(ha.shape[1], hm.shape[1])
    cos_before = F.cosine_similarity(ha_n[:, :r_dim], hm_n[:, :r_dim], dim=-1).mean().item()
    cos_after = F.cosine_similarity(ha_n, projected, dim=-1).mean().item()

    denom = ha_n.pow(2).sum().clamp_min(1e-12)
    # Optimal scalar gain on normalized states for explained-variance summary
    gain = (ha_n * projected).sum() / projected.pow(2).sum().clamp_min(1e-12)
    residual = (ha_n - gain * projected).pow(2).sum()
    explained_var = float((1.0 - residual / denom).item())

    if r_m.shape[0] <= r_m.shape[1]:
        gram = r_m @ r_m.T
    else:
        gram = r_m.T @ r_m
    eye = torch.eye(gram.shape[0], dtype=torch.float64, device=gram.device)
    ortho_err = float(torch.linalg.norm(gram - eye).item())

    diagnostics = {
        "aligned_words": float(ha.shape[0]),
        "d_anchor": float(ha.shape[1]),
        "d_donor": float(hm.shape[1]),
        "mean_cosine_before_trunc": float(cos_before),
        "mean_cosine_after": float(cos_after),
        "explained_variance": explained_var,
        "orthogonality_error": ortho_err,
    }
    return r_m, diagnostics


@torch.no_grad()
def collect_word_ending_states(
    model: Any,
    tokenizer: Any,
    paragraphs: Sequence[str],
    device: torch.device | str = "cpu",
    max_length: int = 512,
    layer_index: int = -1,
) -> dict[tuple[int, int, str], torch.Tensor]:
    """Run paragraphs one-by-one and capture final-norm hidden vectors keyed by `(p_idx, w_idx, word)`."""
    model.eval()
    collected: dict[tuple[int, int, str], torch.Tensor] = {}
    for p_idx, text in enumerate(paragraphs):
        input_ids, word_ends = word_ending_token_indices(text, tokenizer, max_length=max_length)
        if not input_ids or not word_ends:
            continue
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
        out = model(input_ids=ids_t, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[layer_index][0].detach().to(device="cpu", dtype=torch.float64)
        for w_idx, w_str, tok_idx in word_ends:
            if 0 <= tok_idx < hs.shape[0]:
                collected[(p_idx, w_idx, w_str)] = hs[tok_idx]
    return collected


def extract_and_align_donor(
    anchor_states: dict[tuple[int, int, str], torch.Tensor],
    donor_model: Any,
    donor_tokenizer: Any,
    paragraphs: Sequence[str],
    device: torch.device | str = "cpu",
    max_length: int = 512,
    donor_id: str = "donor",
    hf_revision: str = "",
    license_name: str = "",
    receipt_path: Path | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Collect donor word-ending states, pair with anchor states, and solve Procrustes `R_m`."""
    donor_states = collect_word_ending_states(
        donor_model, donor_tokenizer, paragraphs, device=device, max_length=max_length
    )
    shared_keys = sorted(set(anchor_states.keys()) & set(donor_states.keys()))
    if len(shared_keys) < 2:
        raise RuntimeError(f"Insufficient shared aligned words for {donor_id}: {len(shared_keys)}")

    h_a = torch.stack([anchor_states[k] for k in shared_keys], dim=0)
    h_m = torch.stack([donor_states[k] for k in shared_keys], dim=0)
    r_m, diag = align_hidden_states_procrustes(h_a, h_m)

    receipt: dict[str, Any] = {
        "donor_id": donor_id,
        "hf_revision": hf_revision,
        "license": license_name,
        "paragraphs_total": len(paragraphs),
        "anchor_words": len(anchor_states),
        "donor_words": len(donor_states),
        "shared_aligned_words": len(shared_keys),
        **diag,
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return r_m, receipt
