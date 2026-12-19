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
    prepend_sink_newline: bool = False,
) -> tuple[list[int], list[tuple[int, str, int]]]:
    """Return token IDs and `(word_idx, word_str, tok_idx)` at each whitespace word's final token.

    Uses `return_offsets_mapping=True` when supported by fast Hugging Face tokenizers, and falls
    back cleanly to incremental prefix encoding for slow or custom tokenizers. When
    `prepend_sink_newline=True`, prepends `\"\\n\"` so models without an automatic BOS token park
    their position-0 attention sink on the newline instead of the first content word.
    """
    words = [(i, m.group(0), m.start(), m.end()) for i, m in enumerate(_WORD_RE.finditer(text))]
    if not words:
        return [], []

    enc_text = f"\n{text}" if prepend_sink_newline else text
    shift = 1 if prepend_sink_newline else 0

    enc = None
    try:
        enc = tokenizer(
            enc_text,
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
            s_adj = w_start + shift
            e_adj = w_end + shift
            best_tok = -1
            best_end = -1
            for t_idx, (t_start, t_end) in enumerate(offsets):
                if t_start == t_end:
                    continue
                if t_end > s_adj and t_start < e_adj:
                    best_tok = t_idx
                    best_end = max(best_end, int(t_end))
            if best_tok >= 0 and best_end >= e_adj:
                word_ends.append((w_idx, w_str, best_tok))
        return input_ids, word_ends

    # Fallback for tokenizers without offset_mapping: encode prefixes up to each word end.
    full_ids = list(tokenizer.encode(enc_text, add_special_tokens=False))[:max_length]
    word_ends = []
    for w_idx, w_str, _w_start, w_end in words:
        prefix_ids = list(tokenizer.encode(enc_text[: w_end + shift], add_special_tokens=False))
        if not prefix_ids or len(prefix_ids) > len(full_ids):
            break
        tok_idx = len(prefix_ids) - 1
        word_ends.append((w_idx, w_str, tok_idx))
    return full_ids, word_ends


def _participation_ratio(svals: torch.Tensor) -> float:
    s2 = svals.pow(2)
    num = s2.sum().pow(2)
    den = s2.pow(2).sum().clamp_min(1e-12)
    return float((num / den).item())


def _linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x_c = x - x.mean(dim=0, keepdim=True)
    y_c = y - y.mean(dim=0, keepdim=True)
    cross = torch.linalg.norm(x_c.T @ y_c).pow(2)
    nx = torch.linalg.norm(x_c.T @ x_c).clamp_min(1e-12)
    ny = torch.linalg.norm(y_c.T @ y_c).clamp_min(1e-12)
    return float((cross / (nx * ny)).item())


def align_hidden_states_procrustes(
    h_anchor: torch.Tensor,
    h_donor: torch.Tensor,
    whiten_alpha: float = 0.0,
    whiten_gamma: float = 1e-2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve rectangular Orthogonal Procrustes `R_m = U V^T` from (optionally whitened) `H_A^T H_m`.

    Args:
        h_anchor: Tensor `[T, d_A]` of anchor final-norm hidden vectors.
        h_donor: Tensor `[T, d_m]` of donor final-norm hidden vectors at matching words.
        whiten_alpha: Spectral whitening exponent in `[0, 1]` (0.0 = standard Procrustes,
            0.5 = damped whitening suppressing attention-sink outlier axes per Plato's Imprint).
        whiten_gamma: Scale-invariant Tikhonov damping multiplier (`gamma * mean(sigma^2)`).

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

    _, sa, vha = torch.linalg.svd(ha_n, full_matrices=False)
    _, sm, vhm = torch.linalg.svd(hm_n, full_matrices=False)
    pr_anchor = _participation_ratio(sa)
    pr_donor = _participation_ratio(sm)
    cka_raw = _linear_cka(ha_n, hm_n)

    if whiten_alpha > 0.0:
        ga = float(whiten_gamma) * sa.pow(2).mean().clamp_min(1e-12)
        gm = float(whiten_gamma) * sm.pow(2).mean().clamp_min(1e-12)
        wa = (sa.pow(2) + ga).pow(-0.5 * float(whiten_alpha))
        wm = (sm.pow(2) + gm).pow(-0.5 * float(whiten_alpha))
        ha_w = ((ha_n @ vha.T) * wa.unsqueeze(0)) @ vha
        hm_w = ((hm_n @ vhm.T) * wm.unsqueeze(0)) @ vhm
    else:
        ha_w = ha_n
        hm_w = hm_n

    cov = ha_w.T @ hm_w  # [d_A, d_m]
    u, _s, vh = torch.linalg.svd(cov, full_matrices=False)
    r_m = u @ vh  # [d_A, d_m]

    projected = hm_n @ r_m.T
    projected_w = hm_w @ r_m.T
    r_dim = min(ha.shape[1], hm.shape[1])
    cos_before = F.cosine_similarity(ha_n[:, :r_dim], hm_n[:, :r_dim], dim=-1).mean().item()
    cos_after = F.cosine_similarity(ha_n, projected, dim=-1).mean().item()
    cos_after_w = F.cosine_similarity(ha_w, projected_w, dim=-1).mean().item()
    cka_whitened = _linear_cka(ha_w, projected_w)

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
        "whiten_alpha": float(whiten_alpha),
        "pr_anchor": pr_anchor,
        "pr_donor": pr_donor,
        "cka_after": cka_raw,
        "cka_after_whitened": cka_whitened,
        "mean_cosine_before_trunc": float(cos_before),
        "mean_cosine_after": float(cos_after),
        "mean_cosine_after_whitened": float(cos_after_w),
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
    prepend_sink_newline: bool = False,
) -> dict[tuple[int, int, str], torch.Tensor]:
    """Run paragraphs one-by-one and capture final-norm hidden vectors keyed by `(p_idx, w_idx, word)`."""
    model.eval()
    collected: dict[tuple[int, int, str], torch.Tensor] = {}
    for p_idx, text in enumerate(paragraphs):
        input_ids, word_ends = word_ending_token_indices(
            text, tokenizer, max_length=max_length, prepend_sink_newline=prepend_sink_newline
        )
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
    prepend_sink_newline: bool = False,
    whiten_alpha: float = 0.0,
    whiten_gamma: float = 1e-2,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Collect donor word-ending states, pair with anchor states, and solve Procrustes `R_m`."""
    donor_states = collect_word_ending_states(
        donor_model,
        donor_tokenizer,
        paragraphs,
        device=device,
        max_length=max_length,
        prepend_sink_newline=prepend_sink_newline,
    )
    shared_keys = sorted(set(anchor_states.keys()) & set(donor_states.keys()))
    if len(shared_keys) < 2:
        raise RuntimeError(f"Insufficient shared aligned words for {donor_id}: {len(shared_keys)}")

    h_a = torch.stack([anchor_states[k] for k in shared_keys], dim=0)
    h_m = torch.stack([donor_states[k] for k in shared_keys], dim=0)
    r_m, diag = align_hidden_states_procrustes(
        h_a, h_m, whiten_alpha=whiten_alpha, whiten_gamma=whiten_gamma
    )

    receipt: dict[str, Any] = {
        "donor_id": donor_id,
        "hf_revision": hf_revision,
        "license": license_name,
        "prepend_sink_newline": prepend_sink_newline,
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
