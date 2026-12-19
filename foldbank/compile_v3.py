"""FoldBank v3: Gauge-free cross-family functional circuit compiler.

Implements zero-wrapper, zero-inference-overhead compilation primitives:
  1. MAXVAR-GCCA consensus residual frame across M heterogeneous donors (no single anchor).
  2. Cross-tokenizer Lexical Rosetta tied embedding ABI + frequency-binned placebo.
  3. Gauge-free word-grid attention pattern extraction, max-min JSD head selection,
     document-mismatched placebo, and bottom-up student Q/K KL compilation.
  4. RMSNorm-folded oblique ridge transport + balanced intact neuron/head selection
     + exact float64 Cholesky ridge synthesis for W_o* and W_down*.
  5. M7 spectral-transplant floor (exact singular values, Haar-random singular vectors).
  6. Repeated-sequence induction-head early kill-gate scorer.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldbank.align import _linear_cka, word_ending_token_indices
from foldbank.model_15m import _apply_rope


def _center_and_rms(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = mat.to(dtype=torch.float64)
    mean = x.mean(dim=0, keepdim=True)
    xc = x - mean
    rms = xc.pow(2).mean().sqrt().clamp_min(1e-12)
    return xc / rms, mean, rms


def _solve_ridge(
    x: torch.Tensor,
    y: torch.Tensor,
    rel_lam: float = 0.01,
) -> torch.Tensor:
    """Solve `min_W ||X W - Y||_F^2 + lam ||W||_F^2` in float64 using Cholesky (dual when d > T)."""
    x64 = x.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    n, d = x64.shape
    if n >= d:
        gram = x64.T @ x64
        scale = gram.diag().mean().clamp_min(1e-12)
        lam = float(rel_lam) * scale
        a = gram + lam * torch.eye(d, dtype=torch.float64, device=x64.device)
        rhs = x64.T @ y64
        try:
            chol = torch.linalg.cholesky(a)
            return torch.cholesky_solve(rhs, chol)
        except RuntimeError:
            a = a + (1e-6 * scale) * torch.eye(d, dtype=torch.float64, device=x64.device)
            return torch.linalg.solve(a, rhs)
    # Dual / Woodbury form when d > n: W = X^T (X X^T + lam I)^{-1} Y
    k = x64 @ x64.T
    scale = k.diag().mean().clamp_min(1e-12)
    lam = float(rel_lam) * scale
    a = k + lam * torch.eye(n, dtype=torch.float64, device=x64.device)
    try:
        chol = torch.linalg.cholesky(a)
        alpha = torch.cholesky_solve(y64, chol)
    except RuntimeError:
        a = a + (1e-6 * scale) * torch.eye(n, dtype=torch.float64, device=x64.device)
        alpha = torch.linalg.solve(a, y64)
    return x64.T @ alpha


def _haar_orthogonal(rows: int, cols: int, generator: torch.Generator, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    g = torch.randn((rows, cols), generator=generator, dtype=torch.float64)
    if rows >= cols:
        q, r = torch.linalg.qr(g, mode="reduced")
        signs = torch.sign(torch.diag(r))
        signs[signs == 0] = 1.0
        return (q * signs.unsqueeze(0)).to(dtype=dtype)
    q, r = torch.linalg.qr(g.T, mode="reduced")
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs.unsqueeze(0)).T.to(dtype=dtype)


def solve_maxvar_gcca(
    donor_state_list: Sequence[torch.Tensor],
    target_dim: int,
    whiten_gamma: float = 0.05,
    max_donor_rank: int = 512,
    ridge_rel_lam: float = 0.01,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, Any]]:
    """Compute multi-donor MAXVAR-GCCA consensus frame `G` (`G^T G = T I`) and ridge maps `P_m`.

    No single donor serves as the anchor. Damped whitening prevents amplifying noise eigenmodes.
    """
    if not donor_state_list:
        raise ValueError("donor_state_list must be non-empty")
    t_count = int(donor_state_list[0].shape[0])
    if t_count <= target_dim:
        raise ValueError(f"Need T > target_dim ({t_count} <= {target_dim})")

    normed_states: list[torch.Tensor] = []
    q_blocks: list[torch.Tensor] = []
    for idx, h in enumerate(donor_state_list):
        if h.ndim != 2 or h.shape[0] != t_count:
            raise ValueError(f"Donor {idx} shape mismatch: expected [{t_count}, d_m], got {tuple(h.shape)}")
        h_n, _mu, _rms = _center_and_rms(h)
        normed_states.append(h_n)
        u, s, _vh = torch.linalg.svd(h_n, full_matrices=False)
        r_m = min(int(s.shape[0]), int(max_donor_rank))
        u_r = u[:, :r_m]
        s_r = s[:r_m]
        s2 = s_r.pow(2)
        gamma_m = float(whiten_gamma) * s2.mean().clamp_min(1e-12)
        weights = s_r / torch.sqrt(s2 + gamma_m)
        q_blocks.append(u_r * weights.unsqueeze(0))

    q_cat = torch.cat(q_blocks, dim=1)
    u_g, s_g, _vh_g = torch.linalg.svd(q_cat, full_matrices=False)
    d_a = int(target_dim)
    g_frame = math.sqrt(float(t_count)) * u_g[:, :d_a]

    proj_list: list[torch.Tensor] = []
    ev_list: list[float] = []
    mapped_list: list[torch.Tensor] = []
    g_norm_sq = g_frame.pow(2).sum().clamp_min(1e-12)
    for h_n in normed_states:
        p_m = _solve_ridge(h_n, g_frame, rel_lam=ridge_rel_lam)
        g_hat = h_n @ p_m
        ev = float(1.0 - (g_frame - g_hat).pow(2).sum().item() / g_norm_sq.item())
        proj_list.append(p_m)
        ev_list.append(round(ev, 5))
        mapped_list.append(g_hat)

    cka_vals: list[float] = []
    for i in range(len(mapped_list)):
        for j in range(i + 1, len(mapped_list)):
            cka_vals.append(_linear_cka(mapped_list[i], mapped_list[j]))

    orth_err = float(
        torch.linalg.norm(
            (g_frame.T @ g_frame) / float(t_count) - torch.eye(d_a, dtype=torch.float64, device=g_frame.device)
        ).item()
    )
    diag: dict[str, Any] = {
        "num_donors": len(donor_state_list),
        "samples": t_count,
        "target_dim": d_a,
        "whiten_gamma": float(whiten_gamma),
        "mean_explained_var": round(sum(ev_list) / len(ev_list), 5),
        "per_donor_explained_var": ev_list,
        "mean_pairwise_cka_in_G": round(sum(cka_vals) / len(cka_vals), 5) if cka_vals else 1.0,
        "top_singular_values": [round(float(v), 4) for v in s_g[: min(8, s_g.shape[0])]],
        "orthogonality_error": orth_err,
    }
    return g_frame, proj_list, diag


def compile_lexical_rosetta_embeddings(
    vocab_strings: Sequence[str],
    donor_vocab_states: Sequence[torch.Tensor],
    proj_list: Sequence[torch.Tensor],
    donor_means: Sequence[torch.Tensor] | None = None,
    donor_rms: Sequence[float | torch.Tensor] | None = None,
    target_std: float = 0.02,
    valid_masks: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Project donor token-level states `[V, d_m]` into MAXVAR-GCCA frame `G` and average across families."""
    v_count = len(vocab_strings)
    if v_count == 0 or not donor_vocab_states:
        raise ValueError("Need non-empty vocab_strings and donor_vocab_states")
    d_a = int(proj_list[0].shape[1])
    accum = torch.zeros((v_count, d_a), dtype=torch.float64)
    counts = torch.zeros((v_count, 1), dtype=torch.float64)

    for m_idx, (states, p_m) in enumerate(zip(donor_vocab_states, proj_list)):
        if states.shape[0] != v_count:
            raise ValueError(f"Donor {m_idx} vocab rows {states.shape[0]} != {v_count}")
        st = states.to(dtype=torch.float64, device="cpu")
        if donor_means is not None and donor_rms is not None:
            mu = donor_means[m_idx].to(dtype=torch.float64, device="cpu").view(1, -1)
            rms = float(donor_rms[m_idx].item() if isinstance(donor_rms[m_idx], torch.Tensor) else donor_rms[m_idx])
            st_n = (st - mu) / max(rms, 1e-12)
        else:
            st_n, _mu, _rms = _center_and_rms(st)
        mapped = st_n @ p_m.to(dtype=torch.float64, device="cpu")
        norms = torch.linalg.norm(mapped, dim=-1, keepdim=True)
        good = (norms.squeeze(-1) > 1e-10)
        if valid_masks is not None:
            good = good & valid_masks[m_idx].to(dtype=torch.bool, device="cpu")
        unit = mapped / norms.clamp_min(1e-12)
        accum[good] += unit[good]
        counts[good] += 1.0

    avg = torch.where(counts > 0, accum / counts.clamp_min(1.0), torch.zeros_like(accum))
    avg = avg - avg.mean(dim=0, keepdim=True)
    cur_std = avg.std().clamp_min(1e-12)
    return (avg * (float(target_std) / cur_std)).to(dtype=torch.float32)


def make_freq_binned_embedding_placebo(
    emb: torch.Tensor,
    token_freqs: torch.Tensor,
    n_bins: int = 32,
    seed: int = 42,
) -> torch.Tensor:
    """Permute embedding rows ONLY inside equal-size token-frequency quantile bins.

    Preserves the exact singular spectrum, exact row-norm distribution, and frequency-norm coupling
    while destroying token-to-meaning correspondence.
    """
    if emb.ndim != 2 or token_freqs.ndim != 1 or emb.shape[0] != token_freqs.shape[0]:
        raise ValueError(f"Shape mismatch: emb={tuple(emb.shape)}, freqs={tuple(token_freqs.shape)}")
    v = emb.shape[0]
    n_bins_eff = max(1, min(int(n_bins), v))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sorted_idx = torch.argsort(token_freqs.to(device="cpu", dtype=torch.float64), stable=True)
    perm = torch.arange(v, dtype=torch.long)
    edges = torch.linspace(0, v, n_bins_eff + 1).round().to(torch.long).tolist()
    for b in range(n_bins_eff):
        s, e = edges[b], edges[b + 1]
        if e - s <= 1:
            continue
        bucket = sorted_idx[s:e]
        order = torch.randperm(e - s, generator=gen)
        perm[bucket] = bucket[order]
    return emb[perm.to(emb.device)].clone()


def _causal_renorm(mat: torch.Tensor) -> torch.Tensor:
    """Mask strictly upper-triangular entries on `[..., W, W]` and renormalize rows safely."""
    w = mat.shape[-1]
    mask = torch.tril(torch.ones((w, w), dtype=torch.bool, device=mat.device))
    out = mat.masked_fill(~mask, 0.0).clamp_min(0.0)
    row_sum = out.sum(dim=-1, keepdim=True)
    fallback = torch.eye(w, dtype=out.dtype, device=out.device).expand_as(out)
    out = torch.where(row_sum > 1e-12, out / row_sum.clamp_min(1e-12), fallback)
    return out


@torch.no_grad()
def extract_word_attention_maps(
    model: Any,
    tokenizer: Any,
    passages: Sequence[str],
    word_index_lists: Sequence[list[int]] | None = None,
    device: str | torch.device = "cpu",
    max_length: int = 160,
    target_depths: Sequence[int] | None = None,
    prepend_sink_newline: bool = True,
) -> tuple[dict[int, list[torch.Tensor]], list[list[int]]]:
    """Extract causal word-grid `[H_m, W_p, W_p]` attention distributions for each layer/passage.

    Note: load Hugging Face models with `attn_implementation='eager'` so `output_attentions=True`
    returns full attention probability matrices.
    """
    model.eval()
    extracted: dict[int, list[torch.Tensor]] = {}
    used_tok_indices: list[list[int]] = []

    for p_idx, text in enumerate(passages):
        input_ids, word_ends = word_ending_token_indices(
            text, tokenizer, max_length=max_length, prepend_sink_newline=prepend_sink_newline
        )
        if not input_ids or len(word_ends) < 4:
            used_tok_indices.append([])
            continue
        if word_index_lists is not None:
            wanted = set(word_index_lists[p_idx])
            tok_idx = [t_i for w_i, _w_s, t_i in word_ends if w_i in wanted and t_i < len(input_ids)]
        else:
            tok_idx = [t_i for _w_i, _w_s, t_i in word_ends if t_i < len(input_ids)]
        used_tok_indices.append(tok_idx)
        if len(tok_idx) < 4:
            continue

        ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
        out = model(input_ids=ids_t, output_attentions=True, use_cache=False)
        attns = getattr(out, "attentions", None)
        if attns is None:
            raise RuntimeError("Model did not return attentions (ensure attn_implementation='eager')")
        n_src = len(attns)
        idx_t = torch.tensor(tok_idx, dtype=torch.long, device=attns[0].device)
        layer_sel = list(target_depths) if target_depths is not None else list(range(n_src))
        for l_i in layer_sel:
            a = attns[l_i][0]  # [H, S, S]
            sub = a.index_select(1, idx_t).index_select(2, idx_t).to(device="cpu", dtype=torch.float32)
            sub = _causal_renorm(sub)
            extracted.setdefault(l_i, []).append(sub)
        del out, attns
    return extracted, used_tok_indices


def _head_metrics(head_mats: Sequence[torch.Tensor]) -> tuple[float, float, float]:
    """Return `(prev_token_mass, nonlocal_mass, norm_entropy)` across passages."""
    prev_vals: list[float] = []
    nonlocal_vals: list[float] = []
    ent_vals: list[float] = []
    for mat in head_mats:
        w = mat.shape[0]
        if w >= 2:
            diag_m1 = torch.diagonal(mat, offset=-1)
            prev_vals.append(float(diag_m1.mean().item()))
        if w >= 3:
            nl_mask = torch.tril(torch.ones((w, w), dtype=torch.bool), diagonal=-2)
            row_nl = (mat * nl_mask).sum(dim=-1)[2:]
            nonlocal_vals.append(float(row_nl.mean().item()))
        p = mat.clamp_min(1e-12)
        row_ent = -(p * p.log()).sum(dim=-1)
        denom = torch.log(torch.arange(1, w + 1, dtype=mat.dtype).clamp_min(2.0))
        ent_vals.append(float((row_ent[1:] / denom[1:]).mean().item()))
    prev_m = sum(prev_vals) / max(len(prev_vals), 1)
    nl_m = sum(nonlocal_vals) / max(len(nonlocal_vals), 1)
    ent_m = sum(ent_vals) / max(len(ent_vals), 1)
    return prev_m, nl_m, ent_m


def _js_divergence_heads(mats_a: Sequence[torch.Tensor], mats_b: Sequence[torch.Tensor]) -> float:
    """Mean causal Jensen-Shannon divergence between two heads across shared passages."""
    vals: list[float] = []
    for a, b in zip(mats_a, mats_b):
        pa = a.clamp_min(1e-9)
        pb = b.clamp_min(1e-9)
        m = 0.5 * (pa + pb)
        w = a.shape[0]
        mask = torch.tril(torch.ones((w, w), dtype=torch.bool))
        kl_am = (pa * (pa.log() - m.log())).masked_fill(~mask, 0.0).sum(dim=-1).mean()
        kl_bm = (pb * (pb.log() - m.log())).masked_fill(~mask, 0.0).sum(dim=-1).mean()
        vals.append(float((0.5 * (kl_am + kl_bm)).item()))
    return sum(vals) / max(len(vals), 1)


def select_canonical_attention_targets(
    donor_attn_by_depth: Sequence[list[torch.Tensor]],
    n_target_heads: int = 6,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Pool candidate donor heads at one depth band and select diverse functional targets via max-min JSD.

    `donor_attn_by_depth[m]` is a list over passages `p` of `[H_m, W_p, W_p]` causal matrices.
    Returns `(selected_per_passage, metadata)` where `selected_per_passage[p]` has shape `[n_target_heads, W_p, W_p]`.
    """
    if not donor_attn_by_depth:
        raise ValueError("donor_attn_by_depth must be non-empty")
    n_passages = len(donor_attn_by_depth[0])
    candidates: list[tuple[int, int, list[torch.Tensor], float, float, float]] = []
    for m_idx, pass_list in enumerate(donor_attn_by_depth):
        if len(pass_list) != n_passages:
            raise ValueError(f"Passage count mismatch for donor {m_idx}: {len(pass_list)} vs {n_passages}")
        n_heads = pass_list[0].shape[0]
        for h_idx in range(n_heads):
            h_mats = [pass_list[p][h_idx] for p in range(n_passages)]
            prev_m, nl_m, ent_m = _head_metrics(h_mats)
            candidates.append((m_idx, h_idx, h_mats, prev_m, nl_m, ent_m))

    # Avoid degenerate sink-only / uniform heads when possible
    selected: list[int] = []
    # 1. Strong previous-token head
    prev_ranked = sorted(range(len(candidates)), key=lambda i: candidates[i][3], reverse=True)
    if prev_ranked:
        selected.append(prev_ranked[0])
    # 2. Up to 2 strong non-local / induction heads (non-uniform: ent < 0.92)
    nl_ranked = sorted(
        [i for i in range(len(candidates)) if i not in selected and candidates[i][5] < 0.92],
        key=lambda i: candidates[i][4] * (1.0 - 0.5 * candidates[i][5]),
        reverse=True,
    )
    for idx in nl_ranked:
        if len(selected) >= min(3, n_target_heads):
            break
        if all(_js_divergence_heads(candidates[idx][2], candidates[s][2]) > 0.02 for s in selected):
            selected.append(idx)
    # 3. Fill remaining via greedy max-min JSD across non-degenerate candidates
    js_cache: dict[tuple[int, int], float] = {}
    while len(selected) < min(n_target_heads, len(candidates)):
        best_i = -1
        best_score = -1.0
        for i in range(len(candidates)):
            if i in selected:
                continue
            ent_pen = 0.25 if candidates[i][5] > 0.97 else 1.0
            min_js = math.inf
            for s in selected:
                key = (min(i, s), max(i, s))
                if key not in js_cache:
                    js_cache[key] = _js_divergence_heads(candidates[i][2], candidates[s][2])
                min_js = min(min_js, js_cache[key])
            score = min_js * ent_pen
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        selected.append(best_i)

    # Pad if fewer candidates than target heads
    while len(selected) < n_target_heads:
        selected.append(selected[len(selected) % max(len(selected), 1)])

    per_passage: list[torch.Tensor] = []
    for p in range(n_passages):
        stacked = torch.stack([candidates[s][2][p] for s in selected], dim=0)
        per_passage.append(stacked)

    meta = {
        "selected": [
            {
                "donor_idx": candidates[s][0],
                "head_idx": candidates[s][1],
                "prev_token_mass": round(candidates[s][3], 4),
                "nonlocal_mass": round(candidates[s][4], 4),
                "norm_entropy": round(candidates[s][5], 4),
            }
            for s in selected
        ],
        "num_candidates": len(candidates),
    }
    return per_passage, meta


def make_doc_mismatched_attention_targets(
    targets_per_passage: Sequence[torch.Tensor],
    shift: int = 1,
) -> list[torch.Tensor]:
    """Cyclically shift passage index `p -> (p + shift) % P`, resizing causally to match `W_p`.

    Preserves sink, diagonal, previous-token, and positional statistics while destroying
    content-dependent routing (induction, coreference, entity copying).
    """
    n_p = len(targets_per_passage)
    if n_p < 2:
        raise ValueError("Need at least 2 passages to construct document-mismatched placebo")
    out: list[torch.Tensor] = []
    for p in range(n_p):
        src = targets_per_passage[(p + shift) % n_p]
        h, w_tgt = targets_per_passage[p].shape[0], targets_per_passage[p].shape[1]
        w_src = src.shape[1]
        if w_src >= w_tgt:
            mat = src[:, :w_tgt, :w_tgt].clone()
        else:
            mat = torch.zeros((h, w_tgt, w_tgt), dtype=src.dtype)
            mat[:, :w_src, :w_src] = src
            # Fill tail positions with causal uniform / last-row relative profile
            for r in range(w_src, w_tgt):
                mat[:, r, : r + 1] = 1.0 / float(r + 1)
        out.append(_causal_renorm(mat))
    return out


def compile_attention_qk_bottom_up(
    layer_mod: nn.Module,
    x_in_list: Sequence[torch.Tensor],
    word_end_idx_list: Sequence[list[int]],
    target_attn_list: Sequence[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    steps: int = 120,
    lr: float = 1e-2,
    max_std_mult: float = 2.5,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Fit ONLY student `q_proj.weight` and `k_proj.weight` via causal KL to gauge-free word attention maps."""
    attn = layer_mod.self_attn
    norm = layer_mod.input_layernorm
    n_heads = int(attn.n_heads)
    head_dim = int(attn.head_dim)
    scale = 1.0 / math.sqrt(float(head_dim))

    q_param = attn.q_proj.weight
    k_param = attn.k_proj.weight
    orig_req = {id(p): p.requires_grad for p in layer_mod.parameters()}
    init_q_std = float(q_param.detach().std().clamp_min(1e-4).item())
    init_k_std = float(k_param.detach().std().clamp_min(1e-4).item())
    init_kl = 0.0
    final_kl = 0.0

    try:
        for p in layer_mod.parameters():
            p.requires_grad_(False)
        q_param.requires_grad_(True)
        k_param.requires_grad_(True)

        # Pre-normalize inputs once (frozen during Q/K compile)
        with torch.no_grad():
            x_norm_dev = [norm(x.to(device=device, dtype=q_param.dtype)) for x in x_in_list]
            tgt_dev = [_causal_renorm(t.to(device=device, dtype=torch.float32)) for t in target_attn_list]
            idx_dev = [torch.tensor(idxs, dtype=torch.long, device=device) for idxs in word_end_idx_list]

        opt = torch.optim.AdamW([q_param, k_param], lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
        valid_p = [i for i in range(len(x_norm_dev)) if idx_dev[i].numel() >= 4]
        if not valid_p:
            raise ValueError("No passages with >= 4 word-end indices for attention compilation")

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            tot_kl = torch.zeros((), dtype=torch.float32, device=device)
            for p_i in valid_p:
                xn = x_norm_dev[p_i]  # [1, S, D]
                idx = idx_dev[p_i]
                bsz, seq_len, _ = xn.shape
                q = attn.q_proj(xn).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(xn).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
                cos = rope_cos[:, :, :seq_len, :].to(dtype=xn.dtype, device=device)
                sin = rope_sin[:, :, :seq_len, :].to(dtype=xn.dtype, device=device)
                q = _apply_rope(q, cos, sin)[0].index_select(1, idx).float()  # [H, W, hd]
                k = _apply_rope(k, cos, sin)[0].index_select(1, idx).float()
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                w_len = idx.numel()
                mask = torch.tril(torch.ones((w_len, w_len), dtype=torch.bool, device=device))
                scores = scores.masked_fill(~mask, -1e9)
                log_p = F.log_softmax(scores, dim=-1)
                tgt = tgt_dev[p_i]
                # KL(target || student) = sum target * (log(target) - log(student))
                tgt_safe = tgt.clamp_min(1e-9)
                kl_mat = tgt * (tgt_safe.log() - log_p)
                kl_val = kl_mat.masked_fill(~mask, 0.0).sum(dim=-1).mean()
                tot_kl = tot_kl + kl_val
            loss = tot_kl / float(len(valid_p))
            if step == 0:
                init_kl = float(loss.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q_param, k_param], 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for param, init_std in ((q_param, init_q_std), (k_param, init_k_std)):
                    cur_std = float(param.std().item())
                    cap = float(max_std_mult) * init_std
                    if cur_std > cap and cur_std > 0.0:
                        param.mul_(cap / cur_std)
            final_kl = float(loss.item())
    finally:
        for p in layer_mod.parameters():
            p.requires_grad_(orig_req[id(p)])

    return {
        "init_kl": round(init_kl, 5),
        "final_kl": round(final_kl, 5),
        "kl_reduction_pct": round(100.0 * (init_kl - final_kl) / max(init_kl, 1e-12), 2),
        "q_std": round(float(q_param.detach().std().item()), 5),
        "k_std": round(float(k_param.detach().std().item()), 5),
    }


def _select_balanced_neurons(
    x_post_norm: torch.Tensor,
    delta_mlp_target: torch.Tensor,
    donor_gate_list: Sequence[torch.Tensor],
    donor_up_list: Sequence[torch.Tensor],
    target_d_ff: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Select balanced intact `(g_q, u_q)` neuron pairs per donor family scored against `delta_mlp_target`."""
    m_count = len(donor_gate_list)
    x64 = x_post_norm.to(dtype=torch.float64)
    tgt64 = delta_mlp_target.to(dtype=torch.float64)
    tgt_c = tgt64 - tgt64.mean(dim=0, keepdim=True)

    base_quota = target_d_ff // m_count
    rem = target_d_ff % m_count
    chosen_g: list[torch.Tensor] = []
    chosen_u: list[torch.Tensor] = []
    counts_per_donor: list[int] = []

    for m_idx, (g_mat, u_mat) in enumerate(zip(donor_gate_list, donor_up_list)):
        quota = base_quota + (1 if m_idx < rem else 0)
        g64 = g_mat.to(dtype=torch.float64)
        u64 = u_mat.to(dtype=torch.float64)
        # Chunked scoring keeps memory tiny even on large donor d_ff (e.g. 8192+)
        n_src = g64.shape[0]
        scores = torch.empty(n_src, dtype=torch.float64, device=x64.device)
        chunk = 512
        for s in range(0, n_src, chunk):
            e = min(s + chunk, n_src)
            gate_act = F.silu(x64 @ g64[s:e].T)
            up_act = x64 @ u64[s:e].T
            a_chunk = gate_act * up_act  # [T, c]
            num = torch.linalg.norm(tgt_c.T @ a_chunk, dim=0)
            den = torch.linalg.norm(a_chunk, dim=0).clamp_min(1e-8)
            scores[s:e] = num / den
        k_take = min(quota, n_src)
        top_idx = torch.topk(scores, k=k_take, largest=True).indices
        chosen_g.append(g64[top_idx])
        chosen_u.append(u64[top_idx])
        counts_per_donor.append(k_take)

    w_gate = torch.cat(chosen_g, dim=0)
    w_up = torch.cat(chosen_u, dim=0)
    if w_gate.shape[0] < target_d_ff:
        pad = target_d_ff - w_gate.shape[0]
        d_m = w_gate.shape[1]
        w_gate = torch.cat([w_gate, torch.randn((pad, d_m), dtype=torch.float64, device=x64.device) * 0.02], dim=0)
        w_up = torch.cat([w_up, torch.randn((pad, d_m), dtype=torch.float64, device=x64.device) * 0.02], dim=0)
    return w_gate, w_up, counts_per_donor


@torch.no_grad()
def compile_sublayer_functional_cholesky(
    layer_mod: nn.Module,
    x_attn_pre_norm: torch.Tensor,
    student_attn_probs: torch.Tensor | None,
    x_attn_seq_norm: torch.Tensor | None,
    delta_attn_target: torch.Tensor | None,
    donor_v_projected: Sequence[torch.Tensor] | None,
    x_mlp_pre_norm: torch.Tensor,
    delta_mlp_target: torch.Tensor,
    donor_gate_projected: Sequence[torch.Tensor],
    donor_up_projected: Sequence[torch.Tensor],
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    ridge_rel_lam: float = 0.02,
    target_branch_std_ratio: float = 0.25,
) -> dict[str, Any]:
    """Compile plain `W_v, W_o*, W_gate, W_up, W_down*` using RMSNorm-folded projected inputs & exact Cholesky ridge.

    Returns fit diagnostics (relative error, branch RMS scaling, donor neuron counts).
    """
    diag: dict[str, Any] = {}
    device = layer_mod.mlp.down_proj.weight.device
    dt = layer_mod.mlp.down_proj.weight.dtype

    # 1. Optional Attention W_v + W_o* compilation
    if (
        student_attn_probs is not None
        and x_attn_seq_norm is not None
        and delta_attn_target is not None
        and donor_v_projected is not None
    ):
        attn = layer_mod.self_attn
        d_m = int(attn.v_proj.in_features)
        n_h = int(attn.n_heads)
        hd = int(attn.head_dim)
        # Pack balanced head slices from donor projected V matrices
        base_q = n_h // len(donor_v_projected)
        rem_q = n_h % len(donor_v_projected)
        v_heads: list[torch.Tensor] = []
        for m_i, v_proj in enumerate(donor_v_projected):
            q_take = base_q + (1 if m_i < rem_q else 0)
            v64 = v_proj.to(device=device, dtype=torch.float64)
            v_view = v64.view(-1, hd, d_m)
            norms = torch.linalg.norm(v_view.reshape(v_view.shape[0], -1), dim=1)
            k_sel = min(q_take, v_view.shape[0])
            idx = torch.topk(norms, k=k_sel, largest=True).indices
            v_heads.append(v_view[idx])
        w_v = torch.cat(v_heads, dim=0).reshape(n_h * hd, d_m)
        if w_v.shape[0] == d_m:
            attn.v_proj.weight.copy_(w_v.to(dtype=dt))

        # Compute A_out = attn_probs @ V(x) at matched positions, solve exact Cholesky ridge W_o*
        x_seq = x_attn_seq_norm.to(device=device, dtype=torch.float64)
        bsz, seq_len, _ = x_seq.shape
        v_act = (x_seq @ attn.v_proj.weight.to(dtype=torch.float64).T).view(bsz, seq_len, n_h, hd).transpose(1, 2)
        p_mat = student_attn_probs.to(device=device, dtype=torch.float64)
        a_out = torch.matmul(p_mat, v_act).transpose(1, 2).contiguous().view(-1, n_h * hd)
        tgt_a = delta_attn_target.to(device=device, dtype=torch.float64).reshape(-1, d_m)
        if a_out.shape[0] == tgt_a.shape[0]:
            w_o_t = _solve_ridge(a_out, tgt_a, rel_lam=ridge_rel_lam)  # [d_m, d_m]
            pred_a = a_out @ w_o_t
            rel_err_a = float(
                (torch.linalg.norm(tgt_a - pred_a) / torch.linalg.norm(tgt_a).clamp_min(1e-12)).item()
            )
            x_std = float(x_attn_pre_norm.to(dtype=torch.float64).std().clamp_min(1e-6).item())
            p_std = float(pred_a.std().clamp_min(1e-12).item())
            branch_scale = (float(target_branch_std_ratio) * x_std) / p_std
            attn.o_proj.weight.copy_((w_o_t.T * branch_scale).to(dtype=dt))
            diag["attn_rel_err"] = round(rel_err_a, 5)
            diag["attn_branch_scale"] = round(float(branch_scale), 5)

    # 2. SwiGLU intact neuron selection + exact Cholesky ridge W_down*
    x_m = x_mlp_pre_norm.to(device=device, dtype=torch.float64)
    tgt_m = delta_mlp_target.to(device=device, dtype=torch.float64)
    target_d_ff = int(layer_mod.mlp.down_proj.in_features)
    w_gate, w_up, counts = _select_balanced_neurons(
        x_m,
        tgt_m,
        [g.to(device=device) for g in donor_gate_projected],
        [u.to(device=device) for u in donor_up_projected],
        target_d_ff=target_d_ff,
    )
    # Stabilize conditioning before Cholesky: w_up scale is absorbed linearly by W_down*,
    # and damping w_gate only on actual SiLU pre-activation saturation preserves exact fit otherwise.
    up_std = float(w_up.std().item())
    if up_std > 1e-12:
        w_up = w_up * (0.02 / up_std)
    gate_pre_std = float((x_m @ w_gate.T).std().item())
    if gate_pre_std > 4.0:
        w_gate = w_gate * (4.0 / gate_pre_std)
    h_act = F.silu(x_m @ w_gate.T) * (x_m @ w_up.T)  # [T, d_ff]
    w_down_t = _solve_ridge(h_act, tgt_m, rel_lam=ridge_rel_lam)  # [d_ff, d_model]
    pred_m = h_act @ w_down_t
    rel_err_m = float((torch.linalg.norm(tgt_m - pred_m) / torch.linalg.norm(tgt_m).clamp_min(1e-12)).item())
    x_std_m = float(x_m.std().clamp_min(1e-6).item())
    p_std_m = float(pred_m.std().clamp_min(1e-12).item())
    branch_scale_m = (float(target_branch_std_ratio) * x_std_m) / p_std_m

    layer_mod.mlp.gate_proj.weight.copy_(w_gate.to(dtype=dt))
    layer_mod.mlp.up_proj.weight.copy_(w_up.to(dtype=dt))
    layer_mod.mlp.down_proj.weight.copy_((w_down_t.T * branch_scale_m).to(dtype=dt))

    diag["mlp_rel_err"] = round(rel_err_m, 5)
    diag["mlp_branch_scale"] = round(float(branch_scale_m), 5)
    diag["mlp_neurons_per_donor"] = counts
    return diag


@torch.no_grad()
def make_spectral_transplant_floor(
    target_model: nn.Module,
    reference_compiled_model: nn.Module,
    seed: int = 42,
) -> nn.Module:
    """Replace every 2D linear/embedding weight with Haar-random `U, V^T` and exact reference singular values."""
    out = copy.deepcopy(target_model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ref_params = dict(reference_compiled_model.named_parameters())
    seen_data_ptrs: set[int] = set()
    for name, param in out.named_parameters():
        if param.ndim != 2 or name not in ref_params:
            continue
        if param.data_ptr() in seen_data_ptrs:
            continue
        seen_data_ptrs.add(param.data_ptr())
        ref_w = ref_params[name].detach().to(device="cpu", dtype=torch.float64)
        s = torch.linalg.svdvals(ref_w)
        rows, cols = ref_w.shape
        r = s.shape[0]
        u_rand = _haar_orthogonal(rows, r, generator=gen, dtype=torch.float64)
        v_rand_t = _haar_orthogonal(r, cols, generator=gen, dtype=torch.float64)
        rebuilt = (u_rand * s.unsqueeze(0)) @ v_rand_t
        param.copy_(rebuilt.to(device=param.device, dtype=param.dtype))
    # Preserve tied embedding invariant if present
    if hasattr(out, "lm_head") and hasattr(out, "tok_emb"):
        out.lm_head.weight = out.tok_emb.weight
    return out


@torch.no_grad()
def measure_induction_head_score(
    model: nn.Module,
    vocab_size: int,
    device: str | torch.device = "cpu",
    n_seqs: int = 64,
    half_len: int = 48,
    seed: int = 777,
    bos_id: int = 0,
) -> dict[str, float]:
    """Evaluate repeated-random-sequence loss drop (`first_half_nll - second_half_nll`)."""
    was_training = model.training
    model.eval()
    max_seq = getattr(getattr(model, "config", None), "max_seq_len", None)
    if max_seq is not None and (2 * half_len + 1) > int(max_seq):
        half_len = max(2, (int(max_seq) - 1) // 2)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    low = 1 if vocab_size > 2 else 0
    rand_half = torch.randint(low, vocab_size, (n_seqs, half_len), generator=gen, dtype=torch.long)
    bos = torch.full((n_seqs, 1), bos_id, dtype=torch.long)
    seqs = torch.cat([bos, rand_half, rand_half], dim=1).to(device)
    out = model(seqs)
    logits = out["logits"] if isinstance(out, dict) else out.logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = seqs[:, 1:]
    nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    ).view(n_seqs, -1)
    first_nll = float(nll[:, :half_len].mean().item())
    second_nll = float(nll[:, half_len:].mean().item())
    if was_training:
        model.train()
    return {
        "first_half_nll": round(first_nll, 4),
        "second_half_nll": round(second_nll, 4),
        "induction_gain": round(first_nll - second_nll, 4),
    }
