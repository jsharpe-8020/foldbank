"""Offline one-donor-at-a-time weight projection and null-control generators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load_file, save_file


def _pack_columns_by_norm(mat: torch.Tensor, target_cols: int) -> torch.Tensor:
    """Pack intact highest-norm columns into `target_cols` without averaging mismatched neurons."""
    rows, src_cols = mat.shape
    if src_cols == target_cols:
        return mat
    if src_cols > target_cols:
        col_norms = torch.linalg.norm(mat, dim=0)
        keep_idx = torch.topk(col_norms, k=target_cols, largest=True).indices
        keep_idx, _ = torch.sort(keep_idx)
        return mat[:, keep_idx]
    out = torch.zeros((rows, target_cols), dtype=mat.dtype, device=mat.device)
    out[:, :src_cols] = mat
    return out


def _pack_rows_by_norm(mat: torch.Tensor, target_rows: int) -> torch.Tensor:
    """Pack intact highest-norm rows into `target_rows` without averaging mismatched neurons."""
    src_rows, cols = mat.shape
    if src_rows == target_rows:
        return mat
    if src_rows > target_rows:
        row_norms = torch.linalg.norm(mat, dim=1)
        keep_idx = torch.topk(row_norms, k=target_rows, largest=True).indices
        keep_idx, _ = torch.sort(keep_idx)
        return mat[keep_idx, :]
    out = torch.zeros((target_rows, cols), dtype=mat.dtype, device=mat.device)
    out[:src_rows, :] = mat
    return out


def project_weight_matrix(
    w_donor: torch.Tensor,
    r_m: torch.Tensor,
    target_shape: tuple[int, int],
    kind: str = "auto",
) -> torch.Tensor:
    """Project a donor 2D weight matrix `[out_m, in_m]` into `target_shape=(out_A, in_A)`.

    Args:
        w_donor: Donor weight tensor `[out_m, in_m]`.
        r_m: Procrustes alignment matrix `[d_A, d_m]` mapping donor residual space -> anchor space.
        target_shape: Desired `(d_out_A, d_in_A)` shape in the target model.
        kind: One of `"auto"`, `"square_residual"`, `"down_proj"`, `"up_proj"`.
    """
    if w_donor.ndim != 2 or r_m.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got w={w_donor.shape}, r={r_m.shape}")

    d_a, d_m = r_m.shape
    out_m, in_m = w_donor.shape
    target_out, target_in = target_shape
    w64 = w_donor.to(dtype=torch.float64)
    r64 = r_m.to(dtype=torch.float64)

    resolved = kind
    if resolved == "auto":
        if out_m == d_m and in_m == d_m and target_out == d_a and target_in == d_a:
            resolved = "square_residual"
        elif out_m == d_m and target_out == d_a:
            resolved = "down_proj"
        elif in_m == d_m and target_in == d_a:
            resolved = "up_proj"
        else:
            raise ValueError(
                f"Cannot infer projection kind for w={w_donor.shape}, r={r_m.shape}, target={target_shape}"
            )

    if resolved == "square_residual":
        return r64 @ w64 @ r64.T

    if resolved == "down_proj":
        rotated_out = r64 @ w64  # [d_A, in_m]
        return _pack_columns_by_norm(rotated_out, target_in)

    if resolved == "up_proj":
        rotated_in = w64 @ r64.T  # [out_m, d_A]
        return _pack_rows_by_norm(rotated_in, target_out)

    raise ValueError(f"Unsupported projection kind: {kind}")


def make_random_orthogonal_control(d_real: torch.Tensor, seed: int) -> torch.Tensor:
    """Create a Haar-random semi-orthogonal matrix of identical shape and exact Frobenius norm."""
    rows, cols = d_real.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    g = torch.randn((rows, cols), generator=gen, dtype=torch.float64)
    if rows >= cols:
        q, r = torch.linalg.qr(g, mode="reduced")
        diag_sign = torch.sign(torch.diag(r))
        diag_sign[diag_sign == 0] = 1.0
        ortho = q * diag_sign.unsqueeze(0)
    else:
        q, r = torch.linalg.qr(g.T, mode="reduced")
        diag_sign = torch.sign(torch.diag(r))
        diag_sign[diag_sign == 0] = 1.0
        ortho = (q * diag_sign.unsqueeze(0)).T

    target_norm = torch.linalg.norm(d_real.to(dtype=torch.float64))
    cur_norm = torch.linalg.norm(ortho).clamp_min(1e-12)
    return (ortho * (target_norm / cur_norm)).to(dtype=d_real.dtype)


def make_shuffled_projection_control(
    w_donor: torch.Tensor,
    r_m: torch.Tensor,
    target_shape: tuple[int, int],
    seed: int,
    kind: str = "auto",
) -> torch.Tensor:
    """Permute alignment matrix axes before projecting to destroy semantic alignment."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm_rows = torch.randperm(r_m.shape[0], generator=gen)
    perm_cols = torch.randperm(r_m.shape[1], generator=gen)
    r_shuf = r_m[perm_rows][:, perm_cols]
    return project_weight_matrix(w_donor, r_shuf, target_shape=target_shape, kind=kind)


def project_donor_linear_weights(
    donor_state_dict: Mapping[str, torch.Tensor],
    r_m: torch.Tensor,
    layer_mapping: Mapping[str, tuple[str, tuple[int, int], str]],
    save_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Project selected donor weights into target module keys.

    `layer_mapping` maps `target_key -> (donor_key, target_shape, projection_kind)`.
    """
    projected: dict[str, torch.Tensor] = {}
    for target_key, (donor_key, target_shape, kind) in layer_mapping.items():
        if donor_key not in donor_state_dict:
            raise KeyError(f"Missing donor weight key {donor_key!r}")
        proj = project_weight_matrix(
            donor_state_dict[donor_key],
            r_m=r_m,
            target_shape=target_shape,
            kind=kind,
        )
        projected[target_key] = proj.to(dtype=save_dtype).contiguous().cpu()
    return projected


def save_donor_bank_safetensors(
    tensors: Mapping[str, torch.Tensor],
    out_path: Path,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save projected donor tensors as safetensors and return the SHA-256 hex digest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_str = {str(k): json.dumps(v) if not isinstance(v, str) else v for k, v in (metadata or {}).items()}
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    save_file(cpu_tensors, str(out_path), metadata=meta_str)
    h = hashlib.sha256()
    with out_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_donor_bank_safetensors(path: Path, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Load a projected donor bank safetensors file."""
    return load_file(str(path), device=str(device))


def extract_donor_block_weights(layer: Any, model_config: Any = None) -> dict[str, torch.Tensor]:
    """Extract standard or fused 7-projection weights `{q,k,v,o,gate,up,down}_proj` from a layer."""
    weights: dict[str, torch.Tensor] = {}

    attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
    if attn is not None:
        qkv = getattr(attn, "qkv_proj", None)
        if qkv is not None and hasattr(qkv, "weight"):
            w_qkv = qkv.weight.detach()
            n_h = getattr(model_config, "num_attention_heads", None) if model_config is not None else None
            n_kv = getattr(model_config, "num_key_value_heads", n_h) if model_config is not None else n_h
            d_hid = getattr(model_config, "hidden_size", w_qkv.shape[1]) if model_config is not None else w_qkv.shape[1]
            if n_h and n_kv:
                hd = d_hid // int(n_h)
                q_dim = int(n_h) * hd
                kv_dim = int(n_kv) * hd
                if q_dim + 2 * kv_dim == w_qkv.shape[0]:
                    q_w, k_w, v_w = torch.split(w_qkv, [q_dim, kv_dim, kv_dim], dim=0)
                    weights["q_proj"] = q_w
                    weights["k_proj"] = k_w
                    weights["v_proj"] = v_w
        for key, aliases in (
            ("q_proj", ("q_proj",)),
            ("k_proj", ("k_proj",)),
            ("v_proj", ("v_proj",)),
            ("o_proj", ("o_proj", "out_proj", "c_proj")),
        ):
            if key in weights:
                continue
            for attr in aliases:
                mod = getattr(attn, attr, None)
                if mod is not None and hasattr(mod, "weight"):
                    weights[key] = mod.weight.detach()
                    break

    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    if mlp is not None:
        gu = getattr(mlp, "gate_up_proj", None)
        if gu is not None and hasattr(gu, "weight"):
            w_gu = gu.weight.detach()
            if w_gu.shape[0] % 2 == 0:
                g_w, u_w = torch.chunk(w_gu, 2, dim=0)
                weights["gate_proj"] = g_w
                weights["up_proj"] = u_w
        for key, aliases in (
            ("gate_proj", ("gate_proj", "w1")),
            ("up_proj", ("up_proj", "w3")),
            ("down_proj", ("down_proj", "w2", "c_proj")),
        ):
            if key in weights:
                continue
            for attr in aliases:
                mod = getattr(mlp, attr, None)
                if mod is not None and hasattr(mod, "weight"):
                    weights[key] = mod.weight.detach()
                    break

    return weights


def _select_and_pack_head_blocks(
    row_matrices: list[torch.Tensor],
    col_matrices: list[torch.Tensor],
    src_heads: int | None,
    target_dim: int,
    target_heads: int | None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pack intact multi-head blocks jointly across paired input/output projections."""
    ref_dim = row_matrices[0].shape[0] if row_matrices else col_matrices[0].shape[1]
    if (
        src_heads is None
        or target_heads is None
        or src_heads <= 0
        or target_heads <= 0
        or ref_dim % src_heads != 0
        or target_dim % target_heads != 0
    ):
        # Clean fallback preserving top-norm rows/columns jointly
        scores = torch.zeros(ref_dim, dtype=torch.float64, device=(row_matrices[0] if row_matrices else col_matrices[0]).device)
        for m in row_matrices:
            scores = scores + m.pow(2).sum(dim=1)
        for m in col_matrices:
            scores = scores + m.pow(2).sum(dim=0)
        k_keep = min(ref_dim, target_dim)
        idx, _ = torch.sort(torch.topk(scores, k=k_keep, largest=True).indices)
        out_r = []
        for m in row_matrices:
            buf = torch.zeros((target_dim, m.shape[1]), dtype=m.dtype, device=m.device)
            buf[:k_keep, :] = m[idx, :]
            out_r.append(buf)
        out_c = []
        for m in col_matrices:
            buf = torch.zeros((m.shape[0], target_dim), dtype=m.dtype, device=m.device)
            buf[:, :k_keep] = m[:, idx]
            out_c.append(buf)
        return out_r, out_c

    src_hd = ref_dim // src_heads
    tgt_hd = target_dim // target_heads
    ref_dev = (row_matrices[0] if row_matrices else col_matrices[0]).device
    head_scores = torch.zeros(src_heads, dtype=torch.float64, device=ref_dev)
    for m in row_matrices:
        head_scores = head_scores + m.view(src_heads, src_hd, m.shape[1]).pow(2).sum(dim=(1, 2))
    for m in col_matrices:
        head_scores = head_scores + m.view(m.shape[0], src_heads, src_hd).pow(2).sum(dim=(0, 2))

    k_heads = min(src_heads, target_heads)
    head_idx, _ = torch.sort(torch.topk(head_scores, k=k_heads, largest=True).indices)
    copy_hd = min(src_hd, tgt_hd)

    out_r: list[torch.Tensor] = []
    for m in row_matrices:
        src_view = m.view(src_heads, src_hd, m.shape[1])[head_idx, :copy_hd, :]
        buf = torch.zeros((target_heads, tgt_hd, m.shape[1]), dtype=m.dtype, device=m.device)
        buf[:k_heads, :copy_hd, :] = src_view
        out_r.append(buf.reshape(target_dim, m.shape[1]))

    out_c: list[torch.Tensor] = []
    for m in col_matrices:
        src_view = m.view(m.shape[0], src_heads, src_hd)[:, head_idx, :copy_hd]
        buf = torch.zeros((m.shape[0], target_heads, tgt_hd), dtype=m.dtype, device=m.device)
        buf[:, :k_heads, :copy_hd] = src_view
        out_c.append(buf.reshape(m.shape[0], target_dim))

    return out_r, out_c


def project_donor_block_all7(
    block_weights: Mapping[str, torch.Tensor],
    r_m: torch.Tensor,
    target_dims: Mapping[str, int],
    donor_n_heads: int | None = None,
    donor_n_kv_heads: int | None = None,
    save_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Project all 7 donor block matrices with coordinated intact attention-head and SwiGLU packing."""
    d_a, d_m = r_m.shape
    r64 = r_m.to(dtype=torch.float64, device="cpu")
    target_d = int(target_dims["d_model"])
    if target_d != d_a:
        raise ValueError(f"target d_model={target_d} must match r_m.shape[0]={d_a}")

    target_q_dim = int(target_dims.get("q_out_dim", target_d))
    target_kv_dim = int(target_dims.get("kv_out_dim", target_d))
    target_ff = int(target_dims["d_ff"])
    target_nh = int(target_dims.get("n_heads", 0)) or None
    target_nkv = int(target_dims.get("n_kv_heads", 0)) or None

    out: dict[str, torch.Tensor] = {}

    # 1. Coordinated Q + O intact attention-head packing
    q_rot = block_weights["q_proj"].detach().cpu().to(dtype=torch.float64) @ r64.T if "q_proj" in block_weights and block_weights["q_proj"].shape[1] == d_m else None
    o_rot = r64 @ block_weights["o_proj"].detach().cpu().to(dtype=torch.float64) if "o_proj" in block_weights and block_weights["o_proj"].shape[0] == d_m else None
    if q_rot is not None and o_rot is not None and q_rot.shape[0] == o_rot.shape[1]:
        packed_r, packed_c = _select_and_pack_head_blocks(
            [q_rot], [o_rot], src_heads=donor_n_heads, target_dim=target_q_dim, target_heads=target_nh
        )
        out["q_proj"] = packed_r[0]
        out["o_proj"] = packed_c[0]
    else:
        if q_rot is not None:
            packed_r, _ = _select_and_pack_head_blocks(
                [q_rot], [], src_heads=donor_n_heads, target_dim=target_q_dim, target_heads=target_nh
            )
            out["q_proj"] = packed_r[0]
        if o_rot is not None:
            _, packed_c = _select_and_pack_head_blocks(
                [], [o_rot], src_heads=donor_n_heads, target_dim=target_q_dim, target_heads=target_nh
            )
            out["o_proj"] = packed_c[0]

    # 2. Coordinated K + V intact KV-head packing
    kv_rows: list[torch.Tensor] = []
    kv_names: list[str] = []
    for k_name in ("k_proj", "v_proj"):
        if k_name in block_weights and block_weights[k_name].shape[1] == d_m:
            kv_rows.append(block_weights[k_name].detach().cpu().to(dtype=torch.float64) @ r64.T)
            kv_names.append(k_name)
    if kv_rows and len({m.shape[0] for m in kv_rows}) == 1:
        packed_kv, _ = _select_and_pack_head_blocks(
            kv_rows, [], src_heads=donor_n_kv_heads, target_dim=target_kv_dim, target_heads=target_nkv
        )
        for k_name, mat in zip(kv_names, packed_kv):
            out[k_name] = mat
    else:
        for k_name, mat in zip(kv_names, kv_rows):
            out[k_name] = _pack_rows_by_norm(mat, target_kv_dim)

    # 3. Coordinated SwiGLU triplet (gate_proj, up_proj, down_proj) intact neuron packing
    g_rot = block_weights["gate_proj"].detach().cpu().to(dtype=torch.float64) @ r64.T if "gate_proj" in block_weights and block_weights["gate_proj"].shape[1] == d_m else None
    u_rot = block_weights["up_proj"].detach().cpu().to(dtype=torch.float64) @ r64.T if "up_proj" in block_weights and block_weights["up_proj"].shape[1] == d_m else None
    d_rot = r64 @ block_weights["down_proj"].detach().cpu().to(dtype=torch.float64) if "down_proj" in block_weights and block_weights["down_proj"].shape[0] == d_m else None

    ff_dims = [m.shape[0] for m in (g_rot, u_rot) if m is not None] + ([d_rot.shape[1]] if d_rot is not None else [])
    if ff_dims and len(set(ff_dims)) == 1:
        src_ff = ff_dims[0]
        scores = torch.zeros(src_ff, dtype=torch.float64)
        if g_rot is not None:
            scores = scores + g_rot.pow(2).sum(dim=1)
        if u_rot is not None:
            scores = scores + u_rot.pow(2).sum(dim=1)
        if d_rot is not None:
            scores = scores + d_rot.pow(2).sum(dim=0)
        k_ff = min(src_ff, target_ff)
        keep_idx, _ = torch.sort(torch.topk(scores, k=k_ff, largest=True).indices)
        for name, mat, is_col in (("gate_proj", g_rot, False), ("up_proj", u_rot, False), ("down_proj", d_rot, True)):
            if mat is None:
                continue
            if is_col:
                buf = torch.zeros((target_d, target_ff), dtype=torch.float64)
                buf[:, :k_ff] = mat[:, keep_idx]
            else:
                buf = torch.zeros((target_ff, target_d), dtype=torch.float64)
                buf[:k_ff, :] = mat[keep_idx, :]
            out[name] = buf
    else:
        if g_rot is not None:
            out["gate_proj"] = _pack_rows_by_norm(g_rot, target_ff)
        if u_rot is not None:
            out["up_proj"] = _pack_rows_by_norm(u_rot, target_ff)
        if d_rot is not None:
            out["down_proj"] = _pack_columns_by_norm(d_rot, target_ff)

    return {k: v.to(dtype=save_dtype).contiguous() for k, v in out.items()}


@torch.no_grad()
def warm_start_model_from_banks(
    model: torch.nn.Module,
    donor_banks: Sequence[Mapping[str, torch.Tensor]],
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    init_std: float = 0.02,
) -> dict[str, Any]:
    """Warm-start `model` linear weights by packing intact neuron/head slices side-by-side across donors."""
    if not donor_banks:
        return {"warm_started_modules": 0}
    target_set = set(target_modules)
    col_packed = {"o_proj", "down_proj"}
    n_donors = len(donor_banks)
    count = 0

    for full_name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        leaf = full_name.split(".")[-1]
        if leaf not in target_set:
            continue
        if not all(full_name in b for b in donor_banks):
            continue

        out_f, in_f = mod.weight.shape
        assembled = torch.zeros((out_f, in_f), dtype=torch.float64, device=mod.weight.device)
        if leaf in col_packed:
            for m_idx in range(n_donors):
                s = (m_idx * in_f) // n_donors
                e = ((m_idx + 1) * in_f) // n_donors
                if e > s:
                    assembled[:, s:e] = donor_banks[m_idx][full_name][:, s:e].to(dtype=torch.float64, device=mod.weight.device)
        else:
            for m_idx in range(n_donors):
                s = (m_idx * out_f) // n_donors
                e = ((m_idx + 1) * out_f) // n_donors
                if e > s:
                    assembled[s:e, :] = donor_banks[m_idx][full_name][s:e, :].to(dtype=torch.float64, device=mod.weight.device)

        cur_std = assembled.std().clamp_min(1e-12)
        assembled = assembled * (float(init_std) / cur_std)
        mod.weight.copy_(assembled.to(dtype=mod.weight.dtype))
        count += 1

    return {"warm_started_modules": count, "num_donors": n_donors, "init_std": float(init_std)}
