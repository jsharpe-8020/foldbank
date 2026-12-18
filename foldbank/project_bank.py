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
