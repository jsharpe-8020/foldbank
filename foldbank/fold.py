"""Exact float64 linear weight folding and equivalence + latency verification."""

from __future__ import annotations

import copy
import gc
import math
import time
from typing import Any, Mapping

import torch
import torch.nn as nn

from foldbank.bank import FoldBankLinear


@torch.no_grad()
def fold_model(
    model: nn.Module,
    out_dtype: torch.dtype | None = None,
    in_place: bool = True,
) -> nn.Module:
    """Collapse every `FoldBankLinear` into a plain `nn.Linear` with zero extra parameters."""
    target = model if in_place else copy.deepcopy(model)

    replacements: list[tuple[str, nn.Linear]] = []
    for full_name, mod in target.named_modules():
        if not isinstance(mod, FoldBankLinear):
            continue
        target_dt = out_dtype or mod.base_linear.weight.dtype
        w_folded = mod.effective_weight(dtype=torch.float64).to(dtype=target_dt)
        b_folded = mod.effective_bias(dtype=torch.float64)
        plain = nn.Linear(
            mod.in_features,
            mod.out_features,
            bias=(b_folded is not None),
            device=mod.base_linear.weight.device,
            dtype=target_dt,
        )
        plain.weight.copy_(w_folded)
        if b_folded is not None and plain.bias is not None:
            plain.bias.copy_(b_folded.to(dtype=target_dt))
        replacements.append((full_name, plain))

    for full_name, plain in replacements:
        parent_name, _, attr_name = full_name.rpartition(".")
        parent = target.get_submodule(parent_name) if parent_name else target
        setattr(parent, attr_name, plain)

    # Ensure zero FoldBankLinear modules remain
    remaining = [n for n, m in target.named_modules() if isinstance(m, FoldBankLinear)]
    if remaining:
        raise RuntimeError(f"Unfolded FoldBankLinear modules remain: {remaining}")
    gc.collect()
    return target


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, Mapping) and "logits" in out:
        return out["logits"]
    if hasattr(out, "logits"):
        return out.logits
    raise TypeError(f"Cannot extract logits from model output type {type(out)}")


def _time_forward(
    model: nn.Module,
    sample_inputs: dict[str, torch.Tensor] | torch.Tensor,
    iters: int,
    warmup: int = 3,
) -> tuple[float, float]:
    model.eval()
    dev = next(model.parameters()).device
    is_cuda = dev.type == "cuda"

    def _step() -> Any:
        if isinstance(sample_inputs, Mapping):
            return model(**sample_inputs)
        return model(sample_inputs)

    with torch.no_grad():
        for _ in range(warmup):
            _step()
        if is_cuda:
            torch.cuda.synchronize(dev)

        times_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _step()
            if is_cuda:
                torch.cuda.synchronize(dev)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = sum(times_ms) / max(len(times_ms), 1)
    if isinstance(sample_inputs, Mapping) and "input_ids" in sample_inputs:
        n_tok = int(sample_inputs["input_ids"].numel())
    elif isinstance(sample_inputs, torch.Tensor):
        n_tok = int(sample_inputs.numel())
    else:
        n_tok = 1
    tok_s = (n_tok / (mean_ms / 1000.0)) if mean_ms > 0 else 0.0
    return mean_ms, tok_s


@torch.no_grad()
def verify_exact_fold(
    unfolded_model: nn.Module,
    folded_model: nn.Module,
    sample_inputs: dict[str, torch.Tensor] | torch.Tensor,
    base_param_count: int,
    atol: float = 1e-5,
    bench_iters: int = 10,
) -> dict[str, Any]:
    """Assert 0 extra parameters, exact output equivalence, and measure before/after latency."""
    unfolded_model.eval()
    folded_model.eval()

    folded_params = sum(p.numel() for p in folded_model.parameters())
    unfolded_params = sum(p.numel() for p in unfolded_model.parameters())
    extra_params = folded_params - base_param_count
    if extra_params != 0:
        raise AssertionError(
            f"Folded param count {folded_params} != base_param_count {base_param_count} (extra={extra_params})"
        )

    remaining = [n for n, m in folded_model.named_modules() if isinstance(m, FoldBankLinear)]
    if remaining:
        raise AssertionError(f"Folded model still contains FoldBankLinear: {remaining}")

    if isinstance(sample_inputs, Mapping):
        logits_unfolded = _extract_logits(unfolded_model(**sample_inputs))
        logits_folded = _extract_logits(folded_model(**sample_inputs))
    else:
        logits_unfolded = _extract_logits(unfolded_model(sample_inputs))
        logits_folded = _extract_logits(folded_model(sample_inputs))

    if not (torch.isfinite(logits_unfolded).all() and torch.isfinite(logits_folded).all()):
        raise AssertionError("Non-finite logits encountered during exact fold verification")

    max_abs_diff = float((logits_unfolded.float() - logits_folded.float()).abs().max().item())
    if not math.isfinite(max_abs_diff) or max_abs_diff > atol:
        raise AssertionError(f"Folded logits diverged: max_abs_diff={max_abs_diff:.3e} > atol={atol:.3e}")

    unfolded_ms, unfolded_tok_s = _time_forward(unfolded_model, sample_inputs, iters=bench_iters)
    folded_ms, folded_tok_s = _time_forward(folded_model, sample_inputs, iters=bench_iters)

    return {
        "base_param_count": int(base_param_count),
        "unfolded_param_count": int(unfolded_params),
        "folded_param_count": int(folded_params),
        "extra_params_after_fold": int(extra_params),
        "max_abs_diff": max_abs_diff,
        "atol": float(atol),
        "unfolded_ms": round(unfolded_ms, 3),
        "folded_ms": round(folded_ms, 3),
        "unfolded_tok_s": round(unfolded_tok_s, 1),
        "folded_tok_s": round(folded_tok_s, 1),
        "exact_fold_pass": True,
    }
