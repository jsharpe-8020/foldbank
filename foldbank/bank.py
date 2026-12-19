"""FoldBank layer wrapper implementing cross-family weight mixing and exact LR scaling."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FoldBankConfig:
    """Configuration for attaching FoldBank to target linear modules."""

    target_modules: tuple[str, ...] = ("o_proj", "down_proj")
    layer_indices: tuple[int, ...] | None = None
    freeze_base: bool = False
    lora_r: int = 0
    lora_alpha: int = 32
    use_donor_rotations: bool = True
    use_layer_rotations: bool = True
    householder_pairs: int = 8
    cayley_max_dim: int = 512
    ortho_mode: str = "auto"
    woodbury_rank: int = 8


class OrthogonalMap(nn.Module):
    """Differentiable orthogonal transform `Q(theta)` initialized exactly to Identity.

    - `ortho_mode="auto"`:
      - For `dim <= cayley_max_dim`: exact Cayley transform `(I - A)(I + A)^{-1}` with skew `A`.
      - For `dim > cayley_max_dim`: product of `n_pairs` paired Householder reflections where
        `(v_a, v_b)` are initialized identically so `(I - 2 u u^T)^2 = I` at step 0 while keeping
        non-zero gradients wrt both factors.
    - `ortho_mode="woodbury"`: exact low-rank skew Cayley `(I + A)^{-1}(I - A)` with
      `A = 0.5 * (U_a U_b^T - U_b U_a^T)` evaluated via a tiny `[2r, 2r]` Woodbury solve.
    """

    def __init__(
        self,
        dim: int,
        cayley_max_dim: int = 512,
        householder_pairs: int = 8,
        ortho_mode: str = "auto",
        woodbury_rank: int = 8,
    ) -> None:
        super().__init__()
        if ortho_mode not in ("auto", "cayley", "householder", "woodbury"):
            raise ValueError(f"Unsupported ortho_mode {ortho_mode!r}")
        self.dim = int(dim)
        if ortho_mode == "auto":
            self.mode = "cayley" if self.dim <= cayley_max_dim else "householder"
        else:
            self.mode = ortho_mode
        self.rank = int(woodbury_rank)

        if self.mode == "cayley":
            self.skew_raw = nn.Parameter(torch.zeros((self.dim, self.dim), dtype=torch.float32))
        elif self.mode == "woodbury":
            init = F.normalize(torch.randn((self.dim, self.rank), dtype=torch.float32), dim=0) * 0.25
            self.u_a = nn.Parameter(init.clone())
            self.u_b = nn.Parameter(init.clone())
        else:
            init = torch.randn((householder_pairs, self.dim), dtype=torch.float32)
            init = F.normalize(init, dim=-1)
            self.v_a = nn.Parameter(init.clone())
            self.v_b = nn.Parameter(init.clone())

    def _woodbury_apply_single(self, x: torch.Tensor) -> torch.Tensor:
        solve_dt = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
        r = self.rank
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            p = torch.cat([self.u_a, self.u_b], dim=-1).to(dtype=solve_dt, device=x.device)
            x_s = x.to(dtype=solve_dt)
            ptp = p.T @ p
            j_ptp = torch.cat([0.5 * ptp[r:, :], -0.5 * ptp[:r, :]], dim=0)
            eye = torch.eye(2 * r, dtype=solve_dt, device=x.device)
            ptx = p.T @ x_s
            j_ptx = torch.cat([0.5 * ptx[r:, :], -0.5 * ptx[:r, :]], dim=0)
            w = torch.linalg.solve(eye + j_ptp, j_ptx)
            out = x_s - 2.0 * (p @ w)
        return out.to(dtype=x.dtype)

    def as_matrix(self, dtype: torch.dtype = torch.float32, device: torch.device | None = None) -> torch.Tensor:
        if self.mode == "cayley":
            solve_dt = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
            target_dev = device or self.skew_raw.device
            with torch.amp.autocast(device_type=target_dev.type, enabled=False):
                raw = self.skew_raw.to(dtype=solve_dt, device=target_dev)
                a = 0.5 * (raw - raw.T)
                eye = torch.eye(self.dim, dtype=solve_dt, device=a.device)
                mat = torch.linalg.solve(eye + a, eye - a)
            return mat.to(dtype=dtype)

        if self.mode == "woodbury":
            eye = torch.eye(self.dim, dtype=dtype, device=device or self.u_a.device)
            return self._woodbury_apply_single(eye)

        mat = torch.eye(self.dim, dtype=dtype, device=device or self.v_a.device)
        for j in range(self.v_a.shape[0]):
            for vec in (self.v_a[j], self.v_b[j]):
                u = vec.to(dtype=dtype, device=mat.device)
                u = u / torch.linalg.norm(u).clamp_min(1e-12)
                mat = mat - 2.0 * torch.outer(u, u @ mat)
        return mat

    def apply_left(self, x: torch.Tensor) -> torch.Tensor:
        """Compute `Q @ x` for `[dim, cols]` without materializing `[dim, dim]` in Householder/Woodbury mode."""
        if self.mode == "cayley":
            return self.as_matrix(dtype=x.dtype, device=x.device) @ x

        if self.mode == "woodbury":
            return self._woodbury_apply_single(x)

        out = x
        for j in range(self.v_a.shape[0]):
            for vec in (self.v_a[j], self.v_b[j]):
                u = vec.to(dtype=out.dtype, device=out.device)
                u = u / torch.linalg.norm(u).clamp_min(1e-12)
                out = out - 2.0 * torch.outer(u, u @ out)
        return out


def _apply_woodbury_batch_sum(rotations: Sequence[OrthogonalMap], scaled: torch.Tensor) -> torch.Tensor:
    """Apply per-donor Woodbury rotations across `[M, out, in]` in one batched solve and sum over `M`."""
    solve_dt = torch.float32 if scaled.dtype in (torch.bfloat16, torch.float16) else scaled.dtype
    r = rotations[0].rank
    with torch.amp.autocast(device_type=scaled.device.type, enabled=False):
        p = torch.stack([torch.cat([rot.u_a, rot.u_b], dim=-1) for rot in rotations], dim=0).to(
            dtype=solve_dt, device=scaled.device
        )
        x_s = scaled.to(dtype=solve_dt)
        ptp = torch.bmm(p.transpose(1, 2), p)
        j_ptp = torch.cat([0.5 * ptp[:, r:, :], -0.5 * ptp[:, :r, :]], dim=1)
        eye = torch.eye(2 * r, dtype=solve_dt, device=scaled.device).unsqueeze(0)
        ptx = torch.bmm(p.transpose(1, 2), x_s)
        j_ptx = torch.cat([0.5 * ptx[:, r:, :], -0.5 * ptx[:, :r, :]], dim=1)
        w = torch.linalg.solve(eye + j_ptp, j_ptx)
        out = x_s.sum(dim=0) - 2.0 * torch.einsum("mor,mri->oi", p, w)
    return out.to(dtype=scaled.dtype)


class FoldBankLinear(nn.Module):
    """Linear layer augmented with a frozen bank of projected cross-family donor weights:

        W_i = W_own + (lora_scale * B @ A) + g_i * Q_i @ sum_m U_m (sum_k alpha_{i,m,k} * s_out * D_{m,k} * s_in)

    All terms are strictly linear in the weights and collapse via `fold_model()` into a plain
    `nn.Linear` with zero extra parameters and zero inference overhead.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        donor_tensors: Sequence[torch.Tensor],
        donor_rotations: Sequence[OrthogonalMap] | None = None,
        use_layer_rotation: bool = True,
        freeze_base: bool = False,
        lora_r: int = 0,
        lora_alpha: int = 32,
        householder_pairs: int = 8,
        cayley_max_dim: int = 512,
        ortho_mode: str = "auto",
        woodbury_rank: int = 8,
    ) -> None:
        super().__init__()
        if not donor_tensors:
            raise ValueError("FoldBankLinear requires at least one donor tensor")

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.base_linear = base_linear
        if freeze_base:
            for p in self.base_linear.parameters():
                p.requires_grad_(False)

        # Normalize donor_tensors into [M, K, out_features, in_features]
        normalized: list[torch.Tensor] = []
        for t in donor_tensors:
            if t.ndim == 2:
                t = t.unsqueeze(0)
            elif t.ndim != 3:
                raise ValueError(f"Donor tensor must be 2D or 3D, got {t.shape}")
            if t.shape[1:] != (self.out_features, self.in_features):
                raise ValueError(
                    f"Donor shape {tuple(t.shape[1:])} != {(self.out_features, self.in_features)}"
                )
            normalized.append(t)

        k_counts = {t.shape[0] for t in normalized}
        if len(k_counts) != 1:
            raise ValueError(f"All donors must provide equal K tensors per layer, got {k_counts}")

        bank = torch.stack(normalized, dim=0).to(
            device=base_linear.weight.device, dtype=base_linear.weight.dtype
        )
        self.register_buffer("donor_bank", bank, persistent=True)
        self.num_donors = bank.shape[0]
        self.num_k = bank.shape[1]

        # Mixing sliders alpha in float64 starting at 0 (can go negative)
        self.alpha = nn.Parameter(
            torch.zeros((self.num_donors, self.num_k), dtype=torch.float64, device=base_linear.weight.device)
        )
        self.s_in = nn.Parameter(
            torch.ones((self.num_donors, self.in_features), dtype=torch.float32, device=base_linear.weight.device)
        )
        self.s_out = nn.Parameter(
            torch.ones((self.num_donors, self.out_features), dtype=torch.float32, device=base_linear.weight.device)
        )
        self.g = nn.Parameter(torch.ones((), dtype=torch.float32, device=base_linear.weight.device))

        if donor_rotations is not None:
            if len(donor_rotations) != self.num_donors:
                raise ValueError("donor_rotations length must match num_donors")
            self.donor_rotations = nn.ModuleList(donor_rotations)
        else:
            self.donor_rotations = None

        if use_layer_rotation:
            self.layer_rotation: OrthogonalMap | None = OrthogonalMap(
                self.out_features,
                cayley_max_dim=cayley_max_dim,
                householder_pairs=householder_pairs,
                ortho_mode=ortho_mode,
                woodbury_rank=woodbury_rank,
            ).to(base_linear.weight.device)
        else:
            self.layer_rotation = None

        self.lora_r = int(lora_r)
        if self.lora_r > 0:
            self.lora_scale = float(lora_alpha) / float(self.lora_r)
            w_dev = base_linear.weight.device
            w_dt = base_linear.weight.dtype
            self.lora_A = nn.Parameter(torch.empty((self.lora_r, self.in_features), device=w_dev, dtype=w_dt))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.lora_r), device=w_dev, dtype=w_dt))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        else:
            self.lora_scale = 0.0
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

        self._cached_eval_weight: torch.Tensor | None = None

    @torch.no_grad()
    def set_eval_cache(self, enabled: bool) -> None:
        """Cache or clear the effective linear weight in base dtype for fast eval/rollout generation."""
        if enabled:
            self._cached_eval_weight = self.effective_weight(dtype=torch.float64).to(
                dtype=self.base_linear.weight.dtype
            )
        else:
            self._cached_eval_weight = None

    def train(self, mode: bool = True) -> "FoldBankLinear":
        if mode:
            self._cached_eval_weight = None
        return super().train(mode)

    def bank_delta_weight(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Compute `g_i * Q_i @ sum_m U_m (sum_k alpha_{i,m,k} * s_out * D_{m,k} * s_in)`."""
        alpha_dt = self.alpha.to(dtype=dtype)
        bank_dt = self.donor_bank if self.donor_bank.dtype == dtype else self.donor_bank.to(dtype=dtype)
        mixed = torch.einsum("mk,mkoi->moi", alpha_dt, bank_dt)
        scaled = (
            self.s_out.to(dtype=dtype).unsqueeze(2)
            * mixed
            * self.s_in.to(dtype=dtype).unsqueeze(1)
        )
        if self.donor_rotations is not None:
            if all(rot.mode == "woodbury" for rot in self.donor_rotations) and len(
                {rot.rank for rot in self.donor_rotations}
            ) == 1:
                total = _apply_woodbury_batch_sum(self.donor_rotations, scaled)
            else:
                total = torch.zeros(
                    (self.out_features, self.in_features), dtype=dtype, device=self.donor_bank.device
                )
                for m in range(self.num_donors):
                    total = total + self.donor_rotations[m].apply_left(scaled[m])
        else:
            total = scaled.sum(dim=0)

        if self.layer_rotation is not None:
            total = self.layer_rotation.apply_left(total)
        return self.g.to(dtype=dtype) * total

    def effective_weight(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Return complete linear weight matrix in `dtype`."""
        ctx = (
            torch.amp.autocast(device_type=self.base_linear.weight.device.type, enabled=False)
            if dtype == torch.float64
            else contextlib.nullcontext()
        )
        with ctx:
            w = self.base_linear.weight.to(dtype=dtype)
            if self.lora_r > 0 and self.lora_A is not None and self.lora_B is not None:
                w = w + self.lora_scale * (self.lora_B.to(dtype=dtype) @ self.lora_A.to(dtype=dtype))
            return w + self.bank_delta_weight(dtype=dtype)

    def effective_bias(self, dtype: torch.dtype = torch.float64) -> torch.Tensor | None:
        if self.base_linear.bias is None:
            return None
        return self.base_linear.bias.to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self._cached_eval_weight is not None:
            b_cast = self.base_linear.bias.to(dtype=x.dtype) if self.base_linear.bias is not None else None
            return F.linear(x, self._cached_eval_weight.to(dtype=x.dtype), b_cast)
        if not self.training:
            compute_dtype = torch.float64
        elif x.dtype in (torch.bfloat16, torch.float16):
            compute_dtype = x.dtype
        else:
            compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        w_eff = self.effective_weight(dtype=compute_dtype).to(dtype=x.dtype)
        b_eff = self.effective_bias(dtype=compute_dtype)
        b_cast = b_eff.to(dtype=x.dtype) if b_eff is not None else None
        return F.linear(x, w_eff, b_cast)


@torch.no_grad()
def set_eval_weight_cache(model: nn.Module, enabled: bool) -> None:
    """Cache or clear folded eval weights on FoldBankLinear/adapter modules during generation."""
    for mod in model.modules():
        fn = getattr(mod, "set_eval_cache", None)
        if callable(fn):
            fn(enabled)


def _match_layer_index(module_name: str, layer_indices: tuple[int, ...] | None) -> bool:
    if layer_indices is None:
        return True
    parts = module_name.split(".")
    for idx_str in parts:
        if idx_str.isdigit() and int(idx_str) in layer_indices:
            return True
    return False


def attach_foldbank(
    model: nn.Module,
    donor_banks: Sequence[dict[str, torch.Tensor]],
    config: FoldBankConfig,
) -> list[str]:
    """Replace matching `nn.Linear` submodules with `FoldBankLinear` using shared per-donor `U_m`."""
    if not donor_banks:
        raise ValueError("donor_banks must contain at least one donor dictionary")

    # Shared per-donor orthogonal matrices keyed by (donor_idx, out_features)
    shared_rotations: dict[tuple[int, int, str], OrthogonalMap] = {}
    replaced: list[str] = []

    named_modules = list(model.named_modules())
    for full_name, mod in named_modules:
        if not isinstance(mod, nn.Linear):
            continue
        leaf = full_name.split(".")[-1]
        if leaf not in config.target_modules:
            continue
        if not _match_layer_index(full_name, config.layer_indices):
            continue
        if not all(full_name in bank for bank in donor_banks):
            continue

        donor_list = [bank[full_name] for bank in donor_banks]
        rotations: list[OrthogonalMap] | None = None
        if config.use_donor_rotations:
            rotations = []
            for m_idx in range(len(donor_banks)):
                r_key = (m_idx, mod.out_features, str(mod.weight.device))
                if r_key not in shared_rotations:
                    shared_rotations[r_key] = OrthogonalMap(
                        mod.out_features,
                        cayley_max_dim=config.cayley_max_dim,
                        householder_pairs=config.householder_pairs,
                        ortho_mode=config.ortho_mode,
                        woodbury_rank=config.woodbury_rank,
                    ).to(mod.weight.device)
                rotations.append(shared_rotations[r_key])

        wrapped = FoldBankLinear(
            base_linear=mod,
            donor_tensors=donor_list,
            donor_rotations=rotations,
            use_layer_rotation=config.use_layer_rotations,
            freeze_base=config.freeze_base,
            lora_r=config.lora_r,
            lora_alpha=config.lora_alpha,
            householder_pairs=config.householder_pairs,
            cayley_max_dim=config.cayley_max_dim,
            ortho_mode=config.ortho_mode,
            woodbury_rank=config.woodbury_rank,
        )

        parent_name, _, attr_name = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr_name, wrapped)
        replaced.append(full_name)

    if not replaced:
        raise RuntimeError("attach_foldbank matched zero target linear modules")
    return replaced


def build_foldbank_param_groups(
    model: nn.Module,
    base_lr: float,
    bank_lr: float,
    weight_decay: float = 0.01,
    lr_scale_mode: str = "inv_m",
) -> list[dict[str, Any]]:
    """Separate base/LoRA parameters from FoldBank parameters with `1/M` or `fixed` LR scaling."""
    if lr_scale_mode not in ("inv_m", "fixed"):
        raise ValueError(f"lr_scale_mode must be 'inv_m' or 'fixed', got {lr_scale_mode!r}")

    m_counts = {m.num_donors for m in model.modules() if isinstance(m, FoldBankLinear)}
    num_donors = max(m_counts) if m_counts else 1
    scaled_bank_lr = bank_lr / float(num_donors) if lr_scale_mode == "inv_m" else bank_lr

    bank_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, FoldBankLinear):
            for sub_name in ("alpha", "s_in", "s_out", "g"):
                p = getattr(mod, sub_name, None)
                if p is not None and p.requires_grad:
                    bank_param_ids.add(id(p))
            if mod.donor_rotations is not None:
                for rot in mod.donor_rotations:
                    for p in rot.parameters():
                        if p.requires_grad:
                            bank_param_ids.add(id(p))
            if mod.layer_rotation is not None:
                for p in mod.layer_rotation.parameters():
                    if p.requires_grad:
                        bank_param_ids.add(id(p))

    seen_ids: set[int] = set()
    base_decay: list[nn.Parameter] = []
    base_nodecay: list[nn.Parameter] = []
    bank_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if id(param) in bank_param_ids:
            bank_params.append(param)
        elif param.ndim >= 2 and "norm" not in name.lower() and "bias" not in name.lower():
            base_decay.append(param)
        else:
            base_nodecay.append(param)

    groups: list[dict[str, Any]] = []
    if base_decay:
        groups.append({"params": base_decay, "lr": base_lr, "weight_decay": weight_decay, "group": "base_decay"})
    if base_nodecay:
        groups.append({"params": base_nodecay, "lr": base_lr, "weight_decay": 0.0, "group": "base_nodecay"})
    if bank_params:
        groups.append({"params": bank_params, "lr": scaled_bank_lr, "weight_decay": 0.0, "group": "foldbank"})
    return groups


@torch.no_grad()
def donor_weight_shares(model: nn.Module, donor_names: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
    """Measure each donor's share of borrowed weight across all `FoldBankLinear` layers."""
    alpha_totals: dict[int, float] = {}
    frob_totals: dict[int, float] = {}

    for mod in model.modules():
        if not isinstance(mod, FoldBankLinear):
            continue
        for m in range(mod.num_donors):
            a_sum = float(mod.alpha[m].abs().sum().item())
            alpha_totals[m] = alpha_totals.get(m, 0.0) + a_sum
            d_m = mod.donor_bank[m].to(dtype=torch.float64)
            mixed = torch.einsum("k,koi->oi", mod.alpha[m].to(dtype=torch.float64), d_m)
            scaled = (
                mod.s_out[m].to(dtype=torch.float64).unsqueeze(1)
                * mixed
                * mod.s_in[m].to(dtype=torch.float64).unsqueeze(0)
            )
            f_val = float(torch.linalg.norm(scaled).item())
            frob_totals[m] = frob_totals.get(m, 0.0) + f_val

    sum_alpha = max(sum(alpha_totals.values()), 1e-12)
    sum_frob = max(sum(frob_totals.values()), 1e-12)
    shares: dict[str, dict[str, float]] = {}
    for m in sorted(alpha_totals.keys()):
        label = donor_names[m] if donor_names and m < len(donor_names) else f"donor_{m}"
        shares[label] = {
            "alpha_abs_share": alpha_totals[m] / sum_alpha,
            "frobenius_share": frob_totals[m] / sum_frob,
            "alpha_abs_sum": alpha_totals[m],
            "frobenius_sum": frob_totals[m],
        }
    return shares
