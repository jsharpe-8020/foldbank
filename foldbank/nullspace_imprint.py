"""AlphaEdit / Plato's Imprint: Closed-form sequential Woodbury null-space MLP imprinting.

Zero-gradient, zero-extra-parameter cross-family knowledge transfer:
  1. Damped-whitened Orthogonal Procrustes aligns multi-layer factual trajectories across
     distinct model families (fixing position-0 attention sinks via '\n' prefix).
  2. Sequential Woodbury null-space least squares writes residual trajectory gaps directly
     into plain `down_proj.weight` matrices across layers 20%-80% while constraining updates
     to stay orthogonal to general-language + Medicare strict-JSON formatting keys.
  3. Built-in shuffled-target placebo (`R -> R_pi`) separates genuine cross-family knowledge
     transfer from residual-norm perturbation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from foldbank.align import _linear_cka, _participation_ratio


@dataclass
class TrajectoryMap:
    """Closed-form affine-orthogonal map translating donor row-vectors `[N, d_m]` -> anchor `[N, d_A]`."""

    mu_anchor: torch.Tensor  # [1, d_A] float64
    mu_donor: torch.Tensor   # [1, d_m] float64
    scale: float
    rotation: torch.Tensor   # [d_m, d_A] float64 so (h_m - mu_m) @ rotation -> anchor frame
    diagnostics: dict[str, float]

    def project(self, h_donor: torch.Tensor) -> torch.Tensor:
        hm = h_donor.to(dtype=torch.float64, device=self.rotation.device)
        mu_d = self.mu_donor.to(dtype=torch.float64, device=self.rotation.device)
        mu_a = self.mu_anchor.to(dtype=torch.float64, device=self.rotation.device)
        return mu_a + self.scale * ((hm - mu_d) @ self.rotation)


def fit_trajectory_procrustes(
    h_anchor: torch.Tensor,
    h_donor: torch.Tensor,
    whiten_alpha: float = 0.5,
    whiten_gamma: float = 1e-2,
) -> TrajectoryMap:
    """Fit damped-whitened Orthogonal Procrustes map `donor -> anchor` (Plato's Imprint Eq. 01-02)."""
    if h_anchor.ndim != 2 or h_donor.ndim != 2 or h_anchor.shape[0] != h_donor.shape[0]:
        raise ValueError(f"Expected matching [N, d] tensors, got {tuple(h_anchor.shape)} vs {tuple(h_donor.shape)}")
    ha = h_anchor.to(dtype=torch.float64)
    hm = h_donor.to(dtype=torch.float64)
    mu_a = ha.mean(dim=0, keepdim=True)
    mu_m = hm.mean(dim=0, keepdim=True)
    ha_c = ha - mu_a
    hm_c = hm - mu_m

    norm_a = torch.linalg.norm(ha_c).clamp_min(1e-12)
    norm_m = torch.linalg.norm(hm_c).clamp_min(1e-12)
    scale = float((norm_a / norm_m).item())

    _, sa, vha = torch.linalg.svd(ha_c, full_matrices=False)
    _, sm, vhm = torch.linalg.svd(hm_c, full_matrices=False)
    pr_a = _participation_ratio(sa)
    pr_m = _participation_ratio(sm)
    cka_raw = _linear_cka(ha_c, hm_c)

    if whiten_alpha > 0.0:
        ga = float(whiten_gamma) * sa.pow(2).mean().clamp_min(1e-12)
        gm = float(whiten_gamma) * sm.pow(2).mean().clamp_min(1e-12)
        wa = (sa.pow(2) + ga).pow(-0.5 * float(whiten_alpha))
        wm = (sm.pow(2) + gm).pow(-0.5 * float(whiten_alpha))
        ha_w = ((ha_c @ vha.T) * wa.unsqueeze(0)) @ vha
        hm_w = ((hm_c @ vhm.T) * wm.unsqueeze(0)) @ vhm
    else:
        ha_w = ha_c
        hm_w = hm_c

    # Cross-covariance [d_m, d_A] so R = U V^T maps donor row vectors -> anchor space
    cov = hm_w.T @ ha_w
    u, _s, vh = torch.linalg.svd(cov, full_matrices=False)
    rot = u @ vh  # [d_m, d_A]

    proj = mu_a + scale * (hm_c @ rot)
    ev = float(1.0 - (ha - proj).pow(2).sum().item() / ha_c.pow(2).sum().clamp_min(1e-12).item())
    cka_w = _linear_cka(ha_w, hm_w @ rot)
    return TrajectoryMap(
        mu_anchor=mu_a,
        mu_donor=mu_m,
        scale=scale,
        rotation=rot,
        diagnostics={
            "pr_anchor": round(pr_a, 3),
            "pr_donor": round(pr_m, 3),
            "cka_raw": round(cka_raw, 4),
            "cka_whitened_aligned": round(cka_w, 4),
            "explained_var": round(ev, 4),
            "scale": round(scale, 5),
        },
    )


def solve_woodbury_nullspace_delta(
    k_edit: torch.Tensor,
    r_gap: torch.Tensor,
    b_bg: torch.Tensor | None = None,
    lam: float = 10.0,
    mu: float = 1.0,
    shuffle_seed: int | None = None,
) -> torch.Tensor:
    """Solve exact Plato's Imprint / AlphaEdit objective in `float64` via Woodbury push-through.

    Minimizes:
        ||DeltaW @ K_edit - R_gap||_F^2 + lam * ||DeltaW @ B_bg||_F^2 + mu * ||DeltaW||_F^2

    Shapes (column-vector convention matching Vernij Eq. 04):
        k_edit: `[d_ff, m]`
        r_gap:  `[d_model, m]`
        b_bg:   `[d_ff, n_bg]` (already normalized, e.g. `N_bg^{-1/2} * K_bg`) or None
    Returns:
        `DeltaW` of shape `[d_model, d_ff]` in `float64`.
    """
    if k_edit.ndim != 2 or r_gap.ndim != 2 or k_edit.shape[1] != r_gap.shape[1]:
        raise ValueError(f"Shape mismatch: k_edit={tuple(k_edit.shape)}, r_gap={tuple(r_gap.shape)}")
    if mu <= 0.0:
        raise ValueError(f"mu must be > 0, got {mu}")

    k64 = k_edit.to(dtype=torch.float64)
    r64 = r_gap.to(dtype=torch.float64)
    if shuffle_seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
        perm = torch.randperm(r64.shape[1], generator=gen).to(r64.device)
        r64 = r64[:, perm]

    if b_bg is not None and b_bg.numel() > 0:
        if b_bg.shape[0] != k64.shape[0]:
            raise ValueError(f"b_bg row mismatch: {b_bg.shape[0]} != {k64.shape[0]}")
        b64 = b_bg.to(dtype=torch.float64, device=k64.device)
        a_mat = torch.cat([k64, (float(lam) ** 0.5) * b64], dim=1)  # [d_ff, m + n_bg]
    else:
        a_mat = k64

    n_cols = a_mat.shape[1]
    eye = torch.eye(n_cols, dtype=torch.float64, device=a_mat.device)
    gram = a_mat.T @ a_mat + float(mu) * eye
    rhs = a_mat.T @ k64
    try:
        chol = torch.linalg.cholesky(gram)
        z = torch.cholesky_solve(rhs, chol)
    except RuntimeError:
        z = torch.linalg.solve(gram + 1e-8 * eye, rhs)
    dual_k = k64 - a_mat @ z  # [d_ff, m]
    return (1.0 / float(mu)) * (r64 @ dual_k.T)


def normalize_background_keys(k_bg: torch.Tensor) -> torch.Tensor:
    """Normalize `[d_ff, n_bg]` background/JSON keys by `n_bg^{-1/2}` per Vernij Eq. 04."""
    n_bg = max(int(k_bg.shape[1]), 1)
    return k_bg.to(dtype=torch.float64) * (float(n_bg) ** -0.5)


def make_combined_json_background_keys(
    general_bg_keys: torch.Tensor,
    json_bg_keys: torch.Tensor | None = None,
    json_weight: float = 2.0,
) -> torch.Tensor:
    """Concatenate normalized general-language keys and upweighted strict-JSON keys for null-space lock."""
    g_norm = normalize_background_keys(general_bg_keys)
    if json_bg_keys is None or json_bg_keys.numel() == 0:
        return g_norm
    j_norm = normalize_background_keys(json_bg_keys) * float(json_weight)
    return torch.cat([g_norm, j_norm], dim=1)


def compute_nullspace_metrics(
    delta_w: torch.Tensor,
    k_edit: torch.Tensor,
    r_gap: torch.Tensor,
    b_bg: torch.Tensor | None = None,
) -> dict[str, float]:
    """Return fit residual and null-space leakage diagnostics for an imprinted `DeltaW`."""
    dw = delta_w.to(dtype=torch.float64)
    ke = k_edit.to(dtype=torch.float64)
    rg = r_gap.to(dtype=torch.float64)
    fit_err = float((torch.linalg.norm(dw @ ke - rg) / torch.linalg.norm(rg).clamp_min(1e-12)).item())
    out: dict[str, float] = {
        "delta_w_frob": round(float(torch.linalg.norm(dw).item()), 5),
        "edit_rel_err": round(fit_err, 5),
    }
    if b_bg is not None and b_bg.numel() > 0:
        bb = b_bg.to(dtype=torch.float64)
        leak = float(torch.linalg.norm(dw @ bb).item())
        out["bg_leak_frob"] = round(leak, 5)
    return out
