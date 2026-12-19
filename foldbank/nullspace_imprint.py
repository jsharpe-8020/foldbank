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
    whiten_gamma: float = 0.02,
    match_spectrum: bool = True,
    shuffle_seed: int | None = None,
) -> TrajectoryMap:
    """Fit damped-whitened Orthogonal Procrustes map `donor -> anchor` (Plato's Imprint Eq. 01-02).

    When `match_spectrum=True` (matching Vernij's `run_h60.py`), applies two-sided spectral
    whitening in the shared SVD subspace `r = min(N-1, d_A, d_m)`:
        M_raw = ((V_m * w_m) @ R) @ (V_a * w_a_fwd).T
    so both rotation AND anisotropic cross-family eigenspectra are aligned.
    """
    if h_anchor.ndim != 2 or h_donor.ndim != 2 or h_anchor.shape[0] != h_donor.shape[0]:
        raise ValueError(f"Expected matching [N, d] tensors, got {tuple(h_anchor.shape)} vs {tuple(h_donor.shape)}")
    ha = h_anchor.to(dtype=torch.float64)
    hm = h_donor.to(dtype=torch.float64)
    mu_a = ha.mean(dim=0, keepdim=True)
    mu_m = hm.mean(dim=0, keepdim=True)
    ha_c = ha - mu_a
    hm_c = hm - mu_m
    if shuffle_seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
        perm = torch.randperm(ha_c.shape[0], generator=gen).to(ha_c.device)
        ha_c_fit = ha_c[perm]
    else:
        ha_c_fit = ha_c

    norm_a = torch.linalg.norm(ha_c_fit).clamp_min(1e-12)
    norm_m = torch.linalg.norm(hm_c).clamp_min(1e-12)

    _, sa, vha = torch.linalg.svd(ha_c_fit, full_matrices=False)
    _, sm, vhm = torch.linalg.svd(hm_c, full_matrices=False)
    pr_a = _participation_ratio(sa)
    pr_m = _participation_ratio(sm)
    cka_raw = _linear_cka(ha_c_fit, hm_c)

    if match_spectrum:
        max_r = min(ha_c_fit.shape[0] - 1, ha_c_fit.shape[1], hm_c.shape[1], sa.numel(), sm.numel())
        if max_r < 1:
            raise ValueError("Need at least 2 aligned samples for match_spectrum=True")
        va = vha[:max_r].T.contiguous()  # [d_A, r]
        vm = vhm[:max_r].T.contiguous()  # [d_m, r]
        sa_r = sa[:max_r]
        sm_r = sm[:max_r]
        if whiten_alpha > 0.0:
            ga = float(whiten_gamma) * sa_r.pow(2).mean().clamp_min(1e-12)
            gm = float(whiten_gamma) * sm_r.pow(2).mean().clamp_min(1e-12)
            wa_inv = (sa_r.pow(2) + ga).pow(-0.5 * float(whiten_alpha))
            wa_fwd = (sa_r.pow(2) + ga).pow(+0.5 * float(whiten_alpha))
            wm = (sm_r.pow(2) + gm).pow(-0.5 * float(whiten_alpha))
            aw = (hm_c @ vm) * wm.unsqueeze(0)        # [N, r]
            bw = (ha_c_fit @ va) * wa_inv.unsqueeze(0)  # [N, r]
            u, _s, vh = torch.linalg.svd(aw.T @ bw, full_matrices=False)
            r_mat = u @ vh                            # [r, r]
            m_raw = ((vm * wm.unsqueeze(0)) @ r_mat) @ (va * wa_fwd.unsqueeze(0)).T  # [d_m, d_A]
            pred_tr = hm_c @ m_raw
            scale = float((norm_a / torch.linalg.norm(pred_tr).clamp_min(1e-12)).item())
            rot = m_raw
            cka_w = _linear_cka(bw, aw @ r_mat)
        else:
            a_proj = hm_c @ vm
            b_proj = ha_c_fit @ va
            u, _s, vh = torch.linalg.svd(a_proj.T @ b_proj, full_matrices=False)
            r_mat = u @ vh
            scale = float((torch.linalg.norm(b_proj) / torch.linalg.norm(a_proj).clamp_min(1e-12)).item())
            rot = (vm @ r_mat) @ va.T
            cka_w = _linear_cka(b_proj, a_proj @ r_mat)
    else:
        scale = float((norm_a / norm_m).item())
        if whiten_alpha > 0.0:
            ga = float(whiten_gamma) * sa.pow(2).mean().clamp_min(1e-12)
            gm = float(whiten_gamma) * sm.pow(2).mean().clamp_min(1e-12)
            wa = (sa.pow(2) + ga).pow(-0.5 * float(whiten_alpha))
            wm = (sm.pow(2) + gm).pow(-0.5 * float(whiten_alpha))
            ha_w = ((ha_c_fit @ vha.T) * wa.unsqueeze(0)) @ vha
            hm_w = ((hm_c @ vhm.T) * wm.unsqueeze(0)) @ vhm
        else:
            ha_w = ha_c_fit
            hm_w = hm_c
        cov = hm_w.T @ ha_w
        u, _s, vh = torch.linalg.svd(cov, full_matrices=False)
        rot = u @ vh  # [d_m, d_A]
        cka_w = _linear_cka(ha_w, hm_w @ rot)

    proj = mu_a + scale * (hm_c @ rot)
    ev = float(1.0 - (mu_a + ha_c_fit - proj).pow(2).sum().item() / ha_c_fit.pow(2).sum().clamp_min(1e-12).item())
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
    scale_invariant_mu: bool = False,
    eye_frac: float = 0.05,
) -> torch.Tensor:
    """Solve exact Plato's Imprint / AlphaEdit objective in `float64` via Woodbury push-through.

    Minimizes:
        ||DeltaW @ K_edit - R_gap||_F^2 + lam * ||DeltaW @ B_bg||_F^2 + mu_eff * ||DeltaW||_F^2

    When `scale_invariant_mu=True`, sets `mu_eff = max(1e-4, lam * bg_energy * eye_frac)` per
    Vernij's `run_h60.py`, where `bg_energy = ||B_bg||_F^2 / d_ff + 1e-6`.
    """
    if k_edit.ndim != 2 or r_gap.ndim != 2 or k_edit.shape[1] != r_gap.shape[1]:
        raise ValueError(f"Shape mismatch: k_edit={tuple(k_edit.shape)}, r_gap={tuple(r_gap.shape)}")
    if not scale_invariant_mu and mu <= 0.0:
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
        bg_energy = float((b64.pow(2).sum() / float(b64.shape[0])).item()) + 1e-6
    else:
        a_mat = k64
        bg_energy = float((k64.pow(2).sum() / float(k64.shape[0])).item()) + 1e-6

    mu_eff = max(1e-4, float(lam) * bg_energy * float(eye_frac)) if scale_invariant_mu else float(mu)

    n_cols = a_mat.shape[1]
    eye = torch.eye(n_cols, dtype=torch.float64, device=a_mat.device)
    gram = a_mat.T @ a_mat + mu_eff * eye
    rhs = a_mat.T @ k64
    try:
        chol = torch.linalg.cholesky(gram)
        z = torch.cholesky_solve(rhs, chol)
    except RuntimeError:
        z = torch.linalg.solve(gram + 1e-8 * eye, rhs)
    dual_k = k64 - a_mat @ z  # [d_ff, m]
    return (1.0 / mu_eff) * (r64 @ dual_k.T)


def solve_overdetermined_domain_delta(
    k_dom: torch.Tensor,
    r_gap: torch.Tensor,
    b_bg: torch.Tensor | None = None,
    lam: float = 5.0,
    mu: float | None = None,
    eye_frac: float = 0.05,
    rank: int | None = 64,
    shuffle_seed: int | None = None,
) -> torch.Tensor:
    """Primal `(d_in x d_in)` overdetermined ridge/null-space solve with optional low-rank SVD cap.

    Designed for multi-token domain compilation where `N_tokens >> d_in` (generalizing beyond
    single-fact memorization). Minimizes:
        ||DeltaW @ K_dom - R_gap||_F^2 + lam * ||DeltaW @ B_bg||_F^2 + mu_eff * ||DeltaW||_F^2

    Shapes:
        k_dom: `[d_in, n_dom]`
        r_gap: `[d_out, n_dom]`
        b_bg:  `[d_in, n_bg]` (already normalized) or None
    Returns:
        `DeltaW` of shape `[d_out, d_in]` in `float64` (truncated to `rank` singular modes if set).
    """
    if k_dom.ndim != 2 or r_gap.ndim != 2 or k_dom.shape[1] != r_gap.shape[1]:
        raise ValueError(f"Shape mismatch: k_dom={tuple(k_dom.shape)}, r_gap={tuple(r_gap.shape)}")

    k64 = k_dom.to(dtype=torch.float64)
    r64 = r_gap.to(dtype=torch.float64)
    d_in = k64.shape[0]
    if shuffle_seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
        perm = torch.randperm(r64.shape[1], generator=gen).to(r64.device)
        r64 = r64[:, perm]

    lhs = k64 @ k64.T
    if b_bg is not None and b_bg.numel() > 0:
        if b_bg.shape[0] != d_in:
            raise ValueError(f"b_bg row mismatch: {b_bg.shape[0]} != {d_in}")
        b64 = b_bg.to(dtype=torch.float64, device=k64.device)
        lhs = lhs + float(lam) * (b64 @ b64.T)
        energy = float((b64.pow(2).sum() / float(d_in)).item()) + 1e-6
    else:
        energy = float((k64.pow(2).sum() / float(d_in)).item()) + 1e-6

    mu_eff = float(mu) if (mu is not None and mu > 0.0) else max(1e-4, float(lam) * energy * float(eye_frac))
    eye = torch.eye(d_in, dtype=torch.float64, device=k64.device)
    lhs = lhs + mu_eff * eye
    rhs = k64 @ r64.T  # [d_in, d_out]
    try:
        chol = torch.linalg.cholesky(lhs)
        dw_t = torch.cholesky_solve(rhs, chol)
    except RuntimeError:
        dw_t = torch.linalg.solve(lhs + 1e-8 * eye, rhs)
    dw = dw_t.T  # [d_out, d_in]

    if rank is not None and 0 < rank < min(dw.shape[0], dw.shape[1]):
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        dw = (u[:, :rank] * s[:rank].unsqueeze(0)) @ vh[:rank, :]
    return dw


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
