"""Offline unit tests for AlphaEdit / Plato's Imprint Woodbury null-space imprinting."""

from __future__ import annotations

import unittest

import torch

from foldbank import (
    compute_nullspace_metrics,
    fit_trajectory_procrustes,
    make_combined_json_background_keys,
    normalize_background_keys,
    solve_overdetermined_domain_delta,
    solve_woodbury_nullspace_delta,
)


class TestNullspaceImprint(unittest.TestCase):
    def test_trajectory_procrustes_exact_recovery(self) -> None:
        torch.manual_seed(10)
        n, d_a, d_m = 200, 16, 24
        ha = torch.randn((n, d_a), dtype=torch.float64) + 1.5
        q, _ = torch.linalg.qr(torch.randn((d_m, d_a), dtype=torch.float64), mode="reduced")
        hm = 2.5 * ((ha - ha.mean(0, keepdim=True)) @ q.T) - 0.7
        tmap = fit_trajectory_procrustes(ha, hm, whiten_alpha=0.5, whiten_gamma=1e-2)
        pred = tmap.project(hm)
        err = float((pred - ha).abs().max().item())
        self.assertLess(err, 1e-6)
        self.assertGreater(tmap.diagnostics["explained_var"], 0.9999)

    def test_woodbury_matches_bruteforce_normal_equation(self) -> None:
        torch.manual_seed(20)
        d_model, d_ff, m, n_bg = 12, 40, 8, 15
        k_edit = torch.randn((d_ff, m), dtype=torch.float64)
        r_gap = torch.randn((d_model, m), dtype=torch.float64)
        b_bg = normalize_background_keys(torch.randn((d_ff, n_bg), dtype=torch.float64))
        lam, mu = 7.5, 0.8

        dw_wood = solve_woodbury_nullspace_delta(k_edit, r_gap, b_bg, lam=lam, mu=mu)
        lhs = k_edit @ k_edit.T + lam * (b_bg @ b_bg.T) + mu * torch.eye(d_ff, dtype=torch.float64)
        dw_brute = (r_gap @ k_edit.T) @ torch.linalg.inv(lhs)
        self.assertLess(float((dw_wood - dw_brute).abs().max().item()), 1e-10)

    def test_nullspace_leakage_shrinks_monotonically_with_lambda(self) -> None:
        torch.manual_seed(30)
        d_model, d_ff, m, n_bg = 16, 128, 10, 20
        k_edit = torch.randn((d_ff, m), dtype=torch.float64)
        r_gap = torch.randn((d_model, m), dtype=torch.float64)
        b_gen = torch.randn((d_ff, n_bg), dtype=torch.float64)
        b_json = torch.randn((d_ff, 10), dtype=torch.float64)
        b_bg = make_combined_json_background_keys(b_gen, b_json, json_weight=2.0)

        leaks = []
        for lam in (0.1, 10.0, 1000.0):
            dw = solve_woodbury_nullspace_delta(k_edit, r_gap, b_bg, lam=lam, mu=0.5)
            met = compute_nullspace_metrics(dw, k_edit, r_gap, b_bg)
            leaks.append(met["bg_leak_frob"])
        self.assertGreater(leaks[0], leaks[1])
        self.assertGreater(leaks[1], leaks[2])

    def test_shuffled_placebo_differs_from_real(self) -> None:
        torch.manual_seed(40)
        k_edit = torch.randn((64, 12), dtype=torch.float64)
        r_gap = torch.randn((16, 12), dtype=torch.float64)
        b_bg = normalize_background_keys(torch.randn((64, 16), dtype=torch.float64))
        dw_real = solve_woodbury_nullspace_delta(k_edit, r_gap, b_bg, lam=10.0, mu=1.0, shuffle_seed=None)
        dw_shuf = solve_woodbury_nullspace_delta(k_edit, r_gap, b_bg, lam=10.0, mu=1.0, shuffle_seed=123)
        self.assertEqual(dw_real.shape, dw_shuf.shape)
        self.assertFalse(torch.allclose(dw_real, dw_shuf))

    def test_left_padded_batched_key_capture_matches_single(self) -> None:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "colab"))
        import run_track_b_v3 as tb

        torch.manual_seed(77)

        class _ToyMLP(torch.nn.Module):
            def __init__(self, d: int, d_ff: int) -> None:
                super().__init__()
                self.up = torch.nn.Linear(d, d_ff, bias=False)
                self.down_proj = torch.nn.Linear(d_ff, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(torch.nn.functional.silu(self.up(x)))

        class _ToyLayer(torch.nn.Module):
            def __init__(self, d: int, d_ff: int) -> None:
                super().__init__()
                self.mlp = _ToyMLP(d, d_ff)

            def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
                # Causal masked prefix average (depends strictly on real unpadded tokens via attention_mask!)
                bsz, slen, _ = x.shape
                causal = torch.tril(torch.ones((slen, slen), dtype=x.dtype, device=x.device)).unsqueeze(0)
                if attention_mask is not None:
                    key_m = attention_mask.to(dtype=x.dtype).unsqueeze(1)
                    weights = causal * key_m
                else:
                    weights = causal
                denom = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
                ctx = (weights / denom) @ x
                return x + self.mlp(ctx)

        class _ToyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(32, 8)
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([_ToyLayer(8, 16)])

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
                h = self.emb(input_ids)
                return self.model.layers[0](h, attention_mask=attention_mask)

        class _ToyTokenizer:
            def __init__(self) -> None:
                self.pad_token_id = 0
                self.eos_token_id = 1
                self.padding_side = "right"
                self.vocab = {"a": 2, "b": 3, "c": 4, "d": 5, "e": 6}

            def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=32, add_special_tokens=False):
                if isinstance(texts, str):
                    texts = [texts]
                seqs = [[self.vocab[ch] for ch in t.split()][:max_length] for t in texts]
                max_l = max(len(s) for s in seqs)
                ids, mask = [], []
                for s in seqs:
                    pad_n = max_l - len(s)
                    if self.padding_side == "left":
                        ids.append([self.pad_token_id] * pad_n + s)
                        mask.append([0] * pad_n + [1] * len(s))
                    else:
                        ids.append(s + [self.pad_token_id] * pad_n)
                        mask.append([1] * len(s) + [0] * pad_n)
                return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

        model = _ToyModel()
        tok = _ToyTokenizer()
        prompts = ["a b", "c d e a b", "d", "b c e"]
        k1, h1 = tb.collect_down_proj_keys_and_resid(model, tok, prompts, 0, device="cpu", batch_size=1)
        kb, hb = tb.collect_down_proj_keys_and_resid(model, tok, prompts, 0, device="cpu", batch_size=4)
        self.assertEqual(tok.padding_side, "right")
        self.assertLess(float((k1 - kb).abs().max().item()), 1e-5)
        self.assertLess(float((h1 - hb).abs().max().item()), 1e-5)

    def test_whitened_spectrum_procrustes_recovers_anisotropic_transform(self) -> None:
        torch.manual_seed(101)
        n, d_a, d_m = 240, 12, 20
        # Anisotropic anchor spectrum (10x stretched leading modes)
        ha = torch.randn((n, d_a), dtype=torch.float64) * torch.logspace(1.0, 0.0, d_a, dtype=torch.float64) + 0.8
        q, _ = torch.linalg.qr(torch.randn((d_m, d_a), dtype=torch.float64), mode="reduced")
        # Stretched donor with different per-axis scaling inside the shared subspace
        stretch = torch.logspace(-0.5, 0.8, d_a, dtype=torch.float64)
        hm = ((ha - ha.mean(0, keepdim=True)) * stretch) @ q.T - 1.2
        tmap_exact = fit_trajectory_procrustes(ha, hm, whiten_alpha=1.0, whiten_gamma=1e-6, match_spectrum=True)
        err_exact = float((tmap_exact.project(hm) - ha).norm().item() / (ha - ha.mean(0, keepdim=True)).norm().item())
        self.assertLess(err_exact, 1e-4)
        self.assertGreater(tmap_exact.diagnostics["explained_var"], 0.9999)

        tmap_real = fit_trajectory_procrustes(ha, hm, whiten_alpha=0.5, whiten_gamma=0.02, match_spectrum=True)
        tmap_shuf = fit_trajectory_procrustes(ha, hm, whiten_alpha=0.5, whiten_gamma=0.02, match_spectrum=True, shuffle_seed=99)
        pred_real = tmap_real.project(hm)
        err_real = float((pred_real - ha).norm().item() / (ha - ha.mean(0, keepdim=True)).norm().item())
        self.assertLess(err_real, 0.50)
        self.assertGreater(tmap_real.diagnostics["explained_var"], 0.80)
        self.assertLess(tmap_shuf.diagnostics["explained_var"], 0.25)

    def test_overdetermined_domain_delta_matches_normal_equation_and_rank_cap(self) -> None:
        torch.manual_seed(202)
        d_in, d_out, n_dom, n_bg = 16, 20, 200, 40
        k_dom = torch.randn((d_in, n_dom), dtype=torch.float64)
        r_gap = torch.randn((d_out, n_dom), dtype=torch.float64)
        b_bg = normalize_background_keys(torch.randn((d_in, n_bg), dtype=torch.float64))
        lam, mu = 5.0, 0.7

        dw_primal = solve_overdetermined_domain_delta(k_dom, r_gap, b_bg, lam=lam, mu=mu, rank=None)
        lhs = k_dom @ k_dom.T + lam * (b_bg @ b_bg.T) + mu * torch.eye(d_in, dtype=torch.float64)
        dw_brute = (r_gap @ k_dom.T) @ torch.linalg.inv(lhs)
        self.assertLess(float((dw_primal - dw_brute).abs().max().item()), 1e-10)

        dw_rank4 = solve_overdetermined_domain_delta(k_dom, r_gap, b_bg, lam=lam, mu=mu, rank=4)
        self.assertLessEqual(int(torch.linalg.matrix_rank(dw_rank4).item()), 4)

        dw_shuf = solve_overdetermined_domain_delta(k_dom, r_gap, b_bg, lam=lam, mu=mu, rank=4, shuffle_seed=7)
        self.assertFalse(torch.allclose(dw_rank4, dw_shuf))

        # Scale-invariant Woodbury mu check
        dw_inv = solve_woodbury_nullspace_delta(k_dom[:, :10], r_gap[:, :10], b_bg, lam=2.0, scale_invariant_mu=True, eye_frac=0.05)
        self.assertTrue(torch.isfinite(dw_inv).all())


if __name__ == "__main__":
    unittest.main()
