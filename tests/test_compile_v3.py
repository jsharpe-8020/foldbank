"""Offline unit tests for FoldBank v3 gauge-free functional circuit compiler."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from foldbank import (
    build_15m_v2_transformer,
    compile_attention_qk_bottom_up,
    compile_lexical_rosetta_embeddings,
    compile_sublayer_functional_cholesky,
    make_doc_mismatched_attention_targets,
    make_freq_binned_embedding_placebo,
    make_spectral_transplant_floor,
    measure_induction_head_score,
    select_canonical_attention_targets,
    solve_maxvar_gcca,
)


class TestCompileV3(unittest.TestCase):
    def test_maxvar_gcca_orthogonality_and_recovery(self) -> None:
        torch.manual_seed(123)
        t, d_true = 300, 16
        z = torch.randn((t, d_true), dtype=torch.float64)
        donors = []
        for d_m in (24, 32, 48):
            q, _ = torch.linalg.qr(torch.randn((d_m, d_true), dtype=torch.float64), mode="reduced")
            h_m = z @ q.T + 0.02 * torch.randn((t, d_m), dtype=torch.float64)
            donors.append(h_m)

        g, proj_list, diag = solve_maxvar_gcca(donors, target_dim=d_true, whiten_gamma=0.05)
        self.assertEqual(g.shape, (t, d_true))
        self.assertEqual(len(proj_list), 3)
        self.assertLess(diag["orthogonality_error"], 1e-10)
        self.assertGreater(diag["mean_explained_var"], 0.95)
        self.assertGreater(diag["mean_pairwise_cka_in_G"], 0.95)

    def test_lexical_rosetta_and_freq_binned_placebo(self) -> None:
        torch.manual_seed(7)
        vocab = [f"tok_{i}" for i in range(64)]
        d_a = 12
        donors = [torch.randn((64, d_m), dtype=torch.float64) for d_m in (16, 20)]
        projs = [torch.randn((d_m, d_a), dtype=torch.float64) * 0.1 for d_m in (16, 20)]
        emb = compile_lexical_rosetta_embeddings(vocab, donors, projs, target_std=0.02)
        self.assertEqual(emb.shape, (64, d_a))
        self.assertAlmostEqual(float(emb.std().item()), 0.02, places=4)

        freqs = torch.arange(1, 65, dtype=torch.float32)
        emb_pl = make_freq_binned_embedding_placebo(emb, freqs, n_bins=8, seed=99)
        s_real = torch.linalg.svdvals(emb.double())
        s_pl = torch.linalg.svdvals(emb_pl.double())
        self.assertLess(float((s_real - s_pl).abs().max().item()), 1e-5)
        self.assertFalse(torch.equal(emb, emb_pl))
        # Per-bin row norms sum matches exactly
        for b in range(8):
            sl = slice(b * 8, (b + 1) * 8)
            self.assertAlmostEqual(
                float(emb[sl].pow(2).sum().item()),
                float(emb_pl[sl].pow(2).sum().item()),
                places=5,
            )

    def test_attention_selection_doc_mismatch_and_qk_compile(self) -> None:
        torch.manual_seed(11)
        m = build_15m_v2_transformer(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
        # Create two synthetic donor attention lists across 3 passages of length 8
        pass_lens = [8, 10, 7]
        donor_attns = []
        for d_i in range(2):
            p_list = []
            for p_len in pass_lens:
                mats = torch.zeros((4, p_len, p_len), dtype=torch.float32)
                for h in range(4):
                    for r in range(p_len):
                        if h == 0 and r >= 1:
                            mats[h, r, r - 1] = 1.0  # prev token
                        elif h == 1 and r >= 2:
                            mats[h, r, max(0, r - 2)] = 0.8
                            mats[h, r, 0] = 0.2
                        else:
                            w = torch.rand(r + 1)
                            mats[h, r, : r + 1] = w / w.sum()
                p_list.append(mats)
            donor_attns.append(p_list)

        targets, meta = select_canonical_attention_targets(donor_attns, n_target_heads=4)
        self.assertEqual(len(targets), 3)
        self.assertEqual(targets[0].shape, (4, 8, 8))
        self.assertEqual(len(meta["selected"]), 4)

        mismatched = make_doc_mismatched_attention_targets(targets, shift=1)
        self.assertEqual(mismatched[0].shape, targets[0].shape)
        self.assertFalse(torch.allclose(mismatched[0], targets[0]))

        x_in = [torch.randn((1, p_len + 2, 32)) for p_len in pass_lens]
        word_idxs = [list(range(1, p_len + 1)) for p_len in pass_lens]
        res = compile_attention_qk_bottom_up(
            m.layers[0],
            x_in,
            word_idxs,
            targets,
            m.rope_cos,
            m.rope_sin,
            steps=60,
            lr=5e-2,
            device="cpu",
        )
        self.assertLess(res["final_kl"], res["init_kl"])
        self.assertGreater(res["kl_reduction_pct"], 10.0)

    def test_sublayer_functional_cholesky_exact_fit_and_zero_wrappers(self) -> None:
        torch.manual_seed(21)
        d_m, d_ff = 24, 48
        m = build_15m_v2_transformer(vocab_size=64, d_model=d_m, n_layers=1, n_heads=4, d_ff=d_ff, max_seq_len=16)
        base_params = sum(p.numel() for p in m.parameters())
        x = torch.randn((128, d_m), dtype=torch.float64)
        # Construct true linear-in-H target from two donors whose combined neurons fill d_ff
        g1 = torch.randn((24, d_m), dtype=torch.float64) * 0.2
        u1 = torch.randn((24, d_m), dtype=torch.float64) * 0.2
        g2 = torch.randn((24, d_m), dtype=torch.float64) * 0.2
        u2 = torch.randn((24, d_m), dtype=torch.float64) * 0.2
        h_all = F.silu(x @ torch.cat([g1, g2], dim=0).T) * (x @ torch.cat([u1, u2], dim=0).T)
        w_true = torch.randn((d_ff, d_m), dtype=torch.float64) * 0.1
        delta_mlp = h_all @ w_true

        diag = compile_sublayer_functional_cholesky(
            layer_mod=m.layers[0],
            x_attn_pre_norm=x.float(),
            student_attn_probs=None,
            x_attn_seq_norm=None,
            delta_attn_target=None,
            donor_v_projected=None,
            x_mlp_pre_norm=x.float(),
            delta_mlp_target=delta_mlp.float(),
            donor_gate_projected=[g1.float(), g2.float()],
            donor_up_projected=[u1.float(), u2.float()],
            ridge_rel_lam=1e-6,
            target_branch_std_ratio=0.25,
        )
        self.assertLess(diag["mlp_rel_err"], 1e-2)
        self.assertEqual(diag["mlp_neurons_per_donor"], [24, 24])
        self.assertEqual(sum(p.numel() for p in m.parameters()), base_params)

    def test_spectral_floor_and_induction_score(self) -> None:
        torch.manual_seed(33)
        ref = build_15m_v2_transformer(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
        with torch.no_grad():
            ref.layers[0].mlp.down_proj.weight.mul_(3.0)
        floor = make_spectral_transplant_floor(ref, ref, seed=42)
        s_ref = torch.linalg.svdvals(ref.layers[0].mlp.down_proj.weight.double())
        s_fl = torch.linalg.svdvals(floor.layers[0].mlp.down_proj.weight.double())
        self.assertLess(float((s_ref - s_fl).abs().max().item()), 1e-5)
        self.assertFalse(torch.allclose(ref.layers[0].mlp.down_proj.weight, floor.layers[0].mlp.down_proj.weight))
        self.assertIs(floor.tok_emb.weight, floor.lm_head.weight)

        ind = measure_induction_head_score(floor, vocab_size=64, device="cpu", n_seqs=8, half_len=8)
        self.assertTrue(math.isfinite(ind["first_half_nll"]))
        self.assertTrue(math.isfinite(ind["second_half_nll"]))

    def test_kwargs_only_attention_pre_hook(self) -> None:
        class _KwargsAttn(torch.nn.Module):
            def forward(self, *, hidden_states: torch.Tensor) -> torch.Tensor:
                return hidden_states * 2.0

        class _MockLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _KwargsAttn()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.self_attn(hidden_states=x)

        layer = _MockLayer()
        captured: dict[str, torch.Tensor] = {}

        def _pre_hook(_mod, inp, kwargs):
            x = inp[0] if len(inp) > 0 else kwargs.get("hidden_states")
            if x is None:
                for val in kwargs.values():
                    if isinstance(val, torch.Tensor):
                        x = val
                        break
            self.assertIsNotNone(x)
            captured["x_attn"] = x[0].detach()

        h = layer.self_attn.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        try:
            inp_x = torch.randn((1, 5, 8))
            _ = layer(inp_x)
        finally:
            h.remove()

        self.assertIn("x_attn", captured)
        self.assertTrue(torch.allclose(captured["x_attn"], inp_x[0]))

    def test_qk_compile_restores_all_requires_grad_and_bounds_std(self) -> None:
        torch.manual_seed(55)
        m = build_15m_v2_transformer(vocab_size=64, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_seq_len=32)
        lyr = m.layers[0]
        for p in lyr.parameters():
            p.requires_grad_(True)
        init_q_std = float(lyr.self_attn.q_proj.weight.detach().std().item())
        init_k_std = float(lyr.self_attn.k_proj.weight.detach().std().item())

        x_in = [torch.randn((1, 10, 32)), torch.randn((1, 10, 32))]
        word_idxs = [list(range(1, 9)), list(range(1, 9))]
        # Sharp one-hot prev-token target encourages large Q/K norms if unbounded
        tgt = []
        for _ in range(2):
            mat = torch.zeros((4, 8, 8), dtype=torch.float32)
            mat[:, 0, 0] = 1.0
            for r in range(1, 8):
                mat[:, r, r - 1] = 1.0
            tgt.append(mat)

        res = compile_attention_qk_bottom_up(
            lyr,
            x_in,
            word_idxs,
            tgt,
            m.rope_cos,
            m.rope_sin,
            steps=40,
            lr=5e-2,
            max_std_mult=2.5,
            device="cpu",
        )
        # EVERY parameter in the layer MUST remain trainable!
        frozen = [name for name, p in lyr.named_parameters() if not p.requires_grad]
        self.assertEqual(frozen, [], f"Frozen params left after Q/K compile: {frozen}")
        self.assertLessEqual(res["q_std"], 2.5 * init_q_std + 1e-4)
        self.assertLessEqual(res["k_std"], 2.5 * init_k_std + 1e-4)


if __name__ == "__main__":
    unittest.main()
