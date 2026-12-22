"""Offline unit tests for FoldBank alignment, projection, LR scaling, and exact folding."""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from foldbank import (
    FoldBankConfig,
    FoldBankLinear,
    OrthogonalMap,
    align_hidden_states_procrustes,
    attach_foldbank,
    build_15m_transformer,
    build_15m_v2_transformer,
    build_foldbank_param_groups,
    donor_weight_shares,
    extract_donor_block_weights,
    fold_model,
    load_donor_bank_safetensors,
    make_random_orthogonal_control,
    make_shuffled_projection_control,
    project_donor_block_all7,
    project_donor_linear_weights,
    project_weight_matrix,
    save_donor_bank_safetensors,
    set_eval_weight_cache,
    verify_exact_fold,
    warm_start_model_from_banks,
    word_ending_token_indices,
)


class _DummyWordTokenizer:
    """Coarse word-level tokenizer."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for tok in re.findall(r"\S+", text):
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab) + 1
            ids.append(self._vocab[tok])
        return ids


class _DummyCharChunkTokenizer:
    """Fine 2-character subword tokenizer splitting every word differently."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        for i in range(0, len(text), 2):
            chunk = text[i : i + 2]
            out.append(sum(ord(c) for c in chunk) + 1)
        return out


class TestFoldBank(unittest.TestCase):
    def test_word_ending_alignment_different_tokenizers(self) -> None:
        text = "Medicare LCD coverage requires documented clinical neuropathy prior to treatment."
        tok_a = _DummyWordTokenizer()
        tok_b = _DummyCharChunkTokenizer()
        ids_a, ends_a = word_ending_token_indices(text, tok_a)
        ids_b, ends_b = word_ending_token_indices(text, tok_b)
        self.assertGreater(len(ids_b), len(ids_a))
        self.assertEqual([w for _, w, _ in ends_a], [w for _, w, _ in ends_b])

        torch.manual_seed(7)
        t_words, d_a, d_m = 64, 24, 32
        h_anchor = torch.randn((t_words, d_a), dtype=torch.float64)
        q_true, _ = torch.linalg.qr(torch.randn((d_m, d_a), dtype=torch.float64))
        # h_donor lives in a rotated + shifted larger space: h_anchor @ q_true.T
        h_donor = h_anchor @ q_true.T + 0.35

        r_m, diag = align_hidden_states_procrustes(h_anchor, h_donor)
        self.assertEqual(tuple(r_m.shape), (d_a, d_m))
        self.assertGreater(diag["mean_cosine_after"], 0.999)
        self.assertLess(diag["orthogonality_error"], 1e-10)

    def test_step_zero_identity(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(16, 16, bias=True, dtype=torch.float64)
        base_copy = copy.deepcopy(base)
        donor = torch.randn((16, 16), dtype=torch.float64)
        wrapped = FoldBankLinear(base_copy, [donor])
        x = torch.randn((4, 16), dtype=torch.float64)
        diff = (wrapped(x) - base(x)).abs().max().item()
        self.assertEqual(diff, 0.0)

    def test_exact_fold_fp64_fp32_and_lora(self) -> None:
        for dtype, atol in ((torch.float64, 1e-10), (torch.float32, 1e-5)):
            with self.subTest(dtype=dtype):
                torch.manual_seed(11)
                model = nn.Sequential(nn.Linear(24, 24, bias=True, dtype=dtype))
                base_params = sum(p.numel() for p in model.parameters())
                donors = [
                    {"0": torch.randn((24, 24), dtype=dtype)},
                    {"0": torch.randn((24, 24), dtype=dtype)},
                ]
                cfg = FoldBankConfig(
                    target_modules=("0",),
                    freeze_base=True,
                    lora_r=4,
                    lora_alpha=16,
                )
                attach_foldbank(model, donors, cfg)
                wrapped: FoldBankLinear = model[0]  # type: ignore[assignment]
                with torch.no_grad():
                    wrapped.alpha.uniform_(-0.5, 0.5)
                    wrapped.s_in.uniform_(0.7, 1.3)
                    wrapped.s_out.uniform_(0.7, 1.3)
                    wrapped.g.fill_(0.85)
                    wrapped.lora_B.uniform_(-0.2, 0.2)
                    wrapped.layer_rotation.skew_raw.uniform_(-0.3, 0.3)
                    wrapped.donor_rotations[0].skew_raw.uniform_(-0.3, 0.3)

                unfolded = copy.deepcopy(model)
                folded = fold_model(model, in_place=False)
                x = torch.randn((3, 24), dtype=dtype)
                receipt = verify_exact_fold(
                    unfolded, folded, x, base_param_count=base_params, atol=atol, bench_iters=2
                )
                self.assertTrue(receipt["exact_fold_pass"])
                self.assertEqual(receipt["extra_params_after_fold"], 0)
                self.assertLess(receipt["max_abs_diff"], atol)
                if dtype == torch.float32:
                    # Eval-mode float64 weight path must match folded float32 to tight fp32 precision
                    self.assertLess(receipt["max_abs_diff"], 1e-6)

    def test_lr_scaling_inv_m_vs_fixed(self) -> None:
        torch.manual_seed(2)
        m1 = nn.Sequential(nn.Linear(16, 16, bias=False))
        donors = [{"0": torch.randn((16, 16))} for _ in range(11)]
        attach_foldbank(m1, donors, FoldBankConfig(target_modules=("0",)))

        groups_inv = build_foldbank_param_groups(m1, base_lr=1e-3, bank_lr=1.1e-2, lr_scale_mode="inv_m")
        groups_fix = build_foldbank_param_groups(m1, base_lr=1e-3, bank_lr=1.1e-2, lr_scale_mode="fixed")

        bank_inv = [g for g in groups_inv if g["group"] == "foldbank"][0]
        bank_fix = [g for g in groups_fix if g["group"] == "foldbank"][0]
        self.assertAlmostEqual(bank_inv["lr"], 1.1e-2 / 11.0, places=9)
        self.assertAlmostEqual(bank_fix["lr"], 1.1e-2, places=9)

    def test_random_orthogonal_and_projection_controls(self) -> None:
        torch.manual_seed(5)
        r_m = torch.linalg.svd(torch.randn((16, 24), dtype=torch.float64), full_matrices=False)[0]
        r_m = r_m @ torch.linalg.svd(torch.randn((16, 24), dtype=torch.float64), full_matrices=False)[2]
        w_sq = torch.randn((24, 24), dtype=torch.float64)
        w_dn = torch.randn((24, 48), dtype=torch.float64)

        d_sq = project_weight_matrix(w_sq, r_m, target_shape=(16, 16))
        d_dn = project_weight_matrix(w_dn, r_m, target_shape=(16, 32))
        self.assertEqual(tuple(d_sq.shape), (16, 16))
        self.assertEqual(tuple(d_dn.shape), (16, 32))

        d_rand = make_random_orthogonal_control(d_dn, seed=99)
        self.assertEqual(tuple(d_rand.shape), (16, 32))
        norm_real = torch.linalg.norm(d_dn).item()
        norm_rand = torch.linalg.norm(d_rand).item()
        self.assertAlmostEqual(norm_real, norm_rand, places=5)

        d_shuf = make_shuffled_projection_control(w_sq, r_m, target_shape=(16, 16), seed=99)
        self.assertEqual(tuple(d_shuf.shape), (16, 16))
        self.assertGreater((d_sq - d_shuf).abs().max().item(), 1e-3)

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "bank.safetensors"
            sd = {"layer.0": d_sq}
            proj = project_donor_linear_weights(
                sd, torch.eye(16, dtype=torch.float64), {"target.0": ("layer.0", (16, 16), "square_residual")}
            )
            digest = save_donor_bank_safetensors(proj, out_path, metadata={"donor": "test"})
            self.assertEqual(len(digest), 64)
            loaded = load_donor_bank_safetensors(out_path)
            self.assertIn("target.0", loaded)

    def test_track_a_15m_param_count_and_dry_run(self) -> None:
        torch.manual_seed(42)
        model = build_15m_transformer(vocab_size=50257, max_seq_len=64)
        base_params = sum(p.numel() for p in model.parameters())
        self.assertGreaterEqual(base_params, 15_000_000)
        self.assertLessEqual(base_params, 16_500_000)

        # Attach 2 synthetic donor banks on o_proj & down_proj
        donors = [
            {
                f"layers.{i}.{grp}.{sub}": torch.randn_like(getattr(getattr(model.layers[i], grp), sub).weight) * 0.02
                for i in range(4)
                for grp, sub in (("self_attn", "o_proj"), ("mlp", "down_proj"))
            }
            for _ in range(2)
        ]
        attach_foldbank(model, donors, FoldBankConfig(target_modules=("o_proj", "down_proj")))
        opt = torch.optim.AdamW(build_foldbank_param_groups(model, base_lr=3e-4, bank_lr=1e-2))

        x = torch.randint(0, 50257, (2, 16))
        for _ in range(3):
            opt.zero_grad()
            out = model(x, labels=x)
            out["loss"].backward()
            opt.step()

        shares = donor_weight_shares(model, donor_names=["d0", "d1"])
        self.assertAlmostEqual(sum(v["frobenius_share"] for v in shares.values()), 1.0, places=5)

        unfolded = copy.deepcopy(model)
        folded = fold_model(model, in_place=False)
        receipt = verify_exact_fold(
            unfolded, folded, {"input_ids": x}, base_param_count=base_params, atol=1e-5, bench_iters=2
        )
        self.assertTrue(receipt["exact_fold_pass"])

    def test_householder_orthogonality_2048(self) -> None:
        torch.manual_seed(17)
        omap = OrthogonalMap(2048, cayley_max_dim=512, householder_pairs=8)
        q0 = omap.as_matrix(dtype=torch.float64)
        eye = torch.eye(2048, dtype=torch.float64)
        self.assertLess(torch.linalg.norm(q0 - eye).item(), 1e-6)

        with torch.no_grad():
            omap.v_a.add_(torch.randn_like(omap.v_a) * 0.25)
        q1 = omap.as_matrix(dtype=torch.float64)
        ortho_err = torch.linalg.norm(q1.T @ q1 - eye).item()
        self.assertLess(ortho_err, 1e-5)

        x = torch.randn((2048, 8), dtype=torch.float64)
        diff = (omap.apply_left(x) - q1 @ x).abs().max().item()
        self.assertLess(diff, 1e-6)

    def test_eval_weight_cache_matches_uncached(self) -> None:
        torch.manual_seed(19)
        model = nn.Sequential(nn.Linear(24, 24, bias=True, dtype=torch.float32))
        donors = [{"0": torch.randn((24, 24), dtype=torch.float32)} for _ in range(2)]
        attach_foldbank(model, donors, FoldBankConfig(target_modules=("0",), lora_r=4, lora_alpha=16))
        wrapped: FoldBankLinear = model[0]  # type: ignore[assignment]
        with torch.no_grad():
            wrapped.alpha.uniform_(-0.4, 0.4)
            wrapped.lora_B.uniform_(-0.2, 0.2)

        model.eval()
        x = torch.randn((3, 24), dtype=torch.float32)
        with torch.no_grad():
            uncached_out = model(x)
            set_eval_weight_cache(model, True)
            self.assertIsNotNone(wrapped._cached_eval_weight)
            cached_out = model(x)
            set_eval_weight_cache(model, False)
            self.assertIsNone(wrapped._cached_eval_weight)

        self.assertEqual((uncached_out - cached_out).abs().max().item(), 0.0)

    def test_track_b_verifier_json_schema(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        verifier = repo_root / "cms_verifier" / "score_submission.py"
        gold = repo_root / "cms_verifier" / "gold_eval_36.jsonl"
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "verifier.json"
            subprocess.run(
                [
                    sys.executable,
                    str(verifier),
                    "--gold",
                    str(gold),
                    "--baseline",
                    "header_echo",
                    "--out",
                    str(out_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            data = json.loads(out_json.read_text(encoding="utf-8"))

        for key in (
            "headline_cleaned_32_strict",
            "headline_cleaned_32_fence_stripped",
            "cleaned_32_by_stratum_fence_stripped",
            "frozen_36_strict",
            "integrity_locks",
        ):
            self.assertIn(key, data)
        for metric_key in ("clause_only_composite_f1", "clause_only_row_ci95", "mean_total_reward", "pass_at_1_rate"):
            self.assertIn(metric_key, data["headline_cleaned_32_strict"])
            self.assertIn(metric_key, data["frozen_36_strict"])

    def test_eval_weight_cache_bias_dtype_and_train_invalidation(self) -> None:
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(16, 16, bias=True, dtype=torch.float32))
        attach_foldbank(m, [{"0": torch.randn((16, 16), dtype=torch.float32)}], FoldBankConfig(target_modules=("0",), lora_r=4))
        m.eval()
        x64 = torch.randn((2, 16), dtype=torch.float64)
        with torch.no_grad():
            uncached_64 = m(x64)
            set_eval_weight_cache(m, True)
            cached_64 = m(x64)
        self.assertLess((uncached_64 - cached_64).abs().max().item(), 1e-5)

        # Switching to train() must invalidate stale cached weights
        m.train()
        self.assertIsNone(m[0]._cached_eval_weight)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        x32 = torch.randn((2, 16), dtype=torch.float32)
        opt.zero_grad()
        m(x32).pow(2).sum().backward()
        opt.step()

        m.eval()
        unfolded = copy.deepcopy(m)
        folded = fold_model(m, in_place=False)
        receipt = verify_exact_fold(unfolded, folded, x32, base_param_count=16 * 16 + 16, atol=1e-5, bench_iters=1)
        self.assertTrue(receipt["exact_fold_pass"])

    def test_verify_exact_fold_rejects_nan_logits(self) -> None:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 8, bias=False))
        base_params = sum(p.numel() for p in model.parameters())
        attach_foldbank(model, [{"0": torch.randn((8, 8))}], FoldBankConfig(target_modules=("0",)))
        with torch.no_grad():
            model[0].alpha.fill_(float("nan"))
        unfolded = copy.deepcopy(model)
        folded = fold_model(model, in_place=False)
        with self.assertRaises(AssertionError):
            verify_exact_fold(unfolded, folded, torch.randn((2, 8)), base_param_count=base_params, atol=1e-5, bench_iters=1)

    def test_word_ending_omits_truncated_boundary_word(self) -> None:
        class _TruncFastTok:
            def __call__(
                self,
                text: str,
                return_offsets_mapping: bool = False,
                add_special_tokens: bool = False,
                truncation: bool = False,
                max_length: int = 512,
            ) -> dict:
                del add_special_tokens
                ids: list[int] = []
                offsets: list[tuple[int, int]] = []
                i = 0
                while i < len(text):
                    if text[i].isspace():
                        i += 1
                        continue
                    j = i
                    while j < len(text) and not text[j].isspace():
                        j += 1
                    for k in range(i, j, 3):
                        ids.append(k + 1)
                        offsets.append((k, min(k + 3, j)))
                    i = j
                if truncation:
                    ids = ids[:max_length]
                    offsets = offsets[:max_length]
                out: dict = {"input_ids": ids}
                if return_offsets_mapping:
                    out["offset_mapping"] = offsets
                return out

        _ids, word_ends = word_ending_token_indices("alpha supercalifragilistic", _TruncFastTok(), max_length=4)
        self.assertEqual(word_ends, [(0, "alpha", 1)])

    def test_audit_public_repo_catches_case_variants_paths_and_ignored(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            scratch = Path(td)
            subprocess.run(["git", "init", "-q", str(scratch)], check=True)
            (scratch / "scripts").mkdir()
            shutil.copy2(repo_root / "scripts" / "audit_public_repo.py", scratch / "scripts" / "audit_public_repo.py")
            shutil.copy2(repo_root / "DONORS.md", scratch / "DONORS.md")
            shutil.copy2(repo_root / ".gitignore", scratch / ".gitignore")
            import importlib.util
            spec = importlib.util.spec_from_file_location("audit_public_repo_mod", repo_root / "scripts" / "audit_public_repo.py")
            assert spec and spec.loader
            audit_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(audit_mod)
            tok_a, tok_b = audit_mod.FORBIDDEN_TOKENS[-1], audit_mod.FORBIDDEN_TOKENS[-3]
            (scratch / "LEAK.yaml").write_text(f"tool: {tok_a}\n", encoding="utf-8")
            (scratch / "dist").mkdir()
            (scratch / "dist" / "tracked.txt").write_text(f"{tok_b}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(scratch), "add", "LEAK.yaml", "DONORS.md", ".gitignore"], check=True)
            subprocess.run(["git", "-C", str(scratch), "add", "-f", "dist/tracked.txt"], check=True)
            proc = subprocess.run(
                [sys.executable, str(scratch / "scripts" / "audit_public_repo.py")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("LEAK.yaml", proc.stderr)
            self.assertIn("dist/tracked.txt", proc.stderr)

    def test_sink_newline_and_whitened_procrustes(self) -> None:
        tok_fast = _DummyCharChunkTokenizer()
        ids_plain, ends_plain = word_ending_token_indices("alpha beta", tok_fast, prepend_sink_newline=False)
        ids_sink, ends_sink = word_ending_token_indices("alpha beta", tok_fast, prepend_sink_newline=True)
        self.assertEqual([w for _, w, _ in ends_plain], ["alpha", "beta"])
        self.assertEqual([w for _, w, _ in ends_sink], ["alpha", "beta"])
        self.assertEqual(len(ids_sink), 6)  # "\nalpha beta" -> 11 chars -> 6 chunks of 2 chars
        self.assertEqual(ends_sink[0][2], 2)  # "\na", "lp", "ha" -> index 2

        torch.manual_seed(21)
        t_words, d_a, d_m = 96, 16, 20
        h_a = torch.randn((t_words, d_a), dtype=torch.float64)
        q_rot, _ = torch.linalg.qr(torch.randn((d_m, d_a), dtype=torch.float64))
        h_m = h_a @ q_rot.T
        # Inject a massive outlier axis (simulating Qwen2.5 no-BOS position-0 attention sink)
        sink_dir = torch.zeros(d_m, dtype=torch.float64)
        sink_dir[-1] = 1.0
        outlier = torch.randn((t_words, 1), dtype=torch.float64) * 50.0
        h_m = h_m + outlier * sink_dir

        r_w, diag_w = align_hidden_states_procrustes(h_a, h_m, whiten_alpha=1.0, whiten_gamma=1e-2)
        self.assertEqual(tuple(r_w.shape), (d_a, d_m))
        self.assertLess(diag_w["pr_donor"], 1.5)
        self.assertGreater(diag_w["cka_after_whitened"], 0.80)
        self.assertLess(diag_w["orthogonality_error"], 1e-10)

    def test_extract_and_project_all7_fused_and_warmstart(self) -> None:
        torch.manual_seed(33)
        # Simulated fused layer (e.g. Phi-3.5-mini qkv_proj + gate_up_proj) with GQA
        d_m, n_h_m, n_kv_m, d_ff_m = 32, 4, 2, 48
        hd_m = d_m // n_h_m
        fused_layer = nn.Module()
        fused_layer.self_attn = nn.Module()
        fused_layer.self_attn.qkv_proj = nn.Linear(d_m, n_h_m * hd_m + 2 * n_kv_m * hd_m, bias=False)
        fused_layer.self_attn.o_proj = nn.Linear(n_h_m * hd_m, d_m, bias=False)
        fused_layer.mlp = nn.Module()
        fused_layer.mlp.gate_up_proj = nn.Linear(d_m, 2 * d_ff_m, bias=False)
        fused_layer.mlp.down_proj = nn.Linear(d_ff_m, d_m, bias=False)
        cfg_ns = type("Cfg", (), {"hidden_size": d_m, "num_attention_heads": n_h_m, "num_key_value_heads": n_kv_m})()

        blk = extract_donor_block_weights(fused_layer, cfg_ns)
        self.assertEqual(
            set(blk.keys()),
            {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"},
        )
        r_m = torch.linalg.qr(torch.randn((d_m, 24), dtype=torch.float64))[0].T  # [24, 32]
        target_dims = {"d_model": 24, "q_out_dim": 24, "kv_out_dim": 12, "d_ff": 32, "n_heads": 4, "n_kv_heads": 2}
        proj = project_donor_block_all7(blk, r_m, target_dims, donor_n_heads=n_h_m, donor_n_kv_heads=n_kv_m, save_dtype=torch.float32)
        self.assertEqual(tuple(proj["q_proj"].shape), (24, 24))
        self.assertEqual(tuple(proj["k_proj"].shape), (12, 24))
        self.assertEqual(tuple(proj["o_proj"].shape), (24, 24))
        self.assertEqual(tuple(proj["gate_proj"].shape), (32, 24))
        self.assertEqual(tuple(proj["down_proj"].shape), (24, 32))

        # Verify v2 15.79M parameter budget puts ~80.1% inside hooked Transformer layers
        v2_full = build_15m_v2_transformer()
        total_v2 = sum(p.numel() for p in v2_full.parameters())
        self.assertGreater(total_v2, 15_500_000)
        self.assertLess(total_v2, 16_000_000)
        linear_v2 = sum(
            m.weight.numel()
            for n, m in v2_full.named_modules()
            if isinstance(m, nn.Linear) and n.split(".")[-1] in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        )
        self.assertGreater(linear_v2 / total_v2, 0.79)

        # Verify warm-start + attach_foldbank + bfloat16/fp32 training + exact float64 fold
        small = build_15m_v2_transformer(vocab_size=128, d_model=24, n_layers=2, n_heads=4, d_ff=32, max_seq_len=32)
        base_p = sum(p.numel() for p in small.parameters())
        all7 = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        banks = [
            {
                f"layers.{l}.{grp}.{p}": proj[p].clone()
                for l in range(2)
                for grp, p in (
                    ("self_attn", "q_proj"),
                    ("self_attn", "k_proj"),
                    ("self_attn", "v_proj"),
                    ("self_attn", "o_proj"),
                    ("mlp", "gate_proj"),
                    ("mlp", "up_proj"),
                    ("mlp", "down_proj"),
                )
            }
            for _ in range(2)
        ]
        # Match k/v shapes on tiny symmetric test model (n_kv = 4 -> 24)
        for b in banks:
            for l in range(2):
                b[f"layers.{l}.self_attn.k_proj"] = torch.randn(24, 24)
                b[f"layers.{l}.self_attn.v_proj"] = torch.randn(24, 24)
        ws = warm_start_model_from_banks(small, banks, target_modules=all7, init_std=0.02)
        self.assertEqual(ws["warm_started_modules"], 14)
        attached = attach_foldbank(small, banks, FoldBankConfig(target_modules=all7))
        self.assertEqual(len(attached), 14)
        for m in small.modules():
            if isinstance(m, FoldBankLinear):
                with torch.no_grad():
                    m.alpha.fill_(0.15)
        unfolded = copy.deepcopy(small)
        folded = fold_model(small, in_place=False)
        sample_ids = torch.randint(0, 128, (2, 16))
        rep = verify_exact_fold(unfolded, folded, {"input_ids": sample_ids}, base_param_count=base_p, atol=1e-5, bench_iters=2)
        self.assertTrue(rep["exact_fold_pass"])
        self.assertEqual(rep["extra_params_after_fold"], 0)

    def test_bfloat16_cayley_and_householder_forward_backward(self) -> None:
        torch.manual_seed(41)
        # Layer 0: out=256 (<= cayley_max_dim=512 -> Cayley solve); Layer 1: out=600 (> 512 -> Householder)
        model = nn.Sequential(
            nn.Linear(256, 256, bias=False, dtype=torch.bfloat16),
            nn.Linear(256, 600, bias=False, dtype=torch.bfloat16),
        )
        base_params = sum(p.numel() for p in model.parameters())
        donors = [
            {"0": torch.randn((256, 256), dtype=torch.bfloat16), "1": torch.randn((600, 256), dtype=torch.bfloat16)},
            {"0": torch.randn((256, 256), dtype=torch.bfloat16), "1": torch.randn((600, 256), dtype=torch.bfloat16)},
        ]
        attach_foldbank(model, donors, FoldBankConfig(target_modules=("0", "1")))
        x = torch.randn((4, 256), dtype=torch.bfloat16)
        model.train()
        out = model(x)
        loss = out.float().pow(2).mean()
        loss.backward()

        for mod in model.modules():
            if isinstance(mod, FoldBankLinear):
                self.assertIsNotNone(mod.alpha.grad)
                self.assertTrue(torch.isfinite(mod.alpha.grad).all())
                if mod.layer_rotation is not None and mod.layer_rotation.mode == "cayley":
                    self.assertIsNotNone(mod.layer_rotation.skew_raw.grad)
                    self.assertTrue(torch.isfinite(mod.layer_rotation.skew_raw.grad).all())

        unfolded = copy.deepcopy(model)
        folded = fold_model(model, in_place=False)
        rep = verify_exact_fold(unfolded, folded, x, base_param_count=base_params, atol=1e-2, bench_iters=2)
        self.assertTrue(rep["exact_fold_pass"])
        self.assertEqual(rep["extra_params_after_fold"], 0)

    def test_woodbury_orthogonality_batched_bfloat16_and_exact_fold(self) -> None:
        from foldbank.bank import _apply_woodbury_batch_sum

        torch.manual_seed(53)
        eye32 = torch.eye(32, dtype=torch.float64)
        omap = OrthogonalMap(32, ortho_mode="woodbury", woodbury_rank=8)
        q0 = omap.as_matrix(dtype=torch.float64)
        self.assertLess((q0 - eye32).abs().max().item(), 1e-12)

        with torch.no_grad():
            omap.u_a.add_(torch.randn_like(omap.u_a) * 0.15)
        q1 = omap.as_matrix(dtype=torch.float64)
        self.assertLess((q1.T @ q1 - eye32).abs().max().item(), 1e-12)

        rots = [OrthogonalMap(32, ortho_mode="woodbury", woodbury_rank=8) for _ in range(4)]
        with torch.no_grad():
            for r_m in rots:
                r_m.u_a.add_(torch.randn_like(r_m.u_a) * 0.2)
        scaled = torch.randn((4, 32, 16), dtype=torch.float64)
        batched = _apply_woodbury_batch_sum(rots, scaled)
        seq = sum((rots[m].apply_left(scaled[m]) for m in range(4)), torch.zeros((32, 16), dtype=torch.float64))
        self.assertLess((batched - seq).abs().max().item(), 1e-12)

        model = nn.Sequential(
            nn.Linear(256, 256, bias=False, dtype=torch.bfloat16),
            nn.Linear(256, 600, bias=False, dtype=torch.bfloat16),
        )
        base_params = sum(p.numel() for p in model.parameters())
        donors = [
            {"0": torch.randn((256, 256), dtype=torch.bfloat16), "1": torch.randn((600, 256), dtype=torch.bfloat16)},
            {"0": torch.randn((256, 256), dtype=torch.bfloat16), "1": torch.randn((600, 256), dtype=torch.bfloat16)},
        ]
        attach_foldbank(model, donors, FoldBankConfig(target_modules=("0", "1"), ortho_mode="woodbury", woodbury_rank=8))
        x = torch.randn((4, 256), dtype=torch.bfloat16)
        model.train()
        out = model(x)
        loss = out.float().pow(2).mean()
        loss.backward()

        for mod in model.modules():
            if isinstance(mod, FoldBankLinear):
                self.assertIsNotNone(mod.alpha.grad)
                self.assertTrue(torch.isfinite(mod.alpha.grad).all())
                self.assertIsNotNone(mod.layer_rotation.u_a.grad)
                self.assertIsNotNone(mod.layer_rotation.u_b.grad)
                self.assertTrue(torch.isfinite(mod.layer_rotation.u_a.grad).all())
                self.assertTrue(torch.isfinite(mod.layer_rotation.u_b.grad).all())

        unfolded = copy.deepcopy(model)
        folded = fold_model(model, in_place=False)
        rep = verify_exact_fold(unfolded, folded, x, base_param_count=base_params, atol=1e-2, bench_iters=2)
        self.assertTrue(rep["exact_fold_pass"])
        self.assertEqual(rep["extra_params_after_fold"], 0)

    def test_woodbury_autocast_solve_stays_float32(self) -> None:
        from unittest.mock import patch

        torch.manual_seed(61)
        all7 = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        model = build_15m_v2_transformer(vocab_size=128, d_model=24, n_layers=2, n_heads=4, d_ff=32, max_seq_len=32)
        banks = [
            {
                n: torch.randn_like(mod.weight) * 0.02
                for n, mod in model.named_modules()
                if isinstance(mod, nn.Linear) and n.split(".")[-1] in all7
            }
            for _ in range(2)
        ]
        attach_foldbank(model, banks, FoldBankConfig(target_modules=all7, ortho_mode="woodbury", woodbury_rank=8))

        orig_solve = torch.linalg.solve
        seen_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

        def _spy_solve(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
            seen_dtypes.append((a.dtype, b.dtype))
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(a.dtype, torch.float32)
            return orig_solve(a, b, *args, **kwargs)

        x = torch.randint(0, 128, (2, 16))
        model.train()
        with patch("torch.linalg.solve", side_effect=_spy_solve):
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out = model(x, labels=x)
                out["loss"].backward()

        self.assertGreater(len(seen_dtypes), 0)


    def test_evaluate_ppl_token_weighted_across_batch_sizes(self) -> None:
        from colab.run_track_a_v3 import build_15m_v2_transformer, evaluate_ppl_and_bpb

        torch.manual_seed(7)
        m = build_15m_v2_transformer(vocab_size=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=16)
        blocks = torch.randint(0, 64, (5, 16))
        ppl_b2, bpb_b2 = evaluate_ppl_and_bpb(m, blocks, 128, "cpu", batch_size=2)
        ppl_b3, bpb_b3 = evaluate_ppl_and_bpb(m, blocks, 128, "cpu", batch_size=3)
        ppl_b5, bpb_b5 = evaluate_ppl_and_bpb(m, blocks, 128, "cpu", batch_size=5)
        self.assertAlmostEqual(ppl_b2, ppl_b5, places=4)
        self.assertAlmostEqual(ppl_b3, ppl_b5, places=4)
        self.assertAlmostEqual(bpb_b2, bpb_b5, places=5)
        self.assertAlmostEqual(bpb_b3, bpb_b5, places=5)

    def test_build_report_and_claims_are_dynamic_and_synced(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        rep = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "build_report.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(rep.returncode, 0, rep.stderr + rep.stdout)
        clm = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "build_claims.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(clm.returncode, 0, clm.stderr + clm.stdout)

    def test_single_donor_gcca_and_paired_mcnemar_norm_match(self) -> None:
        from colab.run_track_b_v4 import compute_paired_stats
        from foldbank.compile_v3 import solve_maxvar_gcca

        torch.manual_seed(11)
        g, projs, diag = solve_maxvar_gcca([torch.randn(80, 32)], target_dim=16)
        self.assertEqual(tuple(g.shape), (80, 16))
        self.assertEqual(len(projs), 1)
        self.assertEqual(diag["num_donors"], 1)

        # Identical vectors -> p=1.0, delta=0.0
        same = compute_paired_stats([True, False, True], [True, False, True], n_boot=300)
        self.assertEqual(same["mcnemar_exact_p"], 1.0)
        self.assertEqual(same["delta_pp"], 0.0)

        # Strong discordant win (10 arm-only, 0 base-only) -> p = 2/1024 = 0.001953125
        a = [True] * 10 + [False] * 2
        b = [False] * 10 + [False] * 2
        win = compute_paired_stats(a, b, n_boot=500)
        self.assertEqual(win["b_arm_only"], 10)
        self.assertEqual(win["c_base_only"], 0)
        self.assertAlmostEqual(win["mcnemar_exact_p"], 2.0 / 1024.0, places=6)
        self.assertGreater(win["ci95_low_pp"], 0.0)


if __name__ == "__main__":
    unittest.main()
