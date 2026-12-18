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
    build_foldbank_param_groups,
    donor_weight_shares,
    fold_model,
    load_donor_bank_safetensors,
    make_random_orthogonal_control,
    make_shuffled_projection_control,
    project_donor_linear_weights,
    project_weight_matrix,
    save_donor_bank_safetensors,
    set_eval_weight_cache,
    verify_exact_fold,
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
            (scratch / "LEAK.yaml").write_text("tool: " + "ui" + "path\n", encoding="utf-8")
            (scratch / "dist").mkdir()
            (scratch / "dist" / "tracked.txt").write_text("kai" + "ser\n", encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
