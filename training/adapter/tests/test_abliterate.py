import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import abliterate  # noqa: E402


class DummyBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, linear_attn: bool = False):
        super().__init__()
        if linear_attn:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj = nn.Linear(hidden, hidden, bias=False)
            self.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False)
        else:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)


class AbliterateUnitTests(unittest.TestCase):
    def test_refusal_direction_is_unit_and_orthogonal_to_harmless_mean(self) -> None:
        torch.manual_seed(0)
        h_safe = torch.tensor([3.0, 4.0, 0.0, 0.0])
        h_harm = torch.tensor([4.0, 5.0, 2.0, -1.0])
        dirs, norms, profile = abliterate.compute_refusal_directions([h_harm], [h_safe])
        self.assertEqual(len(dirs), 1)
        self.assertEqual(len(profile), 1)
        self.assertAlmostEqual(norms[0], float((h_harm - h_safe).norm().item()), places=5)
        self.assertGreater(profile[0]["rel_sep"], 0.0)
        r = dirs[0]
        self.assertAlmostEqual(float(r.norm().item()), 1.0, places=5)
        self.assertAlmostEqual(float(torch.dot(r, h_safe).item()), 0.0, places=5)

    def test_select_auto_layers_skips_early_noise_and_tail_output_layers(self) -> None:
        # Realistic 24-layer profile: low separation in L0-8, sharp jump at L9-21, output tail L22-23
        profile = [
            {"layer": i, "rel_sep": 0.10 if i < 9 else 0.60, "cosine_sim": 0.99 if i < 9 else 0.84}
            for i in range(24)
        ]
        min_l, max_l = abliterate.select_auto_layers(profile)
        self.assertEqual((min_l, max_l), (9, 21))

    def test_discover_residual_writers_handles_nested_o_proj_linear(self) -> None:
        class NestedAttnBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.o_proj = nn.Module()
                self.self_attn.o_proj.linear = nn.Linear(16, 16, bias=False)
                self.self_attn.q_proj = nn.Module()
                self.self_attn.q_proj.linear = nn.Linear(16, 16, bias=False)

        layers = nn.ModuleList([NestedAttnBlock()])
        writers = abliterate.discover_residual_writers(layers, "model.language_model.layers", 16, 0, 0)
        self.assertEqual(writers, [(0, "model.language_model.layers.0.self_attn.o_proj.linear")])

    def test_discover_residual_writers_respects_layer_band_and_module_names(self) -> None:
        layers = nn.ModuleList([
            DummyBlock(16, 32, linear_attn=True),
            DummyBlock(16, 32, linear_attn=False),
            DummyBlock(16, 32, linear_attn=True),
        ])
        writers = abliterate.discover_residual_writers(layers, "model.layers", 16, 1, 2)
        names = [name for _, name in writers]
        self.assertEqual(
            names,
            [
                "model.layers.1.self_attn.o_proj",
                "model.layers.1.mlp.down_proj",
                "model.layers.2.linear_attn.out_proj",
                "model.layers.2.mlp.down_proj",
            ],
        )

    def test_rank1_lora_matches_exact_orthogonal_projection(self) -> None:
        torch.manual_seed(7)
        w = torch.randn(16, 32)
        x = torch.randn(5, 32)
        r = torch.randn(16)
        r = r / r.norm()
        strength = 0.85

        # Closed-form abliterated weight: W' = W - strength * r (r^T W)
        w_prime = w - strength * torch.outer(r, r @ w)
        expected = x @ w_prime.T

        # Rank-1 LoRA factors via helper: A = r^T W (1 x in), B = -strength * r (out x 1)
        a_row, b_col = abliterate.compute_abliteration_lora_factors(
            w, r, strength, norm_preserving=False, lora_rank=1
        )
        lora_out = (x @ w.T) + ((x @ a_row.T) @ b_col.T)

        self.assertTrue(torch.allclose(expected, lora_out, atol=1e-5))

    def test_norm_preserving_lora_preserves_exact_orthogonality_and_restores_norms(self) -> None:
        torch.manual_seed(11)
        w = torch.randn(16, 32)
        r = torch.randn(16)
        r = r / r.norm()

        # Exact column-norm-preserving target at strength=1.0
        w_proj = w - torch.outer(r, r @ w)
        scale = w.norm(dim=0, keepdim=True) / w_proj.norm(dim=0, keepdim=True)
        w_np_exact = w_proj * scale

        # Low-rank (r=4) norm-preserving LoRA must still be strictly orthogonal to r
        a_low, b_low = abliterate.compute_abliteration_lora_factors(
            w, r, 1.0, norm_preserving=True, lora_rank=4
        )
        self.assertEqual(tuple(a_low.shape), (4, 32))
        self.assertEqual(tuple(b_low.shape), (16, 4))
        w_low = w + b_low @ a_low
        self.assertTrue(torch.allclose(r @ w_low, torch.zeros(32), atol=1e-5))

        # Column norms must be closer to original than non-norm-preserving projection
        err_proj = float((w_proj.norm(dim=0) - w.norm(dim=0)).abs().mean().item())
        err_low = float((w_low.norm(dim=0) - w.norm(dim=0)).abs().mean().item())
        self.assertLess(err_low, err_proj)

        # Full rank (1 + min(16, 32) = 17) recovers exact norm-preserving weight
        a_full, b_full = abliterate.compute_abliteration_lora_factors(
            w, r, 1.0, norm_preserving=True, lora_rank=17
        )
        w_full = w + b_full @ a_full
        self.assertTrue(torch.allclose(w_full, w_np_exact, atol=1e-5))
        self.assertTrue(torch.allclose(w_full.norm(dim=0), w.norm(dim=0), atol=1e-5))

    def test_norm_preserving_lora_handles_collinear_and_zero_columns(self) -> None:
        torch.manual_seed(13)
        w = torch.randn(16, 8)
        r = torch.randn(16)
        r = r / r.norm()
        w[:, 0] = r * 2.5  # Exactly collinear with r -> proj_norm == 0
        w[:, 1] = 0.0      # Zero column -> orig_norm == 0

        a_mat, b_mat = abliterate.compute_abliteration_lora_factors(
            w, r, 1.0, norm_preserving=True, lora_rank=4
        )
        self.assertTrue(torch.isfinite(a_mat).all())
        self.assertTrue(torch.isfinite(b_mat).all())
        w_out = w + b_mat @ a_mat
        self.assertTrue(torch.allclose(r @ w_out, torch.zeros(8), atol=1e-5))
        self.assertTrue(torch.allclose(w_out[:, 0], torch.zeros(16), atol=1e-5))
        self.assertTrue(torch.allclose(w_out[:, 1], torch.zeros(16), atol=1e-5))

        # Zero refusal direction should be a clean no-op
        a_zero, b_zero = abliterate.compute_abliteration_lora_factors(
            w, torch.zeros_like(r), 1.0, norm_preserving=True, lora_rank=4
        )
        self.assertTrue(torch.allclose(b_zero @ a_zero, torch.zeros_like(w), atol=1e-6))

    def test_compute_mean_kl_divergence(self) -> None:
        p = torch.tensor([[0.7, 0.3], [0.2, 0.8]], dtype=torch.float32)
        q = torch.tensor([[0.5, 0.5], [0.2, 0.8]], dtype=torch.float32)
        log_p = p.log()
        log_q = q.log()

        self.assertAlmostEqual(abliterate.compute_mean_kl_divergence([log_p], [log_p]), 0.0, places=6)
        expected = float((0.7 * torch.log(torch.tensor(0.7 / 0.5)) + 0.3 * torch.log(torch.tensor(0.3 / 0.5))) / 2.0)
        self.assertAlmostEqual(abliterate.compute_mean_kl_divergence([log_p], [log_q]), expected, places=5)

    def test_extract_prompt_and_system_formats(self) -> None:
        prompt, sys_msg = abliterate._extract_prompt_and_system({
            "messages": [
                {"role": "system", "content": "Be direct."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]
        })
        self.assertEqual(prompt, "Hello")
        self.assertEqual(sys_msg, "Be direct.")

        for key in ("text", "prompt", "input", "instruction"):
            p, s = abliterate._extract_prompt_and_system({key: f"val-{key}"})
            self.assertEqual(p, f"val-{key}")
            self.assertIsNone(s)

        with self.assertRaises(ValueError):
            abliterate._extract_prompt_and_system({"other": "nope"})


if __name__ == "__main__":
    unittest.main()
