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

        # Rank-1 LoRA factors: A = r^T W (1 x in), B = -strength * r (out x 1)
        a_row = (r.unsqueeze(0) @ w)
        b_col = (-strength * r).unsqueeze(1)
        lora_out = (x @ w.T) + ((x @ a_row.T) @ b_col.T)

        self.assertTrue(torch.allclose(expected, lora_out, atol=1e-5))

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
