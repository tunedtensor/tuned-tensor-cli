import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import benchmark  # noqa: E402
import benchmark_sampling  # noqa: E402


class BenchmarkUnitTests(unittest.TestCase):
    def test_score_mc_batch_preserves_choice_order_and_ties(self) -> None:
        batch = [
            ("short", ["B", "A"], 0),
            ("numeric", ["1", "2", "3"], 2),
            ("tie", ["A", "C", "B", "D"], 1),
            ("wrong", ["A", "B"], 0),
        ]
        token_ids = {"A": 1, "B": 2, "C": 3, "D": 4, "1": 4, "2": 3, "3": 1}
        tokenizer = Mock(return_value={})
        tokenizer.apply_chat_template.return_value = "prompt"
        tokenizer.encode.side_effect = lambda label, *, add_special_tokens: [0, token_ids[label]]
        model = Mock()
        # Token zero would win every row if used as unmasked padding or as the label prefix.
        model.return_value.logits = torch.tensor([
            [[10.0, -4.0, -2.0, 0.0, 0.0]],
            [[10.0, 4.0, 8.0, 2.0, 1.0]],
            [[10.0, 1.0, 3.0, 3.0, 0.0]],
            [[10.0, 0.0, 1.0, 2.0, 3.0]],
        ])

        outcomes = benchmark.score_mc_batch(model, tokenizer, batch, "sys", "cpu")
        self.assertEqual(outcomes, [1, 1, 1, 0])
        self.assertEqual(tokenizer.encode.call_count, len(token_ids))

    def test_predict_mc_choices_rejects_missing_choices(self) -> None:
        batch = [("empty", [], 0), ("valid", ["A", "B"], 0)]
        with self.assertRaisesRegex(ValueError, "at least one choice"):
            benchmark._predict_mc_choices(torch.zeros(2, 3), Mock(), batch)

    def test_expand_suites_aliases_and_dedup(self) -> None:
        self.assertEqual(
            benchmark.expand_suites(["finance,commonsense"]),
            ["finance_phrasebank", "finance_mmlu_econ", "arc_challenge", "winogrande", "hellaswag"],
        )
        self.assertEqual(
            benchmark.expand_suites(["tiny"]),
            ["tiny_mmlu", "tiny_arc", "tiny_winogrande", "tiny_hellaswag"],
        )
        self.assertEqual(
            benchmark.expand_suites(["finance", "finance_phrasebank"]),
            ["finance_phrasebank", "finance_mmlu_econ"],
        )
        with self.assertRaises(ValueError):
            benchmark.expand_suites([""])

    def test_load_custom_generic_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "custom.jsonl"
            p.write_text(
                json.dumps({"prompt": "2+2?", "choices": ["3", "4"], "answer": 1}) + "\n"
                + json.dumps({"question": "Sky color?", "choices": ["Blue", "Green"], "answer": "A"}) + "\n",
                encoding="utf-8",
            )
            sys_prompt, items = benchmark.load_suite_items(str(p), None, max_examples=10, seed=42)
            self.assertIn("letter", sys_prompt.lower())
            self.assertEqual(len(items), 2)
            for prompt, labels, gold in items:
                self.assertEqual(labels, ["A", "B"])
                self.assertIn(gold, (0, 1))
                self.assertTrue(prompt.endswith("Answer:"))

    def test_load_builtin_finance_phrasebank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "fin_phrasebank_2" / "data.jsonl"
            fp.parent.mkdir(parents=True)
            fp.write_text(
                json.dumps({"sentence": "Revenue rose 20%.", "label": 2}) + "\n",
                encoding="utf-8",
            )
            _, items = benchmark.load_suite_items("finance_phrasebank", Path(tmp), max_examples=5, seed=42)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0][1], ["A", "B", "C"])
            self.assertEqual(items[0][2], 2)

    def test_tiny_benchmarks_calibration_and_scoring(self) -> None:
        cal = benchmark_sampling.load_calibration()
        for suite in ("mmlu", "arc_challenge", "winogrande", "hellaswag"):
            anchors = cal["tiny_anchors"][suite]
            self.assertEqual(len(anchors["indices"]), 100)
            self.assertEqual(len(anchors["weights"]), 100)
            self.assertAlmostEqual(sum(anchors["weights"]), 1.0, places=3)
            self.assertEqual(len(cal["irt"][suite]["a"]), len(cal["irt"][suite]["b"]))

        # Weighted anchor scoring differs from raw average when weights are non-uniform
        res = benchmark_sampling.score_tiny_anchor([1, 0], [0.8, 0.2])
        self.assertEqual(res["method"], "tiny_anchor")
        self.assertEqual(res["accuracy_pct"], 80.0)
        self.assertEqual(res["raw_accuracy_pct"], 50.0)
        self.assertEqual(res["correct"], 1)
        self.assertEqual(res["total"], 2)

    def test_load_tiny_arc_bundle_with_max_examples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arc_file = Path(tmp) / "arc_challenge" / "test.jsonl"
            arc_file.parent.mkdir(parents=True)
            rows = [
                {
                    "question": f"Q{i}?",
                    "choices": {"label": ["A", "B", "C", "D"], "text": ["1", "2", "3", "4"]},
                    "answerKey": "A",
                }
                for i in range(1172)
            ]
            arc_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            bundle = benchmark.load_suite_bundle("tiny_arc", Path(tmp), max_examples=25, seed=42)
            self.assertEqual(len(bundle.items), 25)
            self.assertIsNotNone(bundle.weights)
            self.assertEqual(len(bundle.weights or []), 25)
            self.assertAlmostEqual(sum(bundle.weights or []), 1.0, places=5)
            self.assertEqual(bundle.pool_size, 1172)

    def test_fluid_adaptive_controller_recovers_ability_and_stops_early(self) -> None:
        rng = np.random.default_rng(7)
        pool_size = 500
        a = rng.uniform(1.0, 3.0, size=pool_size)
        b = rng.normal(0.0, 1.5, size=pool_size)
        true_theta = 0.85
        true_probs = 1.0 / (1.0 + np.exp(-(a * true_theta - b)))
        true_acc = float(np.mean(true_probs)) * 100.0

        controller = benchmark_sampling.FluidAdaptiveController(
            pool_size,
            a=a,
            b=b,
            min_examples=24,
            max_examples=120,
            target_se=0.25,
            seed=42,
        )
        while not controller.should_stop():
            batch = controller.select_next_batch(8)
            outcomes = [1 if rng.random() < true_probs[i] else 0 for i in batch]
            controller.update(batch, outcomes)

        summary = controller.summary()
        self.assertEqual(summary["method"], "adaptive_irt")
        self.assertTrue(summary["stopped_early"])
        self.assertLess(summary["total"], 120)
        self.assertLessEqual(summary["theta_se"], 0.25)
        self.assertAlmostEqual(summary["accuracy_pct"], true_acc, delta=8.0)

    def test_fluid_adaptive_controller_uncalibrated_fallback(self) -> None:
        controller = benchmark_sampling.FluidAdaptiveController(
            200,
            min_examples=16,
            max_examples=80,
            target_se=0.35,
            seed=42,
        )
        while not controller.should_stop():
            batch = controller.select_next_batch(8)
            outcomes = [1 if i % 2 == 0 else 0 for i in batch]
            controller.update(batch, outcomes)

        summary = controller.summary()
        self.assertEqual(summary["method"], "adaptive_uncalibrated")
        self.assertEqual(summary["pool_size"], 200)
        self.assertTrue(summary["stopped_early"])
        self.assertLess(summary["total"], 80)

    def test_custom_jsonl_with_irt_fields_enables_calibrated_adaptive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "calibrated_custom.jsonl"
            rows = [
                {
                    "prompt": f"Item {i}",
                    "choices": ["A1", "B1"],
                    "answer": 0,
                    "difficulty": -1.0 + 0.1 * i,
                    "discrimination": 1.8,
                }
                for i in range(20)
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            bundle = benchmark.load_suite_bundle(str(p), None, strategy="adaptive", seed=42)
            self.assertIsNotNone(bundle.irt_a)
            self.assertIsNotNone(bundle.irt_b)
            self.assertEqual(len(bundle.items), 20)

    def test_format_mc_chat_prompt_disables_thinking_and_handles_inkling(self) -> None:
        class QwenLikeTok:
            def apply_chat_template(self, msgs, *, tokenize=False, add_generation_prompt=True, enable_thinking=True):
                return "NO_THINK" if not enable_thinking else "WITH_THINK"

        self.assertEqual(
            benchmark._format_mc_chat_prompt(QwenLikeTok(), "sys", "q"),
            "NO_THINK",
        )

        class InklingLikeTok:
            def apply_chat_template(self, msgs, *, tokenize=False, add_generation_prompt=True, reasoning_effort="high"):
                return f"eff={reasoning_effort}<|message_user|>q<|end_message|>"

        formatted = benchmark._format_mc_chat_prompt(InklingLikeTok(), "sys", "q")
        self.assertIn("eff=none", formatted)
        self.assertTrue(formatted.endswith("<|message_model|><|content_text|>"))


if __name__ == "__main__":
    unittest.main()
