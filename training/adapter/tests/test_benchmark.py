import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import benchmark  # noqa: E402


class BenchmarkUnitTests(unittest.TestCase):
    def test_expand_suites_aliases_and_dedup(self) -> None:
        self.assertEqual(
            benchmark.expand_suites(["finance,commonsense"]),
            ["finance_phrasebank", "finance_mmlu_econ", "arc_challenge", "winogrande", "hellaswag"],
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


if __name__ == "__main__":
    unittest.main()
