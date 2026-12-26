import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from muse_eval import (
    Evaluation,
    checked,
    function_match,
    math_match,
    python_match,
    settings,
)


class GeneratedEvaluationTest(unittest.TestCase):
    def test_fixed_data_and_static_checks(self):
        with self.assertRaisesRegex(ValueError, "Unexpected content"):
            checked(b"changed", hashlib.sha256(b"original").hexdigest(), "input")
        self.assertTrue(math_match("Work 7. #### 1,234", "1234"))
        self.assertFalse(python_match("print(3)", "3"))
        self.assertFalse(python_match("True", "1"))
        self.assertTrue(python_match("```python\n[2, 3]\n```", "[2, 3]"))
        target = {"f": {"n": [4], "optional": ["", 1]}}
        self.assertTrue(function_match('{"name":"f","arguments":{"n":4}}', target))
        self.assertFalse(function_match('{"name":"f","arguments":{"n":1,"n":4}}', target))
        self.assertFalse(function_match('{"name":"f","arguments":{"n":4,"extra":1}}', target))

    def test_alignment_and_paired_scores(self):
        answers = {f"{g}/{i}": None for g in settings for i in range(128)}
        evaluation = Evaluation([], answers, None)
        evaluation.check = Mock(side_effect=lambda k, text: text == "pass")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for v in ["bf16", "packed", "mismatch"]:
                for g, (size, _) in settings.items():
                    for i in range(0, 128, size):
                        rows = [
                            {
                                "key": f"{g}/{j}",
                                "prompt_sha256": str(j if v != "mismatch" else -1),
                                "response": "pass" if j or v == "bf16" else "fail",
                                "capped": j == 1,
                            }
                            for j in reversed(range(i, i + size))
                        ]
                        (root / f"{v}-{g}-{i}.json").write_text(json.dumps(rows))
            evaluation.grade("bf16", root)
            self.assertEqual(evaluation.grade("packed", root)["crux"]["uncapped_correct"], 126)
            self.assertEqual(evaluation.summary()["combined"]["packed"]["correct"], 508)
            with self.assertRaisesRegex(ValueError, "Tokenized prompts"):
                evaluation.grade("mismatch", root)
