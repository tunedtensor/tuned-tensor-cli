import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compress import digest, samples


class CompressionInputsTest(unittest.TestCase):
    def test_digest_preserves_row_order_and_ignores_field_order(self):
        first = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
        self.assertEqual(digest(first), digest([{"b": 2, "a": 1}, {"b": 4, "a": 3}]))
        self.assertNotEqual(digest(first), digest(list(reversed(first))))

    def test_samples_exclude_repeated_questions_and_sort_the_second_set(self):
        def load(_suite, _root, *, seed, max_examples):
            prompts = ["a", "b"] if seed == 42 else ["b", "cccc", "cccc", "a", "dd"]
            return SimpleNamespace(system="s", items=[(p, ["A", "B"], 0) for p in prompts])

        with patch("compress.load_suite_bundle", side_effect=load):
            first, second = samples(Path("."), 2)
            self.assertEqual(len(first), 4)
            for suite in first:
                self.assertEqual([item[0] for item in first[suite][1]], ["a", "b"])
                self.assertEqual([item[0] for item in second[suite][1]], ["dd", "cccc"])
            with self.assertRaisesRegex(ValueError, "Insufficient disjoint"):
                samples(Path("."), 3)
