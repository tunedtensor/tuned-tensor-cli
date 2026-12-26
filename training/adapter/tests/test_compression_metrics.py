import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compression_metrics import paired, summarize


class BenchmarkTest(unittest.TestCase):
    def test_discordances(self):
        counts = paired("0000011", "1111111")
        self.assertEqual(counts["newly_correct"], 5)
        self.assertEqual(counts["newly_wrong"], 0)
        self.assertAlmostEqual(counts["mcnemar_p"], .0625)

    def test_check_pairing_and_threshold(self):
        def report(outcomes, digest="abc"):
            return {"suites": {"suite": {"correct": outcomes.count("1"), "total": len(outcomes),
                                         "items_sha256": digest, "outcomes": outcomes}}}
        bf16 = report("1" * 20)
        runs = {"bf16": bf16, "packed": report("1" * 19 + "0")}
        self.assertTrue(summarize(runs)["packed"]["pilot_pass"])
        runs["packed"] = report("1" * 18 + "00")
        self.assertFalse(summarize(runs)["packed"]["pilot_pass"])
        runs["packed"] = report("1" * 20, "different")
        with self.assertRaises(ValueError):
            summarize(runs)


if __name__ == "__main__":
    unittest.main()
