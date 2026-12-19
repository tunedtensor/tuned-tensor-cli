import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import env_rl  # noqa: E402


class EnvRlUnitTests(unittest.TestCase):
    def test_all_legal_bids_progression(self) -> None:
        all_bids = env_rl.all_legal_bids(None)
        self.assertEqual(len(all_bids), 24)
        self.assertEqual(all_bids[0], (1, 1))
        self.assertEqual(all_bids[-1], (4, 6))
        self.assertEqual(env_rl.all_legal_bids((4, 5)), [(4, 6)])
        self.assertEqual(env_rl.all_legal_bids((4, 6)), [])

    def test_parse_liars_dice_action_valid_and_invalid(self) -> None:
        self.assertEqual(env_rl.parse_liars_dice_action("Reasoning.\nACTION: BID 2 4", None), ("BID", (2, 4)))
        self.assertEqual(env_rl.parse_liars_dice_action("<think>hmm</think>ACTION: LIAR", (2, 4)), ("LIAR", None))
        # Calling LIAR with no prior bid is invalid
        self.assertEqual(env_rl.parse_liars_dice_action("ACTION: LIAR", None), ("INVALID", None))
        # Non-increasing bid is invalid
        self.assertEqual(env_rl.parse_liars_dice_action("ACTION: BID 2 3", (2, 4)), ("INVALID", None))
        self.assertEqual(env_rl.parse_liars_dice_action("ACTION: BID 2 4", (2, 4)), ("INVALID", None))
        self.assertEqual(env_rl.parse_liars_dice_action("ACTION: BID 2 5", (2, 4)), ("BID", (2, 5)))
        self.assertEqual(env_rl.parse_liars_dice_action("No move here", None), ("INVALID", None))

    def test_binomial_and_bayesian_opponent_always_legal(self) -> None:
        self.assertAlmostEqual(env_rl.binomial_at_least(2, 0), 1.0, places=6)
        self.assertAlmostEqual(env_rl.binomial_at_least(2, 1), 11.0 / 36.0, places=6)
        self.assertAlmostEqual(env_rl.binomial_at_least(2, 2), 1.0 / 36.0, places=6)
        self.assertAlmostEqual(env_rl.binomial_at_least(2, 3), 0.0, places=6)

        rng = random.Random(7)
        for bid in [None, (1, 1), (2, 3), (3, 6), (4, 6)]:
            act, val = env_rl.bayesian_opponent_action([2, 5], bid, rng)
            if bid is None:
                self.assertEqual(act, "BID")
                self.assertIsNotNone(val)
            elif act == "BID":
                self.assertIsNotNone(val)
                self.assertGreater(val, bid)
            else:
                self.assertEqual(act, "LIAR")

    def test_stop_token_ids_deduplicates_model_and_tokenizer_eos(self) -> None:
        self.assertEqual(env_rl.stop_token_ids([151645, 151643], 151643), [151645, 151643])
        self.assertEqual(env_rl.stop_token_ids(2, 1), [2, 1])
        self.assertEqual(env_rl.stop_token_ids(None, 2), [2])


if __name__ == "__main__":
    unittest.main()
