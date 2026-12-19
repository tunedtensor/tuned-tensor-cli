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

    def test_parse_hanabi_action_rules(self) -> None:
        partner = [("R", 1), ("B", 2), ("R", 3)]
        self.assertEqual(
            env_rl.parse_hanabi_action("Play slot 1.\nACTION: PLAY 1", hand_size=3, partner_hand=partner, clues=4),
            ("PLAY", 1),
        )
        # Cannot discard at max clues
        self.assertEqual(
            env_rl.parse_hanabi_action("ACTION: DISCARD 0", hand_size=3, partner_hand=partner, clues=4),
            ("INVALID", None),
        )
        self.assertEqual(
            env_rl.parse_hanabi_action("ACTION: DISCARD 0", hand_size=3, partner_hand=partner, clues=3),
            ("DISCARD", 0),
        )
        # Clue color/rank must exist in partner's hand and require clues > 0
        self.assertEqual(
            env_rl.parse_hanabi_action("ACTION: CLUE COLOR B", hand_size=3, partner_hand=partner, clues=1),
            ("CLUE_COLOR", "B"),
        )
        self.assertEqual(
            env_rl.parse_hanabi_action("ACTION: CLUE COLOR B", hand_size=3, partner_hand=partner, clues=0),
            ("INVALID", None),
        )
        self.assertEqual(
            env_rl.parse_hanabi_action("ACTION: CLUE RANK 2", hand_size=3, partner_hand=[("R", 1)], clues=2),
            ("INVALID", None),
        )

    def test_hanabi_partner_deduction_and_cluing(self) -> None:
        know = [env_rl._new_hanabi_knowledge(), env_rl._new_hanabi_knowledge(), env_rl._new_hanabi_knowledge()]
        know[1]["rank"] = 1
        # At R=0, B=0, any known rank-1 card is definitely playable
        act = env_rl.hanabi_partner_action(know, [("R", 2), ("B", 3)], [env_rl._new_hanabi_knowledge()] * 2, {"R": 0, "B": 0}, clues=4)
        self.assertEqual(act, ("PLAY", 1))
        # When no card is known playable, clue partner's playable card
        know_empty = [env_rl._new_hanabi_knowledge()] * 3
        act2 = env_rl.hanabi_partner_action(know_empty, [("R", 1), ("B", 3)], [env_rl._new_hanabi_knowledge()] * 2, {"R": 0, "B": 0}, clues=4)
        self.assertEqual(act2, ("CLUE_RANK", 1))


if __name__ == "__main__":
    unittest.main()
