import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reinforcement import numeric_accuracy, objective, exact_match, reinforce
from rl import rollout, stop_token_ids


class ReinforcementTests(unittest.TestCase):
    def test_numeric_requires_one_complete_answer(self):
        for bad in ["", "4 or 5", "Answer: 4", "4.", "4e0", "NaN", "4\n5", "4 units"]:
            self.assertEqual(numeric_accuracy(bad, "4"), 0)
        self.assertEqual(numeric_accuracy(" -0.5000 ", "-0.5"), 1)
        self.assertEqual(numeric_accuracy("9007199254740993", "9007199254740992"), 0)
        with self.assertRaises(ValueError):
            numeric_accuracy("no", "no")
        self.assertEqual(exact_match("yes ", "yes"), 1)
        self.assertEqual(exact_match("Yes", "yes"), 0)

    def test_policy_increases_only_rewarded_action_probability(self):
        for reward in [0.0, 1.0]:
            logits = torch.tensor([0.0, 0.0], requires_grad=True)
            loss = reinforce(logits.log_softmax(0)[:1], reward)
            loss.backward()
            self.assertEqual(bool(logits.grad[0] < 0), reward == 1)

    def test_another_reward_and_policy_need_only_registration(self):
        custom = objective("weighted", "short",
                           rewards={"short": lambda answer, _: float(len(answer) < 3)},
                           policies={"weighted": lambda logs, score: -logs.mean() * score})
        self.assertEqual(custom(torch.tensor([-1., -3.]), "OK", "x"), (2., 1.))
        for value in [float("nan"), -1, 2]:
            with self.assertRaises(ValueError):
                objective("reinforce", "bad", rewards={"bad": lambda *_: value})(torch.ones(1), "", "")
        with self.assertRaises(ValueError):
            objective("unknown", "exact_match")

    def test_chat_turn_can_end_before_document_eos(self):
        self.assertEqual(stop_token_ids(248044, 248046), [248044, 248046])
        self.assertEqual(stop_token_ids([248044, 248046], 248046), [248044, 248046])
        self.assertEqual(stop_token_ids(None, 0), [0])

    def test_scoring_excludes_prompt_tokens_and_includes_eos(self):
        labels = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "private label"}]
        prompt = []
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                prompt.extend(messages)
                return [0, 0, 1]
            def decode(self, tokens, **kwargs):
                return "sample"
        logits = torch.zeros(1, 4, 3, requires_grad=True)
        class Model:
            device = "cpu"
            def generate(self, input_ids, **kwargs):
                return torch.tensor([[0, 0, 1, 2, 0]])
            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(logits=logits)
        generation = SimpleNamespace(max_new_tokens=2, eos_token_id=stop_token_ids(1, 0))
        logs, answer = rollout(Model(), Tokenizer(), labels, generation, 5)
        self.assertEqual(prompt, labels[:-1])
        self.assertEqual(answer, "sample")
        self.assertEqual(logs.shape, (2,))
        logs.sum().backward()
        self.assertFalse(logits.grad[0, :2].any())
        self.assertGreater(logits.grad[0, 2, 2], 0)
        self.assertGreater(logits.grad[0, 3, 0], 0)
        generation.eos_token_id = [1, 2]
        _, truncated = rollout(Model(), Tokenizer(), labels, generation, 5)
        self.assertEqual(truncated, "")
        with self.assertRaisesRegex(ValueError, "exceed"):
            rollout(Model(), Tokenizer(), labels, generation, 4)
