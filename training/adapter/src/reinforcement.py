"""Pure reward and policy contracts. Only trusted registrations can run."""
from collections.abc import Callable, Mapping
from decimal import Decimal
import math
import re
from typing import TypeAlias

import torch

Reward: TypeAlias = Callable[[str, str], float]
PolicyLoss: TypeAlias = Callable[[torch.Tensor, float], torch.Tensor]


def numeric_accuracy(answer: str, expected: str) -> float:
    # Parse the entire answer. Do not credit a list of guesses or trailing prose.
    number = r"[+-]?[0-9]+(?:\.[0-9]+)?"
    if not re.fullmatch(number, expected.strip()):
        raise ValueError("Numeric reward requires a plain decimal target")
    return float(bool(re.fullmatch(number, answer.strip())) and Decimal(answer) == Decimal(expected))


def exact_match(answer: str, expected: str) -> float:
    if not expected.strip():
        raise ValueError("Exact reward requires a nonempty target")
    return float(answer.strip() == expected.strip())


def reinforce(log_probs: torch.Tensor, reward: float) -> torch.Tensor:
    """On-policy REINFORCE with a constant action-independent baseline."""
    return -(reward - 0.5) * log_probs.sum()


REWARDS: Mapping[str, Reward] = {"numeric_accuracy": numeric_accuracy, "exact_match": exact_match}
POLICIES: Mapping[str, PolicyLoss] = {"reinforce": reinforce}


def objective(algorithm: str, reward: str, *,
              policies: Mapping[str, PolicyLoss] = POLICIES,
              rewards: Mapping[str, Reward] = REWARDS):
    if algorithm not in policies or reward not in rewards:
        raise ValueError("Unknown RL algorithm or reward")
    score, loss = rewards[reward], policies[algorithm]

    def evaluate(log_probs: torch.Tensor, answer: str, expected: str) -> tuple[torch.Tensor, float]:
        value = score(answer, expected)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Reward must be finite and between zero and one")
        result = loss(log_probs, value)
        if result.ndim != 0 or not torch.isfinite(result):
            raise ValueError("Invalid policy loss")
        return result, value

    return evaluate
