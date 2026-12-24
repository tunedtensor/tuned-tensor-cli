from __future__ import annotations

import functools
import gzip
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATION_PATH = Path(__file__).resolve().with_name("benchmark_calibration.json.gz")

TINY_SUITE_BASE: dict[str, str] = {
    "tiny_mmlu": "mmlu",
    "tiny_arc": "arc_challenge",
    "tiny_winogrande": "winogrande",
    "tiny_hellaswag": "hellaswag",
}


@functools.lru_cache(maxsize=1)
def load_calibration() -> dict[str, Any]:
    with gzip.open(CALIBRATION_PATH, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def select_tiny_anchors(
    base_suite: str,
    rows: list[dict[str, Any]],
    *,
    max_examples: int | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Select curated tinyBenchmarks anchor items and normalized weights."""
    anchors = load_calibration()["tiny_anchors"].get(base_suite)
    if anchors is None:
        raise ValueError(f"No tinyBenchmarks anchor calibration available for suite {base_suite!r}.")

    pairs = [
        (idx, float(weight))
        for idx, weight in zip(anchors["indices"], anchors["weights"])
        if 0 <= idx < len(rows)
    ]
    if not pairs:
        raise ValueError(
            f"Dataset for {base_suite!r} ({len(rows)} rows) does not contain any calibrated anchor indices."
        )

    if max_examples is not None and max_examples < len(pairs):
        pairs = sorted(pairs, key=lambda pair: pair[1], reverse=True)[:max_examples]

    weight_sum = sum(weight for _, weight in pairs)
    if weight_sum <= 0:
        norm_weights = [1.0 / len(pairs)] * len(pairs)
    else:
        norm_weights = [weight / weight_sum for _, weight in pairs]

    selected_rows = [rows[idx] for idx, _ in pairs]
    return selected_rows, norm_weights


def score_tiny_anchor(outcomes: list[int], weights: list[float]) -> dict[str, Any]:
    """Compute tinyBenchmarks anchor-weighted accuracy estimate alongside raw accuracy."""
    total = len(outcomes)
    correct = int(sum(outcomes))
    raw_pct = round(correct / max(1, total) * 100.0, 2)
    weighted_pct = round(
        sum(float(w) * int(y) for w, y in zip(weights, outcomes)) * 100.0,
        2,
    )
    return {
        "correct": correct,
        "total": total,
        "accuracy_pct": weighted_pct,
        "raw_accuracy_pct": raw_pct,
        "method": "tiny_anchor",
    }


def get_irt_params(
    suite: str,
    pool_size: int,
    rows: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Return 1D 2PL-IRT (a, b) arrays if calibrated for this suite, else (None, None)."""
    base_suite = TINY_SUITE_BASE.get(suite, suite)
    irt_entry = load_calibration()["irt"].get(base_suite)
    if irt_entry is not None and len(irt_entry["a"]) == pool_size:
        return (
            np.asarray(irt_entry["a"], dtype=np.float64),
            np.asarray(irt_entry["b"], dtype=np.float64),
        )

    if rows is not None and len(rows) == pool_size and any("difficulty" in r for r in rows):
        a_vals = [max(0.15, float(r.get("discrimination", 1.0))) for r in rows]
        b_vals = [float(r.get("difficulty", 0.0)) for r in rows]
        return np.asarray(a_vals, dtype=np.float64), np.asarray(b_vals, dtype=np.float64)

    return None, None


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class FluidAdaptiveController:
    """Batched Computerized Adaptive Testing (Fluid Benchmarking) controller using 2PL-IRT.

    When calibrated IRT item parameters (a, b) are provided, selects batches of unseen items
    maximizing Fisher information at the current MAP ability estimate theta, updates theta
    via damped Newton-Raphson with a N(0, 1) prior, and projects theta onto the full item pool.
    When uncalibrated, evaluates a deterministic shuffled stream with early stopping on SE.
    """

    def __init__(
        self,
        pool_size: int,
        *,
        a: np.ndarray | None = None,
        b: np.ndarray | None = None,
        min_examples: int = 32,
        max_examples: int = 100,
        target_se: float = 0.25,
        seed: int = 42,
    ) -> None:
        if pool_size <= 0:
            raise ValueError("Adaptive benchmark pool must be non-empty.")
        self.pool_size = pool_size
        self.a = a
        self.b = b
        self.calibrated = a is not None and b is not None
        self.min_examples = min(max(1, min_examples), pool_size)
        self.max_examples = min(max(self.min_examples, max_examples), pool_size)
        self.target_se = max(0.01, float(target_se))

        rng = random.Random(seed)
        self._unseen_order = list(range(pool_size))
        rng.shuffle(self._unseen_order)
        self._seen_mask = np.zeros(pool_size, dtype=bool)
        self._seen_indices: list[int] = []
        self._outcomes: list[int] = []

        self.theta = 0.0
        self.theta_se = 1.0
        self.stopped_early = False

    @property
    def n_evaluated(self) -> int:
        return len(self._outcomes)

    def remaining_budget(self) -> int:
        return max(0, self.max_examples - self.n_evaluated)

    def should_stop(self) -> bool:
        if self.n_evaluated >= self.max_examples or self.n_evaluated >= self.pool_size:
            return True
        if self.n_evaluated >= self.min_examples and self.theta_se <= self.target_se:
            self.stopped_early = True
            return True
        return False

    def select_next_batch(self, batch_size: int) -> list[int]:
        count = min(batch_size, self.remaining_budget(), self.pool_size - self.n_evaluated)
        if count <= 0:
            return []

        if not self.calibrated:
            chosen: list[int] = []
            while self._unseen_order and len(chosen) < count:
                idx = self._unseen_order.pop()
                if not self._seen_mask[idx]:
                    chosen.append(idx)
            return chosen

        assert self.a is not None and self.b is not None
        unseen_idx = np.flatnonzero(~self._seen_mask)
        probs = _sigmoid(self.a[unseen_idx] * self.theta - self.b[unseen_idx])
        fisher_info = (self.a[unseen_idx] ** 2) * probs * (1.0 - probs)
        # Take top-k highest Fisher information items
        if len(unseen_idx) <= count:
            top_local = np.argsort(-fisher_info)
        else:
            part = np.argpartition(-fisher_info, count - 1)[:count]
            top_local = part[np.argsort(-fisher_info[part])]
        return [int(unseen_idx[i]) for i in top_local]

    def update(self, indices: list[int], outcomes: list[int]) -> None:
        for idx, y in zip(indices, outcomes):
            self._seen_mask[idx] = True
            self._seen_indices.append(int(idx))
            self._outcomes.append(int(y))

        if not self._outcomes:
            return

        if not self.calibrated:
            n = len(self._outcomes)
            p_hat = (sum(self._outcomes) + 0.5) / (n + 1.0)
            self.theta = math.log(p_hat / (1.0 - p_hat))
            self.theta_se = 1.0 / math.sqrt(n * p_hat * (1.0 - p_hat) + 1.0)
            return

        assert self.a is not None and self.b is not None
        seen_arr = np.asarray(self._seen_indices, dtype=np.int64)
        y_arr = np.asarray(self._outcomes, dtype=np.float64)
        a_s = self.a[seen_arr]
        b_s = self.b[seen_arr]

        theta = self.theta
        for _ in range(12):
            p = _sigmoid(a_s * theta - b_s)
            grad = float(np.sum(a_s * (y_arr - p))) - theta
            hess = float(-np.sum((a_s ** 2) * p * (1.0 - p))) - 1.0
            step = -grad / hess
            step = max(-1.5, min(1.5, step))
            theta = max(-6.0, min(6.0, theta + step))
            if abs(step) < 1e-4:
                break

        p_final = _sigmoid(a_s * theta - b_s)
        info_total = float(np.sum((a_s ** 2) * p_final * (1.0 - p_final))) + 1.0
        self.theta = theta
        self.theta_se = 1.0 / math.sqrt(info_total)

    def summary(self) -> dict[str, Any]:
        total = self.n_evaluated
        correct = int(sum(self._outcomes))
        raw_pct = round(correct / max(1, total) * 100.0, 2)

        if self.calibrated:
            assert self.a is not None and self.b is not None
            full_probs = _sigmoid(self.a * self.theta - self.b)
            est_pct = round(float(np.mean(full_probs)) * 100.0, 2)
            return {
                "correct": correct,
                "total": total,
                "accuracy_pct": est_pct,
                "raw_accuracy_pct": raw_pct,
                "method": "adaptive_irt",
                "theta": round(self.theta, 4),
                "theta_se": round(self.theta_se, 4),
                "pool_size": self.pool_size,
                "stopped_early": self.stopped_early,
            }

        return {
            "correct": correct,
            "total": total,
            "accuracy_pct": raw_pct,
            "method": "adaptive_uncalibrated",
            "theta": round(self.theta, 4),
            "theta_se": round(self.theta_se, 4),
            "pool_size": self.pool_size,
            "stopped_early": self.stopped_early,
        }
