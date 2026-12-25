from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    AutoModelForMultimodalLM = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_guard import MemoryGuard  # noqa: E402
from model_contract import (  # noqa: E402
    assert_certified_base_model,
    assert_certified_base_model_revision,
    assert_certified_model_config,
    check_weight_storage,
    cuda_model_load_device_map,
    uncertified_load_kwargs,
)
from benchmark_sampling import (  # noqa: E402
    TINY_SUITE_BASE,
    FluidAdaptiveController,
    get_irt_params,
    score_tiny_anchor,
    select_tiny_anchors,
)

SUITE_ALIASES: dict[str, list[str]] = {
    "tiny": ["tiny_mmlu", "tiny_arc", "tiny_winogrande", "tiny_hellaswag"],
    "finance": ["finance_phrasebank", "finance_mmlu_econ"],
    "commonsense": ["arc_challenge", "winogrande", "hellaswag"],
    "all": [
        "finance_phrasebank",
        "finance_mmlu_econ",
        "arc_challenge",
        "winogrande",
        "hellaswag",
    ],
}

FINANCE_MMLU_SUBJECTS = {
    "professional_accounting",
    "econometrics",
    "high_school_macroeconomics",
    "high_school_microeconomics",
    "business_ethics",
    "management",
    "marketing",
}

DEFAULT_SUITE_LIMITS: dict[str, int] = {
    "finance_phrasebank": 250,
    "finance_mmlu_econ": 300,
    "mmlu": 300,
    "arc_challenge": 250,
    "winogrande": 250,
    "hellaswag": 250,
    "tiny_mmlu": 100,
    "tiny_arc": 100,
    "tiny_winogrande": 100,
    "tiny_hellaswag": 100,
}

DEFAULT_ADAPTIVE_MAX_EXAMPLES = 100


@dataclass
class SuiteBundle:
    suite: str
    system: str
    items: list[tuple[str, list[str], int]]
    weights: list[float] | None = None
    irt_a: np.ndarray | None = None
    irt_b: np.ndarray | None = None
    pool_size: int = 0


def expand_suites(raw_suites: list[str]) -> list[str]:
    expanded: list[str] = []
    for entry in raw_suites:
        for token in entry.split(","):
            name = token.strip()
            if not name:
                continue
            targets = SUITE_ALIASES.get(name.lower(), [name])
            for target in targets:
                if target not in expanded:
                    expanded.append(target)
    if not expanded:
        raise ValueError("Specify at least one benchmark suite or JSONL path.")
    return expanded


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _format_suite_rows(
    base_suite: str,
    rows: list[dict[str, Any]],
) -> tuple[str, list[tuple[str, list[str], int]], list[int]]:
    """Format raw JSONL rows into (system_prompt, items, kept_row_indices)."""
    items: list[tuple[str, list[str], int]] = []
    kept: list[int] = []

    if base_suite == "finance_phrasebank":
        for i, r in enumerate(rows):
            items.append((
                f"Classify the financial sentiment of the following sentence.\n\n"
                f"Sentence: {r['sentence']}\n"
                f"A. Negative\nB. Neutral\nC. Positive\nAnswer:",
                ["A", "B", "C"],
                int(r["label"]),
            ))
            kept.append(i)
        return "Answer with only the single letter A, B, or C.", items, kept

    if base_suite in ("mmlu", "finance_mmlu_econ"):
        for i, r in enumerate(rows):
            ch = r["choices"]
            prompt = f"{r['question'].strip()}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            items.append((prompt, ["A", "B", "C", "D"], int(r["answer"])))
            kept.append(i)
        return "Answer the multiple-choice question with only the single letter A, B, C, or D.", items, kept

    if base_suite == "arc_challenge":
        for i, r in enumerate(rows):
            labels = list(r["choices"]["label"])
            texts = list(r["choices"]["text"])
            if r["answerKey"] not in labels:
                continue
            gold = labels.index(r["answerKey"])
            opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
            items.append((f"{r['question'].strip()}\n{opts}\nAnswer:", labels, gold))
            kept.append(i)
        return "Answer the multiple-choice question with only the single choice letter or number.", items, kept

    if base_suite == "winogrande":
        for i, r in enumerate(rows):
            items.append((
                f"Choose the option that best fills in the blank (_).\n\n"
                f"Sentence: {r['sentence']}\nA. {r['option1']}\nB. {r['option2']}\nAnswer:",
                ["A", "B"],
                int(r["answer"]) - 1,
            ))
            kept.append(i)
        return "Answer with only the single letter A or B.", items, kept

    if base_suite == "hellaswag":
        for i, r in enumerate(rows):
            ends = r["endings"]
            prompt = (
                f"Choose the most plausible continuation.\n\n"
                f"Context: {r['ctx']}\nA. {ends[0]}\nB. {ends[1]}\nC. {ends[2]}\nD. {ends[3]}\nAnswer:"
            )
            items.append((prompt, ["A", "B", "C", "D"], int(r["label"])))
            kept.append(i)
        return "Answer with only the single letter A, B, C, or D.", items, kept

    # Generic custom multiple-choice JSONL
    for i, r in enumerate(rows):
        choices = list(r["choices"])
        labels = [chr(ord("A") + j) for j in range(len(choices))]
        stem = str(r.get("prompt") or r.get("question") or "").strip()
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, choices))
        raw_ans = r["answer"]
        gold = (
            labels.index(str(raw_ans).strip().upper())
            if isinstance(raw_ans, str) and not raw_ans.isdigit()
            else int(raw_ans)
        )
        items.append((f"{stem}\n{opts}\nAnswer:", labels, gold))
        kept.append(i)
    return "Answer the multiple-choice question with only the single option letter.", items, kept


def _load_raw_suite_rows(
    suite: str,
    benchmarks_dir: Path | None,
) -> tuple[str, list[dict[str, Any]]]:
    base_suite = TINY_SUITE_BASE.get(suite, suite)

    def resolve_file(rel: str) -> Path:
        if benchmarks_dir is None:
            raise FileNotFoundError(
                f"Built-in suite {suite!r} requires --benchmarks-dir pointing to the local benchmarks directory."
            )
        candidate = benchmarks_dir / rel
        if not candidate.is_file():
            raise FileNotFoundError(f"Benchmark file not found for suite {suite!r}: {candidate}")
        return candidate

    builtin_files: dict[str, str] = {
        "finance_phrasebank": "fin_phrasebank_2/data.jsonl",
        "finance_mmlu_econ": "mmlu/test.jsonl",
        "mmlu": "mmlu/test.jsonl",
        "arc_challenge": "arc_challenge/test.jsonl",
        "winogrande": "winogrande/validation.jsonl",
        "hellaswag": "hellaswag/validation.jsonl",
    }

    if base_suite in builtin_files:
        rows = load_jsonl(resolve_file(builtin_files[base_suite]))
        if base_suite == "finance_mmlu_econ":
            rows = [r for r in rows if r.get("subject") in FINANCE_MMLU_SUBJECTS]
        return base_suite, rows

    custom_path = Path(suite)
    if not custom_path.is_file() and benchmarks_dir is not None:
        custom_path = benchmarks_dir / suite
    if not custom_path.is_file():
        raise FileNotFoundError(f"Unknown benchmark suite or missing JSONL file: {suite!r}")
    return "__custom__", load_jsonl(custom_path)


def _stratified_sample_mmlu(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_subject[str(r.get("subject", ""))].append(r)
    pools = {
        s: random.Random(seed).sample(by_subject[s], len(by_subject[s]))
        for s in sorted(by_subject)
    }
    selected: list[dict[str, Any]] = []
    while len(selected) < limit:
        added = False
        for s in sorted(pools):
            if pools[s] and len(selected) < limit:
                selected.append(pools[s].pop())
                added = True
        if not added:
            break
    return selected


def load_suite_bundle(
    suite: str,
    benchmarks_dir: Path | None,
    *,
    strategy: str = "static",
    max_examples: int | None = None,
    seed: int = 42,
) -> SuiteBundle:
    base_suite, raw_rows = _load_raw_suite_rows(suite, benchmarks_dir)
    pool_size = len(raw_rows)

    # Tier-1 tinyBenchmarks suites always use curated anchor points & weights
    if suite in TINY_SUITE_BASE:
        selected_rows, weights = select_tiny_anchors(base_suite, raw_rows, max_examples=max_examples)
        system, items, kept = _format_suite_rows(base_suite, selected_rows)
        kept_weights = [weights[i] for i in kept]
        w_sum = sum(kept_weights)
        if w_sum > 0:
            kept_weights = [w / w_sum for w in kept_weights]
        return SuiteBundle(
            suite=suite,
            system=system,
            items=items,
            weights=kept_weights,
            pool_size=pool_size,
        )

    # Adaptive / Fluid CAT loads the full pool so Fisher-info selection spans all difficulties
    if strategy == "adaptive":
        irt_a, irt_b = get_irt_params(base_suite, pool_size, rows=raw_rows)
        system, items, kept = _format_suite_rows(base_suite, raw_rows)
        if irt_a is not None and irt_b is not None and len(kept) != pool_size:
            kept_arr = np.asarray(kept, dtype=np.int64)
            irt_a = irt_a[kept_arr]
            irt_b = irt_b[kept_arr]
        return SuiteBundle(
            suite=suite,
            system=system,
            items=items,
            irt_a=irt_a,
            irt_b=irt_b,
            pool_size=len(items),
        )

    # Standard static sampling
    rng = random.Random(seed)
    limit = max_examples if max_examples is not None else DEFAULT_SUITE_LIMITS.get(suite, 250)
    if base_suite in ("mmlu", "finance_mmlu_econ"):
        sample = _stratified_sample_mmlu(raw_rows, limit, seed)
    else:
        sample = rng.sample(raw_rows, min(limit, len(raw_rows)))
    system, items, _ = _format_suite_rows(base_suite, sample)
    return SuiteBundle(suite=suite, system=system, items=items, pool_size=pool_size)


def load_suite_items(
    suite: str,
    benchmarks_dir: Path | None,
    *,
    max_examples: int | None,
    seed: int,
) -> tuple[str, list[tuple[str, list[str], int]]]:
    bundle = load_suite_bundle(
        suite,
        benchmarks_dir,
        strategy="static",
        max_examples=max_examples,
        seed=seed,
    )
    return bundle.system, bundle.items


def _format_mc_chat_prompt(tokenizer: Any, system: str, prompt: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    # Disable thinking/reasoning preambles for last-token MC logprob scoring when supported.
    for extra_kwargs in (
        {"enable_thinking": False, "reasoning_effort": "none"},
        {"enable_thinking": False},
        {"reasoning_effort": "none"},
        {},
    ):
        try:
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                **extra_kwargs,
            )
            break
        except TypeError:
            continue
    else:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # Inkling-2 chat template omits the assistant text prefix when add_generation_prompt=True
    if "<|message_user|>" in text and text.endswith("<|end_message|>"):
        text += "<|message_model|><|content_text|>"
    return text


def _predict_mc_choices(
    logits: torch.Tensor,
    tokenizer: Any,
    batch: list[tuple[str, list[str], int]],
) -> list[int]:
    width = max(len(labels) for _, labels, _ in batch)
    token_ids: dict[str, int] = {}
    rows = []
    for _, labels, _ in batch:
        if not labels:
            raise ValueError("Multiple-choice questions need at least one choice.")
        for label in labels:
            if label not in token_ids:
                token_ids[label] = tokenizer.encode(label, add_special_tokens=False)[-1]
        ids = [token_ids[label] for label in labels]
        # Repeat a valid choice so padding always loses the first-index argmax tie.
        rows.append(ids + [ids[0]] * (width - len(ids)))

    indices = torch.tensor(rows, dtype=torch.long).to(logits.device, non_blocking=True)
    return logits.gather(1, indices).argmax(dim=1).tolist()


def score_mc_batch(
    model: Any,
    tokenizer: Any,
    batch: list[tuple[str, list[str], int]],
    system: str,
    target_device: Any,
) -> list[int]:
    texts = [_format_mc_chat_prompt(tokenizer, system, prompt) for prompt, _, _ in batch]
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=768,
        add_special_tokens=False,
    )
    enc = {k: v.to(target_device) for k, v in enc.items()}
    try:
        logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    except TypeError:
        logits = model(**enc, use_cache=False).logits[:, -1, :]
    predictions = _predict_mc_choices(logits, tokenizer, batch)
    return [int(pred == gold) for pred, (_, _, gold) in zip(predictions, batch)]


def eval_mc_logprob(
    model: Any,
    tokenizer: Any,
    items: list[tuple[str, list[str], int]],
    system: str,
    batch_size: int = 16,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    outcomes: list[int] = []
    target_device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            outcomes.extend(score_mc_batch(model, tokenizer, batch, system, target_device))
    if weights is not None:
        return score_tiny_anchor(outcomes, weights)
    correct = int(sum(outcomes))
    total = len(items)
    return {
        "correct": correct,
        "total": total,
        "accuracy_pct": round(correct / max(1, total) * 100, 2),
    }


def eval_mc_adaptive(
    model: Any,
    tokenizer: Any,
    bundle: SuiteBundle,
    *,
    batch_size: int = 16,
    min_examples: int = 32,
    max_examples: int | None = None,
    target_se: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    budget = max_examples if max_examples is not None else DEFAULT_ADAPTIVE_MAX_EXAMPLES
    controller = FluidAdaptiveController(
        len(bundle.items),
        a=bundle.irt_a,
        b=bundle.irt_b,
        min_examples=min_examples,
        max_examples=budget,
        target_se=target_se,
        seed=seed,
    )
    target_device = next(model.parameters()).device
    with torch.inference_mode():
        while not controller.should_stop():
            indices = controller.select_next_batch(batch_size)
            if not indices:
                break
            batch = [bundle.items[i] for i in indices]
            outcomes = score_mc_batch(model, tokenizer, batch, bundle.system, target_device)
            controller.update(indices, outcomes)
    return controller.summary()


def _evaluate_bundle(
    model: Any,
    tokenizer: Any,
    bundle: SuiteBundle,
    *,
    strategy: str,
    batch_size: int,
    min_examples: int,
    max_examples: int | None,
    target_se: float,
    seed: int,
) -> dict[str, Any]:
    if bundle.weights is not None:
        res = eval_mc_logprob(
            model,
            tokenizer,
            bundle.items,
            bundle.system,
            batch_size=batch_size,
            weights=bundle.weights,
        )
        res["pool_size"] = bundle.pool_size
        return res
    if strategy == "adaptive":
        return eval_mc_adaptive(
            model,
            tokenizer,
            bundle,
            batch_size=batch_size,
            min_examples=min_examples,
            max_examples=max_examples,
            target_se=target_se,
            seed=seed,
        )
    return eval_mc_logprob(
        model,
        tokenizer,
        bundle.items,
        bundle.system,
        batch_size=batch_size,
    )


def _resolve_adapter_dir(adapter_path: Path, tmp_dir: Path) -> Path:
    if adapter_path.is_dir():
        return adapter_path
    if adapter_path.is_file() and adapter_path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(adapter_path, "r:gz") as archive:
            archive.extractall(tmp_dir, filter="data")
        if (tmp_dir / "adapter_config.json").is_file():
            return tmp_dir
        for child in tmp_dir.rglob("adapter_config.json"):
            return child.parent
        raise FileNotFoundError(f"No adapter_config.json found inside archive: {adapter_path}")
    raise FileNotFoundError(f"Adapter path not found or unsupported format: {adapter_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TT local multiple-choice logprob benchmark runner")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--suites", required=True, help="Comma-separated suite names, aliases, or JSONL paths")
    parser.add_argument("--benchmarks-dir", default=None)
    parser.add_argument("--strategy", choices=["static", "adaptive"], default="static")
    parser.add_argument("--min-examples", type=int, default=32)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--target-se", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("TT local benchmark requires an NVIDIA CUDA GPU.")

    is_local_model = Path(args.model).is_dir()
    if not is_local_model:
        assert_certified_base_model(args.model, "Benchmark base model")
    assert_certified_base_model_revision(
        args.model,
        args.revision,
        "Benchmark base model revision",
        local_source=is_local_model,
    )

    suites = expand_suites([args.suites])
    benchmarks_dir = Path(args.benchmarks_dir).resolve() if args.benchmarks_dir else None
    loaded_suites = {
        suite: load_suite_bundle(
            suite,
            benchmarks_dir,
            strategy=args.strategy,
            max_examples=args.max_examples,
            seed=args.seed,
        )
        for suite in suites
    }

    guard = MemoryGuard(torch, "cuda")
    check_weight_storage(guard, args.model, args.revision)

    source_kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "token": os.getenv("HF_TOKEN"),
        **({"revision": args.revision} if args.revision and not Path(args.model).exists() else {}),
        **({"local_files_only": True} if not Path(args.model).exists() else {}),
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, **source_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    device_map = cuda_model_load_device_map(torch)
    model_kwargs: dict[str, Any] = {
        **source_kwargs,
        **uncertified_load_kwargs(args.model),
        "dtype": dtype,
        **({"device_map": device_map} if device_map is not None else {}),
    }
    base_model = None
    loaders = [AutoModelForCausalLM, AutoModelForImageTextToText]
    if AutoModelForMultimodalLM is not None:
        loaders.append(AutoModelForMultimodalLM)
    last_err: Exception | None = None
    for loader in loaders:
        try:
            base_model = loader.from_pretrained(args.model, **model_kwargs)
            break
        except ValueError as err:
            last_err = err
    if base_model is None:
        assert last_err is not None
        raise last_err
    assert_certified_model_config(base_model.config, expected_model_id=args.model)
    if device_map is None:
        base_model = base_model.to("cuda")
    base_model.eval()

    eval_kwargs = {
        "strategy": args.strategy,
        "batch_size": args.batch_size,
        "min_examples": args.min_examples,
        "max_examples": args.max_examples,
        "target_se": args.target_se,
        "seed": args.seed,
    }

    suite_results: dict[str, dict[str, Any]] = {}
    run_base = (args.adapter is None) or args.compare
    if run_base:
        for suite, bundle in loaded_suites.items():
            guard.check()
            res = _evaluate_bundle(base_model, tokenizer, bundle, **eval_kwargs)
            suite_results[suite] = {"base": res}

    if args.adapter:
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = _resolve_adapter_dir(Path(args.adapter).resolve(), Path(tmp))
            model = PeftModel.from_pretrained(base_model, str(adapter_dir), local_files_only=True)
            model.eval()
            for suite, bundle in loaded_suites.items():
                guard.check()
                res = _evaluate_bundle(model, tokenizer, bundle, **eval_kwargs)
                entry = suite_results.setdefault(suite, {})
                entry["adapter"] = res
                if "base" in entry:
                    entry["delta_pct"] = round(res["accuracy_pct"] - entry["base"]["accuracy_pct"], 2)

    report = {
        "model": args.model,
        "revision": args.revision,
        "adapter": str(Path(args.adapter).resolve()) if args.adapter else None,
        "strategy": args.strategy,
        "seed": args.seed,
        "suites": suite_results,
        "duration_seconds": round(time.perf_counter() - started, 2),
        "cuda_device": torch.cuda.get_device_properties(torch.cuda.current_device()).name,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
