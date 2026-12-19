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
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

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

SUITE_ALIASES: dict[str, list[str]] = {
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
    "arc_challenge": 250,
    "winogrande": 250,
    "hellaswag": 250,
}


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


def load_suite_items(
    suite: str,
    benchmarks_dir: Path | None,
    *,
    max_examples: int | None,
    seed: int,
) -> tuple[str, list[tuple[str, list[str], int]]]:
    rng = random.Random(seed)
    limit = max_examples if max_examples is not None else DEFAULT_SUITE_LIMITS.get(suite, 250)

    def resolve_file(rel: str) -> Path:
        if benchmarks_dir is None:
            raise FileNotFoundError(
                f"Built-in suite {suite!r} requires --benchmarks-dir pointing to the local benchmarks directory."
            )
        candidate = benchmarks_dir / rel
        if not candidate.is_file():
            raise FileNotFoundError(f"Benchmark file not found for suite {suite!r}: {candidate}")
        return candidate

    if suite == "finance_phrasebank":
        rows = load_jsonl(resolve_file("fin_phrasebank_2/data.jsonl"))
        sample = rng.sample(rows, min(limit, len(rows)))
        items = [
            (
                f"Classify the financial sentiment of the following sentence.\n\n"
                f"Sentence: {r['sentence']}\n"
                f"A. Negative\nB. Neutral\nC. Positive\nAnswer:",
                ["A", "B", "C"],
                int(r["label"]),
            )
            for r in sample
        ]
        return "Answer with only the single letter A, B, or C.", items

    if suite == "finance_mmlu_econ":
        rows = [
            r for r in load_jsonl(resolve_file("mmlu/test.jsonl"))
            if r.get("subject") in FINANCE_MMLU_SUBJECTS
        ]
        by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_subject[str(r["subject"])].append(r)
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
        items = []
        for r in selected:
            ch = r["choices"]
            prompt = f"{r['question'].strip()}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            items.append((prompt, ["A", "B", "C", "D"], int(r["answer"])))
        return "Answer the multiple-choice question with only the single letter A, B, C, or D.", items

    if suite == "arc_challenge":
        rows = load_jsonl(resolve_file("arc_challenge/test.jsonl"))
        sample = rng.sample(rows, min(limit, len(rows)))
        items = []
        for r in sample:
            labels = list(r["choices"]["label"])
            texts = list(r["choices"]["text"])
            if r["answerKey"] not in labels:
                continue
            gold = labels.index(r["answerKey"])
            opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
            items.append((f"{r['question'].strip()}\n{opts}\nAnswer:", labels, gold))
        return "Answer the multiple-choice question with only the single choice letter or number.", items

    if suite == "winogrande":
        rows = load_jsonl(resolve_file("winogrande/validation.jsonl"))
        sample = rng.sample(rows, min(limit, len(rows)))
        items = [
            (
                f"Choose the option that best fills in the blank (_).\n\n"
                f"Sentence: {r['sentence']}\nA. {r['option1']}\nB. {r['option2']}\nAnswer:",
                ["A", "B"],
                int(r["answer"]) - 1,
            )
            for r in sample
        ]
        return "Answer with only the single letter A or B.", items

    if suite == "hellaswag":
        rows = load_jsonl(resolve_file("hellaswag/validation.jsonl"))
        sample = rng.sample(rows, min(limit, len(rows)))
        items = []
        for r in sample:
            ends = r["endings"]
            prompt = (
                f"Choose the most plausible continuation.\n\n"
                f"Context: {r['ctx']}\nA. {ends[0]}\nB. {ends[1]}\nC. {ends[2]}\nD. {ends[3]}\nAnswer:"
            )
            items.append((prompt, ["A", "B", "C", "D"], int(r["label"])))
        return "Answer with only the single letter A, B, C, or D.", items

    # Generic custom multiple-choice JSONL file
    custom_path = Path(suite)
    if not custom_path.is_file() and benchmarks_dir is not None:
        custom_path = benchmarks_dir / suite
    if not custom_path.is_file():
        raise FileNotFoundError(f"Unknown benchmark suite or missing JSONL file: {suite!r}")
    rows = load_jsonl(custom_path)
    sample = rng.sample(rows, min(limit, len(rows)))
    items = []
    for r in sample:
        choices = list(r["choices"])
        labels = [chr(ord("A") + i) for i in range(len(choices))]
        stem = str(r.get("prompt") or r.get("question") or "").strip()
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, choices))
        raw_ans = r["answer"]
        gold = labels.index(str(raw_ans).strip().upper()) if isinstance(raw_ans, str) and not raw_ans.isdigit() else int(raw_ans)
        items.append((f"{stem}\n{opts}\nAnswer:", labels, gold))
    return "Answer the multiple-choice question with only the single option letter.", items


def eval_mc_logprob(
    model: Any,
    tokenizer: Any,
    items: list[tuple[str, list[str], int]],
    system: str,
    batch_size: int = 16,
) -> dict[str, Any]:
    correct = 0
    target_device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            texts = []
            for prompt, _, _ in batch:
                msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
                texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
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
            for idx_in_batch, (_, labels, gold) in enumerate(batch):
                label_ids = [tokenizer.encode(lbl, add_special_tokens=False)[-1] for lbl in labels]
                pred = int(logits[idx_in_batch, label_ids].argmax().item())
                if pred == gold:
                    correct += 1
    total = len(items)
    return {
        "correct": correct,
        "total": total,
        "accuracy_pct": round(correct / max(1, total) * 100, 2),
    }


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
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("TT local benchmark requires an NVIDIA CUDA GPU.")

    assert_certified_base_model(args.model, "Benchmark base model")
    assert_certified_base_model_revision(
        args.model,
        args.revision,
        "Benchmark base model revision",
        local_source=Path(args.model).is_dir(),
    )

    suites = expand_suites([args.suites])
    benchmarks_dir = Path(args.benchmarks_dir).resolve() if args.benchmarks_dir else None
    loaded_suites = {
        suite: load_suite_items(suite, benchmarks_dir, max_examples=args.max_examples, seed=args.seed)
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
    try:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    except ValueError:
        base_model = AutoModelForImageTextToText.from_pretrained(args.model, **model_kwargs)
    assert_certified_model_config(base_model.config, expected_model_id=args.model)
    if device_map is None:
        base_model = base_model.to("cuda")
    base_model.eval()

    suite_results: dict[str, dict[str, Any]] = {}
    run_base = (args.adapter is None) or args.compare
    if run_base:
        for suite, (sys_prompt, items) in loaded_suites.items():
            guard.check()
            res = eval_mc_logprob(base_model, tokenizer, items, sys_prompt, batch_size=args.batch_size)
            suite_results[suite] = {"base": res}

    if args.adapter:
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = _resolve_adapter_dir(Path(args.adapter).resolve(), Path(tmp))
            model = PeftModel.from_pretrained(base_model, str(adapter_dir), local_files_only=True)
            model.eval()
            for suite, (sys_prompt, items) in loaded_suites.items():
                guard.check()
                res = eval_mc_logprob(model, tokenizer, items, sys_prompt, batch_size=args.batch_size)
                entry = suite_results.setdefault(suite, {})
                entry["adapter"] = res
                if "base" in entry:
                    entry["delta_pct"] = round(res["accuracy_pct"] - entry["base"]["accuracy_pct"], 2)

    report = {
        "model": args.model,
        "revision": args.revision,
        "adapter": str(Path(args.adapter).resolve()) if args.adapter else None,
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
