from __future__ import annotations

import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from common import MemoryGuard, load_config, write_json
from data import END, decoded_byte_count, encode_generation_prompt, example_pairs, iter_corpus_documents, smoke_corpus, window_tokens
from model import bits_per_byte, generate, load_model


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_bpb(model, tokenizer: Tokenizer, corpus: str, sequence_length: int, device: torch.device, guard=None) -> dict[str, float | int]:
    windows = window_tokens(tokenizer.encode(corpus).ids, sequence_length)
    tensor = torch.tensor(windows[:8], dtype=torch.long, device=device)
    inputs = tensor[:, :-1]
    labels = tensor[:, 1:]
    model.eval()
    with torch.no_grad():
        batch = guard.model_batch(model, len(inputs), sequence_length) if guard else len(inputs)
        nll = torch.zeros((), device=device)
        for x, y in zip(inputs.split(batch), labels.split(batch)):
            if guard:
                guard.check()
            logits = model(x)
            nll += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
            del logits
    byte_count = max(decoded_byte_count(tokenizer, labels.detach().cpu().tolist()), 1)
    return {
        "nll": float(nll.item()),
        "bpb": bits_per_byte(nll, byte_count),
        "tokens": int(inputs.numel()),
        "bytes": int(byte_count),
    }


def evaluate_chat(
    model,
    tokenizer: Tokenizer,
    system_prompt: str,
    examples: list[dict[str, str]],
    device: torch.device,
    guard=None,
) -> dict[str, float | int | list[dict[str, str | bool]]]:
    rows: list[dict[str, str | bool]] = []
    correct = 0
    model.eval()
    for example in examples:
        if guard:
            guard.check()
        context_length = int(model.config["sequence_length"])
        prompt_ids, completion_tokens = encode_generation_prompt(
            tokenizer,
            system_prompt,
            example["input"],
            context_length,
            32,
        )
        tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated = generate(
            model,
            tokens,
            max_new_tokens=completion_tokens,
            stop_token_id=tokenizer.token_to_id(END),
        )[0].tolist()[len(prompt_ids):]
        text = tokenizer.decode(generated).split(END)[0].strip()
        matched = text == example["output"].strip()
        correct += int(matched)
        rows.append({"input": example["input"], "expected": example["output"], "actual": text, "match": matched})
    return {
        "examples": len(examples),
        "correct": correct,
        "accuracy": (correct / len(examples)) if examples else 0.0,
        "predictions": rows,
    }


def evaluate_inference(
    model,
    tokenizer: Tokenizer,
    system_prompt: str,
    user_prompt: str,
    device: torch.device,
) -> dict[str, float | int | str]:
    context_length = int(model.config["sequence_length"])
    prompt_ids, completion_tokens = encode_generation_prompt(
        tokenizer,
        system_prompt,
        user_prompt,
        context_length,
        32,
    )
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    started = time.perf_counter()
    generated = generate(model, tokens, max_new_tokens=completion_tokens)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - started, 1e-6)
    new_tokens = max(int(generated.size(1) - tokens.size(1)), 0)
    vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    return {
        "tokens": new_tokens,
        "seconds": elapsed,
        "tokens_per_second": new_tokens / elapsed,
        "vram_mb": vram_mb,
        "device": str(device),
    }


def main(argv: list[str] | None = None) -> None:
    config = load_config(argv)
    evaluator = str(config.get("evaluator") or "bpb")
    device = pick_device()
    guard = MemoryGuard(torch, device)
    tokenizer = Tokenizer.from_file(str(Path(config["tokenizer_dir"]) / "tokenizer.json"))
    model = load_model(config["model_dir"], map_location=device)
    examples = example_pairs(config.get("examples") or [])
    sequence_length = int(config.get("sequence_length") or model.config["sequence_length"])
    guard.model_batch(model, 1, sequence_length, last_token=True)
    output_dir = Path(config["output_dir"])
    metrics: dict = {"ok": True, "evaluator": evaluator, "device": str(device)}
    if evaluator == "bpb":
        validation_path = config.get("validation_path")
        if validation_path:
            validation_chars = int(config.get("validation_max_chars") or 2_000_000)
            corpus = "".join(iter_corpus_documents(validation_path, validation_chars))
            metrics["held_out"] = True
            metrics["validation_path"] = str(validation_path)
        else:
            corpus = smoke_corpus(examples, int(config.get("max_chars") or 20_000), extra=str(config.get("system_prompt") or ""))
            metrics["held_out"] = False
        metrics.update(evaluate_bpb(model, tokenizer, corpus, sequence_length, device, guard))
    elif evaluator == "chat":
        metrics.update(evaluate_chat(model, tokenizer, str(config.get("system_prompt") or ""), examples, device, guard))
    elif evaluator == "inference":
        prompt = examples[0]["input"] if examples else "hello"
        metrics.update(evaluate_inference(
            model,
            tokenizer,
            str(config.get("system_prompt") or ""),
            prompt,
            device,
        ))
    else:
        raise SystemExit(f"Unknown foundation evaluator: {evaluator}")
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "report.json", metrics)


if __name__ == "__main__":
    main()
