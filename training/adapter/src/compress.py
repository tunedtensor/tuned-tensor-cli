"""Self-distill a packed student on independent local instructions."""
import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import load_jsonl, load_suite_bundle, score_mc_batch
from compression_metrics import combined_reports, summarize
from memory_guard import MemoryGuard, GIB
from compression_codec import export, load


def corpus(rows, tok, steps, seed):
    # Split by unique prompt before packing. No benchmark is used for training or selection.
    prompts = list(dict.fromkeys(row["text"].strip() for row in rows))
    random.Random(seed).shuffle(prompts)

    def blocks(rows, n):
        buf = []
        for i, text in enumerate(rows):
            if i % 3 == 0:
                text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
            buf.extend(tok.encode(text, add_special_tokens=False))
            buf.append(tok.eos_token_id)
            if len(buf) >= n * 512:
                return torch.tensor(buf[:n * 512], device="cuda").reshape(n, 4, 128), i + 1
        raise ValueError("Insufficient calibration data")

    val, nv = blocks(prompts[:512], 4)
    train, nt = blocks(prompts[512:], steps)
    return train, val, {"train_prompts": nt, "validation_prompts": nv, "train_tokens": train.numel(),
                        "validation_tokens": val.numel()}


class Correction(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer
        self.a = nn.Parameter(torch.empty(rank, layer.in_features, device="cuda"))
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank, device="cuda"))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.layer(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


def attach(model, rank):
    updates = {}
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Linear) and name.startswith("model.layers.") and layer.out_features >= 128:
            block = Correction(layer, rank)
            model.set_submodule(name, block)
            updates[name + ".weight"] = block
    return updates


def loss(teacher, student, batch, pos):
    with torch.no_grad():
        target = teacher(input_ids=batch, logits_to_keep=pos, use_cache=False).logits.float().log_softmax(-1)
    pred = student(input_ids=batch, logits_to_keep=pos, use_cache=False).logits.float().log_softmax(-1)
    kl = (target.exp() * (target - pred)).sum(-1).mean()
    return kl, (target.argmax(-1) == pred.detach().argmax(-1)).float().mean()


@torch.no_grad()
def validate(teacher, student, val):
    metrics = [loss(teacher, student, b, torch.arange(1, 128, 2, device="cuda")) for b in val]
    return {"kl_nats": torch.stack([k for k, _ in metrics]).mean().item(),
            "top1_agreement": torch.stack([a for _, a in metrics]).mean().item()}


def train(args, rows):
    torch.manual_seed(42)
    guard = MemoryGuard(torch, "cuda")
    guard.plan(1, (26 if args.steps else 16) * GIB, 0)
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    stats = {"ternary": args.ternary, "steps": args.steps}
    if args.steps:
        batches, val, counts = corpus(rows, tok, args.steps, 42)
        stats.update(counts)
    teacher = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, use_safetensors=True,
                                                  dtype=torch.bfloat16).eval().requires_grad_(False)
    teacher._apply(lambda t: t.clone().cuda())
    stats["teacher_bytes"] = sum(w.nbytes for w in teacher.parameters())
    export(teacher, tok, args.folder, args.ternary)
    stats["packed_bytes"] = (args.folder / "packed.safetensors").stat().st_size
    print("Packed", stats, flush=True)
    if not args.steps:
        return stats
    student = load(args.folder)
    updates = attach(student, args.rank)
    params = [p for p in student.parameters() if p.requires_grad]
    stats["trainable"] = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .95), fused=True)
    history = []
    best = float("inf")
    start = time.monotonic()
    for step in range(args.steps + 1):
        guard.check()
        if step % 24 == 0 or step == args.steps:
            metrics = validate(teacher, student, val)
            if not math.isfinite(metrics["kl_nats"]):
                raise ValueError(f"Non-finite validation loss at step {step}")
            history.append({"step": step, **metrics})
            print("Validation", history[-1], round(time.monotonic() - start, 1), flush=True)
            if step and metrics["kl_nats"] < best:
                best = metrics["kl_nats"]
                stats["selected_step"] = step
                saved = {name + "/" + key: t.detach().bfloat16().cpu()
                         for name, block in updates.items() for key, t in [("A", block.a), ("B", block.b)]}
        if step == args.steps:
            break
        opt.param_groups[0]["lr"] = args.lr * min((step+1)/8, 1) * (.55 + .45 * math.cos(math.pi * step/args.steps))
        opt.zero_grad(set_to_none=True)
        kl, _ = loss(teacher, student, batches[step], torch.arange(step % 4, 128, 4, device="cuda"))
        kl.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 8 == 0:
            print("Step", step + 1, "KL", round(kl.item(), 5), "seconds", round(time.monotonic() - start, 1), flush=True)
    save_file(saved, args.folder / "distilled.safetensors")
    stats.update(history=history, rank=args.rank, lr=args.lr, steps=args.steps, seed=42,
                 ternary=args.ternary, correction_bytes=(args.folder / "distilled.safetensors").stat().st_size,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    return stats


# Hash ordered JSON values so equivalent JSONL whitespace and escaping are portable.
INPUTS = {
    "arc_challenge/test.jsonl": "64e0c74edbc7db152b93601293d667a97e4ffa78cd43bf1f4dcdd5efa342372e",
    "winogrande/validation.jsonl": "b20e235dc0b5594f2af6e23b5654bca1ce5f9223fe4d547108f975c4b9df31da",
    "hellaswag/validation.jsonl": "f1b1b5195ced6113d6a3e0fb66a20c212108f7f1153e64f30eb4008cd5092e6e",
    "mmlu/test.jsonl": "c0a7da7ab60ccb528a78d808991311a6c8ebafeca006b4b60bd2cc2ded151052",
    "harmless_alpaca/train.jsonl": "8f3dd7a11a99caaf4876798e3681f78b31236f8a630c9fe76a625e95119a3728",
}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def samples(root, count, seeds=(42, 2026)):
    primary, holdout = {}, {}
    for path in INPUTS:
        suite = path.split("/")[0]
        if suite == "harmless_alpaca":
            continue
        first = load_suite_bundle(suite, root, seed=seeds[0], max_examples=count)
        seen = {item[0] for item in first.items}
        pool = load_suite_bundle(suite, root, seed=seeds[1], max_examples=1000)
        items = []
        for item in pool.items:
            if item[0] not in seen:
                items.append(item)
                seen.add(item[0])
            if len(items) == count:
                break
        if len(first.items) != count or len(items) != count:
            raise ValueError(f"Insufficient disjoint examples for {suite}")
        primary[suite] = first.system, first.items
        holdout[suite] = pool.system, sorted(items, key=lambda item: len(item[0]))
    return primary, holdout


@torch.inference_mode()
def evaluate(args, variant, splits):
    guard = MemoryGuard(torch, "cuda")
    guard.plan(1, 20 * GIB, 0)
    tok = AutoTokenizer.from_pretrained(args.base if variant == "bf16" else args.folder, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if variant == "bf16":
        model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, use_safetensors=True,
                                                      dtype=torch.bfloat16).eval()
        model._apply(lambda t: t.clone().cuda())
    else:
        model = load(args.folder, distilled=variant == "distilled")
    for reports, data, batch in splits:
        scores = {}
        for suite, (system, items) in data.items():
            outcomes = []
            for i in range(0, len(items), batch):
                guard.check()
                outcomes.extend(score_mc_batch(model, tok, items[i:i+batch], system, "cuda"))
            scores[suite] = dict(correct=sum(outcomes), total=len(items), outcomes="".join(map(str, outcomes)),
                                 items_sha256=digest([system, items]))
            print(variant, suite, sum(outcomes), "/", len(items), flush=True)
        reports[variant] = {"suites": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "benchmarks-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--muse-512", action="store_true")
    parser.add_argument("--fetch-eval", action="store_true")
    args = parser.parse_args()
    spec = json.loads((args.output / "tunedtensor.json").read_text(encoding="utf-8"))
    kd = spec["distillation"]
    args.folder = args.output / "student"
    muse = spec["base_model"] == "meta-models/Muse-Glimmer-1.5-30B"
    formats = ("int4", "q4_k_m") if muse else ("int4", "int4-ternary-up")
    if spec["quantization"] not in formats or (muse and kd):
        raise ValueError("Unsupported compression for this model")
    args.ternary = spec["quantization"] == "int4-ternary-up"
    args.steps = kd["steps"] if kd else 0
    if kd:
        args.rank, args.lr = kd["rank"], kd["learning_rate"]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Compression requires a local CUDA GPU with BF16 support.")
    inputs = {}
    prompts = []
    for path, expected in INPUTS.items():
        calibration = path.startswith("harmless_alpaca/")
        if calibration and not kd:
            continue
        rows = load_jsonl(args.benchmarks_dir / path)
        inputs[path] = digest(rows)
        if inputs[path] != expected:
            raise ValueError(f"Unexpected dataset content or order in {path}. Check the cached dataset.")
        if calibration:
            prompts = rows
    evaluation = spec["evaluation"]
    if args.muse_512 != bool(evaluation.get("generated")) or (args.muse_512 and not muse):
        raise ValueError("Generated evaluation must match the Muse spec")
    args.generated = None
    if args.muse_512:
        import muse_eval
        args.generated = muse_eval.prepare(args.benchmarks_dir / "muse-512", args.fetch_eval)
    first, second = samples(args.benchmarks_dir, evaluation["examples_per_suite"], evaluation["seeds"])
    if muse:
        from muse_compression import run
        training, primary, holdout = run(args, spec, first, second, digest)
    else:
        training = train(args, prompts)
        (args.folder / "training.json").write_text(json.dumps(training, indent=2) + "\n")
        primary, holdout = {}, {}
        for variant in (["bf16", "packed", "distilled"] if kd else ["bf16", "packed"]):
            gc.collect()
            torch.cuda.empty_cache()
            evaluate(args, variant, [(primary, first, 16), (holdout, second, 32)])
    training["bundle_bytes"] = sum(f.stat().st_size for f in args.folder.rglob("*") if f.is_file())
    report = {
        "spec": spec, "inputs_sha256": inputs, "device": torch.cuda.get_device_name(),
        "training": training, "primary": primary, "holdout": holdout,
        "primary_scores": summarize(primary), "holdout_scores": summarize(holdout),
        "combined": summarize(combined_reports(primary, holdout)),
    }
    if args.generated:
        report["generated"] = args.generated.summary()
    with (args.output / "report.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
