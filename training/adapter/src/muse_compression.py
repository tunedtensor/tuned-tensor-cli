"""Staged text compression for Muse Glimmer 1.5. The teacher and student never coexist."""

import gc
import json

import torch
from benchmark import _predict_mc_choices
from compression_codec import decode, encode
from memory_guard import GIB, MemoryGuard, host_memory
from model_contract import check_weight_storage
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
from transformers.initialization import no_init_weights

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
LANGUAGE = "model.language_model."
FORMAT = "tt-muse15-int4-v1"


def memory_guard(*, packed=False):
    props = torch.cuda.get_device_properties(0)
    if not props.is_integrated:
        guard = MemoryGuard(torch, "cuda")
    else:
        # On GB10 the CUDA free counter excludes reclaimable file cache.
        guard = MemoryGuard(torch, "cpu")
        ceiling = int(props.total_memory * torch.cuda.memory.get_per_process_memory_fraction())
        guard.limit = min(ceiling, host_memory()[1] - guard.reserve - 4 * GIB)
        torch.cuda.memory.set_per_process_memory_fraction(guard.limit / props.total_memory)
    guard.plan(1, (20 if packed else 65) * GIB, 0)
    return guard


def tokenizer(path):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def text_only(model):
    if model.config.model_type != "muse_glimmer" or model.config.text_config.num_hidden_layers != 52:
        raise ValueError("Expected the Muse Glimmer 1.5 30B architecture")
    model.model.vision_tower = model.model.vision_adapter = model.model.vision_projection = None
    if model.lm_head.weight is model.model.language_model.embed_tokens.weight:
        raise ValueError("Expected separate output and embedding weights")
    return model.eval().requires_grad_(False)


def load_teacher(path, guard):
    check_weight_storage(guard, str(path), None)
    teacher = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
    )
    return text_only(teacher)._apply(lambda t: t.clone().cuda())


@torch.no_grad()
def export(teacher, tok, folder, guard):
    # Shard the packed tensors so host storage stays bounded on shared RAM.
    folder.mkdir(parents=True, exist_ok=False)
    teacher.config.save_pretrained(folder)
    teacher.generation_config.save_pretrained(folder)
    tok.save_pretrained(folder)
    files = []
    shard, size, original = {}, 0, 0

    def flush():
        path = folder / f"packed-{len(files):02}.safetensors"
        save_file(shard, path, metadata={"format": FORMAT})
        files.append(path.name)
        shard.clear()

    for name, param in teacher.named_parameters():
        guard.check()
        if not (name.startswith(LANGUAGE) or name == "lm_head.weight"):
            raise ValueError(f"Unexpected text weight {name}")
        original += param.nbytes
        for field, tensor in encode(param).items():
            shard[name + "/" + field] = tensor.contiguous()
            size += tensor.nbytes
        if size >= GIB:
            flush()
            size = 0
            print("Packed shard", len(files), flush=True)
    if shard:
        flush()
    (folder / "packed.json").write_text(json.dumps({"format": FORMAT, "shards": files}, indent=2) + "\n")
    return {"teacher_bytes": original, "packed_bytes": sum((folder / f).stat().st_size for f in files)}


def restore_int4(weight, fields, device):
    # Large untied vocabulary matrices would need tens of GB of decode scratch.
    per_row = weight.shape[1] // 64
    for start in range(0, weight.shape[0], 4096):
        dst = weight[start : start + 4096]
        rows = slice(start * per_row, (start + len(dst)) * per_row)
        block = {k: t[rows].clone().to(device) for k, t in fields.items()}
        dst.copy_(decode(block, dst.shape))


@torch.no_grad()
def load_student(folder, guard, device="cuda", *, packed=False):
    if packed:
        from muse_packed import install
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    with no_init_weights():
        model = text_only(AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16))
    weight_device = "meta" if packed else device
    model._apply(
        lambda t: torch.empty_like(t, device=weight_device) if isinstance(t, torch.nn.Parameter) else t.to(device)
    )
    weights = dict(model.named_parameters())
    manifest = json.loads((folder / "packed.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError("Invalid Muse compression format")
    for i, name in enumerate(manifest["shards"]):
        guard.check()
        if name != f"packed-{i:02}.safetensors":
            raise ValueError("Invalid packed shard name")
        grouped = {}
        for key, tensor in load_file(folder / name).items():
            param, field = key.rsplit("/", 1)
            grouped.setdefault(param, {})[field] = tensor
        for key, fields in grouped.items():
            weight = weights.pop(key)
            if packed:
                if set(fields) == {"raw"} and weight.ndim == 1:
                    raw = fields["raw"]
                    if raw.shape != weight.shape or raw.dtype != weight.dtype:
                        raise ValueError(f"Invalid Muse norm {key}")
                    module, param = key.rsplit(".", 1)
                    value = torch.nn.Parameter(raw.to(device=device, copy=True), requires_grad=False)
                    setattr(model.get_submodule(module), param, value)
                else:
                    install(model, key, fields, weight.shape, device)
                continue
            if "raw" in fields:
                weight.copy_(fields["raw"].clone())
                continue
            restore_int4(weight, fields, device)
    if weights:
        raise ValueError("Incomplete Muse checkpoint")
    return model


def as_chat(tok, messages):
    return tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, reasoning_effort="low", current_date=None
    )


def clear():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def score(model, tok, system, items, guard, digest):
    # Muse's template ends at the assistant header. Explicitly open the final response.
    texts = [
        as_chat(tok, [{"role": "system", "content": system}, {"role": "user", "content": q}])
        + " to=user<|message|>"
        for q, _, _ in items
    ]
    if any(len(tok.encode(c, add_special_tokens=False)) != 1 for _, choices, _ in items for c in choices):
        raise ValueError("Expected single-token labels")
    lengths = [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]
    if max(lengths) > 1024:
        raise ValueError("Refusing to truncate a Muse benchmark question")
    # Sort for padding efficiency, then restore the original question order.
    order = sorted(range(len(items)), key=lengths.__getitem__)
    answers = [None] * len(items)
    i = 0
    while i < len(order):
        guard.check()
        n = min(32, len(order) - i)
        while n > 1 and n * lengths[order[i + n - 1]] > 4096:
            n -= 1
        idx = order[i : i + n]
        enc = tok([texts[j] for j in idx], padding=True, add_special_tokens=False, return_tensors="pt").to(
            "cuda"
        )
        logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite Muse benchmark logits")
        preds = _predict_mc_choices(logits, tok, [items[j] for j in idx])
        for j, pred in zip(idx, preds):
            answers[j] = int(pred == items[j][2])
        i += n
    return {
        "correct": sum(answers),
        "total": len(items),
        "outcomes": "".join(map(str, answers)),
        "items_sha256": digest([system, items]),
        "max_tokens": max(lengths),
    }


def evaluate(model, tok, variant, first, second, guard, digest, output):
    out = {}
    for split, data in (("primary", first), ("holdout", second)):
        out[split] = {"suites": {}}
        for suite, (system, items) in data.items():
            result = score(model, tok, system, items, guard, digest)
            out[split]["suites"][suite] = result
            print(variant, split, suite, result["correct"], "/", len(items), flush=True)
            tmp = output / f"{variant}.json.tmp"
            tmp.write_text(json.dumps(out, indent=2) + "\n")
            tmp.replace(output / f"{variant}.json")
    return out


def evaluate_generation(args, model, tok, guard, variant):
    clear()
    scores = args.generated.run(model, tok, guard, variant, args.output)
    (args.output / f"{variant}-generated.json").write_text(json.dumps(scores, indent=2) + "\n")


def run(args, spec, first, second, digest):
    if spec["revision"] != REVISION or spec["quantization"] != "int4" or spec["distillation"] is not None:
        raise ValueError("Expected pinned Muse Glimmer 1.5 INT4 spec without distillation")
    guard = memory_guard()
    primary, holdout = {}, {}
    for variant, folder in (("bf16", args.base), ("packed", args.folder)):
        tok = tokenizer(folder)
        if variant == "bf16":
            model = load_teacher(folder, guard)
            stats = export(model, tok, args.folder, guard)
            stats.update(steps=0, ternary=False)
            (args.folder / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
        else:
            model = load_student(folder, guard)
        result = evaluate(model, tok, variant, first, second, guard, digest, args.output)
        if args.generated:
            evaluate_generation(args, model, tok, guard, variant)
        primary[variant], holdout[variant] = result["primary"], result["holdout"]
        del model
        clear()
    return stats, primary, holdout
