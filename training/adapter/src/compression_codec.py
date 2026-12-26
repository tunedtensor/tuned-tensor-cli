"""Research text-only Qwen3.5 checkpoint. Decode packed weights to BF16 for TT."""
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.initialization import no_init_weights


def pack4(tensor):
    # Affine per 64 weights. Refit endpoints to minimize squared weight error.
    x = tensor.float().reshape(-1, 64)
    low, high = torch.aminmax(x, dim=1, keepdim=True)
    step = (high - low) / 15
    mean = x.mean(1, keepdim=True)
    for _ in range(3):
        q = ((x - low) / step.clamp_min(1e-9)).round().clamp_(0, 15)
        center = q.mean(1, keepdim=True)
        u = q - center
        step = ((u * x).sum(1, keepdim=True) / u.square().sum(1, keepdim=True).clamp_min(1)).half().float()
        low = (mean - step * center).half().float()
    q = ((x - low) / step.clamp_min(1e-9)).round().clamp_(0, 15).byte()
    return {"int4": q[:, ::2] | (q[:, 1::2] << 4), "scale": step.half(), "offset": low.half()}


def pack3(tensor):
    # Ternary trial. Store five base-3 digits per byte plus one scale per 64 weights.
    x = tensor.float().reshape(-1, 64)
    step = 1.22 * x.square().mean(1, keepdim=True).sqrt()
    for _ in range(3):
        q = (x / step.clamp_min(1e-9)).round().clamp_(-1, 1)
        step = (q * x).sum(1, keepdim=True) / q.square().sum(1, keepdim=True).clamp_min(1)
    code = torch.nn.functional.pad((q + 1).byte().flatten(), (0, -q.numel() % 5)).view(-1, 5)
    digits = sum(code[:, i] * 3**i for i in range(5))
    return {"trits": digits, "scale": step.half()}


def decode(data, shape):
    if "raw" in data:
        return data["raw"]
    if "trits" in data:
        b = data["trits"]
        digits = torch.stack([(b // (3**i)) % 3 for i in range(5)], dim=1)
        q = digits.flatten()[:shape.numel()].view(-1, 64).float() - 1
    else:
        b = data["int4"]
        q = torch.stack([b & 15, b >> 4], dim=2).view(-1, 64).float()
    return (q * data["scale"] + data.get("offset", 0)).view(shape).bfloat16()


def encode(weight, ternary=False):
    if weight.ndim != 2 or weight.shape[0] < 128:
        return {"raw": weight.cpu()}
    pack = pack3 if ternary else pack4
    # A multiple of five rows keeps any base-3 padding in the final chunk.
    chunks = [pack(x) for x in weight.split(4095)]
    return {k: torch.cat([c[k] for c in chunks]).cpu() for k in chunks[0]}


@torch.no_grad()
def export(teacher, tok, folder, ternary=False):
    if teacher.config.model_type != "qwen3_5_text" or teacher.lm_head.weight is not teacher.model.embed_tokens.weight:
        raise ValueError("Expected Qwen3.5 with tied text weights")
    folder.mkdir(parents=True, exist_ok=False)
    teacher.config.save_pretrained(folder)
    teacher.generation_config.save_pretrained(folder)
    tok.save_pretrained(folder)
    packed = {}
    for name, weight in teacher.named_parameters():
        use_trits = ternary and name.endswith("mlp.up_proj.weight")
        fields = encode(weight, use_trits)
        packed.update({f"{name}/{k}": v.contiguous() for k, v in fields.items()})
    save_file(packed, folder / "packed.safetensors", metadata={"format": "tt-qwen35-pilot-v1"})


@torch.no_grad()
def load(folder: Path, distilled=False, device="cuda"):
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    if config.model_type != "qwen3_5_text" or not config.tie_word_embeddings:
        raise ValueError("Unexpected architecture")
    # Instantiate from local config only. Neither variant needs the teacher to load.
    # Every parameter below is replaced. Skip random CPU initialization on
    # inference-only loads, leaving training's RNG sequence untouched.
    inference = torch.is_inference_mode_enabled()
    with no_init_weights() if inference else nullcontext():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    if inference:
        # Allocate parameter storage directly but preserve the rotary buffers.
        model._apply(lambda t: torch.empty_like(t, device=device)
                     if isinstance(t, torch.nn.Parameter) else t.to(device))
        model.tie_weights()
    else:
        model.to(device)
    model.eval()
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Untied output head")
    packed = load_file(folder / "packed.safetensors")
    by_name = {}
    for key, tensor in packed.items():
        name, field = key.rsplit("/", 1)
        by_name.setdefault(name, {})[field] = tensor
    residual = load_file(folder / "distilled.safetensors") if distilled else {}
    # On shared-memory CUDA, stage one tensor at a time to avoid page faults
    # on direct GPU transfers from the mapped safetensors file.
    stage = torch.device(device).type == "cuda" and torch.cuda.get_device_properties(device).is_integrated
    for name, weight in model.named_parameters():
        fields = {k: (v.clone() if stage else v).to(device) for k, v in by_name.pop(name).items()}
        w = decode(fields, weight.shape)
        if name + "/A" in residual:
            a = residual.pop(name + "/A").to(device).float()
            b = residual.pop(name + "/B").to(device).float()
            w = torch.addmm(w.float(), b, a).bfloat16()
        weight.copy_(w)
    if by_name or residual:
        raise ValueError("Unused tensors")
    return model.requires_grad_(False)
