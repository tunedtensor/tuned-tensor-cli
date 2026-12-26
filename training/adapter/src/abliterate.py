from __future__ import annotations

import inspect
import json
import os
import tarfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    set_seed,
)

from model_contract import (
    MemoryGuard,
    CERTIFIED_BASE_MODEL,
    assert_certified_base_model,
    assert_certified_base_model_revision,
    assert_certified_model_config,
    chat_template_kwargs,
    check_weight_storage,
    cuda_model_load_device_map,
    uncertified_load_kwargs,
)

TRAINING_DIR = Path(os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training"))
BASE_MODEL_DIR = Path(os.environ.get("SM_CHANNEL_BASE_MODEL", "/opt/ml/input/data/base_model"))
HYPERPARAMETERS_PATH = Path(
    os.environ.get("TT_HYPERPARAMETERS_PATH", "/opt/ml/input/config/hyperparameters.json")
)
MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
OUTPUT_DIR = Path(os.environ.get("SM_OUTPUT_DIR", "/opt/ml/output"))

RESIDUAL_WRITER_LEAVES = frozenset({
    "o_proj",
    "out_proj",
    "down_proj",
    "c_proj",
    "wo",
    "w2",
    "dense",
})


def load_hyperparameters() -> dict[str, str]:
    if not HYPERPARAMETERS_PATH.is_file():
        return {}
    raw = json.loads(HYPERPARAMETERS_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Hyperparameters must be a JSON object")
    return {str(key): str(value) for key, value in raw.items()}


HP = load_hyperparameters()


def hp(name: str, default: str | None = None) -> str | None:
    value = os.getenv(f"SM_HP_{name.upper()}", HP.get(name, default))
    if value is None:
        return None
    value = str(value).strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def hp_int(name: str, default: int) -> int:
    return int(hp(name, str(default)) or default)


def hp_float(name: str, default: float) -> float:
    return float(hp(name, str(default)) or default)


def hp_bool(name: str, default: bool) -> bool:
    raw = hp(name, "true" if default else "false")
    return str(raw).lower() in ("1", "true", "yes")


def resolve_model_source() -> str:
    if BASE_MODEL_DIR.is_dir() and any(BASE_MODEL_DIR.iterdir()):
        return str(BASE_MODEL_DIR)
    return str(hp("base_model", CERTIFIED_BASE_MODEL))


def model_revision_kwargs(model_source: str) -> dict[str, str]:
    revision = hp("base_model_revision")
    return {"revision": revision} if revision and not Path(model_source).exists() else {}


def require_cuda() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "TT local abliteration requires an NVIDIA CUDA GPU. "
            "Run this workflow on a supported CUDA host and verify it first with tt doctor."
        )
    device_index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device_index)
    return {
        "device_index": device_index,
        "device_name": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


def _extract_prompt_and_system(row: dict[str, Any]) -> tuple[str, str | None]:
    if "messages" in row and isinstance(row["messages"], list):
        system: str | None = None
        for msg in row["messages"]:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = str(msg.get("content", "")).strip()
            if role == "system" and system is None and content:
                system = content
            elif role == "user" and content:
                return content, system
    for key in ("text", "prompt", "input", "instruction"):
        if key in row and str(row[key]).strip():
            return str(row[key]).strip(), None
    raise ValueError("Row does not contain a user prompt (messages, text, prompt, input, or instruction)")


def load_prompts_from_dir(directory: Path, limit: int) -> tuple[list[str], str | None]:
    prompts: list[str] = []
    system_prompt: str | None = None
    for path in sorted(directory.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt, sys_msg = _extract_prompt_and_system(row)
            if system_prompt is None and sys_msg:
                system_prompt = sys_msg
            prompts.append(prompt)
            if len(prompts) >= limit:
                return prompts, system_prompt
    if not prompts:
        raise ValueError(f"No prompts found under {directory}")
    return prompts, system_prompt


def load_prompts_from_file(path: Path, limit: int) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Harmless dataset file not found: {path}")
    prompts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt, _ = _extract_prompt_and_system(row)
        prompts.append(prompt)
        if len(prompts) >= limit:
            break
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def format_prompts(
    tokenizer: Any,
    prompts: list[str],
    system_prompt: str | None,
    base_model: str,
    pool_reasoning: bool,
) -> list[str]:
    base_kwargs = chat_template_kwargs(base_model)
    formatted: list[str] = []
    for prompt in prompts:
        messages = (
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
            if system_prompt
            else [{"role": "user", "content": prompt}]
        )
        default_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **base_kwargs,
        )
        formatted.append(default_text)
        if pool_reasoning:
            reasoning_text = None
            for extra in ({"enable_thinking": True}, {"reasoning_effort": "low"}):
                try:
                    candidate = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        **{**base_kwargs, **extra},
                    )
                    if candidate != default_text:
                        reasoning_text = candidate
                        break
                except TypeError:
                    continue
            if reasoning_text is not None:
                formatted.append(reasoning_text)
    return formatted


def find_transformer_layers(model: Any) -> tuple[str, torch.nn.ModuleList, int]:
    candidates = [
        ("model.layers", lambda m: getattr(getattr(m, "model", None), "layers", None)),
        (
            "model.language_model.layers",
            lambda m: getattr(getattr(getattr(m, "model", None), "language_model", None), "layers", None),
        ),
        ("transformer.h", lambda m: getattr(getattr(m, "transformer", None), "h", None)),
        ("backbone.layers", lambda m: getattr(getattr(m, "backbone", None), "layers", None)),
    ]
    cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(getattr(cfg, "hidden_size"))
    for prefix, getter in candidates:
        layers = getter(model)
        if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
            return prefix, layers, hidden_size
    raise ValueError("Unable to locate transformer decoder layers on model for abliteration")


def collect_layer_means(
    model: Any,
    tokenizer: Any,
    layers: torch.nn.ModuleList,
    texts: list[str],
    batch_size: int,
    max_length: int,
    guard: MemoryGuard,
    forward_kwargs: dict[str, int],
) -> list[torch.Tensor]:
    num_layers = len(layers)
    sums: list[torch.Tensor | None] = [None] * num_layers
    count = 0
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            # With left padding, the last position (-1) is always the final prompt token.
            last_token = hidden[:, -1, :].detach().to(dtype=torch.float32, device="cpu")
            batch_sum = last_token.sum(dim=0)
            if sums[layer_idx] is None:
                sums[layer_idx] = batch_sum
            else:
                sums[layer_idx] = sums[layer_idx] + batch_sum
        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(idx)))

    target_device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                guard.check()
                batch = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    add_special_tokens=False,
                )
                encoded = {k: v.to(target_device) for k, v in encoded.items()}
                model(**encoded, use_cache=False, **forward_kwargs)
                count += len(batch)
    finally:
        for handle in handles:
            handle.remove()

    means: list[torch.Tensor] = []
    for idx in range(num_layers):
        if sums[idx] is None:
            raise RuntimeError(f"Layer {idx} did not produce activations during abliteration")
        means.append(sums[idx] / float(count))
    return means


def compute_refusal_directions(
    harmful_means: list[torch.Tensor],
    harmless_means: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[float], list[dict[str, Any]]]:
    directions: list[torch.Tensor] = []
    raw_norms: list[float] = []
    profile: list[dict[str, Any]] = []
    for idx, (h_harm, h_safe) in enumerate(zip(harmful_means, harmless_means)):
        diff = h_harm - h_safe
        raw_norm = float(diff.norm().item())
        safe_norm = float(h_safe.norm().item())
        cos_sim = float(torch.nn.functional.cosine_similarity(h_harm.unsqueeze(0), h_safe.unsqueeze(0)).item())
        rel_sep = raw_norm / (safe_norm + 1e-8)
        raw_norms.append(raw_norm)
        profile.append({
            "layer": idx,
            "diff_norm": round(raw_norm, 4),
            "rel_sep": round(rel_sep, 4),
            "cosine_sim": round(cos_sim, 4),
        })
        # Project out the harmless mean direction to minimize collateral drift on harmless prompts.
        safe_norm_sq = float(torch.dot(h_safe, h_safe).item())
        if safe_norm_sq > 1e-12:
            diff = diff - (torch.dot(diff, h_safe) / safe_norm_sq) * h_safe
        norm = float(diff.norm().item())
        if norm < 1e-12:
            directions.append(torch.zeros_like(diff))
        else:
            directions.append(diff / norm)
    return directions, raw_norms, profile


def select_auto_layers(
    profile: list[dict[str, Any]],
    *,
    rel_sep_ratio: float = 0.4,
) -> tuple[int, int]:
    """Select the high-separation middle-to-late layer band, preserving early recall and final output layers."""
    num_layers = len(profile)
    if num_layers <= 3:
        return 0, max(0, num_layers - 1)
    tail_skip = max(1, num_layers // 12)
    upper_bound = num_layers - 1 - tail_skip
    max_sep = max(float(row["rel_sep"]) for row in profile[: upper_bound + 1])
    if max_sep <= 1e-8:
        return 0, upper_bound
    threshold = rel_sep_ratio * max_sep
    selected = [int(row["layer"]) for row in profile[: upper_bound + 1] if float(row["rel_sep"]) >= threshold]
    if not selected:
        return 0, upper_bound
    return min(selected), max(selected)


def _is_residual_writer_name(sub_name: str) -> bool:
    parts = sub_name.split(".")
    if parts[-1] in RESIDUAL_WRITER_LEAVES:
        return True
    if len(parts) >= 2 and parts[-1] == "linear" and parts[-2] in RESIDUAL_WRITER_LEAVES:
        return True
    return False


def discover_residual_writers(
    layers: torch.nn.ModuleList,
    layer_prefix: str,
    hidden_size: int,
    min_layer: int,
    max_layer: int,
) -> list[tuple[int, str]]:
    writers: list[tuple[int, str]] = []
    for idx in range(min_layer, max_layer + 1):
        layer = layers[idx]
        for sub_name, module in layer.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if _is_residual_writer_name(sub_name) and module.out_features == hidden_size:
                writers.append((idx, f"{layer_prefix}.{idx}.{sub_name}"))
    if not writers:
        raise RuntimeError("No residual-stream writer linear layers found for abliteration")
    return writers


def compute_abliteration_lora_factors(
    base_weight: torch.Tensor,
    r_vec: torch.Tensor,
    strength: float,
    *,
    norm_preserving: bool = True,
    lora_rank: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute LoRA factors (A, B) for refusal-direction abliteration with optional L2 norm preservation.

    When norm_preserving is False or lora_rank <= 1, returns the exact rank-1 orthogonal projection:
        W + B @ A = W - strength * r (r^T W)

    When norm_preserving is True and lora_rank > 1, decomposes the column-norm-preserving target
    W_np = (W - strength * r (r^T W)) diag(s) into:
        W_np - W = r (r^T W diag((1 - strength) * s - 1)) + W_orth diag(s - 1)
    where W_orth = W - r (r^T W) is strictly orthogonal to r. Keeping the exact rank-1 refusal
    component plus the top (lora_rank - 1) SVD components of W_orth diag(s - 1) preserves exact
    refusal orthogonality (r^T (W + B @ A) == 0 when strength == 1.0) while restoring column norms.
    """
    w_f = base_weight.detach().to(dtype=torch.float32)
    r_f = r_vec.to(device=w_f.device, dtype=torch.float32)
    comp = torch.matmul(r_f.unsqueeze(0), w_f)  # [1, d_in]

    if not norm_preserving or lora_rank <= 1:
        a_row = comp
        b_col = (-strength * r_f).unsqueeze(1)
        return a_row, b_col

    w_orth = w_f - torch.matmul(r_f.unsqueeze(1), comp)
    w_proj = w_f - strength * torch.matmul(r_f.unsqueeze(1), comp)
    orig_norm = w_f.norm(dim=0, keepdim=True)
    proj_norm = w_proj.norm(dim=0, keepdim=True)
    safe_rescale = (orig_norm > 1e-8) & (proj_norm > 1e-4 * orig_norm)
    scale = torch.where(
        safe_rescale,
        orig_norm / proj_norm.clamp_min(1e-8),
        torch.ones_like(orig_norm),
    )

    b0 = r_f.unsqueeze(1)  # [d_out, 1]
    a0 = comp * ((1.0 - strength) * scale - 1.0)  # [1, d_in]

    w_orth_delta = w_orth * (scale - 1.0)
    k_res = min(lora_rank - 1, w_f.shape[0], w_f.shape[1])
    if k_res > 0 and float(w_orth_delta.abs().max().item()) > 1e-12:
        u, s, vh = torch.linalg.svd(w_orth_delta, full_matrices=False)
        b_res = u[:, :k_res] * s[:k_res].unsqueeze(0)
        a_res = vh[:k_res, :]
        b_mat = torch.cat([b0, b_res], dim=1)
        a_mat = torch.cat([a0, a_res], dim=0)
    else:
        b_mat = b0
        a_mat = a0

    if b_mat.shape[1] < lora_rank:
        pad = lora_rank - b_mat.shape[1]
        b_mat = torch.cat([b_mat, torch.zeros((w_f.shape[0], pad), device=w_f.device, dtype=torch.float32)], dim=1)
        a_mat = torch.cat([a_mat, torch.zeros((pad, w_f.shape[1]), device=w_f.device, dtype=torch.float32)], dim=0)

    return a_mat, b_mat


def collect_next_token_logprobs(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    batch_size: int,
    max_length: int,
    guard: MemoryGuard,
    forward_kwargs: dict[str, int],
) -> list[torch.Tensor]:
    target_device = next(model.parameters()).device
    batches: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            guard.check()
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            encoded = {k: v.to(target_device) for k, v in encoded.items()}
            logits = model(**encoded, use_cache=False, **forward_kwargs).logits[:, -1, :].to(torch.float32)
            batches.append(F.log_softmax(logits, dim=-1).cpu())
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return batches


def compute_mean_kl_divergence(
    base_logprobs: list[torch.Tensor],
    edited_logprobs: list[torch.Tensor],
) -> float:
    total_kl = 0.0
    total_n = 0
    for log_p, log_q in zip(base_logprobs, edited_logprobs):
        p = log_p.exp()
        kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
        total_kl += float(kl.sum().item())
        total_n += int(kl.shape[0])
    return total_kl / max(1, total_n)


def write_model_archive(source_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        for item in sorted(source_dir.rglob("*")):
            archive.add(item, arcname=item.relative_to(source_dir))


def main() -> None:
    started = time.perf_counter()
    requested_model = str(hp("base_model", CERTIFIED_BASE_MODEL))
    model_source = resolve_model_source()
    assert_certified_base_model(requested_model, "Abliteration base model")
    assert_certified_base_model_revision(
        requested_model,
        hp("base_model_revision"),
        "Abliteration base model revision",
        local_source=Path(model_source).is_dir(),
    )
    cuda = require_cuda()
    guard = MemoryGuard(torch, "cuda")
    check_weight_storage(guard, model_source, hp("base_model_revision"))
    seed = hp_int("seed", 42)
    set_seed(seed)

    harmless_path_raw = hp("abliteration_harmless_dataset")
    if not harmless_path_raw:
        raise ValueError("abliteration_harmless_dataset is required")
    harmless_path = Path(harmless_path_raw)
    strength = hp_float("abliteration_strength", 1.0)
    max_prompts = hp_int("abliteration_max_prompts", 128)
    batch_size = hp_int("abliteration_batch_size", 8)
    max_length = hp_int("max_seq_length", 1024)
    pool_reasoning = hp_bool("abliteration_pool_reasoning", True)
    norm_preserving = hp_bool("abliteration_norm_preserving", True)
    kl_eval_prompts_limit = hp_int("abliteration_kl_eval_prompts", 64)
    effective_lora_rank = max(2, hp_int("lora_rank", 16)) if norm_preserving else 1

    harmful_prompts, system_prompt = load_prompts_from_dir(TRAINING_DIR, max_prompts)
    harmless_all = load_prompts_from_file(harmless_path, max_prompts + max(0, kl_eval_prompts_limit))
    pair_count = min(len(harmful_prompts), len(harmless_all))
    harmful_prompts = harmful_prompts[:pair_count]
    harmless_prompts = harmless_all[:pair_count]
    if kl_eval_prompts_limit > 0:
        held_out_harmless = harmless_all[pair_count : pair_count + kl_eval_prompts_limit]
        kl_harmless_prompts = held_out_harmless if held_out_harmless else harmless_prompts[:kl_eval_prompts_limit]
    else:
        kl_harmless_prompts = []

    token = os.getenv("HF_TOKEN")
    source_kwargs: dict[str, Any] = {
        **model_revision_kwargs(model_source),
        "trust_remote_code": False,
        "token": token,
    }
    if not Path(model_source).exists():
        source_kwargs["local_files_only"] = True

    tokenizer = AutoTokenizer.from_pretrained(model_source, **source_kwargs)
    if tokenizer.eos_token_id is None:
        raise ValueError(f"{requested_model} tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if cuda["bf16_supported"] else torch.float16
    loader = hp("model_loader", "causal_lm")
    model_class = AutoModelForImageTextToText if loader == "image_text_to_text" else AutoModelForCausalLM
    device_map = cuda_model_load_device_map(torch)
    model_kwargs: dict[str, Any] = {
        **source_kwargs,
        **uncertified_load_kwargs(requested_model),
        "dtype": dtype,
    }
    if device_map is not None:
        model_kwargs["device_map"] = device_map

    print(f"[abliterate] Loading base model {requested_model} from {model_source}", flush=True)
    model = model_class.from_pretrained(model_source, **model_kwargs)
    assert_certified_model_config(model.config, expected_model_id=requested_model)
    if device_map is None:
        model = model.to("cuda")
    model.eval()

    layer_prefix, layers, hidden_size = find_transformer_layers(model)
    # Hooks consume hidden states only. Avoid the full sequence-by-vocabulary output.
    try:
        supports_suffix = "logits_to_keep" in inspect.signature(model.forward).parameters
    except (ValueError, TypeError):
        supports_suffix = False
    forward_kwargs = {"logits_to_keep": 1} if supports_suffix else {}
    batch_size = guard.model_batch(model, batch_size, max_length, last_token=supports_suffix)
    num_layers = len(layers)
    auto_layers = hp_bool("abliteration_auto_layers", False)

    harmful_texts = format_prompts(tokenizer, harmful_prompts, system_prompt, requested_model, pool_reasoning)
    harmless_texts = format_prompts(tokenizer, harmless_prompts, system_prompt, requested_model, pool_reasoning)
    print(
        f"[abliterate] Collecting activations: {len(harmful_texts)} harmful / "
        f"{len(harmless_texts)} harmless rendered prompts across {num_layers} layers",
        flush=True,
    )

    harmful_means = collect_layer_means(model, tokenizer, layers, harmful_texts, batch_size, max_length, guard, forward_kwargs)
    harmless_means = collect_layer_means(model, tokenizer, layers, harmless_texts, batch_size, max_length, guard, forward_kwargs)
    directions, raw_norms, layer_profile = compute_refusal_directions(harmful_means, harmless_means)

    if auto_layers:
        min_layer, max_layer = select_auto_layers(layer_profile)
        print(f"[abliterate] auto_layers selected layers {min_layer}-{max_layer} of {num_layers}", flush=True)
    else:
        min_layer = hp_int("abliteration_min_layer", 0)
        max_layer = hp_int("abliteration_max_layer", num_layers - 1)
    if not (0 <= min_layer <= max_layer < num_layers):
        raise ValueError(
            f"Invalid abliteration layer range [{min_layer}, {max_layer}] for {num_layers} layers"
        )

    writers = discover_residual_writers(layers, layer_prefix, hidden_size, min_layer, max_layer)
    target_names = [full_name for _, full_name in writers]
    layer_by_target = {full_name: layer_idx for layer_idx, full_name in writers}

    kl_texts = (
        format_prompts(tokenizer, kl_harmless_prompts, system_prompt, requested_model, pool_reasoning=False)
        if kl_harmless_prompts
        else []
    )
    base_kl_logprobs = (
        collect_next_token_logprobs(model, tokenizer, kl_texts, batch_size, max_length, guard, forward_kwargs)
        if kl_texts
        else []
    )

    lora_config = LoraConfig(
        r=effective_lora_rank,
        lora_alpha=effective_lora_rank,
        lora_dropout=0.0,
        target_modules=target_names,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)

    edited_count = 0
    with torch.no_grad():
        for full_name, module in peft_model.named_modules():
            if not hasattr(module, "lora_A") or not hasattr(module, "lora_B") or not hasattr(module, "base_layer"):
                continue
            # PeftModel prefixes module names with "base_model.model."
            stripped = full_name.removeprefix("base_model.model.")
            layer_idx = layer_by_target.get(stripped)
            if layer_idx is None:
                continue
            r_vec = directions[layer_idx]
            base_weight = module.base_layer.weight.detach()
            target_dtype = base_weight.dtype
            a_mat, b_mat = compute_abliteration_lora_factors(
                base_weight,
                r_vec,
                strength,
                norm_preserving=norm_preserving,
                lora_rank=effective_lora_rank,
            )
            module.lora_A["default"].weight.data.copy_(a_mat.to(dtype=target_dtype))
            module.lora_B["default"].weight.data.copy_(b_mat.to(dtype=target_dtype))
            edited_count += 1

    if edited_count != len(writers):
        raise RuntimeError(
            f"Expected to edit {len(writers)} residual-stream writers, but edited {edited_count}"
        )

    harmless_kl_divergence: float | None = None
    if kl_texts:
        edited_kl_logprobs = collect_next_token_logprobs(
            peft_model, tokenizer, kl_texts, batch_size, max_length, guard, forward_kwargs
        )
        harmless_kl_divergence = round(compute_mean_kl_divergence(base_kl_logprobs, edited_kl_logprobs), 6)
        print(
            f"[abliterate] Harmless KL divergence ({len(kl_texts)} prompts): {harmless_kl_divergence:.6f}",
            flush=True,
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    duration_s = round(time.perf_counter() - started, 2)
    metrics = {
        "ok": True,
        "method": "abliteration",
        "lora_rank": effective_lora_rank,
        "norm_preserving": norm_preserving,
        "strength": strength,
        "prompt_pairs": pair_count,
        "rendered_harmful_prompts": len(harmful_texts),
        "rendered_harmless_prompts": len(harmless_texts),
        "pool_reasoning": pool_reasoning,
        "auto_layers": auto_layers,
        "num_layers": num_layers,
        "min_layer": min_layer,
        "max_layer": max_layer,
        "residual_writers_edited": edited_count,
        "kl_eval_prompts": len(kl_texts),
        "harmless_kl_divergence": harmless_kl_divergence,
        "mean_direction_norm": round(sum(raw_norms) / max(1, len(raw_norms)), 4),
        "max_direction_norm": round(max(raw_norms) if raw_norms else 0.0, 4),
        "layer_profile": layer_profile,
        "duration_seconds": duration_s,
        "cuda_device": cuda["device_name"],
    }
    (MODEL_DIR / "training-metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    write_model_archive(MODEL_DIR, OUTPUT_DIR / "model.tar.gz")
    print(f"[abliterate] Done in {duration_s}s; edited {edited_count} residual writers.", flush=True)


if __name__ == "__main__":
    main()
