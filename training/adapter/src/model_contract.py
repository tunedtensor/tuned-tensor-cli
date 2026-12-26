from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_guard import MemoryGuard


CERTIFIED_BASE_MODEL = "Qwen/Qwen3.5-2B"
QWEN_3_5_4B_BASE_MODEL = "Qwen/Qwen3.5-4B"
QWEN_3_5_9B_BASE_MODEL = "Qwen/Qwen3.5-9B"
QWEN_3_8_27B_BASE_MODEL = "Qwen/Qwen3.8-27B"
GEMMA_4_E4B_BASE_MODEL = "google/gemma-4-E4B-it"
GEMMA_4_12B_BASE_MODEL = "google/gemma-4-12B-it"
GEMMA_4_26B_A4B_BASE_MODEL = "google/gemma-4-26B-A4B-it"
GPT_OSS_20B_BASE_MODEL = "openai/gpt-oss-20b"
NEMOTRON_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MUSE_GLIMMER_BASE_MODEL = "meta-models/Muse-Glimmer-30B"
# Immutable Hugging Face revisions reviewed and certified for local fine-tuning.
QWEN_BASE_MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
QWEN_3_5_4B_BASE_MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
QWEN_3_5_9B_BASE_MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
QWEN_3_8_27B_BASE_MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
GEMMA_4_E4B_BASE_MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
GEMMA_4_12B_BASE_MODEL_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
GEMMA_4_26B_A4B_BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
GPT_OSS_20B_BASE_MODEL_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
# Node validates local snapshots against this revision and its certified file
# digests before invoking Python.
NEMOTRON_BASE_MODEL_REVISION = "ce38b6ab8b252b4b8ee7165b4605e93191cafd73"
MUSE_GLIMMER_BASE_MODEL_REVISION = "a4e59da52a7bc87ae7251dd5545c0dd437c44b68"
CERTIFIED_BASE_MODEL_REVISIONS: dict[str, str] = {
    CERTIFIED_BASE_MODEL: QWEN_BASE_MODEL_REVISION,
    QWEN_3_5_4B_BASE_MODEL: QWEN_3_5_4B_BASE_MODEL_REVISION,
    QWEN_3_5_9B_BASE_MODEL: QWEN_3_5_9B_BASE_MODEL_REVISION,
    QWEN_3_8_27B_BASE_MODEL: QWEN_3_8_27B_BASE_MODEL_REVISION,
    GEMMA_4_E4B_BASE_MODEL: GEMMA_4_E4B_BASE_MODEL_REVISION,
    GEMMA_4_12B_BASE_MODEL: GEMMA_4_12B_BASE_MODEL_REVISION,
    GEMMA_4_26B_A4B_BASE_MODEL: GEMMA_4_26B_A4B_BASE_MODEL_REVISION,
    GPT_OSS_20B_BASE_MODEL: GPT_OSS_20B_BASE_MODEL_REVISION,
    NEMOTRON_BASE_MODEL: NEMOTRON_BASE_MODEL_REVISION,
    MUSE_GLIMMER_BASE_MODEL: MUSE_GLIMMER_BASE_MODEL_REVISION,
}
CERTIFIED_BASE_MODELS = tuple(CERTIFIED_BASE_MODEL_REVISIONS.keys())
# Any other Hugging Face repo may be trained as an uncertified causal LM when
# the run pins an immutable commit. Node enforces the same contract.
HUGGING_FACE_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
COMMIT_SHA = re.compile(r"[0-9a-fA-F]{40}")


def check_weight_storage(guard: MemoryGuard, source: str, revision: str | None) -> None:
    """Estimate CUDA storage from local tensor headers before staging any weights."""
    if guard.limit is None:
        return
    directory = Path(source)
    if not directory.is_dir():
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(source, "config.json", revision=revision)
        if not isinstance(cached, str):
            return
        directory = Path(cached).parent
    from safetensors import safe_open
    single = directory / "model.safetensors"
    shards = [single] if single.is_file() else sorted(directory.glob("model-*-of-*.safetensors"))
    # Only count ordinary floating-point weights. Packed/quantized formats
    # and runtime-only buffers are covered by the allocator limit.
    size = 0
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as weights:
            for name in weights.keys():
                tensor = weights.get_slice(name)
                if tensor.get_dtype() in ("BF16", "F16", "F32"):
                    size += 2 * math.prod(tensor.get_shape())
    if size:
        guard.plan(1, size, 0)


def cuda_model_load_device_map(torch_runtime: Any) -> dict[str, int] | None:
    """Stage on CPU before CUDA transfer when host and GPU share memory.

    Direct CUDA loading can retain a second host copy until checkpoint readers
    close. CPU-first loading lets those readers close before the CUDA transfer.
    """
    index = torch_runtime.cuda.current_device()
    integrated = torch_runtime.cuda.get_device_properties(index).is_integrated
    return None if integrated else {"": index}


CERTIFIED_ARCHITECTURES: tuple[dict[str, Any], ...] = (
    {
        "model_id": CERTIFIED_BASE_MODEL,
        "model_type": "qwen3_5",
        "text_model_type": "qwen3_5_text",
        "architecture": "Qwen3_5ForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "intermediate_size": 6144,
            "vocab_size": 248320,
        },
    },
    {
        "model_id": QWEN_3_5_4B_BASE_MODEL,
        "model_type": "qwen3_5",
        "text_model_type": "qwen3_5_text",
        "architecture": "Qwen3_5ForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2560,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "intermediate_size": 9216,
            "vocab_size": 248320,
        },
    },
    {
        "model_id": QWEN_3_5_9B_BASE_MODEL,
        "model_type": "qwen3_5",
        "text_model_type": "qwen3_5_text",
        "architecture": "Qwen3_5ForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "qwen3_5_text",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "intermediate_size": 12288,
            "vocab_size": 248320,
        },
    },
    {
        "model_id": QWEN_3_8_27B_BASE_MODEL,
        "model_type": "qwen3_5",
        "text_model_type": "qwen3_5_text",
        "architecture": "Qwen3_5ForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "intermediate_size": 17408,
            "vocab_size": 248320,
        },
    },
    {
        "model_id": GEMMA_4_E4B_BASE_MODEL,
        "model_type": "gemma4",
        "text_model_type": "gemma4_text",
        "architecture": "Gemma4ForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "gemma4_text",
            "hidden_size": 2560,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "intermediate_size": 10240,
            "vocab_size": 262144,
            "enable_moe_block": False,
            "hidden_size_per_layer_input": 256,
        },
    },
    {
        "model_id": GEMMA_4_12B_BASE_MODEL,
        "model_type": "gemma4_unified",
        "text_model_type": "gemma4_unified_text",
        "architecture": "Gemma4UnifiedForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 3840,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 15360,
            "vocab_size": 262144,
            "enable_moe_block": False,
            "hidden_size_per_layer_input": 0,
        },
    },
    {
        "model_id": GEMMA_4_26B_A4B_BASE_MODEL,
        "model_type": "gemma4",
        "text_model_type": "gemma4_text",
        "architecture": "Gemma4ForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "gemma4_text",
            "hidden_size": 2816,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 2112,
            "vocab_size": 262144,
            "num_experts": 128,
            "top_k_experts": 8,
            "enable_moe_block": True,
            "hidden_size_per_layer_input": 0,
        },
    },
    {
        "model_id": GPT_OSS_20B_BASE_MODEL,
        "model_type": "gpt_oss",
        "text_model_type": None,
        "architecture": "GptOssForCausalLM",
        "nested_text_config": False,
        "fields": {
            "hidden_size": 2880,
            "num_hidden_layers": 24,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "intermediate_size": 2880,
            "vocab_size": 201088,
            "num_local_experts": 32,
            "num_experts_per_tok": 4,
        },
    },
    {
        "model_id": MUSE_GLIMMER_BASE_MODEL,
        "model_type": "muse_glimmer",
        "text_model_type": "muse_glimmer_text",
        "architecture": "MuseGlimmerForConditionalGeneration",
        "nested_text_config": True,
        "fields": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 6656,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "intermediate_size": 19968,
            "vocab_size": 202048,
        },
    },
    {
        "model_id": NEMOTRON_BASE_MODEL,
        "model_type": "nemotron_h",
        "text_model_type": None,
        "architecture": "NemotronHForCausalLM",
        "nested_text_config": False,
        "fields": {
            "hidden_size": 2688,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "intermediate_size": 1856,
            "vocab_size": 131072,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "num_nextn_predict_layers": 1,
            "max_position_embeddings": 262144,
        },
    },
)


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _matches_model_type(model_type: Any, spec: dict[str, Any]) -> bool:
    return model_type == spec["model_type"] or (
        spec["text_model_type"] is not None and model_type == spec["text_model_type"]
    )


def _mismatch_for_spec(value: Any, label: str, spec: dict[str, Any]) -> str | None:
    model_type = _field(value, "model_type")
    architectures = _field(value, "architectures")
    model_id = spec["model_id"]
    if spec["nested_text_config"]:
        if model_type == spec["model_type"]:
            target = _field(value, "text_config")
            if (
                not isinstance(architectures, (list, tuple))
                or spec["architecture"] not in architectures
                or target is None
            ):
                return f"{label} is not the certified {model_id} architecture"
        else:
            # AutoModelForCausalLM exposes the selected text sub-config after
            # dispatching the verified repository-level config.
            target = value
        prefix = "text_config."
    else:
        if (
            not isinstance(architectures, (list, tuple))
            or spec["architecture"] not in architectures
        ):
            return f"{label} is not the certified {model_id} architecture"
        target = value
        prefix = ""

    for name, expected in spec["fields"].items():
        actual = _field(target, name)
        if actual != expected:
            return (
                f"{label} is not the certified {model_id} architecture: "
                f"{prefix}{name} must be {expected!r}, got {actual!r}"
            )
    return None


def assert_certified_model_config(
    value: Any,
    label: str = "base-model config",
    expected_model_id: str | None = None,
) -> None:
    if expected_model_id and not is_certified_base_model(expected_model_id):
        # No reviewed architecture exists for an uncertified model.
        return
    model_type = _field(value, "model_type")

    if expected_model_id:
        spec = next((item for item in CERTIFIED_ARCHITECTURES if item["model_id"] == expected_model_id), None)
        if spec is None:
            raise ValueError(f"{label} is not a certified TT base-model architecture")
        if not _matches_model_type(model_type, spec):
            raise ValueError(f"{label} does not match requested base model {expected_model_id}")
        mismatch = _mismatch_for_spec(value, label, spec)
        if mismatch is not None:
            other = next(
                (
                    item for item in CERTIFIED_ARCHITECTURES
                    if item["model_id"] != expected_model_id
                    and _matches_model_type(model_type, item)
                    and _mismatch_for_spec(value, label, item) is None
                ),
                None,
            )
            if other is not None:
                raise ValueError(
                    f"{label} does not match requested base model {expected_model_id}; "
                    f"it matches {other['model_id']}"
                )
            raise ValueError(mismatch)
        return

    candidates = [item for item in CERTIFIED_ARCHITECTURES if _matches_model_type(model_type, item)]
    if not candidates:
        raise ValueError(f"{label} is not a certified TT base-model architecture")
    for spec in candidates:
        if _mismatch_for_spec(value, label, spec) is None:
            return
    if len(candidates) == 1:
        raise ValueError(_mismatch_for_spec(value, label, candidates[0]))
    names = " / ".join(item["model_id"] for item in candidates)
    raise ValueError(f"{label} is not a certified {names} architecture")


def is_certified_base_model(model_id: str) -> bool:
    return model_id in CERTIFIED_BASE_MODELS


def assert_certified_base_model(model_id: str, label: str = "base model") -> None:
    """Accept a certified model or an uncertified Hugging Face repo id."""
    if is_certified_base_model(model_id) or HUGGING_FACE_REPO_ID.fullmatch(model_id):
        return
    supported = ", ".join(CERTIFIED_BASE_MODELS)
    raise ValueError(f"{label} must be one of {supported} or a Hugging Face repo id; got {model_id!r}")


def assert_certified_base_model_revision(
    base_model: str,
    revision: str | None,
    label: str = "base model revision",
    *,
    local_source: bool = False,
) -> None:
    """Require the certified immutable revision for pinned training models.

    Certified models are bound here; local snapshot contents for models with
    file manifests are additionally verified by the Node runtime. An uncertified
    model must pin a commit SHA unless it loads from a local directory.
    """
    expected = CERTIFIED_BASE_MODEL_REVISIONS.get(base_model)
    if expected is None:
        if revision is None and local_source:
            return
        if revision is None or not COMMIT_SHA.fullmatch(str(revision)):
            raise ValueError(
                f"{label} must be a 40-character commit SHA for uncertified base model {base_model}; "
                f"got {revision!r}"
            )
        return
    if revision is None:
        raise ValueError(f"{label} is required for {base_model}")
    if revision != expected:
        raise ValueError(
            f"{label} must be {expected} for {base_model}; got {revision!r}"
        )


def parse_lora_target_modules(value: str | None) -> str | list[str]:
    raw = (value or "all-linear").strip()
    if raw == "all-linear":
        return raw
    modules = [item.strip() for item in raw.split(",")]
    if not modules or any(not item for item in modules):
        raise ValueError("LoRA target modules must be 'all-linear' or a comma-separated non-empty list")
    return modules


def chat_template_kwargs(model_id: str) -> dict[str, Any]:
    if model_id in {
        NEMOTRON_BASE_MODEL,
        QWEN_3_5_4B_BASE_MODEL,
        QWEN_3_5_9B_BASE_MODEL,
        QWEN_3_8_27B_BASE_MODEL,
    }:
        return {"enable_thinking": False}
    if model_id in {
        GEMMA_4_12B_BASE_MODEL,
        GEMMA_4_26B_A4B_BASE_MODEL,
    }:
        # Gemma 4 12B and 26B-A4B chat templates emit an empty thought channel
        # on add_generation_prompt=True when enable_thinking=False, which breaks
        # assistant-only SFT prefix alignment. enable_thinking=True keeps prompt
        # and full renders prefix-aligned across train and evaluate.
        return {"enable_thinking": True}
    return {}


def uncertified_load_kwargs(model_id: str) -> dict[str, Any]:
    """Refuse pickle weights for models TT has not reviewed."""
    return {} if is_certified_base_model(model_id) else {"use_safetensors": True}
