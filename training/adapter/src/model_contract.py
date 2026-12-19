from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_guard import MemoryGuard


MODEL_PROFILES_PATH = Path(__file__).resolve().with_name("model_profiles.json")
SUPPORTED_MODEL_LOADERS = ("causal_lm", "image_text_to_text", "multimodal_lm", "auto")


def load_model_profiles(path: Path | None = None) -> dict[str, Any]:
    target = path or MODEL_PROFILES_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Unsupported model profiles schema in {target}")
    return data


MODEL_PROFILES: dict[str, Any] = load_model_profiles()
_CERTIFIED_BY_ID: dict[str, dict[str, Any]] = {
    entry["id"]: entry for entry in MODEL_PROFILES["certified_models"]
}
_CERTIFIED_BY_LOWER: dict[str, dict[str, Any]] = {
    entry["id"].lower(): entry for entry in MODEL_PROFILES["certified_models"]
}


def _require_certified_entry(model_id: str) -> dict[str, Any]:
    entry = _CERTIFIED_BY_ID.get(model_id)
    if entry is None:
        raise KeyError(f"Missing certified model profile for {model_id!r}")
    return entry


CERTIFIED_BASE_MODEL = "Qwen/Qwen3.5-2B"
NEMOTRON_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MUSE_GLIMMER_BASE_MODEL = "meta-models/Muse-Glimmer-30B"
# Immutable Hugging Face revisions reviewed for certified local fine-tuning.
QWEN_BASE_MODEL_REVISION = str(_require_certified_entry(CERTIFIED_BASE_MODEL)["revision"])
NEMOTRON_BASE_MODEL_REVISION = str(_require_certified_entry(NEMOTRON_BASE_MODEL)["revision"])
MUSE_GLIMMER_BASE_MODEL_REVISION = str(_require_certified_entry(MUSE_GLIMMER_BASE_MODEL)["revision"])
CERTIFIED_BASE_MODELS = tuple(entry["id"] for entry in MODEL_PROFILES["certified_models"])

CERTIFIED_QWEN_TEXT_CONFIG = dict(
    _require_certified_entry(CERTIFIED_BASE_MODEL)["config_contract"]["expected_fields"]
)
CERTIFIED_MUSE_GLIMMER_TEXT_CONFIG = dict(
    _require_certified_entry(MUSE_GLIMMER_BASE_MODEL)["config_contract"]["expected_fields"]
)
CERTIFIED_NEMOTRON_CONFIG = dict(
    _require_certified_entry(NEMOTRON_BASE_MODEL)["config_contract"]["expected_fields"]
)

# Any other Hugging Face repo may be trained as an uncertified model when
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


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _read_local_config(model_source: str | None, revision: str | None = None) -> dict[str, Any] | None:
    if not model_source:
        return None
    candidate = Path(model_source)
    if candidate.is_dir():
        config_path = candidate / "config.json"
        if config_path.is_file():
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8"))
                return loaded if isinstance(loaded, dict) else None
            except (OSError, json.JSONDecodeError):
                return None
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(model_source, "config.json", revision=revision)
    except Exception:
        return None
    if isinstance(cached, str) and Path(cached).is_file():
        try:
            loaded = json.loads(Path(cached).read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else None
        except (OSError, json.JSONDecodeError):
            return None
    return None


def resolve_family_profile(
    model_type: str | None = None,
    *,
    model_id: str | None = None,
    config: Any = None,
    profiles: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve an architecture family profile by certified model id or config model_type."""
    registry = profiles or MODEL_PROFILES
    families = registry.get("families", {})

    if model_id:
        certified = next(
            (entry for entry in registry.get("certified_models", []) if entry["id"].lower() == model_id.strip().lower()),
            None,
        )
        if certified is not None:
            family_name = certified.get("family")
            if family_name in families:
                return family_name, families[family_name]

    candidate_type = model_type or (_field(config, "model_type") if config is not None else None)
    if isinstance(candidate_type, str) and candidate_type.strip():
        normalized = candidate_type.strip().lower()
        for family_name, family_profile in families.items():
            types = family_profile.get("model_types") or ()
            if any(str(item).lower() == normalized for item in types):
                return family_name, family_profile

    return None, None


def _infer_loader_from_config(config: Any, *, profiles: dict[str, Any] | None = None) -> str:
    model_type = _field(config, "model_type")
    _, family = resolve_family_profile(model_type, config=config, profiles=profiles)
    if family and family.get("model_loader") and family["model_loader"] != "auto":
        return str(family["model_loader"])

    architectures = _field(config, "architectures") or ()
    arch_names = [str(item) for item in architectures] if isinstance(architectures, (list, tuple)) else []

    # Check transformers auto mappings when available so newly added upstream
    # architectures resolve without needing a TT code change.
    if isinstance(model_type, str) and model_type:
        try:
            from transformers.models.auto import modeling_auto
            causal_names = getattr(modeling_auto, "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES", {})
            image_text_names = getattr(modeling_auto, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", {})
            multimodal_names = getattr(modeling_auto, "MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES", {})
            if model_type in causal_names:
                return "causal_lm"
            if model_type in multimodal_names:
                return "multimodal_lm"
            if model_type in image_text_names:
                return "image_text_to_text"
        except Exception:
            pass

    if any("ForCausalLM" in name for name in arch_names):
        return "causal_lm"
    if any("ForMultimodalLM" in name for name in arch_names):
        return "multimodal_lm"
    if any("ForConditionalGeneration" in name for name in arch_names):
        return "image_text_to_text"
    return "causal_lm"


def assert_supported_model_loader(model_loader: str, label: str = "The bundled runtime") -> None:
    if model_loader not in SUPPORTED_MODEL_LOADERS:
        expected = ", ".join(SUPPORTED_MODEL_LOADERS)
        raise ValueError(
            f"{label} does not support model_loader={model_loader!r}; expected one of {expected}"
        )


def resolve_effective_model_loader(
    model_loader: str,
    *,
    config: Any = None,
    model_source: str | None = None,
    revision: str | None = None,
    model_id: str | None = None,
    profiles: dict[str, Any] | None = None,
) -> str:
    """Resolve `auto` into a concrete AutoModel loader name."""
    assert_supported_model_loader(model_loader)
    if model_loader != "auto":
        return model_loader

    registry = profiles or MODEL_PROFILES
    if model_id:
        certified = next(
            (entry for entry in registry.get("certified_models", []) if entry["id"].lower() == model_id.strip().lower()),
            None,
        )
        if certified is not None:
            certified_loader = certified.get("training", {}).get("model_loader")
            if certified_loader and certified_loader != "auto":
                return str(certified_loader)

    resolved_config = config if config is not None else _read_local_config(model_source, revision=revision)
    if resolved_config is not None:
        return _infer_loader_from_config(resolved_config, profiles=registry)
    return "causal_lm"


def resolve_auto_model_class(
    model_loader: str,
    *,
    config: Any = None,
    model_source: str | None = None,
    revision: str | None = None,
    model_id: str | None = None,
    transformers_module: Any = None,
    profiles: dict[str, Any] | None = None,
) -> tuple[str, Any]:
    """Return `(effective_loader, AutoModelClass)` for the requested loader."""
    effective = resolve_effective_model_loader(
        model_loader,
        config=config,
        model_source=model_source,
        revision=revision,
        model_id=model_id,
        profiles=profiles,
    )
    if transformers_module is None:
        import transformers as transformers_module  # type: ignore[no-redef]

    class_names = {
        "causal_lm": "AutoModelForCausalLM",
        "image_text_to_text": "AutoModelForImageTextToText",
        "multimodal_lm": "AutoModelForMultimodalLM",
    }
    attr = class_names[effective]
    model_class = getattr(transformers_module, attr, None)
    if model_class is None:
        raise RuntimeError(
            f"model_loader={effective!r} requires transformers.{attr}, which is not available "
            "in the installed transformers version."
        )
    return effective, model_class


def assert_certified_model_config(
    value: Any,
    label: str = "base-model config",
    expected_model_id: str | None = None,
    *,
    profiles: dict[str, Any] | None = None,
) -> None:
    registry = profiles or MODEL_PROFILES
    if expected_model_id and not is_certified_base_model(expected_model_id, profiles=registry):
        # No reviewed architecture exists for an uncertified model.
        return
    model_type = _field(value, "model_type")
    architectures = _field(value, "architectures")

    matched = next(
        (
            entry
            for entry in registry.get("certified_models", [])
            if model_type in entry["config_contract"]["model_types"]
        ),
        None,
    )
    if matched is None:
        raise ValueError(f"{label} is not a certified TT base-model architecture")

    actual_model_id = str(matched["id"])
    contract = matched["config_contract"]
    text_config_field = contract.get("text_config_field")
    repo_model_type = contract.get("repo_model_type")

    if text_config_field and model_type == repo_model_type:
        expected_arches = contract.get("architectures") or ()
        target = _field(value, text_config_field)
        if (
            not isinstance(architectures, (list, tuple))
            or not any(arch in architectures for arch in expected_arches)
            or target is None
        ):
            raise ValueError(f"{label} is not the certified {actual_model_id} architecture")
        field_prefix = f"{text_config_field}."
    elif text_config_field:
        # AutoModelForCausalLM exposes the selected text sub-config after it
        # dispatches the verified repository-level config.
        target = value
        field_prefix = f"{text_config_field}."
    else:
        expected_arches = contract.get("architectures") or ()
        if not isinstance(architectures, (list, tuple)) or not any(arch in architectures for arch in expected_arches):
            raise ValueError(f"{label} is not the certified {actual_model_id} architecture")
        target = value
        field_prefix = ""

    for name, expected in contract["expected_fields"].items():
        actual = _field(target, name)
        if actual != expected:
            raise ValueError(
                f"{label} is not the certified {actual_model_id} architecture: "
                f"{field_prefix}{name} must be {expected!r}, got {actual!r}"
            )
    if expected_model_id and expected_model_id != actual_model_id:
        raise ValueError(
            f"{label} does not match requested base model {expected_model_id}; "
            f"it matches {actual_model_id}"
        )


def is_certified_base_model(model_id: str, *, profiles: dict[str, Any] | None = None) -> bool:
    if profiles is None:
        return model_id in _CERTIFIED_BY_ID
    return any(entry["id"] == model_id for entry in profiles.get("certified_models", []))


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

    Certified model loads are bound here; local snapshot contents are
    additionally verified by the Node runtime. An uncertified model must pin a
    commit SHA unless it loads from a local directory.
    """
    entry = _CERTIFIED_BY_ID.get(base_model)
    expected = str(entry["revision"]) if entry is not None else None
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


def chat_template_kwargs(
    model_id: str | None = None,
    *,
    config: Any = None,
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve chat template kwargs from a certified model or architecture family profile."""
    registry = profiles or MODEL_PROFILES
    if model_id:
        certified = next(
            (entry for entry in registry.get("certified_models", []) if entry["id"].lower() == model_id.strip().lower()),
            None,
        )
        if certified is not None and isinstance(certified.get("chat_template_kwargs"), dict):
            return dict(certified["chat_template_kwargs"])

    _, family = resolve_family_profile(model_id=model_id, config=config, profiles=registry)
    if family and isinstance(family.get("chat_template_kwargs"), dict):
        return dict(family["chat_template_kwargs"])
    return {}


def serving_profile(
    model_id: str | None = None,
    *,
    config: Any = None,
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve serving parser / template flags from the declarative profile registry."""
    registry = profiles or MODEL_PROFILES
    if model_id:
        certified = next(
            (entry for entry in registry.get("certified_models", []) if entry["id"].lower() == model_id.strip().lower()),
            None,
        )
        if certified is not None and isinstance(certified.get("serving"), dict):
            return dict(certified["serving"])

    _, family = resolve_family_profile(model_id=model_id, config=config, profiles=registry)
    if family and isinstance(family.get("serving"), dict):
        return dict(family["serving"])
    return {}


def uncertified_load_kwargs(model_id: str) -> dict[str, Any]:
    """Refuse pickle weights for models TT has not reviewed."""
    return {} if is_certified_base_model(model_id) else {"use_safetensors": True}
