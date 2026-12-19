from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from model_contract import (
    MODEL_PROFILES,
    is_certified_base_model,
    resolve_auto_model_class,
    resolve_effective_model_loader,
    resolve_family_profile,
    chat_template_kwargs,
)
from sft_data import IGNORE_INDEX, build_assistant_only_example


def _load_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def probe_model_directory(
    model_dir: str | Path,
    *,
    model_id: str | None = None,
    requested_loader: str = "auto",
    tokenizer: Any | None = None,
    transformers_module: Any | None = None,
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a local model snapshot to verify TT fine-tuning compatibility.

    Checks config.json architecture support, remote-code requirements,
    resolved AutoModel loader, architecture family traits, and (when a
    tokenizer is available) assistant-only chat-template loss masking.
    """
    registry = profiles or MODEL_PROFILES
    root = Path(model_dir)
    issues: list[str] = []
    warnings: list[str] = []

    config = _load_json_if_present(root / "config.json")
    if config is None:
        return {
            "ok": False,
            "model_dir": str(root),
            "model_id": model_id,
            "certified": bool(model_id and is_certified_base_model(model_id, profiles=registry)),
            "issues": [f"Missing or invalid config.json in {root}"],
            "warnings": [],
        }

    model_type = config.get("model_type")
    architectures = config.get("architectures") or []
    uses_remote_code = bool(config.get("auto_map"))
    if uses_remote_code:
        issues.append(
            "config.json declares auto_map (requires trust_remote_code=True, which TT disables by default)"
        )

    family_name, family_profile = resolve_family_profile(
        model_type=model_type,
        model_id=model_id,
        config=config,
        profiles=registry,
    )
    traits = dict((family_profile or {}).get("traits") or {})
    if traits.get("looped_layers"):
        warnings.append(
            "Architecture uses looped/recurrent layers; verify activation memory and layer hooks."
        )
    if traits.get("fused_moe_experts"):
        warnings.append(
            "Architecture uses fused MoE experts; verify LoRA target modules cover intended layers."
        )

    effective_loader: str | None = None
    loader_class_name: str | None = None
    try:
        effective_loader = resolve_effective_model_loader(
            requested_loader,
            config=config,
            model_source=str(root),
            model_id=model_id,
            profiles=registry,
        )
        effective_loader, model_class = resolve_auto_model_class(
            effective_loader,
            config=config,
            model_source=str(root),
            model_id=model_id,
            transformers_module=transformers_module,
            profiles=registry,
        )
        loader_class_name = getattr(model_class, "__name__", str(model_class))
    except Exception as exc:
        issues.append(f"Unable to resolve model loader: {exc}")

    # Check if the installed transformers build recognizes model_type natively.
    native_transformers_support: bool | None = None
    if isinstance(model_type, str) and model_type:
        try:
            from transformers.models.auto import configuration_auto
            mapping = getattr(configuration_auto, "CONFIG_MAPPING_NAMES", {})
            native_transformers_support = model_type in mapping
            if not native_transformers_support:
                issues.append(
                    f"model_type={model_type!r} is not registered in the installed transformers version"
                )
        except Exception:
            native_transformers_support = None

    template_kwargs = chat_template_kwargs(model_id, config=config, profiles=registry)
    tokenizer_check: dict[str, Any] = {"checked": False}
    if tokenizer is None and (root / "tokenizer_config.json").is_file():
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                str(root),
                trust_remote_code=False,
                local_files_only=True,
            )
        except Exception as exc:
            issues.append(f"Unable to load tokenizer without remote code: {exc}")

    if tokenizer is not None:
        tokenizer_check["checked"] = True
        has_eos = getattr(tokenizer, "eos_token_id", None) is not None
        has_template = bool(getattr(tokenizer, "chat_template", None))
        tokenizer_check["has_eos_token"] = has_eos
        tokenizer_check["has_chat_template"] = has_template
        if not has_eos:
            issues.append("Tokenizer has no EOS token")
        if not has_template:
            issues.append("Tokenizer has no chat_template; choose an instruct/chat variant")
        if has_eos and has_template:
            sample_messages = [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Say hello."},
                {"role": "assistant", "content": "hello"},
            ]
            try:
                example = build_assistant_only_example(
                    tokenizer,
                    sample_messages,
                    max_length=512,
                    chat_template_kwargs=template_kwargs,
                )
                supervised_tokens = sum(1 for label in example["labels"] if label != IGNORE_INDEX)
                tokenizer_check["assistant_loss_mask_ok"] = supervised_tokens > 0
                tokenizer_check["supervised_tokens"] = supervised_tokens
                if supervised_tokens <= 0:
                    issues.append("Assistant-only loss masking produced zero supervised tokens")
            except Exception as exc:
                tokenizer_check["assistant_loss_mask_ok"] = False
                issues.append(f"Chat template / assistant loss masking failed: {exc}")

    return {
        "ok": len(issues) == 0,
        "model_dir": str(root),
        "model_id": model_id,
        "certified": bool(model_id and is_certified_base_model(model_id, profiles=registry)),
        "family": family_name,
        "model_type": model_type,
        "architectures": list(architectures) if isinstance(architectures, (list, tuple)) else [],
        "uses_remote_code": uses_remote_code,
        "native_transformers_support": native_transformers_support,
        "requested_loader": requested_loader,
        "effective_loader": effective_loader,
        "loader_class": loader_class_name,
        "chat_template_kwargs": template_kwargs,
        "traits": traits,
        "tokenizer": tokenizer_check,
        "issues": issues,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe a local model snapshot for TT compatibility.")
    parser.add_argument("model_dir", help="Path to local Hugging Face snapshot directory")
    parser.add_argument("--model-id", default=None, help="Optional Hugging Face repo id")
    parser.add_argument("--loader", default="auto", help="Requested model_loader (default: auto)")
    args = parser.parse_args(argv)
    report = probe_model_directory(
        args.model_dir,
        model_id=args.model_id,
        requested_loader=args.loader,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
