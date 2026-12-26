"""Artifact preparation only; vLLM owns HTTP, batching, streaming and tools."""
from __future__ import annotations

import json
import hmac
import os
import signal
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import configure_hugging_face_cache, resolve_adapter_path
from model_contract import (
    assert_certified_base_model_revision,
    assert_certified_model_config,
    is_certified_base_model,
)

class BearerAuthMiddleware:
    """Keep TT's auth boundary on ALL routes, including upstream admin APIs.

    vLLM's default bearer guard only covers selected API prefixes. This is
    transport admission only; requests/responses and generation stay upstream.
    """
    def __init__(self, app):
        self.app = app
        self.expected = os.environ["TT_API_KEY"].encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            authorization = dict(scope.get("headers", [])).get(b"authorization", b"")
            scheme, _, token = authorization.partition(b" ")
            if scheme.lower() != b"bearer" or not hmac.compare_digest(token, self.expected):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await send({"type": "http.response.start", "status": 401,
                                "headers": [(b"content-type", b"application/json")]})
                    await send({"type": "http.response.body", "body": b'{"error":"Unauthorized"}'})
                return
        await self.app(scope, receive, send)


def native_chat_template(model_source: str) -> str:
    source = Path(model_source)
    template_file = source / "chat_template.jinja"
    template = (template_file.read_text(encoding="utf-8") if template_file.is_file()
                else json.loads((source / "tokenizer_config.json").read_text())["chat_template"])
    if not isinstance(template, str):
        raise ValueError("Serving requires an unambiguous string chat template.")
    return template


def pin_native_content_format(args: list[str], model_source: str) -> None:
    if "--chat-template" not in args:
        return
    # The wrapper handles system content parts, which confuses upstream's AST
    # detection for string-only native templates. Detect the ORIGINAL template
    # using the detector from our pinned vLLM runtime, then pin that format.
    from vllm.renderers.hf import _detect_content_format
    content_format = _detect_content_format(native_chat_template(model_source), default="string")
    args += ["--chat-template-content-format", content_format]


def prepare_serving_adapter(adapter_path: str, temp_dir: Path) -> str:
    # Transformers trains Qwen's text-only model, but vLLM loads the repository's
    # conditional architecture, even with --language-model-only. Its LoRA mapper
    # expects the language_model prefix; otherwise it silently misses our layers.
    if os.environ.get("TT_BASE_MODEL") != "Qwen/Qwen3.5-2B":
        return adapter_path
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = Path(adapter_path)
    old = "base_model.model.model.layers."
    new = "base_model.model.model.language_model.layers."
    with safe_open(str(source / "adapter_model.safetensors"), framework="pt", device="cpu") as weights:
        if not any(key.startswith(old) for key in weights.keys()):
            return adapter_path
        tensors = {}
        for key in weights.keys():
            mapped = new + key[len(old):] if key.startswith(old) else key
            if mapped in tensors:
                raise ValueError("Adapter contains conflicting text and conditional layer names.")
            tensors[mapped] = weights.get_tensor(key)
        destination = temp_dir / "serving-adapter"
        destination.mkdir()
        save_file(tensors, str(destination / "adapter_model.safetensors"), metadata=weights.metadata())
    # Keep the verified archive and extracted training layout unchanged.
    (destination / "adapter_config.json").write_bytes((source / "adapter_config.json").read_bytes())
    return str(destination)


def build_vllm_args(
    model_source: str, adapter_path: str | None, temp_dir: Path,
    *, device_capability: tuple[int, int] | None = None,
) -> list[str]:
    args = [
        "serve", model_source,
        "--served-model-name", os.environ["TT_MODEL_NAME"],
        "--host", os.environ.get("TT_HOST", "127.0.0.1"),
        "--port", os.environ.get("TT_PORT", "8000"),
        "--max-model-len", os.environ.get("TT_CONTEXT_LENGTH", "16384"),
        "--max-num-seqs", os.environ.get("TT_MAX_CONCURRENT_REQUESTS", "1"),
        "--gpu-memory-utilization", os.environ.get("TT_GPU_MEMORY_UTILIZATION", "0.8"),
        "--generation-config", "vllm",
        "--override-generation-config", json.dumps({
            "max_new_tokens": int(os.environ.get("TT_MAX_TOKENS", "512")),
            "temperature": float(os.environ.get("TT_TEMPERATURE", "0")),
            "top_p": float(os.environ.get("TT_TOP_P", "1")),
        }),
        "--language-model-only",
        "--no-enable-log-requests", "--no-enable-log-outputs",
    ]
    # The 0.35.0 FlashAttention 2 wheel fails to JIT on GB10 with the CUDA
    # 13.0 driver. Keep upstream backend selection on other GPUs.
    if device_capability == (12, 1):
        args += ["--attention-backend", "TRITON_ATTN"]
    if os.environ.get("TT_API_KEY"):
        args += ["--middleware", "serve.BearerAuthMiddleware"]
    if not is_certified_base_model(os.environ.get("TT_BASE_MODEL", "")):
        args += ["--load-format", "safetensors"]
    base = os.environ["TT_BASE_MODEL"]
    # Upstream model-specific parsers, not a TT parser or model-size heuristic.
    parser = {
        "Qwen/Qwen3.5-2B": "qwen3_xml",
        "Qwen/Qwen3.5-4B": "qwen3_xml",
        "Qwen/Qwen3.5-9B": "qwen3_xml",
        "Qwen/Qwen3.8-27B": "qwen3_xml",
        "google/gemma-4-E4B-it": "gemma4",
        "google/gemma-4-12B-it": "gemma4",
        "google/gemma-4-26B-A4B-it": "gemma4",
        "openai/gpt-oss-20b": "openai",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "qwen3_coder",
        "meta-models/Muse-Glimmer-30B": "muse_glimmer",
    }.get(base)
    if parser:
        args += ["--enable-auto-tool-choice", "--tool-call-parser", parser]
    if parser and base not in {"meta-models/Muse-Glimmer-30B", "openai/gpt-oss-20b"}:
        args += ["--default-chat-template-kwargs", '{"enable_thinking":false}']
    if adapter_path:
        config = json.loads((Path(adapter_path) / "adapter_config.json").read_text())
        adapter_base = config.get("base_model_name_or_path")
        if adapter_base not in {os.environ["TT_BASE_MODEL"], model_source}:
            raise ValueError("The adapter base does not match the verified serving model.")
        adapter_path = prepare_serving_adapter(adapter_path, temp_dir)
        base_name = "base:" + os.environ["TT_BASE_MODEL"]
        args[args.index("--served-model-name") + 1] = base_name
        args += ["--enable-lora", "--max-lora-rank", str(max(8, int(config["r"]))),
                 "--lora-modules", json.dumps({"name": os.environ["TT_MODEL_NAME"],
                 "path": adapter_path, "base_model_name": base_name})]
    prompt = os.environ.get("TT_SYSTEM_PROMPT", "").strip()
    if prompt:
        template = native_chat_template(model_source)
        from vllm.renderers.hf import _detect_content_format
        content_format = _detect_content_format(template, default="string")
        # Literal data, never prompt text interpolated as Jinja source. Preserve
        # tool calls/results verbatim while merging leading system context.
        prefix = "{%- set tt = namespace(system=" + json.dumps(prompt) + ", history=[]) -%}"
        prefix += "{%- for message in messages -%}{%- if message.role == 'system' -%}"
        # vLLM may normalize text into OpenAI content parts for the model's
        # native template. Merge those parts without stringifying the list.
        prefix += "{%- if message.content is string -%}"
        prefix += "{%- set tt.system = tt.system + '\\n\\n' + message.content -%}"
        prefix += "{%- else -%}{%- for part in message.content -%}{%- if part.type == 'text' -%}"
        prefix += "{%- set tt.system = tt.system + '\\n\\n' + part.text -%}"
        prefix += "{%- endif -%}{%- endfor -%}{%- endif -%}"
        prefix += "{%- else -%}{%- set tt.history = tt.history + [message] -%}{%- endif -%}{%- endfor -%}"
        # Match the ORIGINAL native template's expected content representation.
        system_content = "[{'type': 'text', 'text': tt.system}]" if content_format == "openai" else "tt.system"
        prefix += "{%- set messages = [{'role': 'system', 'content': " + system_content + "}] + tt.history -%}"
        path = temp_dir / "chat-template.jinja"
        path.write_text(prefix + template, encoding="utf-8")
        args += ["--chat-template", str(path)]
    return args


def prepare_model_source() -> str:
    base = os.environ["TT_BASE_MODEL"]
    revision = os.environ.get("TT_BASE_MODEL_REVISION")
    source = os.environ.get("TT_MODEL_SOURCE", base)
    assert_certified_base_model_revision(
        base,
        revision,
        "Serving base model revision",
        local_source=source != base and Path(source).is_dir(),
    )
    configure_hugging_face_cache(os.environ.get("HF_HOME"))
    if not Path(source).is_dir():
        if source != base:
            raise ValueError("Explicit serving snapshot is not an existing directory.")
        from huggingface_hub import snapshot_download
        source = snapshot_download(repo_id=base, revision=revision, local_files_only=True)
    config = json.loads((Path(source) / "config.json").read_text(encoding="utf-8"))
    assert_certified_model_config(config, "Serving model config", base)
    return str(Path(source).resolve())


def run_server() -> None:
    host = os.environ.get("TT_HOST", "127.0.0.1")
    port = int(os.environ.get("TT_PORT", "8000"))
    # Early diagnostic; upstream still owns the real bind and handles races.
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.bind((host, port))
    if os.environ.get("TT_API_KEY"):
        os.environ["VLLM_API_KEY"] = os.environ["TT_API_KEY"]
    with TemporaryDirectory(prefix="tt-serve-") as temp:
        if os.environ.get("TT_FOUNDATION_CHECKPOINT"):
            from foundation_export import export_foundation
            model_source = export_foundation(os.environ["TT_FOUNDATION_CHECKPOINT"],
                os.environ["TT_FOUNDATION_TOKENIZER"], Path(temp) / "foundation")
            adapter = None
        else:
            model_source = prepare_model_source()
            adapter = resolve_adapter_path(os.environ.get("TT_MODEL_ARTIFACT"), Path(temp))
        from vllm.platforms import current_platform
        args = build_vllm_args(model_source, adapter, Path(temp),
                               device_capability=current_platform.get_device_capability())
        pin_native_content_format(args, model_source)
        from vllm.entrypoints.cli.main import main
        previous = sys.argv
        try:
            sys.argv = ["vllm", *args]
            main()
        finally:
            sys.argv = previous


if __name__ == "__main__":
    # Ensure temporary artifacts unwind if stopped before upstream installs its
    # own graceful shutdown handlers. Node forwards signals to the whole group.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    run_server()
