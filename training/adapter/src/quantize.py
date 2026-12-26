"""Create a standalone text GGUF with a trusted, locally built llama.cpp."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from model_contract import assert_certified_base_model, assert_certified_base_model_revision
from prefetch import verify_snapshot


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_snapshot(source, model_id):
    if read_config(source / "config.json").get("quantization_config"):
        raise ValueError("Use an unquantized checkpoint to avoid requantizing existing weights.")
    if not any(source.glob("model*.safetensors")):
        raise ValueError("Expected a local Transformers safetensors checkpoint.")
    # Some llama.cpp tokenizer loaders enable trust_remote_code.
    for name in ("config.json", "tokenizer_config.json"):
        if read_config(source / name).get("auto_map"):
            raise ValueError("GGUF export does not support custom model or tokenizer code.")
    verify_snapshot(source, expected_model_id=model_id)


def resolve_base(adapter, base):
    config = read_config(adapter / "adapter_config.json")
    if config.get("peft_type") != "LORA" or not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Expected LoRA adapter weights in adapter_model.safetensors.")
    metrics_path = adapter / "training-metrics.json"
    metrics = read_config(metrics_path) if metrics_path.exists() else {}
    repo = metrics.get("base_model") or config.get("base_model_name_or_path")
    revision = metrics.get("base_model_revision") or config.get("revision")
    if metrics.get("base_model") and config.get("base_model_name_or_path") != repo:
        raise ValueError("Adapter and training metadata disagree about the base model.")
    if config.get("revision") and revision != config["revision"]:
        raise ValueError("Adapter and training metadata disagree about the base revision.")
    if revision:
        assert_certified_base_model(repo)
        assert_certified_base_model_revision(repo, revision)
    if not base:
        if not revision:
            raise ValueError("Unpinned adapter. Supply its original local snapshot with --base.")
        from huggingface_hub import snapshot_download
        try:
            base = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        except FileNotFoundError as error:
            raise ValueError("Pinned base is not cached. Supply its original local snapshot with --base.") from error
    elif base.parent.name == "snapshots":
        if revision and base.name != revision:
            raise ValueError("Local snapshot does not match the adapter's pinned revision.")
        cache = base.parent.parent.name
        if repo and cache.startswith("models--") and cache != "models--" + repo.replace("/", "--"):
            raise ValueError("Local snapshot does not match the adapter's base repository.")
    if (base / "adapter_config.json").exists():
        raise ValueError("Expected the original base checkpoint, not another adapter.")
    check_snapshot(base, repo or "local/model")
    loader = metrics.get("model_loader", "causal_lm")
    if loader not in ("causal_lm", "image_text_to_text"):
        raise ValueError("Unsupported adapter model_loader.")
    return base, loader


def load_adapter_weights(tuned, adapter, mapping):
    # PeftModel.from_pretrained only warns about missing LoRA tensors and
    # silently ignores unexpected ones. Inspect the actual load before merging.
    result = tuned.load_adapter(str(adapter), adapter_name="default", local_files_only=True,
                                torch_device="cpu", key_mapping=mapping)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"Adapter weights do not match the base model. "
                         f"Missing {result.missing_keys[:3]}, unexpected {result.unexpected_keys[:3]}.")


def merge_adapter(adapter, base, destination):
    from peft import PeftConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    base, loader_name = resolve_base(adapter, base)
    loader = AutoModelForImageTextToText if loader_name == "image_text_to_text" else AutoModelForCausalLM
    model, info = loader.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                                         use_safetensors=True, dtype="auto", output_loading_info=True)
    if info["missing_keys"]:
        raise ValueError(f"Base model is missing weights {list(info['missing_keys'])[:3]}.")
    config = PeftConfig.from_pretrained(str(adapter), local_files_only=True)
    config.inference_mode = True
    mapping = getattr(model, "_checkpoint_conversion_mapping", {})
    tuned = get_peft_model(model, config)
    load_adapter_weights(tuned, adapter, mapping)
    merged = tuned.merge_and_unload(safe_merge=True)
    merged.save_pretrained(destination)
    tokenizer = adapter if (adapter / "tokenizer.json").is_file() else base
    AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False).save_pretrained(destination)
    return base


def muse_text_source(source, tmp):
    """Keep Meta's low-reasoning text prompt, omitting tool syntax unsupported by llama.cpp."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    marker = "TT_SYSTEM_INSERTION_POINT"
    example = tokenizer.apply_chat_template(
        [{"role": "system", "content": marker}, {"role": "user", "content": "test"}],
        tokenize=False, reasoning_effort="low", current_date=None, add_generation_prompt=True,
    )
    prefix, rest = example.split(marker + "\n\n")
    suffix, _ = rest.split("<|start|>user<|message|>test<|eot|><|start|>assistant")
    if not prefix.startswith(tokenizer.bos_token) or not suffix.endswith("<|eot|>"):
        raise ValueError("Unexpected Muse chat template")
    template = (
        "{{ bos_token }}" + prefix.removeprefix(tokenizer.bos_token)
        + "{% if messages and messages[0]['role'] in ['system', 'developer'] %}"
        + "{{ messages[0]['content'] }}\n\n{% endif %}" + suffix
        + "{% for m in messages %}{% if m['role'] == 'user' %}"
        + "<|start|>user<|message|>{{ m['content'] }}<|eot|>"
        + "{% elif m['role'] == 'assistant' %}"
        + "<|start|>assistant to=user<|message|>{{ m['content'] }}<|eot|>"
        + "{% elif not loop.first or m['role'] not in ['system', 'developer'] %}"
        + "{{ raise_exception('Expected text chat messages') }}{% endif %}{% endfor %}"
        + "{% if add_generation_prompt %}<|start|>assistant to=user<|message|>{% endif %}"
    )
    folder = Path(tmp) / "Muse-Glimmer-1.5-30B"
    folder.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                 "model.safetensors.index.json"):
        (folder / name).symlink_to((source / name).resolve(strict=True))
    for path in source.glob("model*.safetensors"):
        (folder / path.name).symlink_to(path.resolve(strict=True))
    (folder / "chat_template.jinja").write_text(template, encoding="utf-8")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", choices=["q4_k_m", "q5_k_m", "q8_0"], required=True)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    root = Path(os.environ["TT_LLAMA_CPP"])
    converter = root / "convert_hf_to_gguf.py"
    binary = root / "build" / "bin" / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize")
    if os.name == "nt" and not binary.exists():
        binary = binary.parent / "Release" / binary.name
    completion = binary.with_name("llama-completion" + binary.suffix)
    if not root.is_absolute() or not all(path.is_file() for path in (converter, binary, completion)):
        raise ValueError("Set TT_LLAMA_CPP to an absolute llama.cpp checkout with llama-quantize and llama-completion built in build/bin.")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        model = Path(tmp) / "merged"
        adapter_bytes = 0
        if (args.source / "adapter_config.json").exists():
            base = merge_adapter(args.source, args.base, model)
            adapter_bytes = (args.source / "adapter_model.safetensors").stat().st_size
        elif args.base:
            raise ValueError("--base requires a LoRA adapter.")
        else:
            base = model = args.source
            check_snapshot(model, "local/model")

        intermediate = Path(tmp) / "model.gguf"
        final = args.output / "model.gguf"
        # Transformers saves the Qwen3.5 language model without its optional
        # speculative head but leaves the extra layer count in its config.
        config = read_config(model / "config.json")
        if config.get("model_type") == "muse_glimmer" and config.get("text_config", {}).get("num_hidden_layers") == 52:
            model = muse_text_source(model, tmp)
        flags = ["--no-nextn"] if config.get("model_type") in ("qwen3_5_text", "qwen3_5_moe_text") else []
        subprocess.run([sys.executable, converter, model, "--outfile", intermediate, "--outtype", "auto", *flags], check=True)
        subprocess.run([binary, intermediate, final, args.format.upper()], check=True)

        sys.path.insert(0, str(root / "gguf-py"))
        import gguf
        reader = gguf.GGUFReader(str(final))
        if not reader.tensors or not any(t.tensor_type.name.startswith("Q") for t in reader.tensors):
            raise ValueError("llama.cpp produced no quantized tensors.")
        # A structurally valid GGUF can still be missing a required layer.
        subprocess.run([completion, "-m", final, "-ngl", "0", "-c", "64", "-n", "1",
                        "--no-warmup", "--no-conversation", "-p", "Hello"], check=True)
        size = adapter_bytes + sum(f.stat().st_size for f in base.glob("model*.safetensors"))
        (args.output / "sizes.json").write_text(json.dumps({"source_bytes": size}))


if __name__ == "__main__":
    main()
