from __future__ import annotations

import json
import os
import tarfile
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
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
    parse_lora_target_modules,
    uncertified_load_kwargs,
)
from sft_data import IGNORE_INDEX, build_assistant_only_example


TRAINING_DIR = Path(os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training"))
BASE_MODEL_DIR = Path(os.environ.get("SM_CHANNEL_BASE_MODEL", "/opt/ml/input/data/base_model"))
HYPERPARAMETERS_PATH = Path(
    os.environ.get("TT_HYPERPARAMETERS_PATH", "/opt/ml/input/config/hyperparameters.json")
)
MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
OUTPUT_DIR = Path(os.environ.get("SM_OUTPUT_DIR", "/opt/ml/output"))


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


def model_revision_kwargs(model_source: str) -> dict[str, str]:
    revision = hp("base_model_revision")
    return {"revision": revision} if revision and not Path(model_source).exists() else {}


def assert_certified_request() -> None:
    requested_model = hp("base_model", CERTIFIED_BASE_MODEL)
    assert_certified_base_model(str(requested_model), "Training base model")
    assert_certified_base_model_revision(
        str(requested_model),
        hp("base_model_revision"),
        "Training base model revision",
        local_source=Path(resolve_model_source()).is_dir(),
    )
    loader = hp("model_loader", "causal_lm")
    if loader not in ("causal_lm", "image_text_to_text"):
        raise ValueError(
            f"The bundled trainer does not support model_loader={loader!r}; "
            "expected causal_lm or image_text_to_text"
        )
def require_cuda() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "TT local training requires an NVIDIA CUDA GPU. "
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


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(TRAINING_DIR.rglob("*.jsonl")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} contains invalid JSON") from exc
            if not isinstance(row, dict) or "messages" not in row:
                raise ValueError(f"{path}:{line_number} must contain a messages array")
            rows.append(row)
    if not rows:
        raise ValueError(f"No chat JSONL rows found under {TRAINING_DIR}")
    return rows


def resolve_model_source() -> str:
    if BASE_MODEL_DIR.is_dir() and any(BASE_MODEL_DIR.iterdir()):
        return str(BASE_MODEL_DIR)
    return str(hp("base_model", CERTIFIED_BASE_MODEL))


class AssistantOnlyDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        *,
        max_length: int,
        chat_template_kwargs: dict[str, Any] | None = None,
    ):
        self.examples: list[dict[str, torch.Tensor]] = []
        for row_index, row in enumerate(rows, start=1):
            try:
                tokenized = build_assistant_only_example(
                    tokenizer,
                    row["messages"],
                    max_length=max_length,
                    chat_template_kwargs=chat_template_kwargs,
                )
            except Exception as exc:
                raise ValueError(f"Training row {row_index} is not valid chat SFT data: {exc}") from exc
            self.examples.append({
                key: torch.tensor(value, dtype=torch.long)
                for key, value in tokenized.items()
            })

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.examples[index]


class AssistantOnlyCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {
            "input_ids": pad_sequence(
                [feature["input_ids"] for feature in features],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [feature["attention_mask"] for feature in features],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [feature["labels"] for feature in features],
                batch_first=True,
                padding_value=IGNORE_INDEX,
            ),
        }


def create_model_and_tokenizer(model_source: str) -> tuple[Any, Any, torch.dtype]:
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
        raise ValueError(f"{hp('base_model', CERTIFIED_BASE_MODEL)} tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        raise ValueError(
            f"{hp('base_model', CERTIFIED_BASE_MODEL)} has no chat template; "
            "choose an instruct or chat variant of the model"
        )

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # Multimodal checkpoints whose text tower is not registered in the
    # causal-LM auto mapping (e.g. Muse Glimmer) load through
    # AutoModelForImageTextToText; the vision tower stays frozen and unused.
    model_class = (
        AutoModelForImageTextToText
        if hp("model_loader", "causal_lm") == "image_text_to_text"
        else AutoModelForCausalLM
    )
    load_device_map = cuda_model_load_device_map(torch)
    model = model_class.from_pretrained(
        model_source,
        **source_kwargs,
        **uncertified_load_kwargs(str(hp("base_model", CERTIFIED_BASE_MODEL))),
        dtype=dtype,
        device_map=load_device_map,
    )
    if load_device_map is None:
        model = model.to("cuda")
    assert_certified_model_config(
        model.config,
        expected_model_id=str(hp("base_model", CERTIFIED_BASE_MODEL)),
    )
    model.config.use_cache = False
    return model, tokenizer, dtype


def apply_lora(model: Any) -> Any:
    config = LoraConfig(
        r=hp_int("lora_rank", 16),
        lora_alpha=hp_int("lora_alpha", 32),
        lora_dropout=hp_float("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=parse_lora_target_modules(hp("lora_target_modules", "all-linear")),
    )
    return get_peft_model(model, config)


def create_model_archive() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = OUTPUT_DIR / "model.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(MODEL_DIR, arcname="model")
    return archive_path


class RecoveryCallback(TrainerCallback):
    def __init__(self, guard):
        self.guard = guard

    def on_step_begin(self, args, state, control, **kwargs):
        self.guard.check()

    def on_substep_end(self, args, state, control, **kwargs):
        self.guard.check()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 1:
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        # A killed worker can leave an incomplete checkpoint directory.
        if args.should_save:
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            (path / ".complete").touch(mode=0o600)


def latest_checkpoint(root: Path) -> str | None:
    complete = [path for path in root.glob("checkpoint-*")
                if path.name.removeprefix("checkpoint-").isdigit() and not path.is_symlink()
                and all((path / file).is_file() for file in (
                    ".complete", "adapter_model.safetensors", "trainer_state.json",
                    "optimizer.pt", "scheduler.pt", "rng_state.pth",
                ))]
    return str(max(complete, key=lambda path: int(path.name.removeprefix("checkpoint-")))) if complete else None


def run_training(rows: list[dict[str, Any]], model_source: str, guard: MemoryGuard) -> tuple[dict[str, Any], torch.dtype]:
    # Trainer seeds too late for randomly initialized LoRA weights.
    seed = hp_int("seed", 42)
    if not 0 <= seed <= 4294967295:
        raise ValueError("Training seed must be between 0 and 4294967295")
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer, dtype = create_model_and_tokenizer(model_source)
    model.config.use_cache = False
    model = apply_lora(model)
    if str(hp("gradient_checkpointing", "false")).lower() == "true":
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    dataset = AssistantOnlyDataset(
        rows,
        tokenizer,
        max_length=hp_int("max_seq_length", 2048),
        chat_template_kwargs=chat_template_kwargs(str(hp("base_model", CERTIFIED_BASE_MODEL))),
    )
    collator = AssistantOnlyCollator(tokenizer.pad_token_id)

    requested = hp_int("per_device_train_batch_size", 1)
    batch = guard.model_batch(
        model, requested, hp_int("max_seq_length", 2048), training=True, accumulate=True,
        checkpointing=str(hp("gradient_checkpointing", "false")).lower() == "true",
    )
    accumulation = hp_int("gradient_accumulation_steps", 8) * (requested // batch)
    recovery = os.environ.get("TT_RECOVERY_DIR")
    root = Path(recovery) if recovery else OUTPUT_DIR / "recovery"
    output_dir = root / f"{dtype}-{batch}-{accumulation}"
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    resume = latest_checkpoint(output_dir) if recovery else None
    if resume:
        print(f"[memory] Resuming from {resume}", flush=True)
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=hp_int("n_epochs", 3),
        learning_rate=hp_float("learning_rate", 0.00001),
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=accumulation,
        logging_steps=1,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        optim="adamw_torch",
        seed=seed,
        data_seed=seed,
        gradient_checkpointing=str(hp("gradient_checkpointing", "false")).lower() == "true",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=[RecoveryCallback(guard)],
    )
    result = trainer.train(resume_from_checkpoint=resume)

    # Saved adapters must remain loadable after a local or remote staging directory is removed.
    for adapter_config in model.peft_config.values():
        adapter_config.base_model_name_or_path = str(hp("base_model", CERTIFIED_BASE_MODEL))
        adapter_config.revision = hp("base_model_revision")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    return {
        **result.metrics,
        "seed": seed,
        "physical_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }, dtype


def main() -> None:
    started = time.time()
    assert_certified_request()
    cuda = require_cuda()
    guard = MemoryGuard(torch, "cuda")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    model_source = resolve_model_source()
    check_weight_storage(guard, model_source, hp("base_model_revision"))
    metrics, dtype = run_training(rows, model_source, guard)
    archive_path = create_model_archive()
    output_metrics = {
        "training_rows": len(rows),
        "base_model": hp("base_model", CERTIFIED_BASE_MODEL),
        "base_model_revision": hp("base_model_revision"),
        "model_source": model_source,
        "model_loader": hp("model_loader", "causal_lm"),
        "loss_mask": "final_assistant_only",
        "device": "cuda",
        "cuda_device": cuda["device_name"],
        "cuda_compute_capability": cuda["compute_capability"],
        "dtype": str(dtype).removeprefix("torch."),
        "train_runtime": round(time.time() - started, 3),
        **{key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))},
        "model_archive": str(archive_path),
    }
    metrics_json = json.dumps(output_metrics, indent=2)
    (MODEL_DIR / "training-metrics.json").write_text(metrics_json, encoding="utf-8")
    (OUTPUT_DIR / "training-metrics.json").write_text(metrics_json, encoding="utf-8")
    print(metrics_json)


if __name__ == "__main__":
    main()
