"""Opt-in CUDA contract fixture. Uses PEFT and a manual SGD loop, without Trainer."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train as peft


def main():
    peft.assert_certified_request()
    peft.require_cuda()
    peft.set_seed(peft.hp_int("seed", 42))
    base, tokenizer, _ = peft.create_model_and_tokenizer(peft.resolve_model_source())
    model = peft.apply_lora(base)
    model.train()
    data = peft.AssistantOnlyDataset(
        peft.load_rows(), tokenizer, max_length=peft.hp_int("max_seq_length", 2048),
        chat_template_kwargs=peft.chat_template_kwargs(peft.hp("base_model")),
    )
    batches = torch.utils.data.DataLoader(
        data, batch_size=peft.hp_int("per_device_train_batch_size", 1),
        collate_fn=peft.AssistantOnlyCollator(tokenizer.pad_token_id),
    )
    optimizer = torch.optim.SGD(
        (p for p in model.parameters() if p.requires_grad),
        lr=peft.hp_float("learning_rate", 0.0001),
    )
    steps = 0
    accumulation = peft.hp_int("gradient_accumulation_steps", 1)
    for _ in range(peft.hp_int("n_epochs", 1)):
        for i, batch in enumerate(batches):
            loss = model(**{key: value.cuda() for key, value in batch.items()}).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            group_size = min(accumulation, len(batches) - (i // accumulation) * accumulation)
            (loss / group_size).backward()
            if (i + 1) % accumulation == 0 or i + 1 == len(batches):
                optimizer.step()
                optimizer.zero_grad()
                steps += 1
    for config in model.peft_config.values():
        config.base_model_name_or_path = peft.hp("base_model")
        config.revision = peft.hp("base_model_revision")
    model.save_pretrained(peft.MODEL_DIR)
    tokenizer.save_pretrained(peft.MODEL_DIR)
    metrics = {"optimizer": "sgd", "steps": steps, "loss": loss.item(), "training_rows": len(data),
               "base_model": peft.hp("base_model"), "base_model_revision": peft.hp("base_model_revision")}
    (peft.MODEL_DIR / "training-metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
