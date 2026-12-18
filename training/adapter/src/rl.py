"""Local LoRA reinforcement phase. The supervised adapter stays immutable."""
from pathlib import Path
from tempfile import TemporaryDirectory
import inspect
import json
import random

import torch
from peft import PeftModel
from transformers import GenerationConfig

import train as sft
from evaluate import resolve_adapter_path
from reinforcement import objective
from sft_data import _token_ids


def stop_token_ids(model_eos: int | list[int] | None, tokenizer_eos: int) -> list[int]:
    # Chat turn and document boundaries can differ (e.g. Qwen).
    ids = model_eos if isinstance(model_eos, list) else [model_eos]
    return list(dict.fromkeys(token for token in [*ids, tokenizer_eos] if token is not None))


def completion_logits(model, input_ids, count):
    # PEFT forwards kwargs, but only some underlying models accept logits_to_keep.
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    try:
        parameters = inspect.signature(getattr(base, "forward", base)).parameters
    except (TypeError, ValueError):
        parameters = {}
    kwargs = {"logits_to_keep": count} if "logits_to_keep" in parameters else {}
    # The last prompt position predicts the first completion token. Taking the
    # suffix also works for models that always return the full sequence.
    return model(input_ids=input_ids, use_cache=False, **kwargs).logits[0, -count:].float()


def rollout(model, tokenizer, messages, generation, context_limit):
    # The answer is available only to the scorer, never to the sampler.
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Expected a final assistant answer")
    ids = _token_ids(tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True,
        **sft.chat_template_kwargs(sft.hp("base_model")),
    ), "RL prompt")
    if len(ids) + generation.max_new_tokens > context_limit:
        raise ValueError("RL prompt and completion exceed max_seq_length")
    prompt = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        sequence = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                  generation_config=generation)
    # Recompute only the sampled actions under the same policy with gradients.
    # Dropout stays off in both passes. Include EOS in the likelihood.
    tokens = sequence[0, len(ids):]
    if not tokens.numel():
        raise ValueError("RL sample has no completion tokens")
    logits = completion_logits(model, sequence[:, :-1], tokens.numel())
    log_probs = -torch.nn.functional.cross_entropy(logits, tokens, reduction="none")
    # Never award a correct-looking prefix cut short by the token limit.
    finished = tokens[-1].item() in generation.eos_token_id
    answer = tokenizer.decode(tokens[:-1], skip_special_tokens=False).strip() if finished else ""
    return log_probs, answer


def main():
    sft.assert_certified_request()
    sft.require_cuda()
    guard = sft.MemoryGuard(torch, "cuda")
    seed = sft.hp_int("seed", 42)
    sft.set_seed(seed)
    algorithm, reward = sft.hp("rl_algorithm"), sft.hp("rl_reward")
    evaluate = objective(algorithm, reward)
    steps = sft.hp_int("rl_steps", 0)
    limit = sft.hp_int("rl_max_new_tokens", 0)
    rate = sft.hp_float("rl_learning_rate", 0)
    if not (1 <= steps <= 10000 and 1 <= limit <= 256 and 0 < rate <= 0.001):
        raise ValueError("Invalid RL training settings")

    rows = sft.load_rows()
    source = sft.resolve_model_source()
    sft.check_weight_storage(guard, source, sft.hp("base_model_revision"))
    base, tokenizer, _ = sft.create_model_and_tokenizer(source)
    with TemporaryDirectory() as tmp:
        source = resolve_adapter_path(sft.hp("rl_adapter"), Path(tmp))
        if not source or not (Path(source) / "adapter_config.json").is_file():
            raise ValueError("Missing supervised adapter")
        model = PeftModel.from_pretrained(base, source, is_trainable=True, local_files_only=True)
    model.eval()
    guard.model_batch(model, 1, sft.hp_int("max_seq_length", 2048), training=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=rate, weight_decay=0)
    # Full categorical sampling keeps the sampled policy equal to the scored policy.
    generation = GenerationConfig(do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                                  max_new_tokens=limit, pad_token_id=tokenizer.pad_token_id,
                                  eos_token_id=stop_token_ids(model.generation_config.eos_token_id, tokenizer.eos_token_id),
                                  use_cache=True)
    rng = random.Random(seed)
    total = 0.0
    for step in range(steps):
        guard.check()
        if step % len(rows) == 0:
            rng.shuffle(rows)
        messages = rows[step % len(rows)]["messages"]
        optimizer.zero_grad(set_to_none=True)
        log_probs, answer = rollout(model, tokenizer, messages, generation, sft.hp_int("max_seq_length", 2048))
        loss, score = evaluate(log_probs, answer, messages[-1]["content"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += score
        print(json.dumps({"step": step + 1, "reward": score, "loss": loss.item()}), flush=True)

    for config in model.peft_config.values():
        config.base_model_name_or_path = sft.hp("base_model")
        config.revision = sft.hp("base_model_revision")
    model.save_pretrained(sft.MODEL_DIR)
    tokenizer.save_pretrained(sft.MODEL_DIR)
    metrics = dict(algorithm=algorithm, reward=reward, steps=steps, mean_reward=total / steps,
                   training_rows=len(rows), seed=seed, learning_rate=rate, max_new_tokens=limit,
                   base_model=sft.hp("base_model"), base_model_revision=sft.hp("base_model_revision"))
    (sft.MODEL_DIR / "training-metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    sft.create_model_archive()


if __name__ == "__main__":
    main()
