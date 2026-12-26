"""Generate directly from a local TT INT4 Muse checkpoint."""
import json
import sys
from pathlib import Path

import torch
from transformers import GenerationConfig

from muse_compression import as_chat, load_student, memory_guard, tokenizer


@torch.inference_mode()
def reply(folder, prompt, limit):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Muse INT4 inference needs a BF16-capable NVIDIA GPU and Triton")
    if not 1 <= limit <= 4096:
        raise ValueError("Expected a token limit from 1 to 4096")
    guard = memory_guard(packed=True)
    tok = tokenizer(folder)
    text = as_chat(tok, [{"role": "user", "content": prompt}]) + " to=user<|message|>"
    batch = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    model = load_student(folder, guard, packed=True)
    weights = sum(t.nbytes for t in (*model.parameters(), *model.buffers()))
    guard.check()
    config = GenerationConfig(do_sample=False, max_new_tokens=limit, pad_token_id=tok.pad_token_id,
                              eos_token_id=[200001, 200008], use_cache=True)
    if batch.input_ids.size(1) + limit > model.config.text_config.max_position_embeddings:
        raise ValueError("Prompt and output exceed the Muse context window")
    out = model.generate(**batch, generation_config=config, logits_to_keep=1)
    answer = out[0, batch.input_ids.size(1):]
    return {
        "text": tok.decode(answer, skip_special_tokens=True),
        "format": "tt-muse15-int4-v1",
        "model_tensor_bytes": weights,
        "peak_torch_cuda_bytes": torch.cuda.max_memory_allocated(),
    }


if __name__ == "__main__":
    print(json.dumps(reply(Path(sys.argv[1]), sys.stdin.read(), int(sys.argv[2]))))
