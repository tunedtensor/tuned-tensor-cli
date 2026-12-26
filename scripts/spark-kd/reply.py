"""Run a local prompt with the same BF16 reconstruction used for TT evaluation."""
import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from memory_guard import MemoryGuard, GIB
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/adapter/src"))
from compression_codec import load


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("prompt")
    ap.add_argument("--before-distillation", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()
    guard = MemoryGuard(torch, "cuda")
    guard.plan(1, 12 * GIB, 0)
    tok = AutoTokenizer.from_pretrained(args.folder, local_files_only=True)
    prompt = tok.apply_chat_template([{"role": "user", "content": args.prompt}],
                                     tokenize=False, enable_thinking=False, add_generation_prompt=True)
    batch = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    model = load(args.folder, distilled=not args.before_distillation)
    guard.check()
    ids = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    print(tok.decode(ids[0, batch.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
