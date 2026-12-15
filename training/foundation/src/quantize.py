"""Keep the training tokenizer and export FoundationGPT next-token logits."""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

from data import SPECIAL_TOKENS
from model import load_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onnx_export import export_int8


def export(source: Path, tokenizer_path: Path, output: Path):
    model = load_model(source).eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != model.config["vocab_size"] or any(
        tokenizer.token_to_id(token) != index for index, token in enumerate(SPECIAL_TOKENS)
    ):
        raise ValueError("Supply the training tokenizer.json matching this foundation model.")
    axes = {name: {0: "batch", 1: "sequence"} for name in ("input_ids", "logits")}
    tokens = torch.zeros((1, min(8, model.config["sequence_length"])), dtype=torch.long)
    export_int8(model, (tokens,), ["input_ids"], ["logits"], axes, output)
    session = ort.InferenceSession(str(output / "model.onnx"), providers=["CPUExecutionProvider"])
    logits, = session.run(["logits"], {"input_ids": np.zeros((1, 1), dtype=np.int64)})
    if logits.shape != (1, 1, model.config["vocab_size"]) or not np.isfinite(logits).all():
        raise ValueError("Invalid quantized foundation logits.")
    shutil.copyfile(tokenizer_path, output / "tokenizer.json")
    shutil.copyfile(source / "config.json", output / "config.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.tokenizer, args.output)
