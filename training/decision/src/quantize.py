"""Export a Laya decision model for CPU inference, or predict with the bundle."""
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from laya.common import build_model
from laya.onnx_agent import ONNXAgent
from safetensors.torch import load_file

from common import load_config, option_labels, read_jsonl, write_jsonl
from evaluate import predict_rows


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onnx_export import export_int8


def export(checkpoint: Path, output: Path, question: dict):
    # Avoid Agent's in-place tokenizer compatibility fixes on the source.
    cfg = json.loads((checkpoint / "rl_agent_config.json").read_text(encoding="utf-8"))
    metadata = cfg.get("tuned_tensor")
    if metadata is not None and (metadata.get("question_type") != question["type"]
                                 or metadata.get("labels") != option_labels(question)):
        raise ValueError("Checkpoint labels or question type do not match this decision run.")
    model = build_model(cfg, encoder_dir=str(checkpoint / "encoder"), pretrained=False)
    model.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
    model.eval()
    # Laya's traceable attention head needs unfused MHA. All TT questions
    # have at least two options. Keep sequence, option and batch sizes dynamic.
    torch.backends.mha.set_fastpath_enabled(False)
    inputs = ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]
    outputs = ["logits", "act_logits"]
    tokens = torch.ones(2, 32, dtype=torch.long)
    markers = torch.tensor([[1, 2, 3], [1, 2, 3]])
    args = (tokens, torch.ones_like(tokens), markers, torch.ones_like(markers, dtype=torch.bool),
            torch.zeros(2, dtype=torch.long))
    axes = {name: {0: "batch"} for name in inputs + outputs}
    for name in ("input_ids", "attention_mask"):
        axes[name][1] = "sequence"
    for name in ("marker_pos", "marker_mask", "logits"):
        axes[name][1] = "options"
    export_int8(model, args, inputs, outputs, axes, output)
    for name in ("rl_agent_config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"):
        (output / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(checkpoint / name, output / name)


def main():
    config = load_config()
    output = Path(config["bundle"])
    if "checkpoint" in config:
        export(Path(config["checkpoint"]), output, config["question"])
    agent = ONNXAgent(str(output), str(output / "model.onnx"))
    rows = read_jsonl(config["inputs_path"])
    predictions = predict_rows(agent, config["question"], rows, config["batch_size"])
    if not predictions or not all(math.isfinite(row["confidence"]) for row in predictions):
        raise ValueError("Invalid ONNX predictions.")
    write_jsonl(config["output_path"], predictions)


if __name__ == "__main__":
    main()
