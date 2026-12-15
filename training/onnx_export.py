"""Shared CPU export for the decision and foundation runtimes."""
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def export_int8(model, args, inputs, outputs, axes, output: Path):
    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    with TemporaryDirectory(dir=output.parent) as tmp:
        graph = Path(tmp) / "float.onnx"
        torch.onnx.export(model.eval(), args, str(graph), input_names=inputs, output_names=outputs,
                          dynamic_axes=axes, opset_version=18, dynamo=False)
        quantizer = MatMulNBitsQuantizer(str(graph), bits=8, block_size=64, is_symmetric=True)
        quantizer.process()
        if not any(node.op_type == "MatMulNBits" for node in quantizer.model.model.graph.node):
            raise ValueError("No supported matrix weights were quantized.")
        quantizer.model.save_model_to_file(str(output / "model.onnx"), False)
