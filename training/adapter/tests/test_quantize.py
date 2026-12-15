"""Validate the GGUF input contract without installing the GPU training stack."""
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantize import check_snapshot, load_adapter_weights, resolve_base


class QuantizeTests(unittest.TestCase):
    def test_rejects_incomplete_or_unmatched_lora_weights(self):
        tuned = Mock()
        for missing, extra in [(["v_proj.lora_A"], []), ([], ["unknown.lora_B"])]:
            tuned.load_adapter.return_value = Mock(missing_keys=missing, unexpected_keys=extra)
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_adapter_weights(tuned, Path("adapter"), {})
        tuned.load_adapter.return_value = Mock(missing_keys=[], unexpected_keys=[])
        load_adapter_weights(tuned, Path("adapter"), {})
        tuned.load_adapter.assert_called_with("adapter", adapter_name="default", local_files_only=True,
                                              torch_device="cpu", key_mapping={})

    def test_adapter_requires_its_base_and_consistent_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            cfg = {"base_model_name_or_path": "org/example", "peft_type": "LORA"}
            config = adapter / "adapter_config.json"
            config.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "adapter_model.safetensors"):
                resolve_base(adapter, None)
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            with self.assertRaisesRegex(ValueError, "--base"):
                resolve_base(adapter, None)
            with self.assertRaisesRegex(ValueError, "base repository"):
                resolve_base(adapter, adapter / "models--wrong--model" / "snapshots" / ("a" * 40))
            config.write_text(json.dumps({**cfg, "revision": "a" * 40}))
            with self.assertRaisesRegex(ValueError, "pinned revision"):
                resolve_base(adapter, adapter / "snapshots" / ("b" * 40))
            (adapter / "training-metrics.json").write_text(json.dumps({"base_model_revision": "b" * 40}))
            with self.assertRaisesRegex(ValueError, "disagree"):
                resolve_base(adapter, None)

    def test_refuses_pickle_custom_code_and_requantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            config = model / "config.json"
            config.write_text("{}")
            (model / "pytorch_model.bin").write_bytes(b"weights")
            with self.assertRaisesRegex(ValueError, "safetensors"):
                check_snapshot(model, "org/example")
            (model / "model.safetensors").write_bytes(b"weights")
            (model / "tokenizer_config.json").write_text('{"auto_map":{"AutoTokenizer":"custom"}}')
            with self.assertRaisesRegex(ValueError, "custom"):
                check_snapshot(model, "org/example")
            config.write_text('{"quantization_config":{"bits":8}}')
            with self.assertRaisesRegex(ValueError, "unquantized"):
                check_snapshot(model, "org/example")
