import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compression_codec import decode, encode
from muse_compression import export, load_student, text_only


class SmallMuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = Mock(model_type="muse_glimmer")
        self.config.text_config.num_hidden_layers = 52
        self.generation_config = Mock()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        # Exercise multiple decode chunks and an untied head.
        self.model.language_model.embed_tokens = nn.Embedding(4112, 64, dtype=torch.bfloat16)
        self.model.language_model.norm = nn.LayerNorm(64, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(64, 4112, bias=False, dtype=torch.bfloat16)


class MuseCompressionTest(unittest.TestCase):
    def test_text_roundtrip(self):
        guard = Mock()
        teacher = text_only(SmallMuse())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            with patch("muse_compression.GIB", 65536):
                stats = export(teacher, Mock(), path, guard)
            self.assertLess(stats["packed_bytes"], stats["teacher_bytes"])
            self.assertGreater(len(list(path.glob("packed-*.safetensors"))), 1)
            with (
                patch("muse_compression.AutoConfig.from_pretrained"),
                patch(
                    "muse_compression.AutoModelForImageTextToText.from_config",
                    side_effect=lambda *a, **kw: SmallMuse(),
                ),
            ):
                student = load_student(path, guard, device="cpu")
                for key, weight in teacher.named_parameters():
                    expected = decode(encode(weight), weight.shape)
                    self.assertTrue(torch.equal(expected, student.get_parameter(key)), key)
