import importlib.util
from pathlib import Path
import sys
import unittest

import torch
from torch.nn.functional import linear

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compression_codec import encode, decode


@unittest.skipUnless(importlib.util.find_spec("triton"), "Triton unavailable")
class TestMusePacked(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.shape = torch.Size((128, 512))
        self.fields = encode(torch.randn(self.shape).bfloat16())

    def test_embedding(self):
        from muse_packed import PackedEmbedding
        ids = torch.tensor([[0, 1], [127, 1]])
        layer = PackedEmbedding(self.fields, self.shape, "cpu", torch.nn.Identity())
        torch.testing.assert_close(layer(ids), decode(self.fields, self.shape)[ids], rtol=0, atol=0)

    def test_invalid_buffer_shape(self):
        from muse_packed import PackedLinear
        with self.assertRaisesRegex(ValueError, "offset layout"):
            PackedLinear(dict(self.fields, offset=self.fields["offset"][:-1]), self.shape, "cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires BF16 CUDA")
    def test_prefill_and_decode(self):
        from muse_packed import PackedLinear
        for width in (512, 6656, 19968):
            shape = torch.Size([128, width])
            fields = encode((torch.randn(shape) / width**0.5).bfloat16())
            weight = decode(fields, shape).cuda()
            layer = PackedLinear(fields, shape, "cuda")
            for count in (1, 3, 27, 65):
                with self.subTest(width=width, count=count):
                    x = torch.randn((1, count, width), device="cuda").bfloat16()
                    torch.testing.assert_close(layer(x), linear(x.float(), weight.float()).bfloat16(), rtol=0.008, atol=0.0001)
