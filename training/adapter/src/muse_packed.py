"""Inference for TT Muse INT4. Decode only the tile used by a CUDA block."""
import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _unpack(packed, scale, offset):
    even = ((packed & 15).to(tl.float32) * scale + offset).to(tl.bfloat16)
    odd = ((packed >> 4).to(tl.float32) * scale + offset).to(tl.bfloat16)
    return tl.join(even, odd)


@triton.jit
def _matmul(X, W, S, O, Y, M, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr):
    # One 64-weight group per iteration. All Muse output widths divide into tiles.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for g in range(K // 64):
        a = tl.load(X + rows[:, None] * K + g * 64 + tl.arange(0, 64)[None, :],
                    mask=rows[:, None] < M, other=0.)
        group = cols * (K // 64) + g
        packed = tl.load(W + group[:, None] * 32 + tl.arange(0, 32)[None, :])
        scale = tl.load(S + group).to(tl.float32)[:, None]
        offset = tl.load(O + group).to(tl.float32)[:, None]
        b = tl.reshape(_unpack(packed, scale, offset), (BN, 64))
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask=rows[:, None] < M)


@triton.jit
def _matvec(X, W, S, O, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for i in range(K // BLOCK):
        byte = i * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
        p = row * (K // 2) + byte
        scale = tl.load(S + p // 32).to(tl.float32)
        offset = tl.load(O + p // 32).to(tl.float32)
        weight = tl.reshape(_unpack(tl.load(W + p), scale, offset), (BLOCK,))
        x = tl.load(X + i * BLOCK + tl.arange(0, BLOCK))
        acc += weight.to(tl.float32) * x.to(tl.float32)
    tl.store(Y + row, tl.sum(acc, axis=0))


class PackedMatrix(nn.Module):
    def __init__(self, fields, shape, device):
        super().__init__()
        self.rows, self.width = shape
        groups = self.rows * (self.width // 64)
        layout = {"int4": (32, torch.uint8), "scale": (1, torch.float16), "offset": (1, torch.float16)}
        if self.width % 512 or self.rows % 64 or set(fields) != set(layout):
            raise ValueError("Unexpected Muse INT4 matrix layout")
        for key, (cols, dtype) in layout.items():
            t = fields[key]
            if t.shape != (groups, cols) or t.dtype != dtype or not t.is_contiguous():
                raise ValueError(f"Unexpected Muse INT4 {key} layout")
            # Stage mmap-backed pages in ordinary RAM before the CUDA transfer.
            self.register_buffer(key, t.clone().to(device))


class PackedLinear(PackedMatrix):
    def forward(self, x):
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.width or not x.is_cuda:
            raise ValueError("Packed Muse requires BF16 CUDA activations of the expected width")
        x = x.contiguous()
        m = x.numel() // self.width
        y = x.new_empty((*x.shape[:-1], self.rows))
        args = (x, self.int4, self.scale, self.offset, y)
        with torch.cuda.device(x.device):
            if m == 1:
                _matvec[(self.rows,)](*args, self.width, 512, num_warps=4)
            elif m:
                bm = 16 if m <= 16 else 32 if m <= 32 else 64
                _matmul[(triton.cdiv(m, bm), self.rows // 64)](*args, m, self.rows, self.width, bm, 64)
        return y


class PackedEmbedding(PackedMatrix):
    def __init__(self, fields, shape, device, norm):
        super().__init__(fields, shape, device)
        self.embed_norm = norm

    def forward(self, ids):
        from compression_codec import decode
        indices = ids.reshape(-1)
        fields = {}
        for name in ("int4", "scale", "offset"):
            t = getattr(self, name)
            rows = t.view(self.rows, -1).index_select(0, indices)
            fields[name] = rows.reshape(-1, t.shape[-1])
        return self.embed_norm(decode(fields, torch.Size((*ids.shape, self.width))))


def install(model, name, fields, shape, device):
    path = name.removesuffix(".weight")
    module = model.get_submodule(path)
    if isinstance(module, nn.Linear) and module.bias is None:
        layer = PackedLinear(fields, shape, device)
    elif isinstance(module, nn.Embedding) and hasattr(module, "embed_norm"):
        layer = PackedEmbedding(fields, shape, device, module.embed_norm)
    else:
        raise ValueError(f"Unsupported packed Muse layer {path}")
    model.set_submodule(path, layer.eval())
