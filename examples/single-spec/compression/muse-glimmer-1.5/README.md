# Compress Muse Glimmer 1.5 30B with TT

On an NVIDIA DGX Spark, the text weights went from 55.71 GB in BF16 to 15.67 GB in INT4. TT packs groups of 64 weights and keeps small tensors in BF16. This recipe skips distillation and drops the vision components.

## Run the comparison

Use Node.js 22.19 or later, uv and a BF16-capable NVIDIA GPU. We tested this on a 128 GB DGX Spark. Allow room for the full source checkpoint (about 60 GB), the output, Python dependencies and benchmark data. The first run needs an internet connection. Choose a new output directory.

```sh
npm install -g @tuned-tensor/cli@0.38.0
tt pipeline run --spec builtin:muse15-30b-int4 --dry-run
tt pipeline run --spec builtin:muse15-30b-int4 --output ./muse-int4
```

TT verifies the pinned checkpoint, writes the text weights to `muse-int4/student`, scores the original, then reloads and scores the saved shards. See `muse-int4/report.json` for both sets of scores. The generated tests use pinned datasets and a checksum-verified IFEval grader from Google Research.

| Matched tests | BF16 | INT4 |
| --- | ---: | ---: |
| Multiple choice | 1,716 / 2,000 | 1,697 / 2,000 |
| Generated answers | 417 / 512 | 415 / 512 |

These are results on fixed samples. Individual tasks vary. For example, WinoGrande fell from 380 to 364 correct out of 500. The full task breakdown is in the [community spec](https://github.com/tunedtensor/community-specs/tree/main/specs/muse15-30b-int4).

## Run with packed weights

On Linux with a BF16-capable NVIDIA GPU, use TT 0.38.0 or later.

```sh
tt models reply ./muse-int4/student --prompt "What is 2 + 2?" --max-tokens 32
```

You can also pass a local directory downloaded from Hugging Face. TT reads the packed matrices directly. Triton compiles the GPU kernels on first use. The command returns the answer and two memory measurements. `model_tensor_bytes` counts the model's parameters and buffers. `peak_torch_cuda_bytes` measures peak CUDA allocations tracked by PyTorch in the worker. Total system memory use will be higher and longer contexts need more space.

The compression benchmark above reloads the INT4 weights into BF16 so the comparison keeps the original inference code fixed. Packed inference uses a different reduction order and can produce different answers. Both paths read the same TT checkpoint.
