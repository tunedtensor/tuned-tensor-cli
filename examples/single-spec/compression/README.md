# Compress Qwen3.5-4B and measure accuracy

Run this experiment on a BF16-capable CUDA machine with TT and uv installed.
Use TT 0.36.0 or later. From this directory, run

```sh
tt pipeline run
```

From any directory, use the bundled copy

```sh
tt pipeline run --spec builtin:qwen35-4b-int4
```

Add `--dry-run` to preview the work or `--output path/to/new-directory` to
choose a destination. The CLI downloads and verifies the pinned model and
data, creates 4-bit text weights, trains a small correction, then benchmarks
the teacher and both reloaded student variants. TT manages the locked Python
environment. No additional scripts or training data files are needed.

## What to look for

In `report.json`, compare the `combined` scores for `bf16`, `packed` and
`distilled`. Each covers the same 2,000 multiple-choice questions.
On a DGX Spark, the first run scored 78.15%, 76.60% and 77.00%.
The repeat scored 78.15%, 76.60% and 76.55% on the same questions.
The packed weights matched byte for byte. The trained correction differed.
See [both reports](https://github.com/tunedtensor/TT/tree/v0.36.0/scripts/spark-kd/results-4b)
or [try the published weights](https://huggingface.co/tunedtensor/Qwen3.5-4B-TT-INT4-KD).

The pilot requires at least 95% of the teacher score overall and 90% in
each suite. A completed run can fall below those targets. Inspect
`distilled.vs_packed` to see whether training added value.

The student keeps the same number of text parameters. The custom
safetensors format saves disk space and expands to BF16 for evaluation.
It is experimental and requires TT's compression loader. It has no
GGUF export or packed inference engine. Budget for the teacher and student
in memory together. The Spark allocated about 26.3 GB of CUDA tensors
during training, plus host memory, runtime overhead and guard reserves.

## Variants

Copy the JSON before editing. To omit training, set `distillation` to
`null`. For the mixed ternary trial, set `quantization` to
`"int4-ternary-up"`. To use Qwen3.5-2B, set `base_model` to
`"Qwen/Qwen3.5-2B"` and `revision` to
`"15852e8c16360a2fea060d615a32b45270f8a8fc"`. Change the name to describe
the new experiment. Validate with `tt validate tunedtensor.json`.
