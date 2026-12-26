# Compress Muse Glimmer 1.5 30B with TT

On an NVIDIA DGX Spark, the text weights went from 55.71 GB in BF16 to 15.67 GB in INT4. TT packs groups of 64 weights and keeps small tensors in BF16. This recipe skips distillation and drops the vision components.

## Run the comparison

Use Node.js 22.19 or later, uv and a BF16-capable NVIDIA GPU. We tested this on a 128 GB DGX Spark. Allow room for the full source checkpoint (about 60 GB), the output, Python dependencies and benchmark data. The first run needs an internet connection. Choose a new output directory.

```sh
npm install -g @tuned-tensor/cli@0.37.0
tt pipeline run --spec builtin:muse15-30b-int4 --dry-run
tt pipeline run --spec builtin:muse15-30b-int4 --output ./muse-int4
```

TT verifies the pinned checkpoint, writes the text weights to `muse-int4/student`, scores the original, then reloads and scores the saved shards. See `muse-int4/report.json` for both sets of scores. The generated tests use pinned datasets and a checksum-verified IFEval grader from Google Research.

| Matched tests | BF16 | INT4 |
| --- | ---: | ---: |
| Multiple choice | 1,716 / 2,000 | 1,697 / 2,000 |
| Generated answers | 417 / 512 | 415 / 512 |

These are results on fixed samples. Individual tasks vary. For example, WinoGrande fell from 380 to 364 correct out of 500. The full task breakdown is in the [community spec](https://github.com/tunedtensor/community-specs/tree/main/specs/muse15-30b-int4).

## Try a prompt

```sh
TT_ROOT="$(npm root -g)/@tuned-tensor/cli"
UV_PROJECT_ENVIRONMENT="$HOME/.cache/tt-muse-reply" uv run --frozen --project "$TT_ROOT/training/adapter" python "$TT_ROOT/scripts/spark-kd/reply.py" ./muse-int4/student 'What is 2 + 2?'
```

TT reconstructs the weights in BF16 for inference. The file size tells you how much disk space the weights use. You still need enough memory for the BF16 model and inference buffers. This custom format requires the TT loader.
