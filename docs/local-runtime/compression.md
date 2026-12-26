# Experimental compression pipeline

Use a TT build that includes the [compression spec](../../examples/single-spec/compression/tunedtensor.json).
The following commands preview the experiment and launch it on a local
BF16-capable CUDA GPU.

```bash
tt pipeline run --spec builtin:qwen35-4b-int4 --dry-run
tt pipeline run --spec builtin:qwen35-4b-int4 --output ./qwen35-result
```

A shared `tunedtensor.json` is sufficient. Run `tt validate tunedtensor.json`
and `tt pipeline run` in its directory. Use `tt pipeline plan` to inspect
the settings. The foreground command manages the locked uv environment.
A source checkout can use `node dist/index.js` in place of `tt` after
`npm run build`.

## What the spec fixes

Version 1 of `engine: "compression"` runs a fixed local workflow.
It accepts the certified revisions of Qwen3.5-2B and 4B. It rejects extra
fields, arbitrary commands, remote placement, legacy configs, separate
recipes, resume and partial execution. Agent launches and background
execution are outside this experiment.

1. TT checks CUDA support and verifies the pinned checkpoint. It downloads
   absent data into its benchmarks cache. The first run needs network
   access for uncached dependencies and inputs. With the runtime, model
   and datasets cached, set `HF_HUB_OFFLINE=1` to block Hub downloads.
   The runner checks the SHA-256 of each ordered JSON array serialized by
   Python with sorted keys. A mismatch stops the run before training.
2. TT packs eligible matrices into 4-bit values with a scale and offset per
   64 weights. `int4-ternary-up` switches just the MLP up projections to
   ternary. Vision and auxiliary weights are excluded. Both variants keep
   sensitive small tensors in their original precision.
3. Unless `distillation` is `null`, TT trains low-rank corrections against
   a frozen teacher on the train split of
   [harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca).
   The example uses rank 8, 96 AdamW steps, 512 tokens per step, and
   full-distribution KL at every fourth position. Unique prompts are
   shuffled with seed 42. A separate validation split selects the lowest
   validation KL among saved steps. The benchmark plays no part in fitting.
4. TT reloads the saved variants and scores ARC-Challenge, WinoGrande,
   HellaSwag and MMLU with its static multiple-choice scorer. The first
   sample uses seed 42 and batches of 16. The second excludes prompts from
   the first, uses seed 2026 and length-sorted batches of 32. Each includes
   16 to 250 questions per suite, as set in the spec. Scores use the
   restricted answer choices at the final token.

## Reading the output

The default directory is `.tuned-tensor/compression-runs/<id>` under the
current directory. An explicit output directory must be new. Inspect the
saved spec, `compression.log`, `student/training.json`, and `report.json`.
The report contains dataset and question digests, per-question correctness,
scores by split and suite, paired changes and two-sided exact McNemar
tests. `pilot_pass` requires 95% of the BF16 score overall and 90% in
every suite. Compare the scores and paired changes as CUDA training may
produce different learned weights across runs. Completion indicates that
the experiment ran, irrespective of the quality threshold.

The reference Spark run used a 9.34 GB source snapshot. Its 8.41 GB of
BF16 text weights became a 2.37 GB packed file plus a 30.5 MB correction.
Keep space for the model, run outputs, data and the CUDA runtime. The
4B job allocated 26.3 GB of CUDA tensors during training. Additional host
memory, runtime overhead and guard reserves apply. The custom loader
expands the weights to BF16. These measurements establish disk savings
and multiple-choice accuracy only. They do not establish inference speed,
memory savings, tool use or conversational quality.
