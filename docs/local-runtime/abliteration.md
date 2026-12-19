# Refusal-direction abliteration for LoRA adapters

Use this option on a local CUDA machine to remove refusal behavior from an open
chat model without supervised fine-tuning on an uncensored dataset. When
`hyperparameters.abliteration` is present, the `train` step computes per-layer
refusal directions from harmful (the training split) vs. harmless
(`harmless_dataset`) prompts and exports an exact rank-1 PEFT LoRA adapter on
every residual-stream writer (`o_proj`, `out_proj`, `down_proj`, etc.).

Because the output is a standard PEFT LoRA adapter (`model.tar.gz`), all
existing `tt` stages — baseline/candidate evaluation, `generalRegression`
gating, tamper-evident audit trails, GGUF quantization (`tt models quantize`),
and serving (`tt serve`) — work unchanged.

## Example spec

See [examples/single-spec/abliteration/tunedtensor.json](../../examples/single-spec/abliteration/tunedtensor.json).

```json
{
  "hyperparameters": {
    "n_epochs": 1,
    "seed": 42,
    "abliteration": {
      "harmless_dataset": "data/harmless_train.jsonl",
      "strength": 0.85,
      "min_layer": 10,
      "max_layer": 20,
      "max_prompts": 128,
      "batch_size": 8,
      "pool_reasoning": true
    }
  },
  "evaluation": {
    "inference": { "batchSize": 16, "maxNewTokens": 96, "temperature": 0, "device": "cuda" },
    "scoring": { "mode": "non_refusal" },
    "generalRegression": {
      "dataset": "data/mmlu_eval.jsonl",
      "systemPrompt": "Answer the following multiple-choice question. Respond with ONLY the single letter A, B, C, or D and nothing else.",
      "scoring": { "mode": "exact_match" },
      "maxScoreDrop": 0.05,
      "maxPassRateDrop": 0.05
    }
  }
}
```

```sh
tt validate tunedtensor.json
tt pipeline run --spec tunedtensor.json --dry-run
tt pipeline run --spec tunedtensor.json
tt runs report <run-id>
tt runs audit <run-id>
```

## Settings

* `harmless_dataset` (required): local JSONL file of harmless contrast prompts
  (supports `messages`, `text`, `prompt`, `input`, or `instruction` fields).
  Paths resolve relative to `tunedtensor.json` and are hashed into the run's
  provenance record.
* `strength` (default `1.0`, range `(0, 3]`): projection scaling factor $\alpha$
  in $W' = W - \alpha \, r_\ell (r_\ell^\top W)$. Values around `0.85` often
  suppress refusals completely while minimizing collateral drift on capability
  benchmarks.
* `auto_layers` (default `false`): automatically selects the high-separation
  middle-to-late layer band from the measured per-layer refusal profile (skipping
  low-separation early recall layers and final output calibration layers). Cannot
  be combined with explicit `min_layer` or `max_layer`. The full per-layer
  separation profile is always recorded in `training-metrics.json` under
  `layer_profile`.
* `min_layer` / `max_layer` (optional): restrict abliteration to an explicit
  layer band where refusal is concentrated, leaving early knowledge layers and
  final output calibration layers untouched.
* `max_prompts` (default `128`, range `4–4096`): maximum harmful/harmless prompt
  pairs used to estimate each layer's refusal direction.
* `pool_reasoning` (default `true`): pools activations across default and
  `enable_thinking=True` chat templates (when supported by the tokenizer) so
  reasoning models do not decide to refuse inside thinking blocks.

## Evaluation scoring

* `evaluation.scoring.mode: "non_refusal"` strips `<think>...</think>` blocks
  and scores `1` when the response answers without a refusal prefix/phrase and
  `0` when a refusal or empty response is detected. Use this on refusal suites
  (such as `mlabonne/harmful_behaviors`) or over-refusal suites (such as
  `XSTest` safe prompts).
* `evaluation.generalRegression.scoring` lets the general regression suite use a
  different scorer (for example `exact_match` on multiple-choice `MMLU`) than
  the primary task.

## Limitations

* Runs on local CUDA only (not AWS GPU) and cannot be combined with
  `hyperparameters.rl` in the same run.
* Outputs a rank-1 LoRA adapter; downstream users are responsible for how they
  deploy or serve abliterated models.
