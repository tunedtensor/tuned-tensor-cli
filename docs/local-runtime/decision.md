# Decision models

A decision model answers one typed question about an input — which queue,
yes or no, how urgent — in a single encoder forward pass. It returns a
probability for every allowed answer instead of generating text, so the output
always parses and its confidence can be thresholded. Use the decision engine
for classification, routing, triage, guardrails and score gates where a
generative LLM is more than the job needs.

TT fine-tunes [Laya](https://huggingface.co/convaiinnovations/laya)
(`convaiinnovations/laya`, Apache-2.0): a 421M-parameter ModernBERT-large
encoder with a typed decision head. Every stage uses Laya revision
`55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`, the reviewed commit that Laya 0.3.22
pins. Training and evaluation run on CPU, Apple MPS or CUDA; no GPU is required.
The startup panel and `tt hardware` show decision capabilities even without a
spec. A full hardware check probes the decision runtime separately from the
adapter runtime. Native Windows training is not yet end-to-end certified;
Intel macOS and Windows ARM64 have no compatible packaged PyTorch wheel.
See the [platform guidance](../hardware.md) for setup and memory caveats.

To populate a spec from existing data, see [preparing labelled JSONL](../datasets.md#prepare-labelled-jsonl).

## Spec

```json
{
  "engine": "decision",
  "name": "Card support triage",
  "system_prompt": "Which card-support queue should handle this customer message?",
  "guidelines": ["Choose the queue for the customer's main problem."],
  "constraints": [],
  "base_model": "convaiinnovations/laya",
  "decision": {
    "type": "choice",
    "criteria": {
      "lost_or_stolen": "customer lost their card or it was stolen",
      "payment_declined": "a card payment was declined or rejected"
    }
  },
  "examples": [
    { "input": "I think I left my card at the bar last night.", "output": "lost_or_stolen" },
    { "input": "Why was my payment at the grocery store refused?", "output": "payment_declined" }
  ],
  "hyperparameters": { "n_epochs": 3 }
}
```

`tt init --engine decision` writes a starter spec. A complete example lives in
[`examples/single-spec/decision`](../../examples/single-spec/decision/tunedtensor.json).

`system_prompt`, `guidelines` and `constraints` compile into the question's
instructions, as they compile into the system message for the other engines.
The model reads roughly 190 tokens of instructions and option descriptions, so
keep them short; validation warns above 600 characters.

| `decision.type` | `criteria` | Example `output` |
| --- | --- | --- |
| `choice` | Object of label → description (2–32 labels, in option order) | A label, e.g. `payment_declined` |
| `noul` | Optional `{ "true": "...", "false": "..." }` | `true` or `false` |
| `score` | Array of level descriptions, level 0 first (2–10) | A level index, e.g. `2` |

Outputs match labels ignoring case and surrounding spaces. Validation rejects
an output that is not a label and warns when a label has no examples.

Optional `hyperparameters`:

| Field | Default | Meaning |
| --- | --- | --- |
| `n_epochs` | 3 | Passes over the training split |
| `learning_rate` | 2e-5 | AdamW learning rate, linear warmup and decay |
| `batch_size` | 8 | Examples per optimizer step |
| `eval_batch_size` | 16 | Evaluation examples per call. Use 1 for request latency |
| `freeze_encoder` | `false` | Train only the decision head (faster, usually less accurate) |
| `shuffle_options` | `true` | Shuffle option order per row so the head learns meaning, not position |
| `seed` | 0 | Training seed |
| `device` | `auto` | `auto`, `cpu`, `mps` or `cuda` |

`runtime.artifactRoot` is supported. `runtime.gpu`, `evaluation` and adapter
runtime paths are rejected: the model is small enough to run where the CLI runs.

## Run

```bash
tt validate
tt pipeline run --spec tunedtensor.json --dry-run
tt pipeline run --spec tunedtensor.json
```

The pipeline is the adapter recipe: `baseline` evaluates the pinned base model,
`train` fine-tunes it, `candidate` evaluates the tuned model and `compare`
pairs the two. TT splits the spec examples once with a seed derived from the
spec `id` or name (20% held out, at least one). Optional example `group`
strings keep related examples together. Assign every example a group and
use at least two groups. TT samples groups instead of rows in this mode.
Training sees only the training split.
The evaluator receives held-out IDs and inputs only; Node joins its predictions
to the expected labels and scores them.

Each evaluation reports accuracy, macro-F1, log-loss, multiclass Brier
score, mean confidence and per-label precision, recall and F1. Timing
excludes three warm-up batches. p50 and p95 are amortized per row when
batching and represent request latency at batch size one. The comparison adds improved and
regressed examples and the log-loss and Brier deltas. Because Laya answers
zero-shot from the label descriptions, the baseline is a real model, not an
empty one: the report shows what fine-tuning added on top of the descriptions.

Runs are written to `.tuned-tensor/decision-runs/<run-id>` beside the spec (or
`--output <dir>`), with owner-only permissions:

```text
report.json            summary: model, revision, split, every step's metrics
resolved-workflow.json spec, plan, question and split used
data/                  train.jsonl and unlabeled eval-inputs.jsonl
baseline/  candidate/  config, log, predictions.jsonl, report.json
train/model/           the tuned checkpoint
compare/comparison.json
```

On a 4-core CPU a step of 8 examples takes about 15 seconds, so 120 examples
for 3 epochs trains in about 12 minutes. The tuned checkpoint is about 1.7 GB
because weights are saved in float32; small fine-tuning updates would be lost
in bfloat16.

## Predict decisions

```sh
tt models predict run --input new.jsonl --fields text --pii-model ./piiranha --json
tt models predict run --input masked.jsonl --min-confidence 0.85 --batch-size 8 --json
```

TT selects a prediction backend from the directory you pass to `tt models predict`.

- For native Laya, pass the run directory from `tt pipeline run --output run`.
  It needs one training step, the saved workflow and the trained checkpoint.
- For INT8 ONNX, pass the complete [exported bundle](quantization.md).
  The CPU predictor checks the manifest and model hash before loading it.

Keep runs and exports in separate directories. TT rejects a directory that
matches multiple backends. If the selected backend fails validation, TT stops
without trying another backend. Both paths use the same input and output format.

Match the [text columns and masking options](../datasets.md#prepare-labelled-jsonl)
used during preparation. The default input field is `input`.

Each nonblank JSONL record gets an ID starting at `row-0`, the raw
`prediction`, its `confidence` and all label `probabilities`. The optional
`--min-confidence` adds a `decision` that becomes null below the threshold.
Use `--fallback <label>` to select an allowed answer on abstention.
Choose thresholds using a separate validation set. Each invocation loads
the model once, so batching a file amortizes startup.

## Benchmark a decision run

```sh
tt runs benchmark run --batch-size 1
tt runs benchmark run --batch-size 16
tt runs benchmark run --model local-model --port 8081 --save-predictions answers.jsonl
tt runs benchmark run --model local-model --predictions answers.jsonl
```

Benchmarking also requires one evaluation of the trained model. TT checks
the saved question, held-out inputs and expected labels against the run.
The first two commands repeat inference on both checkpoints, reusing CUDA
weight casts where supported, and report any changes in candidate predictions.
They use the base revision saved with the run. A missing revision prevents
a reproducible two-checkpoint benchmark. Set `HF_HUB_OFFLINE=1` to use an
already cached snapshot of that revision.

New candidate reports record a digest of the complete tuned checkpoint.
Benchmarking and `models quantize --check-holdout` reject changed checkpoints.
For older reports without a digest, the benchmark and export holdout results
show `checkpoint_verified: false`.

Measure batch size one for interactive use. Nearest-rank p50 and p95 include
tokenization and prediction and exclude model loading, file I/O, redaction
and three warm-up calls. Rows per second uses the sum of timed calls.

With `--model`, TT compares the saved candidate against a challenger and
reports accuracy, macro-F1, per-label scores and counts of wins on paired
examples. The candidate timing comes from the pipeline evaluation.
Use `--port` only with a trusted llama.cpp server on 127.0.0.1. Check its
logging and forwarding settings first. TT sends the instructions, criteria
and each holdout input, without group IDs or expected answers. It requests
a label-only grammar at temperature zero with a 16-token limit. Server
timings include loopback HTTP and response parsing. Record quantization,
hardware and cache settings alongside results.

To replay or import a comparison, supply one JSONL object per record in
`run/data/eval-inputs.jsonl` with `id`, `input_sha256` (lowercase SHA-256 of the
exact UTF-8 input string), `prediction` (label string or null) and
`latency_ms` (nonnegative single-request time). Missing, repeated or
mismatched records fail. Invalid labels count as errors. Model identity
and imported timings are supplied by the caller. Keep the labelled spec
and reports away from the challenger.

## Use the tuned model

`train/model` is a complete Laya checkpoint. The fitted temperatures of the
base checkpoint are reset to 1.0, because they described the base model's
logits; cross-entropy training is itself the calibration objective.

```python
import laya

agent = laya.load("path/to/decision-runs/<run-id>/train/model")
question = {
    "type": "choice",
    "instructions": "Which card-support queue should handle this customer message?",
    "criteria": {"lost_or_stolen": "...", "payment_declined": "..."},
}
answer = agent.predict("My card was refused at the shop.", {"queue": question})["answers"]["queue"]
print(answer["choice"], answer["probabilities"])
```

Pass the same instructions and criteria the model was trained with: they are
part of its input. `resolved-workflow.json` records them under `question`.
The tuned model is not registered with `tt models` and is not served through
vLLM. To answer requests from another application, [host it
yourself](hosting.md) on infrastructure you control.

For a smaller CPU deployment, [export INT8 ONNX](quantization.md) with
`tt models quantize run --output compact --check-holdout`. Use the whole
run directory so the saved question travels with the exported model.

## Limits

- One question per spec. Laya can answer several questions per input; TT
  trains and evaluates one.
- `convaiinnovations/laya` is the English checkpoint. Its multilingual and
  typed-decisions variants are not certified yet.
- The held-out split comes from the spec examples. With few examples the
  comparison is noisy; add examples before trusting a small delta.
