# Architecture

This document describes the local CUDA runtime bundled with the unified `tt`
agent and CLI. The standalone `tt-local` product surface is deprecated. Every
command runs on machines the user controls; there is no Tuned Tensor account,
token or hosted service. The optional conversational agent uses the model
provider and credentials the user configures.

The local adapter runtime boundary is text SFT of a registry-certified
Transformers causal LM into a LoRA adapter on CUDA. Certified checkpoints
are `Qwen/Qwen3.5-2B` (default), `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`,
`Qwen/Qwen3.8-27B`, `google/gemma-4-E4B-it`, `google/gemma-4-12B-it`,
`google/gemma-4-26B-A4B-it`, `openai/gpt-oss-20b`,
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, and
`meta-models/Muse-Glimmer-30B`. Muse Glimmer is a vision-language checkpoint
whose text tower is loaded through `AutoModelForImageTextToText` (its text
tower is not exposed in the causal-LM auto mapping) with the vision tower
frozen and unused during text SFT.

## Workflow

1. Parse a strict behavior spec or request.
2. Compile or validate chat JSONL and select distinct training/evaluation rows.
3. Evaluate the base model with the bundled Transformers runner.
4. Train a PEFT adapter with the bundled, locked `uv` project.
5. Verify and register the adapter before downstream evaluation.
6. Evaluate the adapter on the same held-out rows.
7. Write a base-versus-tuned report.

The orchestrator retains explicit stages and fingerprints internally so an
interrupted run can safely resume. These mechanics are reliability
implementation details, not a public plugin framework.

## Boundaries

The local adapter runtime excludes:

- arbitrary training or evaluation commands;
- DPO, continued pretraining, and multimodal training;
- cloud labeling or LLM-as-judge calls;
- classic tabular model studies;
- a local web dashboard;
- unverified model-family claims.

The next model or method should arrive with its own locked dependencies,
resource defaults, data contract, and real CUDA acceptance test.

TT bundles three local training methods:

- **Adapter** (`training/adapter`): certified Transformers checkpoints and
  PEFT LoRA SFT. Driven by `tt pipeline run`.
- **Foundation** (`training/foundation`): a from-scratch BPE tokenizer and GPT
  with no Transformers/PEFT. Driven by `tt pipeline run` from a foundation
  `tunedtensor.json`. Pretrain, SFT, and RL require CUDA. Tokenizer training
  and the CPU unit tests do not. The current runtime is single-process and
  rejects `nproc_per_node` values above 1 and unsupported steps such as
  `compare` before creating run artifacts.

- **Decision** (`training/decision`): fine-tunes a pinned typed decision
  model (`convaiinnovations/laya`) on labelled examples. Driven by
  `tt pipeline run` from a decision `tunedtensor.json`. Runs on CPU, Apple MPS
  or CUDA; see [decision.md](decision.md).

The foundation engine is a readable single-GPU trainer inspired by nanochat,
not a port of nanochat's distributed or compute-optimal training stack. It can
stream configured text/JSONL shards into a deterministic token cache, use a
distinct held-out BPB corpus, and atomically recover model, optimizer,
scheduler, RNG, counters, and token position. Without a configured corpus it
retains the bounded prompt/example smoke path. Chat evaluation reuses the spec
examples. RL uses a
single seeded on-policy sample per step with a sparse last-number exact reward
and requires every expected output to contain a number. BPB is normalized over
decoded target bytes from each evaluated window, but the corpus remains
example-derived unless `validation_path` is configured. Smoke metrics prove
stage wiring and can demonstrate deliberate overfitting; they do not measure
held-out model capability.

Do not mix those lockfiles. Each engine hashes its own `pyproject.toml` and
`uv.lock` into a distinct cache environment.

## Spec-driven instruction contract

Adapter and foundation specs extend one engine-neutral behavior schema:
`name`, `description`, `system_prompt`, `guidelines`, `constraints`, and
`examples`. Node compiles the three instruction fields into one canonical
system message. The adapter dataset compiler and every foundation stage use
that same compiler, so tokenizer input, pretraining smoke data, chat SFT, RL,
and evaluation all receive guidelines and constraints consistently.

Engine-specific fields control execution only. Adapter specs add `base_model`,
LoRA hyperparameters, and optional prebuilt datasets. Foundation specs add
`engine: "foundation"` and the `foundation` training configuration. The
behavioral instruction remains the shared source of truth.

## Python boundary

Node owns input validation, state, process lifecycle, manifests, and reports.
The bundled Python project owns four small operations:

- `prefetch.py`: download and verify the pinned Hugging Face snapshot;
- `prefetch_dataset.py`: download and verify the spec's Hugging Face dataset
  files (`dataset_prebuilt.huggingface`);
- `evaluate.py`: generate predictions without receiving reference answers;
- `train.py`: perform CUDA-only, model-specific LoRA SFT;
- `serve.py`: prepare the verified base model and adapter for the vLLM serving runtime.

Training uses assistant-only loss. Prompt tokens have label `-100`, and
truncation removes older prompt tokens before it removes any answer token.
Tokenizer chat-template failures are fatal because a fallback would silently
change the trained or served prompt format.

## Evaluation

Baseline and candidate evaluation use the same input IDs, generation settings,
and deterministic scoring:

- baseline: recorded base-model snapshot;
- candidate: that base snapshot plus the run's verified PEFT adapter;
- scoring: normalized exact match or selected JSON fields.

The Python evaluator receives only opaque IDs and prompts. Node joins its
predictions to trusted references before scoring. This avoids accidental label
leakage across the process boundary.

Generation uses left-padded batches of four prompts by default. Set
`evaluation.inference.batchSize` (1–128) in `tunedtensor.json` to tune memory
use. A CUDA allocation failure halves the batch and retries the unfinished
examples; failure at one example is reported instead of retrying forever.
Batch latency is the time each request waits for its whole batch, including
decoding; it is not latency divided by batch size. Batched greedy generation
can differ from single-prompt generation because of floating-point arithmetic.

On integrated CUDA devices such as GB10, training and evaluation first open
the weights on CPU, then transfer them to CUDA. This avoids retaining host
checkpoint copies alongside the full GPU allocation in shared system memory.
Generation and training still execute on CUDA with the same configured dtype.

Ordinary run output shows loading/generation, completed examples, throughput,
ETA and a heartbeat every 30 seconds. It warns if the estimated remaining work
exceeds `evaluation.timeoutMs`; that limit remains a hard wall-clock deadline
(30 minutes by default), including model loading. An ETA is an estimate, not
a deadline extension. `--verbose` additionally streams the raw process logs.

Each completed batch atomically saves a private prediction checkpoint. An
incomplete checkpoint is never scored as a completed evaluation. With the
default `evaluation.baselineCache: true`, rerunning the same baseline inputs
in a new run automatically continues the checkpoint in the local store's
`cache/baseline-evals/` directory. Changing only the timeout preserves reuse.
Changed prompts, model revision/fingerprint, generation settings, batch size
or package version invalidate it. Local base-model paths without a verified
fingerprint do not resume. Adapter contents are hashed before candidate
checkpoint reuse, so retraining at the same path cannot reuse old answers.
Per-run checkpoints live in `inference-checkpoints/` in the run directory;
retrying the same saved run request reuses them. A new training run has a new
candidate identity. Both the completed baseline cache and partial prediction
checkpoints include a fingerprint of the evaluator, its shared model code
and the locked runtime. An evaluator-only edit invalidates both while keeping
verified training reusable. Before scoring, TT checks the worker response
against the request ID, protocol, provider, model, base revision, adapter
path and generation settings. If a worker exits successfully but returns
an invalid response, TT moves its checkpoint to a `.rejected-<request-id>`
file so retries regenerate those predictions. Ordinary timeouts and
interruptions keep their resumable batches.
Checkpoints contain generated text; remove them when no longer needed.

For a smoke run, explicitly set a small deterministic sample, for example:

```json
"evaluation": {
  "maxExamples": 16,
  "sampleSeed": 42,
  "timeoutMs": 3600000,
  "inference": { "batchSize": 4 }
}
```

This limits evaluation, not training. Baseline and candidate use the same
sample. Remove `maxExamples` for full held-out evaluation and choose a timeout
appropriate to the measured throughput. TT never silently reduces the
evaluation set to meet a deadline. A smoke sample is pipeline validation,
not evidence of overall model quality. Exact text matching is also not a
coding correctness test; the scoring contract is unchanged here.

## Storage and integrity

Canonical JSON and JSONL files are the state store; there is no database or
mirrored index. Writes are atomic and listings scan the small local metadata
tree deterministically.

Run events (`progress.jsonl` in the store's run directory) form a hash chain.
Each event carries `seq`, `prev_hash` and `hash`, a SHA-256 over its canonical
JSON. Appends take a short cross-process lock so concurrent writers, such as a
cancel from another terminal, extend one chain. The lock records its owner's
pid and host, so a crashed owner's lock is reclaimed at once and a live owner
is never broken. Appends read only the log's tail. A line torn by a crash is
closed off and skipped, and the audit counts it as unreadable. The completion event records
the report's SHA-256 and the artifact manifest's SHA-256. The report embeds a
`provenance` block (software, execution target, spec, base model, data
digests, hyperparameters). `tt runs audit` verifies the chain and report
digests and reports the first broken link. Events written by older versions
have no hashes and are reported as legacy.

Each real adapter has an atomic `artifact-manifest.json` with the expected PEFT
files, byte sizes, and SHA-256 hashes. A model is registered immediately after
training and manifest verification, so a later evaluation failure does not
hide a valid artifact. Serving verifies the manifest again.

## Configuration

The runner config controls:

- state, artifact, and Hugging Face cache paths;
- optional AWS instance lookup, SSH access, and a remote process deadline;
- CUDA or CPU evaluation, with local serving through the CUDA vLLM runtime;
- deterministic generation and scoring limits.

## Hugging Face downloads

Model and dataset prefetch share `hub_download.py`. It resolves the requested
revision to one commit before downloading, so retries never mix files from two
commits. Network and server errors are retried with exponential backoff (2s up
to 60s, `TT_HF_DOWNLOAD_MAX_ATTEMPTS` attempts, default 10). Repo, auth,
revision and disk-full errors fail at once. Completed files stay in the cache,
so a rerun after Ctrl-C or a crash downloads only what is missing. A file
interrupted mid-transfer restarts from its beginning.

Progress is measured from the cache blob directory against the repo's file
sizes and printed as `@@tt-progress {json}` lines. The process runner sends
them to the reporter instead of the log stream. A terminal shows an in-place
bar with rate and ETA. Captured output gets a line every 10% or 30 seconds.
The parent `tt` process sets `TT_PROGRESS_TTY` for the local runtime child,
whose stderr is a pipe.

Dataset runs resolve the cached snapshot in Node without network access.
Each split file must link into the repo's blob store, and its digest must match
the blob name. With `columns`, JSONL or Parquet records are converted to chat rows under
`<artifactRoot>/datasets/huggingface/`. The conversion path is keyed by the
source digests, the mapping and the system message.

The training project, Python entrypoints, working directory, and forwarded
runtime settings are internal and fixed. Every stage uses the locked `uv`
project included in the npm package. Locally, the mutable virtual environment
lives in `~/.tuned-tensor/cache`, keyed by the project and lockfile content, so
a read-only global npm install remains runnable.

With [`gpu` configured](aws-gpu.md), the same orchestrator dispatches adapter
training and CUDA inference, or foundation stages after tokenization, over SSH
to an existing EC2 instance. It stages the bundled Python source, lockfile and
declared inputs in a private remote directory, creates the runtime environment
there, and retrieves outputs before cleanup. Dataset compilation, adapter
scoring/comparison, artifact validation and run state remain local. Foundation
tokenization also stays local. Serving and `tt hardware` inspect/use the local
host. AWS credentials authorize instance lookup locally; they are not forwarded
to GPU processes. TT does not provision or manage instance capacity.

Schemas are strict. Misspelled or obsolete fields fail validation instead of
silently reverting to defaults. Training itself is CUDA-only and fails fast
when PyTorch cannot see the GPU.
