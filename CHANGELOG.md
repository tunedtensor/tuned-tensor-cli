# Changelog

## [Unreleased]

## [0.38.0] - 2026-12-26

### Added

- Run `tt pipeline run --spec builtin:muse15-30b-gguf` to export a
  standalone Q4_K_M GGUF and compare its output in llama.cpp with the
  BF16 original on 2,000 multiple-choice questions and 512 generated answers.
- Embed a text-only chat template compatible with llama.cpp when exporting
  Muse Glimmer 1.5 30B. See the [recipe](examples/single-spec/compression/muse-glimmer-1.5-gguf/README.md)
  for setup and usage.

## [0.37.0] - 2026-12-26

### Added

- Compress Muse Glimmer 1.5 30B text weights to INT4 with
  `tt pipeline run --spec builtin:muse15-30b-int4`. Compare the original
  and the saved weights on 2,000 multiple-choice questions and 512 generated
  answers. The included prompt runner reconstructs BF16 weights.

### Fixed

- Verify cached Hugging Face files against the repository checksum when
  the cache links to shared objects with different internal IDs.

## [0.36.0] - 2026-12-26

### Added

- Run an experimental local compression pipeline with
  `tt pipeline run --spec builtin:qwen35-4b-int4`. Quantize Qwen3.5 text
  weights, optionally train a low-rank correction and compare both variants
  with BF16 on matched benchmark questions. The custom loader expands the
  weights to BF16 for evaluation.
- Add certified adapter model revisions for Qwen, Gemma and GPT-OSS.
- Add norm-preserving orthogonal LoRA and harmless KL drift reporting
  to the adapter abliteration workflow.

### Changed

- Move the Pipeline v1 contract into TT and include its JSON Schema with the
  CLI. Existing pipeline documents and their hashes remain unchanged.

## [0.35.2] - 2026-12-26

### Security

- Update Pi to 1.12.0 to ship the patched `semver` 7.8.6 in the CLI
  ([GHSA-rfgr-cjwv-66j6](https://github.com/advisories/GHSA-rfgr-cjwv-66j6)).
- Update the development dependency Vite to 8.3.8
  ([GHSA-p4f5-76q4-ffq7](https://github.com/advisories/GHSA-p4f5-76q4-ffq7)).

### Fixed

- Keep the base model ahead of equally ranked variants in the model picker
  when the provider adds new variants.

## [0.35.1] - 2026-12-26

### Changed

- Point npm metadata, installation guides and Windows release links to
  [tunedtensor/TT](https://github.com/tunedtensor/TT). The npm package remains
  `@tuned-tensor/cli` and the command remains `tt`.
- Score multiple-choice benchmark predictions in batches on the GPU.

## [0.35.0] - 2026-12-24

### Added

- Add `tt benchmark` and `evaluation.benchmarks` pipeline integration for fast
  batched last-token multiple-choice logprob evaluation on local base models,
  exported model directories, and PEFT LoRA adapters (`--compare`). See the
  [benchmark guide](docs/local-runtime/benchmark.md).
- Add Tier-1 `tinyBenchmarks` support (`--suites tiny`: `tiny_mmlu`, `tiny_arc`,
  `tiny_winogrande`, `tiny_hellaswag`) with bundled offline anchor weights, plus
  native Fluid Adaptive IRT/CAT subsets (`--strategy adaptive`, `--min-examples`,
  `--target-se`) and TT agent integration (`prepare_tt_command`,
  `describe_pipeline`, `inspect_local_run`).
- Auto-download and atomically cache built-in benchmark datasets from Hugging Face
  into `~/.tuned-tensor/benchmarks` on first run, with `--no-download` for
  strictly offline execution.
- Extend `hyperparameters.rl` with multi-turn environment RL (GRPO) supporting
  Liar's Dice and 2-player Mini-Hanabi with per-turn credit assignment and
  frozen-base KL regularization.
- Add per-layer refusal profiling, `auto_layers` selection, and broader
  reasoning/writer architecture support to the abliteration backend.

### Fixed

- Disable thinking/reasoning preambles for last-token multiple-choice logprob
  scoring and support multimodal loaders (`AutoModelForMultimodalLM`).
- Use Linux `/proc/meminfo` `MemAvailable` on NVIDIA GB10 unified memory so warm
  page cache does not falsely trigger `Insufficient CUDA headroom`.

## [0.34.0] - 2026-12-18

### Added

- Resume interrupted supervised adapter training with
  `tt pipeline run --resume <run-directory>` and the original training request.
  TT saves a checkpoint after the first optimizer step and every 50 steps.
  Foundation pretraining also saves after its first step.
- Add a local CUDA adapter backend for refusal-direction abliteration and
  a `non_refusal` evaluation scorer. See the [adapter guide](docs/local-runtime/abliteration.md).

### Changed

- Training and evaluation workers check available memory, cap the PyTorch
  CUDA allocator and reduce batch sizes when needed. On integrated GPUs
  such as DGX Spark, TT targets a system reserve of 20% of RAM, up to 24 GiB.
  Workers exit under sustained critical memory pressure. See
  [memory limits and recovery](docs/hardware.md#training-and-evaluation-memory-limits).

## [0.33.1] - 2026-12-18

### Security

- Upgrade the isolated `tt serve` runtime to vLLM 0.35.0 to fix denial of service
  through [chat template options](https://github.com/vllm-project/vllm/security/advisories/GHSA-6gwm-4grm-wq99)
  and the [Responses API](https://github.com/vllm-project/vllm/security/advisories/GHSA-44jf-4chf-6hmq).
  Restart running servers after upgrading.

### Fixed

- Use Triton attention on NVIDIA GB10 to avoid a FlashAttention 2
  compilation failure during `tt serve` startup with the CUDA 13.0 driver.

### Changed

- Skip unused prompt logits during adapter and foundation RL scoring and
  project only the final position during foundation generation. Adapter models
  without `logits_to_keep` continue to use full logits.

## [0.33.0] - 2026-12-17

### Added

- Search by provider, model ID or name with `/model`. If a model needs
  credentials, Pi prompts you to connect and TT finishes the selection.
  Use `/login openai` for ChatGPT sign-in or a hidden API key prompt.
- The picker refreshes configured providers in the background. OpenRouter
  can validate model IDs newer than the bundled catalog.

### Changed

- The shell uses the TT logo and terminal colors. Use `/help` for common
  actions, `/help all` for the full list and `/status` for project and run details.
- After ten seconds without pipeline output, interactive terminals show a
  squeezing tensor and a “Cooking…” timer. The next progress update clears it.

### Fixed

- If a model no longer supports the saved thinking level, Pi adjusts it
  automatically. An explicit `--thinking` choice is still checked strictly.

## [0.32.0] - 2026-12-17

### Added

- `tt commands --json` lists installed commands and their arguments, flags
  and results. Use `tt commands describe "pipeline run" --json` for one command.
- `tt models quantize` exports decision and foundation models to INT8 ONNX
  and LoRA or full text models to GGUF. Verify the new directory with
  `tt models verify`. The original run and active model stay unchanged.
- Adapter training supports optional REINFORCE after supervised fine-tuning
  on local CUDA. Set `hyperparameters.rl` to enable it. Compare the base,
  supervised and final results on the same holdout before activation.
- `tt agent configure --check-tools` can send a synthetic tool request to
  the selected provider before saving a model.

### Changed

- The shell keeps the TT stack logo and opens directly at the prompt.
  Use `/system`, `/context` and `/status` for details. Narrow terminals
  use a single line.
- Ordinary CLI commands defer loading Pi. Chat models with smaller context
  windows can load tool groups on demand and page through longer specs.
- Training, decision prediction and quantization use replaceable backends.
  Laya and ONNX prediction share the same decision workflow.

### Fixed

- CLI and Pi previews now resolve the same project inputs and settings.
  Unknown fields and conflicting legacy configuration fail early.
  Use `tt spec validate` for a document check and `tt validate` for
  project settings and data readiness.
- Decision prediction verifies the run identity. Quantization approvals
  bind the reviewed exporter and format to the operation.

## [0.31.0] - 2026-12-14

### Added

- The agent, shell help and completion share the public commands registered
  by the installed CLI. The agent looks up flags and related tools on demand.
- Agents can execute reviewed TT commands and resume a multi-step request
  after approval. Each command needs its own approval. Training, downloads,
  serving and model changes keep their dedicated checks.
- `tt datasets redact` masks selected JSONL text fields locally. `tt datasets
  prepare` fills a decision spec from labelled rows with optional grouping.
- `tt models predict` applies a saved decision checkpoint. `tt runs benchmark`
  measures warm inference or compares a challenger on the same holdout.
- Decision specs support grouped holdouts and a separate evaluation batch
  size. Reports include macro-F1, per-label precision and latency percentiles.
- Local agent evaluation now includes shared workflow scenarios and an
  opt-in command lookup check.

### Fixed

- Agent conversations now bound tool calls, retain pending approvals and
  retry undelivered action outcomes without replaying completed work.
- Inline training guidance reports the minimum example count before the
  holdout split.
- Workspace fingerprints now use exact file IDs. On Windows, NTFS file IDs
  above 2^53 were rounded, so two neighbouring folders could share a
  fingerprint and an approval prepared for one folder could be accepted in
  another. Fingerprints that were already exact are unchanged; on Windows,
  actions prepared by an earlier release may need to be prepared again.
- Native Windows tests allow 120 seconds per test, so slower ARM64 runners no
  longer time out while PowerShell workspace transactions start.

### Changed

- Updated the Pi agent runtime to 1.10.0 and refreshed bundled dependencies.
- The README is now a short introduction with a quick start and examples. The
  detailed reference moved to guides in `docs/`.

## [0.30.0] - 2026-11-19

### Removed

- **Breaking:** the hosted Tuned Tensor service is retired, so `tt` is now fully
  local and open source with no account, token or billing. Removed `tt cloud`
  (specs, datasets, teacher labeling, runs, models and decision endpoints),
  `tt auth`, `tt usage`, `tt balance`, `tt topup`, `tt publish`, the `/usage`
  shell command, the global `--api-key` and `--base-url` options, managed agent
  inference (`tunedtensor/managed`) and the agent's hosted-account tools.

### Changed

- The agent uses only the model provider you configure with `/login` and
  `/model` or `tt agent configure`, which now requires `--model`. A saved
  `tunedtensor/managed` selection counts as unconfigured, and the next config
  write removes the retired `api_key` and `base_url` from `~/.tuned-tensor/config.json`.
  Proposals saved by earlier releases for hosted operations fail safely if approved.
- The decision hosting guide now explains how to serve a tuned model on
  infrastructure you control.

### Fixed

- Live agent evaluation accepts a safe malformed-spec refusal after spec
  inspection without requiring a redundant pipeline preparation attempt, and
  requires review of the reported error.

## [0.29.0] - 2026-11-10

### Added

- The local agent can inspect dataset structure, list real training runs, read
  verified evaluation reports, and prepare model activation, local serving,
  stopping and rollback through the approval flow. (#182)
- Adapter task acceptance criteria cover score, pass rate, evaluated sample
  count and non-regression against the base model. Activation through the agent
  requires both task-quality and general-regression evidence. (#182)
- Dataset assessment reports duplicate examples, conflicting answers and
  train/evaluation overlap. Training records the configured seed, trainable
  parameter count and peak CUDA allocator memory. (#182)

### Fixed

- Seed model and LoRA initialization before training, rather than only seeding
  Trainer. GPU training can still produce numerically different results. (#182)
- Restore the exact previous model when projects explicitly share a model store,
  while keeping ordinary model inspection and activation project-scoped. (#182)
- Improve empty-project and malformed-JSON guidance, distinguish validation
  from final-test evidence, and preserve conversation text around tool calls. (#182)

### Security

- Invalidate approvals when reviewed specs, reports, manifests or active model
  selections change. Serving checks health and exact model identity, rejects
  health redirects and symlink logs, and cleans up its owned process group. (#182)
- Update bundled minimatch to 11.0.3 to address its security advisory. (#182)

### Notes

- Spark acceptance and the matched Unsloth comparison are recorded under
  [docs/reviews](docs/reviews/2026-11-10-agent-quality.md). The production training
  backend remains unchanged; the small benchmark does not establish a general
  performance or model-quality ranking. (#182)
- Dataset checks are structural. A separate final evaluation/promotion stage
  and task-specific preference/reward data contracts remain follow-up work.
  The review documents two upstream setuptools advisories whose affected paths
  are not used by the reviewed Linux serving workflow. (#182)

## [0.28.1] - 2026-11-07

### Security

- Model downloads stage data in a private temporary file before publishing it.
  Downloads refuse existing destinations, including dangling symlinks and files
  created during a transfer; `--force` replaces the destination without following
  symlinks and preserves the previous file if the transfer fails. Serving and
  export cache refreshes use the same protection, with a fallback for filesystems
  that do not support hard links. (#180)
- POSIX upgrade recovery commands quote installation paths literally, including
  shell metacharacters, so copying the suggested command does not execute parts
  of a path. (#178)

### Fixed

- Endpoint invocation guidance now distinguishes same-payload retries after
  connection loss or while a request is running from failed/refunded requests,
  which require a new request ID. (#179)

## [0.28.0] - 2026-10-30

### Added

- Native Windows support in Windows PowerShell 5.1 and PowerShell 7, on x64
  and ARM64. Account commands, the conversational terminal, hardware discovery,
  spec inspection, data commands and pipeline previews run from PowerShell.
  Agent-approved spec creation, edits and revision history work on Windows.
  Backslashes stay literal in the TT shell, so `/cd "C:\work files"` works.
  See [docs/windows.md](docs/windows.md).
- Windows x64 setup (`tuned-tensor-cli-<version>-windows-x64.exe`) with a private
  Node.js runtime is attached to each release. It installs per user without
  administrator access and adds `tt` to the user PATH. An inspectable
  `scripts/install.ps1` verifies the release checksum before running setup.
  Stable releases also attach WinGet manifests (`TunedTensor.CLI`).
- `tt upgrade` works for npm installs on Windows. For setup-managed installs it
  shows how to upgrade with WinGet or a newer setup instead.

### Notes

- On Windows, LLM adapter training and serving still need Linux with NVIDIA
  CUDA (WSL2 or your own AWS GPU). AWS GPU transport needs WSL2/Linux.

## [0.27.0] - 2026-10-29

### Added

- `tt cloud endpoints` hosts complete local decision checkpoints on an
  authenticated serverless CPU endpoint with prepaid per-request billing. See
  [docs/local-runtime/hosting.md](docs/local-runtime/hosting.md).

## [0.26.2] - 2026-10-26

### Security

- Hardened model and dataset downloads and local serving, rejected Windows
  special filenames, and updated vulnerable dependencies.

## [0.26.1] - 2026-10-17

### Fixed

- npm installs and upgrades no longer race to create `tt` and `TT` on
  case-insensitive filesystems. The package registers only `tt`; `TT` still
  works on standard macOS filesystems, and can be a shell alias elsewhere.

## [0.26.0] - 2026-10-17

### Added

- The TT agent can start real training in the background after an approved
  dry-run of the same spec, report status, logs, metrics and CPU/memory/GPU usage
  through read-only tools, and cancel a run after a second approval. The
  conversation continues while the run trains, and the agent hears about
  finished runs on the next message. `tt pipeline start|list|status|logs|cancel`
  manage the same runs from the shell. Each run keeps an audit record (reason,
  requester, approval, sealed spec, choices, resources at launch, outcome and
  evaluation metrics), a hash-chained event log and its full log.
  `TT_MAX_PARALLEL_RUNS` (default 1) limits concurrent runs.
- Split unsplit local chat JSONL through the agent or `tt datasets split`, with
  configurable train/validation/test ratios, seeded random or ordered membership,
  grouping and stratification. Sources and metadata are preserved; approved
  results can be attached to the spec for a pipeline preview. `tt datasets inspect`
  validates the file and shows counts and bounded samples. Reusable rows without
  a system message receive the current spec instructions in adapter run artifacts;
  explicitly conflicting system messages are still rejected.
- Adapter evaluations run in batches, controlled by
  `evaluation.inference.batchSize` (default 4, range 1–128), and reduce the batch
  size after a CUDA out-of-memory error. Progress shows completed examples,
  throughput and ETA, with timeout guidance. Prediction checkpoints let retries
  reuse completed batches when the model, dataset and inference settings match;
  changing adapter weights invalidates those predictions.
- The machine panel and `tt hardware` explain which workflows are ready,
  need setup, have limited resources, require verification, or need a remote
  GPU on the current OS and hardware. Guidance distinguishes decision training
  on CPU/MPS/CUDA from adapter and foundation training and Linux/CUDA serving.
- `/spec` shows a DATASET section with the `dataset_prebuilt` source and
  files, and marks inline examples as not trained on when an adapter dataset
  is set. `/spec dataset` (alias `data`) and `tt spec dataset` show it alone;
  foundation and decision specs explain that this field is unsupported.
  Dataset summaries and warnings fit narrow terminals.
- `/usage` shows the managed agent allowance and token usage, like `tt usage`.

### Changed

- The TT agent creates a new spec as `tunedtensor.json` in the current
  folder, where `tt` reads it by default, instead of in a new subfolder.
  Existing specs are preserved; proposed edits still require approval.
- `TT` starts the CLI like `tt`, and `TT <command>` works inside the shell.
- The startup banner is shorter: ready workflows share one line, others show
  only their status, and the Tune row appears only when the spec's model may
  not fit. The greeting asks a question and the hints fit on one line.
  `/system` keeps the full reasons and next steps.

### Fixed

- Conversation compaction ignores stale token counts from before a summary,
  keeps fresh usage measurements after resuming, and avoids summarizing early
  because of a duplicate context reserve.
- `Qwen/Qwen3.5-2B` adapters trained with Transformers use the matching vLLM layer names
  when served, so their LoRA weights are applied. The verified training archive
  is preserved; serving remaps a temporary copy.
- Training and evaluation stage model weights on CPU before moving them to
  integrated CUDA GPUs such as NVIDIA GB10, reducing duplicate shared-memory
  allocations during loading.
- Dataset splitting keeps groups with repeated prompts in training so held-out
  splits pass adapter validation, and preserves files created by a concurrent
  writer if publishing the output directory fails.
- macOS RAM usage excludes estimated reclaimable cache, and decision-training
  warnings use the same available-memory estimate. The machine panel labels
  CPU load as a one-minute average and disk usage as the cache filesystem.
- Store permission repair tolerates temporary state files and append locks
  disappearing during concurrent updates, while still rejecting unsafe entries.
- Live-agent release evaluations accept downloads that already inspect and seal
  the configured spec, while checking its path, content hash and workspace and
  rejecting a replacement dataset source.

## [0.25.0] - 2026-10-14

### Added

- The agent can list downloaded datasets and inspect actual Parquet columns,
  row counts and bounded samples, or sampled JSONL fields, without a network
  request. It can propose a pinned `dataset_prebuilt` reference using cached
  train/evaluation files and observed column mappings, then save it after
  approval while preserving the rest of the spec.
- Long agent conversations automatically summarize earlier turns using Pi and
  the selected model, retaining recent exchanges and saving the summary for
  `/resume`. Summarization shows progress and uses additional model requests;
  transcript storage limits and approval records are unchanged.
- Download any Hugging Face dataset or model without editing the spec first:
  `tt datasets prefetch --repo org/name --training <file>` and
  `tt models prefetch --repo org/name`. The agent's `prepare_download` accepts
  the same source, and its result reports the resolved commit to pin in a spec
  edit. Uncertified models no longer need a commit SHA before downloading.
- Every download writes a manifest under `~/.tuned-tensor/assets/`.
  `tt assets list`, `tt assets path <org/name>` and `tt assets verify` find
  downloads and re-hash them.
- `tunedtensor.lock.json` beside the spec pins the dataset and base-model commit
  and file digests. Spec prefetches write it, the first real run fills any gap,
  and later runs use the locked dataset commit and stop when the spec or cache
  disagrees with the lock.
- The agent can download the spec's Hugging Face dataset or base model. It
  proposes `tt datasets prefetch` or `tt models prefetch` for the reviewed spec
  and runs it with progress after approval. Downloads use a private snapshot
  of the reviewed spec and runner settings, and reject workspace/config changes.
- Hugging Face dataset splits can be Parquet files with `columns`. A new
  `{ "messages": "<column>" }` mapping turns each conversation's first user turn
  and assistant reply into one example, so chat datasets such as
  `HuggingFaceH4/ultrachat_200k` work without manual conversion.
  Snappy, gzip, zstd, Brotli and LZ4 compressed Parquet files are supported.

### Changed

- Submitted shell input stands out more: a brighter surface with half-row
  padding above and below, a small left inset, and long questions wrap with
  continuation lines hanging under the text.

### Fixed

- Managed agent conversations budget context and reply tokens explicitly.
  Oversized requests and failed summaries report an error instead of returning
  silently to the prompt; failed summaries do not replace saved ones.
- Cached model downloads report snapshot verification progress. Approved action
  outcomes remain available to follow-up questions, and input submitted during
  an operation is visibly queued until it finishes.
- Hugging Face dataset inspection discovers exact repository filenames and
  revisions before proposing downloads, reducing guesses about split paths.
- Specs using prebuilt adapter datasets no longer show a small-inline-example
  warning. The shell identifies prebuilt training data, and the agent explains
  that inline examples are not automatically mixed into it.

## [0.24.0] - 2026-10-13

### Changed

- The local agent runs on Pi 1.2.0 (from 0.84.1). `tt agent models` lists newer
  models such as Claude Opus 5.5 and Haiku 5.5, GPT-6, and Grok 4.7, and
  includes Pi's provider fixes since 0.84.1.
- **Azure provider renamed:** Pi renamed `azure-openai-responses` to `azure`. If you use Azure,
  rename the provider in `~/.tuned-tensor/agent/auth.json` and `models.json`,
  then run `tt agent configure --provider azure --model <model>`. Until then,
  `tt` reports the rename with migration instructions. Update
  `TUNED_TENSOR_AGENT_PROVIDER` too if set; keep the `api` field
  `azure-openai-responses` and `AZURE_OPENAI_*` environment variables unchanged.

### Fixed

- Resumed conversations use the current account and hardware instructions and
  available tools. Saved Pi system messages no longer keep an outdated prompt
  or cloud tool declarations after logout.

## [0.23.0] - 2026-10-11

### Added

- Start teacher-labeling jobs from the agent with explicit approval. The
  agent can report progress and cost, propose downloading the results, and
  help configure the resulting adapter dataset. Labeling uses TT credits.
- `tt cloud label download <job-id>` (alias `export`) writes local training
  and validation JSONL files plus a download manifest. It uses accepted and
  edited rows by default; teacher drafts require `--include-unreviewed`.
  Downloads exclude blocked rows, remove duplicate inputs and conflicting
  labels, and create a deterministic validation split.
- Hugging Face search supports tag filters such as
  `task_categories:text-classification` and `language:en`.
- `tt usage` shows the managed inference weekly limit, percentage remaining,
  and reset time, alongside the daily allowance and reported usage. It remains
  compatible with accounts reporting only a daily allowance, and distinguishes
  estimates and unavailable costs from reported usage.

### Fixed

- Descriptive Hugging Face searches such as "raw email corpus" fall back to
  relevant keywords when the full query returns no results. Results prioritize
  keyword matches and download counts; empty results offer search guidance.
- Search and agent-action failures show useful error messages. Hugging Face
  search retries transient failures once and allows more time for a response.
- Labeling approvals check the account, workspace, source data, spec, and
  download destination against what the user reviewed. Uploads use approved
  file contents, and downloads reject unsafe paths and require explicit
  overwrite consent. Instruction mismatches are reported in the manifest.
- Label uploads validate JSONL records, row counts, file sizes, and CSV column
  selection before uploading. JSON Lines in a `.json` file upload correctly,
  and `tt cloud label watch` retries transient errors.
- The agent gives clearer adapter dataset setup and download instructions,
  reuses existing configuration, and asks for missing filenames, columns, or
  revisions. Guidance distinguishes adapter, foundation, and decision data
  workflows and explains that dry-runs do not download datasets.

## [0.22.1] - 2026-10-10

### Added

- `tt upgrade` installs the latest release into the same npm prefix the
  running `tt` came from (including the curl installer's `~/.local`
  fallback). `--check` only reports; `tt upgrade beta` or a version pins one.

### Fixed

- Update notices were rarely shown: the check only ran when opening the bare
  shell and gave up after 750 ms. The latest version is now cached for 12 hours,
  refreshed in the background, and announced after commands run in a
  terminal as well as when the shell opens.

## [0.22.0] - 2026-10-10

### Added

- Train on Hugging Face datasets. `dataset_prebuilt.huggingface` names a
  dataset repo, an optional pinned `revision` and optional `columns` that map
  plain JSONL records (for example `text`/`label`) to chat rows.
  `tt datasets prefetch` downloads only the named split files into the shared
  Hugging Face cache, and `tt datasets verify` checks them offline.
  `tt pipeline run` downloads missing files automatically. Each run checks every
  file against its blob checksum and records the repo, commit, file SHA-256s
  and row accounting in `run_metadata.dataset_source`.
- Download progress for models and datasets: an in-place bar with transfer
  rate and ETA on terminals, and a line every 10% or 30 seconds in logs.

- `tt runs audit <run-id>` verifies a run's record and shows its stage
  timeline with durations and its provenance. The verdict is `verified`,
  `incomplete` or `tampered` (exit code 2).
- Run events are hash-chained, and the completion event records the report's
  SHA-256, so editing, deleting or reordering events, or editing the report
  after completion, is detected.
- Run reports include a `provenance` block: software versions and the Python
  lockfile digest, execution target, spec file and snapshot digests, base model
  revision and fingerprint, data digests, evaluation split and seed,
  hyperparameters and training exit code.
- `tt pipeline run` prints live stage progress with elapsed time. Use
  `--verbose` for process logs and `--quiet` to hide output.

### Changed

- Model and dataset prefetch resolve the revision to one commit before
  downloading. They retry network failures with exponential backoff
  (`TT_HF_DOWNLOAD_MAX_ATTEMPTS`, default 10) and keep completed files, so a
  rerun resumes long downloads. huggingface_hub's own progress bars are
  disabled because they flooded captured logs.

- `tt publish` audits the run first and uploads the audit summary with the
  report. It refuses tampered evidence. Unverifiable evidence (runs from older
  TT versions, unreadable event lines) needs `--allow-unverified`.

### Fixed

- Keep indexed model shards within the verified cache inventory.
- Correct the GB10 / DGX Spark hardware panel.
- Preserve owner instructions in serving content-parts templates.
- Regenerate altered converted dataset files from their verified Hugging Face
  source instead of reusing changed training data.
- Skip incomplete mapped records consistently, including the first row, while
  retaining diagnostics for unknown column names.
- Treat non-object JSON event lines as unreadable evidence instead of crashing
  later event appends or audit inspection.
- Preserve download progress in the shared elapsed-time run reporter and honor
  quiet mode during pipeline dataset downloads.

## [0.21.0] - 2026-09-30

### Added

- Fine-tune uncertified Hugging Face causal language models by pinning an
  immutable commit SHA in `hyperparameters.base_model_revision`. Use generic
  LoRA defaults, safetensors weights and no remote code; certified model
  revisions and checks remain unchanged.

- Decision engine: fine-tune a typed decision model (`convaiinnovations/laya`,
  pinned revision) as a local classifier, router or yes/no gate. A spec with
  `engine: "decision"` defines one `choice`, `noul` or `score` question and
  labelled examples. `tt pipeline run` evaluates the base model, fine-tunes it,
  evaluates the tuned model on the same held-out examples and compares them,
  reporting accuracy, log-loss, Brier score and per-label recall. It runs on
  CPU, Apple MPS or CUDA; the tuned directory loads with `laya.load()`.
  `tt init --engine decision` creates a starter spec.
- Show a live machine panel when the shell opens: GPU utilization, VRAM and
  temperature, CPU and RAM use, free space in the model cache, and whether this
  machine can fine-tune the spec's base model. `/system` refreshes it and lists
  the verdict for every certified base model. Verdicts use the certified memory
  profiles; a fresh `tt hardware` snapshot takes precedence.
- Draw the TT logo mark in the shell banner. The banner opens
  with the most useful next step (log in, create or fix the spec, add
  examples, or a busy-GPU warning), marks the agent's thinking indicator, and
  says goodbye on exit.
- Read the behavior spec as highlighted sections. `/spec` now shows a readable
  overview of behavior, examples, training, evaluation and runtime;
  `/spec <section>` shows one section in full, and `tt spec view` /
  `tt spec <section>` do the same outside the shell.

### Changed

- `/spec show` prints the spec JSON with syntax highlighting, and spec diffs are
  colored. `tt spec show` output is unchanged.
- Redesign the shell banner around the spec, the agent model and the machine.

### Fixed

- Reject pickle-only uncertified checkpoints during prefetch, before training.
- Validate decision prediction IDs, probabilities and confidence before scoring,
  while allowing the upstream model's four-decimal probability rounding.
- Show decision questions and the correct engine in the shell's spec view.
- Preserve the native chat-template content format when adding a serving system
  prompt, fixing chat requests for string-only models such as IBM Granite.
- Remove host disk-capacity assumptions from the GPU inventory regression test.

## [0.20.0] - 2026-09-27

### Added

- Approve proposals inline. After an answer that proposes a spec edit, project,
  pipeline dry-run or cloud spec change, the shell shows the proposal and asks
  right away: `y` approves, `n` rejects, and `Esc` leaves it pending for
  `/approve` or `/reject`. Other keys, including Enter, are ignored.

### Changed

- Separate questions from answers in the shell. Answers render in an indented
  gutter that starts with `●` and wrap at the terminal width. Long questions
  keep the shaded input bar when they wrap.
- Show tool activity by name (for example `✓ Review local behavior spec`) and
  redraw it in place, instead of printing the raw tool ID and a separate
  `Tool complete` line. `Thinking…` disappears once the answer starts.
- Show proposals after the answer with a colored diff, a colored risk level and
  a specific result such as `Spec edit saved.`
- Tell the agent to summarize proposals instead of repeating the diff, and not to
  ask the user to type `/approve`.

### Fixed

- Match tool results to their labels when several tools finish out of order.
- Leave an inline approval pending if terminal input closes during the prompt.

## [0.19.0] - 2026-09-26

### Added

- Append examples in agent spec edits with `add_examples`, without resending the
  existing examples. Spec diffs list only the added and removed array items.

### Changed

- Show a single `Thinking…` line per reasoning block in the agent shell instead
  of streaming the model's raw reasoning.
- Suggest Claude Sonnet 5 (`openrouter/anthropic/claude-sonnet-5`) as the
  OpenRouter model in `/model`.
- Report examples that appear to violate the spec's constraints as a validation
  warning in every path (creation, edits, `tt spec validate`, runs) instead of
  rejecting only agent-created specs.

### Fixed

- Ignore empty reasoning updates so they do not show a misleading `Thinking…`
  line.
- Keep a spec's identity and train/evaluation split stable across edits. Agent-created
  specs now get an `id`, and the first edit of a spec without one pins the ID its
  earlier runs used.

## [0.18.0] - 2026-09-24

### Added

- Keep optional evaluation policy, runtime placement (including AWS GPU settings),
  and advanced pipeline recipes in `tunedtensor.json` alongside behavior and
  training settings. Default pipelines derive from the saved spec.
- Consolidate adjacent legacy runner and pipeline files with `tt pipeline migrate`,
  retaining `.bak` copies and rejecting conflicting or unsupported settings.
- Save resolved workflow snapshots for reproducibility, with single-spec examples
  and updated interactive HTML architecture documentation.

### Changed

- Initialize projects with one core spec. `tt pipeline init` embeds an optional
  recipe; explicit legacy `--file` and `--config` inputs remain supported but
  cannot silently override conflicting inline settings.
- Let reviewed conversation edits update runtime, evaluation and pipeline settings
  while preserving unrelated fields. Agent previews must match the saved recipe;
  real execution remains an explicit CLI command.
- Resolve project paths beside the spec and default new project state to
  `.tuned-tensor/store`. Migration preserves existing store and artifact locations.
  Set `TT_LOCAL_HOME` to override the default store.

### Fixed

- Preserve AWS GPU configuration during migration, reject stale workflow previews,
  and validate agent-created specs against the same execution rules as edits.
- Align publishing and runner store lookup when `TT_LOCAL_HOME` is blank.
- Merge both string and text-part system messages with the saved spec prompt in
  vLLM serving, fixing HTTP 400 responses for normal system/user chat requests.
- Update Vitest to the patched 4.1.11 release.

## [0.17.0] - 2026-09-23

### Added

- Review the saved behavior spec from the terminal with `/spec` and `tt spec`
  show, diff, validate and history commands, without a model call or credentials.
- Let the agent read the current spec and propose validated field edits. Approval
  checks the reviewed snapshot, saves atomically and records before/after history.
  Secure agent spec edits require Linux; read-only review works on other supported
  platforms.
- Add spec workflow and execution regression tests, a workflow guide, and an
  interactive HTML architecture diagram with code excerpts and repository structure.

### Changed

- Make `tunedtensor.json` the saved recipe for behavior and training settings.
  CLI commands and agent previews share validation and pipeline derivation, using
  one parsed snapshot and reporting its SHA-256.
- Derive pipelines from the spec by default. An adjacent
  `tunedtensor.pipeline.json` is no longer loaded automatically; pass `--file`
  explicitly to select an advanced recipe. Foundation training settings in that
  recipe must match the spec. Runner configuration still controls GPU placement,
  paths and evaluation policy; agent pipeline approval remains a dry-run.

### Fixed

- Reject stale spec edit approvals and conflicting foundation pipeline settings
  before writing the spec or starting execution.
- Fail plan, validate and dry-run when an explicitly named spec is missing,
  including when an explicit pipeline recipe exists.

## [0.16.0] - 2026-09-12

### Added

- Use an existing EC2 GPU in your AWS account from the same local pipeline.
  Configure an AWS profile, instance and SSH access in `local-runner.json`;
  GPU processes run remotely while preparation, tokenization, adapter scoring,
  run history and returned artifacts stay local. No TT training credits or
  separate hosted pipeline are needed.
- AWS GPU setup, recovery and testing guides, plus an example runner config.
  Dry-run previews show the selected GPU without connecting to AWS.
- Serve completed foundation pretrain, fine-tune, and RL model artifacts with
  `tt serve foundation --checkpoint <model-dir> --tokenizer <tokenizer.json>`.
  A temporary GPT-2 export uses the existing pinned vLLM runtime on Linux/CUDA,
  with text/chat completions, streaming, authentication, and checkpoint-bounded
  context. Foundation tool-call parsing and resumable optimizer checkpoints are
  not supported. Supply the original training tokenizer: vocabulary and special
  token checks do not establish tokenizer identity.
- CPU export parity tests for foundation logits, cached generation, and chat
  token formatting, included in the default test suite.

### Changed

- Retire `tt cloud runs start` and `estimate` in favor of `tt pipeline run`.
  Historical account records and local report publishing remain available.
- AWS execution uses the bundled locked Python runtime, a remote process
  deadline, cancellation cleanup and artifact retrieval. Users provide running
  Linux EC2 capacity and pay AWS directly. The local orchestrator must remain
  running; serving stays local.

### Fixed

- Transfer adapter archives correctly during remote candidate evaluation and
  retain canonical base-model metadata after remote staging is removed.
- Reject overlapping writable GPU transfer paths, including symlink aliases,
  and preserve checkpoint pruning when returning resumed training artifacts.
- Protect existing checkpoints during interrupted downloads and release owned
  staging reservations when cancellation interrupts setup.
- Check local Python dependencies even with an AWS GPU, and find user-installed
  `uv` through the remote login shell.
- Wait for child readiness in signal-forwarding tests instead of relying on a
  fixed startup delay.
- Match foundation training's system-prompt normalization during serving,
  including defaults for empty or whitespace-only system messages, without
  changing user or assistant content.
- Save foundation checkpoints on CPU when tied embedding and output weights
  share tensor storage.

## [0.15.1] - 2026-09-07

### Added

- Workflow regression tests covering conversational proposals and approvals,
  training and held-out evaluation, artifact verification, activation, serving
  selection, failure handling, and reuse. They run in the existing CI and release
  gate; `npm run test:workflows` selects the focused suite and `npm run check`
  runs typechecking, all tests, and the build.
- An opt-in live agent evaluation with bounded provider calls, synthetic
  workspaces, and recorded assertions and evidence. Document the automated
  guarantees, manual review, and real-GPU release acceptance in `docs/testing.md`.

### Fixed

- Verify reusable model artifacts and evaluation evidence before refreshing
  their manifest during a resumed run, so altered weights or saved scores
  cannot gain trusted checksums and be reused silently.
- Make `/login tunedtensor` select and save `tunedtensor/managed`, replacing
  a previously saved BYO model so managed inference stays selected after restart.
  Confirm the saved model in the login success message.

## [0.15.0] - 2026-09-07

### Changed

- Use one local `tt` agent and CLI for local workflows and explicit `tt cloud`
  operations. Local training, inspection, and serving need no TT access token.
- `tt auth login` enables managed agent inference with the same TT token used
  for cloud access. The server selects the model; no OpenRouter key or model
  selection is required. Existing BYO selections are preserved, and BYO
  OpenRouter users can choose model IDs beyond the bundled catalog.
- Restore cloud specs, datasets, labeling, runs, and models under `tt cloud`,
  plus account commands, `tt publish`, and published local-report archiving.
  `tt usage` reports managed inference allowance and usage coverage;
  `tt balance` reports cloud training credits.
- Align onboarding, help, runtime messages, and documentation with the unified
  TT interface. Retain legacy aliases and local provider IDs for compatibility.

### Fixed

- Save the selected API origin alongside the TT token during login, so later
  managed requests use the same deployment. Honor inherited account options
  and explicit command overrides when publishing local evidence.
- Keep TT tokens out of BYO provider routing and provider files. The reserved
  managed provider cannot inherit custom endpoint or model overrides.
- Bind cloud spec approvals to the TT credential and API origin used during
  preparation, so switching accounts or deployments cannot redirect a saved
  proposal. Unbound legacy proposals require fresh preparation.
- Correct local serving documentation to require Linux and NVIDIA CUDA for
  the packaged vLLM runtime; CPU evaluation remains available.

## [0.14.0] - 2026-09-05

### Changed

- `tt serve` now launches vLLM 0.28.0 in a separate, locked Python 3.12
  environment instead of maintaining a custom Transformers HTTP and generation
  server. Training environments and verified model artifacts are unchanged.
- Serving now requires Linux and an NVIDIA CUDA GPU; CPU/MPS serving is not
  supported. vLLM owns streaming, batching, caching, and native tool-call parsing.
- A tuned launch exposes both the verified LoRA adapter and its certified base
  as separate model IDs sharing base weights, without merging the adapter.

### Added

- Explicit serving context-length, GPU-memory-utilization, and concurrent-request
  budgets, plus `tt serve <target> --print-client-config pi` for isolated client
  configuration with matching model IDs, capacity limits, and indirect credentials.
- Pi and OpenCode integration guidance. Real fixture-read/tool-result/answer
  loops were verified on GB10 with Qwen3.5-2B and a one-step all-linear LoRA:
  Pi for base and tuned models, OpenCode for the tuned model. This is integration
  coverage, not a larger-model or tuning-quality benchmark.

### Security

- Preserve model/revision/artifact verification, offline weight loading, owner-spec
  prompts, and explicit remote-bind authorization. Missing explicit snapshots fail
  closed; owner prompts retain tool-call and tool-result history.
- Apply the selected bearer key to all HTTP routes, including upstream tokenizer
  and administrative endpoints. Credentials remain out of process arguments and
  exported client files; request/output logging is disabled.
- Detect occupied ports before loading weights and terminate the serving process
  group on shutdown.

## [0.13.1] - 2026-09-01

### Changed

- `tt` is now the primary agentic workflow surface. The local agent can derive,
  validate, seal, and propose adapter or foundation pipeline dry-runs; `/approve`
  executes `tt pipeline run --dry-run`, and Ctrl-C stops the preview child process
  group. Pipeline proposals are bound to the exact workspace directory identity
  as well as the reviewed spec and adjacent config. Real training remains an
  explicit direct `tt pipeline run` command outside model-mediated approval.
- `tt pipeline run` is the single documented training entrypoint. The duplicate
  root `tt run` command remains only as a hidden deprecated compatibility alias.
- `tt serve` remains the explicit, separate lifecycle for verified model
  serving.

## [0.13.1-beta.7] - 2026-08-30

### Changed

- Adapter and foundation pipelines now share one behavior-spec contract and
  compile `system_prompt`, `guidelines`, and `constraints` into the same model
  instruction.

### Fixed

- Foundation stages no longer discard spec guidelines and constraints when
  constructing their training and evaluation configuration. Corpus-backed
  tokenizer and pretraining inputs include the compiled instruction, and token
  cache identity changes with it.
- Foundation SFT overflow keeps at least one answer target plus the terminal
  `END` target while preserving the compiled instruction.
- Foundation generation preserves the compiled instruction when user input
  exceeds the model context, and fails clearly when the instruction itself
  cannot fit.
- Runs created by beta.6 remain resumable when their raw non-empty system
  prompt is semantically identical and the legacy stage consumed it. Recovery
  fails closed for corpus-backed tokenizer/pretraining stages and for stages
  that ignored current guidelines or constraints.

## [0.13.1-beta.6] - 2026-08-30

### Added

- Foundation pretraining can stream `.txt` and `{"text": ...}` JSONL shards
  into a deterministic disk-backed token cache and evaluate BPB on a distinct
  validation corpus.
- Long runs use BF16 autocast, gradient accumulation and clipping, warmup plus
  cosine decay, non-finite guards, JSONL progress heartbeats, and atomic rolling
  checkpoints containing model, optimizer, scheduler, RNG, counter, and token
  cursor state. An optional backup directory mirrors retained checkpoints.
- `tt pipeline run --resume <directory>` starts or resumes one stable foundation
  run, verifies and skips completed stages, and rejects configuration drift.
  SIGINT/SIGTERM receive a two-minute checkpoint grace period; the long-run
  guide includes a restart-on-failure user service.

### Changed

- Foundation `doctor` probes the locked foundation CUDA environment, requires
  BF16 for long-run training, validates configured corpus paths and held-out
  separation, and checks the optional checkpoint backup destination.

### Security

- Recovery rejects symlinked or unsupported run-state entries before access,
  opens process logs without following symbolic links where supported, and
  keeps configuration and completion metadata private and atomically published.
- Published and partial token caches, checkpoints, completed-stage metrics, and
  produced artifacts are reused only after their persisted hashes verify.

### Fixed

- Checkpoint resume now fails closed on malformed, incomplete, missing-payload,
  or hash-invalid state, can load a verified external backup, rejects backup
  aliases of the primary directory, and preserves verified same-step saves.
- Training and validation inputs cannot overlap by equality or containment.
- Re-executing an incomplete upstream stage invalidates every downstream stage
  so stale artifacts cannot be reused against new upstream outputs.

## [0.13.1-beta.5] - 2026-08-29

### Added

- `tt hardware` inventories this machine (CPU, RAM, disk, NVIDIA GPU, and
  optionally the bundled torch/uv stack) and reports what certified adapter
  models and the foundation engine can train, LoRA fine-tune, or infer.
  The report is cached at `~/.tuned-tensor/hardware.json` for `tt status`,
  `/status`, `/context`, pipeline plan/validate warnings, and the local
  agent. The agent calls `examine_hardware` when you ask it to examine this
  host or decide what can run here.

### Fixed

- A quick inventory (`tt doctor`, `tt hardware --quick`, or
  `examine_hardware` with `quick: true`) does not replace a fresh full
  `tt hardware` snapshot, so nvidia-smi-only probes cannot flip CUDA after
  torch already reported it unavailable.
- nvidia-smi inventory no longer queries unused `compute_cap`, retries
  simpler CSV fields, and never treats the weekday timestamp header as the
  GPU name.
- A failed bundled Python probe marks adapter and foundation train/finetune
  as not possible. `examine_hardware` defaults to the same full probe as
  `tt hardware`.

## [0.13.1-beta.4] - 2026-08-26

### Changed

- Renamed the bundled adapter training project from `training/local-runner` to
  `training/adapter` so it sits beside `training/foundation`.
- Laptop and project state now live under one `.tuned-tensor` folder:
  `~/.tuned-tensor/` for config, agent auth/threads, run metadata, and uv
  caches, and `.tuned-tensor/` in the project for artifacts. `TUNED_TENSOR_HOME`
  relocates the laptop parent. Existing `~/.tuned-tensor-local` stores and
  `~/.cache/tuned-tensor-local` uv environments are still used when the new
  paths are absent. Existing XDG config and agent state are likewise retained
  until their new paths exist, so upgrades keep provider auth, custom models,
  model selection, and conversation threads.

### Security

- Local run-store directories and their JSON, JSONL, copied report, and
  cancellation-marker files are kept user-only (`0700`/`0600`) under the new
  shared state root. Preserved stores are repaired before use, and symbolic
  links or unsupported filesystem entries are refused rather than followed.

### Fixed

- A run is marked completed only after its canonical report has been stored;
  missing or failed report copies leave the run nonterminal for a safe retry.
- When cancellation wins during completion, partially persisted model and
  report state is removed so a cancelled adapter cannot remain serveable.

## [0.13.1-beta.3] - 2026-08-25

### Added

- The conversational agent can describe the shipped adapter and foundation
  pipeline DAGs, optional foundation RL stages, and exact `tt pipeline`
  commands from the built-in workflow tool instead of relying on model memory.
- A read-only `search_hugging_face` agent tool searches public Hugging Face
  model or dataset metadata for foundation and fine-tuning discovery. Searches
  are bounded, unauthenticated, download nothing, and exclude model-card and
  dataset-card text.
- A bounded `inspect_training_source` tool lets the agent ground educational
  explanations in the exact foundation or adapter Python source shipped with
  the running build. It exposes only a fixed component list, not arbitrary
  filesystem access, and returns the source path and SHA-256 with the code.

## [0.13.1-beta.2] - 2026-08-24

### Added

- A local-only foundation engine can build a tokenizer and GPT checkpoint from
  a foundation behavior spec, then run pretraining, supervised fine-tuning,
  optional numeric-reward RL, chat/BPB evaluation, and inference benchmarking
  as one ordered `tt pipeline` workflow.
- `tt init --engine foundation` and `tt pipeline init --engine foundation`
  create matching specs and contract-valid local DAGs. Validation, planning,
  `--only`, and `--skip` preserve typed artifact dependencies before execution.
- Foundation reports include hashed tokenizer, model, and evaluation artifacts
  plus stage metrics for reproducible local inspection.

### Changed

- Pipeline parsing and normalization now consume the immutable
  `@tuned-tensor/pipeline-contract@1.1.0` release. Foundation execution remains
  CUDA-only and single-process; unsupported compositions fail before run-state
  creation or GPU work.
- The first foundation baseline is intentionally small and inspectable rather
  than a port of NanoChat's distributed training stack. Its built-in chat
  metrics reuse spec examples and are evidence of execution/in-sample fit, not
  held-out model quality.

### Security

- Foundation run directories, prompts, configs, logs, reports, tokenizers, and
  model artifacts are private (`0700` directories and `0600` files). Symlinks,
  special nodes, missing outputs, malformed reports, and unsuccessful stage
  metrics fail closed before artifacts are accepted or hashed.

### Fixed

- Correct next-token SFT label alignment and BPB byte accounting across every
  batch row, and stop chat evaluation at the model's trained end token.
- Keep RL context bounded and rollout sampling seeded and on-policy while using
  a binary-reward advantage that corrects failed samples instead of allowing
  one-answer policy collapse. Numeric reward inputs are validated before work
  begins.
- Avoid Python stdlib `tokenize` shadowing and reject unsupported multiprocess
  plans before side effects.

## [0.13.1-beta.1] - 2026-08-23

### Fixed

- `/login` writes the API key into `~/.config/tuned-tensor/agent/auth.json`.
  Pi's `setRuntimeApiKey` only keeps the key in memory, so the file stayed
  `{}` and the next `tt` session asked for `/login` again.
- Missing-auth chat errors no longer name a leftover provider or tell you to
  open the tt shell (you are already in it). They point at `/login` or
  `/model`.
- Local-runner tests no longer fail when SIGINT and SIGTERM arrive at the
  child in either order while cleanup is still pending.

## [0.13.1-beta.0] - 2026-08-23

### Added

- `/login` asks for a provider, then prompts for that provider's API key
  (input is hidden) and stores it in TT's local agent auth file.
  `/login <provider>` skips the provider prompt.

### Changed

- Interactive `tt` is the first onboarding step. The unconfigured shell banner
  and chat hint point at `/model` instead of requiring `tt agent configure`
  first. `/model` and `/login` show OpenAI and OpenRouter.
  `/model` suggests `openai/gpt-5.6-sol` and OpenRouter DeepSeek V4 Flash.
  Other catalog providers remain available as `/model <id>` or `/login <id>`.
  `/model <provider>` lists that provider's models. `tt agent configure`
  remains the non-interactive path.
- Provider `auth.json` and `models.json` now live under
  `~/.config/tuned-tensor/agent/` (or the XDG equivalent). `tt` no longer
  reads or writes `~/.pi/agent/`. Missing-auth errors tell you to open the
  `tt` shell and run `/login` instead of pointing at environment variables
  or hand-editing that file. Unknown-provider errors point at
  `/login <id>` or `/model <id>`.

### Fixed

- `/login` no longer doubles typed characters on the provider and API key
  prompts (the shell readline was still listening while a nested prompt ran).
- Thread persistence redacts API keys and OAuth tokens stored by `/login`,
  including keys saved later in the same `tt` session.
- `/model <provider>` notes when the catalog is truncated.
- README no longer says local endpoints such as Ollama can be selected
  without a key.

## [0.13.0] - 2026-08-18

First stable local-only `tt`. Hosted account commands stay in the tree but
are unregistered. `tt local …` remains a hidden alias.

### Changed

- Unregistered `tt auth` and `tt publish` again. Modules stay on disk like
  the other hosted commands; the CLI surface is local-only.
- `tt info` reports `status: local` instead of `local-runner-preview`.
- `Qwen/Qwen3.5-2B` is pinned to Hugging Face snapshot
  `15852e8c16360a2fea060d615a32b45270f8a8fc`, matching Nemotron and Muse.
- `tt models get` now verifies the stored artifact (manifest and integrity)
  instead of returning the raw record alone.
- Root `--help` no longer duplicates the Commands list. The command catalog
  lists pipeline, agent, status, and shell, and no longer lists auth/publish.
- Hosted `tt init` next-steps now point at `tt validate` / `tt doctor` /
  `tt run`.
- README install now leads with
  `curl -fsSL https://tunedtensor.com/install.sh | sh`. Direct npm install
  remains documented. Version pins use
  `curl … | TT_VERSION=beta sh` so the variable reaches the installer.

### Fixed

- `tt models activate` fails closed with a clear error when the run has no
  `generalRegression` suite, instead of a missing-file traceback.
- `tt serve active` fails if no adapter is activated, instead of silently
  serving the protected base model.
- Doctor GPU summary uses `nvidia-smi --query-gpu=name,driver_version` so the
  first line is not a timestamp.
- Local table IDs keep the `local-` prefix and shorten the UUID:
  `local-3520da7e`, not `local-35`.
- Node no longer prints a serve URL before Python has loaded the model.
  Python still prints `Serving …` after it is ready. `GET /` matches
  `/health`.
- `uv run` is invoked with `--quiet` to hide environment chatter.
- Adapter extraction uses `tarfile.extractall(..., filter="data")` with a
  TypeError fallback on older Python.

## [0.13.0-beta.1] - 2026-08-18

### Added

- `tt publish` uploads local run evidence (spec snapshot + run report) to the
  Tuned Tensor dashboard without starting managed training.
- Restored `tt auth login|logout|status` so a personal `tt_` API key can be
  stored for publish. Logout clears only the API key and keeps agent selection.

### Changed

- `tt publish` checks auth and payload size before confirmation, rejects
  ambiguous run-id prefixes, schema-validates reports, and confines
  `report_path` reads to the local store or artifact roots.

## [0.13.0-beta.0] - 2026-08-18

### Changed

- The CLI is local-only. `tt runs`, `tt models`, `tt init`, `tt doctor`,
  `tt validate`, `tt run`, and `tt serve` now invoke the local CUDA workflow.
  Hosted commands (`tt auth`, `tt push`, `tt balance`, `tt topup`, `tt cloud`,
  and the rest of the managed API tree) are unregistered, not deleted, so they
  can be restored later.
- `tt local …` remains as a hidden alias for existing scripts.
- Root `--api-key` / `--base-url` flags and the `TT_TARGET` override are gone.
- The interactive shell no longer accepts a `cloud` one-shot prefix.
- The shell banner no longer prints `local · <project> · <spec>`; that
  context remains on `/status` and `/context`.

## [0.12.0-beta.1] - 2026-08-14

### Changed

- The interactive shell now runs the local workflow by default; hosted commands
  run one-shot via `cloud <command>` (or `tt cloud <command>` outside the
  shell). Removed the `/mode`, `/cloud`, and `/local` session slash commands
  added in beta.0.
- `/model` now controls the TT agent model instead of the fine-tuning base
  model: it shows a short suggestion list by default, searches with
  `/model <query>` (closest matches only), and switches with
  `/model <provider>/<model>`.
- `tt agent models` now lists models alphabetically.
- Aligned agent wording with the Tuned Tensor brand across the CLI, docs, and
  the npm package description.

### Internal

- Centralized agent-model read/update logic in an `agent-control` function
  layer shared by the shell and the `tt agent ...` commands.
- The lazy agent client detects selection changes via a config revision counter
  instead of re-reading the config file on every turn.
- Drop Windows from the npm smoke-test matrix; keep Ubuntu and macOS.

## [0.12.0-beta.0] - 2026-08-14

### Added

- Surface the conversational agent's model provider and underlying model in the
  shell banner, `/context`, `/status`, and `tt agent status`.
- Add `/cloud` and `/local` slash aliases to switch workflows in one word
  (aliases for `/mode cloud|local`).

### Changed

- `tt agent status` now reports the resolved provider and model display names
  alongside the configured IDs.

### Internal

- Publish beta prereleases under the `beta` npm dist-tag; stable releases stay
  on `latest`.
- Verify the GitHub release tag matches `package.json` before publishing and
  publish with npm provenance.
- Smoke-test the packed npm artifact across Ubuntu, macOS, and Windows on
  Node.js 22 and 24.

## [0.11.0] - 2026-08-12

### Added

- Before opening the interactive `tt` shell, check npm briefly for a newer
  stable CLI release and print the exact upgrade command when one is available.
  Registry failures and timeouts stay silent and never block launch.

## [0.10.0] - 2026-08-12

### Added

- **Approval-gated local spec scaffolding** — In local mode, the `tt` assistant
  can prepare creation of one new workspace folder containing a canonical,
  semantically validated `tunedtensor.json`. Filesystem mutation remains behind
  explicit `/approve`, requires no cloud authentication, and does not expose
  general shell or filesystem access.

### Security

- **Workspace-confined creation** — Bind prepared actions to the active workspace
  identity, reject absolute, nested, traversal, symlink, existing, and changed
  destinations, and use exclusive no-overwrite writes through stable Linux
  directory handles. Cloud mode remains filesystem-free, while ambiguous write
  outcomes are sealed for manual inspection instead of deleting paths that may
  belong to another writer. Non-Linux approval fails before mutation.

## [0.9.2] - 2026-08-10

### Changed

- **Brand-aligned terminal output** — Table headers, detail labels, status
  colors, markdown code spans, URLs, and the shell banner now use the Tuned
  Tensor violet palette (#8B5CF6 / #A78BFA) instead of cyan/blue. The shell
  banner renders the active workflow mode in the brand accent. No functional
  changes.

## [0.9.0] - 2026-08-09

### Added

- **Laptop-local Pi agent** — Run the interactive agent harness and conversation
  state locally with Pi 0.84.1 while routing inference through the user-selected
  local or remote provider. Reuse Pi provider catalogs, `auth.json`,
  `models.json`, and custom OpenAI-compatible providers. `tt agent status`,
  `models`, and `configure` manage non-secret provider/model/thinking selection
  metadata.
- **Typed Tuned Tensor tools** — Expose bounded, strict read tools for specs,
  runs, diagnostics, reports, estimates, datasets, models, balance, and ledger
  transactions, plus prepare-only spec create/update tools. Run start and
  cancellation stay outside the model tool loop as explicit commands.
- **Local durable conversations** — Persist transcripts and approval state
  under the TT config directory with user-only permissions and atomic writes.

### Changed

- **Local approval execution** — Execute prepared mutations only from local
  `/approve` code with API capability discovery, server-enforced spec versions,
  deterministic action IDs, and at-most-once local
  claims. Post-dispatch uncertainty remains durable as `outcome_unknown`;
  `/reject` remains non-mutating.
- **Hosted thread boundary** — Ordinary `tt` no longer calls AgentCore
  `/agent/*` endpoints. Existing hosted agent threads are not migrated into or
  shown by the local conversation store.

### Security

- **Credential separation** — Keep the Tuned Tensor API token confined to TT
  REST calls, redact it from prompts/tool results/transcripts, never copy it to
  Pi configuration, and never send it to model providers.

## 0.8.1

### Fixed

- **Contained prompt styling** — Keep the active prompt self-contained and
  repaint only submitted questions as tinted rows, preventing blank surfaces
  and prompt colors from leaking into streamed responses.
- **Readable agent responses** — Render streamed Markdown headings, emphasis,
  lists, links, quotes, and code as terminal-native formatting instead of
  exposing raw syntax markers.

## 0.8.0

### Added

- **Live reasoning** — Show model-provided reasoning as subdued italic narration
  while an agent turn is in progress, including reasoning around managed tool
  calls, before rendering the final answer.

### Changed

- **Conversation-first terminal** — Replace the large tensor-grid banner with a
  compact status header and use quieter chrome so prompts and responses carry
  the visual hierarchy.
- **Separated user input** — Render each prompt on a full-row tinted surface with
  safe reset behavior and fallbacks for basic-color, 256-color, truecolor, and
  no-color terminals.

## 0.7.0

### Added

- **Conversational shell** — Send ordinary sentences entered in the
  interactive `tt` shell to the same authenticated Tuned Tensor agent used by
  the web application, with streamed text and managed tool activity rendered
  directly in the terminal.
- **Durable agent conversations** — Start, list, and resume conversations with
  `/new`, `/threads`, and `/resume <id>`. Resumed conversations also restore
  outstanding approval requests.
- **Approval-gated actions** — Review agent-proposed mutations in the terminal
  and explicitly accept or decline them with `/approve` and `/reject`.

### Changed

- **Hybrid input routing** — Preserve direct execution for known cloud and
  local CLI commands while routing other input to the agent. Prefix a command
  with `:` to make command intent explicit.
- **Response cancellation** — Press Ctrl+C during an agent turn to stop the
  streamed response without leaving the interactive shell.

## 0.6.0

### Added

- **Shell `/model` command** — Show the model in play (active local model or
  cloud spec base model) and activate verified local models with
  `/model <id>`.
- **Shell logo banner** — Show the Tuned Tensor tensor-grid mark and the CLI
  version in the shell header.

### Changed

- **Shell styling and hints** — Align the interactive shell with the main
  CLI's output style (✓/✗ marks, bold headings and labels), use the brand
  violet accent for shell chrome, show the active model in the banner, and
  suggest corrections for mistyped session commands. Typing `exit` or `quit`
  leaves the shell.

## 0.5.0

### Added

- **Unified local workflow** — Install the complete `@tuned-tensor/local`
  runtime with the main CLI and expose its init, doctor, validation, training,
  run/model inspection, activation, rollback, prefetch, verification, and
  serving commands under `tt local`.
- **Terminal shell** — Running `tt` in a TTY now opens a scrollback-friendly
  cloud/local command shell with mode switching, context and status views,
  completion, and session navigation commands.
- **Target-specific spec projection** — Keep a shared `tunedtensor.json`
  source while sending only supported fields to the hosted API or strict local
  runner.

### Changed

- **Runtime requirement** — Require Node.js 22 or newer so the unified package
  can run the locked local training workflow.
- **License** — Align the unified CLI with TT Local under Apache License 2.0.
- **Default scaffold** — Generate two distinct examples and omit an empty
  `eval_cases` field so a new spec can be validated by either target.

### Security

- **Credential handling** — Mask interactive API-key entry, fail instead of
  prompting in non-TTY environments, and enforce user-only permissions on the
  stored cloud configuration.

## 0.4.24

### Added

- **`tt runs list --summary`** — Request compact run-list responses for agents and scripts without detailed evaluation or event payloads. Works for both account-wide and `--spec` run lists, including raw JSON output.

## 0.4.23

### Changed

- **CLI positioning** — Clarify that `tt` is the client for the optional managed Tuned Tensor service, point local CUDA and DGX Spark users to `tt-local`, and make `tt runs report` the final step in the README quickstart.

## 0.4.22

### Added

- **`tt runs report`** — Fetch sanitized run reports through the Tuned Tensor API and show side-by-side Expected, Base, and Tuned outputs for top regressions. The command also supports `--mode failures`, `--split primary|test|all`, `--limit`, and `--json` so users can inspect failed cases without cloud server access.

## 0.4.21

### Added

- **`tt models serve` multimodal inputs** — Preserve OpenAI-style image content parts, load image data URIs/URLs/local paths with Pillow, and route requests with images through the model processor so local reference serving can exercise vision-language artifacts such as Qwen3-VL.

### Changed

- **`tt models setup-runtime`** — Install and check Pillow alongside torch/transformers so the managed local runtime is ready for image inputs.
- **`tt datasets upload --format document_ocr_jsonl`** — Validate OCR asset metadata locally before upload, including image MIME/data URI shape, page numbers, non-empty OCR outputs, and invisible control characters in OCR prompts/outputs.

## 0.4.20

### Added

- **`tt label`** — Teacher-label real, unlabeled data into training datasets. `tt label upload` sends a JSONL (`{"input": ...}` per line) or CSV file (`--input-column` picks the text column; up to 50,000 rows / 50 MB) and starts a managed cloud labeling workflow that drafts an output per row with a teacher model under the behaviour spec's system prompt — no need to stay connected. `tt label watch` re-attaches to progress; `tt label rows` / `accept` / `reject` / `edit` review the teacher's drafts by row index; `tt label promote` turns accepted+edited rows into a validated dataset ready for `tt runs start --dataset`; `tt label list` / `status` / `cancel` manage jobs. Labeling reserves credits up front and settles against actual teacher token usage.

## 0.4.19

### Added

- **`tt runs estimate`** — Preview estimated training tokens, cost, and rough wall-clock duration before starting a run. The command accepts the same run-configuration flags as `tt runs start` and calls the preflight estimate API.

## 0.4.18

### Added

- **`tt models export`** — Export a fine-tuned model to GGUF and optionally package it for Ollama. Wraps llama.cpp's `convert_hf_to_gguf.py` + `llama-quantize` to turn the download → convert → quantize → Modelfile → `ollama create` flow into one command. Convert-native outtypes (`f16`/`f32`/`bf16`/`q8_0`/`tq*`) use a single conversion step; K-quants/IQ-quants (e.g. `q4_k_m`, `q5_k_m`, `q6_k`) convert to an f16 intermediate and then quantize. `--ollama` writes a Modelfile (`FROM ./model.gguf` plus the behaviour spec's system prompt as `SYSTEM`) and runs `ollama create tt-<slug>`; `--ollama-name` and `--no-ollama-create` override the tag/creation. `--print-command` shows the full plan without executing, and llama.cpp tooling is located via `--llama-cpp`/`--convert-script`/`--quantize-bin` or `LLAMA_CPP_DIR`.
- **`tt runs start --max-output-tokens` / `--eval-reserved-output-tokens`** — Pass runner eval output-budget controls for long-response tasks.

## 0.4.17

### Added

- **`tt runs start --long-examples` / `--max-seq-length`** — Pass long-example handling and training sequence length controls through to dataset-backed runs.

## 0.4.16

### Added

- **`tt runs start --parent-model`** — Continue fine-tuning from a completed Tuned Tensor model artifact instead of starting again from the original base model.

## 0.4.15

### Added

- **`tt runs get` / `tt runs diagnose`** — Show eval output diagnostics when the API provides them, including JSON validity, schema-key match, non-JSON prefix, visible reasoning prefix, average output length, and plain-language evaluation insights.
- **`tt models serve --managed`** — Run a lightweight local lifecycle wrapper in front of the reference server. Managed serving starts the model on demand, serializes generation requests, stops the model after an idle timeout, restarts after a request threshold or health failure, and logs JSONL request metrics including schema validity and gate-field results.

## 0.4.14

### Added

- **`tt models serve --json-schema`** — Enforce a default JSON Schema for local chat completions, validate model output, retry malformed JSON with `--json-repair-attempts`, and return HTTP 422 instead of a successful response when the model cannot satisfy the JSON contract.

## 0.4.13

### Changed

- **`tt runs diagnose`** — Show the live training phase and token accuracy returned by the diagnostics API, alongside epoch progress, loss, pace, ETA, and latest update time.

## 0.4.12

### Added

- **`tt models download`** — Show an interactive progress bar with transfer rate and ETA for model artifact downloads.
- **`tt models setup-runtime`** — Install an isolated local Python runtime for reference model serving.
- **`tt models serve`** — Serve fine-tuned model IDs, extracted model directories, or `.tar.gz` artifacts through a local OpenAI-compatible chat completions API. The server auto-applies the behaviour spec prompt from `tunedtensor.json` by default and supports `--device auto|cpu|cuda|mps`.

## 0.4.11

### Added

- **`tt runs diagnose`** — Show live run diagnostics from the Tuned Tensor API, including epoch progress, loss, pace, ETA, latest update time, and plain-language insights.

### Changed

- **Model details** — Label hosted model identifiers without exposing backend storage/provider names in normal CLI output.

## 0.4.10

### Added

- **Dataset upload validation** — `tt datasets upload` now rejects invisible control characters before upload, with tests covering malformed JSONL rows that previously reached the API.

### Fixed

- **`tt balance`** — Show a single `Credits` value instead of exposing available, reserved, and total balance accounting. Low-balance warnings now use total `balance_cents`.

### Docs

- Simplify README billing copy to match the single credit-balance CLI output.

## 0.4.9

### Added

- **`tt models base`** — List the supported base models accepted by local CLI spec validation, with `--json` support for scripts.

## 0.4.8

### Added

- **`tt models download`** — Download locally stored SageMaker model artifacts through the API when a model has a downloadable S3 artifact.
- **Run eval caps** — `tt runs start` now accepts `--max-eval-examples` and `--max-test-eval-examples` for small smoke tests and cost-controlled runs.

### Changed

- `tt datasets upload` now uses the signed upload URL flow: request an upload URL, PUT the JSONL file directly to S3, then finalize the dataset with the API.
- `tt eval` now validates the local `tunedtensor.json` only. It no longer requires `--model`, calls the Playground API, or runs response assertions.

## 0.4.7

### Fixed

- **Dataset format validation** — `tt datasets upload` validates JSONL locally before upload. Each line must be `{"input": "...", "output": "..."}` for the supervised format the API expects, with a short preview of the first bad row on failure.

- **Dataset ID prefixes** — `tt runs start --dataset`, `tt datasets get`, and `tt datasets delete` now resolve unambiguous dataset ID prefixes before calling the API. This matches the shortened IDs shown by `tt datasets list` while still sending the full UUID required by the API.

### Security

- **Dependencies** — Updated `package-lock.json` to clear `npm audit` findings on transitive packages.

## 0.4.6

### Added

- **`tt runs start --dataset`** — Start a run from an uploaded dataset instead of inline spec examples. Optional `--train-ratio`, `--validation-ratio`, and `--test-ratio` flags send explicit dataset split ratios.

### Fixed

- **Spec base models** — Align CLI defaults and validation with the Tuned Tensor API enum. Unsupported models now fail locally instead of bubbling up as generic API errors.

### Docs

- **Billing guide** — Remove stale signup-bonus wording. The README now says new accounts start at a zero balance and should top up before starting fine-tuning runs.

## 0.4.5

### Added

- **`tt runs start --no-llm-judge`** — Start a run without Bedrock LLM judging. The CLI now sends `use_llm_judge = false` in the request body so the API honors the opt-out.

### Fixed

- **`tt balance`** — Handle the current zero-bonus billing API response by no longer expecting signup-bonus fields. Zero-balance accounts now display cleanly without stale bonus messaging.

## 0.4.4

### Fixed

- **Spec & run ID prefixes** — `tt specs get/update/delete`, `tt runs start`, `tt runs list --spec`, `tt runs get/cancel/watch` now resolve 8+ char ID prefixes client-side via the list endpoint. Previously the truncated IDs shown in `tt specs list` and `tt runs list` produced opaque `[404] Behaviour spec not found` because the API only accepts full UUIDs.
- Help text for ID arguments now correctly says "(full UUID or 8+ char prefix)" instead of just "(full or prefix)".
- Ambiguous prefixes now error with the matching IDs and names so you can disambiguate. Prefixes shorter than 4 chars are rejected up front.

## 0.4.3

### Fixed

- **`tt specs create --file`** — Validate the file body before sending. Detects run-input payloads (with `spec_snapshot` and friends), missing `name`, and warns on unknown top-level keys. Common cause of opaque `[500] An unexpected error occurred` from the API on `tt specs create`.
- **`--json`** — Errors now respect `--json` and emit `{"error":{"status","code","message"}}` on stdout instead of a colored text message on stderr, so failures can be parsed by tooling.

## 0.4.2

### Changed

- **`tt runs get`** — Show the current run stage, progress percentage, and latest status message returned by the Tuned Tensor API.
- **`tt runs watch`** — Poll and display long-running run progress so users can follow AWS runner stage transitions from the terminal.

## 0.4.1

### Fixed

- **`tt balance`** — Show available credits and credits on hold from the reservation-aware billing API. Low-balance warnings now use spendable `available_cents` instead of total `balance_cents`.

### Docs

- Explain that active runs can reserve credits, so a positive total balance may still produce `402 insufficient_credits` when available credits are too low.

## 0.4.0

### Added

- **`tt balance`** — Show current credit balance, signup bonus status, and recent transactions. Supports `--limit <n>` and `--json`.
- **`tt topup`** — Add prepaid credits via Stripe Checkout. Use `--amount <usd>` for a specific amount (presets: $10, $25, $50, $100; min $5, max $10,000). Opens the checkout URL in your browser by default; use `--no-open` to just print it.

### Removed

- **`tt usage`** — Replaced by `tt balance`. The platform now uses prepaid credits instead of monthly run quotas.

### Changed

- New users automatically receive $5 in free credits on signup. Fine-tuning runs are charged based on `epochs × training_tokens × model_rate`. Inference, evals, and dataset operations remain free.

## 0.3.0

### Changed

- Simplified and shortened `README.md` for faster onboarding and easier scanning.
- Added a concrete `eval_cases` example to show assertion-based eval patterns.

## 0.2.0

### Added

- **`tt init`** — Scaffold a local `tunedtensor.json` behaviour spec file in your project directory. Supports `--name`, `--model`, and `--file` options.
- **`tt eval --model <id>`** — Evaluate a model against a behaviour spec. Calls the model via the Tuned Tensor Playground API and runs rule-based assertions against real responses. Works with both base and fine-tuned models.
- **`tt push`** — Push a local spec to the Tuned Tensor API. Creates on first push, updates on subsequent pushes, and writes the remote ID back to the spec file.
- **`eval_cases`** field in spec files for targeted test cases with assertion rules (`contains`, `not-contains`, `matches`, `max-length`, `min-length`, `is-json`).
- Natural-language constraint parsing for "Never X" and "Always X" patterns, with warnings for unrecognised patterns.

## 0.1.1

Initial release.
