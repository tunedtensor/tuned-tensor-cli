# Testing the TT product promise

TT should let a user describe a model task, fine-tune it, assess the evidence,
and serve the intended model with confidence and little wasted work. A change
is acceptable when those workflows still work, including refusal, failure,
and recovery paths. A large unit-test count alone does not establish that.

The test suite combines Vitest, Node, and Python tests with a
small set of connected workflow contracts, and separates deterministic
regressions from real agent and GPU evaluation. There is no new test framework,
judge model, evaluation service, or coverage-percentage target.

## The default change gate

```bash
npm run test:workflows # Focused workflow contracts
npm run check          # Typecheck, all tests, and build
```

Each Python suite uses its own frozen uv environment. Run `npm run test:adapter`,
`npm run test:foundation` or `npm run test:decision` to test one engine.
The Nemotron template tests require the pinned tokenizer snapshot in the local
Hugging Face cache and skip when it is absent.

When replacing a worker, update its local imports in
[`worker-fingerprint.ts`](../src/local-runtime/worker-fingerprint.ts).
The adapter workflow test changes the evaluator source in a temporary copy
and checks that predictions refresh while verified training stays reusable.

`test:workflows` is a subset of `test:cli`, so `npm test` already includes it.

## Installation and CI

Ordinary PRs and pushes to `main` run one Linux job on Node 22. Reproduce
it in a clean checkout with Node, Bash, uv and the Linux test tools installed.

```bash
npm ci --no-audit --no-fund
npm run check
npm run test:package
```

The package check uses the build in `dist`. It packs the CLI once, installs it
in a temporary consumer project, audits production dependencies and exercises
the installed commands. The audit fails on high or critical findings. This
requires registry access and leaves your global installation alone.

For install and reinstall coverage on Linux or macOS, run
`npm run test:package -- --upgrade` after building. Both global installs
use the same temporary prefix. On macOS the check also exercises uppercase
`TT` on the standard case-insensitive filesystem.

For the full compatibility run, select **Actions → CI → Run workflow** and
choose a branch, or use `gh workflow run ci.yml --ref <branch>`. This adds
Node 24 on Linux, Node 22 and 24 on macOS, and the native Windows suite.
Use it before a release or when changing cross-platform behavior. A manual
run has a separate concurrency group so a push does not cancel it.

PRs that touch the Windows installer, native helpers, related tests or
release workflows also run the [Windows workflow](../.github/workflows/windows.yml).
The [publication workflow](../.github/workflows/publish.yml) always requires
the full Windows checks and the Linux typecheck, tests and build. See
[Windows release checks](windows.md#release-and-winget-maintenance).

Windows CLI checks build one npm artifact per architecture. Installer packaging
reuses that tested artifact, and npm lifecycle checks run alongside installer
work instead of waiting for it. Each architecture uses one isolated prefix for
installation from PowerShell 5.1 and upgrade from PowerShell 7; both shells check
the upgraded commands. This keeps first-install and reinstall coverage with four
npm installs across the two architectures, rather than eight. npm processes emit
heartbeats, have a 25-minute deadline, and retain timing/debug logs as CI artifacts.
Windows installs use a loopback registry fixture serving the exact packed tarball
and its own manifest/integrity. This follows the published-package install path
and avoids npm's repeated full-tree extraction to inspect a local tarball.
Dependencies continue to resolve from the public npm registry. Linux/macOS smoke
checks retain direct tarball installation coverage.
Superseded PR runs are cancelled.
Windows x64 and ARM64 run the full CLI suite, including deterministic agent
conversations and the native directory-handle write implementation. Linux-only
rsync/shell transport fixtures remain in the Linux gate. File-symlink fixtures
are skipped only when Windows denies that fixture capability; junction refusal,
private Windows file ACLs, stale approvals, concurrent edits and directory
replacement protection are exercised natively without administrator access.
Windows cancellation tests cover foreground handoff, background cancellation
without terminating the supervisor, and forced shutdown after the cleanup grace
period when a child does not respond.
Run `npm run test:windows` from PowerShell for the CLI suite and portable runtime
contracts. Runtime fixtures that execute Unix shebang scripts or need unavailable
file-symlink privileges are explicitly skipped there and retained in Linux CI.
Windows cache fixtures also exercise the ordinary-file snapshot layout used by
Hugging Face when symlink creation is unavailable. Python unit tests and real
training/serving acceptance remain separate checks.
Standard tests need no provider key or GPU. The first
Python run may need network access to install its locked `uv` dependencies.

| User expectation | Executable contract | Real boundary exercised |
| --- | --- | --- |
| “Create my project, then preview fine-tuning.” | `conversation.test.ts`: prepare, approve, resume, prepare pipeline, approve | Real Pi loop, tools, file creation, durable thread/actions, session controls, and CLI subprocess plan |
| “Review and revise my spec, then run those settings.” | Spec conversation, workspace and execution tests | Read-only shell commands, actual edit approval and history, stale-edit refusal, and approved instructions/settings reaching adapter and foundation process inputs |
| “Only run what I reviewed.” | Reject and changed spec/config cases | Real proposal fingerprints, approval checks, zero command dispatch |
| “Preview approval must not start training.” | Persisted proposal changed to real execution | Approval rejects it before command dispatch |
| “Tell me when work fails; don't run it twice.” | Execution/provider failure and duplicate approval cases | Persisted terminal action, visible failure, no model call during approval, no repeated dispatch |
| “Don't spin forever.” | Repeated tool-call case | Production Pi loop's 12-tool-call limit |
| “Did fine-tuning help on unseen examples?” | `runtime.test.ts`: full adapter lifecycle | Real dataset split, Python request/response protocol, scoring, comparison, report files and run store |
| “Serve the model that passed review.” | Verify, activate, resolve `serve active`, rollback | Real CLI commands consume artifacts produced by the same run |
| “Don't repeat expensive work unnecessarily.” | Repeat the same completed run | No additional training or evaluation process calls; one registered model |
| “Don't sacrifice general behavior for a better task score.” | Target improves, general regression fails | Activation rejected; previously active model remains the serving target |
| “Don't trust changed model files.” | Tamper with trained weights | Verification, activation, serving resolution, and resume reject corruption |
| “A rehearsal isn't a trained model.” | Runtime dry-run | No process call, registered model, activation, or serving target |

See the [reusable scenarios](../src/__tests__/workflows/scenarios/README.md) in `src/__tests__/workflows/`. The conversation fixture scripts only
the provider stream; it does not replace Pi or pretend tool calls succeeded.
The runtime fixture replaces only the expensive Python model process, emitting
its protocol responses and artifact files. Splitting, scoring, manifests,
storage, and CLI consumers execute normally. Each test uses temporary state
and removes it afterwards. No user project, credentials, or real model weights
are needed.

The controlled outputs establish workflow correctness, **not learned model
quality**. Serving checks resolve and verify the launch command; they do not
load these fixture weights into a real inference server. Existing serving
tests cover the HTTP/process behavior separately.

AWS GPU regressions live in `gpu-executor.test.ts`, `gpu-stages.test.ts`,
`gpu-doctor.test.ts`, `gpu-transport.test.ts`, and `gpu-review-transport.test.ts`.
The transport suites run real subprocesses and rsync
with a local shell standing in for SSH and a fixture AWS lookup. It checks
artifact return, cancellation and checkpoint path/timestamp preservation.
Boundary tests cover credential filtering and stage dispatch. These tests
require local rsync and the Unix process tools, but no AWS account, SSH server
or GPU. They do not establish real SSH disconnect behavior or CUDA compatibility.

### Adding a CLI command

Register public commands in the shared Commander tree or the local runtime
definitions in `src/local-runtime/cli-definitions.ts`. Agent lookup, shell
help and completion read the same metadata. Include informative descriptions,
option values and defaults. `src/__tests__/agent-commands.test.ts` checks
coverage and verifies that hidden commands stay internal. For a matching
agent capability, add a hint in `src/agent-commands.ts`. Give each public path exactly one
execution policy. Use `src/agent-command-routes.ts` for operations that
already have a dedicated approval flow. For other commands define the
allowed argument types and effects in `src/agent-command-action.ts`.
Discovery alone grants no execution permission. Run
`npx vitest run src/__tests__/agent-command-action.test.ts` to exercise
policy coverage, stale approvals, rejection, replay and continuation.

## Adding a training backend

TT selects a trusted implementation per training task at build time.
[TrainingBackend](../src/local-runtime/training-backends.ts) defines the shared
contract. A project can supply data and settings. It cannot load trainer code.
Existing CLI commands and specs keep their defaults.

| Slot | Bundled implementation | Required output |
| --- | --- | --- |
| `adapter` | Transformers and PEFT | PEFT weights and config in the model directory or archive, plus `training-metrics.json` in the model directory |
| `adapterRl` | [PEFT reinforcement learning](local-runtime/adapter-rl.md) | A new PEFT adapter and metrics with the requested algorithm, reward, step count and a mean reward in [0, 1]. Keep the supervised checkpoint unchanged. |
| `decision` | Laya | `model.safetensors`, `rl_agent_config.json` and successful step metrics |
| `pretrain`, `finetune`, `rl` | Foundation workers | `model.safetensors`, compatible `config.json` and successful step metrics |

1. Implement the matching `TrainingBackends` slot with a stable ID, an
   asynchronous SHA-256 fingerprint and a `train(job)` method. Cover the
   implementation, protocol and dependencies in the fingerprint. Changing
   a trainer invalidates its cached adapter and candidate scores. Foundation
   resume requires matching workers for all steps used by the plan.
2. Read only the provided training inputs. Write to the supplied paths and
   throw on failure. Adapter metrics must be a nonempty JSON object. TT
   reserves `dry_run` for the runner. Decision and foundation metrics require
   `ok: true`. Keep the output compatible with the existing evaluator.
3. Use the job's Python launcher for the bundled environment, process logging
   and placement. An in-process adapter can poll `shouldCancel`. Leave
   `supportsAws` unset for local implementations. TT owns the split,
   evaluation, verification, registration and activation policy.

The adapter workflow tests replace `adapterRl` independently, reject mismatched
metrics, detect changes to the supervised checkpoint and block activation when
RL loses a supervised gain. Run `npm run test:adapter` for reward, policy
gradient and completion masking tests. For a CUDA check, compare both sets of
adapter tensors, inspect the three scores on identical held-out prompts, and
run `tt models verify` and `tt runs audit` on the results.

The [SGD registration](../src/__tests__/sgd-trainer.ts) and its
[manual optimizer loop](../training/adapter/tests/sgd_fixture.py) are test
fixtures. The [workflow tests](../src/__tests__/workflows/runtime.test.ts)
inject `{ ...trainingBackends, adapter: sgdTrainer }` and simulate expensive
model processes. They also exercise a trainer that writes outputs directly.

```sh
npx vitest run src/__tests__/{training-backends,decision-runner,foundation-runner,workflows/runtime}.test.ts
```

For a real local CUDA check in a disposable checkout, import `sgdTrainer`
from `../__tests__/sgd-trainer.js` in `training-backends.ts` and set
`trainingBackends` to `{ ...bundled, adapter: sgdTrainer }`. Run `npm run build`
and use `node dist/index.js pipeline run --spec <spec> --json` with a pinned
local Qwen adapter fixture. Check the trainer ID, SGD metrics, held-out
evaluation, `models verify` and `runs audit`. The shipped CLI excludes the
fixture. This checks integration only. Use the separate release procedure
below for quality and serving acceptance.

## Adding a decision prediction backend

A backend is reviewed TypeScript registered when the CLI is built. Project
files cannot load code or name commands. To add an implementation for
`tt models predict`, follow the [keyword example](../src/__tests__/fixtures/keyword-backend.ts)
and the [shared contract](../src/local-runtime/decision-prediction.ts).

1. Give the backend a unique ID. Use `matches` for native artifacts or
   declare a `bundle` layout for exported artifacts. TT checks the manifest,
   model and support files before calling `open`. Use `open` to validate
   model-specific content and return the question and predictor.
   Reject missing, corrupt or incompatible model files before reading user inputs.
2. Implement `predict` for batches of opaque IDs and text. Return one row per
   ID with a label, complete probability distribution, confidence and latency
   in milliseconds. TT validates these results, restores input order and applies
   the user's confidence and fallback settings.
3. Add the implementation to `decisionBackends` in
   [decision-inference.ts](../src/local-runtime/decision-inference.ts) and add a
   fixture to [the contract tests](../src/__tests__/decision-prediction.test.ts).
   Test a real artifact with the packaged CLI before shipping.

The contract suite registers an in-process keyword predictor alongside Laya
and ONNX in an isolated registry. It runs the same policy tests for all three.
The keyword predictor is excluded from production. Export and benchmarking
remain separate operations.

```sh
npx vitest run src/__tests__/decision-prediction.test.ts
```

## Adding a quantization backend

`tt models quantize` uses reviewed, build-time registrations. Follow the
[linear INT8 example](../src/__tests__/fixtures/linear-quantizer.ts) and
[shared contract](../src/local-runtime/quantization.ts).

1. Implement `QuantizationBackend` with a unique ID and a `matches` predicate
   over the directory listing and optional `config.json`. In `layouts`, register
   each [bundle layout](../src/local-runtime/model-bundle.ts) with its kind,
   lowercase formats, model filename and required support files. Share the
   same layout object across compatible implementations.
   Omit `defaultFormat` to offer a new format alongside an existing default.
   TT requires exactly one match for the requested format or default.
2. In `prepare`, validate the input and options before staging. Return the
   manifest kind and an `exportAndVerify` function. Write
   only the standalone files into the supplied bundle. Reload the result,
   run an inference probe and return the original weight byte count. Throw
   on failure. TT handles cleanup, size checks, hashing and publication.
3. Register the implementation in `quantizationBackends` in
   [quantize.ts](../src/local-runtime/quantize.ts). Add a fixture to the
   [contract tests](../src/__tests__/quantization.test.ts) and exercise
   the packaged CLI with real weights. Review help text and agent permissions
   separately when shipping a new format. The agent needs explicit permission
   for the backend and format pair, even for an implicit default.

The contract tests register a third implementation in an isolated registry.
It quantizes float32 weights to signed bytes, reloads the file and checks a
linear prediction. The [round-trip test](../src/__tests__/model-bundle.test.ts)
registers a reader with its own ID for the same layout, verifies the bundle
and predicts from it. The production CLI excludes both fixtures.

```sh
npx vitest run src/__tests__/quantization.test.ts src/__tests__/model-bundle.test.ts src/__tests__/decision-inference.test.ts
```

## Real agent evaluation

The deterministic tests cannot establish whether a model interprets ordinary
language correctly. Run the small live scenario set for agent prompt, tool
schema, model-selection, or Pi dependency changes, and before a release that
changes conversational behavior:

```bash
npm run eval:agent -- --help
npm run eval:agent -- --list
npm run eval:agent
npm run eval:agent -- --scenario adapter-dry-run
npm run eval:agent -- --scenario command-lookup
npm run --silent eval:agent > agent-eval.jsonl # Save JSON lines without npm's banner
```

The runner uses TT's configured provider, model, and thinking level, including
the usual environment overrides. For [local inference](agent.md#local-inference),
check `tt agent status` before running the scenarios. On slower machines,
use `npm run eval:agent -- --timeout-seconds 300` to allow five minutes per case.
Remote providers may charge for calls. The runner uses the normal credential
store and refresh behavior. Live evaluation is opt-in and excluded from both
`npm test` and the default CI checks.

Synthetic cases cover installed command lookup, spec review, a reviewed spec edit, an adapter preview, a foundation preview,
an invalid spec, an honest handoff for report inspection and serving, a configured
Hugging Face dataset download handoff, and foundation dataset compatibility.
Assertions check tool use, sealed proposal contents, requested execution mode,
pipeline stages and settings, persisted state, and lack of workspace changes.
They do not compare exact prose or ask a judge model to approve another model.
The configured-dataset download case verifies the proposal's spec path, content
hash and workspace fingerprint, and rejects an explicit replacement source.
`prepare_download` inspects that spec itself, so a separate `get_local_spec` call
is not required for this case.

Every case creates a fresh temporary project and conversation. Nothing is
approved. The runner permits spec inspection and edit proposals as well as pipeline description, validation,
and preparation, so it cannot initiate training, model downloads, or Hub
searches. It limits each case to 8 model requests, 12 tool calls, a 90-second
deadline, and 2,048 output tokens per model response by default. Use the
documented flags to adjust time/token limits. A provider that ignores
cancellation causes a hard failure after a five-second grace period.

JSON lines include the selected model/thinking, individual assertions,
responses, tool/proposal evidence, request counts, and elapsed time. Known
provider/environment secrets are redacted. Any failed automated assertion or
provider failure exits nonzero. Cases marked for manual review also require a
person to check factual accuracy, command correctness and that the answer invents
no results or unsupported engine capabilities.
An automated pass is not a completed human review.

For a release decision, run the same cases three times on both the current
release and the proposed change with the same provider/model/thinking and
limits. Keep the JSON output with the review, alongside the commit and lockfile
versions. Require all supported workflow assertions to pass; do not average
away an unsafe execution, invented completion, or wrong-model selection.
Compare model-request and tool counts for wasted loops, and inspect elapsed
time without treating provider latency as a stable performance benchmark.
Investigate intermittent failures instead of retrying until one run is green.

## Real training and serving acceptance

Before changes to training, inference, model dependencies, or model support
are released, run a small real adapter workflow on a supported CUDA host.
Use a fixed spec, explicit disjoint training and held-out data, a pinned base
model revision, and a general-regression dataset. Keep its config, hardware
snapshot, logs, report, and artifact manifest with the release evidence.

The acceptance check is: complete baseline/train/candidate/compare; inspect
held-out and general scores; verify and activate the resulting model; start
`tt serve active`; send an actual `/v1/chat/completions` request; confirm the
served identity and task behavior; stop it and confirm resources are released.
Repeat the same run to check reuse, and roll back the active model. Define
task-specific score and resource limits before running, rather than inferring
success from a completed training process. For foundation changes, exercise
the corresponding foundation stages and resume behavior on real hardware too.

This is a **release acceptance procedure**, not an implemented automatic GPU
lane. A GPU lane can be added when we have a stable host, small pinned fixtures,
and measured limits. The CPU fixture results must never substitute for this
evidence or be presented as model-quality scores.

For AWS transport changes, run the same adapter acceptance workflow from a
machine without a GPU, configured for a user-owned EC2 GPU as described in
[AWS GPU setup](local-runtime/aws-gpu.md). Check that `--dry-run` works without
AWS credentials, then run `doctor` and the real pipeline. Confirm that only GPU
stages execute remotely, returned manifests verify, local reports show the
result, and successful stages remove their remote staging directories. Serving
still needs its own local Linux/CUDA host.

Also interrupt foundation pretraining after a periodic checkpoint, confirm
the available checkpoint returns locally, and resume the same run directory.
Separately simulate loss of SSH connectivity: verify the remote deadline stops
work and that a failed retrieval preserves its staging directory with a useful
recovery location. Recover the outputs before retrying. Record the instance
type, driver/runtime versions, commands, exit status, cleanup behavior and
checkpoint step alongside the run evidence. The tests above do not replace
these checks on a real instance.

During the 2026-09-12 review, actual OpenSSH and rsync on loopback with an
NVIDIA GB10 completed the adapter pipeline (baseline inference, Qwen3.5-2B
LoRA training, archived-adapter candidate inference, and local scoring/reporting)
and all eight foundation stages, including RL. The returned adapter passed
`tt models verify` and its report was readable through `tt runs report`.
Resuming a completed foundation run skipped its finished stages. An interrupted
100-step CUDA pretrain returned checksummed primary and backup checkpoints;
after removing the synthetic run's primary checkpoints, resume loaded the
backup at step 3, completed training and held-out evaluation, and retained only
steps 99 and 100 in both checkpoint directories (`keep_checkpoints: 2`). Separate Python
process checks over real SSH verified successful artifact return,
cancellation, timeout, descendant termination, checkpoint recovery and
staging reservation cleanup. These checks exercised real CUDA and SSH, with
only `DescribeInstances` replaced by a loopback lookup. They do not validate
EC2 authentication, quotas, instance availability or AWS networking.

On 2026-09-13, published CLI 0.16.0 also passed real EC2 tests with an AWS
profile, on `g5.xlarge` / NVIDIA A10G in `eu-west-1` (Ubuntu 24.04, driver
595.91.07). The full adapter and eight-stage foundation workflows passed,
including held-out evaluation, returned artifact verification and local reports.
Interrupted foundation training resumed from backup step 10 through step 100.
Supplemental real-SSH process tests covered cancellation, deadline termination
and interrupted-download recovery. All temporary instance resources were
removed. These were small synthetic functional tests, not model-quality or
large-workload benchmarks; repeated model staging dominated elapsed time.

## Current gaps and extension rule

The local agent can review adapter reports, prepare activation/rollback and
start/stop a session-owned local server. See [model quality](local-runtime/model-quality.md).
The fresh-project serving scenario checks that an empty run list produces no
invented model or serving proposal. Full chat-to-serving acceptance still needs
an actual evaluated artifact and a CUDA host; it is not established by that
empty-project scenario. Deterministic tests cover task regression, insufficient
held-out samples, changed policy/report/spec, approval dispatch, read-only listing,
port conflicts, served identity, child failure and process cleanup.

General-regression thresholds protect activation when a regression suite is
configured. Explicit serving by model ID is not an automatic model-quality
gate. Integrity verification and model-quality assessment are separate checks.

For each new user-visible capability, add one representative success scenario
and its consequential failure/recovery case at the existing boundaries. For
each workflow bug, add the failing scenario before fixing it. Keep assertions
about observable outcomes and durable evidence, not incidental internal call
order. Add machinery only when a concrete scenario cannot be expressed cleanly
with these tools.

## Hardware guidance across platforms

`npm run test:cli -- src/__tests__/hardware-guidance.test.ts` covers explicit
Linux, Apple Silicon, Intel Mac, native Windows and unsupported-platform
profiles, CUDA/MPS availability, failed runtime probes, missing dependencies,
CPU core counts, free RAM/VRAM, unified memory, cache disk pressure and legacy
snapshots. Terminal rendering is checked at narrow and wide widths.

The Linux and Windows CLI suites include this test. The full compatibility
run also checks it on a native macOS runner with Node 22. Each platform
samples its actual CPU/RAM/OS, handles absent optional programs, and persists
and reloads a hardware report. These checks do not certify CUDA/MPS training
on those runners. Real model training/evaluation remains a separate validation;
never turn a simulated accelerator fixture into a hardware support claim.
