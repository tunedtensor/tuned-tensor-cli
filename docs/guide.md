# Tuned Tensor guide

[Install TT](install.md) · [First LoRA run](#quick-start) · [Laptop training](#train-a-decision-model-on-your-laptop) · [Commands](#everyday-commands) · [Development](#development)

## What can you train?

| Engine | What it does | Runs on |
| --- | --- | --- |
| **Adapter** (default) | LoRA fine-tuning of an open chat model, such as `Qwen/Qwen3.5-2B`, with optional [reinforcement learning](local-runtime/adapter-rl.md) or [refusal-direction abliteration](local-runtime/abliteration.md) | NVIDIA CUDA, local or AWS for supervised training. RL and abliteration require local CUDA |
| **Decision** | A small classifier-style model that picks a label, answers yes/no or gives a score, with a probability per label | CPU, Apple MPS or CUDA |
| **Foundation** | A small GPT and tokenizer trained from scratch, for learning and experiments | NVIDIA CUDA, local or AWS |
| **[Compression](local-runtime/compression.md)** (experimental) | Compare model accuracy before and after 4-bit quantization and optional knowledge distillation | Local NVIDIA CUDA with BF16 support |

See [hardware and platform support](hardware.md) for what each platform can run.

## Quick start

This example needs a [supported NVIDIA GPU](hardware.md) and [uv](https://docs.astral.sh/uv/) for training. You can preview the pipeline without a GPU.

**1. Create a spec** in a new folder:

```bash
mkdir support-triage && cd support-triage
tt init --name "Support triage" --model Qwen/Qwen3.5-2B
```

**2. Describe the behavior.** Open `tunedtensor.json` and replace the
placeholder prompt and examples with your own (at least two):

```json
{
  "name": "Support triage",
  "base_model": "Qwen/Qwen3.5-2B",
  "system_prompt": "Classify the customer's message. Reply with one label.",
  "guidelines": ["Reply with billing, bug or other."],
  "examples": [
    { "input": "I was charged twice this month.", "output": "billing" },
    { "input": "The app crashes when I upload a photo.", "output": "bug" }
  ]
}
```

**3. Check your setup and preview the run.** The dry run needs no GPU:

```bash
tt validate tunedtensor.json
tt doctor tunedtensor.json
tt pipeline run --spec tunedtensor.json --dry-run
```

**4. Train and see the results:**

```bash
tt pipeline run --spec tunedtensor.json
tt runs list
tt runs report <run-id>
```

## Export a smaller model

After reviewing a run, ask the agent to quantize it or run
`tt models quantize <directory> --output compact`. For a decision run, add
`--check-holdout` to compare the exported INT8 model with the original,
then use `tt models predict compact --input messages.jsonl --fields text`.
Use `tt models verify compact` to check the exported files after copying them.
LoRA and full text model exports use llama.cpp. See [quantization and
deployment](local-runtime/quantization.md) for setup and application examples.

## Examples

### Chat with the agent

Start a [local model endpoint](agent.md#local-inference) and configure
its model ID. You can also use your own remote provider.

```bash
tt                       # open the conversational terminal
› Add five more billing examples to my spec
› Dry-run the pipeline
```

The agent can look up the commands and flags in your installed TT build
and [execute reviewed commands](agent.md#executing-commands-with-approval) for you.
It shows each proposed change or run, and you press `y` to approve or
`n` to reject. Commands such as `runs list` work without a provider.
See [the conversational agent](agent.md).

### Train on a Hugging Face dataset

Point the spec at dataset files instead of inline examples:

```json
{
  "dataset_prebuilt": {
    "huggingface": {
      "repo": "SetFit/tweet_sentiment_extraction",
      "revision": "0d5359cfbb2470332f2b82e62269cf755e0ac5c3",
      "columns": { "input": "text", "output": "label_text" }
    },
    "training": "train.jsonl",
    "test": "test.jsonl"
  }
}
```

```bash
tt datasets prefetch tunedtensor.json   # download, resumable; pins the lock file
tt pipeline run --spec tunedtensor.json
```

See [datasets and downloads](datasets.md), including splitting your own
JSONL data.

### Train a decision model on your laptop

In an empty directory, create a spec and edit the generated file before training.

```bash
tt init --name "Ticket router" --engine decision
```

Replace the placeholder prompt, label names, criteria and examples in
`tunedtensor.json`. Each example output must match one of the labels.

```bash
tt pipeline run --spec tunedtensor.json --dry-run
tt pipeline run --spec tunedtensor.json
```

It trains on CPU or Apple Silicon, with no NVIDIA GPU needed, on
[supported platforms](hardware.md). See [decision models](local-runtime/decision.md) and the
[card-triage example](../examples/single-spec/decision/tunedtensor.json).

### Train on your own AWS GPU

Add a `runtime` section to `tunedtensor.json`, keep running `tt` on your laptop,
and the GPU work runs on your instance over SSH:

```json
{
  "runtime": {
    "gpu": {
      "provider": "aws",
      "profile": "research",
      "region": "eu-west-1",
      "instanceId": "i-0123456789abcdef0",
      "user": "ubuntu",
      "identityFile": "~/.ssh/research-gpu.pem"
    }
  }
}
```

The instance must already be running. New to this? Follow
[your first AWS run](local-runtime/aws-gpu.md).

### Serve your model

```bash
tt serve local-<run-id>     # OpenAI-compatible server (Linux + NVIDIA GPU)
```

See [runs, audit and serving](runs-and-serving.md).

## Everyday commands

| Command | What it does |
| --- | --- |
| `tt` | Open the conversational terminal |
| `tt commands --json` | Discover installed commands, arguments and result formats |
| `tt commands describe "pipeline run" --json` | Inspect an exact command contract |
| `tt init` | Create a `tunedtensor.json` spec |
| `tt spec view` | Show the spec in a readable form |
| `tt hardware` | Show what this machine can train or serve |
| `tt doctor tunedtensor.json` | Check the machine (or AWS GPU) before a run |
| `tt pipeline run --spec tunedtensor.json` | Train and evaluate (`--dry-run` to preview) |
| `tt pipeline run --spec builtin:qwen35-4b-int4` | [Compress, self-distill and benchmark Qwen3.5-4B](local-runtime/compression.md) on local CUDA (experimental) |
| `tt runs list` / `tt runs report <id>` | List runs and compare tuned vs base |
| `tt runs audit <id>` | Verify a run's record has not been edited |
| `tt models list` | List trained models |
| `tt serve <model>` | Serve a model |
| `tt upgrade` | Update TT |

Run `tt --help` or `tt <command> --help` for everything else.

## Privacy and network use

Your specs, data, runs and model weights stay on your machines. Network calls
include Hugging Face downloads, SSH to your own GPU instance, and the model
provider you choose for the optional agent. Agent requests go directly to that
provider. `tt` also checks the public npm registry for updates at most every
12 hours. Set `TT_NO_UPDATE_CHECK=1` to turn that off.

## Guides

- [Install, upgrade and uninstall](install.md)
- [Work from the behavior spec](spec-workflow.md)
- [The conversational agent](agent.md)
- [Hardware and platform support](hardware.md)
- [Your first AWS run](local-runtime/aws-gpu.md)
- [Datasets and downloads](datasets.md)
- [Composable pipelines](pipelines.md)
- [Runs, audit and serving](runs-and-serving.md)
- [Decision models](local-runtime/decision.md)
- [Refusal-direction abliteration](local-runtime/abliteration.md)
- [Multi-turn environment RL (GRPO)](local-runtime/environment-rl.md)
- [Multiple-choice logprob benchmarks (`tt benchmark`)](local-runtime/benchmark.md)
- [Prepare labelled JSONL and redact text locally](datasets.md#prepare-labelled-jsonl)
- [Predict decisions and benchmark models](local-runtime/decision.md#predict-decisions)
- [Background runs](local-runtime/background-runs.md)
- [Windows and PowerShell](windows.md)

## Development

```bash
npm install
npm run build
npm run dev
npm run typecheck
npm test
npm run test:workflows  # Focused product workflow regressions; no model key or GPU
npm run check           # Typecheck, all tests, and build
npm run test:package    # After building, install and audit the tarball (Linux/macOS)
```

The npm package bundles the agent and Zod dependency trees so installed CLI
users get the versions tested in CI. npm ignores a dependency's own overrides.
CI audits a fresh installation of the packed CLI. Keep that check when
changing dependency pins or packaging.

See [testing and workflow contracts](testing.md) for what the
suite guarantees, how to evaluate a real agent with `npm run eval:agent`, and
the remaining steps toward the full conversational product promise.

## Contributing

TT is community-driven. Bug reports, model and hardware compatibility
results, documentation fixes and pull requests are welcome at
[github.com/tunedtensor/TT](https://github.com/tunedtensor/TT).
Run `npm run check` before opening a pull request.
