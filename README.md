# <img src="https://tunedtensor.com/tt-192.png" width="36" height="36" alt=""> Tuned Tensor (TT)

Train a small model for your own tasks, on hardware you control. TT is an
open-source CLI that turns a single JSON spec into a training and evaluation
pipeline. No TT account required.

## Install

With [Node.js 22.19+](https://nodejs.org/) installed, run

```sh
npm install -g --ignore-scripts @tuned-tensor/cli
tt hardware
```

TT shows what your machine can run. You can train small decision models on a
laptop. LoRA fine-tuning needs an NVIDIA GPU. Training also requires
[uv](https://docs.astral.sh/uv/).

[Other install options](https://github.com/tunedtensor/TT/blob/main/docs/install.md) · [Windows setup](https://github.com/tunedtensor/TT/blob/main/docs/windows.md)

## Quick start

In an empty folder, create a spec for your first model.

```sh
tt init --name "Ticket router" --engine decision
```

Open `tunedtensor.json` and replace the prompt, labels, criteria and examples
with your own. Preview the run with `tt pipeline run --dry-run`.
When you're ready, run `tt pipeline run` to train and evaluate.

[User guide](docs/guide.md) · [Community specs](https://github.com/tunedtensor/community-specs) · [Contributing](docs/guide.md#contributing) · [Apache 2.0](https://github.com/tunedtensor/TT/blob/main/LICENSE)
