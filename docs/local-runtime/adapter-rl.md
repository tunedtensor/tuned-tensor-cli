# Reinforcement learning for LoRA adapters

Use this option on a local CUDA machine when you can check a short generated
answer against a reference. It adds a second phase to the adapter pipeline's
existing `train` step. Omit `hyperparameters.rl` for supervised training alone.
The foundation engine has its own separate RL step.

## Try a small run

Merge this fragment into an adapter spec with numeric answers. Keep your
existing model, training and evaluation settings. Reserve a separate test split.

```json
{
  "hyperparameters": {
    "n_epochs": 1,
    "rl": {
      "algorithm": "reinforce",
      "reward": "numeric_accuracy",
      "steps": 16,
      "learning_rate": 0.00001,
      "max_new_tokens": 12
    }
  }
}
```

```sh
tt pipeline run --spec tunedtensor.json --dry-run --json
tt pipeline run --spec tunedtensor.json
tt runs report <run-id> --json
```

The preview includes `adapter_rl` when training is selected. Run the full
pipeline for the three-way comparison. Budget for an extra training process,
a second saved adapter and an additional pass over the task evaluation set.

* Choose `exact_match` for case-sensitive labels. It trims surrounding whitespace.
* Choose `numeric_accuracy` for a single signed or unsigned decimal. For example,
  `4` and `4.0` match. Units, multiple guesses, exponents and explanations earn
  zero. Use plain decimal references in both splits.
* Set `steps` from 1 to 10,000. Each step samples one answer. The worker
  shuffles training rows using the training seed and cycles through them.
  The learning rate defaults to 0.00001 and must be positive and at most 0.001.
  The completion budget defaults to 32 tokens, with a range of 1 to 256.
  Allow room for the prompt and the full budget within `max_seq_length`.
  Responses cut off before an end token earn zero.

## Read the evidence

Supervised fine-tuning saves a LoRA checkpoint under `training/sft/`.
The RL worker loads that checkpoint, samples from the prompt without the final
reference answer, then scores the generated response. REINFORCE uses the sum
of sampled token log probabilities, including the end token, with a fixed
reward baseline of 0.5. Only trainable adapter parameters are updated. The
workflow checks that the supervised checkpoint stayed unchanged and registers
only the final candidate.

`training.metrics.mean_reward` measures sampled answers on training data.
The configured task evaluator separately scores the base, supervised and final
models on the same held-out examples. Its matching rules can differ from the
training reward. Inspect `baseline`, `reinforcement.supervised`, `candidate`,
and both deltas under `reinforcement`. The usual `comparison` remains base to
final. A completed run can still produce a worse model.

Activation checks the final score and pass rate against both earlier models,
plus the usual [task quality](model-quality.md) and general regression checks.
General regression compares the base and final models. Use a representative
held-out set before deciding whether RL helps.

## Replace an implementation

Register a trusted `adapterRl` [training backend](../testing.md) independently
of `adapter`. It receives the supervised directory or `.tar.gz` archive as `rl_adapter`, the
training split and the resolved `rl_*` settings. Write a new adapter to the
job's output paths. The bundled worker separates reward functions from policy
losses in [reinforcement.py](../../training/adapter/src/reinforcement.py).
To expose a new option, register its implementation, extend the typed spec
allowlist and validation, and add tests. Specs cannot execute user scripts.
