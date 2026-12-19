# Multi-turn environment RL (GRPO) for LoRA adapters

`hyperparameters.rl` supports two local CUDA modes:

1. **Dataset-backed post-SFT RL** (`reward: "exact_match" | "numeric_accuracy"`, `algorithm: "reinforce"`): runs supervised LoRA first, then single-turn REINFORCE on your training rows.
2. **Environment-backed multi-turn RL** (`environment: "liars_dice"`, `algorithm: "grpo"`): skips SFT and trains a LoRA adapter directly via multi-turn **GRPO** (Group-Relative Policy Optimization) in an interactive environment, mixing zero-sum self-play with a built-in Bayesian opponent and regularizing against the frozen base model via `disable_adapter()`.

Because the worker outputs a standard PEFT LoRA adapter (`model.tar.gz`), all existing `tt` stages — baseline/candidate evaluation, `generalRegression` transfer checks (such as Finance or Common-Sense suites), tamper-evident audit trails, quantization, and serving — work unchanged.

## Example spec

See [examples/single-spec/environment-rl/tunedtensor.json](../../examples/single-spec/environment-rl/tunedtensor.json).

```json
{
  "hyperparameters": {
    "n_epochs": 1,
    "seed": 42,
    "lora_rank": 16,
    "lora_alpha": 32,
    "rl": {
      "environment": "liars_dice",
      "algorithm": "grpo",
      "steps": 36,
      "group_size": 8,
      "learning_rate": 0.00002,
      "kl_beta": 0.02,
      "max_new_tokens": 64,
      "self_play_ratio": 0.5,
      "eval_games": 50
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

## Environment RL settings

* `environment` (`"liars_dice"` | `"hanabi"`):
  * `"liars_dice"`: 2-player, 2-dice competitive hidden-information Liar's Dice (private hidden dice, escalating bids, bluffing, and Bayesian challenges).
  * `"hanabi"`: 2-player cooperative Mini-Hanabi (2 colors `R`/`B`, ranks `1–3`, 3-card hidden hands, 4 clue tokens, 3 life tokens, max score 6; tests cooperative theory-of-mind cluing and deduction).
* `algorithm` (`"grpo"`): multi-turn group-relative policy optimization with a frozen-base KL penalty (`kl_beta`, default `0.02`).
* `steps` (default `36`, range `1–10000`) & `group_size` (default `8`, range `2–64`): number of RL optimizer steps and episodes per step.
* `self_play_ratio` (default `0.5`, range `0–1`): fraction of each step's episodes played as zero-sum self-play vs. the built-in Bayesian opponent.
* `eval_games` (default `50`, range `4–1000`): deterministic held-out games against the Bayesian opponent before and after RL, recorded in `training-metrics.json` (`baseline_game`, `post_rl_game`, `win_rate_delta`, `valid_game_rate_delta`).

## Limitations

* Runs on local CUDA only (not AWS GPU) and cannot be combined with `hyperparameters.abliteration` in the same run.
* `reward` and `environment` are mutually exclusive modes under `hyperparameters.rl`.
