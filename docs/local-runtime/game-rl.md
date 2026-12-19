# Multi-turn hidden-information game RL for LoRA adapters

Use `hyperparameters.game_rl` on a local CUDA machine to train an open chat
model with multi-turn **GRPO** (Group-Relative Policy Optimization) on a
hidden-information game (`liars_dice`), mixing zero-sum self-play with a
Bayesian-optimal opponent and regularizing against the frozen base model via
`disable_adapter()`.

Because the worker outputs a standard PEFT LoRA adapter (`model.tar.gz`), all
existing `tt` stages — baseline/candidate evaluation, `generalRegression`
transfer checks (such as Finance or Common-Sense suites), tamper-evident audit
trails, quantization, and serving — work unchanged.

## Example spec

See [examples/single-spec/game-rl/tunedtensor.json](../../examples/single-spec/game-rl/tunedtensor.json).

```json
{
  "hyperparameters": {
    "n_epochs": 1,
    "seed": 42,
    "lora_rank": 16,
    "lora_alpha": 32,
    "game_rl": {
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

## Settings

* `environment` (`"liars_dice"`): 2-player, 2-dice Liar's Dice (private hidden
  dice, escalating bids, bluffing, and Bayesian challenges).
* `algorithm` (`"grpo"`): multi-turn group-relative policy optimization with a
  frozen-base KL penalty (`kl_beta`, default `0.02`).
* `steps` (default `36`, range `1–10000`) & `group_size` (default `8`, range
  `2–64`): number of RL optimizer steps and episodes per step.
* `self_play_ratio` (default `0.5`, range `0–1`): fraction of each step's
  episodes played as zero-sum self-play vs. the built-in Bayesian opponent.
* `eval_games` (default `50`, range `4–1000`): deterministic held-out games
  against the Bayesian opponent before and after RL, recorded in
  `training-metrics.json` (`baseline_game`, `post_rl_game`, `win_rate_delta`,
  `valid_game_rate_delta`).

## Limitations

* Runs on local CUDA only (not AWS GPU) and cannot be combined with
  `hyperparameters.rl` or `hyperparameters.abliteration` in the same run.
