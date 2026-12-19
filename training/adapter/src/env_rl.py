from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_guard import MemoryGuard  # noqa: E402
from model_contract import (  # noqa: E402
    CERTIFIED_BASE_MODEL,
    assert_certified_base_model,
    assert_certified_base_model_revision,
    assert_certified_model_config,
    chat_template_kwargs,
    check_weight_storage,
    cuda_model_load_device_map,
    parse_lora_target_modules,
    uncertified_load_kwargs,
)

BASE_MODEL_DIR = Path(os.environ.get("SM_CHANNEL_BASE_MODEL", "/opt/ml/input/data/base_model"))
HYPERPARAMETERS_PATH = Path(
    os.environ.get("TT_HYPERPARAMETERS_PATH", "/opt/ml/input/config/hyperparameters.json")
)
MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
OUTPUT_DIR = Path(os.environ.get("SM_OUTPUT_DIR", "/opt/ml/output"))

LIARS_DICE_SYSTEM = (
    "You are playing 2-player Liar's Dice. Each player has 2 hidden 6-sided dice (4 dice total on the table; 1s are NOT wild). "
    "On your turn, either raise the bid with `BID <quantity> <face>` (1<=quantity<=4, 1<=face<=6, strictly higher than current bid in (quantity, face) order) "
    "or call the opponent's bluff with `LIAR`. "
    "Think briefly (1-2 short sentences) about probabilities and what the opponent's bid implies, then end with exactly one action on its own line: `ACTION: BID <q> <f>` or `ACTION: LIAR`."
)

ACTION_RE = re.compile(r"(?:ACTION:\s*)?(LIAR|BID\s+([1-4])\s+([1-6]))\b", re.I)


def load_hyperparameters() -> dict[str, str]:
    if not HYPERPARAMETERS_PATH.is_file():
        return {}
    raw = json.loads(HYPERPARAMETERS_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Hyperparameters must be a JSON object")
    return {str(key): str(value) for key, value in raw.items()}


HP = load_hyperparameters()


def hp(name: str, default: str | None = None) -> str | None:
    value = os.getenv(f"SM_HP_{name.upper()}", HP.get(name, default))
    if value is None:
        return None
    value = str(value).strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def hp_int(name: str, default: int) -> int:
    return int(hp(name, str(default)) or default)


def hp_float(name: str, default: float) -> float:
    return float(hp(name, str(default)) or default)


def resolve_model_source() -> str:
    if BASE_MODEL_DIR.is_dir() and any(BASE_MODEL_DIR.iterdir()):
        return str(BASE_MODEL_DIR)
    return str(hp("base_model", CERTIFIED_BASE_MODEL))


def model_revision_kwargs(model_source: str) -> dict[str, str]:
    revision = hp("base_model_revision")
    return {"revision": revision} if revision and not Path(model_source).exists() else {}


def require_cuda() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "TT local environment RL requires an NVIDIA CUDA GPU. "
            "Run this workflow on a supported CUDA host and verify it first with tt doctor."
        )
    device_index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device_index)
    return {
        "device_index": device_index,
        "device_name": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


def stop_token_ids(model_eos: int | list[int] | None, tokenizer_eos: int | None) -> list[int]:
    ids = model_eos if isinstance(model_eos, list) else [model_eos]
    return list(dict.fromkeys(token for token in [*ids, tokenizer_eos] if token is not None))


def all_legal_bids(current_bid: tuple[int, int] | None) -> list[tuple[int, int]]:
    bids: list[tuple[int, int]] = []
    for q in range(1, 5):
        for f in range(1, 7):
            if current_bid is None or (q, f) > current_bid:
                bids.append((q, f))
    return bids


def parse_liars_dice_action(
    text: str,
    current_bid: tuple[int, int] | None,
) -> tuple[str, tuple[int, int] | None]:
    clean = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I)
    if "<|content_text|>" in clean:
        clean = clean.split("<|content_text|>", 1)[1]
    matches = list(ACTION_RE.finditer(clean))
    if not matches:
        return "INVALID", None
    match = matches[-1]
    token = match.group(1).upper()
    if token == "LIAR":
        if current_bid is None:
            return "INVALID", None
        return "LIAR", None
    q, f = int(match.group(2)), int(match.group(3))
    if current_bid is not None and (q, f) <= current_bid:
        return "INVALID", None
    return "BID", (q, f)


def binomial_at_least(n: int, k: int, p: float = 1.0 / 6.0) -> float:
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(k, n + 1))


def bayesian_opponent_action(
    own_dice: list[int],
    current_bid: tuple[int, int] | None,
    rng: random.Random,
) -> tuple[str, tuple[int, int] | None]:
    """Bayesian opponent updating beliefs over hidden opponent dice."""
    if current_bid is not None:
        q, f = current_bid
        needed = q - own_dice.count(f)
        if needed <= 0:
            prob_true = 1.0
        elif needed == 1:
            prob_true = 0.78
        elif needed == 2:
            prob_true = 0.16
        else:
            prob_true = 0.0
        if prob_true < 0.45 or q == 4:
            return "LIAR", None

    legal = all_legal_bids(current_bid)
    if not legal:
        return "LIAR", None

    scored = [
        (binomial_at_least(2, q - own_dice.count(f)), q, f)
        for q, f in legal
    ]
    scored.sort(key=lambda item: (item[0], -item[1], -item[2]), reverse=True)

    if rng.random() < 0.15 and len(scored) >= 3:
        _, q, f = rng.choice(scored[:4])
        return "BID", (q, f)
    best_p, q, f = scored[0]
    if current_bid is not None and best_p < 0.25:
        return "LIAR", None
    return "BID", (q, f)


def format_turn_prompt(
    own_dice: list[int],
    history: list[tuple[int, str]],
    current_bid: tuple[int, int] | None,
    player_id: int,
) -> str:
    hist_str = "None yet (you open the round)." if not history else "; ".join(
        f"{'You' if pid == player_id else 'Opponent'}: {act}" for pid, act in history
    )
    cur_str = (
        "None"
        if current_bid is None
        else f"BID {current_bid[0]} {current_bid[1]} (at least {current_bid[0]} dice showing {current_bid[1]})"
    )
    return (
        f"Your hidden dice: {own_dice}\n"
        f"Bid history: {hist_str}\n"
        f"Current bid to beat or challenge: {cur_str}\n"
        f"Choose your move."
    )


@dataclass
class TurnRecord:
    prompt_ids: list[int]
    response_ids: list[int]
    player_id: int
    valid: bool


def play_liars_dice_episode(
    model: Any,
    tokenizer: Any,
    base_model: str,
    rng: random.Random,
    *,
    self_play: bool,
    greedy: bool,
    max_new_tokens: int,
    temperature: float,
) -> tuple[float, list[TurnRecord], bool]:
    dice = [
        sorted([rng.randint(1, 6), rng.randint(1, 6)]),
        sorted([rng.randint(1, 6), rng.randint(1, 6)]),
    ]
    all_dice = dice[0] + dice[1]
    model_seat = rng.randint(0, 1) if not self_play else 0
    history: list[tuple[int, str]] = []
    current_bid: tuple[int, int] | None = None
    last_bidder: int | None = None
    turns: list[TurnRecord] = []
    all_valid = True
    tpl_kwargs = chat_template_kwargs(base_model)
    target_device = next(model.parameters()).device

    active = 0
    winner: int | None = None
    for _ in range(12):
        is_model_turn = self_play or (active == model_seat)
        if is_model_turn:
            messages = [
                {"role": "system", "content": LIARS_DICE_SYSTEM},
                {"role": "user", "content": format_turn_prompt(dice[active], history, current_bid, active)},
            ]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **tpl_kwargs,
            )
            prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
            eos_ids = stop_token_ids(
                getattr(getattr(model, "generation_config", None), "eos_token_id", None),
                tokenizer.eos_token_id,
            )
            with torch.inference_mode():
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": eos_ids or tokenizer.eos_token_id,
                }
                if greedy:
                    gen_kwargs["do_sample"] = False
                else:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = 0.95
                out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), **gen_kwargs)
            resp_ids = out[0][len(prompt_ids) :].tolist()
            resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            act_type, bid = parse_liars_dice_action(resp_text, current_bid)
            valid = act_type != "INVALID"
            turns.append(TurnRecord(prompt_ids=prompt_ids, response_ids=resp_ids, player_id=active, valid=valid))
            if not valid:
                all_valid = False
                winner = 1 - active
                break
        else:
            act_type, bid = bayesian_opponent_action(dice[active], current_bid, rng)

        if act_type == "LIAR":
            assert current_bid is not None and last_bidder is not None
            q, f = current_bid
            winner = last_bidder if all_dice.count(f) >= q else active
            break
        assert bid is not None
        current_bid = bid
        last_bidder = active
        history.append((active, f"BID {bid[0]} {bid[1]}"))
        active = 1 - active

    if winner is None:
        winner = 1 - active
    if not all_valid and not self_play and winner != model_seat:
        reward = -1.5
    else:
        reward = 1.0 if winner == model_seat else -1.0
    return reward, turns, all_valid


def eval_liars_dice(
    model: Any,
    tokenizer: Any,
    base_model: str,
    num_games: int,
    max_new_tokens: int,
    seed: int = 1000,
) -> dict[str, Any]:
    rng = random.Random(seed)
    wins = 0
    valid_games = 0
    total_turns = 0
    for _ in range(num_games):
        reward, turns, valid = play_liars_dice_episode(
            model,
            tokenizer,
            base_model,
            rng,
            self_play=False,
            greedy=True,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        if reward > 0:
            wins += 1
        if valid:
            valid_games += 1
        total_turns += len(turns)
    return {
        "games": num_games,
        "wins": wins,
        "win_rate": round(wins / max(1, num_games), 4),
        "valid_game_rate": round(valid_games / max(1, num_games), 4),
        "avg_model_turns": round(total_turns / max(1, num_games), 2),
    }


def sequence_logprobs(model: Any, prompt_ids: list[int], response_ids: list[int]) -> torch.Tensor:
    target_device = next(model.parameters()).device
    full_ids = prompt_ids + response_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=target_device)
    logits = model(input_ids=inp, use_cache=False).logits[0]
    start = len(prompt_ids) - 1
    end = len(full_ids) - 1
    resp_logits = logits[start:end, :]
    target = torch.tensor(response_ids, dtype=torch.long, device=target_device)
    log_probs = F.log_softmax(resp_logits.to(torch.float32), dim=-1)
    return log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)


def write_model_archive(source_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        for item in sorted(source_dir.rglob("*")):
            archive.add(item, arcname=item.relative_to(source_dir))


def main() -> None:
    started = time.perf_counter()
    requested_model = str(hp("base_model", CERTIFIED_BASE_MODEL))
    model_source = resolve_model_source()
    assert_certified_base_model(requested_model, "Environment RL base model")
    assert_certified_base_model_revision(
        requested_model,
        hp("base_model_revision"),
        "Environment RL base model revision",
        local_source=Path(model_source).is_dir(),
    )
    cuda = require_cuda()
    guard = MemoryGuard(torch, "cuda")
    check_weight_storage(guard, model_source, hp("base_model_revision"))

    seed = hp_int("seed", 42)
    set_seed(seed)
    environment = str(hp("rl_environment", "liars_dice"))
    if environment != "liars_dice":
        raise ValueError(f"Unsupported rl environment: {environment!r}")
    algorithm = str(hp("rl_algorithm", "grpo"))
    steps = hp_int("rl_steps", 36)
    group_size = hp_int("rl_group_size", 8)
    learning_rate = hp_float("rl_learning_rate", 2e-5)
    kl_beta = hp_float("rl_kl_beta", 0.02)
    max_new_tokens = hp_int("rl_max_new_tokens", 64)
    temperature = hp_float("rl_temperature", 0.8)
    self_play_ratio = hp_float("rl_self_play_ratio", 0.5)
    eval_games = hp_int("rl_eval_games", 50)

    lora_rank = hp_int("lora_rank", 16)
    lora_alpha = hp_int("lora_alpha", 32)
    lora_dropout = hp_float("lora_dropout", 0.05)
    lora_targets = parse_lora_target_modules(hp("lora_target_modules", "all-linear"))

    token = os.getenv("HF_TOKEN")
    source_kwargs: dict[str, Any] = {
        **model_revision_kwargs(model_source),
        "trust_remote_code": False,
        "token": token,
    }
    if not Path(model_source).exists():
        source_kwargs["local_files_only"] = True

    tokenizer = AutoTokenizer.from_pretrained(model_source, **source_kwargs)
    if tokenizer.eos_token_id is None:
        raise ValueError(f"{requested_model} tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if cuda["bf16_supported"] else torch.float16
    loader = hp("model_loader", "causal_lm")
    model_class = AutoModelForImageTextToText if loader == "image_text_to_text" else AutoModelForCausalLM
    device_map = cuda_model_load_device_map(torch)
    model_kwargs: dict[str, Any] = {
        **source_kwargs,
        **uncertified_load_kwargs(requested_model),
        "dtype": dtype,
    }
    if device_map is not None:
        model_kwargs["device_map"] = device_map

    print(f"[env_rl] Loading {requested_model} from {model_source}", flush=True)
    base_model = model_class.from_pretrained(model_source, **model_kwargs)
    assert_certified_model_config(base_model.config, expected_model_id=requested_model)
    if device_map is None:
        base_model = base_model.to("cuda")
    base_model.eval()

    print(f"[env_rl] Evaluating baseline on {eval_games} {environment} games...", flush=True)
    baseline_game = eval_liars_dice(base_model, tokenizer, requested_model, eval_games, max_new_tokens, seed=1000)
    print(f"[env_rl] Baseline: {baseline_game}", flush=True)

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)
    rng = random.Random(seed + 100)

    mean_rewards: list[float] = []
    last_kl = 0.0
    for step in range(1, steps + 1):
        guard.check()
        model.eval()
        episodes: list[tuple[float, list[TurnRecord], bool, bool]] = []
        for idx in range(group_size):
            self_play = (idx / group_size) < self_play_ratio
            reward, turns, valid = play_liars_dice_episode(
                model,
                tokenizer,
                requested_model,
                rng,
                self_play=self_play,
                greedy=False,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            episodes.append((reward, turns, valid, self_play))

        rewards = [ep[0] for ep in episodes]
        mean_r = sum(rewards) / len(rewards)
        opp_rewards = [ep[0] for ep in episodes if not ep[3]]
        opp_mean = sum(opp_rewards) / len(opp_rewards) if opp_rewards else mean_r
        opp_std = (
            math.sqrt(sum((x - opp_mean) ** 2 for x in opp_rewards) / len(opp_rewards))
            if opp_rewards
            else 0.0
        )
        mean_rewards.append(mean_r)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_kl = 0.0
        turn_count = 0
        for reward, turns, _valid, self_play in episodes:
            for turn in turns:
                if not turn.response_ids:
                    continue
                if self_play:
                    adv = -1.5 if not turn.valid else (reward if turn.player_id == 0 else -reward)
                else:
                    adv = (reward - opp_mean) / (opp_std + 1e-6) if opp_std > 1e-6 else (0.25 * reward)
                logp = sequence_logprobs(model, turn.prompt_ids, turn.response_ids)
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_logp = sequence_logprobs(model, turn.prompt_ids, turn.response_ids)
                kl = (logp - ref_logp).mean()
                loss = (-(adv * logp.mean()) + kl_beta * (kl ** 2)) / max(1, group_size * 2)
                loss.backward()
                total_kl += float(kl.abs().item())
                turn_count += 1

        if turn_count > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            last_kl = total_kl / turn_count

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            valid_rate = sum(1 for ep in episodes if ep[2]) / group_size
            print(
                f"[env_rl] step {step}/{steps}: reward={mean_r:+.3f} valid={valid_rate*100:.1f}% kl={last_kl:.4f}",
                flush=True,
            )

    model.eval()
    print(f"[env_rl] Evaluating post-RL on {eval_games} {environment} games...", flush=True)
    post_rl_game = eval_liars_dice(model, tokenizer, requested_model, eval_games, max_new_tokens, seed=1000)
    print(f"[env_rl] Post-RL: {post_rl_game}", flush=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for config in model.peft_config.values():
        config.base_model_name_or_path = requested_model
        config.revision = hp("base_model_revision")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    duration_s = round(time.perf_counter() - started, 2)
    metrics = {
        "ok": True,
        "method": "env_rl",
        "environment": environment,
        "algorithm": algorithm,
        "steps": steps,
        "group_size": group_size,
        "self_play_ratio": self_play_ratio,
        "learning_rate": learning_rate,
        "kl_beta": kl_beta,
        "final_kl": round(last_kl, 4),
        "mean_reward": round(sum(mean_rewards) / max(1, len(mean_rewards)), 4),
        "baseline_game": baseline_game,
        "post_rl_game": post_rl_game,
        "win_rate_delta": round(post_rl_game["win_rate"] - baseline_game["win_rate"], 4),
        "valid_game_rate_delta": round(post_rl_game["valid_game_rate"] - baseline_game["valid_game_rate"], 4),
        "duration_seconds": duration_s,
        "cuda_device": cuda["device_name"],
    }
    (MODEL_DIR / "training-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_model_archive(MODEL_DIR, OUTPUT_DIR / "model.tar.gz")
    print(f"[env_rl] Done in {duration_s}s.", flush=True)


if __name__ == "__main__":
    main()
