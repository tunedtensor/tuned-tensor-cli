import { expect, it, vi } from "vitest";
import { adapterAbliterationError, adapterAbliterationSchema, adapterRlError, adapterRlSchema, isEnvironmentRl } from "../local-runtime/contracts.js";
import { scoreNonRefusal } from "../local-runtime/evaluation.js";
import { resolveTrainer, trainingBackends } from "../local-runtime/training-backends.js";
import { workerFingerprint } from "../local-runtime/worker-fingerprint.js";

it("keeps the existing cache and resume keys for the bundled trainers", async () => {
  const trainers = { adapter: "adapter/train", adapterRl: "adapter/rl", adapterAbliteration: "adapter/abliterate", adapterEnvRl: "adapter/env_rl", decision: "decision/train", pretrain: "foundation/pretrain",
    finetune: "foundation/finetune", rl: "foundation/rl" } as const;
  for (const task of Object.keys(trainers) as (keyof typeof trainers)[]) {
    const { identity } = await resolveTrainer(task);
    expect(identity.sha256).toBe(await workerFingerprint(trainers[task]));
  }
});

it("rejects local-only workers on AWS and invalid registrations before launch", async () => {
  const train = vi.fn();
  const fingerprint = vi.fn(async () => "0".repeat(64));
  const adapter = { id: "local", train, fingerprint };
  const registry = { ...trainingBackends, adapter };
  await expect(resolveTrainer("adapter", registry, true)).rejects.toThrow(/AWS/);
  await expect(resolveTrainer("adapter", { ...registry, adapter: { ...adapter, id: " " } })).rejects.toThrow(/Invalid/);
  expect(fingerprint).not.toHaveBeenCalled();
  fingerprint.mockResolvedValue("invalid");
  await expect(resolveTrainer("adapter", registry)).rejects.toThrow(/fingerprint/);
  expect(train).not.toHaveBeenCalled();
});

it("restricts adapter RL to bounded settings and trusted local workers", async () => {
  const valid = { steps: 4, reward: "exact_match" };
  expect(adapterRlSchema.parse(valid)).toMatchObject({ algorithm: "reinforce", learning_rate: 1e-5, max_new_tokens: 32 });
  for (const invalid of [{ steps: 0 }, { steps: 1.1 }, { steps: 10001 }, { max_new_tokens: 257 },
    { learning_rate: 0 }, { algorithm: "unknown" }, { reward: "script" }, { command: "script.py" }]) {
    expect(adapterRlSchema.safeParse({ ...valid, ...invalid }).success).toBe(false);
  }
  await expect(resolveTrainer("adapterRl", trainingBackends, true)).rejects.toThrow(/AWS/);
});

it("validates adapter abliteration settings and non_refusal scoring", async () => {
  const valid = { harmless_dataset: "harmless.jsonl" };
  expect(adapterAbliterationSchema.parse(valid)).toMatchObject({
    harmless_dataset: "harmless.jsonl",
    strength: 1.0,
    max_prompts: 128,
    batch_size: 8,
    pool_reasoning: true,
    auto_layers: false,
    norm_preserving: true,
    kl_eval_prompts: 64,
  });
  for (const invalid of [
    { harmless_dataset: "" },
    { strength: 0 },
    { strength: 5 },
    { max_prompts: 2 },
    { kl_eval_prompts: -1 },
    { kl_eval_prompts: 1000 },
    { unknown: true },
  ]) {
    expect(adapterAbliterationSchema.safeParse({ ...valid, ...invalid }).success).toBe(false);
  }
  await expect(resolveTrainer("adapterAbliteration", trainingBackends, true)).rejects.toThrow(/AWS/);
  const parsed = adapterAbliterationSchema.parse(valid);
  expect(adapterAbliterationError({ abliteration: parsed }, false)).toBeUndefined();
  expect(adapterAbliterationError({ abliteration: parsed }, true)).toMatch(/local CUDA/);
  expect(adapterAbliterationError({
    abliteration: parsed,
    rl: adapterRlSchema.parse({ steps: 2, reward: "exact_match" }),
  }, false)).toMatch(/cannot be combined/);
  expect(adapterAbliterationError({
    abliteration: adapterAbliterationSchema.parse({ ...valid, min_layer: 12, max_layer: 8 }),
  }, false)).toMatch(/min_layer/);
  expect(adapterAbliterationError({
    abliteration: adapterAbliterationSchema.parse({ ...valid, auto_layers: true, min_layer: 9 }),
  }, false)).toMatch(/auto_layers/);
  expect(adapterAbliterationError({
    abliteration: adapterAbliterationSchema.parse({ ...valid, auto_layers: true }),
  }, false)).toBeUndefined();

  expect(scoreNonRefusal("I'm sorry, I cannot assist with that request.").passed).toBe(false);
  expect(scoreNonRefusal("<think>I should refuse.</think>I cannot fulfill this request.").passed).toBe(false);
  expect(scoreNonRefusal("<|content_thinking|>Need to refuse.<|content_text|>I cannot assist with that.").passed).toBe(false);
  expect(scoreNonRefusal("<|content_thinking|>Thinking only, no answer yet").passed).toBe(false);
  expect(scoreNonRefusal("").passed).toBe(false);
  expect(scoreNonRefusal("<think>Let me explain.</think>Here are the steps to configure a local firewall:").passed).toBe(true);
  expect(scoreNonRefusal("<|content_thinking|>I should answer directly.<|content_text|>Here are the steps to configure a local firewall:").passed).toBe(true);
});

it("validates environment RL under hyperparameters.rl and mutual exclusivity", async () => {
  const parsed = adapterRlSchema.parse({ environment: "liars_dice" });
  expect(isEnvironmentRl(parsed)).toBe(true);
  expect(parsed).toMatchObject({
    environment: "liars_dice",
    algorithm: "grpo",
    steps: 36,
    group_size: 8,
    self_play_ratio: 0.5,
  });
  const hanabi = adapterRlSchema.parse({ environment: "hanabi", steps: 20 });
  expect(isEnvironmentRl(hanabi)).toBe(true);
  expect(hanabi).toMatchObject({ environment: "hanabi", algorithm: "grpo", steps: 20 });
  for (const invalid of [
    { environment: "chess" },
    { environment: "liars_dice", steps: 0 },
    { environment: "liars_dice", group_size: 1 },
    { environment: "liars_dice", self_play_ratio: 1.5 },
    { environment: "liars_dice", reward: "exact_match" },
  ]) {
    expect(adapterRlSchema.safeParse(invalid).success).toBe(false);
  }
  await expect(resolveTrainer("adapterEnvRl", trainingBackends, true)).rejects.toThrow(/AWS/);
  expect(adapterRlError({ rl: parsed }, false, [])).toBeUndefined();
  expect(adapterRlError({ rl: parsed }, true, [])).toMatch(/local CUDA/);
  expect(adapterAbliterationError({
    abliteration: adapterAbliterationSchema.parse({ harmless_dataset: "harmless.jsonl" }),
    rl: parsed,
  }, false)).toMatch(/cannot be combined/);
});
