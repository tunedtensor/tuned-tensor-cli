import { expect, it, vi } from "vitest";
import { adapterRlSchema } from "../local-runtime/contracts.js";
import { resolveTrainer, trainingBackends } from "../local-runtime/training-backends.js";
import { workerFingerprint } from "../local-runtime/worker-fingerprint.js";

it("keeps the existing cache and resume keys for the bundled trainers", async () => {
  const trainers = { adapter: "adapter/train", adapterRl: "adapter/rl", decision: "decision/train", pretrain: "foundation/pretrain",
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
