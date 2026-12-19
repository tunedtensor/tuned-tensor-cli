import { createHash } from "node:crypto";
import { join } from "node:path";
import { sha256File } from "./audit.js";
import { localRuntimePackageRoot } from "./package-root.js";

// Include the worker's local imports. Changes to an exporter or server alone
// must not discard expensive training or inference results.
const sources = {
  "adapter/rl": ["rl", "reinforcement", "train", "evaluate", "model_contract", "sft_data"],
  "adapter/train": ["train", "model_contract", "sft_data"],
  "adapter/abliterate": ["abliterate", "model_contract"],
  "decision/train": ["train", "common"],
  "adapter/evaluate": ["evaluate", "model_contract"],
  "foundation/tokenize": ["train_tokenizer", "common", "data"],
  "foundation/pretrain": ["pretrain", "checkpoint", "common", "data", "model"],
  "foundation/finetune": ["finetune", "common", "data", "model"],
  "foundation/rl": ["rl", "common", "data", "model"],
  "foundation/evaluate": ["evaluate", "common", "data", "model"],
} as const;

export async function workerFingerprint(worker: keyof typeof sources): Promise<string> {
  const engine = worker.split("/")[0];
  const project = join(localRuntimePackageRoot(import.meta.url), "training", engine);
  const extraFiles = engine === "adapter" ? ["src/model_profiles.json"] : [];
  const files = [
    "../memory_guard.py",
    "pyproject.toml",
    "uv.lock",
    ...extraFiles,
    ...sources[worker].map(name => "src/" + name + ".py"),
  ];
  const hashes = await Promise.all(files.map(async file =>
    [file, await sha256File(join(project, file))]));
  return createHash("sha256").update(JSON.stringify([worker, hashes])).digest("hex");
}
