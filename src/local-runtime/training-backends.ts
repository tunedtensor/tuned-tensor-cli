import { createHash } from "node:crypto";
import { buildBundledPythonCommand } from "./process-runner.js";
import { workerFingerprint } from "./worker-fingerprint.js";

/**
 * Trusted build-time implementations write to the job's designated outputs.
 * The runner retains the split, placement, validation, evaluation and publication.
 */
export interface TrainingBackend<Job> {
  readonly id: string;
  readonly supportsAws?: boolean;
  displayCommand?(): string[];
  /** Digest the implementation and its dependencies, including the output protocol. */
  fingerprint(): Promise<string>;
  train(job: Job): Promise<void>;
}

export interface TrainerIdentity {
  readonly id: string;
  readonly sha256: string;
}

export interface AdapterJob {
  readonly logPath: string;
  readonly trainPath: string;
  readonly modelDir: string;
  readonly outputDir: string;
  readonly baseModelPath?: string;
  readonly hyperparameters: Readonly<Record<string, string>>;
  readonly shouldCancel?: () => boolean | Promise<boolean>;
  runPython(command: ReturnType<typeof buildBundledPythonCommand>): Promise<void>;
}

export interface StepJob<Entry extends string> {
  readonly configPath: string;
  readonly modelDir: string;
  readonly metricsPath: string;
  runPython(entrypoint: Entry): Promise<void>;
}

export type FoundationStage = "pretrain" | "finetune" | "rl";
type TrainingJobs = {
  adapter: AdapterJob;
  adapterRl: AdapterJob;
  adapterAbliteration: AdapterJob;
  adapterGameRl: AdapterJob;
  decision: StepJob<"train.py">;
} & { [K in FoundationStage]: StepJob<`${K}.py`> };

export type TrainingBackends = { readonly [K in keyof TrainingJobs]: TrainingBackend<TrainingJobs[K]> };

function foundation<K extends FoundationStage>(stage: K): TrainingBackend<StepJob<`${K}.py`>> {
  return {
    id: "foundation-" + stage, supportsAws: true,
    fingerprint: () => workerFingerprint(`foundation/${stage}`),
    train: job => job.runPython(`${stage}.py`),
  };
}

function peftTrainer(id: string, worker: "train" | "rl" | "abliterate" | "game_rl"): TrainingBackend<AdapterJob> {
  const command = () => buildBundledPythonCommand(`${worker}.py`);
  return {
    id, supportsAws: worker === "train",
    fingerprint: () => workerFingerprint(`adapter/${worker}`),
    displayCommand: () => command().displayCommand,
    train: job => job.runPython(command()),
  };
}

const bundled: TrainingBackends = {
  adapter: peftTrainer("transformers-peft", "train"),
  adapterRl: peftTrainer("peft-rl", "rl"),
  adapterAbliteration: peftTrainer("peft-abliteration", "abliterate"),
  adapterGameRl: peftTrainer("peft-game-rl", "game_rl"),
  decision: {
    id: "laya",
    fingerprint: () => workerFingerprint("decision/train"),
    train: job => job.runPython("train.py"),
  },
  pretrain: foundation("pretrain"),
  finetune: foundation("finetune"),
  rl: foundation("rl"),
};

// One implementation per task. No executable selection from specs or model files.
export const trainingBackends: TrainingBackends = { ...bundled };

export async function resolveTrainer<K extends keyof TrainingJobs>(
  task: K, registry: TrainingBackends = trainingBackends, aws = false,
) {
  const backend = registry[task];
  if (!backend || typeof backend.id !== "string" || !/^[a-z0-9][a-z0-9._-]*$/.test(backend.id)
    || typeof backend.train !== "function" || typeof backend.fingerprint !== "function") {
    throw new Error(`Invalid or missing training backend for ${task}.`);
  }
  if (aws && !backend.supportsAws) throw new Error(`Trainer ${backend.id} does not support AWS execution.`);
  const { id } = backend;
  const train = backend.train.bind(backend);
  const digest = await backend.fingerprint();
  if (typeof digest !== "string" || !/^[a-f0-9]{64}$/.test(digest)) {
    throw new Error(`Invalid fingerprint for trainer ${id}.`);
  }
  // Preserve existing cache and recovery keys only for the original bundled workers.
  const sha256 = backend === bundled[task] ? digest
    : createHash("sha256").update(JSON.stringify([task, id, digest])).digest("hex");
  return {
    identity: { id, sha256 },
    displayCommand: backend.displayCommand?.(),
    train: (job: TrainingJobs[K]) => train(job),
  };
}

export type ResolvedTrainer<K extends keyof TrainingJobs> = Awaited<ReturnType<typeof resolveTrainer<K>>>;
