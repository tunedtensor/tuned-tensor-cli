import { createHash } from "node:crypto";
import { resolveTrainer, type AdapterJob, type ResolvedTrainer } from "./training-backends.js";
import { sha256Path } from "./audit.js";
import { assertUsableModelArtifact, resolveTrainingModel } from "./model-registry.js";
import { runGpuProcess, gpuBaseModelPath } from "./gpu-executor.js";
import { access, lstat, mkdir, readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { isEnvironmentRl, type FineTuneRunRequest, type LocalRunnerConfig, type TrainingReport } from "./contracts.js";
import type { RunArtifacts } from "./artifacts.js";
import { copyDatasetToTrainingChannel, fileUri, writeJson } from "./artifacts.js";
import {
  ProcessCancelledError,
  runLoggedProcess,
  withBundledPythonEnvironment,
} from "./process-runner.js";
import { reportInBackground, type LocalRunReporter } from "./run-reporter.js";
import {
  minimalMachineLearningEnvironment,
  withOfflineHuggingFaceCacheEnvironment,
} from "./huggingface-cache.js";
import { verifyLocalBaseModel } from "./prefetch.js";

export function buildTrainingHyperparameters(
  request: FineTuneRunRequest,
  options: { baseModelRevision?: string } = {},
): Record<string, string> {
  const model = resolveTrainingModel(request.spec_snapshot.base_model);
  const hyper = request.hyperparameters;
  return {
    base_model: model.id,
    model_loader: model.modelLoader,
    ...(options.baseModelRevision ? { base_model_revision: options.baseModelRevision } : {}),
    n_epochs: String(hyper.n_epochs),
    seed: String(hyper.seed ?? 42),
    learning_rate: String(hyper.learning_rate ?? model.defaultLearningRate),
    per_device_train_batch_size: String(hyper.batch_size ?? model.defaultPerDeviceBatchSize),
    gradient_accumulation_steps: String(
      hyper.gradient_accumulation_steps ?? model.defaultGradientAccumulationSteps,
    ),
    lora_rank: String(hyper.lora_rank ?? model.defaultLoraRank),
    lora_alpha: String(hyper.lora_alpha ?? model.defaultLoraAlpha),
    lora_dropout: String(hyper.lora_dropout ?? model.defaultLoraDropout),
    max_seq_length: String(hyper.max_seq_length ?? model.defaultMaxSeqLength),
    lora_target_modules: Array.isArray(model.loraTargetModules)
      ? model.loraTargetModules.join(",")
      : model.loraTargetModules,
    gradient_checkpointing: String(model.gradientCheckpointing),
    ...(hyper.abliteration ? {
      abliteration_harmless_dataset: hyper.abliteration.harmless_dataset,
      abliteration_strength: String(hyper.abliteration.strength),
      abliteration_max_prompts: String(hyper.abliteration.max_prompts),
      abliteration_batch_size: String(hyper.abliteration.batch_size),
      abliteration_pool_reasoning: String(hyper.abliteration.pool_reasoning),
      abliteration_auto_layers: String(hyper.abliteration.auto_layers),
      abliteration_norm_preserving: String(hyper.abliteration.norm_preserving),
      abliteration_kl_eval_prompts: String(hyper.abliteration.kl_eval_prompts),
      ...(hyper.abliteration.min_layer !== undefined ? { abliteration_min_layer: String(hyper.abliteration.min_layer) } : {}),
      ...(hyper.abliteration.max_layer !== undefined ? { abliteration_max_layer: String(hyper.abliteration.max_layer) } : {}),
    } : {}),
    ...(isEnvironmentRl(hyper.rl) ? {
      rl_environment: hyper.rl.environment,
      rl_algorithm: hyper.rl.algorithm,
      rl_steps: String(hyper.rl.steps),
      rl_group_size: String(hyper.rl.group_size),
      rl_learning_rate: String(hyper.rl.learning_rate),
      rl_kl_beta: String(hyper.rl.kl_beta),
      rl_max_new_tokens: String(hyper.rl.max_new_tokens),
      rl_temperature: String(hyper.rl.temperature),
      rl_self_play_ratio: String(hyper.rl.self_play_ratio),
      rl_eval_games: String(hyper.rl.eval_games),
    } : {}),
  };
}

async function pathExists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

export interface TrainingProgressSnapshot {
  percent?: number;
  step?: number;
  total_steps?: number;
  elapsed?: string;
  eta?: string;
  rate?: string;
  loss?: number;
  grad_norm?: number;
  learning_rate?: number;
  epoch?: number;
}

function numberFromMetric(value: string | undefined): number | undefined {
  if (!value) return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

export function parseTrainingProgressLine(line: string): TrainingProgressSnapshot | null {
  // Transformers uses tqdm while loading checkpoint shards. Those counters
  // describe model startup, not optimizer steps, and previously appeared as
  // misleading "Training progress 320/320" events.
  if (/loading (?:checkpoint )?shards|loading weights/i.test(line)) return null;
  const snapshot: TrainingProgressSnapshot = {};
  const metricMatches = [...line.matchAll(/'([^']+)':\s*'([^']*)'/g)];
  for (const match of metricMatches) {
    const key = match[1];
    const value = numberFromMetric(match[2]);
    if (value === undefined) continue;
    if (key === "loss") snapshot.loss = value;
    if (key === "grad_norm") snapshot.grad_norm = value;
    if (key === "learning_rate") snapshot.learning_rate = value;
    if (key === "epoch") {
      snapshot.epoch = value;
      snapshot.percent = Math.max(0, Math.min(100, Math.round(value * 100)));
    }
  }

  const progress = line.match(/(\d+)%\|[^|]*\|\s*(\d+)\/(\d+)\s*\[([^<,\]]+)(?:<([^,\]]+))?,\s*([^\]]+)\]/);
  if (progress) {
    snapshot.percent = Number(progress[1]);
    snapshot.step = Number(progress[2]);
    snapshot.total_steps = Number(progress[3]);
    snapshot.elapsed = progress[4]?.trim();
    snapshot.eta = progress[5]?.trim();
    snapshot.rate = progress[6]?.trim();
  }

  return Object.keys(snapshot).length > 0 ? snapshot : null;
}

export function createTrainingProgressForwarder(reporter?: LocalRunReporter): (line: string) => void {
  let lastPercent = -1;
  let lastStep = -1;
  let lastEmittedAt = 0;
  let latestMetrics: TrainingProgressSnapshot = {};

  return (line: string) => {
    const parsed = parseTrainingProgressLine(line);
    if (!parsed) return;
    latestMetrics = { ...latestMetrics, ...parsed };
    const percent = latestMetrics.percent;
    const step = latestMetrics.step;
    const totalSteps = latestMetrics.total_steps;
    const now = Date.now();
    const shouldEmit = Boolean(reporter?.onEvent)
      && (
        (percent !== undefined && (percent >= lastPercent + 5 || percent === 100))
        || (step !== undefined && totalSteps !== undefined && step === totalSteps && step !== lastStep)
        || now - lastEmittedAt > 30_000
      );
    if (!shouldEmit) return;

    lastEmittedAt = now;
    if (percent !== undefined) lastPercent = percent;
    if (step !== undefined) lastStep = step;
    reportInBackground(() => reporter?.onEvent?.({
      stage: "training",
      status: "running",
      message: step !== undefined && totalSteps !== undefined
        ? `Training progress ${step}/${totalSteps}${percent !== undefined ? ` (${percent}%)` : ""}.`
        : `Training progress${percent !== undefined ? ` ${percent}%` : ""}.`,
      details: latestMetrics as Record<string, unknown>,
    }));
  };
}

interface AdapterStage {
  trainer?: ResolvedTrainer<"adapter"> | ResolvedTrainer<"adapterRl"> | ResolvedTrainer<"adapterAbliteration"> | ResolvedTrainer<"adapterEnvRl">;
  request: FineTuneRunRequest;
  artifacts: RunArtifacts;
  config: LocalRunnerConfig;
  baseModelRevision?: string;
  reporter?: LocalRunReporter;
  shouldCancel?: () => boolean | Promise<boolean>;
}

/** Keep the supervised checkpoint separate. Only the final phase is registered. */
export async function launchProcessTraining(args: AdapterStage & {
  reinforcement?: ResolvedTrainer<"adapterRl">;
}): Promise<TrainingReport> {
  const { reinforcement, artifacts } = args;
  const rl = args.request.hyperparameters.rl;
  if (!rl || isEnvironmentRl(rl) || args.config.dryRun) return runPhase(args);
  if (!reinforcement || args.config.gpu) throw new Error("Adapter RL requires a local RL trainer.");

  const dir = join(artifacts.trainingDir, "sft");
  const modelDir = join(dir, "model");
  const outputDir = join(dir, "output");
  await mkdir(modelDir, { recursive: true });
  await mkdir(outputDir, { recursive: true });
  const first = await runPhase({ ...args, artifacts: {
    ...artifacts, trainingModelDir: modelDir, trainingOutputDir: outputDir,
    trainingConfigDir: join(dir, "config"), trainingLog: join(dir, "training.log"),
  } });
  if (!first.model_artifact_uri) throw new Error("Missing supervised adapter.");
  const { path, uri } = await assertUsableModelArtifact(first.model_artifact_uri);
  const supervised = { ...first, model_artifact_uri: uri, sha256: await sha256Path(path) };
  await args.reporter?.onEvent?.({ stage: "training", status: "running",
    message: `Reinforcing the supervised adapter with ${rl.algorithm} and ${rl.reward} for ${rl.steps} steps.` });
  if (await args.shouldCancel?.()) throw new ProcessCancelledError("Cancelled before reinforcement.");
  const final = await runPhase({ ...args, trainer: reinforcement }, {
    rl_adapter: path, rl_algorithm: rl.algorithm, rl_reward: rl.reward,
    rl_steps: String(rl.steps), rl_max_new_tokens: String(rl.max_new_tokens), rl_learning_rate: String(rl.learning_rate),
  });
  const metrics = final.metrics;
  if (!metrics || metrics.algorithm !== rl.algorithm || metrics.reward !== rl.reward || metrics.steps !== rl.steps
    || typeof metrics.mean_reward !== "number" || !(metrics.mean_reward >= 0 && metrics.mean_reward <= 1)) {
    throw new Error("RL metrics do not match the requested algorithm, reward and training steps.");
  }
  if (await sha256Path(path) !== supervised.sha256) throw new Error("RL changed the supervised checkpoint.");
  return { ...final, supervised };
}

async function runPhase(args: AdapterStage, settings: Record<string, string> = {}): Promise<TrainingReport> {
  const { request, artifacts, config } = args;
  const trainer = args.trainer ?? await resolveTrainer("adapter", undefined, !!config.gpu);
  const jobName = `tt-local-${request.run_id}`;
  await mkdir(artifacts.trainingDir, { recursive: true });
  const trainPath = await copyDatasetToTrainingChannel(artifacts);
  const hyperparameters = { ...buildTrainingHyperparameters(request, { baseModelRevision: args.baseModelRevision }), ...settings };
  await writeJson(join(artifacts.trainingConfigDir, "hyperparameters.json"), hyperparameters);

  const report = {
    trainer: trainer.identity,
    training_job_name: jobName,
    model_artifact_uri: fileUri(artifacts.trainingModelDir),
    base_model_artifact_uri: config.paths.baseModel ? fileUri(config.paths.baseModel) : undefined,
    log_uri: fileUri(artifacts.trainingLog),
    exit_code: 0,
  };
  if (config.dryRun) {
    await writeFile(artifacts.trainingLog, "Dry run enabled. Training process was not launched.\n", "utf8");
    return { ...report, provider: "local-uv", metrics: { dry_run: true }, command: trainer.displayCommand };
  }

  if (config.paths.modelCache) await mkdir(resolve(config.paths.modelCache), { recursive: true });
  if (config.paths.baseModel) {
    await verifyLocalBaseModel(
      resolve(config.paths.baseModel),
      request.spec_snapshot.base_model,
      config.paths.modelCache,
    );
  }

  let command: string[] | undefined;
  await trainer.train({
    trainPath, hyperparameters, logPath: artifacts.trainingLog, modelDir: artifacts.trainingModelDir, outputDir: artifacts.trainingOutputDir,
    baseModelPath: config.paths.baseModel, shouldCancel: args.shouldCancel,
    async runPython(entrypoint) {
      command = entrypoint.displayCommand;
      // Recovery lives outside trainingDir, which is rebuilt before each attempt.
      const recovery = trainer.identity.id === "transformers-peft"
        ? join(artifacts.runDir, "recovery", createHash("sha256")
          .update(JSON.stringify([trainer.identity, hyperparameters, await sha256Path(trainPath)]))
          .digest("hex"))
        : undefined;
      await runAdapterProcess(args, entrypoint, recovery);
    },
  });
  if (config.gpu && !command) throw new Error("AWS adapter training must use the GPU executor.");
  if (!command && !await pathExists(artifacts.trainingLog)) {
    await writeFile(artifacts.trainingLog, `Local trainer ${trainer.identity.id} completed.\n`, "utf8");
  }
  const metricsPath = join(artifacts.trainingModelDir, "training-metrics.json");
  if (!(await lstat(metricsPath)).isFile()) throw new Error("Expected a regular training-metrics.json file.");
  const metrics = JSON.parse(await readFile(metricsPath, "utf8"));
  if (!metrics || typeof metrics !== "object" || Array.isArray(metrics)
    || !Object.keys(metrics).length || "dry_run" in metrics || ("ok" in metrics && metrics.ok !== true)) {
    throw new Error("Invalid training-metrics.json from adapter trainer.");
  }
  const modelTarPath = join(artifacts.trainingOutputDir, "model.tar.gz");
  const modelUri = await pathExists(modelTarPath)
    ? fileUri(modelTarPath)
    : fileUri(artifacts.trainingModelDir);
  await args.reporter?.onEvent?.({
    stage: "training",
    status: "running",
    message: "Training process completed.",
    details: {
      exit_code: 0,
      model_artifact_uri: modelUri,
      log_path: artifacts.trainingLog,
      metrics,
    },
  });

  return {
    ...report, provider: config.gpu ? "aws-ssh" : command ? "local-uv" : "local",
    model_artifact_uri: modelUri, metrics, command,
  };
}

async function runAdapterProcess(args: AdapterStage, entrypoint: Parameters<AdapterJob["runPython"]>[0], recovery?: string) {
  const { request, artifacts, config } = args;
  const command = entrypoint.displayCommand;
  const inheritedEnv = minimalMachineLearningEnvironment(process.env);
  const childEnv: NodeJS.ProcessEnv = withBundledPythonEnvironment(
    withOfflineHuggingFaceCacheEnvironment({
      ...inheritedEnv,
      BACKEND: "local",
      TT_RECOVERY_DIR: recovery && resolve(recovery),
      SM_CHANNEL_TRAINING: resolve(artifacts.trainingInputDir),
      SM_CHANNEL_BASE_MODEL: config.paths.baseModel ? resolve(config.paths.baseModel) : undefined,
      SM_MODEL_DIR: resolve(artifacts.trainingModelDir),
      SM_OUTPUT_DIR: resolve(artifacts.trainingOutputDir),
      TT_HYPERPARAMETERS_PATH: resolve(artifacts.trainingConfigDir, "hyperparameters.json"),
    }, config.paths.modelCache),
  );
  for (const [key, value] of Object.entries(childEnv)) {
    if (value === undefined) delete childEnv[key];
  }

  const remoteBaseModel = config.gpu
    ? gpuBaseModelPath(config, request.spec_snapshot.base_model, args.baseModelRevision)
    : undefined;
  if (remoteBaseModel) childEnv.SM_CHANNEL_BASE_MODEL = remoteBaseModel;

  await args.reporter?.onEvent?.({
    stage: "training",
    status: "running",
    message: "Starting local training process.",
    details: {
      command,
      log_path: artifacts.trainingLog,
      model_dir: artifacts.trainingModelDir,
      output_dir: artifacts.trainingOutputDir,
    },
  });

  const forwardTrainingProgress = createTrainingProgressForwarder(args.reporter);
  const execute = config.gpu ? (processArgs: Parameters<typeof runLoggedProcess>[0]) => runGpuProcess({
    ...processArgs, gpu: config.gpu!, runtime: "adapter",
    files: [
      { path: artifacts.trainingInputDir, direction: "input", directory: true },
      { path: artifacts.trainingConfigDir, direction: "input", directory: true },
      { path: remoteBaseModel!, direction: "input", directory: true },
      { path: artifacts.trainingModelDir, direction: "output", directory: true },
      { path: artifacts.trainingOutputDir, direction: "output", directory: true },
      ...(recovery ? [{ path: recovery, direction: "both" as const, directory: true }] : []),
    ],
  }) : runLoggedProcess;
  const { exitCode } = await execute({
    command: entrypoint.command,
    commandArgs: entrypoint.commandArgs,
    env: childEnv,
    logPath: artifacts.trainingLog,
    reporter: args.reporter,
    stage: "training",
    onLine: (line) => forwardTrainingProgress(line),
    shouldCancel: args.shouldCancel,
  });

  if (exitCode !== 0) {
    throw new Error(`Training process exited with code ${exitCode}. See ${artifacts.trainingLog}.`);
  }
}
