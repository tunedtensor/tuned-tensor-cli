import { resolveTrainer, type TrainingBackends, type FoundationStage, type ResolvedTrainer, type TrainerIdentity } from "./training-backends.js";
import { runGpuProcess, type AwsGpuConfig, type GpuFile } from "./gpu-executor.js";
import { createHash, randomUUID } from "node:crypto";
import { chmod, lstat, mkdir, open, readdir, readFile, rename, rm } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { canonicalJson, sha256File, sha256Path } from "./audit.js";
import { DEFAULT_FOUNDATION_RUNS_DIR } from "../paths.js";
import type { LocalFoundationSpecFile } from "./contracts.js";
import { buildSystemMessage } from "./dataset.js";
import { localPathsOverlap } from "./local-project.js";
import {
  assertFoundationPlanSupported, assertFoundationSettingsMatch, FOUNDATION_OPERATIONS, type ExecutionPlan,
} from "../pipeline.js";
import { workerFingerprint } from "./worker-fingerprint.js";
import {
  buildFoundationPythonCommand,
  runLoggedProcess,
  withFoundationPythonEnvironment,
  type FoundationPythonEntrypoint,
} from "./process-runner.js";

export interface FoundationStepArtifact {
  path: string;
  sha256: string;
}

export interface FoundationStepResult {
  id: string;
  uses: string;
  metrics: Record<string, unknown>;
  trainer?: TrainerIdentity;
  artifacts: Record<string, FoundationStepArtifact>;
}

export interface FoundationPipelineResult {
  status: "succeeded";
  name?: string;
  report_path: string;
  steps: FoundationStepResult[];
}

export interface FoundationStepSpawnArgs {
  entrypoint: FoundationPythonEntrypoint;
  configPath: string;
  logPath: string;
  stepId: string;
  gpu?: AwsGpuConfig;
}

export type FoundationStepSpawn = (args: FoundationStepSpawnArgs) => Promise<void>;

interface ProducedArtifacts {
  tokenizer?: string;
  model?: string;
  report?: string;
}

const INSTRUCTION_CORPUS_VERSION = 1;

function isRef(value: unknown): value is { from: string } {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value)
    && typeof (value as { from?: unknown }).from === "string";
}

function resumeConfigMatches(
  previous: unknown,
  current: Record<string, unknown>,
  legacySystemPrompt: string,
): boolean {
  if (JSON.stringify(previous) === JSON.stringify(current)) return true;
  if (!previous || typeof previous !== "object" || Array.isArray(previous)) return false;
  const legacyInstruction = legacySystemPrompt.trim();
  if (!legacyInstruction || current.system_prompt !== legacyInstruction) return false;
  const migrated = { ...(previous as Record<string, unknown>) };
  if (migrated.system_prompt !== legacySystemPrompt) return false;
  migrated.system_prompt = legacyInstruction;
  return JSON.stringify(migrated) === JSON.stringify(current);
}

function parseRef(value: { from: string }): { stepId: string; kind: string } {
  const index = value.from.lastIndexOf(".");
  if (index <= 0) throw new Error(`Invalid artifact reference: ${value.from}`);
  return { stepId: value.from.slice(0, index), kind: value.from.slice(index + 1) };
}

/** Match training/foundation/src/data.py: explicit file or nested text/JSONL files.
 * Hash names and bytes, so same-size edits and preserved timestamps cannot hide changes. */
async function corpusFingerprint(root: string): Promise<string> {
  const digest = createHash("sha256");
  async function visit(path: string, name: string) {
    const info = await lstat(path);
    if (info.isSymbolicLink()) throw new Error(`Foundation corpus must not contain symbolic links: ${path}`);
    if (info.isDirectory()) {
      for (const entry of (await readdir(path)).sort()) {
        await visit(join(path, entry), name ? name + "/" + entry : entry);
      }
    } else if (!name || /\.(txt|jsonl)$/i.test(name)) {
      if (!info.isFile()) throw new Error(`Expected a regular corpus file: ${path}`);
      digest.update(JSON.stringify([name, await sha256File(path)]));
    }
  }
  await visit(root, "");
  return digest.digest("hex");
}

async function foundationInputs(spec: LocalFoundationSpecFile, plan: ExecutionPlan, registry: TrainingBackends | undefined, aws: boolean) {
  const trainers = new Map<string, ResolvedTrainer<FoundationStage>>();
  const used = new Set(plan.steps.map(step => step.uses));
  const workers = await Promise.all(FOUNDATION_OPERATIONS.filter(op => used.has(op))
    .map(async op => {
      if (op === "tokenize" || op === "evaluate") return [op, await workerFingerprint(`foundation/${op}`)] as const;
      const trainer = await resolveTrainer(op, registry, aws);
      trainers.set(op, trainer);
      return [op, trainer.identity.sha256] as const;
    }));
  const { corpus_path, validation_path } = spec.foundation;
  const usesValidation = plan.steps.some(step => step.uses === "evaluate" && (step.with.evaluator ?? "bpb") === "bpb");
  const inputs = {
    workers: Object.fromEntries(workers),
    corpus: corpus_path && (used.has("tokenize") || used.has("pretrain")) ? await corpusFingerprint(corpus_path) : null,
    validation: validation_path && usesValidation ? await corpusFingerprint(validation_path) : null,
  };
  return { inputs, trainers };
}

async function makePrivateTree(path: string): Promise<void> {
  const info = await lstat(path);
  if (info.isSymbolicLink()) {
    throw new Error(`Foundation artifacts must not contain symbolic links: ${path}`);
  }
  if (info.isDirectory()) {
    await chmod(path, 0o700);
    for (const name of await readdir(path)) {
      await makePrivateTree(join(path, name));
    }
    return;
  }
  if (info.isFile()) {
    await chmod(path, 0o600);
    return;
  }
  throw new Error(`Foundation artifacts must contain only regular files and directories: ${path}`);
}

async function readRequiredJsonObject(
  path: string,
  description: string,
): Promise<Record<string, unknown>> {
  let content: string;
  try {
    content = await readFile(path, "utf8");
  } catch (error) {
    throw new Error(`${description} is missing or unreadable: ${path}`, { cause: error });
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(content) as unknown;
  } catch (error) {
    throw new Error(`${description} is not valid JSON: ${path}`, { cause: error });
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`${description} must be a JSON object: ${path}`);
  }
  return parsed as Record<string, unknown>;
}

async function writePrivateTextAtomic(path: string, content: string): Promise<void> {
  const temporary = join(dirname(path), `.${basename(path)}.${randomUUID()}.tmp`);
  const file = await open(temporary, "wx", 0o600);
  let closed = false;
  try {
    await file.chmod(0o600);
    await file.writeFile(content, "utf8");
    await file.sync();
    await file.close();
    closed = true;
    await rename(temporary, path);
  } finally {
    if (!closed) await file.close().catch(() => undefined);
    await rm(temporary, { force: true }).catch(() => undefined);
  }
}

async function artifactFor(path: string): Promise<FoundationStepArtifact> {
  return { path, sha256: await sha256Path(path) };
}

async function requireRegularNonemptyFile(path: string, description: string): Promise<void> {
  let info;
  try {
    info = await lstat(path);
  } catch (error) {
    throw new Error(`${description} is missing: ${path}`, { cause: error });
  }
  if (info.isSymbolicLink() || !info.isFile() || info.size === 0) {
    throw new Error(`${description} must be a non-empty regular file: ${path}`);
  }
}

function requirePositiveIntegerFields(
  value: Record<string, unknown>,
  fields: string[],
  description: string,
): void {
  for (const field of fields) {
    if (!Number.isInteger(value[field]) || Number(value[field]) <= 0) {
      throw new Error(`${description}.${field} must be a positive integer.`);
    }
  }
}

function stepConfig(step: ExecutionPlan["steps"][number]): Record<string, unknown> {
  if (step.uses === "train") return {};
  if (step.uses === "tokenize") return { ...(step.with ?? {}) };
  return { ...step.with };
}

export async function defaultFoundationSpawn(args: FoundationStepSpawnArgs): Promise<void> {
  const launched = buildFoundationPythonCommand(args.entrypoint, ["--config", args.configPath]);
  const execute = args.gpu && args.entrypoint !== "train_tokenizer.py"
    ? async (processArgs: Parameters<typeof runLoggedProcess>[0]) => {
      const document = await readRequiredJsonObject(args.configPath, "Foundation GPU config");
      const files: GpuFile[] = [{ path: args.configPath, direction: "input" }];
      const pathKeys = ["tokenizer_dir", "model_dir", "corpus_path", "validation_path", "output_dir", "work_dir", "checkpoint_backup_dir"];
      for (const key of pathKeys) {
        if (typeof document[key] !== "string") continue;
        files.push({ path: document[key],
          direction: ["output_dir", "work_dir", "checkpoint_backup_dir"].includes(key) ? "both" : "input",
          directory: key.endsWith("_dir") || (await lstat(document[key])).isDirectory() });
      }
      return runGpuProcess({ ...processArgs, gpu: args.gpu!, runtime: "foundation", files,
        document: { path: args.configPath, value: document, pathKeys } });
    } : runLoggedProcess;
  const result = await execute({
    command: launched.command,
    commandArgs: launched.commandArgs,
    env: withFoundationPythonEnvironment(process.env),
    logPath: args.logPath,
    stage: args.stepId,
    shutdownGraceMs: 120_000,
    appendLog: true,
  });
  if (result.exitCode !== 0) {
    throw new Error(
      `Foundation step "${args.stepId}" failed (exit ${result.exitCode}).${result.stderr ? `\n${result.stderr}` : ""}`,
    );
  }
}

export async function runFoundationPipeline(args: {
  spec: LocalFoundationSpecFile;
  plan: ExecutionPlan;
  specPath: string;
  outputDir?: string;
  resume?: boolean;
  spawnStep?: FoundationStepSpawn;
  trainers?: TrainingBackends;
  gpu?: AwsGpuConfig;
}): Promise<FoundationPipelineResult> {
  assertFoundationPlanSupported(args.spec, args.plan);
  assertFoundationSettingsMatch(args.spec.foundation, args.plan);
  const outputDir = resolve(
    args.outputDir ?? (args.spec.runtime?.artifactRoot
      ? join(resolve(dirname(args.specPath), args.spec.runtime.artifactRoot), "foundation-runs", randomUUID())
      : join(dirname(resolve(args.specPath)), DEFAULT_FOUNDATION_RUNS_DIR, randomUUID())),
  );
  if (args.gpu && args.spec.foundation.checkpoint_backup_dir
    && localPathsOverlap(outputDir, args.spec.foundation.checkpoint_backup_dir)) {
    throw new Error("AWS checkpoint_backup_dir must be separate from the foundation run directory; overlapping backups can overwrite returned checkpoints.");
  }
  let outputExists = false;
  try {
    const outputInfo = await lstat(outputDir);
    if (!args.resume) {
      throw new Error(`Foundation output directory already exists; pass --resume ${outputDir} to recover it.`);
    }
    if (outputInfo.isSymbolicLink()) {
      throw new Error(`Foundation resume directory must not be a symbolic link: ${outputDir}`);
    }
    if (!outputInfo.isDirectory()) {
      throw new Error(`Foundation resume path must be a directory: ${outputDir}`);
    }
    outputExists = true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
  const { inputs, trainers } = await foundationInputs(args.spec, args.plan, args.trainers, !!args.gpu);
  if (!outputExists) await mkdir(outputDir, { recursive: true, mode: 0o700 });
  await makePrivateTree(outputDir);
  const workflowPath = join(outputDir, "resolved-workflow.json");
  const workflow = { spec: args.spec, plan: args.plan, inputs };
  if (outputExists && (await readdir(outputDir)).length) {
    const previous = await readRequiredJsonObject(workflowPath, "Foundation resume record");
    const recorded = previous.inputs as Partial<typeof inputs> | undefined;
    if (!recorded) {
      throw new Error("This run lacks input and worker fingerprints. Use its original TT version or a new run directory.");
    }
    for (const key of ["corpus", "validation"] as const) {
      if (recorded[key] !== inputs[key]) {
        throw new Error(`Foundation ${key} data changed. Use a new run directory.`);
      }
    }
    for (const [operation, hash] of Object.entries(inputs.workers)) {
      if (recorded.workers?.[operation] !== hash) {
        throw new Error(`Foundation ${operation} worker changed. Use a new run directory.`);
      }
    }
    if (canonicalJson(previous) !== canonicalJson(workflow)) {
      throw new Error("Foundation workflow configuration changed; resume requires the original resolved workflow.");
    }
  } else {
    // Record before launch so an interrupted pretrain gets the same checks as a completed one.
    await writePrivateTextAtomic(workflowPath, `${JSON.stringify(workflow, null, 2)}\n`);
  }
  const spawnStep = args.spawnStep ?? defaultFoundationSpawn;
  const produced = new Map<string, ProducedArtifacts>();
  const steps: FoundationStepResult[] = [];
  const examples = args.spec.examples.map((example) => ({ input: example.input, output: example.output }));
  const systemInstruction = buildSystemMessage(args.spec);
  const hp = args.spec.foundation;
  let tokenizerDir: string | undefined;
  let modelDir: string | undefined;
  let upstreamExecuted = false;

  const resolveKind = (stepId: string, kind: string): string => {
    const path = produced.get(stepId)?.[kind as keyof ProducedArtifacts];
    if (!path) throw new Error(`Step ${stepId} did not produce ${kind}.`);
    return path;
  };

  const resolveFrom = (value: unknown, kind: string, fallback?: string): string => {
    if (isRef(value)) return resolveKind(parseRef(value).stepId, parseRef(value).kind);
    if (fallback) return fallback;
    throw new Error(`Missing ${kind} artifact.`);
  };

  for (const step of args.plan.steps) {
    const stepDir = join(outputDir, step.id);
    const output = join(stepDir, "output");
    await mkdir(stepDir, { recursive: true, mode: 0o700 });
    await chmod(stepDir, 0o700);
    await mkdir(output, { recursive: true, mode: 0o700 });
    await chmod(output, 0o700);
    const configPath = join(stepDir, "config.json");
    const logPath = join(stepDir, "step.log");
    const metricsPath = join(output, "metrics.json");
    const completionPath = join(stepDir, "completion.json");
    const fields = stepConfig(step);
    let config: Record<string, unknown>;

    if (step.uses === "tokenize") {
      config = {
        output_dir: output,
        vocab_size: fields.vocabSize ?? hp.vocab_size,
        max_chars: hp.tokenizer_max_chars ?? fields.maxChars ?? hp.max_chars,
        corpus_path: hp.corpus_path,
        ...(hp.corpus_path ? { instruction_corpus_version: INSTRUCTION_CORPUS_VERSION } : {}),
        system_prompt: systemInstruction,
        examples,
      };
    } else if (step.uses === "pretrain") {
      tokenizerDir = resolveFrom(fields.tokenizer, "tokenizer", tokenizerDir);
      config = {
        tokenizer_dir: tokenizerDir,
        output_dir: output,
        work_dir: join(stepDir, "recovery"),
        depth: fields.depth ?? hp.depth,
        steps: fields.steps ?? hp.pretrain_steps,
        batch_size: fields.batchSize ?? hp.batch_size,
        sequence_length: fields.sequenceLength ?? hp.sequence_length,
        nproc_per_node: fields.nprocPerNode ?? hp.nproc_per_node,
        max_chars: hp.max_chars,
        corpus_path: hp.corpus_path,
        ...(hp.corpus_path ? { instruction_corpus_version: INSTRUCTION_CORPUS_VERSION } : {}),
        seed: hp.seed,
        learning_rate: hp.learning_rate,
        weight_decay: hp.weight_decay,
        warmup_steps: hp.warmup_steps,
        min_lr_ratio: hp.min_lr_ratio,
        gradient_accumulation_steps: hp.gradient_accumulation_steps,
        gradient_clip: hp.gradient_clip,
        bf16: hp.bf16,
        checkpoint_interval_steps: hp.checkpoint_interval_steps,
        checkpoint_interval_seconds: hp.checkpoint_interval_seconds,
        keep_checkpoints: hp.keep_checkpoints,
        log_interval_steps: hp.log_interval_steps,
        checkpoint_backup_dir: hp.checkpoint_backup_dir,
        resume: true,
        system_prompt: systemInstruction,
        examples,
      };
    } else if (step.uses === "finetune") {
      modelDir = resolveFrom(fields.model, "model", modelDir);
      config = {
        model_dir: modelDir,
        tokenizer_dir: tokenizerDir,
        output_dir: output,
        steps: fields.steps ?? hp.finetune_steps,
        batch_size: fields.batchSize ?? hp.batch_size,
        sequence_length: hp.sequence_length,
        system_prompt: systemInstruction,
        examples,
      };
    } else if (step.uses === "rl") {
      modelDir = resolveFrom(fields.model, "model", modelDir);
      config = {
        model_dir: modelDir,
        tokenizer_dir: tokenizerDir,
        output_dir: output,
        steps: fields.steps ?? hp.rl_steps,
        system_prompt: systemInstruction,
        examples,
      };
    } else if (step.uses === "evaluate") {
      modelDir = resolveFrom(fields.model, "model", modelDir);
      config = {
        evaluator: fields.evaluator ?? "bpb",
        model_dir: modelDir,
        tokenizer_dir: tokenizerDir,
        output_dir: output,
        sequence_length: hp.sequence_length,
        max_chars: hp.max_chars,
        validation_path: hp.validation_path,
        system_prompt: systemInstruction,
        examples,
      };
    } else {
      throw new Error(`Foundation runner does not implement ${step.uses} (step ${step.id}).`);
    }

    if ((step.uses === "finetune" || step.uses === "rl" || step.uses === "evaluate") && !tokenizerDir) {
      throw new Error(`Step ${step.id} needs a tokenizer from an earlier tokenize step.`);
    }

    const trainer = trainers.get(step.uses);
    let completedStep = false;
    if (args.resume) {
      try {
        const previousConfig = JSON.parse(await readFile(configPath, "utf8")) as unknown;
        // beta.6 persisted only the raw system_prompt. Accept that exact legacy
        // shape without rewriting completed state; interrupted stages are
        // rewritten below with the compiled instruction before they run.
        if (!resumeConfigMatches(previousConfig, config, args.spec.system_prompt)) {
          throw new Error(
            `Foundation step "${step.id}" configuration changed; resume requires the original spec and pipeline.`,
          );
        }
        if (!upstreamExecuted) {
          await lstat(metricsPath);
          await lstat(completionPath);
          completedStep = true;
        }
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      }
    }
    if (!completedStep) {
      await writePrivateTextAtomic(configPath, `${JSON.stringify(config, null, 2)}\n`);
      const runPython = (entrypoint: FoundationPythonEntrypoint) =>
        spawnStep({ entrypoint, configPath, logPath, stepId: step.id, ...(args.gpu ? { gpu: args.gpu } : {}) });
      if (step.uses === "tokenize") await runPython("train_tokenizer.py");
      else if (step.uses === "evaluate") await runPython("evaluate.py");
      else if (trainer) await trainer.train({ configPath, modelDir: output, metricsPath, runPython });
      else throw new Error(`Missing trainer for ${step.uses}.`);
      upstreamExecuted = true;
    }
    await makePrivateTree(stepDir);

    const metrics = await readRequiredJsonObject(
      metricsPath,
      `Foundation step "${step.id}" metrics`,
    );
    if (metrics.ok !== true) {
      throw new Error(`Foundation step "${step.id}" metrics must report ok: true.`);
    }
    const artifacts: Record<string, FoundationStepArtifact> = {};
    const record: ProducedArtifacts = {};
    if (step.uses === "tokenize") {
      const tokenizerPath = join(output, "tokenizer.json");
      await requireRegularNonemptyFile(tokenizerPath, `Foundation step "${step.id}" tokenizer.json`);
      await readRequiredJsonObject(tokenizerPath, `Foundation step "${step.id}" tokenizer.json`);
      record.tokenizer = output;
      tokenizerDir = output;
      artifacts.tokenizer = await artifactFor(output);
    } else if (step.uses === "pretrain" || step.uses === "finetune" || step.uses === "rl") {
      const modelPath = join(output, "model.safetensors");
      const modelConfigPath = join(output, "config.json");
      await requireRegularNonemptyFile(modelPath, `Foundation step "${step.id}" model.safetensors`);
      const modelConfig = await readRequiredJsonObject(
        modelConfigPath,
        `Foundation step "${step.id}" config.json`,
      );
      requirePositiveIntegerFields(
        modelConfig,
        ["depth", "width", "heads", "vocab_size", "sequence_length"],
        `Foundation step "${step.id}" config.json`,
      );
      record.model = output;
      modelDir = output;
      artifacts.model = await artifactFor(output);
    } else if (step.uses === "evaluate") {
      const reportPath = join(output, "report.json");
      const stepReport = await readRequiredJsonObject(
        reportPath,
        `Foundation step "${step.id}" report.json`,
      );
      if (stepReport.ok !== true) {
        throw new Error(`Foundation step "${step.id}" report.json must report ok: true.`);
      }
      record.report = reportPath;
      artifacts.report = await artifactFor(reportPath);
    }
    const completion = {
      version: 1,
      config_sha256: await sha256Path(configPath),
      metrics_sha256: await sha256Path(metricsPath),
      artifacts,
    };
    if (completedStep) {
      const previousCompletion = await readRequiredJsonObject(
        completionPath,
        `Foundation step "${step.id}" completion manifest`,
      );
      if (JSON.stringify(previousCompletion) !== JSON.stringify(completion)) {
        throw new Error(
          `Foundation step "${step.id}" integrity changed after completion; use a new run directory.`,
        );
      }
    } else {
      await writePrivateTextAtomic(completionPath, `${JSON.stringify(completion, null, 2)}\n`);
    }
    produced.set(step.id, record);
    steps.push({ id: step.id, uses: step.uses, metrics, artifacts, ...(trainer && { trainer: trainer.identity }) });
  }

  const report = {
    status: "succeeded" as const,
    ...(args.plan.name ? { name: args.plan.name } : {}),
    spec: args.specPath,
    steps,
  };
  const reportPath = join(outputDir, "report.json");
  await writePrivateTextAtomic(reportPath, `${JSON.stringify(report, null, 2)}\n`);
  return {
    status: "succeeded",
    ...(args.plan.name ? { name: args.plan.name } : {}),
    report_path: reportPath,
    steps,
  };
}
