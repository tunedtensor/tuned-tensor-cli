import { resolveTrainer, type TrainerIdentity, type TrainingBackends } from "./training-backends.js";
import { sha256Path } from "./audit.js";
import { randomUUID } from "node:crypto";
import { lstat, mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { DEFAULT_DECISION_RUNS_DIR } from "../paths.js";
import { assertDecisionPlanSupported, type ExecutionPlan } from "../pipeline.js";
import { fileUri } from "./artifacts.js";
import {
  decisionLabels,
  evalReportSchema,
  type DecisionQuestion,
  type EvalReport,
  type LocalDecisionSpecFile,
} from "./contracts.js";
import { buildSystemMessage } from "./dataset.js";
import { offlineExportEnvironment } from "./huggingface-cache.js";
import { classificationMetrics, latencyMetrics } from "./decision-metrics.js";
import { resolveDecisionModel } from "./decision-models.js";
import { compareEvalReports, deriveSampleSeed, splitSpecExamples } from "./evaluation.js";
import {
  buildDecisionPythonCommand,
  runLoggedProcess,
  withDecisionPythonEnvironment,
  type DecisionPythonEntrypoint,
} from "./process-runner.js";

export interface DecisionStepSpawnArgs {
  entrypoint: DecisionPythonEntrypoint;
  configPath: string;
  logPath: string;
  stepId: string;
  onProgress?: (message: string) => void;
}

export type DecisionStepSpawn = (args: DecisionStepSpawnArgs) => Promise<void>;

/** Keep each group on one side. Ungrouped specs retain their exact prior split. */
export function splitDecisionExamples<T>(examples: T[], groups: Array<string | undefined>, seed: number) {
  if (!groups.some(Boolean)) return splitSpecExamples(examples, seed);
  const unique = [...new Set(groups)];
  if (groups.length !== examples.length || unique.includes(undefined) || unique.length < 2) {
    throw new Error("Grouped decision examples require a group on every row and at least two distinct groups.");
  }
  const held = new Set(splitSpecExamples(unique, seed).holdout);
  return {
    train: examples.filter((_, i) => !held.has(groups[i])),
    holdout: examples.filter((_, i) => held.has(groups[i])),
  };
}

/** Calibration-aware metrics a label accuracy alone would hide. */
export interface DecisionMetrics extends ReturnType<typeof classificationMetrics> {
  performance: ReturnType<typeof latencyMetrics>;
  log_loss: number;
  brier: number;
  mean_confidence: number;
}

export interface DecisionStepResult {
  id: string;
  uses: string;
  model?: string;
  report?: EvalReport;
  decision_metrics?: DecisionMetrics;
  training?: Record<string, unknown>;
  trainer?: TrainerIdentity;
  comparison?: ReturnType<typeof compareEvalReports> & { log_loss_delta: number; brier_delta: number; macro_f1_delta: number };
}

export interface DecisionPipelineResult {
  status: "succeeded";
  engine: "decision";
  name?: string;
  run_dir: string;
  report_path: string;
  model_dir?: string;
  steps: DecisionStepResult[];
}

export interface Prediction {
  id: string;
  prediction: string;
  probabilities: Record<string, number>;
  confidence: number;
  latency_ms: number;
}

const PROBABILITY_FLOOR = 1e-6;

/** The typed question the model answers; the shared behavior fields become its instructions. */
export function decisionQuestion(spec: LocalDecisionSpecFile): DecisionQuestion & { instructions: string } {
  return { ...spec.decision, instructions: buildSystemMessage(spec) };
}

export function canonicalLabel(labels: string[], output: string): string {
  const normalized = output.trim().toLowerCase();
  const label = labels.find((candidate) => candidate.trim().toLowerCase() === normalized);
  if (!label) throw new Error(`Example output ${JSON.stringify(output)} is not a decision label (${labels.join(", ")}).`);
  return label;
}

export async function readPredictionRows(path: string): Promise<Prediction[]> {
  return (await readFile(path, "utf8")).split("\n").filter(line => line.trim()).map(line => JSON.parse(line));
}

/** All implementations, including in-process predictors, must return one valid result per input. */
export function validateDecisionPredictions(rows: Prediction[], ids: string[], labels: string[]): Prediction[] {
  const byId = new Map<string, Prediction>();
  if (!Array.isArray(rows) || rows.length !== ids.length || new Set(ids).size !== ids.length) {
    throw new Error("Decision predictions must contain exactly one row per evaluation ID.");
  }
  for (const row of rows) {
    if (typeof row?.id !== "string" || byId.has(row.id)) {
      throw new Error("Decision predictions must contain exactly one row per evaluation ID.");
    }
    validatePrediction(row, labels);
    byId.set(row.id, row);
  }
  return ids.map(id => {
    const row = byId.get(id);
    if (!row) throw new Error(`Decision predictions are missing row ${id}.`);
    return row;
  });
}

/** Reject malformed distributions instead of turning them into plausible metrics. */
function validatePrediction(row: Prediction, labels: string[]): void {
  const values = row?.probabilities;
  if (!values || typeof values !== "object" || Array.isArray(values) || Object.keys(values).length !== labels.length
    || labels.some((label) => !Object.hasOwn(values, label)
      || !Number.isFinite(values[label]) || values[label]! < 0 || values[label]! > 1)) {
    throw new Error("Decision probabilities must contain a finite probability for every label.");
  }
  const sum = labels.reduce((total, label) => total + values[label]!, 0);
  const maximum = Math.max(...labels.map((label) => values[label]!));
  // Laya rounds each probability to four decimal places before Python receives it.
  const sumTolerance = labels.length * 0.00005 + 1e-8;
  const tolerance = 0.00002;
  if (Math.abs(sum - 1) > sumTolerance || !labels.includes(row.prediction)
    || Math.abs(values[row.prediction]! - maximum) > tolerance
    || !Number.isFinite(row.confidence) || row.confidence < 0 || row.confidence > 1
    || Math.abs(row.confidence - maximum) > tolerance
    || !Number.isFinite(row.latency_ms) || row.latency_ms < 0) {
    throw new Error("Decision prediction must have normalized probabilities, an argmax label, matching confidence and nonnegative latency.");
  }
}

/** Join predictions to trusted references and score them in the shared report shape. */
export function scoreDecisionPredictions(args: {
  kind: "baseline" | "candidate";
  modelId: string;
  labels: string[];
  examples: Array<{ input: string; output: string }>;
  predictions: Prediction[];
  outputPath: string;
  sampleSeed: number;
  batchSize?: number;
}): { report: EvalReport; metrics: DecisionMetrics } {
  if (args.predictions.length !== args.examples.length) {
    throw new Error("Decision prediction count must match the evaluation examples.");
  }
  for (const prediction of args.predictions) validatePrediction(prediction, args.labels);
  const quality = classificationMetrics(args.labels, args.examples.map(row => row.output), args.predictions.map(row => row.prediction));
  const performance = latencyMetrics(args.predictions.map(row => row.latency_ms), args.batchSize ?? 1);
  let logLoss = 0;
  let brier = 0;
  let confidence = 0;
  const results = args.examples.map((example, index) => {
    const prediction = args.predictions[index]!;
    const passed = prediction.prediction === example.output;
    const expectedProbability = prediction.probabilities[example.output] ?? 0;
    logLoss -= Math.log(Math.max(expectedProbability, PROBABILITY_FLOOR));
    brier += args.labels.reduce((sum, label) => {
      const target = label === example.output ? 1 : 0;
      return sum + ((prediction.probabilities[label] ?? 0) - target) ** 2;
    }, 0);
    confidence += prediction.confidence;
    return {
      prompt: example.input,
      expected: example.output,
      actual: prediction.prediction,
      passed,
      score: passed ? 1 : 0,
      reasoning: `p(expected)=${expectedProbability.toFixed(4)}; confidence=${prediction.confidence.toFixed(4)}`,
      latency_ms: Math.max(0, Math.round(prediction.latency_ms)),
      scored_by: "exact_match" as const,
    };
  });
  const total = results.length;
  const mean = (value: number) => (total ? value / total : 0);
  const { accuracy } = quality;
  const report = evalReportSchema.parse({
    kind: args.kind,
    model_id: args.modelId,
    total,
    eval_examples_total: total,
    eval_examples_used: total,
    eval_truncated: false,
    eval_split: "spec_holdout",
    eval_sample_seed: args.sampleSeed,
    avg_score: accuracy,
    pass_rate: accuracy,
    exact_match_rate: accuracy,
    avg_latency_ms: Math.round(mean(results.reduce((sum, result) => sum + result.latency_ms, 0))),
    results,
    artifact_uri: fileUri(args.outputPath),
    scoring_method: "exact_match",
    scoring_mode: "exact_match",
  });
  return {
    report,
    metrics: {
      ...quality,
      performance,
      log_loss: mean(logLoss),
      brier: mean(brier),
      mean_confidence: mean(confidence),
    },
  };
}

export async function defaultDecisionSpawn(args: DecisionStepSpawnArgs): Promise<void> {
  const launched = buildDecisionPythonCommand(args.entrypoint, ["--config", args.configPath]);
  const result = await runLoggedProcess({
    command: launched.command,
    commandArgs: launched.commandArgs,
    env: withDecisionPythonEnvironment(args.entrypoint === "quantize.py"
      ? offlineExportEnvironment() : process.env),
    logPath: args.logPath,
    stage: args.stepId,
    appendLog: true,
    onLine: (line, stream) => {
      if (stream !== "stdout" || !args.onProgress) return;
      try {
        const event = JSON.parse(line) as { event?: string; epoch?: number; step?: number; total_steps?: number; loss?: number };
        if (event.event === "step") {
          args.onProgress(`${args.stepId}: step ${event.step}/${event.total_steps} (epoch ${event.epoch}) loss ${event.loss}`);
        }
      } catch {
        // Only structured progress lines are relayed; everything else stays in the log.
      }
    },
  });
  if (result.exitCode !== 0) {
    if (args.entrypoint === "quantize.py") {
      throw new Error("Decision ONNX inference or export failed. " + result.stderr.slice(-2400));
    }
    throw new Error(
      `Decision step "${args.stepId}" failed (exit ${result.exitCode}). Log: ${args.logPath}${result.stderr ? `\n${result.stderr}` : ""}`,
    );
  }
}

async function requireRegularNonemptyFile(path: string, description: string): Promise<void> {
  const info = await lstat(path).catch(() => null);
  if (!info || info.isSymbolicLink() || !info.isFile() || info.size === 0) {
    throw new Error(`${description} must be a non-empty regular file: ${path}`);
  }
}

async function readJsonObject(path: string, description: string): Promise<Record<string, unknown>> {
  const parsed = JSON.parse(await readFile(path, "utf8").catch((error) => {
    throw new Error(`${description} is missing or unreadable: ${path}`, { cause: error });
  })) as unknown;
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`${description} must be a JSON object: ${path}`);
  }
  return parsed as Record<string, unknown>;
}

/** Examples and predictions can be sensitive; keep every run file owner-only. */
async function writePrivateAtomic(path: string, content: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  const temporary = `${path}.${process.pid}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, content, { encoding: "utf8", mode: 0o600, flag: "wx" });
    await rename(temporary, path);
  } finally {
    await rm(temporary, { force: true });
  }
}

async function writePrivateJson(path: string, value: unknown): Promise<void> {
  await writePrivateAtomic(path, `${JSON.stringify(value, null, 2)}\n`);
}

function producer(reference: string): string {
  return reference.slice(0, reference.lastIndexOf("."));
}

function jsonl(rows: unknown[]): string {
  return rows.map((row) => JSON.stringify(row)).join("\n") + "\n";
}

/**
 * Execute the adapter-vocabulary pipeline (evaluate base, train, evaluate the
 * tuned model, compare) for a typed decision model. Training rows and held-out
 * rows come from one deterministic split of the spec examples; the Python
 * evaluator only ever sees held-out IDs and inputs.
 */
export async function runDecisionPipeline(args: {
  spec: LocalDecisionSpecFile;
  plan: ExecutionPlan;
  specPath: string;
  outputDir?: string;
  spawnStep?: DecisionStepSpawn;
  trainers?: TrainingBackends;
  onProgress?: (message: string) => void;
}): Promise<DecisionPipelineResult> {
  assertDecisionPlanSupported(args.plan);
  const model = resolveDecisionModel(args.spec.base_model);
  const trainer = args.plan.steps.some(step => step.uses === "train")
    ? await resolveTrainer("decision", args.trainers) : undefined;
  const specDir = dirname(resolve(args.specPath));
  const outputDir = resolve(args.outputDir ?? (args.spec.runtime?.artifactRoot
    ? join(resolve(specDir, args.spec.runtime.artifactRoot), "decision-runs", randomUUID())
    : join(specDir, DEFAULT_DECISION_RUNS_DIR, randomUUID())));
  if (await lstat(outputDir).catch(() => null)) {
    throw new Error(`Decision output directory already exists: ${outputDir}`);
  }
  await mkdir(outputDir, { recursive: true, mode: 0o700 });

  const labels = decisionLabels(args.spec.decision);
  const question = decisionQuestion(args.spec);
  const examples = args.spec.examples.map((example) => ({
    input: example.input,
    output: canonicalLabel(labels, example.output),
  }));
  const seed = deriveSampleSeed(args.spec.id ?? args.spec.name);
  const groups = args.spec.examples.map((row) => row.group);
  const split = splitDecisionExamples(examples, groups, seed);
  if (!split.train.length || !split.holdout.length) {
    throw new Error("Decision runs need at least one training and one held-out example.");
  }
  const hp = args.spec.hyperparameters ?? {};
  const device = hp.device ?? "auto";
  const evalIds = split.holdout.map((_, index) => `eval-${index}`);
  const dataDir = join(outputDir, "data");
  await mkdir(dataDir, { recursive: true, mode: 0o700 });
  const trainPath = join(dataDir, "train.jsonl");
  const evalInputsPath = join(dataDir, "eval-inputs.jsonl");
  await writePrivateAtomic(trainPath, jsonl(split.train));
  await writePrivateAtomic(evalInputsPath, jsonl(split.holdout.map((example, index) => ({ id: evalIds[index], input: example.input }))));
  await writePrivateJson(join(outputDir, "resolved-workflow.json"), {
    spec: args.spec,
    plan: args.plan,
    model: { id: model.id, revision: model.revision },
    trainer: trainer?.identity,
    question,
    split: { seed, train: split.train.length, eval: split.holdout.length },
  });

  const spawnStep = args.spawnStep ?? defaultDecisionSpawn;
  const producedModels = new Map<string, string>();
  const reports = new Map<string, { report: EvalReport; metrics: DecisionMetrics }>();
  const steps: DecisionStepResult[] = [];
  let tunedModelDir: string | undefined;

  for (const step of args.plan.steps) {
    const stepDir = join(outputDir, step.id);
    await mkdir(stepDir, { recursive: true, mode: 0o700 });
    const configPath = join(stepDir, "config.json");
    const logPath = join(stepDir, "step.log");
    const metricsPath = join(stepDir, "metrics.json");

    if (step.uses === "train") {
      if (!trainer) throw new Error("Missing decision trainer.");
      const modelDir = join(stepDir, "model");
      args.onProgress?.(`${step.id}: fine-tuning ${model.id} on ${split.train.length} examples (log: ${logPath})`);
      await writePrivateJson(configPath, {
        model: model.id,
        revision: model.revision,
        question,
        train_path: trainPath,
        output_dir: modelDir,
        metrics_path: metricsPath,
        epochs: hp.n_epochs ?? model.defaultEpochs,
        learning_rate: hp.learning_rate ?? model.defaultLearningRate,
        batch_size: hp.batch_size ?? model.defaultBatchSize,
        freeze_encoder: hp.freeze_encoder ?? false,
        shuffle_options: hp.shuffle_options ?? true,
        seed: hp.seed ?? 0,
        device,
      });
      await trainer.train({
        configPath, modelDir, metricsPath,
        runPython: entrypoint => spawnStep({ entrypoint, configPath, logPath, stepId: step.id, onProgress: args.onProgress }),
      });
      await requireRegularNonemptyFile(metricsPath, `Decision step "${step.id}" metrics`);
      const metrics = await readJsonObject(metricsPath, `Decision step "${step.id}" metrics`);
      if (metrics.ok !== true) throw new Error(`Decision step "${step.id}" metrics must report ok: true.`);
      await requireRegularNonemptyFile(join(modelDir, "model.safetensors"), `Decision step "${step.id}" model.safetensors`);
      await readJsonObject(join(modelDir, "rl_agent_config.json"), `Decision step "${step.id}" rl_agent_config.json`);
      producedModels.set(step.id, modelDir);
      tunedModelDir = modelDir;
      steps.push({ id: step.id, uses: step.uses, model: modelDir, trainer: trainer.identity, training: metrics });
      continue;
    }

    if (step.uses === "evaluate") {
      const source = step.with.model;
      const tuned = source !== "base";
      const modelDir = tuned ? producedModels.get(producer(source.from)) : undefined;
      if (tuned && !modelDir) throw new Error(`Step ${step.id} needs a model from ${source.from}.`);
      const predictionsPath = join(stepDir, "predictions.jsonl");
      args.onProgress?.(`${step.id}: evaluating ${tuned ? "tuned" : "base"} model on ${split.holdout.length} held-out examples`);
      await writePrivateJson(configPath, {
        model: modelDir ?? model.id,
        ...(tuned ? {} : { revision: model.revision }),
        question,
        inputs_path: evalInputsPath,
        batch_size: hp.eval_batch_size ?? 16,
        output_path: predictionsPath,
        metrics_path: metricsPath,
        device,
      });
      await spawnStep({ entrypoint: "evaluate.py", configPath, logPath, stepId: step.id, onProgress: args.onProgress });
      const metrics = await readJsonObject(metricsPath, `Decision step "${step.id}" metrics`);
      if (metrics.ok !== true) throw new Error(`Decision step "${step.id}" metrics must report ok: true.`);
      const reportPath = join(stepDir, "report.json");
      const scored = scoreDecisionPredictions({
        kind: tuned ? "candidate" : "baseline",
        modelId: modelDir ? fileUri(modelDir) : model.id,
        labels,
        examples: split.holdout,
        predictions: validateDecisionPredictions(await readPredictionRows(predictionsPath), evalIds, labels),
        outputPath: reportPath,
        sampleSeed: seed,
        batchSize: hp.eval_batch_size ?? 16,
      });
      await writePrivateJson(reportPath, {
        ...scored.report, decision_metrics: scored.metrics,
        ...(modelDir ? { checkpoint_sha256: await sha256Path(modelDir) } : {}),
      });
      reports.set(step.id, scored);
      steps.push({ id: step.id, uses: step.uses, model: modelDir ?? model.id, report: scored.report, decision_metrics: scored.metrics });
      continue;
    }

    if (step.uses !== "compare") throw new Error(`Decision runner does not implement ${step.uses} (step ${step.id}).`);
    const before = reports.get(producer(step.with.before.from));
    const after = reports.get(producer(step.with.after.from));
    if (!before || !after) throw new Error(`Step ${step.id} needs both evaluation reports.`);
    const comparison = {
      ...compareEvalReports(before.report, after.report),
      macro_f1_delta: after.metrics.macro_f1 - before.metrics.macro_f1,
      log_loss_delta: after.metrics.log_loss - before.metrics.log_loss,
      brier_delta: after.metrics.brier - before.metrics.brier,
    };
    await writePrivateJson(join(stepDir, "comparison.json"), comparison);
    steps.push({ id: step.id, uses: step.uses, comparison });
  }

  const reportPath = join(outputDir, "report.json");
  const report = {
    status: "succeeded" as const,
    engine: "decision" as const,
    ...(args.plan.name ? { name: args.plan.name } : {}),
    spec: resolve(args.specPath),
    base_model: model.id,
    base_model_revision: model.revision,
    question: { type: question.type, labels },
    split: { seed, train: split.train.length, eval: split.holdout.length, eval_split: "spec_holdout" },
    ...(tunedModelDir ? { model_dir: tunedModelDir } : {}),
    steps,
    created_at: new Date().toISOString(),
  };
  await writePrivateJson(reportPath, report);
  return {
    status: "succeeded",
    engine: "decision",
    ...(args.plan.name ? { name: args.plan.name } : {}),
    run_dir: outputDir,
    report_path: reportPath,
    ...(tunedModelDir ? { model_dir: tunedModelDir } : {}),
    steps,
  };
}
