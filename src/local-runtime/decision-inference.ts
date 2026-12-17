import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { z } from "zod";
import { isDeepStrictEqual } from "node:util";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sha256File, sha256Path } from "./audit.js";
import { decisionLabels, decisionQuestionSchema, localDecisionSpecFileSchema } from "./contracts.js";
import {
  canonicalLabel, decisionQuestion, defaultDecisionSpawn, readPredictionRows, splitDecisionExamples,
  validateDecisionPredictions,
} from "./decision-runner.js";
import { classificationMetrics, latencyMetrics } from "./decision-metrics.js";
import { deriveSampleSeed } from "./evaluation.js";
import { createDecisionPredictor, type DecisionBackend, type PredictionRequest } from "./decision-prediction.js";

async function privately<T>(work: (dir: string) => Promise<T>) {
  const dir = await mkdtemp(join(tmpdir(), "tt-decision-"));
  try { return await work(dir); }
  finally { await rm(dir, { recursive: true, force: true }); }
}

const stepsSchema = z.array(z.object({
  id: z.string().regex(/^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$/),
  uses: z.string(),
  with: z.object({ model: z.union([z.string(), z.object({ from: z.string() })]).optional() }).optional(),
}));

export async function loadCheckpoint(run: string) {
  const workflow = JSON.parse(await readFile(join(run, "resolved-workflow.json"), "utf8"));
  if (workflow.spec?.engine !== "decision") {
    const hint = workflow.spec?.engine === "foundation"
      ? "For foundation export use the step's output directory and --tokenizer."
      : "For adapter export use the training/model directory.";
    throw new Error("Expected a decision run. " + hint);
  }
  const spec = localDecisionSpecFileSchema.parse(workflow.spec);
  const base = z.object({ id: z.literal(spec.base_model), revision: z.string().regex(/^[a-f0-9]{40}$/i) })
    .optional().parse(workflow.model);
  const question = decisionQuestion(spec);
  const labels = decisionLabels(question);
  if (!isDeepStrictEqual(question, workflow.question) || !isDeepStrictEqual(labels, decisionLabels(workflow.question))) {
    throw new Error("The saved decision question has changed.");
  }
  const steps = stepsSchema.parse(workflow.plan?.steps);
  const training = steps.filter(step => step.uses === "train");
  if (training.length !== 1) throw new Error("Expected one training step in the decision run.");
  const train = training[0]!.id;
  return { spec, base, labels, question, steps, train, checkpoint: join(run, train, "model") };
}

export async function loadDecisionRun(run: string) {
  const { spec, base, labels, question, steps, train, checkpoint } = await loadCheckpoint(run);
  const candidates = steps.filter(step => step.uses === "evaluate" && typeof step.with?.model === "object" &&
    step.with.model.from === train + ".model");
  if (candidates.length !== 1) throw new Error("Expected one evaluation of the trained checkpoint.");
  const groups = spec.examples.map(e => e.group);
  const { holdout } = splitDecisionExamples(spec.examples, groups, deriveSampleSeed(spec.id ?? spec.name));
  const rows = holdout.map((row, i) => ({ ...row, output: canonicalLabel(labels, row.output), id: `eval-${i}` }));
  const report = JSON.parse(await readFile(join(run, candidates[0]!.id, "report.json"), "utf8"));
  if (!rows.length || !Array.isArray(report?.results)) throw new Error("Missing candidate holdout results.");
  if (report.kind !== "candidate" || report.results.length !== rows.length ||
      rows.some((row, i) => report.results[i].prompt !== row.input || report.results[i].expected !== row.output ||
        !labels.includes(report.results[i].actual))) throw new Error("Candidate report does not match the frozen holdout.");
  const tuned: string[] = report.results.map((row: { actual: string }) => row.actual);
  // Older runs have no digest. Keep them readable without claiming verification.
  const checkpointVerified = report.checkpoint_sha256 !== undefined;
  if (checkpointVerified && report.checkpoint_sha256 !== await sha256Path(checkpoint)) {
    throw new Error("The decision checkpoint has changed since candidate evaluation.");
  }
  return { spec, base, checkpoint, checkpointVerified, question, labels, rows, tuned,
    performance: report.decision_metrics?.performance };
}

type Question = ReturnType<typeof decisionQuestion>;
type LayaTarget = { model: string; revision?: string; device: string };

/** Both bundled workers use private JSONL files. Other backends need no Python or filesystem protocol. */
async function runPythonPrediction(question: Question, request: PredictionRequest, worker: {
  entrypoint: "evaluate.py" | "quantize.py";
  stepId: string;
  config: Record<string, unknown>;
  collectTimings?: boolean;
  failureMessage?: string;
}) {
  return privately(async dir => {
    const inputs = join(dir, "inputs.jsonl");
    const output = join(dir, "predictions.jsonl");
    const metrics = join(dir, "metrics.json");
    const configPath = join(dir, "config.json");
    // Benchmark and export rows may also carry group IDs and expected answers.
    const lines = request.rows.map(({ id, input }) => JSON.stringify({ id, input }));
    await writeFile(inputs, lines.join("\n") + "\n", { mode: 0o600 });
    await writeFile(configPath, JSON.stringify({
      ...worker.config, question, batch_size: request.batchSize, inputs_path: inputs, output_path: output,
      metrics_path: worker.collectTimings ? metrics : undefined,
    }), { mode: 0o600 });
    try {
      await defaultDecisionSpawn({
        entrypoint: worker.entrypoint, stepId: worker.stepId, configPath, logPath: join(dir, "step.log"),
      });
    } catch (error) {
      if (worker.failureMessage) throw new Error(worker.failureMessage);
      throw error;
    }
    const predictions = await readPredictionRows(output);
    const timings = worker.collectTimings ? JSON.parse(await readFile(metrics, "utf8")) : undefined;
    return { predictions, timings };
  });
}

function predictLaya(target: LayaTarget, question: Question, request: PredictionRequest) {
  return runPythonPrediction(question, request, {
    entrypoint: "evaluate.py", stepId: "predict", config: { ...target, cache_casts: true }, collectTimings: true,
    failureMessage: "Local inference failed. Check the checkpoint, decision runtime, device and batch size.",
  });
}

async function predictOnnx(bundle: string, question: Question, request: PredictionRequest, checkpoint?: string) {
  const { predictions } = await runPythonPrediction(question, request, {
    entrypoint: "quantize.py", stepId: "onnx", config: { bundle, checkpoint },
  });
  return predictions;
}

export async function profileDecision(run: string, batchSize: number) {
  const { spec, base, checkpoint, checkpointVerified, question, labels, rows, tuned } = await loadDecisionRun(run);
  if (!base) throw new Error("The original base model revision is missing. Cannot reproduce this benchmark.");
  const device = spec.hyperparameters?.device ?? "auto";
  const profile = async (target: LayaTarget) => {
    const result = await predictLaya(target, question, { rows, batchSize });
    const predictions = validateDecisionPredictions(result.predictions, rows.map(row => row.id), labels);
    const { cache_casts, device, load_seconds, warmup_batches, elapsed_seconds } = result.timings;
    const actual = predictions.map(p => p.prediction);
    return {
      ...classificationMetrics(labels, rows.map(row => row.output), actual),
      performance: { ...latencyMetrics(predictions.map(p => p.latency_ms), batchSize),
        cache_casts, device, load_seconds, warmup_batches, elapsed_seconds },
      ...(!target.revision ? { changed_vs_pipeline: actual.filter((label, i) => label !== tuned[i]).length } : {}),
    };
  };
  return {
    count: rows.length, base_model_revision: base.revision, checkpoint_verified: checkpointVerified,
    baseline: await profile({ model: base.id, revision: base.revision, device }),
    candidate: await profile({ model: checkpoint, device }),
  };
}

// Hash fixed paths only. The manifest must never direct reads outside the bundle.
export async function decisionSupportHashes(dir: string) {
  const files = ["question.json", "rl_agent_config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"];
  return Object.fromEntries(await Promise.all(files.map(async name => [name, await sha256File(join(dir, name))])));
}

const digest = z.string().regex(/^[a-f0-9]{64}$/);
const decisionManifest = z.object({
  kind: z.literal("decision"), format: z.literal("onnx-int8"), file: z.literal("model.onnx"),
  model_bytes: z.number().int().positive(), sha256: digest,
  support_sha256: z.record(z.string(), digest).optional(),
});

async function loadBundle(dir: string) {
  const manifest = decisionManifest.safeParse(JSON.parse(await readFile(join(dir, "quantization.json"), "utf8")));
  if (!manifest.success) throw new Error("Expected a quantized TT decision bundle.");
  const { file, model_bytes, sha256, support_sha256 } = manifest.data;
  const model = join(dir, file);
  const hashes = await decisionSupportHashes(dir);
  if ((support_sha256 && !isDeepStrictEqual(hashes, support_sha256)) ||
      (await stat(model)).size !== model_bytes || await sha256File(model) !== sha256) {
    throw new Error("Decision bundle contents do not match quantization.json. Restore the complete bundle.");
  }
  const { instructions, ...fields } = JSON.parse(await readFile(join(dir, "question.json"), "utf8"));
  return { ...decisionQuestionSchema.parse(fields), instructions: z.string().parse(instructions) };
}

const laya: DecisionBackend = {
  id: "laya",
  matches: files => files.has("resolved-workflow.json"),
  async open(directory) {
    const { question, checkpoint, spec } = await loadCheckpoint(directory);
    const target = { model: checkpoint, device: spec.hyperparameters?.device ?? "auto" };
    return { question, predict: async request => (await predictLaya(target, question, request)).predictions };
  },
};

const onnx: DecisionBackend = {
  id: "onnx-int8",
  matches: files => files.has("quantization.json") || files.has("model.onnx"),
  async open(bundle) {
    const question = await loadBundle(bundle);
    return { question, predict: request => predictOnnx(bundle, question, request) };
  },
};

export const decisionBackends: readonly DecisionBackend[] = [laya, onnx];
export const predictDecision = createDecisionPredictor(decisionBackends);

/** Only the export path can ask the ONNX worker to create a model. */
export async function exportDecisionBundle(checkpoint: string, bundle: string, question: Question, request: PredictionRequest) {
  const predictions = await predictOnnx(bundle, question, request, checkpoint);
  return validateDecisionPredictions(predictions, request.rows.map(row => row.id), decisionLabels(question));
}
