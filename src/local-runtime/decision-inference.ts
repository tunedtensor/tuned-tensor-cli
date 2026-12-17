import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { z } from "zod";
import { isDeepStrictEqual } from "node:util";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sha256File, sha256Path } from "./audit.js";
import { decisionLabels, decisionQuestionSchema, localDecisionSpecFileSchema, type LocalDecisionSpecFile } from "./contracts.js";
import { canonicalLabel, decisionQuestion, defaultDecisionSpawn, readDecisionPredictions, splitDecisionExamples } from "./decision-runner.js";
import { classificationMetrics, latencyMetrics } from "./decision-metrics.js";
import { deriveSampleSeed } from "./evaluation.js";
import { predictionRows, type TextSource } from "./dataset-preparation.js";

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

interface InputRow { id: string; input: string }

async function infer(checkpoint: string, spec: LocalDecisionSpecFile, rows: InputRow[], batchSize: number, base?: { id: string; revision: string }) {
  return privately(async dir => {
    const inputs = join(dir, "inputs.jsonl");
    const output = join(dir, "predictions.jsonl");
    const metrics = join(dir, "metrics.json");
    const configPath = join(dir, "config.json");
    // Never forward group IDs or expected labels to inference.
    await writeFile(inputs, rows.map(({ id, input }) => JSON.stringify({ id, input })).join("\n") + "\n", { mode: 0o600 });
    await writeFile(configPath, JSON.stringify({
      ...(base ? { model: base.id, revision: base.revision } : { model: checkpoint }),
      question: decisionQuestion(spec), device: spec.hyperparameters?.device ?? "auto",
      batch_size: batchSize, cache_casts: true, inputs_path: inputs, output_path: output, metrics_path: metrics,
    }), { mode: 0o600 });
    try {
      await defaultDecisionSpawn({ entrypoint: "evaluate.py", configPath, logPath: join(dir, "step.log"), stepId: "predict" });
    } catch {
      throw new Error("Local inference failed. Check the checkpoint, decision runtime, device and batch size.");
    }
    const predictions = await readDecisionPredictions(output, rows.map(row => row.id), decisionLabels(spec.decision));
    const { cache_casts, device, load_seconds, warmup_batches, elapsed_seconds } = JSON.parse(await readFile(metrics, "utf8"));
    return {
      predictions,
      performance: { ...latencyMetrics(predictions.map(p => p.latency_ms), batchSize),
        cache_casts, device, load_seconds, warmup_batches, elapsed_seconds },
    };
  });
}

export async function profileDecision(run: string, batchSize: number) {
  const { spec, base: savedBase, checkpoint, checkpointVerified, labels, rows, tuned } = await loadDecisionRun(run);
  if (!savedBase) throw new Error("The original base model revision is missing. Cannot reproduce this benchmark.");
  const profile = async (base: boolean) => {
    const { predictions, performance } = await infer(checkpoint, spec, rows, batchSize, base ? savedBase : undefined);
    const actual = predictions.map(p => p.prediction);
    return {
      ...classificationMetrics(labels, rows.map(row => row.output), actual), performance,
      ...(!base ? { changed_vs_pipeline: actual.filter((label, i) => label !== tuned[i]).length } : {}),
    };
  };
  return { count: rows.length, base_model_revision: savedBase.revision, checkpoint_verified: checkpointVerified,
    baseline: await profile(true), candidate: await profile(false) };
}

export async function predictDecision(source: TextSource, run: string, batchSize: number, threshold?: number, fallback?: string) {
  const bundle = !existsSync(join(run, "resolved-workflow.json")) &&
    (existsSync(join(run, "quantization.json")) || existsSync(join(run, "model.onnx")));
  const model = bundle ? await loadBundle(run) : await loadCheckpoint(run);
  const { labels } = model;
  if (fallback !== undefined && threshold === undefined) throw new Error("--fallback requires --min-confidence.");
  const alternative = fallback === undefined ? null : canonicalLabel(labels, fallback);
  const rows = await predictionRows(source);
  const predictions = model.spec
    ? (await infer(model.checkpoint, model.spec, rows, batchSize)).predictions
    : await inferBundle(run, model.question, rows, batchSize);
  return predictions.map(({ id, prediction, confidence, probabilities }) => ({
    id, prediction, confidence, probabilities,
    ...(threshold === undefined ? {} : { decision: confidence < threshold ? alternative : prediction }),
  }));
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
  const question = { ...decisionQuestionSchema.parse(fields), instructions: z.string().parse(instructions) };
  return { question, labels: decisionLabels(question), spec: undefined };
}

/** Keep input texts and predictions out of the portable model directory. */
export async function inferBundle(bundle: string, question: ReturnType<typeof decisionQuestion>, rows: InputRow[],
  batchSize: number, checkpoint?: string) {
  return privately(async dir => {
    const inputs = join(dir, "inputs.jsonl");
    const output = join(dir, "predictions.jsonl");
    const configPath = join(dir, "config.json");
    await writeFile(inputs, rows.map(({ id, input }) => JSON.stringify({ id, input })).join("\n") + "\n", { mode: 0o600 });
    await writeFile(configPath, JSON.stringify({
      checkpoint, bundle, question, batch_size: batchSize, inputs_path: inputs, output_path: output,
    }), { mode: 0o600 });
    await defaultDecisionSpawn({ entrypoint: "quantize.py", configPath, logPath: join(dir, "step.log"), stepId: "onnx" });
    return readDecisionPredictions(output, rows.map(row => row.id), decisionLabels(question));
  });
}
