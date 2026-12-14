import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { isDeepStrictEqual } from "node:util";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { localDecisionSpecFileSchema, type LocalDecisionSpecFile } from "./contracts.js";
import { decisionQuestion, defaultDecisionSpawn, readDecisionPredictions, splitDecisionExamples } from "./decision-runner.js";
import { resolveDecisionModel } from "./decision-models.js";
import { classificationMetrics, latencyMetrics } from "./decision-metrics.js";
import { deriveSampleSeed } from "./evaluation.js";
import { buildDecisionPythonCommand, runLoggedProcess, withDecisionPythonEnvironment } from "./process-runner.js";

interface MailInput {
  input: string;
  piiModel?: string;
  patternsOnly?: boolean;
}

async function privately<T>(work: (dir: string) => Promise<T>) {
  const dir = await mkdtemp(join(tmpdir(), "tt-email-"));
  try { return await work(dir); }
  finally { await rm(dir, { recursive: true, force: true }); }
}

export async function redactMail(options: MailInput, unlabelled: boolean) {
  if (Boolean(options.piiModel) === Boolean(options.patternsOnly)) {
    throw new Error("Choose --pii-model <directory> or --patterns-only for synthetic fixtures.");
  }
  return privately(async dir => {
    const result = join(dir, "redacted.json");
    const launched = buildDecisionPythonCommand("prepare_email.py", [
      "--input", options.input, "--result", result,
      ...(unlabelled ? ["--unlabelled"] : []),
      ...(options.piiModel ? ["--pii-model", options.piiModel] : ["--patterns-only"]),
    ]);
    const run = await runLoggedProcess({
      command: launched.command, commandArgs: launched.commandArgs, stage: "triage",
      env: withDecisionPythonEnvironment({ ...process.env, HF_HUB_OFFLINE: "1" }),
    });
    if (run.exitCode !== 0) {
      throw new Error(run.stderr.split("\n").find(line => line.startsWith("Email preparation failed.")) ??
        "Email preparation failed. Check the decision runtime and local files.");
    }
    return JSON.parse(await readFile(result, "utf8"));
  });
}

export async function loadTriageRun(run: string) {
  const workflow = JSON.parse(await readFile(join(run, "resolved-workflow.json"), "utf8"));
  const spec = localDecisionSpecFileSchema.parse(workflow.spec);
  const question = decisionQuestion(spec);
  if (question.type !== "choice") throw new Error("Expected a choice decision run.");
  if (!isDeepStrictEqual(question, workflow.question)) throw new Error("The saved decision question has changed.");
  const labels = Object.keys(question.criteria);
  if (labels.some(label => !/^[a-z_]+$/.test(label))) throw new Error("Expected lowercase action labels.");
  const groups = spec.examples.map(e => e.group);
  const { holdout } = splitDecisionExamples(spec.examples, groups, deriveSampleSeed(spec.id ?? spec.name));
  const rows = holdout.map((row, i) => ({ ...row, output: row.output.trim().toLowerCase(), id: `eval-${i}` }));
  const report = JSON.parse(await readFile(join(run, "candidate/report.json"), "utf8"));
  if (!rows.length || !Array.isArray(report?.results)) throw new Error("Missing candidate holdout results.");
  if (report.kind !== "candidate" || report.results.length !== rows.length ||
      rows.some((row, i) => report.results[i].prompt !== row.input || report.results[i].expected !== row.output ||
        !labels.includes(report.results[i].actual))) throw new Error("Candidate report does not match the frozen holdout.");
  const tuned: string[] = report.results.map((row: { actual: string }) => row.actual);
  return { spec, question, labels, rows, tuned, performance: report.decision_metrics?.performance };
}

interface InputRow { id: string; input: string }

async function infer(run: string, spec: LocalDecisionSpecFile, rows: InputRow[], batchSize: number, base = false) {
  return privately(async dir => {
    const model = resolveDecisionModel(spec.base_model);
    const inputs = join(dir, "inputs.jsonl");
    const output = join(dir, "predictions.jsonl");
    const metrics = join(dir, "metrics.json");
    const configPath = join(dir, "config.json");
    // Never forward group IDs or expected labels to inference.
    await writeFile(inputs, rows.map(({ id, input }) => JSON.stringify({ id, input })).join("\n") + "\n", { mode: 0o600 });
    await writeFile(configPath, JSON.stringify({
      ...(base ? { model: model.id, revision: model.revision } : { model: join(run, "train/model") }),
      question: decisionQuestion(spec), device: spec.hyperparameters?.device ?? "auto",
      batch_size: batchSize, cache_casts: true, inputs_path: inputs, output_path: output, metrics_path: metrics,
    }), { mode: 0o600 });
    try {
      await defaultDecisionSpawn({ entrypoint: "evaluate.py", configPath, logPath: join(dir, "step.log"), stepId: "triage" });
    } catch {
      throw new Error("Local inference failed. Check the checkpoint, decision runtime, device and batch size.");
    }
    const predictions = await readDecisionPredictions(output, rows.map(row => row.id), Object.keys(spec.decision.criteria ?? {}));
    const { cache_casts, device, load_seconds, warmup_batches, elapsed_seconds } = JSON.parse(await readFile(metrics, "utf8"));
    return {
      predictions,
      performance: { ...latencyMetrics(predictions.map(p => p.latency_ms), batchSize),
        cache_casts, device, load_seconds, warmup_batches, elapsed_seconds },
    };
  });
}

export async function profileTriage(run: string, batchSize: number) {
  const { spec, labels, rows, tuned } = await loadTriageRun(run);
  const profile = async (base: boolean) => {
    const { predictions, performance } = await infer(run, spec, rows, batchSize, base);
    const actual = predictions.map(p => p.prediction);
    return {
      ...classificationMetrics(labels, rows.map(row => row.output), actual), performance,
      ...(!base ? { changed_vs_pipeline: actual.filter((label, i) => label !== tuned[i]).length } : {}),
    };
  };
  return { count: rows.length, baseline: await profile(true), candidate: await profile(false) };
}

export async function predictMail(options: MailInput, run: string, batchSize: number, minConfidence: number) {
  const { spec, labels } = await loadTriageRun(run);
  if (!labels.includes("review")) throw new Error("Email prediction needs a review label.");
  const rows: InputRow[] = await redactMail(options, true);
  const { predictions } = await infer(run, spec, rows, batchSize);
  return predictions.map(({ id, prediction, confidence }) => ({
    id, prediction, confidence, recommendation: confidence < minConfidence ? "review" : prediction,
  }));
}
