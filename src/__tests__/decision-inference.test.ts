import { quantizeModel } from "../local-runtime/quantize.js";
import { createHash } from "node:crypto";
import { realpath, readdir, mkdtemp, mkdir, rm, writeFile, readFile, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { parseLocalRunInput, validateBehaviorSpec } from "../local-runtime/local-project.js";
import * as processes from "../local-runtime/process-runner.js";
import { loadDecisionRun, predictDecision, profileDecision } from "../local-runtime/decision-inference.js";
import { prepareDataset } from "../local-runtime/dataset-preparation.js";
import { decisionQuestion, splitDecisionExamples } from "../local-runtime/decision-runner.js";
import { latencyMetrics } from "../local-runtime/decision-metrics.js";
import { benchmarkChallenger, scoreChallenger } from "../local-runtime/decision-challenger.js";
import { deriveSampleSeed, splitSpecExamples } from "../local-runtime/evaluation.js";

const rows = ["Billing Team", "Tech-2", "Other", "VIP", "Site"].map((output, i) => ({
  input: "message " + i, id: "eval-" + i, output,
}));
const labels = rows.map(row => row.output);
const predictions = rows.map(row => ({
  id: row.id,
  input_sha256: createHash("sha256").update(row.input).digest("hex"),
  prediction: row.output, latency_ms: 12.3,
}));

const template = {
  engine: "decision", name: "Support router", base_model: "convaiinnovations/laya",
  system_prompt: "Which team owns the ticket?", guidelines: ["Use the primary issue."],
  decision: { type: "choice", criteria: Object.fromEntries(labels.map(label => [label, "Route to " + label])) },
  hyperparameters: { eval_batch_size: 1, seed: 27 },
};

const plan = { steps: [
  { id: "fit", uses: "train" },
  { id: "candidate", uses: "evaluate", with: { model: { from: "fit.model" } } },
] };

function decisionSpec(examples: unknown) {
  const input = parseLocalRunInput({ ...template, examples }, "tunedtensor.json");
  if (input.kind !== "decision-spec") throw new Error("Expected decision spec");
  const validation = validateBehaviorSpec(input);
  if (!validation.valid) throw new Error(validation.errors.join("\n"));
  return input.spec;
}

describe("decision workflow", () => {
  it("preserves groups through parsing and holds out complete groups", () => {
    const examples = rows.map(({ input, output }, i) => ({ input, output, group: i < 3 ? "a" : "b" }));
    const spec = decisionSpec(examples);
    expect(spec.examples).toEqual(examples);
    expect(spec.hyperparameters?.eval_batch_size).toBe(1);
    const groups = spec.examples.map(e => e.group);
    const split = splitDecisionExamples(spec.examples, groups, 42);
    expect(split.train.length + split.holdout.length).toBe(rows.length);
    expect(split.holdout.every(e => e.group !== split.train[0]!.group)).toBe(true);
    expect(splitDecisionExamples(rows, rows.map(() => undefined), 42)).toEqual(splitSpecExamples(rows, 42));
    expect(() => decisionSpec(examples.map(row => ({ ...row, group: "one" })))).toThrow(/two distinct groups/);
    expect(() => decisionSpec([...examples, { input: "other", output: "Other" }])).toThrow(/every row/);
  });

  it("scores reordered predictions by ID, counting invalid outputs as errors", () => {
    const result = scoreChallenger(rows, labels, [...predictions.slice(1).reverse(), { ...predictions[0]!, prediction: null }], labels);
    expect(scoreChallenger(rows, labels, predictions.map(p => ({...p, prediction: p.prediction.toUpperCase()})), labels).challenger.accuracy).toBe(1);
    expect(result.invalid).toBe(1);
    expect(result.challenger.accuracy).toBe(0.8);
    expect(result.challenger.macro_f1).toBe(0.8);
    expect(result.candidate_minus_challenger.candidate_only_correct).toBe(1);
    expect(() => scoreChallenger(rows, labels, predictions.slice(1), labels)).toThrow(/exactly one/);
    expect(() => scoreChallenger(rows, labels, [...predictions.slice(1), predictions[1]!], labels)).toThrow(/exactly one/);
    expect(() => scoreChallenger(rows, labels, predictions.map(row => ({ ...row, input_sha256: "wrong" })), labels)).toThrow(/mismatch/);
  });

  it("keeps fractional milliseconds and labels amortized timing explicitly", () => {
    expect(latencyMetrics([3, 1, 0.25, 1.5], 1)).toMatchObject({ timing: "single_request", p50_ms: 1, p95_ms: 3 });
    expect(latencyMetrics([0.25, 0.25], 16)).toMatchObject({ timing: "amortized_per_row", rows_per_second: 4000 });
    expect(latencyMetrics([0], 1).rows_per_second).toBeNull();
  });
});

it("keeps references away from the endpoint and replays only ID-bound answers", async () => {
  const run = await mkdtemp(join(tmpdir(), "tt-compare-"));
  try {
    const spec = decisionSpec(rows.map(({ input, output }) => ({ input, output })));
    const { holdout } = splitSpecExamples(spec.examples, deriveSampleSeed(spec.name));
    const first = holdout[0]!;
    await mkdir(join(run, "candidate"));
    await writeFile(join(run, "resolved-workflow.json"), JSON.stringify({ spec, plan, question: decisionQuestion(spec) }));
    const report = join(run, "candidate/report.json");
    await writeFile(report, JSON.stringify({
      kind: "candidate", results: [{ prompt: first.input, expected: first.output, actual: first.output }],
    }));
    const send = vi.fn(async (url, init) => {
      expect(url).toBe("http://127.0.0.1:8081/v1/chat/completions");
      expect(init.redirect).toBe("error");
      const payload = JSON.parse(init.body);
      expect(payload.messages[1]).toEqual({ role: "user", content: first.input });
      expect(payload.messages[0].content).toContain(spec.system_prompt);
      expect(init.body).not.toContain('"expected"');
      return Response.json({ choices: [{ message: { content: "unexpected sensitive text" } }] });
    });
    vi.stubGlobal("fetch", send);
    const file = join(run, "predictions.jsonl");
    const result = await benchmarkChallenger({ run, model: "local", port: "8081", savePredictions: file });
    expect(send).toHaveBeenCalledTimes(4);
    expect(result.invalid).toBe(1);
    expect(result.candidate.accuracy).toBe(1);
    const saved = await readFile(file, "utf8");
    expect(saved).not.toContain(first.input);
    expect(saved).not.toContain("sensitive");
    if (process.platform !== "win32") expect((await stat(file)).mode & 0o077).toBe(0);
    const replay = await benchmarkChallenger({ run, model: "local", predictions: file });
    expect(replay.challenger).toEqual(result.challenger);
    await expect(benchmarkChallenger({ run, model: "local", port: "8081", predictions: file })).rejects.toThrow(/Choose/);
    await writeFile(report, JSON.stringify({ kind: "candidate", results: [] }));
    await expect(benchmarkChallenger({ run, model: "local", port: "8081" })).rejects.toThrow(/holdout/);
    expect(send).toHaveBeenCalledTimes(4);
  } finally {
    vi.unstubAllGlobals();
    await rm(run, { recursive: true, force: true });
  }
});

it("imports arbitrary columns, preserves spec policy, and never exports unrelated metadata", async () => {
  const dir = await mkdtemp(join(tmpdir(), "tt-prep-"));
  // Exercise the standard-library worker without provisioning the ML runtime in CLI-only CI.
  const launch = processes.runLoggedProcess;
  const spy = vi.spyOn(processes, "runLoggedProcess").mockImplementation(args => launch({
    ...args, command: process.platform === "win32" ? "python" : "python3",
    commandArgs: args.commandArgs.slice(args.commandArgs.indexOf("python") + 1),
  }));
  try {
    const input = join(dir, "tickets.jsonl");
    const spec = join(dir, "template.json");
    const output = join(dir, "new.json");
    await writeFile(spec, JSON.stringify(template));
    await writeFile(input, rows.map(({ input, output }, index) => JSON.stringify({
      details: input + " user@example.org", queue: output, company: "hidden-" + (index % 2), other: "private",
    })).join("\n"));
    const options = { input, output, spec, fields: "details", labelField: "queue", groupBy: "company", patternsOnly: true };
    await expect(prepareDataset("prepare", { ...options, fields: "queue" })).rejects.toThrow(/label column/);
    await expect(prepareDataset("redact", { input, output })).rejects.toThrow(/requires/);
    await expect(prepareDataset("prepare", { ...options, patternsOnly: false, piiModel: "" })).rejects.toThrow(/directory/);
    await expect(prepareDataset("prepare", { ...options, piiModel: "local" })).rejects.toThrow(/either/);
    const result = await prepareDataset("prepare", options);
    expect(result).toMatchObject({ retained: 5, groups: 2 });
    const saved = await readFile(output, "utf8");
    expect(saved).not.toMatch(/private|hidden-|@example/);
    expect(JSON.parse(saved)).toMatchObject(template);
    expect(JSON.parse(saved).examples[0]).toMatchObject({ input: "message 0 [EMAIL]", output: "Billing Team" });
    if (process.platform !== "win32") expect((await stat(output)).mode & 0o077).toBe(0);
    await expect(prepareDataset("prepare", options)).rejects.toThrow(/EEXIST/);
    const redacted = join(dir, "redacted.jsonl");
    await prepareDataset("redact", { input, fields: "details", output: redacted, patternsOnly: true });
    expect(JSON.parse((await readFile(redacted, "utf8")).split("\n")[0]!)).toEqual({ details: "message 0 [EMAIL]" });
  } finally {
    spy.mockRestore();
    await rm(dir, { recursive: true, force: true });
  }
});

it.each([
  { decision: { type: "noul" as const }, output: "True", label: "true" },
  { decision: { type: "score" as const, criteria: ["low", "high"] }, output: "1", label: "1" },
])("uses the saved $decision.type question with custom step names", async ({ decision, output, label }) => {
  const run = await mkdtemp(join(tmpdir(), "tt-typed-"));
  try {
    const spec = { ...decisionSpec(rows.map(({ input, output }) => ({ input, output }))), decision,
      examples: rows.map(({ input }) => ({ input, output })) };
    const workflow = join(run, "resolved-workflow.json");
    await writeFile(workflow, JSON.stringify({ spec, plan, question: decisionQuestion(spec) }));
    // Prediction can validate the policy without any evaluation artifacts.
    await expect(predictDecision({ input: "unused" }, run, 1, 0.8, "unknown")).rejects.toThrow(/decision label/);
    await expect(predictDecision({ input: "unused" }, run, 1, undefined, label)).rejects.toThrow(/min-confidence/);
    const { holdout } = splitSpecExamples(spec.examples, deriveSampleSeed(spec.name));
    await mkdir(join(run, "candidate"));
    await writeFile(join(run, "candidate/report.json"), JSON.stringify({
      kind: "candidate", results: holdout.map(row => ({ prompt: row.input, expected: label, actual: label })),
    }));
    expect(await loadDecisionRun(run)).toMatchObject({ checkpoint: join(run, "fit", "model"), tuned: [label] });
    await writeFile(workflow, JSON.stringify({ spec, plan, question: { ...decisionQuestion(spec), instructions: "changed" } }));
    await expect(loadDecisionRun(run)).rejects.toThrow(/question has changed/);
  } finally {
    await rm(run, { recursive: true, force: true });
  }
});

it("keeps the raw prediction and abstains only when requested, without a candidate report", async () => {
  const run = await mkdtemp(join(tmpdir(), "tt-predict-"));
  const spy = vi.spyOn(processes, "runLoggedProcess").mockImplementation(async ({ stage, commandArgs }) => {
    if (stage === "dataset_preparation") {
      await writeFile(commandArgs[commandArgs.indexOf("--result") + 1]!, JSON.stringify({
        records: [{ id: "row-0", input: "ticket" }], summary: {},
      }));
    } else {
      const config = JSON.parse(await readFile(commandArgs[commandArgs.indexOf("--config") + 1]!, "utf8"));
      expect(config.model).toBe(join(run, "fit", "model"));
      expect(JSON.parse(await readFile(config.inputs_path, "utf8"))).toEqual({ id: "row-0", input: "ticket" });
      await writeFile(config.output_path, JSON.stringify({
        id: "row-0", prediction: "Tech-2", confidence: 0.6, latency_ms: 2,
        probabilities: { "Tech-2": 0.6, "Billing Team": 0.1, Other: 0.1, VIP: 0.1, Site: 0.1 },
      }));
      await writeFile(config.metrics_path, "{}");
    }
    return { exitCode: 0, stderr: "" };
  });
  try {
    const spec = decisionSpec(rows.map(({ input, output }) => ({ input, output })));
    await writeFile(join(run, "resolved-workflow.json"), JSON.stringify({ spec, plan, question: decisionQuestion(spec) }));
    const source = { input: "tickets.jsonl" };
    expect((await predictDecision(source, run, 1))[0]).not.toHaveProperty("decision");
    expect((await predictDecision(source, run, 1, 0.6))[0]?.decision).toBe("Tech-2");
    expect((await predictDecision(source, run, 1, 0.7))[0]?.decision).toBeNull();
    expect((await predictDecision(source, run, 1, 0.7, "other"))[0]).toMatchObject({
      prediction: "Tech-2", decision: "Other", confidence: 0.6,
    });
  } finally {
    spy.mockRestore();
    await rm(run, { recursive: true, force: true });
  }
});

it("checks the frozen holdout without exporting examples and can predict from the standalone bundle", async () => {
  const dir = await mkdtemp(join(tmpdir(), "tt-quant-"));
  const run = join(dir, "run");
  const output = join(dir, "compact");
  const spec = decisionSpec(rows.map(({ input, output }) => ({ input, output })));
  const question = decisionQuestion(spec);
  const { holdout } = splitSpecExamples(spec.examples, deriveSampleSeed(spec.name));
  const spy = vi.spyOn(processes, "runLoggedProcess").mockImplementation(async ({ stage, commandArgs, env }) => {
    if (stage === "dataset_preparation") {
      await writeFile(commandArgs[commandArgs.indexOf("--result") + 1]!, JSON.stringify({
        records: [{ id: "row-0", input: "ticket" }], summary: {},
      }));
    } else {
      expect(env?.HF_HUB_OFFLINE).toBe("1");
      expect(commandArgs).toContain("--group");
      const config = JSON.parse(await readFile(commandArgs.at(-1)!, "utf8"));
      expect(config.question).toEqual(question);
      const row = JSON.parse(await readFile(config.inputs_path, "utf8"));
      if (config.checkpoint) {
        expect(row).toEqual({ id: "eval-0", input: holdout[0]!.input });
        expect(config.checkpoint).toBe(join(await realpath(run), "fit", "model"));
        await writeFile(join(config.bundle, "model.onnx"), "compact");
        await mkdir(join(config.bundle, "tokenizer"));
        for (const name of ["rl_agent_config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]) {
          await writeFile(join(config.bundle, name), "{}");
        }
      } else {
        expect(row).toEqual({ id: "row-0", input: "ticket" });
      }
      await writeFile(config.output_path, JSON.stringify({
        id: row.id, prediction: "Tech-2", confidence: 0.6, latency_ms: 2,
        probabilities: { "Tech-2": 0.6, "Billing Team": 0.1, Other: 0.1, VIP: 0.1, Site: 0.1 },
      }));
    }
    return { exitCode: 0, stderr: "" };
  });
  try {
    await mkdir(join(run, "fit", "model"), { recursive: true });
    await writeFile(join(run, "fit", "model", "model.safetensors"), "original model");
    await writeFile(join(run, "resolved-workflow.json"), JSON.stringify({ spec, plan, question }));
    await mkdir(join(run, "candidate"));
    await writeFile(join(run, "candidate/report.json"), JSON.stringify({
      kind: "candidate", results: holdout.map(row => ({ prompt: row.input, expected: row.output, actual: "Other" })),
    }));
    const report = await quantizeModel(run, { output, checkHoldout: true });
    expect(report).toMatchObject({ format: "onnx-int8", model_bytes: 7, source_bytes: 14, reduction_percent: 50,
      holdout: { count: 1, changed: 1 } });
    expect((await readdir(output)).sort()).toEqual([
      "model.onnx", "quantization.json", "question.json", "rl_agent_config.json", "tokenizer",
    ]);
    expect(await readFile(join(output, "quantization.json"), "utf8")).not.toContain("message");
    await expect(quantizeModel(run, { output })).rejects.toThrow(/overwrite/);
    await expect(quantizeModel(run, { output: join(run, "new") })).rejects.toThrow(/outside/);
    await expect(quantizeModel(run, { output: join(dir, "new"), format: "q8_0" })).rejects.toThrow(/onnx-int8/);
    const criteria = Object.fromEntries(Object.entries(template.decision.criteria).reverse());
    await writeFile(join(run, "resolved-workflow.json"), JSON.stringify({ spec, plan, question: { ...question, criteria } }));
    await expect(quantizeModel(run, { output: join(dir, "other") })).rejects.toThrow(/question has changed/);
    await rm(run, { recursive: true });
    const predict = () => predictDecision({ input: "new.jsonl" }, output, 1, 0.8);
    expect((await predict())[0]?.decision).toBeNull();
    for (const name of ["model.onnx", "question.json", "tokenizer/tokenizer.json"]) {
      const path = join(output, name);
      const original = await readFile(path);
      await writeFile(path, Buffer.alloc(original.length));
      await expect(predict()).rejects.toThrow(/do not match/);
      await writeFile(path, original);
    }
    await writeFile(join(output, "quantization.json"), JSON.stringify({ ...report, kind: "foundation" }));
    await expect(predict()).rejects.toThrow(/decision bundle/);
  } finally {
    spy.mockRestore();
    await rm(dir, { recursive: true, force: true });
  }
});

it("does not publish failed exports or leave intermediate weights", async () => {
  const dir = await mkdtemp(join(tmpdir(), "tt-gguf-"));
  const source = join(dir, "model");
  const output = join(dir, "new");
  vi.stubEnv("TT_LLAMA_CPP", dir);
  vi.stubEnv("HF_TOKEN", "private");
  const spy = vi.spyOn(processes, "runLoggedProcess").mockImplementation(async ({ commandArgs, env }) => {
    expect(commandArgs.slice(-2)).toEqual(["--format", "q5_k_m"]);
    expect(env?.TT_LLAMA_CPP).toBe(dir);
    expect(env?.HF_TOKEN).toBeUndefined();
    await writeFile(join(commandArgs.at(-3)!, "model.gguf"), "incomplete");
    return { exitCode: 1, stderr: "missing layer" };
  });
  try {
    await mkdir(source);
    await writeFile(join(source, "config.json"), JSON.stringify({ depth: 5 }));
    await expect(quantizeModel(source, { output, format: "Q5_K_M" })).rejects.toThrow(/missing layer/);
    expect(await readdir(dir)).toEqual(["model"]);
  } finally {
    spy.mockRestore();
    vi.unstubAllEnvs();
    await rm(dir, { recursive: true, force: true });
  }
});

it.each([
  ["foundation", /step's output directory and --tokenizer/],
  ["adapter", /training\/model/],
] as const)("identifies a %s run before choosing an export format", async (engine, error) => {
  const root = await mkdtemp(join(tmpdir(), "tt-export-kind-"));
  try {
    await mkdir(join(root, "run"));
    await writeFile(join(root, "run/resolved-workflow.json"), JSON.stringify({ spec: { engine } }));
    for (const format of [undefined, "q4_k_m"]) {
      await expect(quantizeModel(join(root, "run"), { output: join(root, "out"), format })).rejects.toThrow(error);
    }
    expect(await readdir(root)).toEqual(["run"]);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

it("profiles the original decision base revision even after a registry update", async () => {
  const run = await mkdtemp(join(tmpdir(), "tt-pinned-"));
  const spec = decisionSpec(rows.map(({ input, output }) => ({ input, output })));
  const revision = "a".repeat(40);
  const { holdout } = splitSpecExamples(spec.examples, deriveSampleSeed(spec.name));
  const models: unknown[] = [];
  const spy = vi.spyOn(processes, "runLoggedProcess").mockImplementation(async ({ commandArgs }) => {
    const config = JSON.parse(await readFile(commandArgs.at(-1)!, "utf8"));
    models.push([config.model, config.revision]);
    await writeFile(config.output_path, JSON.stringify({
      id: "eval-0", prediction: "Tech-2", confidence: 0.6, latency_ms: 2,
      probabilities: { "Tech-2": 0.6, "Billing Team": 0.1, Other: 0.1, VIP: 0.1, Site: 0.1 },
    }));
    await writeFile(config.metrics_path, "{}");
    return { exitCode: 0, stderr: "" };
  });
  try {
    const workflow = { spec, plan, question: decisionQuestion(spec) };
    const path = join(run, "resolved-workflow.json");
    await mkdir(join(run, "candidate"));
    await writeFile(join(run, "candidate/report.json"), JSON.stringify({
      kind: "candidate", results: holdout.map(row => ({ prompt: row.input, expected: row.output, actual: "Tech-2" })),
    }));
    await writeFile(path, JSON.stringify(workflow));
    await expect(profileDecision(run, 1)).rejects.toThrow(/revision is missing/);
    await writeFile(path, JSON.stringify({ ...workflow, model: { id: spec.base_model, revision } }));
    expect(await profileDecision(run, 1)).toMatchObject({ base_model_revision: revision, checkpoint_verified: false });
    expect(models).toEqual([[spec.base_model, revision], [join(run, "fit", "model"), undefined]]);
  } finally {
    spy.mockRestore();
    await rm(run, { recursive: true, force: true });
  }
});
