import { createHash } from "node:crypto";
import { mkdtemp, mkdir, rm, writeFile, readFile, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { triageSpec } from "../commands/triage.js";
import { decisionQuestion, splitDecisionExamples } from "../local-runtime/decision-runner.js";
import { latencyMetrics } from "../local-runtime/decision-metrics.js";
import { benchmarkTriage, scoreChallenger } from "../local-runtime/triage-benchmark.js";
import { deriveSampleSeed, splitSpecExamples } from "../local-runtime/evaluation.js";

const rows = ["reply", "archive", "review", "escalate", "ignore"].map((output, i) => ({
  input: "message " + i, id: "eval-" + i, output,
}));
const labels = rows.map(row => row.output);
const predictions = rows.map(row => ({
  id: row.id,
  input_sha256: createHash("sha256").update(row.input).digest("hex"),
  prediction: row.output, latency_ms: 12.3,
}));

describe("email decisions", () => {
  it("preserves groups through parsing and holds out complete groups", () => {
    const examples = rows.map(({ input, output }, i) => ({ input, output, group: i < 3 ? "a" : "b" }));
    const spec = triageSpec(examples, "tunedtensor.json");
    expect(spec.examples).toEqual(examples);
    expect(spec.hyperparameters?.eval_batch_size).toBe(1);
    const groups = spec.examples.map(e => e.group);
    const split = splitDecisionExamples(spec.examples, groups, 42);
    expect(split.train.length + split.holdout.length).toBe(rows.length);
    expect(split.holdout.every(e => e.group !== split.train[0]!.group)).toBe(true);
    expect(splitDecisionExamples(rows, rows.map(() => undefined), 42)).toEqual(splitSpecExamples(rows, 42));
    expect(() => triageSpec(examples.map(row => ({ ...row, group: "one" })), "x")).toThrow(/two distinct groups/);
    expect(() => triageSpec([...examples, { input: "other", output: "review" }], "x")).toThrow(/every row/);
  });

  it("scores reordered predictions by ID, counting invalid outputs as errors", () => {
    const result = scoreChallenger(rows, labels, [...predictions.slice(1).reverse(), { ...predictions[0]!, prediction: null }], labels);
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
    const spec = triageSpec(rows.map(({ input, output }) => ({ input, output })), "x");
    const { holdout } = splitSpecExamples(spec.examples, deriveSampleSeed(spec.name));
    const first = holdout[0]!;
    await mkdir(join(run, "candidate"));
    await writeFile(join(run, "resolved-workflow.json"), JSON.stringify({ spec, question: decisionQuestion(spec) }));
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
    const result = await benchmarkTriage({ run, model: "local", port: "8081", savePredictions: file });
    expect(send).toHaveBeenCalledTimes(4);
    expect(result.invalid).toBe(1);
    expect(result.candidate.accuracy).toBe(1);
    const saved = await readFile(file, "utf8");
    expect(saved).not.toContain(first.input);
    expect(saved).not.toContain("sensitive");
    if (process.platform !== "win32") expect((await stat(file)).mode & 0o077).toBe(0);
    const replay = await benchmarkTriage({ run, model: "local", predictions: file });
    expect(replay.challenger).toEqual(result.challenger);
    await expect(benchmarkTriage({ run, model: "local", port: "8081", predictions: file })).rejects.toThrow(/Choose/);
    await writeFile(report, JSON.stringify({ kind: "candidate", results: [] }));
    await expect(benchmarkTriage({ run, model: "local", port: "8081" })).rejects.toThrow(/holdout/);
    expect(send).toHaveBeenCalledTimes(4);
  } finally {
    vi.unstubAllGlobals();
    await rm(run, { recursive: true, force: true });
  }
});
