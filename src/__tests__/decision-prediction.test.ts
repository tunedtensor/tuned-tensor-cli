import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { sha256File } from "../local-runtime/audit.js";
import * as preparation from "../local-runtime/dataset-preparation.js";
import { decisionBackends, predictDecision } from "../local-runtime/decision-inference.js";
import { createDecisionPredictor, type DecisionBackend } from "../local-runtime/decision-prediction.js";
import * as runner from "../local-runtime/decision-runner.js";
import { localDecisionSpecFileSchema } from "../local-runtime/contracts.js";
import { keywordBackend } from "./fixtures/keyword-backend.js";

const source = { input: "tickets.jsonl", fields: "subject" };
const rows = [{ id: "row-0", input: "Refund" }, { id: "row-1", input: "Other" }];
const predictions = [
  { id: "row-0", prediction: "true", confidence: 1, probabilities: { true: 1, false: 0 }, latency_ms: 0 },
  { id: "row-1", prediction: "false", confidence: 0.75, probabilities: { true: 0.25, false: 0.75 }, latency_ms: 0 },
];
const spec = localDecisionSpecFileSchema.parse({
  engine: "decision", base_model: "convaiinnovations/laya", name: "Refund",
  system_prompt: "Is this about a refund?", decision: { type: "noul" },
});
const question = runner.decisionQuestion(spec);
const extended = createDecisionPredictor([...decisionBackends, keywordBackend]);
let dir: string;

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "tt-predict-contract-"));
  vi.spyOn(preparation, "predictionRows").mockResolvedValue(rows.map(row => ({ ...row, group: "private", output: "secret" })));
});
afterEach(async () => {
  vi.restoreAllMocks();
  await rm(dir, { recursive: true, force: true });
});

async function nativeRun() {
  const plan = { steps: [{ id: "fit", uses: "train" }] };
  await writeFile(join(dir, "resolved-workflow.json"), JSON.stringify({ spec, question, plan }));
}

async function onnxBundle() {
  await mkdir(join(dir, "tokenizer"));
  for (const file of ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "rl_agent_config.json"]) {
    await writeFile(join(dir, file), "{}");
  }
  await writeFile(join(dir, "question.json"), JSON.stringify(question));
  const hashes = await Promise.all(["question.json", "rl_agent_config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
    .map(async name => [name, await sha256File(join(dir, name))]));
  const file = "model.onnx";
  await writeFile(join(dir, file), "abc");
  await writeFile(join(dir, "quantization.json"), JSON.stringify({
    kind: "decision", format: "onnx-int8", file, model_bytes: 3,
    sha256: await sha256File(join(dir, file)), support_sha256: Object.fromEntries(hashes),
  }));
}

const fixtures = [
  { id: "laya", prepare: nativeRun, entrypoint: "evaluate.py" },
  { id: "onnx-int8", prepare: onnxBundle, entrypoint: "quantize.py" },
  { id: "keyword", prepare: () => writeFile(join(dir, "keyword.txt"), "refund"), entrypoint: null },
];

describe("decision backend contract", () => {
  it("provides a contract fixture for every registered backend", () => {
    expect([...decisionBackends, keywordBackend].map(b => b.id).sort()).toEqual(fixtures.map(f => f.id).sort());
  });

  it.each(fixtures)("$id shares input privacy, row ordering and confidence policy", async ({ prepare, entrypoint }) => {
    await prepare();
    const spawn = vi.spyOn(runner, "defaultDecisionSpawn").mockImplementation(async args => {
      expect(args.entrypoint).toBe(entrypoint);
      const config = JSON.parse(await readFile(args.configPath, "utf8"));
      expect(config).toMatchObject({ question, batch_size: 7 });
      expect(config).not.toHaveProperty("checkpoint");
      const lines = (await readFile(config.inputs_path, "utf8")).trim().split("\n");
      expect(lines.map(line => JSON.parse(line))).toEqual(rows);
      if (config.metrics_path) await writeFile(config.metrics_path, "{}");
      await writeFile(config.output_path, [...predictions].reverse().map(row => JSON.stringify(row)).join("\n"));
    });
    const raw = predictions.map(({ latency_ms, ...row }) => row);
    expect(await extended(source, dir, 7)).toEqual(raw);
    expect(await extended(source, dir, 7, 0.75)).toEqual(raw.map(row => ({ ...row, decision: row.prediction })));
    expect(await extended(source, dir, 7, 0.8)).toEqual([
      { ...raw[0], decision: "true" }, { ...raw[1], decision: null },
    ]);
    expect((await extended(source, dir, 7, 0.8, " TRUE "))[1]).toEqual({ ...raw[1], decision: "true" });
    await expect(extended(source, dir, 7, 0.8, "invalid")).rejects.toThrow(/decision label/);
    expect(preparation.predictionRows).toHaveBeenCalledWith(source);
    expect(spawn).toHaveBeenCalledTimes(entrypoint ? 4 : 0);
    for (const [args] of spawn.mock.calls) await expect(stat(args.configPath)).rejects.toMatchObject({ code: "ENOENT" });
  });

  it("keeps test registration out of production and refuses ambiguous artifacts before reading data", async () => {
    await writeFile(join(dir, "keyword.txt"), "refund");
    await expect(predictDecision(source, dir, 1)).rejects.toThrow(/Unrecognized/);
    await nativeRun();
    await expect(extended(source, dir, 1)).rejects.toThrow(/Ambiguous.*laya.*keyword/);
    await onnxBundle();
    await expect(predictDecision(source, dir, 1)).rejects.toThrow(/Ambiguous.*laya.*onnx/);
    expect(preparation.predictionRows).not.toHaveBeenCalled();
    expect(() => createDecisionPredictor([keywordBackend, keywordBackend])).toThrow(/unique/);
  });

  it("does not fall back to a native run when a bundle lost its manifest", async () => {
    await nativeRun();
    await writeFile(join(dir, "model.onnx"), "abc");
    await expect(predictDecision(source, dir, 1)).rejects.toThrow(/Missing quantization.json/);
    expect(preparation.predictionRows).not.toHaveBeenCalled();
  });

  it("propagates backend errors and cleans up private files even when the worker fails", async () => {
    await nativeRun();
    const spawn = vi.spyOn(runner, "defaultDecisionSpawn").mockRejectedValue(new Error("worker failed"));
    await expect(extended(source, dir, 1)).rejects.toThrow(/Local inference failed/);
    expect(spawn).toHaveBeenCalledOnce();
    await expect(stat(spawn.mock.calls[0]![0].configPath)).rejects.toMatchObject({ code: "ENOENT" });
  });

  it.each([
    { issue: "missing", results: predictions.slice(0, 1) },
    { issue: "duplicate", results: [predictions[0], predictions[0]] },
    { issue: "unexpected ID", results: [predictions[0], { ...predictions[1], id: "other" }] },
    { issue: "invalid label", results: [predictions[0], { ...predictions[1], prediction: "other" }] },
    { issue: "inconsistent confidence", results: [predictions[0], { ...predictions[1], confidence: 0.9 }] },
    { issue: "bad distribution", results: [predictions[0], { ...predictions[1], probabilities: { true: 1, false: 1 } }] },
  ])("rejects $issue from an in-process backend", async ({ results }) => {
    const broken: DecisionBackend = {
      id: "broken", matches: () => true,
      async open() {
        return { question, async predict({ rows: inputs }) {
          expect(inputs).toEqual(rows);
          return results;
        } };
      },
    };
    await expect(createDecisionPredictor([broken])(source, dir, 2)).rejects.toThrow(/Decision prediction/);
  });
});
