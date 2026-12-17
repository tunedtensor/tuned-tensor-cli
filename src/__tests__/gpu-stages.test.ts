import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { localRunnerConfigSchema, fineTuneRunRequestSchema } from "../local-runtime/contracts.js";
import { fileUri, resolveRunArtifacts } from "../local-runtime/artifacts.js";
import { launchProcessTraining } from "../local-runtime/process-training.js";
import { defaultFoundationSpawn } from "../local-runtime/foundation-runner.js";
import { runGpuProcess } from "../local-runtime/gpu-executor.js";
import { evaluateExamples, INFERENCE_PROTOCOL_VERSION } from "../local-runtime/evaluation.js";
import { QWEN_3_5_2B_REVISION } from "../local-runtime/model-registry.js";
vi.mock("../local-runtime/gpu-executor.js", async (original) => ({
  ...await original<typeof import("../local-runtime/gpu-executor.js")>(), runGpuProcess: vi.fn(),
}));
let root: string;
const request = fineTuneRunRequestSchema.parse({ run_id: "11111111-1111-4111-8111-111111111111", user_id: "local-user",
  behavior_spec_id: "22222222-2222-4222-8222-222222222222", run_number: 1,
  spec_snapshot: { name: "Classifier", base_model: "Qwen/Qwen3.5-2B", examples: [{ input: "hello", output: "greeting" }] } });
const gpu = { provider: "aws", instanceId: "i-1234567890abcdef0", user: "ubuntu" };
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "tt-stages-")); vi.clearAllMocks(); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it.each([false, true])("adapter training preserves local artifacts and dryRun=%s", async (dryRun) => {
  const config = localRunnerConfigSchema.parse({ artifactRoot: root, dryRun, gpu });
  const artifacts = resolveRunArtifacts({ artifactRoot: root, prefix: "run" });
  await mkdir(artifacts.trainingInputDir, { recursive: true });
  await mkdir(artifacts.trainingConfigDir, { recursive: true });
  await mkdir(artifacts.trainingModelDir, { recursive: true });
  await writeFile(artifacts.trainingJsonl, '{"messages":[]}\n');
  vi.mocked(runGpuProcess).mockImplementation(async () => {
    await writeFile(join(artifacts.trainingModelDir, "training-metrics.json"), '{"loss":0.5}');
    return { exitCode: 0, stderr: "" };
  });
  const report = await launchProcessTraining({ request, config, artifacts, baseModelRevision: QWEN_3_5_2B_REVISION });
  expect(report.provider).toBe(dryRun ? "local-uv" : "aws-ssh");
  expect(report.model_artifact_uri).toBe(fileUri(artifacts.trainingModelDir));
  expect(runGpuProcess).toHaveBeenCalledTimes(dryRun ? 0 : 1);
});

async function respondToInference(args: Parameters<typeof runGpuProcess>[0]) {
  const output = args.files.find((file) => file.direction === "output")!;
  const input = args.document!.value;
  const adapter = input.adapter_path ? "/tmp/remote/adapter" : null;
  args.document!.onMapped?.({ ...input, adapter_path: adapter });
  await writeFile(output.path, JSON.stringify({
    protocol_version: INFERENCE_PROTOCOL_VERSION, provider: "transformers", request_id: input.request_id,
    model_id: input.model_id, base_model: input.base_model, base_model_revision: input.base_model_revision,
    adapter_path: adapter, generation_config: input.generation,
    results: [{ id: "0", actual: "greeting", latency_ms: 10 }],
  }));
  return { exitCode: 0, stderr: "" };
}

it("runs inference remotely but scores predictions locally", async () => {
  const config = localRunnerConfigSchema.parse({ artifactRoot: root, gpu, evaluation: { baselineCache: false } });
  const messages: string[] = [];
  vi.mocked(runGpuProcess).mockImplementation(async (args) => {
    const checkpoint = args.commandArgs[args.commandArgs.indexOf("--checkpoint") + 1];
    expect(args.files).toContainEqual({ path: checkpoint, direction: "both" });
    args.onLine?.('@@tt-evaluation {"phase":"generating","completed":1,"total":1,"batch_size":4,"elapsed_seconds":1,"eta_seconds":0}', "stdout");
    return respondToInference(args);
  });
  const report = await evaluateExamples({ kind: "baseline", modelId: "Qwen/Qwen3.5-2B", baseModelRevision: QWEN_3_5_2B_REVISION,
    examples: [{ input: "hello", output: "greeting" }], system: "Classify", config, outputPath: join(root, "eval.json"),
    reporter: { onEvent(event) { messages.push(event.message); } } });
  expect(report.avg_score).toBe(1);
  expect(report.scoring_method).toBe("exact_match");
  expect(runGpuProcess).toHaveBeenCalledOnce();
  expect(messages.some((message) => message.includes("generating: 1/1"))).toBe(true);
  expect(JSON.parse(await readFile(join(root, "eval.json"), "utf8")).pass_rate).toBe(1);
});

it("foundation transfers corpus directories and checkpoints with the existing shutdown grace", async () => {
  const config = localRunnerConfigSchema.parse({ gpu });
  const corpus = join(root, "corpus");
  await mkdir(corpus);
  const path = join(root, "config.json");
  await writeFile(path, JSON.stringify({ corpus_path: corpus, output_dir: join(root, "output"), work_dir: join(root, "recovery") }));
  vi.mocked(runGpuProcess).mockResolvedValue({ exitCode: 0, stderr: "" });
  await defaultFoundationSpawn({ entrypoint: "pretrain.py", configPath: path, logPath: join(root, "log"), stepId: "pretrain", gpu: config.gpu });
  expect(runGpuProcess).toHaveBeenCalledWith(expect.objectContaining({ shutdownGraceMs: 120_000,
    files: expect.arrayContaining([{ path: corpus, direction: "input", directory: true }, { path: join(root, "recovery"), direction: "both", directory: true }]) }));
});

it.each([false, true])("transfers candidate adapters correctly when directory=%s", async (directory) => {
  const adapter = join(root, directory ? "adapter" : "model.tar.gz");
  if (directory) await mkdir(adapter);
  else await writeFile(adapter, "archive fixture");
  const config = localRunnerConfigSchema.parse({ artifactRoot: root, gpu, evaluation: { baselineCache: false } });
  vi.mocked(runGpuProcess).mockImplementation(respondToInference);
  const report = await evaluateExamples({ kind: "candidate", modelId: "local-adapter", baseModelId: "Qwen/Qwen3.5-2B",
    baseModelRevision: QWEN_3_5_2B_REVISION, adapterPath: `file://${adapter}`,
    examples: [{ input: "hello", output: "greeting" }], system: "Classify", config, outputPath: join(root, "eval.json") });
  expect(report.avg_score).toBe(1);
  expect(runGpuProcess).toHaveBeenCalledWith(expect.objectContaining({
    files: expect.arrayContaining([{ path: adapter, direction: "input", directory }]),
  }));
});
