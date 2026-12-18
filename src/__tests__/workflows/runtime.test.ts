import { tarGzipEntries } from "../tar-fixture.js";
import { sgdTrainer } from "../sgd-trainer.js";
import { trainingBackends, type AdapterJob } from "../../local-runtime/training-backends.js";
import * as runtime from "../../local-runtime/package-root.js";
import { createTunedTensorTools } from "../../agent-tools.js";
import { approvePreparedAction } from "../../agent-approval.js";
import type { AgentAction } from "../../agent-client.js";
import { listProjectRuns, inspectProjectReport, prepareProjectModelAction, executeProjectModelAction } from "../../agent-local-models.js";
import { createProgram } from "../../cli.js";
import { setJsonMode } from "../../output.js";
import { applySpecUpdate, inspectLocalSpec, prepareSpecUpdate } from "../../spec-workspace.js";
import { spawnSync } from "node:child_process";
import { cp, mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { activateModel, getActiveModel } from "../../local-runtime/active-model.js";
import { adapterRlSchema, fineTuneRunRequestSchema, localRunnerConfigSchema } from "../../local-runtime/contracts.js";
import { canonicalLocalPipeline, runLocalPipeline, runLocalFineTune } from "../../local-runtime/orchestrator.js";
import { runLoggedProcess } from "../../local-runtime/process-runner.js";
import { createLocalStore } from "../../local-runtime/store.js";

// Keep orchestration, dataset splitting, scoring, artifact verification, the
// store, and CLI real. Only the costly Python model process is simulated.
vi.mock("../../local-runtime/process-runner.js", async (importOriginal) => ({
  ...await importOriginal<typeof import("../../local-runtime/process-runner.js")>(),
  runLoggedProcess: vi.fn(),
}));

const firstRunId = "11111111-1111-4111-8111-111111111111";
const secondRunId = "33333333-3333-4333-8333-333333333333";
const cliPath = fileURLToPath(new URL("../../local-runtime/index.ts", import.meta.url));
const tsxLoader = import.meta.resolve("tsx");

const behaviorExamples = [
  { input: "Classify: good", output: "positive" },
  { input: "Classify: excellent", output: "positive" },
  { input: "Classify: bad", output: "negative" },
  { input: "Classify: terrible", output: "negative" },
];
const generalExamples = [
  { input: "What is 2 + 2?", output: "4" },
  { input: "Return the word blue.", output: "blue" },
];
const answers = new Map([...behaviorExamples, ...generalExamples].map(({ input, output }) => [input, output]));

function request(runId = firstRunId) {
  return fineTuneRunRequestSchema.parse({
    run_id: runId,
    user_id: "local-user",
    behavior_spec_id: "22222222-2222-4222-8222-222222222222",
    run_number: runId === firstRunId ? 1 : 2,
    spec_snapshot: {
      name: "Sentiment labels",
      system_prompt: "Return the requested label only.",
      base_model: "Qwen/Qwen3.5-2B",
      examples: behaviorExamples,
    },
    hyperparameters: { n_epochs: 1 },
  });
}

async function json(path: string) {
  return JSON.parse(await readFile(path, "utf8"));
}

let root: string;
let regressGeneral: boolean;
let regressTask: boolean;
let regressRl: boolean;
let trainedPrompts: string[];
let trainedModelDir: string | undefined;
let supervisedPath: string | undefined;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "tt-workflow-"));
  vi.stubEnv("TUNED_TENSOR_HOME", join(root, "tt-home"));
  regressGeneral = false;
  regressTask = false;
  regressRl = false;
  trainedPrompts = [];
  trainedModelDir = undefined;
  supervisedPath = undefined;
  vi.mocked(runLoggedProcess).mockReset();
  vi.mocked(runLoggedProcess).mockImplementation(async (args) => {
    expect(args.command).toBe("uv");
    if (args.stage === "model_prefetch") {
      const input = await json(args.commandArgs[args.commandArgs.indexOf("--input") + 1]!);
      const repository = join(args.env!.HF_HUB_CACHE!, "models--Qwen--Qwen3.5-2B");
      const snapshot = join(repository, "snapshots", input.revision);
      await mkdir(snapshot, { recursive: true });
      await mkdir(join(repository, "blobs"), { recursive: true });
      await writeFile(join(snapshot, "config.json"), JSON.stringify({
        architectures: ["Qwen3_5ForConditionalGeneration"], model_type: "qwen3_5",
        text_config: { model_type: "qwen3_5_text", hidden_size: 2048, num_hidden_layers: 24,
          num_attention_heads: 8, num_key_value_heads: 2, intermediate_size: 6144, vocab_size: 248320 },
      }));
      await writeFile(join(snapshot, "tokenizer_config.json"), "{}");
      await writeFile(join(snapshot, "tokenizer.json"), "{}");
      await writeFile(join(snapshot, "model.safetensors"), "fixture base weights");
      await writeFile(args.commandArgs[args.commandArgs.indexOf("--output") + 1]!, JSON.stringify({
        ok: true, base_model: input.base_model, snapshot_revision: input.revision,
        snapshot_path: snapshot, file_count: 4, model_cache: args.env!.HF_HOME,
        hf_home: args.env!.HF_HOME, hub_cache: args.env!.HF_HUB_CACHE,
      }));
      return { exitCode: 0, stderr: "" };
    }
    expect(args.env?.HF_HUB_OFFLINE).toBe("1");
    expect(args.env?.TRANSFORMERS_OFFLINE).toBe("1");
    if (args.logPath) await writeFile(args.logPath, "Simulated model process for workflow testing.\n");

    if (args.stage === "training") {
      const dataset = await readFile(join(args.env!.SM_CHANNEL_TRAINING!, "training.jsonl"), "utf8");
      trainedPrompts = dataset.trim().split("\n").map((row) => JSON.parse(row).messages[1].content);
      const modelDir = args.env!.SM_MODEL_DIR!;
      trainedModelDir = modelDir;
      await mkdir(modelDir, { recursive: true });
      // These bytes exercise the artifact handoff; they are not usable weights
      // and this suite makes no claim about actual model quality or GPU execution.
      await writeFile(join(modelDir, "adapter_model.safetensors"), "test adapter bytes");
      await writeFile(join(modelDir, "adapter_config.json"), JSON.stringify({ peft_type: "LORA" }));
      const hp = await json(args.env!.TT_HYPERPARAMETERS_PATH!);
      if (hp.rl_adapter) {
        expect(args.commandArgs.at(-1)).toMatch(/rl\.py$/);
        expect(hp.rl_adapter).toBe(supervisedPath);
        expect(modelDir).not.toBe(supervisedPath);
        expect(hp.rl_steps).toBe("2");
      } else {
        supervisedPath = modelDir;
      }
      const metrics = hp.rl_adapter
        ? { algorithm: hp.rl_algorithm, reward: hp.rl_reward, steps: 2, mean_reward: 0.5 }
        : { loss: 0.1 };
      await writeFile(join(modelDir, "training-metrics.json"), JSON.stringify(metrics));
      return { exitCode: 0, stderr: "" };
    }

    expect(args.stage).toMatch(/^evaluating_(baseline|candidate)$/);
    const inputPath = args.commandArgs[args.commandArgs.indexOf("--input") + 1]!;
    const outputPath = args.commandArgs[args.commandArgs.indexOf("--output") + 1]!;
    const input = await json(inputPath);
    expect(input.protocol_version).toBe(3);
    if (input.kind === "candidate" && input.adapter_path === supervisedPath) {
      expect(supervisedPath).toBeDefined();
    } else {
      expect(input.adapter_path).toBe(input.kind === "candidate" ? trainedModelDir : undefined);
    }
    const results = input.examples.map((example: { id: string; input: string }) => {
      // The inference boundary receives prompts, never held-out answers.
      expect(Object.keys(example).sort()).toEqual(["id", "input"]);
      expect(answers.has(example.input)).toBe(true);
      const general = generalExamples.some((entry) => entry.input === example.input);
      const wrongTask = regressRl ? input.kind === "baseline" || input.adapter_path !== supervisedPath
        : regressTask ? input.kind === "candidate" : input.kind === "baseline";
      const wrong = general ? regressGeneral && input.kind === "candidate" : wrongTask;
      return { id: example.id, actual: wrong ? "incorrect" : answers.get(example.input), latency_ms: 2 };
    });
    await writeFile(outputPath, JSON.stringify({
      request_id: input.request_id, provider: "transformers", protocol_version: input.protocol_version,
      model_id: input.model_id, base_model: input.base_model, base_model_revision: input.base_model_revision,
      adapter_path: input.adapter_path ?? null, generation_config: input.generation, results,
    }));
    return { exitCode: 0, stderr: "" };
  });
});

afterEach(async () => {
  vi.unstubAllEnvs();
  await rm(root, { recursive: true, force: true });
});

async function setup(options: { dryRun?: boolean } = {}) {
  const generalPath = join(root, "general.jsonl");
  await writeFile(generalPath, generalExamples.map(({ input, output }) => JSON.stringify({
    messages: [{ role: "user", content: input }, { role: "assistant", content: output }],
  })).join("\n") + "\n");
  const config = localRunnerConfigSchema.parse({
    artifactRoot: join(root, "artifacts"),
    storeRoot: join(root, "store"),
    dryRun: options.dryRun ?? false,
    paths: { modelCache: join(root, "model-cache") },
    evaluation: {
      inference: { device: "cuda" },
      generalRegression: { dataset: generalPath, maxScoreDrop: 0, maxPassRateDrop: 0 },
    },
  });
  const configPath = join(root, "local-runner.json");
  await writeFile(configPath, JSON.stringify(config));
  const store = createLocalStore(config.storeRoot);

  function cli(...args: string[]) {
    const result = spawnSync(process.execPath, ["--import", tsxLoader, cliPath, ...args, "--config", configPath], {
      cwd: root,
      encoding: "utf8",
      timeout: 10_000,
      env: { ...process.env, TT_LOCAL_HOME: config.storeRoot, TUNED_TENSOR_HOME: join(root, "tt-home") },
    });
    expect(result.error).toBeUndefined();
    expect(result.signal).toBeNull();
    return result;
  }

  function cliJson(...args: string[]) {
    const result = cli(...args);
    expect(result.status, result.stderr).toBe(0);
    return JSON.parse(result.stdout);
  }

  return { config, store, cli, cliJson };
}

describe("local adapter workflow contract", () => {
  it("trains on separate data, assesses results, activates, resolves serving, and reuses verified work", async () => {
    const { config, store, cliJson } = await setup();
    const input = request();
    const result = await runLocalFineTune({ request: input, config });
    const modelId = `local-${input.run_id}`;
    const heldOut = result.report.baseline.results.map((entry) => entry.prompt);

    expect(trainedPrompts).toHaveLength(3);
    expect(heldOut).toHaveLength(1);
    expect(trainedPrompts).not.toContain(heldOut[0]);
    expect(result.report.candidate.results.map((entry) => entry.prompt)).toEqual(heldOut);
    expect(result.report).toMatchObject({
      status: "completed",
      baseline: { eval_split: "spec_holdout", avg_score: 0 },
      candidate: { eval_split: "spec_holdout", avg_score: 1 },
      comparison: { avg_score_delta: 1, improvements: 1, regressions: 0 },
      general_regression: { passed: true, baseline: { total: 2 }, candidate: { total: 2 } },
    });
    expect(await json(result.reportPath)).toEqual(result.report);
    expect(await store.getRunReport(input.run_id)).toEqual(result.report);
    expect(await store.getRun(input.run_id)).toMatchObject({ status: "completed", model_id: modelId });
    expect(cliJson("runs", "report", input.run_id)).toEqual(result.report);
    expect(cliJson("models", "verify", modelId)).toMatchObject({ ok: true, model: { id: modelId } });
    expect(cliJson("models", "activate", modelId)).toMatchObject({ active: modelId });
    expect(cliJson("serve", "active", "--print-command")).toMatchObject({
      ok: true,
      model_id: modelId,
      artifact_path: fileURLToPath(result.report.training.model_artifact_uri!),
      manifest_path: join(result.artifactDir, "artifact-manifest.json"),
      url: "http://127.0.0.1:8000",
    });

    // A repeated request should pay for neither training nor inference again.
    expect(vi.mocked(runLoggedProcess).mock.calls.filter(([args]) => args.stage === "training")).toHaveLength(1);
    expect(runLoggedProcess).toHaveBeenCalledTimes(5);
    config.evaluation.timeoutMs *= 2;
    const repeated = await runLocalFineTune({ request: input, config });
    expect(repeated.report.candidate).toEqual(result.report.candidate);
    expect(runLoggedProcess).toHaveBeenCalledTimes(5);
    expect(await store.listModels()).toHaveLength(1);
    expect(cliJson("models", "rollback")).toMatchObject({ active: "base" });
    expect((await getActiveModel(store)).model).toBeNull();
  }, 20_000);

  it("keeps supervised and RL checkpoints separate and verifies them on reuse", async () => {
    const { config, store } = await setup();
    const input = request();
    input.hyperparameters.rl = adapterRlSchema.parse({ steps: 2, reward: "exact_match" });
    const run = () => runLocalFineTune({ request: input, config });
    const { report } = await run();
    expect(report.training.supervised?.model_artifact_uri).not.toBe(report.training.model_artifact_uri);
    expect(report.training.trainer?.id).toBe("peft-rl");
    expect(report.training.metrics?.mean_reward).toBe(0.5);
    expect(report.reinforcement?.base_to_supervised.avg_score_delta).toBe(1);
    expect(report.reinforcement?.supervised_to_rl.avg_score_delta).toBe(0);
    expect(report.reinforcement?.supervised.results.map(r => r.prompt)).toEqual(report.candidate.results.map(r => r.prompt));
    expect(trainedPrompts).not.toContain(report.candidate.results[0].prompt);
    expect((await store.listModels()).map(m => m.artifact_uri)).toEqual([report.training.model_artifact_uri]);
    vi.mocked(runLoggedProcess).mockClear();
    expect((await run()).report.reinforcement).toEqual(report.reinforcement);
    expect(runLoggedProcess).not.toHaveBeenCalled();
    await writeFile(join(supervisedPath!, "adapter_model.safetensors"), "changed");
    await expect(run()).rejects.toThrow(/integrity changed/i);
    expect(runLoggedProcess).not.toHaveBeenCalled();
  });

  it("uses the same archive-only checkpoint for RL, supervised scoring and reuse", async () => {
    const { config } = await setup();
    const input = request();
    input.hyperparameters.rl = adapterRlSchema.parse({ steps: 2, reward: "exact_match" });
    const adapter = {
      id: "archive-only", fingerprint: async () => "3".repeat(64),
      async train(job: AdapterJob) {
        supervisedPath = join(job.outputDir, "model.tar.gz");
        await writeFile(supervisedPath, tarGzipEntries([
          { name: "model/adapter_config.json", contents: Buffer.from('{"peft_type":"LORA"}') },
          { name: "model/adapter_model.safetensors", contents: Buffer.from("supervised weights") },
        ]));
        await writeFile(join(job.modelDir, "training-metrics.json"), '{"loss":0.1}');
      },
    };
    const run = () => runLocalFineTune({ request: input, config, trainers: { ...trainingBackends, adapter } });
    const { report } = await run();
    expect(fileURLToPath(report.training.supervised!.model_artifact_uri)).toBe(supervisedPath);
    expect(report.reinforcement?.supervised.avg_score).toBe(1);
    vi.mocked(runLoggedProcess).mockClear();
    await run();
    expect(runLoggedProcess).not.toHaveBeenCalled();
    await writeFile(supervisedPath!, "changed");
    await expect(run()).rejects.toThrow(/integrity changed/i);
  });

  it.each(["training-report.json", "training/sft/evaluation.json"])(
    "verifies %s before the baseline can refresh the manifest", async path => {
      const { config } = await setup();
      const input = request();
      input.hyperparameters.rl = adapterRlSchema.parse({ steps: 2, reward: "exact_match" });
      const run = () => runLocalFineTune({ request: input, config });
      const { artifactDir } = await run();
      const file = join(artifactDir, path);
      const edited = await json(file);
      if (edited.metrics) edited.metrics.mean_reward = 0.9;
      else edited.avg_score = 0.9;
      await writeFile(file, JSON.stringify(edited));
      vi.mocked(runLoggedProcess).mockClear();
      await expect(run()).rejects.toThrow(/integrity verification failed/i);
      expect(runLoggedProcess).not.toHaveBeenCalled();
    },
  );

  it("blocks activation when RL loses the supervised gain despite matching the base", async () => {
    const { config, store } = await setup();
    const input = request();
    input.hyperparameters.rl = adapterRlSchema.parse({ steps: 2, reward: "exact_match" });
    regressRl = true;
    const { report } = await runLocalFineTune({ request: input, config });
    expect(report.comparison.avg_score_delta).toBe(0);
    expect(report.reinforcement?.supervised_to_rl.avg_score_delta).toBe(-1);
    await writeFile(join(root, "tunedtensor.json"), JSON.stringify({ id: input.behavior_spec_id, ...input.spec_snapshot }));
    expect(await inspectProjectReport(root, input.run_id)).toMatchObject({
      reinforcement: { supervised: { score: 1 }, supervised_to_rl_delta: -1, mean_training_reward: 0.5 },
      activation_eligible: false, task_quality: { passed: false },
    });
    await expect(activateModel(store, `local-${input.run_id}`)).rejects.toThrow(/RL compared with supervised/);
    expect((await getActiveModel(store)).model).toBeNull();
  });

  it("swaps only the reinforcement backend and invalidates the previous training result", async () => {
    const { config } = await setup();
    const input = request();
    input.hyperparameters.rl = adapterRlSchema.parse({ steps: 2, reward: "exact_match" });
    const first = await runLocalFineTune({ request: input, config });
    const adapterRl = {
      id: "fixture-rl", fingerprint: async () => "2".repeat(64),
      async train(job: AdapterJob) {
        expect(job.hyperparameters.rl_adapter).toBe(supervisedPath);
        trainedModelDir = job.modelDir;
        await writeFile(join(job.modelDir, "adapter_model.safetensors"), "replacement weights");
        await cp(join(supervisedPath!, "adapter_config.json"), join(job.modelDir, "adapter_config.json"));
        await writeFile(join(job.modelDir, "training-metrics.json"), JSON.stringify({
          algorithm: "reinforce", reward: "exact_match", steps: 2, mean_reward: 1,
        }));
      },
    };
    const { report } = await runLocalFineTune({ request: input, config, trainers: { ...trainingBackends, adapterRl } });
    expect(report.training.supervised?.trainer).toEqual(first.report.training.supervised?.trainer);
    expect(report.training.trainer?.id).toBe("fixture-rl");
    expect(report.training.metrics?.mean_reward).toBe(1);
    expect(report.candidate.results).toEqual(first.report.candidate.results);
  });

  it("rejects RL failure or mismatched metrics without publishing the intermediate adapter", async () => {
    const { config, store } = await setup();
    const input = request();
    input.hyperparameters.rl = adapterRlSchema.parse({ steps: 2, reward: "exact_match" });
    const adapterRl = {
      id: "replacement-rl", fingerprint: async () => "1".repeat(64),
      async train(job: AdapterJob) {
        expect(job.hyperparameters.rl_adapter).toBe(supervisedPath);
        await writeFile(join(job.modelDir, "training-metrics.json"), '{"steps":1}');
      },
    };
    await expect(runLocalFineTune({ config, request: input, trainers: { ...trainingBackends, adapterRl } }))
      .rejects.toThrow(/RL metrics/);
    expect(await store.listModels()).toEqual([]);
  });

  it("rejects numeric rewards for classification labels before starting the workflow", async () => {
    const { config } = await setup();
    const input = request();
    input.hyperparameters.rl = adapterRlSchema.parse({ steps: 2, reward: "numeric_accuracy" });
    await expect(runLocalFineTune({ config, request: input })).rejects.toThrow(/numeric_accuracy/);
    expect(runLoggedProcess).not.toHaveBeenCalled();
  });

  it("swaps a trainer without changing the split, evaluator or publication checks", async () => {
    const { config, cliJson } = await setup();
    const input = { config, request: request() };
    const original = await runLocalFineTune(input);
    expect(original.report.training.trainer?.id).toBe("transformers-peft");
    const originalPrompts = trainedPrompts;
    vi.mocked(runLoggedProcess).mockClear();
    const trainers = { ...trainingBackends, adapter: sgdTrainer };
    const replacement = await runLocalFineTune({ ...input, trainers });
    expect(replacement.report.training.trainer?.id).toBe("fixture-sgd");
    expect(replacement.report.training.command?.at(-1)).toMatch(/sgd_fixture\.py$/);
    expect(trainedPrompts).toEqual(originalPrompts);
    expect(replacement.report.baseline.results).toEqual(original.report.baseline.results);
    expect(vi.mocked(runLoggedProcess).mock.calls.map(([args]) => args.stage))
      .toEqual(["training", "evaluating_candidate", "evaluating_candidate"]);
    expect(cliJson("models", "verify", "local-" + firstRunId)).toMatchObject({ ok: true });

    vi.mocked(runLoggedProcess).mockClear();
    await runLocalFineTune({ ...input, trainers });
    expect(runLoggedProcess).not.toHaveBeenCalled();
    const changed = { ...sgdTrainer, fingerprint: async () => "f".repeat(64) };
    await runLocalFineTune({ ...input, trainers: { ...trainers, adapter: changed } });
    expect(vi.mocked(runLoggedProcess).mock.calls[0][0].stage).toBe("training");
  }, 20_000);

  it("passes only training data to an in-process trainer and skips it during a dry run", async () => {
    const { config } = await setup();
    const train = vi.fn(async (job: AdapterJob) => {
      expect(job).not.toHaveProperty("request");
      expect(job.hyperparameters.base_model).toBe("Qwen/Qwen3.5-2B");
      expect(await job.shouldCancel?.()).toBe(false);
      const rows = (await readFile(job.trainPath, "utf8")).trim().split("\n");
      expect(rows).toHaveLength(3);
      trainedModelDir = job.modelDir;
      await writeFile(join(job.modelDir, "adapter_model.safetensors"), "test adapter");
      await writeFile(join(job.modelDir, "adapter_config.json"), '{"peft_type":"LORA"}');
      await writeFile(join(job.modelDir, "training-metrics.json"), JSON.stringify({ rows: rows.length }));
    });
    const adapter = { id: "in-process", train, fingerprint: async () => "1".repeat(64) };
    const trainers = { ...trainingBackends, adapter };
    await runLocalFineTune({ config: { ...config, dryRun: true }, request: request(), trainers });
    expect(train).not.toHaveBeenCalled();
    const result = await runLocalFineTune({ config, request: request(secondRunId), trainers });
    expect(train).toHaveBeenCalledOnce();
    expect(result.report.training).toMatchObject({ trainer: { id: adapter.id }, provider: "local", metrics: { rows: 3 } });
  });

  it.each(["failed", "dry", "missing", "no-model"])("refuses %s trainer output before registration", async failure => {
    const { config, store } = await setup();
    const train = async (job: AdapterJob) => {
      if (failure === "failed") throw new Error("training failed");
      if (failure === "missing") return;
      await writeFile(join(job.modelDir, "training-metrics.json"),
        JSON.stringify(failure === "dry" ? { dry_run: true } : { loss: 1 }));
    };
    const adapter = { id: "broken", train, fingerprint: async () => "1".repeat(64) };
    await expect(runLocalFineTune({ config, request: request(), trainers: { ...trainingBackends, adapter } }))
      .rejects.toThrow(/training failed|training-metrics|artifact|adapter|weights/i);
    expect(await store.listModels()).toEqual([]);
    expect(vi.mocked(runLoggedProcess).mock.calls.some(([args]) => args.stage === "evaluating_candidate")).toBe(false);
  });

  it("resumes the same adapter run and rejects a changed training request", async () => {
    const { config } = await setup();
    const original = await runLocalFineTune({ request: request(), config });
    const training = vi.mocked(runLoggedProcess).mock.calls.find(([args]) => args.stage === "training");
    expect(training?.[0].env?.TT_RECOVERY_DIR).toMatch(/recovery[\\/][0-9a-f]{64}$/);
    const retry = {
      request: { ...request(), run_id: secondRunId }, config, pipeline: canonicalLocalPipeline(),
      resumeDir: original.artifactDir,
    };
    vi.mocked(runLoggedProcess).mockClear();
    const resumed = await runLocalPipeline(retry);
    expect(resumed.request.run_id).toBe(firstRunId);
    expect(runLoggedProcess).not.toHaveBeenCalled();
    await expect(runLocalPipeline({ ...retry, request: {
      ...retry.request, hyperparameters: { ...retry.request.hyperparameters, n_epochs: 2 },
    } })).rejects.toThrow(/unchanged training request/);
  }, 20_000);

  it("a replacement evaluator invalidates both prediction caches without retraining", async () => {
    const { config } = await setup();
    const input = request();
    // Edit an isolated copy of the bundled worker without bumping the CLI version.
    const pkg = fileURLToPath(new URL("../../../", import.meta.url));
    const adapter = "training/adapter";
    for (const file of ["package.json", "training/memory_guard.py", adapter + "/pyproject.toml", adapter + "/uv.lock", adapter + "/src"]) {
      await cp(join(pkg, file), join(root, file), { recursive: true });
    }
    vi.spyOn(runtime, "localRuntimePackageRoot").mockReturnValue(root);
    const original = await runLocalFineTune({ request: input, config });
    const checkpointKeys = () => Promise.all(vi.mocked(runLoggedProcess).mock.calls
      .filter(([args]) => args.stage.startsWith("evaluating_"))
      .map(async ([args]) => (await json(args.commandArgs[args.commandArgs.indexOf("--input") + 1]!)).checkpoint_key));
    const previous = await checkpointKeys();
    expect(previous).toHaveLength(4);
    expect(previous.every(Boolean)).toBe(true);
    await writeFile(join(root, adapter, "src/evaluate.py"), "# replacement evaluator");
    vi.mocked(runLoggedProcess).mockClear();
    regressTask = true;
    const replacement = await runLocalFineTune({ request: input, config });
    expect(replacement.report.candidate.avg_score).toBeLessThan(original.report.candidate.avg_score);
    expect(replacement.report.baseline.cached).not.toBe(true);
    expect(runLoggedProcess).toHaveBeenCalledTimes(4);
    const current = await checkpointKeys();
    expect(current).toHaveLength(4);
    expect(current.every(key => key && !previous.includes(key))).toBe(true);
  }, 20_000);

  it("keeps the approved serving target when a better task score hides general regression", async () => {
    const { config, store, cli, cliJson } = await setup();
    await runLocalFineTune({ request: request(), config });
    const approvedId = `local-${firstRunId}`;
    cliJson("models", "activate", approvedId);

    regressGeneral = true;
    const regressed = await runLocalFineTune({ request: request(secondRunId), config });
    expect(regressed.report).toMatchObject({
      status: "completed",
      comparison: { avg_score_delta: 1 },
      general_regression: { passed: false, comparison: { avg_score_delta: -1, regressions: 2 } },
    });
    const activation = cli("models", "activate", `local-${secondRunId}`);
    expect(activation.status).toBe(1);
    expect(activation.stderr).toMatch(/failed general regression/i);
    expect((await getActiveModel(store)).model?.id).toBe(approvedId);
    expect(cliJson("serve", "active", "--print-command")).toMatchObject({ model_id: approvedId });
  }, 20_000);

  it("rejects changed adapter bytes and evaluation evidence before they can be trusted again", async () => {
    const { config, cli, cliJson } = await setup();
    const input = request();
    const result = await runLocalFineTune({ request: input, config });
    const modelId = `local-${input.run_id}`;
    cliJson("models", "activate", modelId);
    const weightsPath = join(fileURLToPath(result.report.training.model_artifact_uri!), "adapter_model.safetensors");
    const originalWeights = await readFile(weightsPath);
    const manifestPath = join(result.artifactDir, "artifact-manifest.json");
    const originalManifest = await readFile(manifestPath, "utf8");
    await writeFile(weightsPath, "changed adapter bytes");

    for (const args of [
      ["models", "verify", modelId],
      ["models", "activate", modelId],
      ["serve", "active", "--print-command"],
    ]) {
      const rejected = cli(...args);
      expect(rejected.status, args.join(" ")).toBe(1);
      expect(rejected.stderr).toMatch(/integrity verification failed/i);
    }
    const processCalls = vi.mocked(runLoggedProcess).mock.calls.length;
    await expect(runLocalFineTune({ request: input, config })).rejects.toThrow(/integrity verification failed/i);
    expect(runLoggedProcess).toHaveBeenCalledTimes(processCalls);
    expect(await readFile(manifestPath, "utf8")).toBe(originalManifest);

    await writeFile(weightsPath, originalWeights);
    const evaluationPath = fileURLToPath(result.report.artifact_uris.general_candidate_eval!);
    await writeFile(evaluationPath, JSON.stringify({ ...await json(evaluationPath), avg_score: 0 }));
    await expect(runLocalFineTune({ request: input, config })).rejects.toThrow(/integrity verification failed.*general-candidate-eval/i);
    expect(runLoggedProcess).toHaveBeenCalledTimes(processCalls);
    expect(await readFile(manifestPath, "utf8")).toBe(originalManifest);
  }, 20_000);

  it("records a dry-run rehearsal without registering an activatable or servable model", async () => {
    const { config, store, cli } = await setup({ dryRun: true });
    const input = request();
    const result = await runLocalFineTune({ request: input, config });
    expect(result.report).toMatchObject({ status: "completed", training: { metrics: { dry_run: true } } });
    expect(runLoggedProcess).not.toHaveBeenCalled();
    expect(await store.listModels()).toEqual([]);
    expect((await store.getRun(input.run_id)).model_id).toBeUndefined();

    for (const args of [
      ["models", "activate", `local-${input.run_id}`],
      ["serve", `local-${input.run_id}`, "--print-command"],
      ["serve", "active", "--print-command"],
    ]) {
      const rejected = cli(...args);
      expect(rejected.status, args.join(" ")).toBe(1);
      expect(rejected.stderr).toMatch(/model not found|no adapter is active/i);
    }
  }, 20_000);
});


it("executes the approved adapter spec through CLI, dataset compiler, trainer protocol and both evaluations", async () => {
  const { config } = await setup();
  const specPath = join(root, "tunedtensor.json");
  await writeFile(specPath, JSON.stringify({ ...request().spec_snapshot, hyperparameters: { n_epochs: 1 } }));
  const prepared = await prepareSpecUpdate(root, "tunedtensor.json", (await inspectLocalSpec(root)).sha256, {
    system_prompt: "Classify feedback precisely.", guidelines: ["Use lowercase labels."], constraints: ["No commentary."], hyperparameters: { n_epochs: 3 },
  });
  await applySpecUpdate(root, prepared.update);
  const log = vi.spyOn(console, "log").mockImplementation(() => {});
  try {
    await createProgram("test").parseAsync(["--json", "pipeline", "run", "--spec", specPath, "--config", join(root, "local-runner.json")], { from: "user" });
    const result = JSON.parse(String(log.mock.calls.at(-1)![0]));
    expect(result.spec.sha256).toBe((await inspectLocalSpec(root)).sha256);
    const calls = vi.mocked(runLoggedProcess).mock.calls.map(([args]) => args);
    expect(calls[0]!.stage).toBe("model_prefetch");
    const lock = await json(join(root, "tunedtensor.lock.json"));
    expect(lock.base_model.repo).toBe("Qwen/Qwen3.5-2B");
    expect(lock.base_model.files["model.safetensors"]).toMatch(/^sha256:/);
    const training = calls.find(args => args.stage === "training")!;
    const hp = await json(training.env!.TT_HYPERPARAMETERS_PATH!);
    expect(hp.n_epochs).toBe("3");
    const rows = (await readFile(join(training.env!.SM_CHANNEL_TRAINING!, "training.jsonl"), "utf8")).trim().split("\n").map(line => JSON.parse(line));
    for (const row of rows) {
      expect(row.messages[0].content).toContain("Classify feedback precisely.");
      expect(row.messages[0].content).toContain("Use lowercase labels.");
      expect(row.messages[0].content).toContain("No commentary.");
    }
    const modelEvaluations = calls.filter(args => /^evaluating_/.test(args.stage ?? ""));
    expect(modelEvaluations.length).toBeGreaterThanOrEqual(2);
    for (const args of modelEvaluations) {
      const input = await json(args.commandArgs[args.commandArgs.indexOf("--input") + 1]!);
      if (input.examples.some((example: { input: string }) => behaviorExamples.some(row => row.input === example.input))) {
        expect(input.system).toContain("Classify feedback precisely.");
        expect(input.system).toContain("Use lowercase labels.");
        expect(input.system).toContain("No commentary.");
      } else {
        // The general-regression suite deliberately uses its own independent prompt.
        expect(input.system).toBe("You are a helpful assistant.");
      }
      expect(input.examples.every((example: object) => !("output" in example))).toBe(true);
    }
    expect(config.storeRoot).toBeDefined();
  } finally { log.mockRestore(); setJsonMode(false); }
});

it("keeps an ID-less spec's run identity and train/eval split stable across an approved edit", async () => {
  await setup();
  const specPath = join(root, "tunedtensor.json");
  await writeFile(specPath, JSON.stringify({ ...request().spec_snapshot, guidelines: ["Return one label."] }));
  const log = vi.spyOn(console, "log").mockImplementation(() => {});
  async function run() {
    await createProgram("test").parseAsync(["--json", "pipeline", "run", "--spec", specPath, "--config", join(root, "local-runner.json")], { from: "user" });
    const result = JSON.parse(String(log.mock.calls.at(-1)![0]));
    return { specId: result.request.behavior_spec_id, trained: [...trainedPrompts].sort() };
  }
  try {
    const before = await run();
    const prepared = await prepareSpecUpdate(root, "tunedtensor.json", (await inspectLocalSpec(root)).sha256, {
      guidelines: ["Return one lowercase label."],
    });
    await applySpecUpdate(root, prepared.update);
    const after = await run();
    expect(after.specId).toBe(before.specId);
    expect(after.trained).toEqual(before.trained);
  } finally { log.mockRestore(); setJsonMode(false); }
});


describe("agent result review and task acceptance", () => {
  async function setupAgent(policy = { minScore: .8, minPassRate: .8, minExamples: 1, minScoreDelta: 0 }) {
    const env = await setup();
    env.config.evaluation.taskQuality = policy;
    await writeFile(join(root, "local-runner.json"), JSON.stringify(env.config));
    const req = request();
    await writeFile(join(root, "tunedtensor.json"), JSON.stringify({ id: req.behavior_spec_id, ...req.spec_snapshot }));
    const result = await runLocalFineTune({ request: req, config: env.config });
    return { ...env, req, result };
  }

  it("lists an empty project without creating a store", async () => {
    const env = await setup();
    const req = request();
    await writeFile(join(root, "tunedtensor.json"), JSON.stringify({ id: req.behavior_spec_id, ...req.spec_snapshot }));
    const before = await readdir(root);
    expect(await listProjectRuns(root)).toMatchObject({ runs: [], active_model_id: null });
    expect(await readdir(root)).toEqual(before);
  });

  it("routes actual tool proposals through approval and refuses duplicate dispatch", async () => {
    const { store } = await setupAgent();
    const propose = vi.fn(async (action: AgentAction) => action);
    const tools = createTunedTensorTools({ propose }, { workspaceRoot: root });
    const proposed = await tools.find(tool => tool.name === "prepare_activate_local_model")!.execute("prepare", { run_id: firstRunId });
    const action = propose.mock.calls[0]![0];
    expect(proposed.details).toEqual({ actionId: action.id });
    expect(action.operation).toBe("activate_local_model");
    expect((await getActiveModel(store)).pointer).toBeNull();
    const persist = vi.fn(async () => {});
    expect(await approvePreparedAction(action, persist, { workspaceRoot: root })).toMatchObject({ active_model_id: `local-${firstRunId}` });
    expect(action.status).toBe("completed");
    await expect(approvePreparedAction(action, persist, { workspaceRoot: root })).rejects.toThrow(/not proposed/);
  });

  it("does not silently apply a run accepted under different criteria", async () => {
    await setupAgent();
    const configPath = join(root, "local-runner.json");
    const config = await json(configPath);
    config.evaluation.taskQuality.minExamples = 30;
    await writeFile(configPath, JSON.stringify(config));
    await expect(prepareProjectModelAction(root, "activate", firstRunId)).rejects.toThrow(/policy differs/);
  });

  it("reads real run artifacts, reviews criteria, activates only on approval and rolls back", async () => {
    const { store, result } = await setupAgent();
    expect(await listProjectRuns(root)).toMatchObject({ runs: [{ id: firstRunId, status: "completed" }] });
    expect(await inspectProjectReport(root, firstRunId)).toMatchObject({
      candidate: { score: 1, eval_split: "spec_holdout", inference_provider: "transformers" }, baseline: { score: 0 }, activation_eligible: true,
      task_quality: { configured: true, passed: true },
    });
    const action = await prepareProjectModelAction(root, "activate", firstRunId);
    expect((await getActiveModel(store)).pointer).toBeNull();
    expect(await executeProjectModelAction(root, action.arguments)).toMatchObject({ active_model_id: `local-${firstRunId}`, serving_started: false });
    const rollback = await prepareProjectModelAction(root, "rollback");
    expect(await executeProjectModelAction(root, rollback.arguments)).toMatchObject({ active_model_id: null, action: "rollback" });
    await expect(executeProjectModelAction(root, action.arguments)).rejects.toThrow(/changed after review/);
    expect(result.report.task_quality?.passed).toBe(true);
  });

  it("refuses both CLI and agent activation when the agreed sample minimum was not met", async () => {
    const { cli, store } = await setupAgent({ minScore: .8, minPassRate: .8, minExamples: 20, minScoreDelta: 0 });
    expect(await inspectProjectReport(root, firstRunId)).toMatchObject({ activation_eligible: false, task_quality: { passed: false } });
    await expect(prepareProjectModelAction(root, "activate", firstRunId)).rejects.toThrow(/at least 20/);
    expect(cli("models", "activate", `local-${firstRunId}`).status).not.toBe(0);
    expect((await getActiveModel(store)).pointer).toBeNull();
  });

  it("restores the exact previous project's selection in an explicitly shared store", async () => {
    const { store, config } = await setupAgent();
    const previous = request(secondRunId);
    previous.behavior_spec_id = "55555555-5555-4555-8555-555555555555";
    await runLocalFineTune({ request: previous, config });
    await activateModel(store, `local-${secondRunId}`);
    await expect(inspectProjectReport(root, secondRunId)).rejects.toThrow(/different project/);
    await expect(prepareProjectModelAction(root, "activate", secondRunId)).rejects.toThrow(/different project/);
    const select = await prepareProjectModelAction(root, "activate", firstRunId);
    await executeProjectModelAction(root, select.arguments);
    const pointerPath = join(store.root, "active-model.json");
    const pointer = await json(pointerPath);
    const aliasId = "local-77777777-7777-4777-8777-777777777777";
    await mkdir(join(store.paths.modelsDir, aliasId));
    await writeFile(join(store.paths.modelsDir, aliasId, "model.json"), JSON.stringify({ ...(await store.getModel(`local-${secondRunId}`)), id: aliasId }));
    await writeFile(pointerPath, JSON.stringify({ ...pointer, previous_model_id: aliasId }));
    await expect(prepareProjectModelAction(root, "rollback")).rejects.toThrow(/Previous model does not match/);
    await writeFile(pointerPath, JSON.stringify(pointer));
    const undo = await prepareProjectModelAction(root, "rollback");
    expect(undo.preview.model_spec_id).toBe(previous.behavior_spec_id);
    await expect(executeProjectModelAction(root, { ...undo.arguments, run_id: firstRunId })).rejects.toThrow(/changed after review/);
    expect(await executeProjectModelAction(root, undo.arguments)).toMatchObject({ active_model_id: `local-${secondRunId}`, action: "rollback" });
    await expect(prepareProjectModelAction(root, "rollback")).rejects.toThrow(/no active model to roll back/);
  });

  it("blocks a target-task regression even for legacy runs without an explicit policy", async () => {
    const { config, cli } = await setup();
    regressTask = true;
    const result = await runLocalFineTune({ request: request(), config });
    expect(result.report.general_regression?.passed).toBe(true);
    expect(result.report.comparison.avg_score_delta).toBe(-1);
    const activation = cli("models", "activate", `local-${firstRunId}`);
    expect(activation.status).not.toBe(0);
    expect(activation.stderr).toContain("failed task quality");
  });

  it("rejects stale approval when the spec or evaluation evidence changes", async () => {
    const { result } = await setupAgent();
    const action = await prepareProjectModelAction(root, "activate", firstRunId);
    const specPath = join(root, "tunedtensor.json");
    const spec = await readFile(specPath, "utf8");
    await writeFile(specPath, spec + "\n");
    await expect(executeProjectModelAction(root, action.arguments)).rejects.toThrow(/changed after review/);
    await writeFile(specPath, spec);
    await writeFile(result.reportPath, JSON.stringify({ ...result.report, candidate: { ...result.report.candidate, avg_score: .5 } }));
    await expect(inspectProjectReport(root, firstRunId)).rejects.toThrow();
    await expect(executeProjectModelAction(root, action.arguments)).rejects.toThrow();
  });
});
