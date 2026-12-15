import { createHash } from "node:crypto";
import { createReadStream, existsSync } from "node:fs";
import { lstat, mkdir, mkdtemp, readFile, realpath, rename, rm, stat, writeFile } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { inferBundle, loadCheckpoint, loadDecisionRun } from "./decision-inference.js";
import { classificationMetrics } from "./decision-metrics.js";
import { minimalMachineLearningEnvironment, withOfflineHuggingFaceCacheEnvironment } from "./huggingface-cache.js";
import {
  buildBundledPythonCommand, buildFoundationPythonCommand, runLoggedProcess,
  withBundledPythonEnvironment, withFoundationPythonEnvironment,
} from "./process-runner.js";

interface Options {
  output?: string;
  format?: string;
  base?: string;
  tokenizer?: string;
  checkHoldout?: boolean;
}

async function requireAbsent(path: string) {
  const info = await lstat(path).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (info) throw new Error("Choose a new --output directory. Refusing to overwrite " + path);
}

async function decision(run: string, bundle: string, check: boolean) {
  const data = check ? await loadDecisionRun(run) : await loadCheckpoint(run);
  const { question, checkpoint, labels } = data;
  const sourceBytes = (await stat(join(checkpoint, "model.safetensors"))).size;
  await writeFile(join(bundle, "question.json"), JSON.stringify(question, null, 2) + "\n", { mode: 0o600 });
  const rows = "rows" in data ? data.rows : [{ id: "probe", input: "Hello" }];
  const predictions = await inferBundle(bundle, question, rows, 8, checkpoint);
  if (!("rows" in data)) return { source_bytes: sourceBytes };
  const expected = data.rows.map(row => row.output);
  const actual = predictions.map(p => p.prediction);
  const metrics = (answers: string[]) => {
    const { accuracy, macro_f1 } = classificationMetrics(labels, expected, answers);
    return { accuracy, macro_f1 };
  };
  return {
    source_bytes: sourceBytes,
    holdout: {
      count: expected.length, original: metrics(data.tuned), quantized: metrics(actual),
      changed: actual.filter((label, i) => label !== data.tuned[i]).length,
    },
  };
}

async function foundation(source: string, bundle: string, tokenizer: string) {
  const launch = buildFoundationPythonCommand("quantize.py", [source, await realpath(tokenizer), bundle]);
  const env = withOfflineHuggingFaceCacheEnvironment(minimalMachineLearningEnvironment(process.env));
  const result = await runLoggedProcess({ ...launch, stage: "quantize", env: withFoundationPythonEnvironment(env) });
  if (result.exitCode !== 0) throw new Error("Foundation export failed. " + result.stderr.slice(-2400));
  return { source_bytes: (await stat(join(source, "model.safetensors"))).size };
}

async function gguf(source: string, bundle: string, format: string, opts: Options) {
  const root = process.env.TT_LLAMA_CPP;
  if (!root || !isAbsolute(root)) throw new Error("Set TT_LLAMA_CPP to your absolute llama.cpp build checkout. See docs/local-runtime/quantization.md.");
  const args = [source, bundle, "--format", format];
  if (opts.base) args.push("--base", await realpath(opts.base));
  const launch = buildBundledPythonCommand("quantize.py", args);
  const env = withOfflineHuggingFaceCacheEnvironment(minimalMachineLearningEnvironment(process.env));
  const result = await runLoggedProcess({
    ...launch, stage: "quantize", env: withBundledPythonEnvironment({ ...env, TT_LLAMA_CPP: root }),
  });
  if (result.exitCode !== 0) throw new Error("GGUF export failed. " + result.stderr.slice(-2400));
  const sizes = join(bundle, "sizes.json");
  const { source_bytes } = JSON.parse(await readFile(sizes, "utf8"));
  await rm(sizes);
  return { source_bytes: Number(source_bytes) };
}

/** Stage privately beside the requested directory. Publish only after a real forward pass. */
export async function quantizeModel(input: string, opts: Options) {
  if (!opts.output) throw new Error("Provide --output with a new directory.");
  const source = await realpath(input);
  const output = join(await realpath(dirname(resolve(opts.output))), basename(resolve(opts.output)));
  await requireAbsent(output);
  for (const dir of [source, ...(opts.base ? [await realpath(opts.base)] : [])]) {
    const path = relative(dir, output);
    if (!isAbsolute(path) && !path.startsWith(".." + sep)) throw new Error("Choose an output outside the source directories.");
  }
  const isDecision = existsSync(join(source, "resolved-workflow.json"));
  const config = join(source, "config.json");
  const isAdapter = existsSync(join(source, "adapter_config.json"));
  const foundationConfig = !isDecision && !isAdapter && existsSync(config)
    && JSON.parse(await readFile(config, "utf8"))?.depth !== undefined;
  const kind = isDecision ? "decision" : foundationConfig ? "foundation" : "gguf";
  const format = opts.format?.toLowerCase() ?? (kind !== "gguf" ? "onnx-int8" : "q4_k_m");
  if (isDecision) {
    if (format !== "onnx-int8" || opts.base || opts.tokenizer) throw new Error("Decision runs use onnx-int8 without --base or --tokenizer.");
  } else if (foundationConfig) {
    if (!opts.tokenizer) throw new Error("Supply the foundation model's training tokenizer with --tokenizer.");
    if (format !== "onnx-int8" || opts.base || opts.checkHoldout) throw new Error("Foundation export uses onnx-int8 and --tokenizer only.");
  } else {
    if (opts.tokenizer) throw new Error("--tokenizer only applies to TT foundation checkpoints.");
    if (opts.base && !isAdapter) throw new Error("--base requires a LoRA adapter directory.");
    if (!["q4_k_m", "q5_k_m", "q8_0"].includes(format) || opts.checkHoldout || existsSync(join(source, "rl_agent_config.json"))) {
      throw new Error("Use a full decision run for onnx-int8 or --check-holdout. Text models support q4_k_m, q5_k_m or q8_0.");
    }
    if (!existsSync(config) && !isAdapter) {
      throw new Error("Expected a decision run, LoRA adapter, Transformers or foundation model directory.");
    }
  }
  if (process.stderr.isTTY) console.error(`Exporting ${format} locally and checking inference${opts.checkHoldout ? " on the frozen holdout" : ""}…`);
  const stage = await mkdtemp(join(dirname(output), ".tt-quantize-"));
  try {
    const bundle = join(stage, "bundle");
    await mkdir(bundle, { mode: 0o700 });
    const details = isDecision ? await decision(source, bundle, !!opts.checkHoldout)
      : opts.tokenizer ? await foundation(source, bundle, opts.tokenizer)
      : await gguf(source, bundle, format, opts);
    const file = kind === "gguf" ? "model.gguf" : "model.onnx";
    const path = join(bundle, file);
    const bytes = (await stat(path)).size;
    if (!bytes || !(details.source_bytes > bytes)) throw new Error("Export did not reduce weight size.");
    const hash = createHash("sha256");
    for await (const chunk of createReadStream(path)) hash.update(chunk);
    const report = {
      kind, format, file, sha256: hash.digest("hex"), ...details, model_bytes: bytes,
      reduction_percent: Math.round(1000 * (1 - bytes / details.source_bytes)) / 10,
    };
    await writeFile(join(bundle, "quantization.json"), JSON.stringify(report, null, 2) + "\n", { mode: 0o600 });
    await requireAbsent(output);
    await rename(bundle, output);
    return { output, ...report };
  } finally {
    await rm(stage, { recursive: true, force: true });
  }
}
