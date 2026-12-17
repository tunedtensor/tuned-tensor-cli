import { readFile, realpath, rm, stat, writeFile } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import { createQuantizer, type QuantizationBackend } from "./quantization.js";
import { decisionOnnx, foundationOnnx, textGguf, verifyBundle } from "./model-bundle.js";
import { exportDecisionBundle, loadCheckpoint, loadDecisionRun } from "./decision-inference.js";
import { classificationMetrics } from "./decision-metrics.js";
import { offlineExportEnvironment } from "./huggingface-cache.js";
import {
  buildBundledPythonCommand, buildFoundationPythonCommand, runLoggedProcess,
  withBundledPythonEnvironment, withFoundationPythonEnvironment,
} from "./process-runner.js";

type DecisionSource = Awaited<ReturnType<typeof loadCheckpoint | typeof loadDecisionRun>>;

async function decision(data: DecisionSource, bundle: string) {
  const { question, checkpoint, labels } = data;
  const sourceBytes = (await stat(join(checkpoint, "model.safetensors"))).size;
  await writeFile(join(bundle, "question.json"), JSON.stringify(question, null, 2) + "\n", { mode: 0o600 });
  const rows = "rows" in data ? data.rows : [{ id: "probe", input: "Hello" }];
  const predictions = await exportDecisionBundle(checkpoint, bundle, question, { rows, batchSize: 8 });
  const details = { source_bytes: sourceBytes };
  if (!("rows" in data)) return details;
  const expected = data.rows.map(row => row.output);
  const actual = predictions.map(p => p.prediction);
  const metrics = (answers: string[]) => {
    const { accuracy, macro_f1 } = classificationMetrics(labels, expected, answers);
    return { accuracy, macro_f1 };
  };
  return {
    ...details,
    holdout: {
      checkpoint_verified: data.checkpointVerified,
      count: expected.length, original: metrics(data.tuned), quantized: metrics(actual),
      changed: actual.filter((label, i) => label !== data.tuned[i]).length,
    },
  };
}

async function foundation(source: string, bundle: string, tokenizer: string) {
  const launch = buildFoundationPythonCommand("quantize.py", [source, tokenizer, bundle]);
  const env = offlineExportEnvironment();
  const result = await runLoggedProcess({ ...launch, stage: "quantize", env: withFoundationPythonEnvironment(env) });
  if (result.exitCode !== 0) throw new Error("Foundation export failed. " + result.stderr.slice(-2400));
  return { source_bytes: (await stat(join(source, "model.safetensors"))).size };
}

function isFoundation(config?: Record<string, unknown>) {
  return ["depth", "width", "heads", "vocab_size", "sequence_length"].every(key => Number.isInteger(config?.[key]));
}

const onnx: QuantizationBackend = {
  id: "onnx",
  layouts: [decisionOnnx, foundationOnnx],
  defaultFormat: "onnx-int8",
  matches: ({ files, config }) => files.has("resolved-workflow.json") || isFoundation(config),
  inputHint: ({ files }) => files.has("resolved-workflow.json")
    ? "Only decision runs export directly with onnx-int8. For foundation use the step's output directory and --tokenizer. For adapters use the training/model directory."
    : undefined,
  async prepare({ directory, files }, opts) {
    const run = files.has("resolved-workflow.json");
    if (files.has("adapter_config.json") || (run && files.has("config.json"))) {
      throw new Error("Ambiguous input. Separate the run and checkpoint directories.");
    }
    if (run) {
      const data = await (opts.checkHoldout ? loadDecisionRun(directory) : loadCheckpoint(directory));
      if (opts.base || opts.tokenizer) throw new Error("Decision runs use onnx-int8 without --base or --tokenizer.");
      return { kind: "decision", exportAndVerify: bundle => decision(data, bundle) };
    }
    if (!opts.tokenizer) throw new Error("Supply the foundation model's training tokenizer with --tokenizer.");
    if (opts.base || opts.checkHoldout) throw new Error("Foundation export uses onnx-int8 and --tokenizer only.");
    const tokenizer = await realpath(opts.tokenizer);
    return { kind: "foundation", exportAndVerify: bundle => foundation(directory, bundle, tokenizer) };
  },
};

const decisionRunHint = "Use a full decision run for onnx-int8 or --check-holdout.";

const gguf: QuantizationBackend = {
  id: "gguf",
  layouts: [textGguf],
  defaultFormat: "q4_k_m",
  matches: ({ files, config }) => !files.has("resolved-workflow.json") && !isFoundation(config) &&
    (files.has("adapter_config.json") || files.has("config.json") || files.has("rl_agent_config.json")),
  inputHint: ({ files }) => files.has("rl_agent_config.json") ? decisionRunHint : undefined,
  async prepare({ directory, files }, { base, format, tokenizer, checkHoldout }) {
    if (tokenizer) throw new Error("--tokenizer only applies to TT foundation checkpoints.");
    if (base && !files.has("adapter_config.json")) throw new Error("--base requires a LoRA adapter directory.");
    if (checkHoldout || files.has("rl_agent_config.json")) throw new Error(decisionRunHint);
    const root = process.env.TT_LLAMA_CPP;
    if (!root || !isAbsolute(root)) throw new Error("Set TT_LLAMA_CPP to your absolute llama.cpp build checkout. See docs/local-runtime/quantization.md.");
    return {
      kind: "gguf",
      async exportAndVerify(bundle) {
        const args = [directory, bundle, "--format", format];
        if (base) args.push("--base", base);
        const launch = buildBundledPythonCommand("quantize.py", args);
        const env = withBundledPythonEnvironment({ ...offlineExportEnvironment(), TT_LLAMA_CPP: root });
        const result = await runLoggedProcess({ ...launch, stage: "quantize", env });
        if (result.exitCode !== 0) throw new Error("GGUF export failed. " + result.stderr.slice(-2400));
        const sizes = join(bundle, "sizes.json");
        const { source_bytes } = JSON.parse(await readFile(sizes, "utf8"));
        await rm(sizes);
        return { source_bytes };
      },
    };
  },
};

export const quantizationBackends: readonly QuantizationBackend[] = [onnx, gguf];
export const quantizeModel = createQuantizer(quantizationBackends);
export function verifyQuantizedModel(directory: string) {
  return verifyBundle(directory, quantizationBackends.flatMap(backend => backend.layouts));
}
